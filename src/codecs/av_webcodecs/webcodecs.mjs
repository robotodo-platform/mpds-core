// Real browser VideoDecoder ↔ Emscripten/MPDS typed video codec transport.
// Usage: installMPDSWebCodecs(wasmModule) before constructing a browser
// codec session. The module must export _malloc, _free and the three
// mpds_wc_* callbacks (the C++ exports have EMSCRIPTEN_KEEPALIVE).
//
// This module does not interpret MP4 or MPDS metadata. That remains in
// native MP4Container/Dataset; it accepts only H.264 access units.

export function installMPDSWebCodecs(module, {
  VideoDecoderClass = globalThis.VideoDecoder,
  EncodedVideoChunkClass = globalThis.EncodedVideoChunk,
  VideoEncoderClass = globalThis.VideoEncoder,
  VideoFrameClass = globalThis.VideoFrame,
} = {}) {
  if (!VideoDecoderClass || !EncodedVideoChunkClass)
    throw new Error("WebCodecs VideoDecoder/EncodedVideoChunk unavailable in this browser");

  const sessions = new Map();
  const encoder = new TextEncoder();

  // MP4 stores H.264 length-prefixed access units and avcC codec config.
  // WebCodecs also accepts Annex-B, which lets us supply SPS/PPS in-band
  // and avoid browser-specific avcC configuration behavior. This conversion
  // belongs exclusively to the codec transport, not Dataset or metadata.
  function parseAvcC(description) {
    const bytes = new Uint8Array(description);
    if (bytes.length < 7 || bytes[0] !== 1)
      throw new Error("invalid H.264 avcC decoder configuration");
    const lengthBytes = (bytes[4] & 3) + 1;
    let offset = 6;
    const units = [];
    function extract(count) {
      for (let i = 0; i < count; ++i) {
        if (offset + 2 > bytes.length) throw new Error("truncated avcC NAL length");
        const size = (bytes[offset] << 8) | bytes[offset + 1];
        offset += 2;
        if (!size || offset + size > bytes.length)
          throw new Error("truncated avcC parameter-set data");
        units.push(bytes.slice(offset, offset + size));
        offset += size;
      }
    }
    extract(bytes[5] & 31);
    if (offset >= bytes.length) throw new Error("missing avcC PPS count");
    extract(bytes[offset++]);
    if (!units.length) throw new Error("missing avcC SPS/PPS");
    return { lengthBytes, units };
  }

  function mp4ToAnnexB(avc, data, keyframe) {
    const bytes = new Uint8Array(data);
    const units = keyframe ? [...avc.units] : [];
    let offset = 0;
    while (offset < bytes.length) {
      if (offset + avc.lengthBytes > bytes.length)
        throw new Error("truncated MP4 H.264 NAL length");
      let size = 0;
      for (let i = 0; i < avc.lengthBytes; ++i)
        size = size * 256 + bytes[offset++];
      if (!size || offset + size > bytes.length)
        throw new Error("invalid MP4 H.264 NAL size");
      units.push(bytes.subarray(offset, offset + size));
      offset += size;
    }
    const total = units.reduce((n, unit) => n + 4 + unit.length, 0);
    const out = new Uint8Array(total);
    offset = 0;
    for (const unit of units) {
      out.set([0, 0, 0, 1], offset);
      offset += 4;
      out.set(unit, offset);
      offset += unit.length;
    }
    return out;
  }

  function bytesIntoWasm(bytes, callback) {
    const ptr = module._malloc(bytes.length || 1);
    if (!ptr) throw new Error("WASM allocation failed");
    try {
      module.HEAPU8.set(bytes, ptr);
      return callback(ptr);
    } finally {
      module._free(ptr);
    }
  }

  function reportError(id, error) {
    const session = sessions.get(id);
    if (!session || session.failed) return;
    session.failed = true;
    const bytes = encoder.encode(String(error));
    const terminated = new Uint8Array(bytes.length + 1);
    terminated.set(bytes);
    bytesIntoWasm(terminated, ptr => module._mpds_wc_error(id, ptr));
  }

  function sessionFor(id) {
    const session = sessions.get(id);
    if (!session) throw new Error("unknown WebCodecs session");
    return session;
  }

  function create(id) {
    if (sessions.has(id)) throw new Error("duplicate WebCodecs session");
    const session = { kind: "decoder", decoder: null, generation: 0,
      copies: new Set(), failed: false };
    sessions.set(id, session);
    const generation = session.generation;
    session.decoder = new VideoDecoderClass({
      error(error) {
        if (session.generation === generation) reportError(id, error);
      },
      output(frame) {
        // WebCodecs VideoFrame owns graphics resources. An async copy
        // must be awaited before close; flush must await all such copies.
        const copy = (async () => {
          try {
            if (session.generation !== generation) return;
            const rect = frame.visibleRect || {
              x: 0, y: 0, width: frame.codedWidth, height: frame.codedHeight,
            };
            const width = rect.width;
            const height = rect.height;
            if (!Number.isSafeInteger(frame.timestamp))
              throw new Error("WebCodecs output timestamp is not a safe integer");
            if (width <= 0 || height <= 0 || width > 65536 || height > 65536)
              throw new Error("invalid decoded frame dimensions");
            // Copy the browser's native layout only. Color conversion and
            // NV12 plane splitting belong to the C++ codec adapter.
            const cw = Math.ceil(width / 2);
            const ch = Math.ceil(height / 2);
            const ySize = width * height;
            const uSize = cw * ch;
            let bytes, format;
            if (frame.format === "I420") {
              format = 0;
              bytes = new Uint8Array(ySize + 2 * uSize);
              await frame.copyTo(bytes, {
                rect,
                layout: [
                  { offset: 0, stride: width },
                  { offset: ySize, stride: cw },
                  { offset: ySize + uSize, stride: cw },
                ],
              });
            } else if (frame.format === "NV12") {
              format = 1;
              bytes = new Uint8Array(ySize + 2 * uSize);
              await frame.copyTo(bytes, {
                rect,
                layout: [
                  { offset: 0, stride: width },
                  { offset: ySize, stride: 2 * cw },
                ],
              });
            } else if (frame.format === "BGRX") {
              format = 2;
              bytes = new Uint8Array(width * height * 4);
              await frame.copyTo(bytes, {
                rect, layout: [{ offset: 0, stride: width * 4 }],
              });
            } else {
              throw new Error(`unsupported WebCodecs pixel format: ${frame.format}`);
            }
            if (session.generation !== generation || !sessions.has(id)) return;
            const color = frame.colorSpace;
            // Numeric tags are private to the C++ WebCodecs adapter. Unknown
            // browser values stay unspecified rather than being guessed.
            const primaries = ({
              bt709: 2, bt470bg: 1, smpte170m: 1, bt2020: 3,
            })[color?.primaries] || 0;
            const transfer = ({
              linear: 1, "iec61966-2-1": 2, bt709: 3, smpte2084: 4,
              "arib-std-b67": 5,
            })[color?.transfer] || 0;
            const matrix = ({
              rgb: 1, bt709: 3, smpte170m: 2, bt470bg: 2,
              bt2020nc: 4, bt2020c: 4,
            })[color?.matrix] || 0;
            const range = color?.fullRange === true ? 1 :
              color?.fullRange === false ? 2 : 0;
            bytesIntoWasm(bytes, ptr =>
              module._mpds_wc_decoded(id, ptr, bytes.length, frame.timestamp, width, height,
                format, primaries, transfer, matrix, range));
          } catch (error) {
            if (session.generation === generation) reportError(id, error);
          } finally {
            frame.close();
          }
        })();
        session.copies.add(copy);
        void copy.finally(() => session.copies.delete(copy));
      },
    });
  }

  function createEncoder(id, width, height, bitrate, framerate,
                         keyframeInterval = 30, codec = "avc1.4d001f") {
    if (!VideoEncoderClass || !VideoFrameClass)
      throw new Error("WebCodecs VideoEncoder/VideoFrame unavailable");
    if (sessions.has(id)) throw new Error("duplicate WebCodecs session");
    const config = { codec,
      width, height, bitrate, framerate,
      latencyMode: "quality",
      avc: { format: "avc" } };
    const session = { kind: "encoder", encoder: null, config, keyframeInterval,
      generation: 0, failed: false, outputConfig: null };
    sessions.set(id, session);
    const generation = session.generation;
    session.encoder = new VideoEncoderClass({
      error(error) {
        if (session.generation === generation) reportError(id, error);
      },
      output(chunk, metadata) {
        if (session.generation !== generation) return;
        try {
          if (metadata?.decoderConfig?.description) {
            const avcc = new Uint8Array(metadata.decoderConfig.description);
            if (session.outputConfig) {
              if (session.outputConfig.length !== avcc.length ||
                  session.outputConfig.some((v, i) => v !== avcc[i])) {
                session.outputConfig = new Uint8Array(avcc);
                bytesIntoWasm(avcc, ptr =>
                  module._mpds_wc_encoded_config(id, ptr, avcc.length));
              }
            } else {
              session.outputConfig = new Uint8Array(avcc);
              bytesIntoWasm(avcc, ptr => module._mpds_wc_encoded_config(id, ptr, avcc.length));
            }
          }
          if (!session.outputConfig)
            throw new Error("WebCodecs encoder did not provide AVC configuration");
          const packet = new Uint8Array(chunk.byteLength);
          chunk.copyTo(packet);
          bytesIntoWasm(packet, ptr => module._mpds_wc_encoded(
            id, ptr, packet.length, chunk.timestamp, Number(chunk.type === "key")));
        } catch (error) {
          reportError(id, error);
        }
      },
    });
    try {
      session.encoder.configure(config);
    } catch (error) {
      session.encoder.close();
      sessions.delete(id);
      throw error;
    }
  }

  function encode(id, data, timestamp, keyframe) {
    const session = sessionFor(id);
    if (session.kind !== "encoder" || session.failed)
      throw new Error("WebCodecs encoder unavailable or failed");
    if (!Number.isSafeInteger(timestamp))
      throw new RangeError("invalid WebCodecs encoder timestamp");
    const { width, height } = session.config;
    const frame = new VideoFrameClass(new Uint8Array(data), {
      format: "I420", codedWidth: width, codedHeight: height, timestamp,
    });
    try {
      session.encoder.encode(frame, { keyFrame: keyframe });
    } finally {
      frame.close();
    }
  }

  function configure(id, codec, description, width, height) {
    const session = sessionFor(id);
    const config = { codec };
    session.avc = null;
    session.av1 = null;
    if (codec.startsWith("avc1."))
      session.avc = parseAvcC(description);
    else if (codec.startsWith("hvc1.")) {
      if (description.length < 23 || description[0] !== 1)
        throw new Error("invalid HEVC hvcC decoder configuration");
      // Canonical HEVC sample format: hvcC and length-prefixed access
      // units, as required by the HEVC WebCodecs registration.
      config.description = new Uint8Array(description).buffer;
    }
    else if (codec.startsWith("av01.")) {
      if (description.length < 4 || description[0] !== 0x81)
        throw new Error("invalid AV1 av1C configuration");
      session.av1 = new Uint8Array(description).slice(4);
      // AV1 WebCodecs registration disallows decoder description.
      // AV1 temporal units are OBU streams, not NAL access units.
    } else {
      throw new Error("WebCodecs bridge does not support decoder codec " + codec);
    }
    if (width > 0) config.codedWidth = width;
    if (height > 0) config.codedHeight = height;
    session.decoder.configure(config);
  }

  function decode(id, data, timestamp, keyframe) {
    const session = sessionFor(id);
    if (session.failed) throw new Error("WebCodecs decoder has failed");
    if (!Number.isSafeInteger(timestamp))
      throw new RangeError("WebCodecs timestamp is not a safe integer");
    const chunk = new EncodedVideoChunkClass({
      type: keyframe ? "key" : "delta",
      timestamp,
      data: session.avc ? mp4ToAnnexB(session.avc, data, keyframe) :
        new Uint8Array(data),
    });
    session.decoder.decode(chunk);
  }

  async function flush(id) {
    const session = sessionFor(id);
    const generation = session.generation;
    try {
      if (session.kind === "encoder") {
        await session.encoder.flush();
        if (session.generation === generation && !session.failed)
          module._mpds_wc_encoder_flushed(id);
        return;
      }
      await session.decoder.flush();
      // VideoFrame.copyTo is asynchronous even after decoder.flush resolves.
      // Do not signal native EOS while a decoded frame is still being copied.
      await Promise.all([...session.copies]);
      if (session.generation === generation && !session.failed)
        module._mpds_wc_flushed(id);
    } catch (error) {
      if (session.generation === generation) reportError(id, error);
    }
  }

  function destroy(id) {
    const session = sessions.get(id);
    if (!session) return;
    session.generation++;
    sessions.delete(id);
    if (session.kind === "encoder") {
      if (session.encoder && session.encoder.state !== "closed")
        session.encoder.close();
      return;
    }
    if (session.decoder && session.decoder.state !== "closed")
      session.decoder.close();
  }

  const host = { create, configure, decode, createEncoder, encode, flush,
    destroy, reportError };
  module.mpdsWebCodecs = host;
  return host;
}
