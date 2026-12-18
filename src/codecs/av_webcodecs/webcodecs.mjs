// SPDX-License-Identifier: Apache-2.0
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


  function bytesIntoWasm(bytes, callback) {
    const ptr = module._malloc(bytes.length || 1);
    if (!ptr) throw new Error(`WASM allocation failed: ${bytes.length || 1} bytes`);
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
    if (!session) throw new Error(`unknown WebCodecs session: ${id}`);
    return session;
  }

  function create(id) {
    if (sessions.has(id)) throw new Error(`duplicate WebCodecs session: ${id}`);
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
              throw new Error(`WebCodecs output timestamp is not a safe integer: ${frame.timestamp}`);
            if (width <= 0 || height <= 0 || width > 65536 || height > 65536)
              throw new Error(`invalid decoded frame dimensions: ${width}x${height}`);
            // WebCodecs owns colorspace conversion; MPDS carries RGBA bytes
            // without interpreting native YUV planes or guessing matrices.
            const bytes = new Uint8Array(width * height * 4);
            await frame.copyTo(bytes, {
              rect,
              format: "RGBA",
              layout: [{ offset: 0, stride: width * 4 }],
            });
            if (session.generation !== generation || !sessions.has(id)) return;
            bytesIntoWasm(bytes, ptr =>
              module._mpds_wc_decoded(id, ptr, bytes.length,
                frame.timestamp, width, height));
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

  function createEncoder(id, width, height, keyframeInterval = 30,
                         codec = "avc1.4d001f") {
    if (!VideoEncoderClass || !VideoFrameClass)
      throw new Error("WebCodecs VideoEncoder/VideoFrame unavailable");
    if (sessions.has(id)) throw new Error(`duplicate WebCodecs session: ${id}`);
    const config = { codec,
      width, height,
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
      throw new Error(`WebCodecs encoder unavailable or failed: session=${id}, kind=${session.kind}, failed=${session.failed}`);
    if (!Number.isSafeInteger(timestamp))
      throw new RangeError(`invalid WebCodecs encoder timestamp: ${timestamp}`);
    const { width, height } = session.config;
    const frame = new VideoFrameClass(new Uint8Array(data), {
      format: "RGBA", codedWidth: width, codedHeight: height, timestamp,
    });
    try {
      session.encoder.encode(frame, { keyFrame: keyframe });
    } finally {
      frame.close();
    }
  }

  function parseCodecIdentifier(codec) {
    if (typeof codec !== "string" || codec.length === 0)
      throw new TypeError(`invalid WebCodecs codec identifier: ${String(codec)}`);
    const separator = codec.indexOf(".");
    const sampleEntry = separator < 0 ? codec : codec.substring(0, separator);
    const parameters = separator < 0 ? "" : codec.substring(separator + 1);
    if (sampleEntry.length === 0 || separator < 0 || parameters.length === 0)
      throw new TypeError(`invalid WebCodecs codec identifier: ${codec}`);
    return { sampleEntry, parameters };
  }

  function configure(id, codec, description, width, height) {
    const session = sessionFor(id);
    const config = { codec };
    const identifier = parseCodecIdentifier(codec);
    session.av1 = null;
    if (identifier.sampleEntry === "avc1") {
      if (description.length < 7 || description[0] !== 1)
        throw new Error(`invalid H.264 avcC decoder configuration: ${codec} (${description.length} bytes)`);
      // AVC configuration selects MP4-native length-prefixed NAL units.
      config.description = new Uint8Array(description).buffer;
    } else if (identifier.sampleEntry === "hvc1") {
      if (description.length < 23 || description[0] !== 1)
        throw new Error(`invalid HEVC hvcC decoder configuration: ${codec} (${description.length} bytes)`);
      // Canonical HEVC sample format: hvcC and length-prefixed access
      // units, as required by the HEVC WebCodecs registration.
      config.description = new Uint8Array(description).buffer;
    }
    else if (identifier.sampleEntry === "av01") {
      if (description.length < 4 || description[0] !== 0x81)
        throw new Error(`invalid AV1 av1C configuration: ${codec} (${description.length} bytes)`);
      session.av1 = new Uint8Array(description).slice(4);
      // AV1 WebCodecs registration disallows decoder description.
      // AV1 temporal units are OBU streams, not NAL access units.
    } else {
      throw new Error("WebCodecs bridge does not support decoder codec: " + codec);
    }
    if (width > 0) config.codedWidth = width;
    if (height > 0) config.codedHeight = height;
    session.decoder.configure(config);
  }

  function decode(id, data, timestamp, keyframe) {
    const session = sessionFor(id);
    if (session.failed) throw new Error(`WebCodecs decoder has failed: session=${id}`);
    if (!Number.isSafeInteger(timestamp))
      throw new RangeError(`WebCodecs timestamp is not a safe integer: ${timestamp}`);
    const chunk = new EncodedVideoChunkClass({
      type: keyframe ? "key" : "delta",
      timestamp,
      data: new Uint8Array(data),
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
