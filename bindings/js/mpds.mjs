// Browser entry point for reading MPDS files. The MP4 and feature selection
// logic runs inside the same production MPDS C++/GPAC library as native.
// Build mpds-wasm.mjs/.wasm with -DMPDS_BUILD_WEB_SDK=ON. Use:
//
//   import createModule from "./mpds-wasm.mjs";
//   import { initMPDS } from "./mpds.mjs";
//   const mpds = await initMPDS(createModule);
//   const dataset = mpds.open(await file.arrayBuffer());
//   const row = await dataset.read({ numerator: 1n, denominator: 25n });
//   await dataset.close();

import { installMPDSWebCodecs } from "../../src/codecs/av_webcodecs/webcodecs.mjs";

export async function initMPDS(createWasmModule) {
  if (typeof createWasmModule !== "function")
    throw new TypeError("initMPDS requires the Emscripten mpds-wasm.mjs factory");
  const wasm = await createWasmModule({ noInitialRun: true });
  installMPDSWebCodecs(wasm);
  const utf8 = new TextDecoder();
  const encodeUtf8 = new TextEncoder();

  function error(op) {
    throw new Error(`MPDS ${op}: ${wasm.UTF8ToString(wasm._mpds_browser_error())}`);
  }

  function withBytes(value, callback) {
    const bytes = value instanceof Uint8Array ? value : new Uint8Array(value);
    const ptr = wasm._malloc(bytes.length || 1);
    if (!ptr) throw new Error("MPDS WASM memory allocation failed");
    try {
      wasm.HEAPU8.set(bytes, ptr);
      return callback(ptr);
    } finally {
      wasm._free(ptr);
    }
  }

  function withName(name, callback) {
    return withBytes(encodeUtf8.encode(name + "\0"), callback);
  }

  function readCoordinate(time) {
    if (typeof time === "number") {
      if (!Number.isSafeInteger(time) || time < 0)
        throw new RangeError("microsecond timestamp must be a safe nonnegative integer");
      return [BigInt(time), 1_000_000n];
    }
    if (!time || typeof time !== "object")
      throw new TypeError("time must be microseconds or an exact rational");
    const numerator = BigInt(time.numerator);
    const denominator = BigInt(time.denominator);
    const max = 9223372036854775807n;
    if (denominator <= 0n || numerator < 0n || numerator > max || denominator > max)
      throw new RangeError("invalid MPDS timestamp fraction");
    return [numerator, denominator];
  }

  async function pollWriter(handle, operation) {
    const started = performance.now();
    for (;;) {
      const status = wasm._mpds_browser_writer_poll(handle);
      if (status === 1) return;
      if (status < 0) error(operation);
      if (performance.now() - started > 30_000)
        throw new Error(`MPDS ${operation} timed out`);
      await new Promise(resolve => setTimeout(resolve, 1));
    }
  }

  function create({ encoders = {} } = {}) {
    const handle = wasm._mpds_browser_writer_create();
    if (handle <= 0) error("writer create");
    try {
      for (const [name, config] of Object.entries(encoders)) {
        const { width, height, bitrate = 1_000_000, framerate = 30,
          keyframeInterval = 30 } = config;
        const code = withName(name, ptr =>
          wasm._mpds_browser_writer_video(handle, ptr,
            width, height, bitrate, framerate, keyframeInterval));
        if (code !== 0) error("writer encoder");
      }
    } catch (cause) {
      wasm._mpds_browser_writer_destroy(handle);
      throw cause;
    }
    let closed = false;
    let chain = Promise.resolve();
    const queue = task => {
      if (closed) return Promise.reject(new Error("MPDS writer is closed"));
      const promise = chain.then(task);
      chain = promise.catch(() => {});
      return promise;
    };
    return {
      setMetadata(document) {
        return queue(async () => {
          const bytes = encodeUtf8.encode(JSON.stringify(document));
          const status = withBytes(bytes, ptr =>
            wasm._mpds_browser_writer_metadata(handle, ptr, bytes.length));
          if (status !== 0) error("writer metadata");
          await pollWriter(handle, "writer metadata");
        });
      },
      write(time, values) {
        const [numerator, denominator] = readCoordinate(time);
        return queue(async () => {
          if (wasm._mpds_browser_writer_row_begin(handle) !== 0)
            error("writer row begin");
          for (const [name, value] of Object.entries(values)) {
            if (value && typeof value === "object" &&
                typeof value.dtype === "string" && Array.isArray(value.shape) &&
                ArrayBuffer.isView(value.data)) {
              const dims = value.shape.map(d => {
                if (!Number.isSafeInteger(d) || d < 0 || d > 0x7fffffff)
                  throw new RangeError("invalid MPDS Tensor dimension");
                return d;
              });
              const dimsArray = new Uint32Array(dims);
              const raw = new Uint8Array(value.data.buffer,
                value.data.byteOffset, value.data.byteLength);
              const status = withName(name, namePtr =>
                withName(value.dtype, dtypePtr =>
                  withBytes(new Uint8Array(dimsArray.buffer), shapePtr =>
                    withBytes(raw, dataPtr =>
                      wasm._mpds_browser_writer_row_tensor(handle, namePtr, dtypePtr,
                        shapePtr, dims.length, dataPtr, raw.length)))));
              if (status !== 0) error("writer Tensor");
              continue;
            }
            const bytes = value instanceof Uint8Array ? value :
              encodeUtf8.encode(JSON.stringify(value));
            const status = withName(name, namePtr =>
              withBytes(bytes, dataPtr =>
                wasm._mpds_browser_writer_row_value(handle, namePtr, dataPtr, bytes.length)));
            if (status !== 0) error("writer row feature");
          }
          if (wasm._mpds_browser_writer_row_commit(handle, numerator, denominator) !== 0)
            error("writer row commit");
          await pollWriter(handle, "writer row");
        });
      },
      close() {
        if (closed) return chain;
        closed = true;
        const finishing = chain.then(async () => {
          if (wasm._mpds_browser_writer_finish(handle) !== 0)
            error("writer close");
          await pollWriter(handle, "writer close");
          const size = wasm._mpds_browser_writer_size(handle);
          if (size < 0) error("writer MP4 output");
          const ptr = wasm._mpds_browser_writer_bytes(handle);
          return new Uint8Array(wasm.HEAPU8.slice(ptr, ptr + size));
        }).finally(() => wasm._mpds_browser_writer_destroy(handle));
        chain = finishing.catch(() => {});
        return finishing;
      },
      // Drop a failed/incomplete writer instead of finalizing a partial MP4.
      abort() {
        if (closed) return chain;
        closed = true;
        const done = chain.then(() => wasm._mpds_browser_writer_destroy(handle));
        chain = done.catch(() => {});
        return done;
      },
    };
  }

  function open(source) {
    if (!(source instanceof ArrayBuffer) && !ArrayBuffer.isView(source))
      throw new TypeError("MPDS.open expects an ArrayBuffer or Uint8Array");
    const bytes = source instanceof ArrayBuffer ?
      new Uint8Array(source) : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
    if (!bytes.length) throw new RangeError("empty MPDS file");
    const ptr = wasm._malloc(bytes.length);
    if (!ptr) throw new Error("MPDS WASM memory allocation failed");
    let handle;
    try {
      wasm.HEAPU8.set(bytes, ptr);
      handle = wasm._mpds_browser_open(ptr, bytes.length);
    } finally {
      wasm._free(ptr);
    }
    if (handle <= 0) error("open");
    const metaPtr = wasm._mpds_browser_metadata(handle);
    if (!metaPtr) error("metadata");
    const metadata = JSON.parse(wasm.UTF8ToString(metaPtr));
    let closed = false;
    let chain = Promise.resolve();


    const dataset = {
      metadata,
      // A row is a plain object, with JSON values or owned Uint8Arrays
      // (H.264 decodes are tightly packed I420). Absent features are omitted.
      read(time, { mode = "exact" } = {}) {
        if (closed) return Promise.reject(new Error("MPDS Dataset is closed"));
        const [numerator, denominator] = readCoordinate(time);
        if (mode !== "exact" && mode !== "previous")
          return Promise.reject(new RangeError("unknown Dataset read mode"));
        const task = async () => {
          if (wasm._mpds_browser_read(handle, numerator, denominator,
                                     Number(mode === "previous")) !== 0)
            error("read");
          const started = performance.now();
          for (;;) {
            const status = wasm._mpds_browser_poll(handle);
            if (status < 0) error("read");
            if (status === 1) break;
            if (performance.now() - started > 30_000)
              throw new Error("MPDS browser Dataset read timed out");
            await new Promise(resolve => setTimeout(resolve, 1));
          }
          const row = Object.create(null);
          const count = wasm._mpds_browser_columns(handle);
          if (count < 0) error("columns");
          for (let i = 0; i < count; ++i) {
            const name = wasm.UTF8ToString(wasm._mpds_browser_name(handle, i));
            const length = wasm._mpds_browser_length(handle, i);
            const format = wasm._mpds_browser_format(handle, i);
            if (length < 0 || (format !== 1 && format !== 2 && format !== 3))
              throw new Error(`unsupported MPDS browser result for ${name}`);
            const ptr = wasm._mpds_browser_value(handle, i);
            const owned = new Uint8Array(wasm.HEAPU8.slice(ptr, ptr + length));
            if (format === 3) {
              const ndim = wasm._mpds_browser_ndim(handle, i);
              if (ndim < 0) error("Tensor rank");
              const shape = Array.from({ length: ndim },
                (_, axis) => wasm._mpds_browser_dimension(handle, i, axis));
              if (shape.some(d => d < 0)) error("Tensor shape");
              row[name] = { dtype: wasm.UTF8ToString(wasm._mpds_browser_dtype(handle, i)),
                shape, data: owned };
            } else {
              row[name] = format === 1 ? JSON.parse(utf8.decode(owned)) : owned;
            }
          }
          return row;
        };
        // A single Dataset's codec sessions are stateful. Never run two
        // seeks simultaneously; preserve caller order without blocking JS.
        const promise = chain.then(task);
        chain = promise.catch(() => {});
        return promise;
      },
      close() {
        if (closed) return chain;
        closed = true;
        const promise = chain.then(() => {
          if (wasm._mpds_browser_close(handle) !== 0) error("close");
        });
        chain = promise.catch(() => {});
        return promise;
      },
    };
    return dataset;
  }

  return { open, create };
}
