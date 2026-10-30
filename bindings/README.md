# Deferred language bindings

Language bindings are **out of scope** for the current C++ correctness
milestone. Keep any binding sources inside this directory, separated by
language. The former browser Dataset JavaScript API draft is preserved
under `js/`, including its WASM C++ adapter. It is not a supported
public API, build target or test dependency.

The browser's WebCodecs host transport lives beside its codec backend
at `src/codecs/av_webcodecs/webcodecs.mjs` because the real C++ WebAssembly codec backend
requires that minimal JavaScript bridge to invoke browser APIs.
That bridge must not grow Dataset logic or serialization helpers.

Do not start JavaScript or Python binding work until the core APIs and
runtime correctness gates have been reviewed.
