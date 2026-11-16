# C++ source tests

`tests/` mirrors `src/` using `test_<component>/` directories and
`test_<name>.cpp` files (including nested `test_<backend>/` directories).
Only C++ test sources follow this discovery convention. Language-binding tests
belong to their independent `mpds-python` and `mpds-js` repositories.

CMake discovers all `test_*/test_*.cpp` files recursively using
`GLOB_RECURSE CONFIGURE_DEPENDS`. Adding/removing a standalone test file
requires **no CMake edit**. Each file defines `void test_main(int, char**)`
and becomes one CTest executable. A shared `support/main.cpp` entry point
converts only `mpds::UnsupportedError` to skip exit code 77; CTest uses
`SKIP_RETURN_CODE 77`. Other exceptions and assertion failures still fail.
CTest enumerates the executables automatically, not individual assertions.

- `support/`: reusable C++ test-only helpers; not standalone tests.
- `test_dataset/fixtures/`: the two versioned MPDS datasets and one
  independent logical ground-truth manifest. Each writer has its own
  generation project (`v1/pixi.toml`, `v2/CMakeLists.txt`); generators are
  never run by CTest.
- `test_container/fixtures/`: shared multi-codec MP4 input and its
  generation script. Container, codec, and JSON integration tests consume
  this same file; it is not an MPDS Dataset golden fixture.
- ArrayCodec has one standalone encode/decode roundtrip in
  `test_codecs/test_data_arraycodec/test_protocol.cpp`, without a fixture or Dataset setup.
- `test_codecs/test_av_webcodecs/`: C++ WASM fixtures compiled by the standalone
  Emscripten test project; browser runtime tests are not registered here.
- `test_codecs/test_av_gstreamer/`: GStreamer-specific C++ tests; hardware
  modes are gated by backend capabilities and opt-in hardware options.

Run registered native tests:

```sh
ctest --test-dir build/tests --output-on-failure
ctest --test-dir build/tests -L unit --output-on-failure
ctest --test-dir build/tests -L integration --output-on-failure
ctest --test-dir build/tests -L hardware --output-on-failure
```

The CMake Tools extension exposes these CTest entries in VS Code's
Testing panel. Test programs use standard assertions, and CMake explicitly
keeps assertions enabled even for Release test builds.
