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
- `fixtures/`: reusable data for tests, such as MP4 and MessagePack files.
- `scripts/` (project root): FFprobe and browser transport helpers, not
  independently discovered C++ tests.
- `test_codecs/test_av_webcodecs/`: C++ fixtures built by the standalone
  Emscripten test project.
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
