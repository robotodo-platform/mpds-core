# C++ consumer tests and benchmarks

The tests form a standalone CMake consumer project. They exercise the public
API under `include/mpds/` through the installed `mpds_core::mpds_core` target.
Run them in an environment containing the MPDS development package and its
runtime dependencies, CMake, Ninja, and a C/C++ toolchain.

```sh
cd tests
cmake --workflow --preset test --fresh
```

The Conda recipe runs this same consumer suite against each installed package
pair during `pixi run build`.

Benchmarks use the same consumer project, with their own `main()` functions
under `benchmark_<component>/benchmark_<name>.cpp`. In an environment with
the installed core and toolchain, run from `tests/`:

```sh
cmake --workflow --preset benchmark --fresh
```

The benchmark preset builds in Release mode under `build/benchmark/` and
runs only benchmarks. The ordinary test preset neither builds nor runs them.

Group tests by public API component using `test_<component>/` directories and
`test_<name>.cpp` files. Use the installed MPDS headers and assert behavior
observable through the public API. Video integration tests use the installed
library's runtime codecs. Language-binding tests belong to the independent
`mpds-python` and `mpds-js` repositories.

CMake discovers all `test_*/test_*.cpp` files recursively using
`GLOB_RECURSE CONFIGURE_DEPENDS`. Adding/removing a standalone test file
requires **no CMake edit**. Each file defines `void test_main(int, char**)`
and becomes one CTest executable. A shared `support/main.cpp` entry point
converts only `mpds::UnsupportedError` to skip exit code 77; CTest uses
`SKIP_RETURN_CODE 77`. Other exceptions and assertion failures still fail.
CTest enumerates the executables automatically, not individual assertions.

- `support/`: shared C++ test helpers.
- `test_dataset/fixtures/`: the two versioned MPDS datasets and one
  independent logical ground-truth manifest. Each writer has its own
  generation project (`v1/pixi.toml`, `v2/CMakeLists.txt`); generators are
  never run by CTest.
- `test_container/fixtures/`: shared multi-codec MP4 input for the container
  API tests and its generation script.
- ArrayCodec has one standalone encode/decode roundtrip in
  `test_codecs/test_data_arraycodec/test_protocol.cpp`, without a fixture or Dataset setup.

Run registered native tests:

```sh
ctest --test-dir tests/build --output-on-failure
ctest --test-dir tests/build -L unit --output-on-failure
ctest --test-dir tests/build -L integration --output-on-failure
```

The CMake Tools extension exposes these CTest entries in VS Code's
Testing panel. Test programs use standard assertions, and CMake explicitly
keeps assertions enabled even for Release test builds.
