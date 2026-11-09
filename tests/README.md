# Tests

Test directories mirror the owning component under `src/` and use the
`_test` suffix, including `dataset_test/` and `spec_test/` for top-level
source files. Test source files also use the `_test` suffix. Tests spanning
several components live with the component whose contract they verify.

- `codecs_test/`: native GStreamer, browser WebCodecs, and common codec tests
- `container_test/`: MP4 tracks, I/O and interoperability
- `datatypes_test/`, `utils_test/`: focused component tests
- `dataset_test/`, `spec_test/`: top-level Dataset and schema tests
- `bindings/python/tests/` (outside this directory): Python binding tests
- `support/`: shared test-only helpers (not production abstractions)
- `fixtures/`: reusable input data

CTest executable names are stable despite source-file moves. CTest labels
classify execution environments rather than introducing separate test trees:

```sh
ctest --test-dir build -L unit --output-on-failure
ctest --test-dir build -L integration --output-on-failure
ctest --test-dir build -L hardware --output-on-failure
ctest --test-dir build -L browser --output-on-failure
```

Platform-specific tests are registered only when their CMake dependencies
and options are enabled; an empty label selection does not validate that
platform. GStreamer codec tests still use one executable with explicit
hardware subcommands where a separate binary would duplicate fixtures.
