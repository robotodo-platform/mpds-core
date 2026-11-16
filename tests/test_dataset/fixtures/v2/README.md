# MPDS v2 golden producer

This is a standalone CMake project for the native MPDS writer. It also
registers `mpds_generate_golden_v2` when included in the existing MPDS
test build, avoiding a second copy of the mpds-core dependency graph.

From the mpds-core repository:

```sh
cmake --build build/tests --target mpds_generate_golden_v2
build/tests/mpds_generate_golden_v2
```

The producer reads `../dataset_expected.json` and writes
`../dataset_v2.mpds.mp4`. It uses `Dataset::create`, not a hand-built MP4
writer or a Python binding. It inherits the native project's dependency
versions and build configuration; no duplicate lockfile is maintained here.
