# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development environment with `mpds-core` installed in `.pixi/envs/default/`:

```sh
pixi install --locked
```

The default environment uses GStreamer from conda-forge. The `portable`
build uses `mpds-gst-devel` from the configured development channel to compile
against the upstream Cerbero SDK:

```sh
pixi shell -e portable
```

The Conda recipe builds MPDS core once and produces `mpds-core` (runtime)
and `mpds-core-devel` (headers, static library, CMake metadata). The
development output depends on the exact matching runtime build. The portable
variant bundles GStreamer shared libraries, plugins, plugin scanner and their
native dependencies supplied by the SDK directly into `mpds-core`; consumers
do **not** need to install `mpds-gst` separately. The runtime package has no
Conda runtime dependencies. `mpds-gst-devel` is needed only while building.
Optional GStreamer plugins requiring system OpenSSL are outside the v1a0
baseline; see the known issues in `mpds-gst`.

The native MPDS core library configures plugin and scanner discovery relative
to its own location; consuming languages need no GStreamer bootstrap.

After setup, build the tests in `build/tests/` and run them:

```sh
pixi run test
```

## Release

Build the release `.conda` packages in `dist/` without uploading them. The
portable Linux package must be built in a manylinux 2.28 environment to
preserve the minimum glibc version. The recipes explicitly select the 2.28
sysroot through `variants.yaml`; this does not replace validating the final
wheel with auditwheel. The recipe builds its pinned GPAC and jsoncons dependencies first, then
builds the two core outputs using the same indexed output directory:

```sh
pixi run -e packaging package
```
