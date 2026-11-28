# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development environment with `mpds-core` installed in `.pixi/envs/default/`:

```sh
pixi install --locked
```

Pixi's source-package backend currently cannot resolve the GPAC sibling output
through the staging recipe (`pin_subpackage`). Use the standalone packaging
task below to build and test the Conda packages until that backend limitation
is resolved.

The default environment uses GStreamer from conda-forge. The `portable`
build uses `mpds-gst-devel` from the configured development channel to compile
against the upstream Cerbero SDK:

```sh
pixi shell -e portable
```

The Conda recipe builds MPDS core once and produces `mpds-core` (runtime)
and `mpds-core-devel` (headers, static library, CMake metadata). The
development output depends on the exact matching runtime build and the
matching nlohmann/json headers from conda-forge. The portable
variant bundles GStreamer shared libraries, plugins, plugin scanner and their
native dependencies supplied by the SDK directly into `mpds-core`; consumers
do **not** need to install `mpds-gst` separately. The runtime package has no
Conda runtime package dependencies apart from the platform's glibc constraint.
`mpds-gst-devel` is needed only while building and testing.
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
wheel with auditwheel. The recipe builds its pinned GPAC dependency first,
uses nlohmann/json from conda-forge, and builds and tests the default and
portable variants of both core outputs in the same indexed output directory:

```sh
pixi run -e packaging package
```

CI performs this build on Linux x86-64 and AArch64. The CI artifacts contain
only `mpds-core` and `mpds-core-devel`; GPAC is an internal build dependency
and is not published. To publish, manually run the **Publish Conda packages**
workflow with the ID of a successful CI run on `main` and select the `dev` or `main`
label. The workflow uses the existing `conda` environment and reuses the
tested CI artifacts without rebuilding them.
