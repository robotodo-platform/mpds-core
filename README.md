# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development tools and build the Conda packages:

```sh
pixi install --locked
pixi run build
```

The recipe owns the native dependencies and builds both variants. The default
variant uses GStreamer from conda-forge; the portable variant uses the
`mpds-gst-devel` SDK from the development channel. See [Release](#release)
for the build requirements.

The `toolchain` variant defaults to `conda`. To use the system compiler
instead, select it explicitly (for example, inside a manylinux container):

```sh
pixi run build --variant toolchain=system
```

Both runtime variants use the selected toolchain for GPAC, MPDS core, and
consumer tests. Conda builds use the dependency-resolved sysroot. System
builds use the native toolchain's libc baseline and must be built on a
suitable target system.

The Conda recipe builds MPDS core once and produces `mpds-core` (runtime)
and `mpds-core-devel` (headers, static library, CMake metadata). The
development output depends on the exact matching runtime build and the
matching nlohmann/json headers from conda-forge. The portable variant depends
on the matching `mpds-gst` runtime. Core uses the standard prefix layout;
`mpds-gst` and `mpds-gst-devel` install the runtime and build-time SDK under
`$PREFIX/opt/mpds-gst`. Core prefers this SDK when present, otherwise using
the ordinary GStreamer installation.
Optional GStreamer plugins requiring system OpenSSL are outside the v1a0
baseline; see the known issues in `mpds-gst`.

The native MPDS core library uses relative library search paths, preferring
`$ORIGIN/../opt/mpds-gst/lib` over `$ORIGIN` on Linux. GStreamer discovers its
plugins and scanner from its own installation; consuming languages need no
GStreamer bootstrap.

The build runs the consumer tests for each variant.

The same CMake/CTest project can run in any environment with the installed
library and test tools. See [tests/README.md](tests/README.md).

## Release

Build the release `.conda` packages in `dist/` without uploading them. The
portable Linux package must be built with the system toolchain in a
manylinux 2.28 environment. Validate the final wheel with auditwheel.
The recipe builds its pinned GPAC dependency first,
uses nlohmann/json from conda-forge, and builds the default and
portable variants of both core outputs in the same indexed output directory:

```sh
pixi run build --variant toolchain=system
```

Distributable package versions are derived from Git history and tags by
`vcs-versioning` and passed as a required Rattler-build variant. The build
number is the Unix timestamp at the start of the build, shared by all
outputs to avoid overwriting local packages.

Rattler-build installs each generated runtime/development package pair into
an isolated test environment and runs the standalone consumer tests as part of
the build. CI invokes the same task on Linux x86-64 and AArch64 before uploading
the artifacts. The artifacts contain only `mpds-core` and `mpds-core-devel`.
GPAC is an internal build dependency.

To publish, create a GitHub release with a version tag (e.g. `v0.1.0a0`
for a prerelease or `v0.1.0` for a stable release). The Release workflow
builds and tests both architectures, then uploads the resulting packages
using the `conda` environment. Prereleases publish to `dev`; stable releases
publish to `main`. Run CI manually for build and test only.
