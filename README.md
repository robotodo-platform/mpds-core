# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development environment with `mpds-core` installed in `.pixi/envs/default/`:

```sh
pixi install --locked
```

The default environment uses GStreamer from conda-forge. The `portable`
environment uses the local `../mpds-gst` Conda package, which supplies the
upstream Cerbero SDK:

```sh
pixi shell -e portable
```

The portable `mpds-core` Conda package depends on `mpds-gst`. Conda installs
both packages into the standard prefix: `include/mpds` provides the C++
headers, `lib/libmpds_core.so` provides the shared library, and `mpds-gst`
supplies GStreamer libraries, plugins, helpers and license files. Neither
Conda package contains a redundant runtime tarball.

The native MPDS core library configures plugin and scanner discovery relative
to its own location; consuming languages need no GStreamer bootstrap.

After setup, build the tests in `build/tests/` and run them:

```sh
pixi run test
```

## Release

Build a release `.conda` package in `dist/` without uploading it:

```sh
pixi build --clean --output-dir dist
```
