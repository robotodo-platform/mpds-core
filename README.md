# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development environment with `mpds-core` installed in `.pixi/envs/default/`:

```sh
pixi install --locked
```

The default environment uses GStreamer from conda-forge. The `portable`
environment uses the local `../mpds-gst` Conda package, which supplies the
upstream Cerbero SDK and its original runtime archive:

```sh
pixi shell -e portable
```

The portable `mpds-core` Conda build combines the `mpds-gst` runtime with
`libmpds_core` and exports a language-independent archive at
`share/mpds-core/portable-runtime.tar.gz`. It includes runtime libraries,
plugins, helpers, data and license files, but no development headers or static
archives.
The development SDK remains available through the Conda build environment.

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
