# mpds-core

Prerequisite: Pixi. Run all commands from the repository root.

## Development

Set up the development environment with `mpds-core` installed in `.pixi/envs/default/`:

```sh
pixi install --locked
```

After setup, build the tests in `build/tests/` and run them:

```sh
pixi run test
```

## Release

Build a release `.conda` package in `dist/` without uploading it:

```sh
pixi build --clean --output-dir dist
```
