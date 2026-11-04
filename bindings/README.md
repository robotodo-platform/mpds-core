# Language bindings

The initial native Python proof of concept lives in `python/module.cpp`.
The nanobind extension exposes `Dataset.create/open/write/read/close`,
`TensorImage` from NumPy-compatible arrays, and `Image.tensor()` as a
read-only array. It uses the native C++ Dataset and codecs, with no separate
Python engine or V1 compatibility layer.

Use the project-wide Pixi development workflow:

```sh
pixi install
pixi run build
```

Create or open any Python notebook under the gitignored `workspaces/`
directory in VS Code, selecting a kernel using the Pixi Python interpreter.
The notebook kernel itself is managed separately from MPDS dependencies.
Run `pixi run test` for native/binding integration tests. The build does not
manage users' notebooks.

The Python module and demo are only an x86/Linux-native proof of concept, not
a wheel or a replacement for `../mpds-python`. See the
[Python binding report](../docs/_internal/reports/python-dataset-bindings.md)
for the remaining scope and integration gates.

The browser's WebCodecs host transport lives beside its codec backend
at `src/codecs/av_webcodecs/webcodecs.mjs` because the real C++ WebAssembly codec backend
requires that minimal JavaScript bridge to invoke browser APIs.
That bridge must not grow Dataset logic or serialization helpers.

The browser WebCodecs bridge is not a Dataset binding. Do not add JavaScript
Dataset APIs.
