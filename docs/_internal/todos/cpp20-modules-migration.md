# Proposal: Replace the C++ header/source API with C++20 modules

**Priority:** P2 — structural/build-system improvement; not a P0 blocker.
**Status:** TODO / evaluation complete — 10 November 2026. No implementation authorized.

## Goal

Replace the public `.hpp` API and ordinary C++ translation units with C++20
named modules. Remove `include/` once downstream consumers have migrated.

## Required source organization

- Keep the existing `src/` directory hierarchy as the canonical layout. Do
  not flatten it, rename its directories, or introduce another hierarchy.
- Keep implementation ownership where it is today. The current `src/` tree
  is the reference layout.
- Use `.cppm` for C++ module interface units and implementation units, as
  requested. Keep non-C++ assets such as `webcodecs.mjs` unchanged.
- Move public declarations currently under `include/mpds/` into the matching
  modules in `src/`; remove `include/` after all in-tree and downstream
  consumers have migrated.
- Do not create one module per class or mechanically preserve every header as
  a separate module. Fold private declarations into their owning module where
  practical; retain separate units only for real module/dependency boundaries.
- Preserve the existing C++ namespaces and runtime/API semantics.
- Do not retain a parallel public header API or add forwarding headers.

## Integration and packaging gates

### Native C++ / GStreamer

- Build and test the native GStreamer configuration, including CUDA-enabled
  compilation where available.
- Keep GStreamer and GPAC C headers in global module fragments or private
  implementation units; do not export third-party implementation details.
- Validate an installed CMake package from a separate consumer project using
  `find_package()` and `import`.
- Export public module file sets and module metadata. Install BMI artifacts
  only as appropriate for the selected compiler/toolchain; do not assume BMIs
  are portable between compilers or compiler versions.

### Downstream consumers: `mpds-python` and `mpds-js`

Language bindings and their distributable packages are owned by their
respective projects, not by `mpds-core`:

- `mpds-python` owns the nanobind/Cython integration, Python API, stubs,
  wheels, and Python runtime dependency packaging.
- `mpds-js` owns the Emscripten build, WebCodecs integration, JavaScript API,
  generated `.mjs`/`.wasm` artifacts, browser tests, and npm package.
- `mpds-core` owns the C++ library and its CMake package. It must expose a
  clean consumable interface to both downstream projects, without building
  or packaging their bindings.

Validate downstream integration in those repositories after the core module
package is consumable. Do not add Python or browser distribution targets to
the core CMake project.

The standalone Emscripten module probe passed with CMake 4.4.4 and Emscripten
6.0.13. An implementation `.cppm` needed `LANGUAGE CXX` to avoid Clang
treating it as an interface unit. This is useful evidence for `mpds-js`, not a
requirement to add an Emscripten product target to `mpds-core`.

## Build-system prerequisites

- Raise the CMake minimum from 3.20 to at least 3.28 for native C++ module
  dependency scanning and CMake module file sets.
- Pin/document the supported native toolchain. The Emscripten toolchain is
  owned and validated by `mpds-js`.
- Use CMake's `CXX_MODULES` file sets and module-aware install/export support;
  do not introduce custom BMI dependency or build-order scripts.
- Keep native runtime packaging (GStreamer/GPAC) and browser/WASM packaging as
  separate concerns.

## Acceptance criteria

- Existing `src/` hierarchy is retained.
- No public `include/` tree or duplicate header API remains.
- Native GStreamer build and tests pass.
- `mpds-python` can consume the installed module package and its Python
  integration tests pass.
- `mpds-js` can consume/build the core with its Emscripten toolchain and its
  real-browser WebCodecs tests pass.
- A clean external CMake consumer can install/find/import the modules.
- Native and browser packages contain only their required runtime artifacts,
  with no build-tree or developer-environment absolute paths.

**Out of scope:** changing codec, Dataset, MP4, GStreamer, or WebCodecs
behavior; redesigning the `src/` hierarchy; adding a JavaScript Dataset API as
part of the module migration.
