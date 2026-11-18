# MPDS Header and Datatype Protocol

Status: **mandatory** for mpds-core and the mpds-python Cython declarations mirroring its public API.

All mpds-core development notes, audits and protocol updates live under `mpds-core/docs/_internal/`, **not** in `workspaces/devdocs/` or a new source directory.

## Header consistency rules

1. Each header owns one coherent public responsibility. Every runtime datatype owns its matching `*Spec` in the same header/implementation pair. Dataset-level schema belongs in `dataset/spec.*`.
2. Compile each public header independently. Include direct dependencies without relying on unrelated transitive includes or mid-header circular-include workarounds. Check peer headers for consistent names, ownership and error semantics.
3. A public datatype contract must not dictate storage or backend implementation. No GStreamer/WebCodecs/Python details in generic datatype headers.
4. Avoid redundant helper hierarchies and forwarding wrappers. `CommonDataSpec` and `FixedDataSpec` are **not permitted**.
5. Do not treat `empty()` as absent. Use `std::optional` where a field can genuinely be omitted, including JSON `user_data`; preserve explicit empty strings, shapes and JSON null.
6. **Ask before adding a source/header file**, specifying path, ownership, consumers and justification. Only `datatypes/common.*`, `datatypes/object.*` and the already existing datatype pairs have been explicitly approved. `datatypes/type.*`, `datatypes/spec.*`, `datatypes/value.*` are forbidden.
7. Public API/ABI or wire-format changes must be explicitly approved first. Coordinate approved changes through both core and Python, and validate native plus applicable backend targets.
8. Tests verify observable protocol behavior, not implementation names, registration internals or golden codec payloads. Include ownership/lifetime, type validation, device handling and round-trips.

## Authoritative header ownership

| Public header | Responsibility |
| --- | --- |
| `datatypes/buffer.hpp` | Read-only owning Buffer, Bytes, device-memory lifetime and CUDA stream descriptors |
| `datatypes/scalar.hpp` | `DataType` enum/name mapping, `Scalar`, `ScalarSpec` |
| `datatypes/tensor.hpp` | Abstract `Tensor` contract, DLPack factories/import/export and `TensorSpec` |
| `datatypes/image.hpp` | `ImageFormat`, abstract `Image`, concrete `TensorImage`, `ImageSpec` |
| `datatypes/object.hpp` | `Object`, currently the JSON type alias |
| `datatypes/common.hpp` | `Value`, `cast_value`, shared tensor/image shape parsing helpers |
| `dataset/spec.hpp` | `DataSpec`, `DatasetVersion`, `DatasetSpecV1/V2`, legacy column options, dataset-level validation |
| `device.hpp` | `DeviceType` and `Device` |
| `utils/fraction.hpp` | Exact rational type and arithmetic |

Implementation ownership matches these files: `src/datatypes/scalar.cpp` owns `DataType` names and `ScalarSpec`; `tensor.cpp` owns tensor factories and a **private** DLPack-backed implementation; `image.cpp` owns Image and ImageSpec behavior; `common.cpp` owns shape parsing and `cast_value`; `src/dataset/spec.cpp` owns dataset/legacy format parsing. `object.cpp` is permitted but unnecessary while `Object` has no methods.

## Datatype contracts

- **Scalar:** `ScalarSpec` requires a datatype on construction, with **no scalar-type default**. `ScalarSpec{}` is invalid. `DatasetSpecV2` explicitly chooses `Fraction` for its index; this is a dataset decision, not a general scalar default.
- **Tensor and Image:** both are abstract interfaces. Their runtime `Value` alternatives are `std::shared_ptr<const Tensor>` and `std::shared_ptr<const Image>`. No concrete tensor storage state appears in the public `Tensor` class.
- **Tensor:** `view()`, `stream()`, `to_dlpack()`, `to_cpu()`, `from_buffer()`, `from_dlpack()` and `cast()` form the storage-neutral API. Buffer and external DLPack ownership remain valid after the original producer is released. Zero-copy CPU views and explicit CUDA transfers are part of the contract. No implicit device transfer occurs during decoding or casting.
- **Casting:** Identity `Tensor::cast` and `Image::cast` must return the original object/owner, never export and reimport DLPack. An owned Tensor-to-Image cast retains the original Tensor directly, and the reverse conversion returns that Tensor unchanged. Borrowed `const Tensor&` conversion may export an owning DLPack descriptor to ensure independent lifetime, but must not copy the underlying bytes. Do not add lazy Tensor caches to Image implementations.
- **Image:** the public enum is `ImageFormat`, its accessor is `format()`, and `Image::tensor()` returns a shared Tensor interface. Backend-specific Image implementations remain free to own their native allocations.
- **Specs:** `ScalarSpec`, `TensorSpec`, `ImageSpec` are independent, with no shared base class. The tensor/image spec types are aggregates whose `type` is a compile-time constant. Each may independently hold optional `user_data`. `DataSpec` is their existing `std::variant`.
- **V2 metadata:** image schema key is **`"format"`**, never `"pixel_format"`; the wire values (for example, `"rgb24"`) are preserved. Legacy V1 `image.mode` is still recognized for import. Backend-specific GStreamer option `pixel_format` is separate from the dataset wire schema.
- **Python:** Cython declarations mirror public C++ signatures. Python Tensor and Image wrappers both hold shared native interfaces. DLPack import/export must retain Python-owned resources and safely translate native exceptions.

## Change checklist

Before completing any public header edit: verify direct includes and all peer declarations; update its matching `.cpp`; migrate codec and Dataset consumers; migrate Python declarations and wrappers; update metadata documentation and relevant fixtures; run independent-header compilation, native tests and Python tests; report unavailable platform validation honestly. Avoid new source files unless specifically approved.
