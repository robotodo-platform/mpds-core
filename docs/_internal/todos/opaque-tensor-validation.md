# TODO: Validate codec-specific opaque tensor values against TensorSpec

Native Tensor values are checked by TensorSpec::validate(const Tensor&) for
declared shape and numeric element dtype. In mpds-python, DLPack-compatible
tensor values (including NumPy arrays) are automatically converted to native
Tensor before Dataset.write(), regardless of whether the selected encoder is
the native ArrayCodec or a registered Python codec.

User-defined codecs may accept non-DLPack Python values for tensor columns and
carry them as opaque std::any; these values still cannot receive native
TensorSpec validation. Do not duplicate schema parsing or shape/dtype checks
in Python, or add implicit device transfers. Revisit only if there is a proven
need for a custom representation that carries typed tensor metadata.

Also reconcile tensor element-type vocabulary: fraction, string, and bytes
are currently valid DataType names, but not DLPack numeric element types.
Keep that semantic decision separate from runtime shape/dtype validation.
