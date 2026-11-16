# MPDS v1 golden producer

Run `pixi run generate` from this directory to regenerate
`../dataset_v1.mpds.mp4`.

The generator archives the original `mpds-python` v0 implementation at
`b822c3bc85b86bdb1b8fad120084d5cae7e5b73c` from the sibling
`mpds-python` Git checkout. Set `MPDS_V0_REPO` to override its location.
This avoids an unauthenticated fetch from the restricted historical repository.
The Pixi environment pins Python, PyAV, NumPy and serialization dependencies.
The generator does **not** import the current installed MPDS implementation.

The input is `../dataset_expected.json`; regenerating is an explicit
maintenance operation, never part of the test suite.
