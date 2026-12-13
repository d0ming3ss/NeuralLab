"""Training infrastructure shared by all backends.

This package must not import `nnlab.numpy_nn`, `nnlab.backends` or any deep
learning framework (`tests/test_boundaries.py`). Submodules are deliberately
not imported here, so importing the package does not import NumPy: a future
entry point can set BLAS thread variables first.
"""
