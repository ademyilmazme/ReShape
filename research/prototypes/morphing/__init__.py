"""Mode 3 morphing prototype (Gaun 2014 style B-spline morphing). Research code, not production."""

import os

# Small dense factorisations are much faster single-threaded (BLAS oversubscription on loaded
# machines made 0.01 s SVDs take seconds). Effective only if set before NumPy is first imported.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
