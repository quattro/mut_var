# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
"""
Cython hot path for mix-SQP: gradient, Hessian, objective, and line search.

The kernels use scipy.linalg.cython_blas with preallocated workspaces.
Buffer checks run before raw pointer access. Explicit arithmetic loops
release the GIL.

L must always be passed as a Fortran-order (column-major) float64 array.
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport log, sqrt
from libc.limits cimport INT_MAX
from scipy.linalg.cython_blas cimport dgemv, dsyrk

cnp.import_array()

DTYPE = np.float64


cdef void _check_buffers(cnp.ndarray L, cnp.ndarray x, cnp.ndarray w, double w_sum, cnp.ndarray q) except *:
    """Validate matrix dimensions, layout and workspace sizes before calling BLAS."""
    # The BLAS dimensions below are cast to signed C integers.
    if not (0 < L.shape[0] <= INT_MAX and 0 < L.shape[1] <= INT_MAX):
        raise ValueError("invalid BLAS dimensions")
    if not L.flags.f_contiguous or not L.flags.aligned:
        raise ValueError("L must be aligned and Fortran contiguous")
    if not (0 < w_sum < np.inf):
        raise ValueError("weight sum must be positive and finite")
    _check_vector(x, L.shape[1], False)
    _check_vector(w, L.shape[0], False)
    _check_vector(q, L.shape[0], True)


cdef void _check_vector(cnp.ndarray a, Py_ssize_t size, bint output) except *:
    """Check unit-stride BLAS vectors and require writable output storage."""
    if a.shape[0] != size or not a.flags.c_contiguous or not a.flags.aligned or (output and not a.flags.writeable):
        raise ValueError("invalid BLAS vector length, layout or writability")


def compute_grad_hess(
    cnp.ndarray[DTYPE_t, ndim=2] L not None,
    cnp.ndarray[DTYPE_t, ndim=1] x not None,
    cnp.ndarray[DTYPE_t, ndim=1] w not None,
    double w_sum,
    cnp.ndarray[DTYPE_t, ndim=1] g not None,
    cnp.ndarray[DTYPE_t, ndim=2] H not None,
    cnp.ndarray[DTYPE_t, ndim=1] q not None,
    cnp.ndarray[DTYPE_t, ndim=2] B not None,
):
    r"""Compute gradient and Hessian of the weighted nonneg-reformulated objective f̃.

    **Arguments:**

    - `L`: ``(n, m)`` Fortran-order likelihood matrix.
    - `x`: ``(m,)`` current nonneg weights.
    - `w`: ``(n,)`` per-row weights (nonneg).
    - `w_sum`: Scalar ``sum(w)``; used as the averaging denominator.
    - `g`: ``(m,)`` pre-allocated gradient output; overwritten in place.
    - `H`: ``(m, m)`` Fortran-order pre-allocated Hessian output; overwritten.
    - `q`: ``(n,)`` workspace; holds ``w / (Lx)`` after the call.
    - `B`: ``(n, m)`` Fortran-order workspace; holds ``sqrt(w)/(Lx) * L`` after call.

    **Returns:**

    - Nothing; ``g`` and ``H`` are updated in place.

    Gradient:  ``g_k = -(1/W) sum_j w_j L[j,k] / (Lx)[j] + 1``
    Hessian:   ``H_kl = (1/W) sum_j w_j L[j,k] L[j,l] / (Lx)[j]^2``
    where ``W = sum(w)``.

    **Raises:**

    - `ValueError` for invalid buffer dimensions, layout or total weight.
    """
    _check_buffers(L, x, w, w_sum, q)
    cdef int n = L.shape[0]
    cdef int m = L.shape[1]
    cdef int i, k
    _check_vector(g, m, True)
    if (H.shape[0] != m or H.shape[1] != m or B.shape[0] != n or B.shape[1] != m
            or not H.flags.f_contiguous or not B.flags.f_contiguous
            or not H.flags.behaved or not B.flags.behaved):
        raise ValueError("invalid Hessian or scratch matrix shape or layout")
    cdef double inv_W = 1.0 / w_sum
    cdef double neg_inv_W = -1.0 / w_sum
    cdef double one_d = 1.0
    cdef double zero_d = 0.0
    cdef int one_i = 1
    cdef double scale
    cdef char trans_N = b'N'
    cdef char trans_T = b'T'
    cdef char uplo_U = b'U'

    # q = L @ x  (Fortran-order L: leading dim = n)
    dgemv(&trans_N, &n, &m, &one_d, &L[0, 0], &n, &x[0], &one_i,
          &zero_d, &q[0], &one_i)

    # q <- 1/q  (holds 1/(Lx)_j temporarily; reused for both Hessian and gradient)
    with nogil:
        for i in range(n):
            q[i] = 1.0 / q[i]

    # B[i,k] = sqrt(w[i]) / (Lx)_i * L[i,k]
    # so that (B.T @ B)_{kl} = sum_j w_j L[j,k] L[j,l] / (Lx)_j^2
    with nogil:
        for i in range(n):
            scale = sqrt(w[i]) * q[i]
            for k in range(m):
                B[i, k] = scale * L[i, k]

    # H = (1/W) B.T @ B  via dsyrk (fills upper triangle only)
    dsyrk(&uplo_U, &trans_T, &m, &n, &inv_W, &B[0, 0], &n,
          &zero_d, &H[0, 0], &m)

    # Reflect upper triangle -> lower triangle (symmetrise)
    with nogil:
        for i in range(m):
            for k in range(i):
                H[i, k] = H[k, i]

    # Repurpose q for the gradient: q[i] <- w[i] / (Lx)_i  (multiply current 1/(Lx) by w[i])
    with nogil:
        for i in range(n):
            q[i] *= w[i]

    # g = -(1/W) L.T @ (w/(Lx)) + 1
    dgemv(&trans_T, &n, &m, &neg_inv_W, &L[0, 0], &n, &q[0], &one_i,
          &zero_d, &g[0], &one_i)
    with nogil:
        for k in range(m):
            g[k] += 1.0


def compute_objective(
    cnp.ndarray[DTYPE_t, ndim=2] L not None,
    cnp.ndarray[DTYPE_t, ndim=1] x not None,
    cnp.ndarray[DTYPE_t, ndim=1] w not None,
    double w_sum,
    cnp.ndarray[DTYPE_t, ndim=1] q not None,
) -> float:
    r"""Evaluate the weighted nonneg-reformulated objective f̃ at x.

    **Arguments:**

    - `L`: ``(n, m)`` Fortran-order likelihood matrix.
    - `x`: ``(m,)`` nonneg weights.
    - `w`: ``(n,)`` per-row weights (nonneg).
    - `w_sum`: Scalar ``sum(w)``; used as the averaging denominator.
    - `q`: ``(n,)`` workspace; overwritten with ``L @ x``.

    **Returns:**

    - ``f̃(x) = -(1/W) sum_j w_j log((Lx)_j) + sum_k x_k``

    **Raises:**

    - `ValueError` for invalid buffer dimensions, layout or total weight.
    """
    _check_buffers(L, x, w, w_sum, q)
    cdef int n = L.shape[0]
    cdef int m = L.shape[1]
    cdef double one_d = 1.0
    cdef double zero_d = 0.0
    cdef int one_i = 1
    cdef char trans_N = b'N'
    cdef double obj = 0.0
    cdef int i, k

    dgemv(&trans_N, &n, &m, &one_d, &L[0, 0], &n, &x[0], &one_i,
          &zero_d, &q[0], &one_i)

    with nogil:
        for i in range(n):
            obj -= w[i] * log(q[i])
        obj /= w_sum
        for k in range(m):
            obj += x[k]

    return obj


def line_search(
    cnp.ndarray[DTYPE_t, ndim=2] L not None,
    cnp.ndarray[DTYPE_t, ndim=1] x not None,
    cnp.ndarray[DTYPE_t, ndim=1] w not None,
    double w_sum,
    cnp.ndarray[DTYPE_t, ndim=1] p not None,
    double f0,
    cnp.ndarray[DTYPE_t, ndim=1] g not None,
    cnp.ndarray[DTYPE_t, ndim=1] q not None,
    cnp.ndarray[DTYPE_t, ndim=1] x_try not None,
    double alpha = 1.0,
    double rho = 0.5,
    double c = 1e-4,
    int max_iter = 50,
) -> float:
    r"""Armijo backtracking line search for the weighted nonneg-reformulated objective.

    **Arguments:**

    - `L`: ``(n, m)`` Fortran-order likelihood matrix.
    - `x`: ``(m,)`` current point.
    - `w`: ``(n,)`` per-row weights (nonneg).
    - `w_sum`: Scalar ``sum(w)``; averaging denominator.
    - `p`: ``(m,)`` search direction.
    - `f0`: Objective value at ``x``.
    - `g`: ``(m,)`` gradient at ``x``.
    - `q`: ``(n,)`` workspace.
    - `x_try`: ``(m,)`` workspace for trial point.
    - `alpha`: Initial step size (default 1.0).
    - `rho`: Step-size reduction factor (default 0.5).
    - `c`: Armijo sufficient-decrease constant (default 1e-4).
    - `max_iter`: Maximum backtracking iterations (default 50).

    **Returns:**

    - The accepted step size. After exhausting the trials, return the next
      reduced step, which has not been evaluated.

    **Raises:**

    - `ValueError` for invalid buffer dimensions, layout or total weight.
    """
    _check_buffers(L, x, w, w_sum, q)
    cdef int n = L.shape[0]
    cdef int m = L.shape[1]
    _check_vector(p, m, False)
    _check_vector(g, m, False)
    _check_vector(x_try, m, True)
    cdef double gTp = 0.0
    cdef double f_try, qi_val
    cdef int i, k, _iter
    cdef int one_i = 1
    cdef double one_d = 1.0
    cdef double zero_d = 0.0
    cdef char trans_N = b'N'

    with nogil:
        for k in range(m):
            gTp += g[k] * p[k]

    for _iter in range(max_iter):
        with nogil:
            for k in range(m):
                x_try[k] = x[k] + alpha * p[k]
                if x_try[k] < 0.0:
                    x_try[k] = 0.0

        dgemv(&trans_N, &n, &m, &one_d, &L[0, 0], &n, &x_try[0], &one_i,
              &zero_d, &q[0], &one_i)

        f_try = 0.0
        with nogil:
            for i in range(n):
                qi_val = q[i]
                if qi_val <= 0.0:
                    qi_val = 1e-300
                f_try -= w[i] * log(qi_val)
            f_try /= w_sum
            for k in range(m):
                f_try += x_try[k]

        if f_try <= f0 + c * alpha * gTp:
            return alpha

        alpha *= rho

    return alpha
