"""CuPy kernels for resident FP64 multipoles and angular projection."""

from functools import lru_cache
from importlib.resources import files

import numpy as np

_PROPAGATE_THREADS = None


@lru_cache(maxsize=1)
def _module():
    import cupy as cp

    return cp.RawModule(code=files(__package__).joinpath("_radial.cu").read_text(),
                        name_expressions=("radial_propagate<false>", "radial_propagate<true>"))


def propagate(r, host, core, er, et, k0, cutoffs, order, step, extrapolate, increments, xp):
    batch, energies, knots = er.shape
    shape = (batch, energies, order)
    a, b = (xp.empty(shape, dtype=xp.complex128) for _ in range(2))
    block = 32 if increments is None else 64
    if a.size > 2048:
        block = 128
    block = _PROPAGATE_THREADS or block
    dr, dt = increments if increments is not None else (er, et)
    args = (r, *(xp.ascontiguousarray(x) for x in (host, core, er, et, dr, dt, k0, cutoffs)),
            np.int32(a.size), np.int32(energies), np.int32(knots), np.int32(order),
            np.int32(r.strides[0]//r.itemsize), np.float64(step), np.int32(extrapolate), a, b)
    kernel = "radial_propagate<false>" if increments is None else "radial_propagate<true>"
    _module().get_function(kernel)(((a.size+block-1)//block,), (block,), args)
    return a, b


def project(a, b, mu, kh, xp):
    block = 128
    cos_angle = xp.ascontiguousarray(mu, dtype=xp.complex128)
    p, s = (xp.empty(mu.shape, dtype=xp.complex128) for _ in range(2))
    args = (a, b, cos_angle, xp.ascontiguousarray(kh), np.int32(mu.size), np.int32(mu.shape[-1]),
            np.int32(a.shape[-1]), p, s)
    _module().get_function("radial_project")(((mu.size+block-1)//block,), (block,), args)
    return p, s
