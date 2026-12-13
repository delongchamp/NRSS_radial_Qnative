"""CuPy kernels for resident FP64 multipoles and angular projection."""

from functools import lru_cache
from importlib.resources import files

import numpy as np

_PROPAGATE_THREADS = None


def maxwell_tiles(shape, material_count, knots, q_chunk, chi_count, order, scratch_bytes):
    """Select CUDA Maxwell tile caps against estimated temporary array storage."""
    cases, energies, q_count = shape
    # Radial contrasts, reductions and multipoles are live across q tiles.
    radial_bytes = knots * (224 + 24*material_count) + 34*(order or 512) + 128
    angular_bytes = 160 + 24*chi_count
    if q_chunk is None:
        q_chunk = max(1, (scratch_bytes - radial_bytes)//angular_bytes)
    q_chunk = min(q_count, q_chunk)
    pairs = scratch_bytes//(radial_bytes + angular_bytes*q_chunk)
    if pairs < 1:
        raise MemoryError("scratch_bytes is too small for one CUDA Maxwell tile")
    if 1 < energies < 16 and pairs >= energies:
        batch_chunk = min(cases, 1024//energies, pairs//energies)
        energy_chunk = energies
    else:
        batch_chunk = min(cases, 800 if energies == 1 else 16, pairs)
        energy_chunk = min(energies, 64, pairs//batch_chunk)
    return batch_chunk, energy_chunk, q_chunk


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


@lru_cache(maxsize=1)
def _extrapolate_response():
    import cupy as cp

    return cp.ElementwiseKernel("complex128 fine, complex128 coarse", "complex128 out",
                               "out = fine + (fine - coarse)/15.0", "extrapolate_radial_response")


def response(r, host, core, er, et, k0, cutoffs, order, step, extrapolate, xp):
    batch, energies, knots = er.shape
    shape = (batch, energies, order)
    count = batch*energies*order
    kernel = _module().get_function("radial_response")
    fields = tuple(xp.ascontiguousarray(x) for x in (r, host, core, er, et, k0, cutoffs))
    sizes = tuple(map(np.int32, (count, energies, knots, order)))
    grid, block = ((count+63)//64,), (64,)
    coeff = xp.empty((2, *shape), dtype=xp.complex128)
    weights = xp.empty((3, knots, *shape), dtype=xp.complex128)
    kernel(grid, block, (*fields, *sizes, np.float64(step), coeff, weights))
    if extrapolate and knots > 1:
        coarse = xp.empty_like(coeff)
        coarse_weights = xp.empty_like(weights)
        kernel(grid, block, (*fields, *sizes, np.float64(2*step), coarse, coarse_weights))
        combine = _extrapolate_response()
        combine(coeff, coarse, coeff)
        combine(weights, coarse_weights, weights)
    return coeff, weights.transpose(0, 2, 3, 4, 1)


def project(a, b, mu, kh, xp):
    block = 128
    cos_angle = xp.ascontiguousarray(mu, dtype=xp.complex128)
    p, s = (xp.empty(mu.shape, dtype=xp.complex128) for _ in range(2))
    args = (a, b, cos_angle, xp.ascontiguousarray(kh), np.int32(mu.size), np.int32(mu.shape[-1]),
            np.int32(a.shape[-1]), p, s)
    _module().get_function("radial_project")(((mu.size+block-1)//block,), (block,), args)
    return p, s
