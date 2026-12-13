"""Coherent radial Born quadrature with an analytic homogeneous core."""

import numpy as np


class BornQuadrature:
    def __init__(self, xp, order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        self.nodes = xp.asarray((1 + nodes) / 2)
        self.weights = xp.asarray(weights / 2)
        self.upload_bytes = self.nodes.nbytes + self.weights.nbytes if xp is not np else 0

    def amplitudes(self, r, core, scalar, anisotropy, k0, mu, qh, xp, *, energy_independent=False):
        width = xp.diff(r, axis=-1)[:, :, None]
        radius = r[:, :-1, None] + width * self.nodes
        measure = radius**2 * width * self.weights
        scalar = scalar[..., :-1, None] + xp.diff(scalar, axis=-1)[..., None] * self.nodes
        anisotropy = anisotropy[..., :-1, None] + xp.diff(anisotropy, axis=-1)[..., None] * self.nodes
        if energy_independent:
            z = radius[:, :, :, None] * qh[None, None, None, :]
            contraction = "berk,brkq->beq"
        else:
            z = radius[:, None, :, :, None] * qh[:, :, None, None, :]
            contraction = "berk,berkq->beq"
        j0, j2 = _bessel(z, xp)
        f0 = xp.einsum(contraction, scalar * measure[:, None], j0)
        f2 = -xp.einsum(contraction, anisotropy * measure[:, None], j2)
        radius0 = r[:, :1, None]
        f0 += core[..., None] * radius0**3 * _j1_over_z(qh * radius0, xp)
        f0 *= k0[None, :, None]**2
        f2 *= k0[None, :, None]**2
        return mu * f0 + (3 + mu) * f2 / 4, f0 - f2 / 2


def _bessel(z, xp):
    small = abs(z) < 0.25
    x = xp.where(small, 1, z)
    y = z*z
    sinc = xp.sin(x) / x
    j0 = xp.where(small, 1 + y * (-1/6 + y * (1/120 + y * (-1/5040 + y * (1/362880 - y/39916800)))), sinc)
    j2 = xp.where(small, y * (1/15 + y * (-1/210 + y * (1/7560 + y * (-1/498960 + y/51891840)))),
                  (3/x**2 - 1) * sinc - 3*xp.cos(x)/x**2)
    return j0, j2


def _j1_over_z(z, xp):
    small = abs(z) < 0.25
    x = xp.where(small, 1, z)
    y = z*z
    return xp.where(small, 1/3 + y * (-1/30 + y * (1/840 + y * (-1/45360 + y * (1/3991680 - y/518918400)))),
                    (xp.sin(x)/x - xp.cos(x))/x**2)
