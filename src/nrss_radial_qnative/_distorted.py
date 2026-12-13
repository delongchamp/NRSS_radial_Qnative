"""Reusable CPU sensitivities for verified identical radial baselines."""

from dataclasses import dataclass
from hashlib import blake2b
from weakref import ref

import numpy as np


_BASELINE_FIELDS = ("phi", "core_phi", "exterior_phi", "r_nm")


def baseline_keys(data, optics):
    calibration = blake2b(repr((data["material_ids"], data["density_mode"])).encode(), digest_size=32)
    for table in optics:
        for values in table:
            calibration.update(values)
    keys = []
    for i in range(len(data["case_ids"])):
        digest = calibration.copy()
        for name in _BASELINE_FIELDS:
            field = data[name]
            array = field if name == "r_nm" and field.ndim == 1 else field[i]
            digest.update(repr(array.shape).encode())
            digest.update(array)
        keys.append(digest.digest())
    return tuple(keys)


@dataclass(frozen=True)
class DistortedPlan:
    """Immutable FP64 CPU plan tied to optics, the isotropic baseline and solver controls."""

    _source: ref
    _generation: int
    _keys: tuple[bytes, ...]
    _energy: tuple[float, ...]
    _settings: tuple
    _coefficients: np.ndarray
    _weights: np.ndarray

    @property
    def nbytes(self) -> int:
        return self._coefficients.nbytes + self._weights.nbytes

    def _case_order(self, morphology, energy, settings):
        if self._source() is morphology and morphology._version != self._generation:
            raise ValueError("distorted plan is invalid after morphology mutation; rebuild it")
        if self._energy != tuple(energy) or self._settings != settings:
            raise ValueError("distorted plan requires its original energy, geometry and solver controls")
        keys = baseline_keys(morphology._data, morphology._optics)
        order = {key: index for index, key in enumerate(self._keys)}
        try:
            return np.array([order[key] for key in keys])
        except KeyError as error:
            raise ValueError("distorted plan baseline differs in grid, density, core, exterior or optics") from error

    def _apply(self, order, energies, increments):
        response = np.einsum("kbelr,kber->kbel", self._weights[:, order, energies],
                             np.stack([increments[1], increments[1], increments[0]]), optimize=False)
        base = self._coefficients[:, order, energies]
        return base[1] + response[1] + response[2], base[0] + response[0]
