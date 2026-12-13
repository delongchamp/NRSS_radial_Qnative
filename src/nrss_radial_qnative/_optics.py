"""Uniaxial optical tables and the radial susceptibility convention."""

from collections.abc import Mapping
from os import PathLike

import numpy as np


def load_uniaxial_hdf5(path: str | PathLike, *,
                       group: str = "entry/dielectric_function",
                       extraordinary_column: int = 1,
                       ordinary_column: int = 2) -> dict[str, np.ndarray]:
    """Load energy, delta and beta from a column-oriented uniaxial HDF5 table."""
    import h5py

    with h5py.File(path, "r") as file:
        values = file[group]
        energy = values["energy"][:]
        delta = values["delta"][:]
        beta = values["beta"][:]
    return {
        "energy_eV": energy,
        "n_e": 1 - delta[:, extraordinary_column] + 1j * beta[:, extraordinary_column],
        "n_o": 1 - delta[:, ordinary_column] + 1j * beta[:, ordinary_column],
    }


def load_isotropic_csv(path: str | PathLike, *, delimiter: str = ",") -> dict[str, np.ndarray]:
    """Load an isotropic Energy, DeltaPara/Perp, BetaPara/Perp table."""
    table = np.genfromtxt(path, names=True, delimiter=delimiter)
    for component in ("Delta", "Beta"):
        if not np.allclose(table[component + "Para"], table[component + "Perp"], rtol=1e-10, atol=1e-14):
            raise ValueError(f"{path}: {component} differs between polarizations")
    index = np.atleast_1d(1 - table["DeltaPara"] + 1j * table["BetaPara"])
    return {"energy_eV": np.atleast_1d(table["Energy"]), "n_e": index, "n_o": index.copy()}


def prepare_optics(tables: Mapping, ids: tuple[str, ...], xp) -> tuple[tuple, int]:
    """Validate calibration arrays once and cache them on the solver device."""
    prepared = []
    uploaded = 0
    for material in ids:
        if material not in tables:
            raise ValueError(f"Missing optical table for material {material!r}")
        table = tables[material]
        if set(table) != {"energy_eV", "n_e", "n_o"}:
            raise ValueError(f"{material}: supply a uniaxial table with energy_eV, n_e and n_o")
        arrays = []
        for key, dtype in (("energy_eV", xp.float64), ("n_e", xp.complex128), ("n_o", xp.complex128)):
            source = table[key]
            if hasattr(source, "__cuda_array_interface__"):
                if xp is np or source.device.id != xp.cuda.runtime.getDevice():
                    raise ValueError(f"{material}.{key}: calibration is on the wrong device")
            array = xp.array(source, dtype=dtype, copy=True)
            if xp is not np and not isinstance(source, xp.ndarray):
                uploaded += array.nbytes
            arrays.append(array)
        energy, ne, no = arrays
        if energy.ndim != 1 or not energy.size or ne.shape != energy.shape or no.shape != energy.shape:
            raise ValueError(f"{material}: optics must use matching nonempty one-dimensional arrays")
        valid = (xp.isfinite(energy).all() & (energy[0] > 0) & (xp.diff(energy) > 0).all()
                 & xp.isfinite(ne).all() & xp.isfinite(no).all()
                 & (ne.real > 0).all() & (no.real > 0).all()
                 & (ne.imag >= 0).all() & (no.imag >= 0).all())
        if not bool(valid):
            raise ValueError(f"{material}: optics require increasing positive eV and passive forward indices")
        prepared.append((energy, ne, no))
    return tuple(prepared), uploaded


def sample_optics(prepared, energies, xp):
    covered = xp.stack([(energies >= e[0]) & (energies <= e[-1]) for e, _, _ in prepared]).all(axis=0)
    if not bool(covered.all()):
        raise ValueError("energy_eV lies outside the common optical calibration range")
    ne = xp.stack([xp.interp(energies, e, n.real) + 1j * xp.interp(energies, e, n.imag)
                   for e, n, _ in prepared], axis=1)
    no = xp.stack([xp.interp(energies, e, n.real) + 1j * xp.interp(energies, e, n.imag)
                   for e, _, n in prepared], axis=1)
    return ne, no


def contrasts(phi, order, core_phi, exterior_phi, ne, no, xp):
    mean = (ne + 2 * no) / 3
    base = (mean - 1) * (mean + 1)
    exterior = exterior_phi @ base.T
    # Subtract fractions before summing to preserve the exact zero-contrast limit.
    scalar = xp.einsum("bcr,ec->ber", phi - exterior_phi[:, :, None], base)
    trace = xp.einsum("bcr,ec->ber", phi * xp.maximum(order, -2 * order), (2 / 9) * (ne - no)**2)
    angular = xp.einsum("bcr,ec->ber", phi * order, (2 / 3) * (ne - no) * (ne + no))
    core = (core_phi - exterior_phi) @ base.T
    return exterior, core, scalar, trace, angular
