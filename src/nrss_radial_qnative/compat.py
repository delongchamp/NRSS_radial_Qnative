"""Conversions for comparison with the Cartesian unnormalized FFT."""

from math import isfinite


def cartesian_raw_intensity(intensity_nm2, voxel_nm: float):
    """Convert squared radial Born amplitude to Cartesian raw intensity units.

    Applies the missing voxel-volume factor in the Cartesian field sum. Use
    unit geometry and match q, polarization and detector sampling separately.
    """
    if not isfinite(voxel_nm) or voxel_nm <= 0:
        raise ValueError("voxel_nm must be positive and finite")
    return intensity_nm2 / voxel_nm**6
