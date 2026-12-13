"""Run both an isotropic sphere and an oriented shell with synthetic optics."""

import numpy as np

from nrss_radial_qnative import RadialMorphology

energy = np.array([280.0, 290.0])
radius = np.linspace(11, 16, 101)
core = np.exp(-((radius-11)/0.6)**2)
order = -0.25*np.exp(-((radius-12)/0.75)**2)
phi = np.stack((core, 1-core))
inputs = {
    "schema": "radial-morph/1", "density_mode": "volume_fraction",
    "case_ids": ("isotropic sphere", "oriented shell"), "material_ids": ("core", "medium"),
    "r_nm": radius, "phi": np.stack((phi, phi)),
    "Qrr": np.stack((np.zeros_like(phi), np.stack((np.zeros_like(order), order)))),
    "core_phi": np.array([[1., 0.], [1., 0.]]),
    "exterior_phi": np.array([[0., 1.], [0., 1.]]),
}
optics = {
    "core": {"energy_eV": energy, "n_e": [0.998+0.0004j]*2, "n_o": [0.998+0.0004j]*2},
    "medium": {"energy_eV": energy, "n_e": [0.993+0.0008j]*2, "n_o": [0.999+0.0003j]*2},
}
morphology = RadialMorphology.from_radial_v1(inputs, optics=optics)
for solver in ("maxwell", "born", "distorted_born"):
    result = morphology.run(solver=solver, energy_eV=[284.8], q_nm_inv=[0, 0.2, 0.414], result_layout="i_a")
    print(solver, result["I"][:,0], result["A"][:,0])
