"""Compare a generated family with full Maxwell and reuse its endpoint maps."""

import numpy as np

import nrss_radial_qnative as nr


def main():
    order = np.array([0.0, 0.07, 0.23, 0.34, 0.45])
    n = len(order)
    radius = np.linspace(20.0, 21.2, 13)
    fraction = np.linspace(0.97, 0.04, radius.size)
    phi = np.tile(np.stack((fraction, 1-fraction)), (n, 1, 1))
    qrr = np.zeros_like(phi)
    qrr[:, 0] = order[:, None]*np.sin(np.linspace(0, np.pi, radius.size))
    case_ids = tuple(f"profile {j}" for j in range(n))
    data = dict(schema="radial-morph/1", density_mode="volume_fraction", case_ids=case_ids,
                material_ids=("shell", "medium"), r_nm=radius, phi=phi, Qrr=qrr,
                core_phi=np.tile([1., 0.], (n, 1)), exterior_phi=np.tile([0., 1.], (n, 1)))
    axis = [280.0, 290.0]
    optics = {"shell": dict(energy_eV=axis, n_e=[1.008+0.002j]*2, n_o=[1.003+0.003j]*2),
              "medium": dict(energy_eV=axis, n_e=[1+0j]*2, n_o=[1+0j]*2)}
    morph = nr.RadialMorphology.from_radial_v1(data, optics=optics)
    controls = dict(energy_eV=[284., 286.], geometry="snell")
    q = np.linspace(0, 1, 81)
    fixed = nr.HermiteSweep((case_ids,), reference_indices=(0, 2, 4))
    exact = morph.run(q_nm_inv=q, **controls)
    direct = morph.run(q_nm_inv=q, solver="projected_hermite", hermite=fixed, **controls)
    plan = morph.prepare_hermite(hermite=fixed, max_bytes=16*2**20, **controls)
    reused = morph.run(q_nm_inv=q[::2], solver="projected_hermite", hermite=plan, result_layout="i_a", **controls)
    verified = nr.HermiteSweep((case_ids,), stride=4, adaptive=True, verify=True,
                                max_references=4, on_invalid="maxwell")
    calibrated = morph.run(q_nm_inv=q, solver="projected_hermite", hermite=verified, **controls)
    scale = exact["I_para"].max(axis=-1, keepdims=True)
    print("Maximum sector difference scaled by peak", np.max(abs(direct["I_para"]-exact["I_para"])/scale))
    print("Retained endpoint bytes", plan.nbytes, "reused references",
          reused["metadata"]["hermite"]["cached_reference_profiles"])
    print("Verification solves", calibrated["metadata"]["hermite"]["verification_solves"],
          "fallback profiles", calibrated["metadata"]["hermite"]["fallback_profiles"])


if __name__ == "__main__":
    main()
