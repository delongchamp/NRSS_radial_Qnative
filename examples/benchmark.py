"""Time a synthetic resident radial calculation using the installed package."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from nrss_radial_qnative import RadialMorphology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--solver", choices=("maxwell", "born", "distorted_born"), default="maxwell")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--energies", type=int, default=2)
    parser.add_argument("--q-samples", type=int, default=501)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.cases, args.energies, args.q_samples, args.repeats) < 1:
        parser.error("cases, energies, q-samples and repeats must be positive")

    xp = np
    stream = None
    if args.backend == "cupy":
        import cupy as xp
        stream = xp.cuda.get_current_stream()

    offsets = xp.linspace(-2, 6, 161)
    radius = xp.linspace(17, 37, args.cases)[:, None] + offsets
    fraction = xp.broadcast_to((1 - xp.tanh(offsets / 0.42))/2, radius.shape)
    order = xp.broadcast_to(-0.18*xp.exp(-((offsets - 0.6)/0.95)**2), radius.shape)
    payload = dict(schema="radial-morph/1", density_mode="volume_fraction",
                   case_ids=tuple(f"sphere {i}" for i in range(args.cases)), material_ids=("core", "medium"),
                   r_nm=radius, phi=xp.ascontiguousarray(xp.stack((fraction, 1-fraction), axis=1)),
                   Qrr=xp.ascontiguousarray(xp.stack((xp.zeros_like(order), order), axis=1)),
                   core_phi=xp.tile(xp.array([[1., 0.]]), (args.cases,1)),
                   exterior_phi=xp.tile(xp.array([[0., 1.]]), (args.cases,1)))
    optics = {
        "core": dict(energy_eV=[280,290], n_e=[1.001+0.0008j]*2, n_o=[1.001+0.0008j]*2),
        "medium": dict(energy_eV=[280,290], n_e=[0.993+0.0008j]*2, n_o=[0.999+0.0003j]*2),
    }
    morphology = RadialMorphology.from_radial_v1(payload, optics=optics, stream=stream)
    config = dict(energy_eV=xp.linspace(284,286,args.energies, dtype=xp.float64),
                  q_nm_inv=xp.linspace(0,1,args.q_samples, dtype=xp.float64), solver=args.solver, stream=stream)
    times = []
    for _ in range(args.repeats + 1):
        start = perf_counter()
        result = morphology.run(**config)
        if stream is not None:
            stream.synchronize()
        times.append(perf_counter() - start)
    print(json.dumps({"shape": result["I_para"].shape, "cold_seconds": times[0],
                      "warm_seconds": times[1:], "warm_median_seconds": median(times[1:]),
                      "metadata": result["metadata"]}, indent=2))


if __name__ == "__main__":
    main()
