# NRSS radial Q-native

`nrss_radial_qnative` computes single-particle scattering for spherical composition profiles and signed radial uniaxial order. It accepts `radial-morph/1` arrays and evaluates directly on a requested vacuum momentum-transfer grid in nm⁻¹. Full vector Maxwell with Snell geometry is the default.

## Install

```bash
uv sync --locked --python 3.12
uv run --frozen pytest -m 'not cuda'
uv run --frozen python examples/sphere_and_shell.py
```

The CPU package installs without CUDA, SCFT or Cartesian NRSS. For GPU work select `--extra cuda13` or `--extra cuda12` with a matching CUDA toolkit and driver. Opt-in `optics` and `xarray` extras provide HDF5 optics loading and labeled output.

## Run

```python
from nrss_radial_qnative import RadialMorphology

morph = RadialMorphology.from_radial_v1(payload, optics=optics, copy=False)
result = morph.run(energy_eV=[284.8], q_nm_inv=[0, 0.178, 0.414])
parallel = result["I_para"]          # [case, energy, q]
perpendicular = result["I_perp"]
```

The mapping contains `schema="radial-morph/1"`, `density_mode`, `case_ids` and `material_ids` as tuples, absolute `r_nm` as `[R]` or `[B,R]`, `phi` and signed `Qrr` as `[B,C,R]`, and isotropic `core_phi` and `exterior_phi` as `[B,C]`. Optional `M` and `Grr` are validated as a pair. Compatible arrays use C-contiguous FP64 in a single NumPy or CuPy namespace and device. Volume fractions close at each knot. `relative_density` requires `density_to_susceptibility="linear"` and densities in each constituent's own reference-density units. Profiles with different knot counts belong in separate batches.

Optical calibration is keyed by material ID and uses increasing `energy_eV` plus complex `n_e` and `n_o`, with the passive convention `n = 1 − δ + i β` for `exp(−iωt)`. The two-slot uniaxial law retains the scalar order-dependent trace term. The solver interpolates optical contrasts linearly in radius and uses constant, isotropic material below the first knot and above the last knot. A first knot at zero requires regular isotropy there. The jump to the exterior occurs at the last knot.

## Solvers and observables

- `maxwell` propagates electric and magnetic multipoles through the radial dielectric tensor and matches to outgoing spherical waves in the host. Refine `radial_step_nm` and `multipole_order` independently for new profile families. The CUDA automatic cutoff uses a shorter tail for cropped profiles whose relative permittivities are within 0.05 of vacuum and whose radial mesh already satisfies the stability bound. Passing `multipole_order` selects an explicit cutoff.
- `born` coherently integrates scalar and order-2 susceptibility contrast with spherical Bessel kernels. The constant core is integrated analytically, including its forward limit. Validate `quadrature_order` for widely spaced knots.
- `distorted_born` adds the first variation in the dielectric tensor to full Maxwell amplitudes about the corresponding isotropic diffuse sphere. This is a plan-free calculation. Its approximation error depends on contrast, orientation, energy and proximity to an intensity minimum.

`snell` fixes the detector transverse vacuum momentum and analytically continues the internal angle in an absorbing host. `bulk` retains the vacuum angle in the physical host. `unit` sets the propagation index to one while retaining the host-subtracted susceptibility. The model omits film and substrate interfaces, transmission factors and interparticle effects. It normalizes amplitudes in nm to the unit incident field at the center and reports intensities in nm².

The default 90° sector width is the **total** width of each wedge. `include_amplitudes=True` returns complex `p` and `s`. `chi_deg` returns an angular intensity map. `i_only` returns `I`, and `i_a` returns `I`, `A` and `A_valid`. Use `q_supported` to distinguish valid forward bins from unsupported bins retained as NaN. `unsupported_q="raise"` rejects unsupported grids. `q=0` represents the forward scattering limit excluding the direct beam. Preserve case order and apply size weights to the two intensities before computing their ratio.

For Cartesian comparisons, use `born` with `unit` geometry. `nrss_radial_qnative.compat.cartesian_raw_intensity` divides by the square of the voxel volume to match the unnormalized FFT's amplitude units. The finite Cartesian Ewald interpolation and azimuthal bin overlaps are separate observation operators.

## Projected Hermite sweeps

Use `HermiteSweep` to declare an ordered path of actual morphologies at each radius. Within a family, the radial grid, composition, core and exterior must match. The shell orientation may change. Case IDs are opaque labels, and results follow the original flat input order. Select the first and last positions and any additional references with `reference_indices`, or set a positive `stride` to include every kth position and the last. Use `(0,)` for a singleton.

```python
from nrss_radial_qnative import HermiteSweep

sweep = HermiteSweep(families=(family_case_ids,), reference_indices=(0, 2, 4))
exact = morph.run(energy_eV=energies, q_nm_inv=q)
direct = morph.run(energy_eV=energies, q_nm_inv=q, solver="projected_hermite", hermite=sweep)
plan = morph.prepare_hermite(energy_eV=energies, hermite=sweep, max_bytes=128*2**20)
again = morph.run(energy_eV=energies, q_nm_inv=new_q, solver="projected_hermite", hermite=plan)
```

The approximation interpolates complex Maxwell multipoles using two oriented endpoint solutions and their linear responses. It uses each target's dielectric tensor and a first-order correction transverse to the endpoint chord. The all-energy, all-case default remains full Maxwell. A suitable reference spacing and the error in intensity or anisotropy depend on the optical tensors and paths. Compare held-out cases with full Maxwell for each new regime.

Direct calls stream on NumPy or CuPy. In this solver, `batch_chunk` caps families per tile and `energy_chunk` caps energies. `scratch_bytes` estimates temporary array storage and can also reduce the q tile. Returned arrays, prepared maps and library workspace occupy additional memory. Plans retain oriented responses for one morphology generation, energy axis and set of radial controls. They support new q grids, wedges and layouts. Regular-origin families can use explicit `on_invalid="maxwell"` on a direct call.

On CuPy, a fixed direct sweep with at least 47 energies defaults to caps of four families and 47 energies with a 2 GiB scratch estimate. Supplying `batch_chunk`, `energy_chunk`, or `scratch_bytes` selects manual tiling. For manual tiling and other Hermite runs, omitted controls default to 16 families, eight energies, and 192 MiB.

Set `adaptive=True` to refine geometric failures up to `max_references`. Use `verify=True` to test an interior point per interval against Maxwell on the requested q grid. With both enabled, verification can add a reference. These are calibration points. Test separate held-out cases for an accuracy claim. Set `on_invalid="maxwell"` for explicit fallback when a check fails. Reference, interpolation, verification and fallback counts are in `result["metadata"]["hermite"]`. Set `diagnostics=True` to also return the projection coordinate, chord norm, residual ratio and flags on the case and energy axes. The metadata gives the flag meanings. These arrays use the selected result residency. [Executable example](examples/projected_hermite.py)

## Device handoff

Construct on the producing stream or pass `producer_event` and the receiving `stream`. A borrowed morphology keeps the original arrays reachable. Synchronize consumers before changing those arrays, then call `mark_modified` on the writing stream. CuPy runs use device outputs by default. Use `result.wait_on(consumer_stream)` before consuming on a different stream. `result.to_host()` and `result.to_xarray()` are explicit output boundaries.

With both tile caps omitted, CUDA Maxwell targets up to 800 cases for one energy. With 2–15 energies it targets up to 1,024 case–energy pairs per tile, and with 16 or more it targets 16 cases × 64 energies. It reduces tiles to fit the estimated scratch workspace, which defaults to 192 MiB and can be set with `scratch_bytes`. The estimate covers temporary arrays. Resident results, borrowed fields and CUDA library workspace use additional memory. Passing `batch_chunk` or `energy_chunk` selects manual tiling with defaults of 16 cases and 8 energies for omitted caps. Use `q_chunk` to set a q cap and check the effective caps in Maxwell CUDA result metadata. For a monochromatic J sweep, build cases in radius order with all orientations adjacent for each radius to reduce multipole padding. Results preserve the supplied case order.

For repeated NumPy evaluations about the same isotropic reference, `morph.prepare_distorted(energy_eV=..., max_bytes=...)` constructs an immutable sensitivity plan. Pass it to `morph.run(solver="distorted_born", distorted_plan=plan, ...)` with the same energies and numerical controls. Other morphologies can use the plan when their radii, composition, core, exterior and optics match. The plan supports changes in signed order, case ordering and q. A marked mutation of the plan's source invalidates it. CUDA currently evaluates distorted Born directly through the tangent equations.

For explicit host output from CUDA, set `result_residency="host"` to transfer tiles as they finish. A device result can also be transferred afterward with `to_host()`.

Run `python examples/benchmark.py --backend cupy --cases 80 --energies 188` for a synthetic resident timing. Cold and synchronized warm times are reported separately.
