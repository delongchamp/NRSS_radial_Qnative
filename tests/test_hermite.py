"""Synthetic controls for oriented endpoint sensitivity and family interpolation."""

import numpy as np
import pytest

from nrss_radial_qnative import HermiteSweep, RadialMorphology
from nrss_radial_qnative._hermite import _coordinates, _interpolate
from nrss_radial_qnative._maxwell import coefficients, multipoles, oriented_response
from test_radial import E, sphere, table


def family_payload(order=(0.0, 0.08, 0.23, 0.35, 0.55), shuffle=False, origin=False):
    r = [0.0, 0.04, 0.19, 0.46, 1.0] if origin else [23.9, 23.95, 24.04, 24.12, 24.30]
    data, optics = sphere([r]*len(order), core=1.012 + 0.001j, host=0.999 + 0.003j)
    optics["sphere"] = table(1.012 + 0.001j, 1.008 + 0.006j)
    data["phi"][:, 0] = [1, 0.9, 0.7, 0.34, 0.02]
    data["phi"][:, 1] = 1-data["phi"][:, 0]
    data["Qrr"][:, 0] = np.asarray(order)[:, None]*np.array([0.1, 0.35, 1.0, 0.6, 0.2])
    if origin:
        data["Qrr"][:, 0, 0] = 0
    family = data["case_ids"]
    if shuffle:
        perm = np.r_[np.arange(len(order))[1::2], np.arange(len(order))[::2]]
        data = {key: value[perm] if isinstance(value, np.ndarray) else value for key, value in data.items()}
        data["case_ids"] = tuple(family[i] for i in perm)
    return data, optics, (family,)


def evaluate(morph, sweep, **options):
    return morph.run(**(dict(energy_eV=[E+0.2, E-0.3], q_nm_inv=[0.3, 0, 1.0, 3.0], include_amplitudes=True,
                            solver="projected_hermite", hermite=sweep) | options))


def test_cubic_complex_response_and_off_chord_shape():
    t = np.array([0.28, 0.28, 0.79])
    er = np.ones((1, 5, 1, 2), dtype=complex)
    et = er.copy()
    et[0, 1:-1, 0, 0] += t
    et[0, -1, 0, 0] += 1
    er[0, 2, 0, 1] += 0.17j
    er[0, 3, 0, 1] -= 0.04j
    T, ur, ut, dr, dt, _, _, invalid, _ = _coordinates(er, et, np.array([[1., 2.]]), 0, 4, np, None)
    np.testing.assert_allclose(T.ravel(), t)
    assert not invalid.any()

    a, b, c, d = 0.3+0.4j, -0.4+0.5j, 0.7+0.2j, 0.17-0.31j
    transverse = 1.3-0.8j
    f0 = np.full((2, 1, 1, 1), a, dtype=complex)
    f1 = np.full_like(f0, a+b+c+d)
    w0 = np.zeros((3, 1, 1, 1, 2), dtype=complex)
    w1 = w0.copy()
    w0[:2, ..., 0] = b
    w1[:2, ..., 0] = b+2*c+3*d
    w0[2, ..., 1] = w1[2, ..., 1] = transverse
    te, tm = _interpolate(f0, f1, w0, w1, T, ur, ut, dr, dt)
    cubic = a+b*t+c*t**2+d*t**3
    np.testing.assert_allclose(te.ravel(), cubic)
    np.testing.assert_allclose(tm.ravel(), cubic + transverse*np.array([0, 0.17j, -0.04j]))


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.cuda)])
def test_oriented_response_matches_tangent_and_centered_difference(backend):
    xp = np if backend == "numpy" else pytest.importorskip("cupy")
    if xp is not np and not xp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    r = xp.asarray([[14.86, 14.91, 14.947, 15.08, 15.31]])
    host = xp.asarray([[1.003+0.04j]])
    core = xp.asarray([[1.031+0.07j]])
    er = xp.asarray([[[1.025+0.05j, 1.020+0.048j, 1.021+0.049j, 1.016+0.04j, 1.011+0.04j]]])
    et = er + xp.asarray([[[0.0012j, -0.003, -0.001, 0.0007j, 0]]])
    k0 = xp.asarray([1.45])
    cutoffs, width = multipoles(r, host, core, er, et, k0, 62, xp)
    f, w = oriented_response(r, host, core, er, et, k0, cutoffs, width, 0.0125, True, xp)

    def solve(vr, vt, tangent=None):
        a, b = coefficients(r, host, core, vr, vt, k0, cutoffs, width, 0.0125, True, tangent, xp)
        return xp.stack((b, a))

    xp.testing.assert_allclose(f, solve(er, et), rtol=2e-10, atol=2e-13)
    for radial, tangential in ((True, False), (False, True), (True, True)):
        dr = xp.zeros_like(er)
        dt = xp.zeros_like(et)
        dr[..., 1] = (0.004+0.007j)*radial
        dt[...] = xp.asarray([0.004, -0.002j, -0.005, 0.003j, 0.002])*tangential
        response = xp.stack((xp.sum(w[0]*dt[..., None, :], axis=-1),
                             xp.sum(w[1]*dt[..., None, :] + w[2]*dr[..., None, :], axis=-1)))
        tangent = solve(er, et, (dr, dt)) - solve(er, et)
        h = 0.003
        centered = (solve(er+h*dr, et+h*dt) - solve(er-h*dr, et-h*dt))/(2*h)
        if not tangential:
            xp.testing.assert_array_equal(response[0], 0)
        scale = abs(response).max(axis=-1, keepdims=True)
        scale = xp.where(scale > 0, scale, 1)
        xp.testing.assert_allclose(response/scale, tangent/scale, rtol=2e-6, atol=2e-6)
        xp.testing.assert_allclose(response/scale, centered/scale, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.cuda)])
def test_public_hermite_plan_and_residency(backend):
    xp = np if backend == "numpy" else pytest.importorskip("cupy")
    if xp is not np and not xp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    data, optics, families = family_payload(shuffle=True)
    if xp is np:
        producer = consume = None
        event = None
    else:
        write, producer, consume = (xp.cuda.Stream(non_blocking=True) for _ in range(3))
        with write:
            data = {k: xp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in data.items()}
            event = write.record()
    m = RadialMorphology.from_radial_v1(data, optics=optics, stream=producer, producer_event=event)
    controls = dict(energy_eV=[E+0.2, E-0.3], stream=producer)
    sweep = HermiteSweep(families, reference_indices=(0, 2, 4), diagnostics=True)
    p = m.prepare_hermite(hermite=sweep, **controls)
    assert 0 < p.nbytes < 2**20
    direct = evaluate(m, sweep, **controls, batch_chunk=1, energy_chunk=1, q_chunk=2, chi_deg=[0, 45, 90])
    if consume is not None:
        direct.wait_on(consume)
        with consume:
            fwd = direct["q_supported"].copy()
        consume.synchronize()
        xp.testing.assert_array_equal(fwd[:, :, 0], True)
    out = direct.to_host()
    assert out["case_ids"] == data["case_ids"]
    summary = out["metadata"]["hermite"]
    assert (summary["reference_profiles"], summary["interpolated_profiles"], summary["fallback_profiles"]) == (6, 4, 0)
    assert summary["reference_builds"] == 6 and summary["radial_integrations"] == 12
    assert out["metadata"]["copied_field_bytes"] == 0
    assert out["I_chi"].shape == (5, 2, 4, 3)
    reference_rows = [data["case_ids"].index(families[0][j]) for j in (0, 2, 4)]
    target_rows = [data["case_ids"].index(families[0][j]) for j in (1, 3)]
    assert np.isnan(out["hermite_t"][reference_rows]).all()
    assert ((out["hermite_t"][target_rows] > 0) & (out["hermite_t"][target_rows] < 1)).all()
    assert (out["hermite_chord_norm"][target_rows] > 0).all()
    assert not out["hermite_flags"].any()
    assert not out["q_supported"][:, :, -1].any()
    with pytest.raises(ValueError, match="outside"):
        evaluate(m, sweep, **controls, unsupported_q="raise")
    prepared = evaluate(m, p, **(controls | dict(stream=consume)), q_nm_inv=[1, 0.3],
                        result_layout="i_a", result_residency="host")
    assert prepared["metadata"]["hermite"]["reference_builds"] == 0
    assert prepared["metadata"]["hermite"]["cached_reference_profiles"] == 6
    np.testing.assert_allclose(prepared["p"], out["p"][:, :, [2, 0]], rtol=5e-10)
    assert prepared["A_valid"].all()
    exact = m.run(q_nm_inv=[0.3, 0, 1.0, 3.0], include_amplitudes=True, **controls).to_host()
    anchors = [data["case_ids"].index(families[0][i]) for i in (0, 2, 4)]
    np.testing.assert_allclose(out["p"][anchors], exact["p"][anchors], rtol=2e-9, atol=1e-10)
    np.testing.assert_allclose(out["I_para"], exact["I_para"], rtol=2e-6, atol=1e-10)
    with pytest.raises(MemoryError, match="max_bytes"):
        m.prepare_hermite(hermite=sweep, **controls, max_bytes=1)
    with pytest.raises(MemoryError, match="scratch"):
        evaluate(m, sweep, **controls, scratch_bytes=1)
    with pytest.raises(ValueError, match="energy axis"):
        evaluate(m, p, energy_eV=controls["energy_eV"][::-1], stream=producer)
    m.mark_modified(stream=producer)
    with pytest.raises(ValueError, match="unmodified"):
        evaluate(m, p, **controls)


@pytest.mark.cuda
def test_cuda_fixed_sweep_defaults_and_manual_override():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    data, optics, (case_ids,) = family_payload((0.04, 0.13, 0.28), shuffle=True)
    families = tuple(tuple(f"{i}-{name}" for name in case_ids) for i in range(5))
    resident = {key: cp.asarray(np.concatenate([value]*len(families))) if isinstance(value, np.ndarray) else value
                for key, value in data.items()}
    resident["case_ids"] = tuple(f"{i}-{name}" for i in range(len(families)) for name in data["case_ids"])
    morph = RadialMorphology.from_radial_v1(resident, optics=optics)
    sweep = HermiteSweep(families, reference_indices=(0, 2))
    energy = np.linspace(E+0.4, E-0.4, 48)
    options = dict(energy_eV=energy, q_nm_inv=[0, 0.4, 0.8], result_residency="device")

    automatic = evaluate(morph, sweep, **options)
    forced = evaluate(morph, sweep, **options, batch_chunk=4, energy_chunk=47, scratch_bytes=2*2**30)
    limited = evaluate(morph, sweep, **options, scratch_bytes=192*2**20)
    short = evaluate(morph, sweep, **(options | dict(energy_eV=energy[:46])))

    for result, expected in ((automatic, (4, 47)), (forced, (4, 47)), (limited, (5, 8)), (short, (5, 8))):
        tiles = result["metadata"]["hermite"]
        assert (tiles["family_chunk"], tiles["energy_chunk"]) == expected
    assert automatic["case_ids"] == resident["case_ids"]
    cp.testing.assert_array_equal(automatic["energy_eV"], energy)
    cp.testing.assert_array_equal(automatic["q_supported"], forced["q_supported"])
    cp.testing.assert_array_equal(automatic["I_para"], forced["I_para"])
    cp.testing.assert_allclose(automatic["p"], limited["p"], rtol=1e-10, atol=1e-12)


def test_family_validation_identical_paths_and_regular_origin_policy():
    data, optics, families = family_payload((0.2, 0.2, 0.2))
    m = RadialMorphology.from_radial_v1(data, optics=optics)
    sweep = HermiteSweep(families, stride=5)
    result = evaluate(m, sweep, geometry="unit", result_layout="i_only")
    assert result["metadata"]["hermite"]["identical_reuses"] == 2
    np.testing.assert_array_equal(result["p"][0], result["p"][1])
    split = HermiteSweep(((families[0][0],), families[0][1:]), stride=8)
    assert evaluate(m, split, geometry="bulk")["metadata"]["hermite"]["reference_profiles"] == 6
    with pytest.raises(ValueError, match="exactly once"):
        evaluate(m, HermiteSweep((families[0][:-1],), stride=1))
    data["r_nm"][1] += 0.01
    m.mark_modified()
    with pytest.raises(ValueError, match="identical radial"):
        evaluate(m, sweep)
    data, optics, families = family_payload(origin=True)
    m = RadialMorphology.from_radial_v1(data, optics=optics)
    with pytest.raises(ValueError, match="positive first radial knot"):
        evaluate(m, HermiteSweep(families, stride=4))
    fallback = evaluate(m, HermiteSweep(families, stride=4, on_invalid="maxwell", diagnostics=True))
    assert fallback["metadata"]["hermite"]["fallback_reasons"] == {"regular_origin": 10}
    assert (fallback["hermite_flags"] == 128).all()

    data, optics, families = family_payload((0.0, 0.5, 0.2))
    m = RadialMorphology.from_radial_v1(data, optics=optics)
    sweep = HermiteSweep(families, stride=2, on_invalid="maxwell", diagnostics=True)
    fallback = evaluate(m, sweep)
    assert (fallback["hermite_t"][1] > 1).all()
    assert (fallback["hermite_flags"][1] == 130).all()


def test_refinement_verification_budget_and_storage_order():
    data, optics, families = family_payload((0.02, 0.21, 0.55, 0.31, 0.02), shuffle=True)
    m = RadialMorphology.from_radial_v1(data, optics=optics)
    q = [0, 0.2, 0.65, 1.0]
    with pytest.raises(ValueError, match="budget exhausted"):
        evaluate(m, HermiteSweep(families, stride=4, adaptive=True, max_references=2), q_nm_inv=q)
    fallback = evaluate(m, HermiteSweep(families, stride=4, adaptive=True, max_references=2, on_invalid="maxwell"), q_nm_inv=q)
    assert fallback["metadata"]["hermite"]["fallback_reasons"] == {"refinement_budget": 10}
    sweep = HermiteSweep(families, stride=4, adaptive=True, max_references=5, verify=True, sector_tolerance=1e-13)
    refined = evaluate(m, sweep, q_nm_inv=q, q_chunk=2)
    diagnostic = refined["metadata"]["hermite"]
    assert diagnostic["refinements"] >= 1 and diagnostic["verification_solves"] >= 2
    assert diagnostic["reference_profiles"] + diagnostic["interpolated_profiles"] == 10
    unshuffled, optics, path = family_payload((0.02, 0.21, 0.55, 0.31, 0.02))
    second = RadialMorphology.from_radial_v1(unshuffled, optics=optics)
    compare = evaluate(second, sweep, q_nm_inv=q)
    assert diagnostic["reference_indices"] == compare["metadata"]["hermite"]["reference_indices"]
    np.testing.assert_allclose(refined["I_para"], compare["I_para"][[path[0].index(name) for name in data["case_ids"]]], rtol=1e-12)
    fixed = HermiteSweep(families, reference_indices=(0, 2, 4), verify=True,
                         sector_tolerance=1e-14, on_invalid="maxwell")
    checked = evaluate(m, fixed, q_nm_inv=q)
    assert checked["metadata"]["hermite"]["fallback_reasons"]["maxwell_verification"] > 0


@pytest.mark.cuda
def test_cuda_adaptive_fallback_and_strided_energy_axis():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    data, optics, families = family_payload((0.01, 0.26, 0.49, 0.31, 0.01), shuffle=True)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        resident = {key: cp.asarray(value) if isinstance(value, np.ndarray) else value for key, value in data.items()}
        m = RadialMorphology.from_radial_v1(resident, optics=optics, stream=stream)
        energy = cp.asarray([E-0.5, E, E+0.5])[::-2]
        options = dict(energy_eV=energy, q_nm_inv=[0, .3, .8], stream=stream)
        sweep = HermiteSweep(families, stride=4, adaptive=True, max_references=2, on_invalid="maxwell", verify=True)
        out = evaluate(m, sweep, **options)
        exact = m.run(**options)
        assert out["metadata"]["hermite"]["fallback_reasons"] == {"refinement_budget": 10}
        cp.testing.assert_array_equal(out["energy_eV"], energy)
        cp.testing.assert_allclose(out["I_para"], exact["I_para"], rtol=1e-10)
