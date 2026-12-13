import numpy as np
import pytest

from nrss_radial_qnative import RadialMorphology
from test_radial import E, Q, shell, sphere

pytestmark = pytest.mark.cuda


def test_maxwell_automatic_cuda_cutoff_preserves_stability_and_explicit_order():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    cases = (
        (*shell(), 0.025, 6),
        (*shell(), 0.1, 0),
        (*sphere([[0.0, 1.0, 2.4]]), 0.025, 0),
        (*sphere([[23.15, 24, 26.3]], core=1.3+0.1j), 0.025, 0),
    )
    for payload, optics, step, reduction in cases:
        cpu = RadialMorphology.from_radial_v1(payload, optics=optics)
        resident = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in payload.items()}
        gpu = RadialMorphology.from_radial_v1(resident, optics=optics)
        options = dict(energy_eV=E, q_nm_inv=Q, radial_step_nm=step, include_amplitudes=True)
        reference = cpu.run(**options)
        conservative = reference["metadata"]["multipole_order"]
        result = gpu.run(**options).to_host()
        baseline = gpu.run(**options, multipole_order=conservative).to_host()
        assert result["metadata"]["multipole_order"] == conservative - reduction
        assert baseline["metadata"]["multipole_order"] == conservative
        for component in ("p", "s"):
            expected = baseline[component]
            np.testing.assert_allclose(result[component], expected, rtol=1e-10,
                                       atol=1e-10*np.max(abs(expected)))


def test_maxwell_cuda_step_endpoints_on_nonuniform_meshes():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    payload, optics = sphere(
        [[23.901, 23.951, 24.0037, 24.177, 26.3], [0.0, 0.007, 0.103, 0.57, 4.3]],
        core=1.105+0.08j, host=0.99+0.015j)
    payload["phi"][:, 0] = [1, 0.88, 0.53, 0.19, 0.03]
    payload["phi"][:, 1] = 1-payload["phi"][:, 0]
    cpu = RadialMorphology.from_radial_v1(payload, optics=optics)
    resident = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in payload.items()}
    gpu = RadialMorphology.from_radial_v1(resident, optics=optics)
    opts = dict(energy_eV=E, q_nm_inv=np.linspace(0, 1, 101), include_amplitudes=True, multipole_order=75)
    reference = cpu.run(**opts)
    result = gpu.run(**opts).to_host()
    for component in ("p", "s"):
        expected = reference[component]
        scale = np.max(abs(expected), axis=-1, keepdims=True)
        np.testing.assert_allclose(result[component]/scale, expected/scale, rtol=1e-9, atol=1e-9)


def test_maxwell_automatic_tiles_preserve_order_and_manual_caps():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    payload, optics = sphere([[x] for x in np.linspace(25, 17, 18)])
    resident = {k: cp.asarray(v) if isinstance(v, np.ndarray) else v for k, v in payload.items()}
    gpu = RadialMorphology.from_radial_v1(resident, optics=optics)
    energy = np.linspace(E+0.5, E-0.5, 65)
    auto = gpu.run(energy_eV=energy, q_nm_inv=Q)
    manual = gpu.run(energy_eV=energy, q_nm_inv=Q, batch_chunk=16, result_residency="host")
    assert (auto["metadata"]["batch_chunk"], auto["metadata"]["energy_chunk"]) == (16, 64)
    assert (manual["metadata"]["batch_chunk"], manual["metadata"]["energy_chunk"]) == (16, 8)
    assert auto["case_ids"] == manual["case_ids"] == payload["case_ids"]
    np.testing.assert_array_equal(auto["energy_eV"].get(), energy)
    np.testing.assert_array_equal(manual["energy_eV"], energy)
    np.testing.assert_allclose(auto["I_para"].get(), manual["I_para"], rtol=1e-10)
    mono = gpu.run(energy_eV=E, q_nm_inv=Q)
    assert mono["metadata"]["batch_chunk"] == 18


@pytest.mark.parametrize("solver", ["born", "maxwell", "distorted_born"])
def test_cuda_borrow_stream_and_forced_tiles(solver):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA device required")
    a, optics = shell()
    b, _ = shell(-0.2)
    cpu_payload = dict(a, case_ids=("case B", "case A"), r_nm=a["r_nm"][0].copy(),
                       **{key: np.concatenate((b[key], a[key])) for key in ("phi", "Qrr", "core_phi", "exterior_phi")})
    cpu = RadialMorphology.from_radial_v1(cpu_payload, optics=optics)
    producer, solve_stream, consumer = [cp.cuda.Stream(non_blocking=True) for _ in range(3)]
    with producer:
        gpu_payload = {key: cp.asarray(value) if isinstance(value, np.ndarray) else value
                       for key, value in cpu_payload.items()}
        event = producer.record()
    gpu = RadialMorphology.from_radial_v1(gpu_payload, optics=optics, stream=solve_stream, producer_event=event)
    retained = gpu.to_radial_v1()
    for key, value in gpu_payload.items():
        if isinstance(value, cp.ndarray):
            assert retained[key].data.ptr == value.data.ptr
    del gpu_payload
    kwargs = dict(energy_eV=[E + 0.2, E-0.2], q_nm_inv=Q[[4,2,1,0,3]], solver=solver,
                  include_amplitudes=True, batch_chunk=1, energy_chunk=1, q_chunk=2)
    reference = cpu.run(**kwargs)
    result = gpu.run(**kwargs, stream=solve_stream)
    assert result["metadata"]["backend"] == "cupy"
    assert result["metadata"]["copied_field_bytes"] == 0
    tiled_host = gpu.run(**kwargs, stream=solve_stream, result_residency="host")
    np.testing.assert_allclose(tiled_host["I_para"], reference["I_para"], rtol=1e-8)
    assert tiled_host["metadata"]["output_device_to_host_bytes"] > 0
    assert isinstance(result["I_para"], cp.ndarray)
    result.wait_on(consumer)
    with consumer:
        total = result["I_para"] + result["I_perp"]
    consumer.synchronize()
    np.testing.assert_allclose(total.get(), reference["I_para"] + reference["I_perp"], rtol=1e-8)
    for key in ("p", "s", "I_para", "I_perp"):
        np.testing.assert_allclose(result.to_host()[key], reference[key], rtol=1e-8, atol=1e-11)
    repeated = gpu.run(**(kwargs | dict(batch_chunk=2, energy_chunk=2, q_chunk=5)), stream=solve_stream).to_host()
    np.testing.assert_allclose(repeated["I_para"], reference["I_para"], rtol=1e-8)
    with solve_stream:
        retained["Qrr"].fill(0)
        gpu.mark_modified(stream=solve_stream)
    outcome = gpu.run(**kwargs, stream=solve_stream).to_host()
    assert outcome["metadata"]["morphology_generation"] == 1
    assert not np.array_equal(outcome["p"], reference["p"])
    if cp.cuda.runtime.getDeviceCount() > 1:
        with cp.cuda.Device(1):
            with pytest.raises(ValueError, match="Activate CUDA device"):
                gpu.run(**kwargs)
    del gpu, result, retained, outcome, repeated, total
    solve_stream.synchronize()
    consumer.synchronize()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    assert pool.total_bytes() >= pool.used_bytes()
