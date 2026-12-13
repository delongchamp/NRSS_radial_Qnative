import numpy as np
import pytest

from nrss_radial_qnative import RadialMorphology
from test_radial import E, Q, shell

pytestmark = pytest.mark.cuda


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
