from weakref import ref

import miepython
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import jv, yv, spherical_jn, spherical_yn

from nrss_radial_qnative import RadialMorphology

E = 284.8
K = 2*np.pi*E/1239.84197
Q = np.array([0, 0.18, 0.414, 0.721, 1.0])


def table(ne, no=None):
    return {"energy_eV": [E-1, E+1], "n_e": [ne, ne], "n_o": [ne if no is None else no]*2}


def sphere(r, core=1.003+0.0003j, host=1+0j):
    return {"schema": "radial-morph/1", "case_ids": tuple(f"radius {x}" for x in range(len(r))),
            "material_ids": ("sphere", "host"), "density_mode": "volume_fraction",
            "r_nm": np.array(r, dtype=float).reshape(len(r), -1),
            "phi": np.broadcast_to(np.array([1., 0.])[None, :, None], (len(r), 2, np.size(r)//len(r))).copy(),
            "Qrr": np.zeros((len(r), 2, np.size(r)//len(r))),
            "core_phi": np.tile([1., 0.], (len(r), 1)), "exterior_phi": np.tile([0., 1.], (len(r), 1))}, {
                "sphere": table(core), "host": table(host)}


def run(payload, optics, **options):
    return RadialMorphology.from_radial_v1(payload, optics=optics).run(
        **{"energy_eV": E, "q_nm_inv": Q, "include_amplitudes": True, **options})


def peak_error(x, reference):
    return np.max(np.abs(x-reference)) / np.max(np.abs(reference))


def sectors(result):
    return (result["I_para"] - result["I_perp"])/(result["I_para"] + result["I_perp"])


def independent_angles(a, b, mu, kh):
    from numpy.polynomial import Legendre
    ell = np.arange(1, len(a)+1)
    polynomials = [Legendre.basis(n) for n in ell]
    pi = np.array([p.deriv()(mu) for p in polynomials])
    tau = ell[:, None]*(ell+1)[:, None]*np.array([p(mu) for p in polynomials]) - mu*pi
    w = (2*ell+1)/(ell*(ell+1))
    return (1j/kh)*np.stack([(w*a)@tau+(w*b)@pi, (w*a)@pi+(w*b)@tau])


def test_cuda_maxwell_tile_planner_respects_scratch_and_q_cap():
    from nrss_radial_qnative._cuda import maxwell_tiles

    budget = 192*2**20
    assert maxwell_tiles((80, 188, 501), 2, 240, None, 0, None, budget) == (16, 64, 501)
    assert maxwell_tiles((2000, 1, 501), 2, 240, None, 0, None, budget) == (800, 1, 501)
    assert maxwell_tiles((2000, 2, 501), 2, 240, None, 0, None, budget) == (512, 2, 501)
    assert maxwell_tiles((2000, 3, 501), 2, 240, None, 0, None, budget) == (341, 3, 501)
    assert maxwell_tiles((9, 13, 501), 2, 240, None, 0, None, budget) == (9, 13, 501)
    assert maxwell_tiles((2000, 15, 501), 2, 240, None, 0, None, budget) == (68, 15, 501)
    assert maxwell_tiles((2000, 16, 501), 2, 240, None, 0, None, budget) == (16, 16, 501)
    assert maxwell_tiles((2000, 3, 501), 2, 10, 1, 2, 12, 7*3464) == (2, 3, 1)
    assert maxwell_tiles((2000, 3, 501), 2, 10, 1, 2, 12, 2*3464) == (2, 1, 1)
    assert maxwell_tiles((80, 188, 501), 2, 240, 41, 0, None, budget) == (16, 64, 41)
    batch, energy, q_chunk = maxwell_tiles((80, 188, 501), 2, 240, None, 100, None, 2**20)
    assert (batch, energy) == (1, 1)
    assert 0 < q_chunk < 501
    with pytest.raises(MemoryError, match="one CUDA Maxwell tile"):
        maxwell_tiles((80, 188, 501), 2, 240, 501, 0, None, 1)


def test_borrow_copy_mixed_materials_and_bad_inputs():
    data, optics = sphere([[18, 18.3, 19.4]])
    original = data["phi"]
    old_reference = ref(original)
    borrowed = RadialMorphology.from_radial_v1(data, optics=optics)
    copied = RadialMorphology.from_radial_v1(data, optics=optics, copy=True)
    assert borrowed.to_radial_v1()["phi"] is original
    assert copied.to_radial_v1()["phi"] is not original
    bad = dict(data, r_nm=data["r_nm"][:, ::-1])
    with pytest.raises(ValueError, match="contiguous"):
        RadialMorphology.from_radial_v1(bad, optics=optics)
    bad["r_nm"] = bad["r_nm"].copy()
    with pytest.raises(ValueError, match="radius 0"):
        RadialMorphology.from_radial_v1(bad, optics=optics)
    with pytest.raises(ValueError, match="outside"):
        borrowed.run(energy_eV=100, q_nm_inv=Q)
    with pytest.raises(ValueError, match="nonnegative"):
        borrowed.run(energy_eV=E, q_nm_inv=[0, -0.2])
    with pytest.raises(ValueError, match="Missing optical table"):
        RadialMorphology.from_radial_v1(data, optics={})
    del data, original
    assert borrowed.to_radial_v1()["phi"] is old_reference()
    assert borrowed.run(energy_eV=E, q_nm_inv=0)["metadata"]["solver"] == "maxwell"


def test_born_analytic_sphere_and_numerical_wedges():
    n, r = 1.003+0.0003j, 25.125
    data, optics = sphere([[r]], core=n)
    f = run(data, optics, solver="born", geometry="unit", chi_deg=np.linspace(-45,45,10001))
    radial = np.r_[r**3/3, r**2*spherical_jn(1,Q[1:]*r)/Q[1:]]
    s = K**2*(n**2-1)*radial
    p = (1-0.5*(Q/K)**2)*s
    np.testing.assert_allclose(f["p"][0,0], p, rtol=1e-12)
    np.testing.assert_allclose(f["s"][0,0], s, rtol=1e-12)
    mean = trapezoid(f["I_chi"], f["chi_deg"], axis=-1)/90
    np.testing.assert_allclose(f["I_para"], mean, rtol=2e-9)
    assert (sectors(f)[..., 1:] < 0).all()
    g = run(data, optics, q_nm_inv=[0, 1.0, 3.0], result_layout="i_a", solver="born")
    assert g["q_supported"].tolist() == [[[True, True, False]]]
    assert np.isnan(g["A"][..., -1]).all()
    with pytest.raises(ValueError, match="forward"):
        run(data, optics, q_nm_inv=[3.0], unsupported_q="raise")


def test_zero_contrast_and_mie_complex_amplitudes():
    radii = [17.125, 25.125, 36.875]
    data, optics = sphere([[r] for r in radii])
    out = run(data, optics, geometry="unit", multipole_order=106)
    for i, radius in enumerate(radii):
        a, b = miepython.an_bn(1.003-0.0003j, radius*K, 106)
        expected = independent_angles(a, b, 1-0.5*(Q/K)**2, K)
        observed = np.stack([out["p"][i,0], out["s"][i,0]])
        assert peak_error(observed, expected) < 1e-8
    null, null_optics = sphere([[0, 1, 2.4]], core=1+0.002j, host=1+0.002j)
    for solver in ("maxwell", "born", "distorted_born"):
        out = run(null, null_optics, solver=solver, result_layout="i_a")
        np.testing.assert_array_equal(out["I"], 0)
        assert np.isnan(out["A"]).all()
        assert not out["A_valid"].any()


def test_uniform_layers_and_regular_origin():
    radius = 17.125
    data, optics = sphere([[radius]])
    baseline = run(data, optics)
    for mesh in ([0.0, 1.1, 3.5, 14.0, radius], [2.25, 3.5, 14.0, radius]):
        layered, _ = sphere([mesh])
        out = run(layered, optics, radial_step_nm=0.022)
        assert peak_error(out["p"], baseline["p"]) < 1e-8
        assert peak_error(out["s"], baseline["s"]) < 1e-8


def shell(order=0.4):
    data, optics = sphere([[23.15, 24, 26.3]], core=1.005+0.001j, host=0.998+0.001j)
    optics["layer"] = table(1.007+0.001j, 0.998+0.0003j)
    data["material_ids"] += ("layer",)
    data["core_phi"] = np.array([[1., 0., 0.]])
    data["exterior_phi"] = np.array([[0., 1., 0.]])
    data["phi"] = np.array([[[0., 0., 0.], [0., 0., 0.], [1., 1., 1.]]])
    data["Qrr"] = np.array([[[0., 0., 0.], [0., 0., 0.], [order, order, order]]])
    return data, optics


def test_fractional_order_shell_against_bessel():
    order = -0.4
    data, optics = shell(order)
    actual = run(data, optics, geometry="bulk", multipole_order=85)
    nh = optics["host"]["n_e"][0]
    nc = optics["sphere"]["n_e"][0]
    ne, no = optics["layer"]["n_e"][0], optics["layer"]["n_o"][0]
    scalar = ((ne+2*no)/3)**2 + (2/9)*(ne-no)**2*(-2*order)
    anisotropy = (2/3)*(ne**2-no**2)*order
    er, et = scalar+anisotropy, scalar-anisotropy/2
    a, b = [], []
    left, _, right = data["r_nm"][0]
    for l in range(1, 86):
        for tm, coefficients in ((True, a), (False, b)):
            nu = np.sqrt(0.25+l*(l+1)*et/er)-0.5 if tm else l
            # SciPy's real-order Bessel oracle needs a real fractional order.
            if tm and abs(nu.imag) > 1e-12:
                import mpmath
                j, y = (lambda n,z: complex(mpmath.besselj(n,z))), (lambda n,z: complex(mpmath.bessely(n,z)))
            else:
                nu = float(np.real(nu))
                j, y = jv, yv
            nt = np.sqrt(et)
            def state(radius, f):
                z = K*nt*radius
                v = np.sqrt(np.pi*z/2) * f(nu+0.5, z)
                vp = np.sqrt(np.pi*z/2) * f(nu-0.5, z)-nu*v/z
                return [v, vp/nt if tm else vp*nt]
            zc = K*nc*left
            u0 = zc*spherical_jn(l,zc)
            v0 = zc*spherical_jn(l-1,zc)-l*spherical_jn(l,zc)
            pair = np.linalg.solve(np.array([state(left,j),state(left,y)]).T, [u0,v0/nc if tm else v0*nc])
            u,v = np.array([state(right,j),state(right,y)]).T @ pair
            z = K*nh*right
            f = spherical_jn(l,z)
            fd = z*spherical_jn(l-1,z)-l*f
            h = f+1j*spherical_yn(l,z)
            hd = fd+1j*(z*spherical_yn(l-1,z)-l*spherical_yn(l,z))
            n = 1/nh if tm else nh
            coefficients.append((u*n*fd-v*z*f)/(u*n*hd-v*z*h))
    expected = independent_angles(np.array(a), np.array(b), 1-0.5*(Q/K)**2, K*nh)
    assert peak_error(np.stack([actual["p"][0,0],actual["s"][0,0]]), expected) < 1e-7


def test_distorted_born_first_variation_and_refinement():
    data, optics = shell(0.4)
    iso, _ = shell(0)
    positive, _ = shell(0.4e-3)
    negative, _ = shell(-0.4e-3)
    # In this model the trace is piecewise linear in Q. Match the negative
    # trace with a three-point, positive-side stencil and independent solves.
    twice, _ = shell(0.8e-3)
    kwargs = {"include_amplitudes": True, "radial_step_nm": 0.03}
    p0 = run(iso, optics, **kwargs)
    p1 = run(positive, optics, **kwargs)
    p2 = run(twice, optics, **kwargs)
    d = run(data, optics, solver="distorted_born", **kwargs)
    for key in ("p", "s"):
        slope = (-3*p0[key]+4*p1[key]-p2[key])/(2e-3)
        assert peak_error(d[key]-p0[key], slope) < 1e-6
    assert run(negative, optics)["metadata"]["solver"] == "maxwell"
    coarse = run(data, optics, radial_step_nm=0.05, multipole_order=95)
    fine = run(data, optics, radial_step_nm=0.025, multipole_order=115)
    assert np.max(abs(sectors(coarse)-sectors(fine))) < 1e-6


def test_centered_weak_contrast_limit():
    payload, _ = shell(-0.3)
    h = 1e-3
    contrasts = {"sphere": (0.006,0.006), "host": (0,0), "layer": (0.007,-0.002)}
    plus = {name: table(1+h*ne,1+h*no) for name,(ne,no) in contrasts.items()}
    minus = {name: table(1-h*ne,1-h*no) for name,(ne,no) in contrasts.items()}
    forward = [run(payload, table, geometry="unit", solver=solver) for solver in ("maxwell","born")
               for table in (plus,minus)]
    for key in ("p", "s"):
        maxwell = (forward[0][key]-forward[1][key])/(2*h)
        born = (forward[2][key]-forward[3][key])/(2*h)
        assert peak_error(maxwell,born) < 1e-6


def test_distorted_plan_reuses_matching_baselines_and_rejects_changes():
    a, optics = shell()
    b, _ = shell(-0.2)
    prep = RadialMorphology.from_radial_v1(a, optics=optics)
    options = dict(energy_eV=[E,E+0.1], radial_step_nm=0.025)
    with pytest.raises(MemoryError):
        prep.prepare_distorted(max_bytes=1, **options)
    plan = prep.prepare_distorted(**options)
    payload = dict(a, case_ids=("B", "A"), r_nm=a["r_nm"][0].copy(),
                   **{key: np.concatenate((b[key], a[key])) for key in ("phi", "Qrr", "core_phi", "exterior_phi")})
    mix = RadialMorphology.from_radial_v1(payload, optics=optics)
    options |= dict(solver="distorted_born", include_amplitudes=True, q_nm_inv=Q, energy_chunk=1)
    exact = mix.run(**options)
    cached = mix.run(distorted_plan=plan, **options)
    assert cached["metadata"]["distorted_plan_bytes"] == plan.nbytes
    for key in ("p", "s"):
        assert peak_error(cached[key], exact[key]) < 1e-8
    payload["r_nm"][-1] += 0.03
    mix.mark_modified()
    with pytest.raises(ValueError, match="baseline differs"):
        mix.run(distorted_plan=plan, **options)
    prep.mark_modified()
    with pytest.raises(ValueError, match="mutation"):
        prep.run(distorted_plan=plan, **options)
    assert prep.run(energy_eV=E, q_nm_inv=0.1)["metadata"]["solver"] == "maxwell"


def test_absorbing_high_multipole_sphere_and_multienergy_unit():
    data, optics = sphere([[36.875]], core=1.35+0.22j)
    out = run(data,optics, geometry="unit", multipole_order=126)
    a, b = miepython.an_bn(1.35-0.22j, 36.875*K, 126)
    expected = independent_angles(a,b,1-0.5*(Q/K)**2,K)
    assert peak_error(np.stack([out["p"][0,0],out["s"][0,0]]),expected) < 1e-8
    layer, optics = shell()
    both = run(layer,optics,solver="born",geometry="unit",energy_eV=[E-0.2,E+0.2])
    for idx, e in enumerate([E-0.2,E+0.2]):
        one = run(layer,optics,solver="born",geometry="unit",energy_eV=e)
        np.testing.assert_allclose(both["p"][:,idx],one["p"][:,0],rtol=1e-13)


def test_two_slot_optical_tensor_and_explicit_density_law():
    from nrss_radial_qnative._optics import contrasts
    ne, no = np.array([[0.991+0.003j]]), np.array([[0.999+0.0002j]])
    order = np.array([-0.5,0.0,1.0])
    fraction = 0.64
    chi, core, baseline, trace, radial = contrasts(
        np.full((1,1,3),fraction), order.reshape(1,1,-1), np.array([[0.2]]), np.array([[0.1]]),
        ne,no,np)
    radial_axis = np.array([2.,-1.,3.])
    radial_axis /= np.linalg.norm(radial_axis)
    tangent = np.cross(radial_axis,np.array([0.,0.,1.]))
    tangent /= np.linalg.norm(tangent)
    extra = np.cross(radial_axis,tangent)
    eye = np.eye(3)
    T = lambda axis: (3*np.outer(axis,axis)-eye)/2
    n_e,n_o = ne.item(),no.item()
    mean = ((n_e+2*n_o)/3)**2-1
    full = lambda axis,s: (mean+2/9*(n_e-n_o)**2*s)*eye+2/3*(n_e*n_e-n_o*n_o)*s*T(axis)
    for j,s in enumerate(order):
        expected = full(radial_axis,s) if s>=0 else (full(tangent,-2*s)+full(extra,-2*s))/2
        actual = (chi.item()+baseline[0,0,j]+trace[0,0,j])*eye+radial[0,0,j]*T(radial_axis)
        np.testing.assert_allclose(actual,fraction*expected,atol=1e-16)
    np.testing.assert_allclose(core,0.1*mean)
    data,optics = sphere([[8.]])
    data["density_mode"] = "relative_density"
    data["phi"] *= 1.1
    with pytest.raises(ValueError,match="density_to_susceptibility"):
        RadialMorphology.from_radial_v1(data,optics=optics)
    data["density_to_susceptibility"] = "linear"
    assert np.isfinite(run(data,optics)["I_para"]).all()
