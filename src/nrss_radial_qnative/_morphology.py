"""Borrowed radial morphology and the public scattering entry point."""

from collections.abc import Mapping
from contextlib import nullcontext
from numbers import Integral
from typing import Any

import numpy as np

from ._born import BornQuadrature
from ._maxwell import angular, coefficients, multipoles
from ._optics import contrasts, prepare_optics, sample_optics
from ._result import RadialResult

_HC_EV_NM = 1239.84197
_REQUIRED = ("r_nm", "phi", "Qrr", "core_phi", "exterior_phi")
_OPTIONAL = ("M", "Grr")


def _labels(value, name):
    if (not isinstance(value, tuple) or not value or any(not isinstance(x, str) or not x for x in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{name} must be a nonempty tuple of unique string labels")
    return value


def _positive_int(value, name, *, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} must be a positive integer" + (f" up to {maximum}" if maximum else ""))
    return int(value)


def _namespace(value):
    if hasattr(value, "__cuda_array_interface__"):
        import cupy as cp
        return cp
    return np


def _stream_context(xp, stream):
    if xp is np:
        if stream is not None:
            raise ValueError("stream requires a CUDA morphology")
        return nullcontext()
    return stream if stream is not None else xp.cuda.get_current_stream()


def _validate_fields(data, closure_tol, xp):
    r, phi, qrr, core, exterior = (data[key] for key in _REQUIRED)
    batch, materials = len(data["case_ids"]), len(data["material_ids"])
    if phi.ndim != 3 or phi.shape[:2] != (batch, materials) or not phi.shape[-1]:
        raise ValueError("phi must have shape [case, material, radius] with at least one knot")
    knots = phi.shape[-1]
    if r.shape not in ((knots,), (batch, knots)) or qrr.shape != phi.shape:
        raise ValueError("r_nm must be [R] or [B,R] and Qrr must match phi")
    if core.shape != (batch, materials) or exterior.shape != core.shape:
        raise ValueError("core_phi and exterior_phi must both have shape [case, material]")
    r = xp.broadcast_to(r, (batch, knots))
    checks = {
        "r_nm requires finite, nonnegative, strictly increasing radii with positive outer radius":
            xp.isfinite(r).all(axis=-1) & (r[:, 0] >= 0) & (r[:, -1] > 0) & (xp.diff(r, axis=-1) > 0).all(axis=-1),
        "Qrr requires finite values in [-0.5, 1] and isotropy at r=0":
            (xp.isfinite(qrr) & (qrr >= -0.5-1e-12) & (qrr <= 1+1e-12)).all(axis=(1,2))
            & ((r[:, 0] > 0) | (abs(qrr[:, :, 0] * phi[:, :, 0]) <= 1e-12).all(axis=1)),
    }
    for name, field in (("phi", phi), ("core_phi", core), ("exterior_phi", exterior)):
        axes = tuple(range(1, field.ndim))
        good = (xp.isfinite(field) & (field >= -1e-12)).all(axis=axes)
        if data["density_mode"] == "volume_fraction":
            closure = abs(field.sum(axis=1) - 1) <= closure_tol
            good &= (field <= 1+1e-12).all(axis=axes) & closure.reshape(batch, -1).all(axis=1)
        checks[f"{name} has invalid density values or volume closure"] = good
    if "M" in data:
        mass, moment = (data[key] for key in _OPTIONAL)
        if mass.shape != phi.shape or moment.shape != phi.shape:
            raise ValueError("M and Grr must both match phi")
        active = mass > 1e-12
        ratio = moment / xp.where(active, mass, 1)
        good = xp.isfinite(mass) & xp.isfinite(moment) & (mass >= -1e-13)
        good &= xp.where(active, abs(qrr-ratio) <= 3e-7 + 1e-7*abs(ratio),
                         (abs(qrr) <= 3e-7) & (abs(moment) <= 1e-12))
        checks["M/Grr must be finite and Qrr must match supported Grr/M"] = good.all(axis=(1,2))
    mask = xp.stack(tuple(checks.values()))
    if xp is not np:
        mask = mask.get()
    for message, valid in zip(checks, mask):
        if not valid.all():
            cases = tuple(label for label, ok in zip(data["case_ids"], valid) if not ok)
            raise ValueError(f"{message}; cases {cases}")


class RadialMorphology:
    """Validated radial material fields and calibrated optical tables.

    Borrowed arrays remain live and are retained by the morphology. Wait for
    outstanding consumers before mutating buffers, then call `mark_modified`.
    """

    @classmethod
    def from_radial_v1(cls, mapping: Mapping[str, Any], *, optics: Mapping[str, Any],
                       copy: bool = False, stream=None, producer_event=None,
                       closure_tol: float = 1e-7) -> "RadialMorphology":
        """Build from `radial-morph/1`; use a producer event for cross-stream inputs."""
        if mapping.get("schema") != "radial-morph/1":
            raise ValueError("schema must be 'radial-morph/1'")
        if not np.isfinite(closure_tol) or closure_tol < 0:
            raise ValueError("closure_tol must be finite and nonnegative")
        for key in _REQUIRED:
            if key not in mapping:
                raise ValueError(f"Missing required field {key}")
        if ("M" in mapping) != ("Grr" in mapping):
            raise ValueError("M and Grr must be supplied as a pair")
        obj = cls()
        obj._xp = xp = _namespace(mapping["phi"])
        obj._device = None if xp is np else xp.cuda.runtime.getDevice()
        obj._closure_tol = closure_tol
        obj._version = 0
        obj._event = None
        data = {"schema": mapping["schema"], "case_ids": _labels(mapping.get("case_ids"), "case_ids"),
                "material_ids": _labels(mapping.get("material_ids"), "material_ids"),
                "density_mode": mapping.get("density_mode")}
        if data["density_mode"] == "relative_density":
            if mapping.get("density_to_susceptibility") != "linear":
                raise ValueError("relative_density requires density_to_susceptibility='linear' in reference density units")
            data["density_to_susceptibility"] = "linear"
        elif data["density_mode"] != "volume_fraction":
            raise ValueError("density_mode must be 'volume_fraction' or 'relative_density'")
        keys = _REQUIRED + (_OPTIONAL if "M" in mapping else ())
        obj._copy_bytes = 0
        with _stream_context(xp, stream) as active_stream:
            if producer_event is not None:
                if active_stream is None:
                    raise ValueError("producer_event requires CUDA")
                active_stream.wait_event(producer_event)
            for key in keys:
                val = mapping[key]
                if _namespace(val) is not xp or (xp is not np and val.device.id != obj._device):
                    raise ValueError(f"{key}: mixed namespaces or CUDA devices")
                if copy:
                    array = xp.array(val, dtype=xp.float64, order="C", copy=True)
                    obj._copy_bytes += array.nbytes
                else:
                    if not isinstance(val, xp.ndarray) or val.dtype != xp.float64 or not val.flags.c_contiguous:
                        raise ValueError(f"{key} requires a C-contiguous float64 array when copy=False")
                    array = val
                data[key] = array
            _validate_fields(data, closure_tol, xp)
            obj._optics, obj._optics_upload = prepare_optics(optics, data["material_ids"], xp)
            if active_stream is not None:
                obj._event = active_stream.record()
        obj._data = data
        return obj

    def to_radial_v1(self) -> dict[str, Any]:
        """Return a new mapping pointing to the retained fields."""
        return dict(self._data)

    def wait_on(self, stream) -> None:
        """Order a CUDA consumer stream after the latest validated state."""
        if self._event is not None:
            stream.wait_event(self._event)

    def mark_modified(self, *, stream=None) -> None:
        """Validate an explicitly mutated borrow and invalidate its generation."""
        with _stream_context(self._xp, stream) as active:
            self._check_device()
            if active is not None:
                self.wait_on(active)
            _validate_fields(self._data, self._closure_tol, self._xp)
            self._version += 1
            if active is not None:
                self._event = active.record()

    def _check_device(self):
        if self._xp is not np and self._device != self._xp.cuda.runtime.getDevice():
            raise ValueError(f"Activate CUDA device {self._device} before using the morphology")

    def run(self, *, energy_eV, q_nm_inv, solver: str = "maxwell", geometry: str = "snell",
            total_chi_wedge_deg: float = 90.0, result_layout: str = "i_para_i_perp",
            result_residency: str | None = None, precision: str = "float64", stream=None,
            radial_step_nm: float = 0.025, multipole_order: int | None = None,
            extrapolate: bool = True, quadrature_order: int = 8, batch_chunk: int = 16,
            energy_chunk: int = 8, q_chunk: int | None = None, scratch_bytes: int = 96*2**20,
            include_amplitudes: bool = False, chi_deg=None, unsupported_q: str = "mask") -> RadialResult:
        """Evaluate scattering on real vacuum q, preserving the input case and axis order."""
        xp = self._xp
        self._check_device()
        if precision != "float64":
            raise ValueError("precision must be 'float64'")
        if geometry not in ("unit", "bulk", "snell"):
            raise ValueError("geometry must be 'unit', 'bulk' or 'snell'")
        if solver not in ("born", "maxwell", "distorted_born"):
            raise ValueError("solver must be 'born', 'maxwell' or 'distorted_born'")
        if result_layout not in ("i_para_i_perp", "i_only", "i_a"):
            raise ValueError("result_layout must be 'i_para_i_perp', 'i_only' or 'i_a'")
        if result_residency is None:
            result_residency = "host" if xp is np else "device"
        if result_residency not in ("host", "device") or (result_residency == "device" and xp is np):
            raise ValueError("result_residency must be 'host' or CUDA 'device'")
        if unsupported_q not in ("mask", "raise"):
            raise ValueError("unsupported_q must be 'mask' or 'raise'")
        if not np.isfinite(radial_step_nm) or radial_step_nm <= 0:
            raise ValueError("radial_step_nm must be positive and finite")
        if not np.isfinite(total_chi_wedge_deg) or not 0 < total_chi_wedge_deg <= 180:
            raise ValueError("total_chi_wedge_deg must be in (0, 180]")
        if multipole_order is not None:
            multipole_order = _positive_int(multipole_order, "multipole_order", maximum=512)
        quadrature_order = _positive_int(quadrature_order, "quadrature_order", maximum=64)
        batch_chunk = _positive_int(batch_chunk, "batch_chunk")
        energy_chunk = _positive_int(energy_chunk, "energy_chunk")
        scratch_bytes = _positive_int(scratch_bytes, "scratch_bytes")
        if q_chunk is not None:
            q_chunk = _positive_int(q_chunk, "q_chunk")
        with _stream_context(xp, stream) as active:
            if active is not None:
                self.wait_on(active)
            energy = self._axis(energy_eV, "energy_eV")
            q = self._axis(q_nm_inv, "q_nm_inv")
            chi = self._axis(chi_deg, "chi_deg") if chi_deg is not None else None
            data = self._solve(energy, q, chi, solver, geometry, total_chi_wedge_deg, result_layout,
                               radial_step_nm, multipole_order, extrapolate, quadrature_order, batch_chunk,
                               energy_chunk, q_chunk, scratch_bytes, include_amplitudes, unsupported_q)
            metadata = data["metadata"]
            metadata["result_residency"] = "host" if xp is np else "device"
            event = active.record() if active is not None else None
            owner = (self, active, energy_eV, q_nm_inv, chi_deg)
            result = RadialResult(data, event=event, owner=owner)
        return result.to_host() if result_residency == "host" else result

    def _axis(self, value, name):
        xp = self._xp
        if hasattr(value, "__cuda_array_interface__"):
            if xp is np or value.device.id != self._device:
                raise ValueError(f"{name} is on the wrong device")
        source = xp.asarray(value)
        if source.dtype.kind not in "fiu":
            raise ValueError(f"{name} requires real numeric values")
        axis = xp.atleast_1d(source.astype(xp.float64, copy=False))
        if axis.ndim != 1 or not axis.size:
            raise ValueError(f"{name} must be a nonempty one-dimensional grid")
        return axis

    def _solve(self, energy, q, chi, solver, geometry, wedge, layout, step, order, extrapolate,
               quadrature, batch_chunk, energy_chunk, q_chunk, scratch, amplitudes, unsupported_q):
        xp, data = self._xp, self._data
        case_ids = data["case_ids"]
        coord_ok = ((energy > 0) & xp.isfinite(energy)).all() & ((q >= 0) & xp.isfinite(q)).all()
        coord_ok = coord_ok if chi is None else coord_ok & xp.isfinite(chi).all()
        if not bool(coord_ok):
            raise ValueError("energy_eV must be positive, q_nm_inv nonnegative and coordinates finite")
        k0 = (2*np.pi/_HC_EV_NM)*energy
        ns = sample_optics(self._optics, energy, xp)
        r = xp.broadcast_to(data["r_nm"], (len(case_ids), data["phi"].shape[-1]))
        shape = (len(case_ids), energy.size, q.size)
        result = {"case_ids": case_ids, "energy_eV": energy, "q_nm_inv": q}
        channels = ("I_para", "I_perp") if layout == "i_para_i_perp" else ("I",)
        if layout == "i_a":
            channels += ("A",)
            result["A_valid"] = xp.empty(shape, dtype=bool)
        for channel in channels:
            result[channel] = xp.empty(shape, dtype=xp.float64)
        if amplitudes:
            result["p"], result["s"] = (xp.empty(shape, dtype=xp.complex128) for _ in range(2))
        if chi is not None:
            result["chi_deg"] = chi
            result["I_chi"] = xp.empty((*shape, chi.size), dtype=xp.float64)
            chi_weight = xp.cos(xp.deg2rad(chi))**2
        result["q_supported"] = xp.empty(shape, dtype=bool)
        born = BornQuadrature(xp, quadrature) if solver == "born" else None
        w = np.deg2rad(wedge)
        sector_weight = np.sin(w)/(2*w)
        max_order = 0
        legal, valid_wave, diagnostic_tiles = [], [], []
        for b0 in range(0, len(case_ids), batch_chunk):
            b = slice(b0, min(b0+batch_chunk, len(case_ids)))
            for e0 in range(0, energy.size, energy_chunk):
                e = slice(e0, min(e0+energy_chunk, energy.size))
                exc, core, scalar, trace, ani = contrasts(data["phi"][b], data["Qrr"][b],
                                                         data["core_phi"][b], data["exterior_phi"][b],
                                                         ns[0][e], ns[1][e], xp)
                host = xp.ones_like(exc) if geometry == "unit" else xp.sqrt(1 + exc)
                kh = k0[e][None, :] * host
                nonzero = (abs(core) > 0) | ((abs(scalar) + abs(trace) + abs(ani)) > 0).any(axis=-1)
                if born is None:
                    base = host[..., None]**2 + scalar
                    inc = (trace + ani, trace - ani/2)
                    er, et = (base, base) if solver == "distorted_born" else (base + inc[0], base + inc[1])
                    cutoffs, effective = multipoles(r[b], host, host**2+core, er, et, k0[e], order, xp)
                    max_order = max(max_order, effective)
                    a, bb = coefficients(r[b], host, host**2+core, er, et, k0[e], cutoffs, effective, step,
                                         extrapolate, inc if solver == "distorted_born" else None, xp)
                    valid_wave.append((xp.isfinite(a).all(axis=(1, 2)) & xp.isfinite(bb).all(axis=(1, 2))
                                       & (abs(er) > 1e-12).all(axis=(1, 2))))
                    diagnostic_tiles.append(case_ids[b])
                span = q.size if q_chunk is None else q_chunk
                if born is not None:
                    bytes_per_q = (b.stop-b.start)*(e.stop-e.start)*max(1, r.shape[-1]-1)*quadrature*192
                    span = max(1, min(span, scratch//bytes_per_q))
                for q0 in range(0, q.size, span):
                    qs = slice(q0, min(q0+span, q.size))
                    mu, qh, support = _geometry(k0[e], q[qs], host, geometry, xp)
                    idx = (b, e, qs)
                    result["q_supported"][idx] = support
                    if unsupported_q == "raise":
                        legal.append(support.all())
                    if born is not None:
                        p, s = born.amplitudes(r[b], core, scalar + trace, ani, k0[e], mu, qh, xp)
                    else:
                        p, s = angular(a, bb, mu, kh, xp)
                    p = xp.where(nonzero[..., None], p, 0)
                    s = xp.where(nonzero[..., None], s, 0)
                    P, T = abs(p)**2, abs(s)**2
                    average, difference = (P+T)/2, (P-T)*sector_weight
                    if layout == "i_para_i_perp":
                        result["I_para"][idx] = xp.where(support, average + difference, xp.nan)
                        result["I_perp"][idx] = xp.where(support, average - difference, xp.nan)
                    else:
                        result["I"][idx] = xp.where(support, average, xp.nan)
                    if layout == "i_a":
                        valid = support & (average > 0)
                        result["A_valid"][idx] = valid
                        result["A"][idx] = xp.where(valid, difference/xp.where(valid, average, 1), xp.nan)
                    if amplitudes:
                        result["p"][idx] = xp.where(support, p, xp.nan)
                        result["s"][idx] = xp.where(support, s, xp.nan)
                    if chi is not None:
                        intensity = P[..., None]*chi_weight + T[..., None]*(1-chi_weight)
                        result["I_chi"][idx] = xp.where(support[..., None], intensity, xp.nan)
        if legal and not bool(xp.stack(legal).all()):
            raise ValueError("q_nm_inv contains bins outside the validated forward propagation domain")
        if valid_wave:
            valid = xp.concatenate(valid_wave)
            if xp is not np:
                valid = valid.get()
            bad = set(c for tile in diagnostic_tiles for c in tile) if not valid.size else set()
            labels = (label for tile in diagnostic_tiles for label in tile)
            bad.update(label for label, ok in zip(labels, valid) if not ok)
            if bad:
                raise FloatingPointError(f"Ill-conditioned radial Maxwell propagation for cases {sorted(bad)}")
        result["metadata"] = dict(schema="radial-morph/1", solver=solver, geometry=geometry,
                                  backend="numpy" if xp is np else "cupy", precision="float64", device=self._device,
                                  intensity_units="nm^2", normalization="unit incident center field",
                                  wedge_deg=float(wedge), outer_boundary="step to isotropic exterior at last knot",
                                  core_boundary="isotropic core below first knot", radial_interpolation="linear contrasts",
                                  radial_step_nm=step if max_order else None, multipole_order=max_order or None,
                                  extrapolate=bool(extrapolate) if max_order else None, morphology_generation=self._version,
                                  copied_field_bytes=self._copy_bytes, optics_upload_bytes=self._optics_upload,
                                  quadrature_order=quadrature if born else None,
                                  quadrature_upload_bytes=born.upload_bytes if born else 0)
        return result


def _geometry(k0, q, host, geometry, xp):
    u = (q[None, None, :]/k0[None, :, None])**2/2
    mu_vacuum = 1 - u
    supported = xp.broadcast_to(mu_vacuum >= 0, (*host.shape, q.size))
    if geometry != "snell":
        return xp.broadcast_to(mu_vacuum, supported.shape), host[..., None]*q, supported
    index = host[..., None]
    transverse = u*(2-u)
    supported = supported & ((index.imag > 0) | (transverse <= index.real**2))
    ratio = xp.where(supported, transverse/index**2, 0)
    mu = xp.sqrt(1-ratio)
    # Rationalize 1-mu, expressing the square root as a vacuum-q multiple.
    qh = q * xp.sqrt(xp.where(supported, (2-u)/(1+mu), 0))
    return mu, qh, supported
