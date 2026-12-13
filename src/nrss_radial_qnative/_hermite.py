"""Oriented endpoint response and projected Hermite sweeps."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._maxwell import angular, coefficients, multipoles, oriented_response
from ._optics import contrasts

_EPS = np.finfo(float).eps
_FLAG_LABELS = {1: "short_chord", 2: "outside_chord", 4: "path_reversal", 8: "excess_residual",
                16: "insufficient_endpoint_modes", 32: "nonfinite_projection", 64: "identical", 128: "fallback"}


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class HermiteSweep:
    """An ordered path of case IDs per compatible, fixed-composition family.

    Supply common reference positions, a tuple of position tuples, or a stride.
    """

    families: tuple[tuple[str, ...], ...]
    reference_indices: tuple | None = None
    stride: int | None = None
    adaptive: bool = False
    max_references: int | None = None
    residual_limit: float | None = None
    on_invalid: str = "raise"
    verify: bool = False
    sector_tolerance: float = 5e-5
    anisotropy_tolerance: float = 5e-6
    diagnostics: bool = False

    def __post_init__(self):
        families = tuple(self.families)
        if not families or any(isinstance(family, str) for family in families):
            raise ValueError("families must contain sequences of case IDs")
        families = tuple(tuple(family) for family in families)
        if any(not family or any(not isinstance(name, str) or not name for name in family) for family in families):
            raise ValueError("families must contain at least one case ID per family")
        object.__setattr__(self, "families", families)
        if (self.reference_indices is None) == (self.stride is None):
            raise ValueError("Choose reference_indices or stride")
        if self.stride is not None:
            _integer(self.stride, "stride")
        else:
            refs = tuple(self.reference_indices)
            if refs and not isinstance(refs[0], Integral):
                refs = tuple(tuple(group) for group in refs)
                if len(refs) != len(families):
                    raise ValueError("Provide one reference list per family")
            object.__setattr__(self, "reference_indices", refs)
        if self.max_references is not None:
            _integer(self.max_references, "max_references")
        if self.on_invalid not in ("raise", "maxwell"):
            raise ValueError("on_invalid must be 'raise' or 'maxwell'")
        for name in ("residual_limit", "sector_tolerance", "anisotropy_tolerance"):
            value = getattr(self, name)
            if value is None and name == "residual_limit":
                continue
            if value is None or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def _indices(self, family):
        size = len(self.families[family])
        if self.stride is not None:
            refs = tuple(range(0, size, self.stride))
            return refs if refs[-1] == size-1 else (*refs, size-1)
        refs = self.reference_indices
        if refs and isinstance(refs[0], tuple):
            refs = refs[family]
        refs = tuple(_integer(value, "reference index", 0) for value in refs)
        if not refs or refs[0] != 0 or refs[-1] != size-1 or tuple(sorted(set(refs))) != refs:
            raise ValueError("reference_indices must be strictly increasing and include both family endpoints")
        return refs


@dataclass(frozen=True, eq=False)
class HermitePlan:
    """A device- and generation-bound collection of oriented endpoint maps."""

    _owner: object
    _generation: int
    _energy: object
    _settings: tuple
    _sweep: HermiteSweep
    _coefficients: object
    _weights: object
    _slots: tuple[dict, ...]
    _event: object

    @property
    def nbytes(self):
        return self._energy.nbytes + self._coefficients.nbytes + self._weights.nbytes

    def _check(self, owner, energy, settings, stream):
        if self._owner is not owner or self._generation != owner._version:
            raise ValueError("Hermite plan requires its original, unmodified morphology")
        if self._event is not None:
            stream.wait_event(self._event)
        if self._settings != settings or not bool(owner._xp.array_equal(self._energy, energy)):
            raise ValueError("Hermite plan energy axis or numerical controls have changed")


def _cell_measure(r, xp):
    width = xp.diff(r, axis=-1)
    if r.shape[-1] == 1:
        return r*r
    centered = (width[:, :-1] + width[:, 1:])/2
    return r*r*xp.concatenate((width[:, :1], centered, width[:, -1:]), axis=-1)


def _inner(radial, tangential, other_r, other_t, measure, xp):
    return xp.sum((radial.conj()*other_r + 2*tangential.conj()*other_t).real*measure, axis=-1)


def _coordinates(er, et, r, left, right, xp, residual_limit, details=False):
    measure = _cell_measure(r, xp)[:, None, None]
    start_r, start_t = er[:, left:left+1], et[:, left:left+1]
    end_r, end_t = er[:, right:right+1], et[:, right:right+1]
    dr, dt = end_r - start_r, end_t - start_t
    yr, yt = er[:, left+1:right] - start_r, et[:, left+1:right] - start_t
    norm = _inner(dr, dt, dr, dt, measure, xp)
    scale = xp.maximum(_inner(start_r, start_t, start_r, start_t, measure, xp),
                       _inner(end_r, end_t, end_r, end_t, measure, xp))
    floor = (128*_EPS)**2 * scale
    short = norm <= floor
    safe = xp.where(short, 1, norm)
    raw = xp.where(short, 0, _inner(dr, dt, yr, yt, measure, xp)/safe)
    identical = xp.all((yr == 0) & (yt == 0), axis=-1) & xp.all((dr == 0) & (dt == 0), axis=-1)
    slack = 128*_EPS
    outside = (raw < -slack) | (raw > 1+slack)
    backwards = xp.diff(raw, axis=1) < -slack
    outside[:, 1:] |= backwards
    t = xp.clip(raw, 0, 1)
    ur, ut = yr-t[..., None]*dr, yt-t[..., None]*dt
    radius = xp.sqrt(_inner(ur, ut, ur, ut, measure, xp)/safe)
    nonfinite = ~xp.isfinite(raw) | ~xp.isfinite(radius)
    invalid = (short & ~identical) | outside | nonfinite
    if residual_limit is not None:
        invalid |= radius > residual_limit
    diagnostic = None
    if details:
        flags = (short & ~identical).astype(xp.uint8) | ((raw < -slack) | (raw > 1+slack)).astype(xp.uint8)*2
        flags[:, 1:] |= backwards.astype(xp.uint8)*4
        if residual_limit is not None:
            flags |= (radius > residual_limit).astype(xp.uint8)*8
        flags |= nonfinite.astype(xp.uint8)*32 | identical.astype(xp.uint8)*64
        diagnostic = (raw, xp.sqrt(norm), flags)
    return t, ur, ut, dr, dt, radius, identical, invalid, diagnostic


def _contract(weights, radial, tangential):
    """Apply complex bilinear response maps without forming a target-wave-knot array."""
    def product(weights, perturbation):
        return (perturbation.swapaxes(1, 2) @ weights.swapaxes(-1, -2)).swapaxes(1, 2)
    return (product(weights[0], tangential),
            product(weights[1], tangential) + product(weights[2], radial))


def _interpolate(f0, f1, w0, w1, t, ur, ut, dr, dt):
    t = t[..., None]
    left, right = 1-t, t
    curvature = t*left
    v0r, v0t = left*(ur + curvature*dr), left*(ut + curvature*dt)
    v1r, v1t = right*(ur - curvature*dr), right*(ut - curvature*dt)
    response0, response1 = _contract(w0, v0r, v0t), _contract(w1, v1r, v1t)
    blend = t*t*(3-2*t)
    return tuple(a[:, None] + blend*(b-a)[:, None] + v0 + v1
                 for a, b, v0, v1 in zip(f0, f1, response0, response1))


def _permittivity(data, rows, ns, e, geometry, xp):
    exc, core, scalar, trace, angular = contrasts(data["phi"][rows], data["Qrr"][rows],
                                                 data["core_phi"][rows], data["exterior_phi"][rows],
                                                 ns[0][e], ns[1][e], xp)
    host = xp.ones_like(exc) if geometry == "unit" else xp.sqrt(1+exc)
    base = host[..., None]**2 + scalar
    nonzero = (abs(core) > 0) | ((abs(scalar)+abs(trace)+abs(angular)) > 0).any(axis=-1)
    return host, host**2+core, base+trace+angular, base+trace-angular/2, nonzero


def _storage_order(data, r, ns, k0, geometry, order, xp):
    if order is not None:
        return order
    ne, no = ns
    mean = (ne + 2*no)/3
    base = abs((mean - 1)*(mean + 1)).max(axis=-1)
    anis = ((2/9)*abs(ne-no)**2 + (2/3)*abs((ne-no)*(ne+no))).max(axis=-1)
    radial_extent = r[:, -1].max()
    density = xp.stack(tuple(data[key].sum(axis=1).max() for key in ("phi", "core_phi", "exterior_phi"))).max()
    size = float((k0*radial_extent*xp.sqrt(1 + 1.001*density*((2 if geometry == "unit" else 1)*base + anis))).max())
    if not np.isfinite(size):
        raise ValueError("Hermite permittivity envelope is nonfinite")
    return min(512, int(np.ceil(size + 4.05*np.cbrt(size) + 8)))


class HermiteEngine:
    """Stream optical family blocks and reuse adjacent endpoint responses."""

    def __init__(self, owner, sweep, energy, k0, ns, r, geometry, step, order, extrapolate, plan=None):
        self.owner, self.xp, self.data = owner, owner._xp, owner._data
        self.sweep, self.plan = sweep, plan
        self.energy, self.k0, self.ns, self.r = energy, k0, ns, r
        self.geometry, self.step, self.order, self.extrapolate = geometry, step, order, extrapolate
        labels = self.data["case_ids"]
        mapping = {label: i for i, label in enumerate(labels)}
        supplied = [label for family in sweep.families for label in family]
        if len(supplied) != len(mapping) or len(set(supplied)) != len(supplied) or set(supplied) != set(mapping):
            raise ValueError("Hermite families must contain each input case ID exactly once")
        self.rows = tuple(tuple(mapping[label] for label in family) for family in sweep.families)
        self.refs = [sweep._indices(i) for i in range(len(self.rows))]
        self.residual_limit = 0.25 if sweep.adaptive and sweep.residual_limit is None else sweep.residual_limit
        if sweep.max_references is not None and max(map(len, self.refs)) > sweep.max_references:
            raise ValueError("max_references is smaller than the requested initial reference set")
        self.width = _storage_order(self.data, r, ns, k0, geometry, order, self.xp)
        self.origin_families = self._check_families()
        self.family_fallback = dict.fromkeys(self.origin_families, "regular_origin")
        self.diagnostics = {}
        self.stats = dict(reference_profiles=0, interpolated_profiles=0, fallback_profiles=0,
                          identical_reuses=0, reference_builds=0, cached_reference_profiles=0,
                          radial_integrations=0, endpoint_batches=0, exact_batches=0, verification_solves=0,
                          retained_bytes=plan.nbytes if plan else 0, peak_endpoint_map_bytes=0,
                          max_scratch_estimate=0, family_chunk=0, energy_chunk=0, q_chunk=0,
                          min_t=None, max_t=None, max_residual_ratio=0.0, fallback_reasons={},
                          family_energy_tiles=0, angular_tiles=0, packed_control_d2h_bytes=0,
                          refinements=0, worst_verification_sector=0.0, worst_verification_A=0.0)

    def _readback(self, values):
        if self.xp is np:
            return values
        self.stats["packed_control_d2h_bytes"] += values.nbytes
        return values.get()

    def _check_families(self):
        xp = self.xp
        leaders = xp.asarray([family[0] for family in self.rows])
        followers = xp.asarray([row for family in self.rows for row in family[1:]], dtype=np.int64)
        references = xp.asarray([family[0] for family in self.rows for _ in family[1:]], dtype=np.int64)
        same = xp.asarray(True)
        for start in range(0, followers.size, 256):
            part = slice(start, start+256)
            for field in (self.r, self.data["phi"], self.data["core_phi"], self.data["exterior_phi"]):
                same &= xp.all(field[followers[part]] == field[references[part]])
        if not bool(same):
            raise ValueError("Hermite families require identical radial grids, composition, core and exterior")
        origins = self.r[leaders, 0] == 0
        origins = np.flatnonzero(origins if xp is np else origins.get())
        if len(origins) and self.sweep.on_invalid == "raise":
            raise ValueError("Hermite sensitivity requires a positive first radial knot")
        return set(origins.tolist())

    def _groups(self):
        groups = {}
        for family, rows in enumerate(self.rows):
            groups.setdefault((len(rows), self.refs[family], self.family_fallback.get(family)), []).append(family)
        return groups.values()

    def _scratch_per_pair(self, n, chi_count):
        knots = self.r.shape[-1]
        map_bytes = 16*self.width*(2 + 3*knots)
        radial = 4*map_bytes + n*(512*knots + 256*self.width + 1024)
        angular = n*(160 + 24*chi_count)
        return radial, angular

    def check_scratch(self, scratch, chi_count):
        minimum = sum(self._scratch_per_pair(max(map(len, self.rows)), chi_count))
        if scratch < minimum:
            raise MemoryError(f"Hermite needs at least {minimum} scratch bytes for one family and energy")

    def _blocks(self, families, scratch, batch, energies, q_count, chi_count):
        radial, angular = self._scratch_per_pair(len(self.rows[families[0]]), chi_count)
        q_tile = min(q_count, (scratch-radial)//angular)
        per_pair = radial + angular*q_tile
        pairs = scratch//per_pair
        e_tile = min(energies, self.energy.size, pairs)
        f_tile = min(batch, len(families), pairs//e_tile)
        self.stats["max_scratch_estimate"] = max(self.stats["max_scratch_estimate"], f_tile*e_tile*per_pair)
        self.stats["family_chunk"] = max(self.stats["family_chunk"], f_tile)
        self.stats["energy_chunk"] = max(self.stats["energy_chunk"], e_tile)
        self.stats["q_chunk"] = max(self.stats["q_chunk"], q_tile)
        for start in range(0, len(families), f_tile):
            group = families[start:start+f_tile]
            for start_e in range(0, self.energy.size, e_tile):
                yield group, slice(start_e, min(start_e+e_tile, self.energy.size)), q_tile

    def _state(self, group, e):
        xp = self.xp
        cases = np.asarray([self.rows[i] for i in group])
        rows = xp.asarray(cases)
        r = self.r[rows[:, 0]]
        host, core, er, et, nonzero = _permittivity(self.data, rows.ravel(), self.ns, e, self.geometry, xp)
        cut, width = multipoles(xp.repeat(r, cases.shape[1], axis=0), host, core, er, et, self.k0[e], self.order, xp)
        if width > self.width:
            raise ValueError("Hermite optical state exceeds the workspace multipole envelope")
        f, n = cases.shape
        er = er.reshape(f, n, *er.shape[1:])
        et = et.reshape(er.shape)
        cut = cut.reshape(f, n, -1)
        host, core, nonzero = (v.reshape(f, n, -1) for v in (host, core, nonzero))
        if not bool(xp.isfinite(er).all() & xp.isfinite(et).all() & (abs(er) > 1e-12).all()):
            raise FloatingPointError("Ill-conditioned permittivity in Hermite family")
        return cases, r, host, core, er, et, nonzero, cut, width

    def _endpoint(self, group, position, e, state):
        cases, r, host, core, er, et, _, cutoffs, width = state
        count = len(group)*(e.stop-e.start)
        if self.plan is not None:
            slots = self.xp.asarray([self.plan._slots[i][position] for i in group])
            self.stats["cached_reference_profiles"] += count
            return (self.plan._coefficients[:, slots, e, :width],
                    self.plan._weights[:, slots, e, :width])
        self.stats["reference_builds"] += count
        self.stats["endpoint_batches"] += 1
        self.stats["radial_integrations"] += count*(1 + bool(self.extrapolate and r.shape[-1] > 1))
        return oriented_response(r, host[:, position], core[:, position], er[:, position], et[:, position],
                                 self.k0[e], cutoffs[:, position], width, self.step, self.extrapolate, self.xp)

    def _exact(self, mask, e, state, out):
        xp = self.xp
        cases, r, host, core, er, et, _, cutoffs, width = state
        for j in range(mask.shape[-1]):
            f, n = np.nonzero(mask[..., j])
            if not f.size:
                continue
            f, n = xp.asarray(f), xp.asarray(n)
            a, b = coefficients(r[f], host[f, n, j, None], core[f, n, j, None],
                                er[f, n, j, None], et[f, n, j, None], self.k0[e][j:j+1],
                                cutoffs[f, n, j, None], width, self.step, self.extrapolate, None, xp)
            out[0, f, n, j], out[1, f, n, j] = b[:, 0], a[:, 0]
            self.stats["exact_batches"] += 1
            self.stats["radial_integrations"] += f.size*(1 + bool(self.extrapolate and r.shape[-1] > 1))

    def _interval(self, state, left, right, details=False):
        _, radius, _, _, er, et, _, cutoffs, _ = state
        result = _coordinates(er, et, radius, left, right, self.xp, self.residual_limit, details)
        active_envelope = self.xp.maximum(cutoffs[:, left:left+1], cutoffs[:, right:right+1])
        unsupported = cutoffs[:, left+1:right] > active_envelope
        invalid, diagnostic = result[-2:]
        invalid |= unsupported
        if diagnostic is not None:
            _, _, flags = diagnostic
            flags |= unsupported.astype(self.xp.uint8)*16
        return result

    def _evaluate(self, group, e, state, refs, *, details=False):
        xp = self.xp
        cutoffs, width = state[-2:]
        out = xp.empty((2, *cutoffs.shape, width), dtype=xp.complex128)
        f0, w0 = self._endpoint(group, refs[0], e, state)
        self.stats["peak_endpoint_map_bytes"] = max(self.stats["peak_endpoint_map_bytes"], w0.nbytes+f0.nbytes)
        out[:, :, refs[0]] = f0
        diagnostics = []
        for left, right in zip(refs, refs[1:]):
            f1, w1 = self._endpoint(group, right, e, state)
            self.stats["peak_endpoint_map_bytes"] = max(self.stats["peak_endpoint_map_bytes"],
                                                        w0.nbytes + f0.nbytes + w1.nbytes + f1.nbytes)
            out[:, :, right] = f1
            if right-left > 1:
                t, ur, ut, dr, dt, residual, identical, invalid, diagnostic = self._interval(state, left, right, details)
                out[:, :, left+1:right] = xp.stack(_interpolate(f0, f1, w0, w1, t, ur, ut, dr, dt))
                diagnostics.append((left, right, t, residual, identical, invalid, diagnostic))
            f0, w0 = f1, w1
        return out, diagnostics

    def _fallback(self, reason, count):
        self.stats["fallback_profiles"] += count
        reasons = self.stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + count

    def _verify(self, diagnostics, state, out, e, q, q_tile, sector_weight):
        from ._morphology import _geometry

        xp = self.xp
        _, _, host, _, _, _, nonzero, cutoffs, width = state
        points = [(left+right)//2 for left, right, *_ in diagnostics]
        mask = np.zeros(cutoffs.shape, dtype=bool)
        mask[:, points] = True
        exact = xp.empty_like(out)
        self._exact(mask, e, state, exact)
        self.stats["verification_solves"] += int(mask.sum())
        chosen = xp.asarray(points)
        host = host[:, chosen].reshape(-1, cutoffs.shape[-1])
        nonzero = nonzero[:, chosen].reshape(host.shape)
        exact = exact[:, :, chosen].reshape(2, *host.shape, width)
        predicted = out[:, :, chosen].reshape(exact.shape)
        k0 = self.k0[e]
        kh = host*k0[None, :]

        def sectors(ab, mu, supported):
            p, s = angular(ab[1], ab[0], mu, kh, xp)
            p2 = xp.where(supported & nonzero[..., None], abs(p)**2, 0)
            s2 = xp.where(supported & nonzero[..., None], abs(s)**2, 0)
            average, difference = (p2+s2)/2, (p2-s2)*sector_weight
            return xp.stack((average+difference, average-difference))

        def tiles():
            for q0 in range(0, q.size, q_tile):
                mu, _, supported = _geometry(k0, q[q0:q0+q_tile], host, self.geometry, xp)
                yield mu, supported, sectors(exact, mu, supported)

        peak = xp.zeros((2, *host.shape))
        if q.size <= q_tile:
            projected = list(tiles())
            peak = projected[0][2].max(axis=-1)
        else:
            for _, _, reference in tiles():
                peak = xp.maximum(peak, reference.max(axis=-1))
            projected = tiles()
        floor = peak[..., None]*1e-10
        largest_sector = xp.zeros(host.shape)
        largest_a = xp.zeros(host.shape)
        for mu, supported, reference in projected:
            test = sectors(predicted, mu, supported)
            scale = xp.maximum(xp.maximum(reference, floor), np.finfo(float).tiny)
            frac = (abs(test-reference)/scale).max(axis=(0, 3))
            largest_sector = xp.maximum(largest_sector, frac)
            true_sum, test_sum = reference.sum(axis=0), test.sum(axis=0)
            valid = supported & (true_sum > floor.sum(axis=0))
            true_a = (reference[0]-reference[1])/xp.where(valid, true_sum, 1)
            test_a = (test[0]-test[1])/xp.where(test_sum > 0, test_sum, 1)
            da = xp.where(valid, abs(test_a-true_a), 0).max(axis=-1)
            largest_a = xp.maximum(largest_a, da)
        errors = self._readback(xp.stack((largest_sector, largest_a)))
        self.stats["worst_verification_sector"] = float(max(self.stats["worst_verification_sector"], errors[0].max()))
        self.stats["worst_verification_A"] = float(max(self.stats["worst_verification_A"], errors[1].max()))
        failed = ((errors[0] > self.sweep.sector_tolerance) | (errors[1] > self.sweep.anisotropy_tolerance)
                  | ~np.isfinite(errors).all(axis=0))
        return failed.reshape(cutoffs.shape[0], len(points), -1)

    def _refine(self, scratch, energies, q_count, chi_count, q, sector_weight):
        xp = self.xp
        for family, rows in enumerate(self.rows):
            if family in self.family_fallback:
                continue
            limit = self.sweep.max_references or len(rows)
            refs = self.refs[family]
            while len(refs) < len(rows):
                quality = np.zeros(len(rows))
                for group, e, q_tile in self._blocks([family], scratch, 1, energies, q_count, chi_count):
                    state = self._state(group, e)
                    if self.sweep.verify:
                        out, diagnostic = self._evaluate(group, e, state, refs)
                        if diagnostic:
                            failures = self._verify(diagnostic, state, out, e, q, q_tile, sector_weight)
                            for (left, right, *_), failed in zip(diagnostic, failures[0]):
                                if failed.any():
                                    point = (left+right)//2
                                    quality[point] = max(quality[point], 1.0)
                    scores = []
                    spans = [(left, right) for left, right in zip(refs, refs[1:]) if right-left > 1]
                    for left, right in spans:
                        *_, residual, _, invalid, _ = self._interval(state, left, right)
                        score = xp.where(invalid, 1 + xp.nan_to_num(residual, nan=1.), 0)
                        scores.append(score.max(axis=(0, 2)))
                    if scores:
                        packed = self._readback(xp.concatenate(scores))
                        offset = 0
                        for left, right in spans:
                            segment = slice(left+1, right)
                            n = right-left-1
                            quality[segment] = np.maximum(quality[segment], packed[offset:offset+n])
                            offset += n
                selected = int(quality.argmax())
                if quality[selected] == 0:
                    break
                if len(refs) >= limit:
                    if self.sweep.on_invalid == "raise":
                        name = self.sweep.families[family][selected]
                        raise ValueError(f"Hermite reference budget exhausted near case {name!r}")
                    self.family_fallback[family] = "refinement_budget"
                    break
                refs = tuple(sorted((*refs, selected)))
                self.stats["refinements"] += 1
            self.refs[family] = refs

    def _diagnose(self, diagnostics, group, e, state, out, verified):
        xp = self.xp
        refined = []
        for left, right, t, residual, identical, invalid, diagnostic in diagnostics:
            flags = xp.stack((invalid, identical))
            summary = xp.stack((t.min(), t.max(), residual.max()))
            refined.append((left, right, flags, summary, residual, diagnostic))
        # One small control transfer per block, independent of q tiles.
        values = xp.concatenate([xp.concatenate((flags.ravel(), limits)) for _, _, flags, limits, *_ in refined])
        values = self._readback(values)
        mask = np.zeros(state[-2].shape, dtype=bool)
        geometric = 0
        cursor = 0
        for i, (left, right, flags, _, residual_values, diagnostic) in enumerate(refined):
            width = flags.size
            invalid, identical = values[cursor:cursor+width].astype(bool).reshape(flags.shape)
            geometric += int(invalid.sum())
            if verified is not None:
                invalid |= verified[:, i:i+1]
            low, high, residual = values[cursor+width:cursor+width+3]
            cursor += width+3
            stats = self.stats
            stats["min_t"] = float(low if stats["min_t"] is None else min(stats["min_t"], low))
            stats["max_t"] = float(high if stats["max_t"] is None else max(stats["max_t"], high))
            stats["max_residual_ratio"] = float(max(stats["max_residual_ratio"], residual))
            stats["identical_reuses"] += int((identical & ~invalid).sum())
            stats["interpolated_profiles"] += int(invalid.size-invalid.sum())
            mask[:, left+1:right] = invalid
            if diagnostic is not None:
                coordinate, chord, flags = diagnostic
                flags |= xp.asarray(invalid, dtype=xp.uint8)*128
                rows = xp.asarray(state[0][:, left+1:right].ravel())
                for name, value in (("hermite_t", coordinate), ("hermite_chord_norm", xp.broadcast_to(chord, coordinate.shape)),
                                    ("hermite_residual_ratio", residual_values), ("hermite_flags", flags)):
                    self.diagnostics[name][rows, e] = value.reshape(rows.size, e.stop-e.start)
        if mask.any():
            if self.sweep.on_invalid == "raise":
                f, n, j = np.argwhere(mask)[0]
                case = self.sweep.families[group[f]][n]
                energy = float(self.energy[e][j])
                reason = "Maxwell verification or projection" if verified is not None else "projection"
                raise ValueError(f"Invalid Hermite {reason} for case {case!r} at {energy:g} eV")
            self._exact(mask, e, state, out)
            if geometric:
                self._fallback("interval_projection", geometric)
            verification_fallbacks = int(mask.sum()) - geometric
            if verification_fallbacks:
                self._fallback("maxwell_verification", verification_fallbacks)

    def tiles(self, scratch, batch, energies, q_count, chi_count, q, sector_weight):
        xp = self.xp
        if self.sweep.diagnostics:
            shape = len(self.data["case_ids"]), self.energy.size
            self.diagnostics = {name: xp.full(shape, xp.nan) for name in
                                ("hermite_t", "hermite_chord_norm", "hermite_residual_ratio")}
            self.diagnostics["hermite_flags"] = xp.zeros(shape, dtype=xp.uint8)
            self.stats["diagnostic_flag_meanings"] = dict(_FLAG_LABELS)
        if self.sweep.adaptive:
            self._refine(scratch, energies, q_count, chi_count, q, sector_weight)
        for families in self._groups():
            for group, e, q_tile in self._blocks(families, scratch, batch, energies, q_count, chi_count):
                refs = self.refs[group[0]]
                state = self._state(group, e)
                fallback = self.family_fallback.get(group[0])
                if fallback is not None:
                    out = xp.empty((2, *state[-2].shape, state[-1]), dtype=xp.complex128)
                    self._exact(np.ones(state[-2].shape, dtype=bool), e, state, out)
                    self._fallback(fallback, int(state[-2].size))
                    if self.diagnostics:
                        self.diagnostics["hermite_flags"][xp.asarray(state[0].ravel()), e] = 128
                else:
                    out, diagnostics = self._evaluate(group, e, state, refs, details=self.sweep.diagnostics)
                    self.stats["reference_profiles"] += len(group)*(e.stop-e.start)*len(refs)
                    if diagnostics:
                        verified = None
                        if self.sweep.verify and not self.sweep.adaptive:
                            verified = self._verify(diagnostics, state, out, e, q, q_tile, sector_weight)
                        self._diagnose(diagnostics, group, e, state, out, verified)
                cases, _, host, _, er, _, nonzero, _, width = state
                if not bool(xp.isfinite(out).all()):
                    raise FloatingPointError("Ill-conditioned Hermite endpoint or contraction")
                self.stats["family_energy_tiles"] += 1
                self.stats["angular_tiles"] += (q.size+q_tile-1)//q_tile
                yield (cases.ravel(), e, host.reshape(-1, host.shape[-1]), nonzero.reshape(-1, nonzero.shape[-1]),
                       out[1].reshape(-1, er.shape[2], width), out[0].reshape(-1, er.shape[2], width), q_tile)
        self.stats["reference_indices"] = tuple(self.refs)

    def prepare(self, max_bytes, scratch, stream, settings):
        if self.origin_families:
            raise ValueError("Hermite plans require positive first radial knots")
        self.check_scratch(scratch, 0)
        counts = sum(map(len, self.refs))
        knots = self.r.shape[-1]
        size = 16*counts*self.energy.size*self.width*(2+3*knots) + self.energy.nbytes
        if size > max_bytes:
            raise MemoryError(f"Hermite plan needs {size} bytes, exceeding max_bytes={max_bytes}; use a direct sweep")
        xp = self.xp
        slot = 0
        slots = []
        for refs in self.refs:
            slots.append(dict(zip(refs, range(slot, slot+len(refs)))))
            slot += len(refs)
        coeff = xp.zeros((2, counts, self.energy.size, self.width), dtype=xp.complex128)
        weights = xp.zeros((3, counts, self.energy.size, self.width, knots), dtype=xp.complex128)
        for families in self._groups():
            for group, e, _ in self._blocks(families, scratch, 16, 8, 1, 0):
                state = self._state(group, e)
                width = state[-1]
                for position in self.refs[group[0]]:
                    indexes = xp.asarray([slots[i][position] for i in group])
                    f, w = self._endpoint(group, position, e, state)
                    if not bool(xp.isfinite(f).all() & xp.isfinite(w).all()):
                        raise FloatingPointError("Ill-conditioned Hermite endpoint plan")
                    coeff[:, indexes, e, :width] = f
                    weights[:, indexes, e, :width] = w
        energy = self.energy.copy()
        if xp is np:
            for array in (energy, coeff, weights):
                array.flags.writeable = False
        event = stream.record() if stream is not None else None
        return HermitePlan(self.owner, self.owner._version, energy, settings, self.sweep, coeff, weights, tuple(slots), event)
