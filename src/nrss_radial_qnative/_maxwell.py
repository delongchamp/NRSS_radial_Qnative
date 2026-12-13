"""Regular/outgoing spherical matching and the radial TE/TM equations."""

import numpy as np
from scipy.special import hankel1, spherical_jn


def multipoles(r, host, core, er, et, k0, order, xp, *, maximum_step_nm=None):
    size = k0[None, :] * r[:, -1, None]
    index = xp.maximum(abs(host), abs(xp.sqrt(core)))
    index = xp.maximum(index, xp.sqrt(xp.maximum(abs(er).max(axis=-1), abs(et).max(axis=-1))))
    y = size * index
    estimate = xp.ceil(y + 4.05 * xp.cbrt(y) + 8)
    if order is None and maximum_step_nm is not None:
        # The shorter tail was qualified for near-vacuum permittivities.
        # Require the original RK4 stability bound to stay inactive over
        # both integration passes, so reducing the tail leaves the mesh intact.
        contrast = xp.maximum(abs(core - 1), abs(host**2 - 1))
        contrast = xp.maximum(contrast, abs(er - 1).max(axis=-1))
        contrast = xp.maximum(contrast, abs(et - 1).max(axis=-1))
        cropped = 0.4 * r[:, 0, None] >= maximum_step_nm * (estimate + 1)
        reduce_tail = (contrast <= 0.05) & cropped & (estimate <= 512)
        estimate = xp.where(reduce_tail, estimate - 6, estimate)
    effective = int(estimate.max())
    if effective > 512:
        raise ValueError("size parameter exceeds the current 512-multipole solver envelope")
    if order is None:
        return estimate.astype(xp.int32), effective
    return xp.full(estimate.shape, order, dtype=xp.int32), order


def angular(a, b, mu, kh, xp):
    """Project electric and magnetic coefficients onto p and s amplitudes."""
    if xp is not np:
        from ._cuda import project
        return project(a, b, mu, kh, xp)
    last = np.zeros_like(mu)
    current = np.ones_like(mu)
    p = np.zeros_like(mu, dtype=np.complex128)
    s = np.zeros_like(mu, dtype=np.complex128)
    for wave in range(1, a.shape[-1] + 1):
        scale = (2*wave + 1)/(wave*(wave + 1))
        tau = wave*mu*current - (wave + 1)*last
        p += scale * (a[..., wave - 1, None]*tau + b[..., wave - 1, None]*current)
        s += scale * (a[..., wave - 1, None]*current + b[..., wave - 1, None]*tau)
        last, current = current, ((2*wave + 1)*mu*current - (wave + 1)*last)/wave
    return 1j*p/kh[..., None], 1j*s/kh[..., None]


def _active_waves(r, host, k0, cutoffs, order):
    waves = np.arange(1, order + 1)[None, None, :]
    active = waves <= cutoffs[..., None]
    # Very high orders at tiny arguments have unrepresentable outgoing functions.
    # Their regular/outgoing ratio is below the FP64 signal range.
    outer_argument = abs(host) * r[:, -1, None] * k0[None, :]
    upper = np.maximum(outer_argument, 1e-100)[..., None]
    with np.errstate(divide="ignore"):
        active = active & ((waves <= upper) | (waves * np.log(np.e * upper / (2*waves)) > -330))
    return active, np.where(active, waves, 1)


def coefficients(r, host, core, er, et, k0, cutoffs, order, step_nm, extrapolate, increments, xp):
    if xp is not np:
        from ._cuda import propagate
        return propagate(r, host, core, er, et, k0, cutoffs, order, step_nm, extrapolate, increments, xp)
    active, ell = _active_waves(r, host, k0, cutoffs, order)
    fine = _integrate(r, host, core, er, et, k0, ell, step_nm, increments)
    if extrapolate and r.shape[-1] > 1:
        coarse = _integrate(r, host, core, er, et, k0, ell, 2*step_nm, increments)
        fine = fine + (fine - coarse)/15
    fine = np.where(active[None], fine, 0)
    return fine[1], fine[0]


def _riccati(ell, z, outgoing=False):
    if outgoing:
        scale = np.sqrt(np.pi*z/2)
        current = scale*hankel1(ell + 0.5, z)
        previous = scale*hankel1(ell - 0.5, z)
    else:
        current = z*spherical_jn(ell, z)
        previous = z*spherical_jn(ell - 1, z)
    return current, previous - ell*current/z


def sensitivity_coefficients(r, host, core, base, k0, cutoffs, order, step_nm, extrapolate):
    """Zero-order multipoles and knot sensitivities of a diffuse isotropic sphere."""
    return oriented_response(r, host, core, base, base, k0, cutoffs, order, step_nm, extrapolate, np)


def oriented_response(r, host, core, er, et, k0, cutoffs, order, step_nm, extrapolate, xp):
    """Return TE/TM coefficients and the TE, TM tangential and TM radial knot maps."""
    if xp is not np:
        from ._cuda import response
        return response(r, host, core, er, et, k0, cutoffs, order, step_nm, extrapolate, xp)
    active, ell = _active_waves(r, host, k0, cutoffs, order)
    fine, weights = _integrate(r, host, core, er, et, k0, ell, step_nm, None, sensitivity=True)
    if extrapolate and r.shape[-1] > 1:
        coarse, coarse_weights = _integrate(r, host, core, er, et, k0, ell, 2*step_nm, None, sensitivity=True)
        fine += (fine-coarse)/15
        weights += (weights-coarse_weights)/15
    return np.where(active[None], fine, 0), np.where(active[None, ..., None], weights, 0)


def _integrate(r, host, core, er, et, k0, ell, step_nm, increments, *, sensitivity=False):
    end = r[:, -1, None]
    first = r[:, 0, None]
    if r.shape[-1] > 1:
        seed = np.minimum(r[:, 1, None] * 1e-4, 1e-4 / k0[None, :])
        first = np.where(first == 0, seed, first)
    first = np.broadcast_to(first, core.shape)
    start_index = np.sqrt(np.where(r[:, :1] == 0, et[..., 0], core))
    x0 = first * k0[None, :]
    z0 = (x0 * start_index)[..., None]
    psi, derivative = _riccati(ell, z0)
    # Only the direction of the regular state matters. For underflowed small
    # arguments, the regular logarithmic derivative tends to (ell+1)/z.
    scale = np.maximum(abs(psi), abs(derivative))
    missing = scale < 1e-200
    scale = np.where(missing, 1, scale)
    psi = np.where(missing, z0/(ell+1), psi/scale)
    derivative = np.where(missing, 1, derivative/scale)
    n = start_index[..., None]
    u = np.stack([psi, psi])
    v = np.stack([n*derivative, derivative/n])
    du = np.zeros_like(u) if increments is not None else None
    dv = np.zeros_like(v) if increments is not None else None
    angular_factor = ell*(ell+1)
    weights = np.zeros((3, *ell.shape, r.shape[-1]), dtype=complex) if sensitivity else None

    def record(shell, fraction, h, state_u, state_v):
        radius = r[:, shell, None] + fraction*(r[:, shell+1, None] - r[:, shell, None])
        epsilon = er[..., shell] + fraction*(er[..., shell+1] - er[..., shell])
        factors = np.stack([state_u[0]**2, state_v[1]**2,
                            angular_factor*(state_u[1]/(k0[None, :]*radius*epsilon)[..., None])**2])
        weights[..., shell] += h*(1-fraction[..., None])*factors
        weights[..., shell+1] += h*fraction[..., None]*factors

    def matrix(radius, shell, fraction):
        t = (et[..., shell] + fraction*(et[..., shell+1] - et[..., shell]))[..., None]
        radial = (er[..., shell] + fraction*(er[..., shell+1] - er[..., shell]))[..., None]
        g = angular_factor/(k0[None, :, None]*radius[..., None])**2
        alpha = np.stack([np.ones_like(t), t])
        beta = np.stack([g - t, g/radial - 1])
        if increments is None:
            return alpha, beta
        der, det = increments
        dt = (det[..., shell] + fraction*(det[..., shell+1] - det[..., shell]))[..., None]
        dr = (der[..., shell] + fraction*(der[..., shell+1] - der[..., shell]))[..., None]
        da = np.stack([np.zeros_like(dt), dt])
        db = np.stack([np.broadcast_to(-dt, g.shape), -g*dr/radial**2])
        return alpha, beta, da, db

    for shell in range(r.shape[-1] - 1):
        left = r[:, shell, None]
        right = r[:, shell+1, None]
        width = right - left
        start = first.copy() if shell == 0 else left
        start = np.broadcast_to(start, core.shape)
        # The logarithmic mesh handles the centrifugal term close to the origin.
        while np.any(start < right):
            ratio_limit = 0.4 * start / (ell.max(axis=-1) + 1)
            h = np.minimum(np.minimum(step_nm, ratio_limit), right - start)
            remaining = right - start
            h = np.where(remaining <= 32*np.finfo(float).eps*np.maximum(right, 1), remaining, h)
            stop = np.minimum(start + h, right)
            middle = (start + stop)/2
            start_matrix = matrix(start, shell, (start - left)/width)
            middle_matrix = matrix(middle, shell, (middle - left)/width)
            end_matrix = matrix(stop, shell, (stop - left)/width)
            h = (k0[None, :]*(stop - start))[..., None]
            recorder = None
            if sensitivity:
                fractions = ((start-left)/width, (middle-left)/width, (middle-left)/width, (stop-left)/width)
                def recorder(stages):
                    for fraction, factor, (state_u, state_v) in zip(fractions, (1,2,2,1), stages):
                        record(shell, fraction, h*factor/6, state_u, state_v)
            u, v, du, dv = _rk4(u, v, du, dv, start_matrix, middle_matrix, end_matrix, h, recorder)
            mag = np.maximum(abs(u), abs(v))
            scale = np.where((mag > 1e60) | (mag < 1e-60), np.maximum(mag, 1e-300), 1)
            u /= scale
            v /= scale
            if sensitivity and (scale != 1).any():
                response_scale = scale[[0,1,1], ..., None]
                weights /= response_scale
                weights /= response_scale
            if du is not None:
                du /= scale
                dv /= scale
            start = stop

    z = (end * k0[None, :] * host)[..., None]
    regular, regular_derivative = _riccati(ell, z)
    outgoing, outgoing_derivative = _riccati(ell, z, outgoing=True)
    n = host[..., None]
    v_regular = np.stack([n*regular_derivative, regular_derivative/n])
    v_outgoing = np.stack([n*outgoing_derivative, outgoing_derivative/n])
    denominator = u*v_outgoing - v*outgoing
    c = (u*v_regular - v*regular)/denominator
    if du is not None:
        c += ((du*v_regular - dv*regular) - c*(du*v_outgoing - dv*outgoing))/denominator
    if sensitivity:
        # Riccati Wronskian is i for exp(-i omega t) and the outgoing Hankel branch.
        factor = np.stack([1j*n, 1j/n, 1j/n])
        response_denominator = denominator[[0,1,1]]
        weights *= ((factor / response_denominator) / response_denominator)[..., None]
        return c, weights
    return c


def _rk4(u, v, du, dv, start, middle, end, h, recorder=None):
    def slope(state, matrix):
        y, z = state[:2]
        alpha, beta = matrix[:2]
        if len(state) == 2:
            return alpha*z, beta*y
        dy, dz = state[2:]
        da, db = matrix[2:]
        return alpha*z, beta*y, alpha*dz + da*z, beta*dy + db*y

    state = (u, v) if du is None else (u, v, du, dv)
    k1 = slope(state, start)
    stage2 = tuple(y + h*k/2 for y, k in zip(state, k1))
    k2 = slope(stage2, middle)
    stage3 = tuple(y + h*k/2 for y, k in zip(state, k2))
    k3 = slope(stage3, middle)
    stage4 = tuple(y + h*k for y, k in zip(state, k3))
    k4 = slope(stage4, end)
    if recorder is not None:
        recorder((state, stage2, stage3, stage4))
    result = tuple(y + h/6*(a + 2*(b + c) + d) for y, a, b, c, d in zip(state, k1, k2, k3, k4))
    return (*result, None, None) if du is None else result
