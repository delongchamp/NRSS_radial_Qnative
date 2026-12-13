#include <cupy/complex.cuh>

using Z = complex<double>;

struct Pair {
    Z u, v;
};

struct State {
    Pair field, tangent;
};

struct Matrix {
    Z alpha, beta, da, db;
};

// Downward Miller recurrence for the regular Riccati function. At the inner
// boundary its absolute normalization cancels from the matched coefficient.
__device__ Pair regular(Z z, int ell, bool normalize) {
    int top = max(ell + 40, (int)ceil(abs(z) + 7*cbrt(abs(z)) + 32));
    Z next(0), current(1), at_ell(0), preceding(0), at_one(0);
    for (int wave = top; wave >= 1; --wave) {
        Z previous = ((2.0*wave + 1.0)/z)*current - next;
        if (abs(previous) > 1e100) {
            previous *= 1e-100;
            current *= 1e-100;
            at_ell *= 1e-100;
            preceding *= 1e-100;
        }
        if (wave == ell) {
            at_ell = current;
            preceding = previous;
            if (!normalize) {
                double scale = fmax(abs(current), abs(previous));
                return {current/scale, previous/scale - ((double)ell/z)*(current/scale)};
            }
        }
        if (wave == 1) at_one = current;
        next = current;
        current = previous;
    }
    const Z zero = sin(z);
    const Z one = zero/z - cos(z);
    const Z factor = abs(zero) >= abs(one) ? zero/current : one/at_one;
    return {at_ell*factor, (preceding - ((double)ell/z)*at_ell)*factor};
}

// Starting directly with exp(iz) avoids cancellation between j and i*y for
// an absorbing exterior. The outgoing solution is dominant in the far tail.
__device__ Pair outgoing(Z z, int ell) {
    Z wave = exp(Z(0, 1)*z);
    Z previous = Z(0, -1)*wave;
    Z current = -wave*(1.0 + Z(0, 1)/z);
    for (int i = 1; i < ell; ++i) {
        Z next = ((2.0*i + 1.0)/z)*current - previous;
        previous = current;
        current = next;
    }
    return {current, previous - ((double)ell/z)*current};
}

template <bool Distorted>
__device__ State slope(State s, Matrix m) {
    State answer = {{m.alpha*s.field.v, m.beta*s.field.u}, {Z(0), Z(0)}};
    if (Distorted) {
        answer.tangent = {m.alpha*s.tangent.v + m.da*s.field.v,
                          m.beta*s.tangent.u + m.db*s.field.u};
    }
    return answer;
}

template <bool Distorted>
__device__ State advance(State s, State k, double h) {
    s.field = {s.field.u + h*k.field.u, s.field.v + h*k.field.v};
    if (Distorted) {
        s.tangent = {s.tangent.u + h*k.tangent.u, s.tangent.v + h*k.tangent.v};
    }
    return s;
}

template <bool Distorted>
__device__ State rk4(State s, Matrix m0, Matrix mm, Matrix m1, double h) {
    const State a = slope<Distorted>(s, m0);
    const State b = slope<Distorted>(advance<Distorted>(s, a, h/2), mm);
    const State c = slope<Distorted>(advance<Distorted>(s, b, h/2), mm);
    const State d = slope<Distorted>(advance<Distorted>(s, c, h), m1);
    s.field.u += (h/6)*(a.field.u + 2.0*(b.field.u + c.field.u) + d.field.u);
    s.field.v += (h/6)*(a.field.v + 2.0*(b.field.v + c.field.v) + d.field.v);
    if (Distorted) {
        s.tangent.u += (h/6)*(a.tangent.u + 2.0*(b.tangent.u + c.tangent.u) + d.tangent.u);
        s.tangent.v += (h/6)*(a.tangent.v + 2.0*(b.tangent.v + c.tangent.v) + d.tangent.v);
    }
    const double magnitude = fmax(abs(s.field.u), abs(s.field.v));
    if (magnitude > 1e60 || magnitude < 1e-60) {
        const double scale = fmax(magnitude, 1e-300);
        s.field.u /= scale;
        s.field.v /= scale;
        if (Distorted) {
            s.tangent.u /= scale;
            s.tangent.v /= scale;
        }
    }
    return s;
}

struct Layers {
    const Z *er, *et, *dr, *dt;
};

template <bool Distorted>
__device__ Matrix matrix(Layers layer, int shell, double fraction, double centrifugal, bool tm) {
    const Z t = layer.et[shell] + fraction*(layer.et[shell+1] - layer.et[shell]);
    const Z r = layer.er[shell] + fraction*(layer.er[shell+1] - layer.er[shell]);
    Matrix value = {tm ? t : Z(1), tm ? centrifugal/r - 1.0 : centrifugal - t, Z(0), Z(0)};
    if (Distorted) {
        const Z dt = layer.dt[shell] + fraction*(layer.dt[shell+1] - layer.dt[shell]);
        const Z dr = layer.dr[shell] + fraction*(layer.dr[shell+1] - layer.dr[shell]);
        value.da = tm ? dt : Z(0);
        value.db = tm ? -centrifugal*dr/(r*r) : -dt;
    }
    return value;
}

__device__ Z match(State state, Pair reg, Pair out, Z index_factor, bool distorted) {
    const Z V = index_factor*reg.v, W = index_factor*out.v;
    const Z denominator = state.field.u*W - state.field.v*out.u;
    const Z c = (state.field.u*V - state.field.v*reg.u)/denominator;
    if (!distorted) return c;
    const Z dn = state.tangent.u*V - state.tangent.v*reg.u;
    const Z dd = state.tangent.u*W - state.tangent.v*out.u;
    return c + (dn - c*dd)/denominator;
}

template <bool Distorted>
__device__ Pair integrate(const double* r, Layers fields, Z host, Z core, double k0,
                          int knots, int ell, int cutoff, double step, Pair reg, Pair out, Pair inner) {
    const Z index = sqrt(r[0] == 0 ? fields.et[0] : core);
    State te = {{inner.u, index*inner.v}, {Z(0), Z(0)}};
    State tm = {{inner.u, inner.v/index}, {Z(0), Z(0)}};
    const double ll = ell*(ell+1.0);
    for (int shell = 0; shell < knots - 1; ++shell) {
        const double left = r[shell], right = r[shell + 1], width = right - left;
        double start = left == 0 ? fmin(right*1e-4, 1e-4/k0) : left;
        // Use the same stability bound for all waves sharing this profile.
        while (start < right) {
            const double remaining = right - start;
            const double tolerance = 8e-15*fmax(right, 1.0);
            const double stability_step = 0.4*start/(cutoff+1);
            const double h = remaining <= tolerance ? remaining : fmin(fmin(step, stability_step), remaining);
            const double proposed = fmin(start + h, right);
            // Finish a rounding-sized remainder in this step without crossing the stability bound.
            const bool finish = !Distorted && left > 0 && step <= stability_step
                                && remaining <= stability_step && right - proposed <= tolerance;
            const double stop = finish ? right : proposed;
            const double middle = 0.5*(start + stop);
            const double x0 = k0*start, xm = k0*middle, x1 = k0*stop;
            const double g0 = ll/(x0*x0), gm = ll/(xm*xm), g1 = ll/(x1*x1);
            const double f0 = (start-left)/width, fm = (middle-left)/width, f1 = (stop-left)/width;
            te = rk4<Distorted>(te, matrix<Distorted>(fields, shell, f0, g0, false),
                                matrix<Distorted>(fields, shell, fm, gm, false),
                                matrix<Distorted>(fields, shell, f1, g1, false), k0*(stop-start));
            tm = rk4<Distorted>(tm, matrix<Distorted>(fields, shell, f0, g0, true),
                                matrix<Distorted>(fields, shell, fm, gm, true),
                                matrix<Distorted>(fields, shell, f1, g1, true), k0*(stop-start));
            start = stop;
        }
    }
    return {match(tm, reg, out, 1.0/host, Distorted), match(te, reg, out, host, Distorted)};
}

template <bool Distorted>
__global__ void radial_propagate(const double* r_data, const Z* host_data,
        const Z* core_data, const Z* er, const Z* et, const Z* dr, const Z* dt,
        const double* k_data, const int* cutoffs, int count, int energies, int knots,
        int order, int radius_stride, double step, int extrapolate, Z* a, Z* b) {
    const int lane = blockDim.x*blockIdx.x + threadIdx.x;
    if (lane >= count) return;
    const int profile = lane/order, ell = lane%order + 1;
    const double* r = r_data + (profile/energies)*radius_stride;
    const double k0 = k_data[profile%energies];
    const Z host = host_data[profile], core = core_data[profile];
    const Z z = k0*r[knots-1]*host;
    const double argument = abs(z);
    const int cutoff = cutoffs[profile];
    if (ell > cutoff || (ell > argument && ell*log(exp(1.0)*argument/(2*ell)) <= -330)) {
        a[lane] = b[lane] = Z(0);
        return;
    }
    const Z start_index = sqrt(r[0] == 0 ? et[profile*knots] : core);
    const double start = r[0] == 0 ? fmin(r[1]*1e-4, 1e-4/k0) : r[0];
    const Pair inner = regular(k0*start*start_index, ell, false);
    const Pair reg = regular(z, ell, true), out = outgoing(z, ell);
    const int offset = profile*knots;
    const Layers layer = {er + offset, et + offset, Distorted ? dr + offset : dr,
                          Distorted ? dt + offset : dt};
    Pair f = integrate<Distorted>(r, layer, host, core, k0, knots, ell, cutoff, step, reg, out, inner);
    if (extrapolate && knots > 1) {
        const Pair c = integrate<Distorted>(r, layer, host, core, k0, knots, ell, cutoff, 2*step, reg, out, inner);
        f.u += (f.u - c.u)/15.0;
        f.v += (f.v - c.v)/15.0;
    }
    a[lane] = f.u;
    b[lane] = f.v;
}

struct Moments {
    Z te, tt, tr;

    __device__ void add(Pair electric, Pair magnetic, Z radial, double centrifugal, double weight) {
        const Z u = electric.u/radial;
        te += weight*magnetic.u*magnetic.u;
        tt += weight*electric.v*electric.v;
        tr += (weight*centrifugal)*u*u;
    }
};

__device__ Pair response_slope(Pair field, Z er, Z et, double g, bool tm) {
    return {tm ? et*field.v : field.v, (tm ? g/er - 1.0 : g - et)*field.u};
}

__device__ Pair response_advance(Pair field, Pair slope, double h) {
    return {field.u + h*slope.u, field.v + h*slope.v};
}

__device__ double response_scale(Pair& field) {
    const double magnitude = fmax(abs(field.u), abs(field.v));
    if (magnitude >= 1e-60 && magnitude <= 1e60) return 1.0;
    const double scale = fmax(magnitude, 1e-300);
    field.u /= scale;
    field.v /= scale;
    return scale;
}

extern "C" __global__ void radial_response(const double* radii, const Z* hosts, const Z* cores,
        const Z* radial, const Z* tangential, const double* wavenumbers, const int* cutoffs,
        int count, int energies, int knots, int order, double step, Z* coeff, Z* weights) {
    const int lane = blockDim.x*blockIdx.x + threadIdx.x;
    if (lane >= count) return;
    const int profile = lane/order, ell = lane%order + 1;
    const int cutoff = cutoffs[profile];
    const double* r = radii + (profile/energies)*knots;
    const double k0 = wavenumbers[profile%energies];
    const Z host = hosts[profile];
    const Z z = k0*r[knots-1]*host;
    const double argument = abs(z);
    Z* wt = weights + lane;
    Z* wtt = wt + (size_t)count*knots;
    Z* wtr = wtt + (size_t)count*knots;
    if (ell > cutoff || (ell > argument && ell*log(exp(1.0)*argument/(2*ell)) <= -330)) {
        for (int knot = 0; knot < knots; ++knot) {
            const size_t i = (size_t)knot*count;
            wt[i] = wtt[i] = wtr[i] = Z(0);
        }
        coeff[lane] = coeff[count + lane] = Z(0);
        return;
    }
    const Z n = sqrt(cores[profile]);
    const Pair seed = regular(k0*r[0]*n, ell, false);
    Pair te = {seed.u, n*seed.v};
    Pair tm = {seed.u, seed.v/n};
    radial += (size_t)profile*knots;
    tangential += (size_t)profile*knots;
    const double ll = ell*(ell+1.0);
    Moments left = {Z(0), Z(0), Z(0)};
    for (int shell = 0; shell < knots - 1; ++shell) {
        Moments right = {Z(0), Z(0), Z(0)};
        const double width = r[shell+1] - r[shell];
        const Z dr = radial[shell+1] - radial[shell];
        const Z dt = tangential[shell+1] - tangential[shell];
        for (double start = r[shell]; start < r[shell+1];) {
            const double remaining = r[shell+1] - start;
            const double h = remaining <= 8e-15*fmax(r[shell+1], 1.0) ? remaining
                            : fmin(fmin(step, 0.4*start/(cutoff+1)), remaining);
            const double stop = fmin(start + h, r[shell+1]), middle = (start + stop)/2;
            const double f0 = (start-r[shell])/width, fm = (middle-r[shell])/width, f1 = (stop-r[shell])/width;
            const Z er0 = radial[shell] + f0*dr, erm = radial[shell] + fm*dr, er1 = radial[shell] + f1*dr;
            const Z et0 = tangential[shell] + f0*dt, etm = tangential[shell] + fm*dt, et1 = tangential[shell] + f1*dt;
            const double x0 = k0*start, xm = k0*middle, x1 = k0*stop;
            const double g0 = ll/(x0*x0), gm = ll/(xm*xm), g1 = ll/(x1*x1);
            const double dx = k0*(stop-start), w = dx/6;
            const Pair ea = response_slope(te, er0, et0, g0, false);
            const Pair ma = response_slope(tm, er0, et0, g0, true);
            const Pair eb_state = response_advance(te, ea, dx/2), mb_state = response_advance(tm, ma, dx/2);
            const Pair eb = response_slope(eb_state, erm, etm, gm, false);
            const Pair mb = response_slope(mb_state, erm, etm, gm, true);
            const Pair ec_state = response_advance(te, eb, dx/2), mc_state = response_advance(tm, mb, dx/2);
            const Pair ec = response_slope(ec_state, erm, etm, gm, false);
            const Pair mc = response_slope(mc_state, erm, etm, gm, true);
            const Pair ed_state = response_advance(te, ec, dx), md_state = response_advance(tm, mc, dx);
            const Pair ed = response_slope(ed_state, er1, et1, g1, false);
            const Pair md = response_slope(md_state, er1, et1, g1, true);
            left.add(tm, te, er0, g0, w*(1-f0));
            left.add(mb_state, eb_state, erm, gm, 2*w*(1-fm));
            left.add(mc_state, ec_state, erm, gm, 2*w*(1-fm));
            left.add(md_state, ed_state, er1, g1, w*(1-f1));
            right.add(tm, te, er0, g0, w*f0);
            right.add(mb_state, eb_state, erm, gm, 2*w*fm);
            right.add(mc_state, ec_state, erm, gm, 2*w*fm);
            right.add(md_state, ed_state, er1, g1, w*f1);
            te = response_advance(te, {ea.u + 2.0*(eb.u+ec.u) + ed.u, ea.v + 2.0*(eb.v+ec.v) + ed.v}, w);
            tm = response_advance(tm, {ma.u + 2.0*(mb.u+mc.u) + md.u, ma.v + 2.0*(mb.v+mc.v) + md.v}, w);
            const double se = response_scale(te), sm = response_scale(tm);
            if (se != 1 || sm != 1) {
                left.te /= se; left.te /= se; right.te /= se; right.te /= se;
                left.tt /= sm; left.tt /= sm; right.tt /= sm; right.tt /= sm;
                left.tr /= sm; left.tr /= sm; right.tr /= sm; right.tr /= sm;
                for (int knot = 0; knot < shell; ++knot) {
                    const size_t i = (size_t)knot*count;
                    wt[i] /= se; wt[i] /= se;
                    wtt[i] /= sm; wtt[i] /= sm;
                    wtr[i] /= sm; wtr[i] /= sm;
                }
            }
            start = stop;
        }
        const size_t i = (size_t)shell*count;
        wt[i] = left.te;
        wtt[i] = left.tt;
        wtr[i] = left.tr;
        left = right;
    }
    const size_t last = (size_t)(knots-1)*count;
    wt[last] = left.te;
    wtt[last] = left.tt;
    wtr[last] = left.tr;
    const Pair reg = regular(z, ell, true), out = outgoing(z, ell);
    const Z den_e = te.u*(host*out.v) - te.v*out.u;
    const Z den_m = tm.u*(out.v/host) - tm.v*out.u;
    coeff[lane] = (te.u*(host*reg.v) - te.v*reg.u)/den_e;
    coeff[count + lane] = (tm.u*(reg.v/host) - tm.v*reg.u)/den_m;
    const Z e = ((Z(0,1)*host)/den_e)/den_e;
    const Z m = ((Z(0,1)/host)/den_m)/den_m;
    for (int knot = 0; knot < knots; ++knot) {
        const size_t i = (size_t)knot*count;
        wt[i] *= e;
        wtt[i] *= m;
        wtr[i] *= m;
    }
}

extern "C" __global__ void radial_project(const Z* a, const Z* b, const Z* mu_data, const Z* kh,
        int count, int qs, int order, Z* p, Z* s) {
    const int lane = blockDim.x*blockIdx.x + threadIdx.x;
    if (lane >= count) return;
    const int profile = lane/qs;
    const Z mu = mu_data[lane];
    Z last(0), current(1), pa(0), sa(0);
    for (int ell = 1; ell <= order; ++ell) {
        const double w = (2.0*ell + 1)/(ell*(ell + 1.0));
        const Z tau = (double)ell*mu*current - (ell + 1.0)*last;
        const int offset = profile*order + ell - 1;
        pa += w*(a[offset]*tau + b[offset]*current);
        sa += w*(a[offset]*current + b[offset]*tau);
        const Z next = ((2.0*ell + 1.0)*mu*current - (ell + 1.0)*last)/(double)ell;
        last = current;
        current = next;
    }
    const Z scale = Z(0, 1)/kh[profile];
    p[lane] = scale*pa;
    s[lane] = scale*sa;
}
