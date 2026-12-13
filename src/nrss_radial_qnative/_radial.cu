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
