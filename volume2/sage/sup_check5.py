#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Mode stability": checks of the proof of Whiting's theorem for the scalar field.

 A. symbolic checks (SymPy): equation obeyed by g; asymptotic exponents; kernel identity; equation obeyed by h and
    the coefficient U (named W in this script); positivity (function w of the text, named N here; imaginary part of conj(omega) U); the case a = 0; the direct energy argument;
 B. numerical check (mpmath) of the integral transform on a solution regular at the horizon, for a complex frequency
    (s = 0, -1, -2, 1);
 C. numerical check of the identity for Im(A conj(omega)) (angular equation with a complex frequency), s = 0, -1, -2.

Run:  python3 sup_check5.py        (about 6 min)
"""
import time
import sympy as sp
import mpmath as mp
import numpy as np

T0 = time.time()
I = sp.I

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
v, u, x, w, a, mz, lam, rp, rm = sp.symbols('v u x omega a m_z lambda r_p r_m')
dl = rp - rm                      # delta = r_+ - r_-
M = (rp + rm) / 2                 # mass
a2 = rp * rm                      # a^2 = r_+ r_-   (a itself is kept as an independent symbol: it enters only via a m_z)
Kp = 2 * M * rp * w - a * mz      # K(r_+) = (r_+^2 + a^2) omega - a m_z = 2 m r_+ omega - a m_z
Km = 2 * M * rm * w - a * mz
xi, eta = -I * Kp / dl, I * Km / dl

# A1. equation for g = v^eta (v - delta)^xi e^{-i omega r} R,  v = r - r_-
r = rm + v
Delta = v * (v - dl)
K = (r**2 + a2) * w - a * mz
# R = pref g with pref = v^(-eta) (v-delta)^(-xi) e^{i omega r}; logarithmic derivative of pref:
Lg = -eta / v - xi / (v - dl) + I * w
G0, G1, G2 = sp.symbols('G0 G1 G2')                    # g, g', g''
R0, R1, R2 = G0, G1 + Lg * G0, G2 + 2 * Lg * G1 + (sp.diff(Lg, v) + Lg**2) * G0          # R/pref, R'/pref, R''/pref
lhs = Delta * (Delta * R2 + sp.diff(Delta, v) * R1) + (K**2 - lam * Delta) * R0
P2 = v * (v - dl)
P1 = 2 * I * w * v**2 + 2 * (1 + 2 * I * w * rm) * v - dl * (1 - 2 * eta)
P0 = 2 * I * w * (v + rm) - lam
rhs = Delta * (P2 * G2 + P1 * G1 + P0 * G0)
assert sp.cancel(sp.together(sp.expand(lhs - rhs))) == 0
# exponents: P1(delta) = delta (1 - 2 xi), eta + xi = -2 i m omega
assert sp.simplify(P1.subs(v, dl) - dl * (1 - 2 * xi)) == 0 and sp.simplify(eta + xi + 2 * I * M * w) == 0
print("   A1. equation for g, P1(delta) = delta (1 - 2 xi), xi + eta = -2 i m omega: OK")

# A2. v^eta (v-delta)^xi e^{-i omega r} e^{i omega r_*} = const (1 - delta/v)^{i a m_z/delta}
assert sp.simplify(xi + 2 * I * M * rp * w / dl - I * a * mz / dl) == 0
assert sp.simplify(eta - 2 * I * M * rm * w / dl + I * a * mz / dl) == 0
print("   A2. behaviour of g at infinity (exponents): OK")

# A3. kernel identity  M_u e^{A u v} = L^dagger_v e^{A u v},  A = 2 i omega/delta
A = 2 * I * w / dl
k = sp.exp(A * u * v)
Ldag = sp.diff(P2 * k, v, 2) - sp.diff(P1 * k, v) + P0 * k
Mu = lambda f: u * (u - dl) * sp.diff(f, u, 2) + (-2 * I * w * u**2 + 2 * (1 - 2 * I * w * rm) * u - dl) * sp.diff(f, u) \
    - (2 * I * w * (1 + 2 * eta) * u + 2 * I * w * rm + lam) * f
assert sp.cancel(sp.together(sp.expand((Mu(k) - Ldag) / k))) == 0
print("   A3. kernel identity: OK")

# A4. equation for h = e^{-i omega x} (x - r_+)^{-2 i m omega} gtilde,  u = x - r_-
# gtilde = pref2 h with pref2 = e^{i omega x} (x - r_+)^{2 i m omega}; logarithmic derivative of pref2:
Lh = I * w + 2 * I * M * w / (x - rp)
H0, H1, H2 = sp.symbols('H0 H1 H2')                    # h, h', h''
T0_, T1_, T2_ = H0, H1 + Lh * H0, H2 + 2 * Lh * H1 + (sp.diff(Lh, x) + Lh**2) * H0
uu = x - rm
Mx = uu * (uu - dl) * T2_ + (-2 * I * w * uu**2 + 2 * (1 - 2 * I * w * rm) * uu - dl) * T1_ \
    - (2 * I * w * (1 + 2 * eta) * uu + 2 * I * w * rm + lam) * T0_
Dx = (x - rp) * (x - rm)
N = dl * x**2 + 2 * rm * (rm + 3 * rp) * x - rm * (rm**2 + 3 * rm * rp + 4 * rp**2)
Wfun = -lam - 4 * a * mz * w * (x - rm) / dl + w**2 * (x - rm) * N / (dl * (x - rp))
target = Dx * H2 + sp.diff(Dx, x) * H1 + Wfun * H0
assert sp.cancel(sp.together(sp.expand(Mx - target))) == 0
print("   A4. equation (Delta h')' + W h = 0: OK")

# A5. the function N and the coefficient of omega^2
assert sp.expand(N.subs(x, rp) - 4 * M**2 * dl) == 0
frakW = 4 * M**2 * (x - rm) / (x - rp) + (x - rm) * (x + rp + 2 * rm * (rm + 3 * rp) / dl)
assert sp.cancel(sp.together((x - rm) * N / (dl * (x - rp)) - frakW)) == 0
# form used in the text: w(x) = (x - r_-) [ (x + r_-)^2/(x - r_+) + 8 m r_-/(r_+ - r_-) ]
assert sp.cancel(sp.together((x - rm) * ((x + rm)**2 / (x - rp) + 8 * M * rm / dl) - frakW)) == 0
# a = 0: r_- = 0, the coefficient is x^4/Delta and W = omega^2 x^4/Delta - lambda
assert sp.cancel(sp.together(frakW.subs(rm, 0) - x**3 / (x - rp))) == 0
# imaginary parts
w1, w2, l1, l2 = sp.symbols('omega_1 omega_2 lambda_1 lambda_2', real=True)
xr, rpr, rmr, ar, mzr = sp.symbols('x r_p r_m a m_z', real=True)
sub = {w: w1 + I * w2, lam: l1 + I * l2, x: xr, rp: rpr, rm: rmr, a: ar, mz: mzr}
Wc = Wfun.subs(sub)
imW = sp.im(sp.expand(sp.conjugate(w1 + I * w2) * Wc))
exp_ = -(l2 * w1 - l1 * w2) + (w1**2 + w2**2) * w2 * ((xr - rmr) * N.subs(sub) / ((rpr - rmr) * (xr - rpr)))
assert sp.cancel(sp.together(sp.expand(imW - exp_))) == 0
# lambda = A + a^2 omega^2 - 2 a m_z omega  =>  Im(lambda conj(omega)) = Im(A conj(omega)) + a^2 |omega|^2 Im(omega)
A1, A2 = sp.symbols('A_1 A_2', real=True)
om = w1 + I * w2
lam_expr = A1 + I * A2 + ar**2 * om**2 - 2 * ar * mzr * om
assert sp.expand(sp.im(sp.expand(lam_expr * sp.conjugate(om))) - (A2 * w1 - A1 * w2) - ar**2 * (w1**2 + w2**2) * w2) == 0
# direct argument: Im(conj(omega) K^2) = [(r^2+a^2)^2 |omega|^2 - a^2 m_z^2] Im(omega)
rr = sp.Symbol('r', real=True)
Kc = (rr**2 + ar**2) * om - ar * mzr
assert sp.expand(sp.im(sp.expand(sp.conjugate(om) * Kc**2)) - ((rr**2 + ar**2)**2 * (w1**2 + w2**2) - ar**2 * mzr**2) * w2) == 0
print("   A5. N(r_+) = 4 m^2 delta, decomposition of the coefficient of omega^2, case a = 0, imaginary parts: OK")

# A6. spin weight s (symbolic): equation for g, kernel identity, equation for h
ss = sp.Symbol('s')
lhs = Delta * (Delta * R2 + (ss + 1) * sp.diff(Delta, v) * R1) + (K**2 - I * ss * sp.diff(Delta, v) * K + Delta * (4 * I * ss * w * r - lam)) * R0
P1s = P1 + ss * sp.diff(Delta, v)
P0s = 2 * I * w * (1 + 2 * ss) * (v + rm) - lam
rhs = Delta * (P2 * G2 + P1s * G1 + P0s * G0)
assert sp.cancel(sp.together(sp.expand(lhs - rhs))) == 0
Ldag_s = sp.diff(P2 * k, v, 2) - sp.diff(P1s * k, v) + P0s * k
Mu_s = lambda f: Mu(f) - 2 * ss * (u - dl) * sp.diff(f, u) + (2 * I * ss * w * u - 2 * ss + 4 * I * ss * w * rm) * f
assert sp.cancel(sp.together(sp.expand((Mu_s(k) - Ldag_s) / k))) == 0
Lhs_ = Lh + ss / (x - rm)                              # prefactor e^{i omega x} (x - r_+)^{2 i m omega} (x - r_-)^s
T1s, T2s = H1 + Lhs_ * H0, H2 + 2 * Lhs_ * H1 + (sp.diff(Lhs_, x) + Lhs_**2) * H0
Mxs = uu * (uu - dl) * T2s + (-2 * I * w * uu**2 + 2 * (1 - 2 * I * w * rm) * uu - dl - 2 * ss * (uu - dl)) * T1s \
    + (-(2 * I * w * (1 + 2 * eta) * uu + 2 * I * w * rm + lam) + 2 * I * ss * w * uu - 2 * ss + 4 * I * ss * w * rm) * H0
Us = Wfun - ss - ss**2 * (x - rp) / (x - rm)
assert sp.cancel(sp.together(sp.expand(Mxs - (Dx * H2 + sp.diff(Dx, x) * H1 + Us * H0)))) == 0
# exponent of g at the horizon: 2 xi - s
assert sp.simplify(P1s.subs(v, dl) - dl * (1 - (2 * xi - ss))) == 0
print("   A6. spin weight s: equation for g, kernel identity, equation for h with U_s = U - s - s^2 (x - r_+)/(x - r_-): OK")
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical check of the integral transform (complex frequency, arbitrary complex lambda)")
mp.mp.dps = 30
j = mp.mpc(0, 1)


def transform_test(av, mzv, wv, lamv, us, sv=0):
    av = mp.mpf(av)
    rpv, rmv = 1 + mp.sqrt(1 - av**2), 1 - mp.sqrt(1 - av**2)
    dv = rpv - rmv
    Kpv, Kmv = 2 * rpv * wv - av * mzv, 2 * rmv * wv - av * mzv
    xiv, etav = -j * Kpv / dv, j * Kmv / dv
    # polynomials (coefficients of increasing powers of v)
    p2 = [mp.mpc(0), -dv, mp.mpc(1)]
    p1 = [-dv * (1 - 2 * etav) - sv * dv, 2 * (1 + 2 * j * wv * rmv) + 2 * sv, 2 * j * wv]
    p0 = [2 * j * wv * (1 + 2 * sv) * rmv - lamv, 2 * j * wv * (1 + 2 * sv)]

    def shift(p, c):                # coefficients of p(c + t)
        out = [mp.mpc(0)] * len(p)
        for n, pn in enumerate(p):
            for i in range(n + 1):
                out[i] += pn * mp.binomial(n, i) * c**(n - i)
        return out
    # Frobenius series at v = delta: g = y^(2 xi) sum c_n y^n
    a_, b_, e_ = shift(p2, dv), shift(p1, dv), shift(p0, dv)
    rho = 2 * xiv - sv
    assert abs(rho * (a_[1] * (rho - 1) + b_[0])) < mp.mpf(10)**(-25)          # indicial equation
    NT = 120
    c = [mp.mpc(1)]
    for n in range(1, NT):
        acc = c[n - 1] * ((n - 1 + rho) * (n - 2 + rho) * a_[2] + b_[1] * (n - 1 + rho) + e_[0])
        if n >= 2:
            acc += c[n - 2] * (b_[2] * (n - 2 + rho) + e_[1])
        c.append(-acc / ((n + rho) * (a_[1] * (n + rho - 1) + b_[0])))
    y0 = dv / 2
    pieces = [('frob', dv, dv + y0, c)]
    g0 = sum(cn * y0**(n + rho) for n, cn in enumerate(c))
    dg0 = sum(cn * (n + rho) * y0**(n + rho - 1) for n, cn in enumerate(c))
    v0 = dv + y0
    while v0 < 30 / mp.im(wv):          # beyond, the integrand is negligible (u >= 2.5 delta)
        a_, b_, e_ = shift(p2, v0), shift(p1, v0), shift(p0, v0)
        dcf = [g0, dg0]
        for n in range(NT):
            acc = a_[1] * (n + 1) * n * dcf[n + 1] + a_[2] * n * (n - 1) * dcf[n] + b_[0] * (n + 1) * dcf[n + 1] + b_[1] * n * dcf[n] + e_[0] * dcf[n]
            if n >= 1:
                acc += b_[2] * (n - 1) * dcf[n - 1] + e_[1] * dcf[n - 1]
            dcf.append(-acc / (a_[0] * (n + 2) * (n + 1)))
        hstep = min((v0 - dv) / 2, mp.mpf(1))        # steps <= 1: no loss of accuracy by cancellation in the Taylor series
        pieces.append(('taylor', v0, v0 + hstep, dcf))
        g0 = sum(cn * hstep**n for n, cn in enumerate(dcf))
        dg0 = sum(n * cn * hstep**(n - 1) for n, cn in enumerate(dcf) if n > 0)
        v0 += hstep

    def gval(kind, lo, cf, vv):
        if kind == 'frob':
            return mp.polyval(cf[::-1], vv - lo) * (vv - lo)**rho
        return mp.polyval(cf[::-1], vv - lo)
    Ac = 2 * j * wv / dv
    worst = mp.mpf(0)
    for uv in [uu_ * dv for uu_ in us]:
        mom = []
        for n in range(3):          # moments: int v^n e^{A u v} g dv = A^{-n} d^n gtilde/du^n
            tot = mp.mpc(0)
            for (kind, lo, hi, cf) in pieces:
                nsub = int(mp.ceil(hi - lo))                # subintervals of length <= 1 (oscillating integrand)
                pts = [lo + (hi - lo) * i_ / nsub for i_ in range(nsub + 1)]
                tot += mp.quad(lambda vv: vv**n * mp.exp(Ac * uv * vv) * gval(kind, lo, cf, vv), pts)
            mom.append(tot)
        gt0, gt1, gt2 = mom[0], Ac * mom[1], Ac**2 * mom[2]
        t1 = uv * (uv - dv) * gt2
        t2 = (-2 * j * wv * uv**2 + 2 * (1 - 2 * j * wv * rmv) * uv - dv - 2 * sv * (uv - dv)) * gt1
        t3 = (-(2 * j * wv * (1 + 2 * etav) * uv + 2 * j * wv * rmv + lamv) + 2 * j * sv * wv * uv - 2 * sv + 4 * j * sv * wv * rmv) * gt0
        res = abs(t1 + t2 + t3) / max(abs(t1), abs(t2), abs(t3))
        worst = max(worst, res)
        # equation for h and derivative of the energy current
        xv = uv + rmv
        pf = mp.exp(-j * wv * xv) * (xv - rpv)**(-2 * j * wv) * (xv - rmv)**(-sv)
        lg = -j * wv - 2 * j * wv / (xv - rpv) - sv / (xv - rmv)          # logarithmic derivative of the prefactor (m = 1)
        h0 = pf * gt0
        h1 = pf * (gt1 + lg * gt0)
        h2 = pf * (gt2 + 2 * lg * gt1 + (lg**2 + 2 * j * wv / (xv - rpv)**2 + sv / (xv - rmv)**2) * gt0)
        Dv, dDv = (xv - rpv) * (xv - rmv), 2 * xv - rpv - rmv
        Nv = dv * xv**2 + 2 * rmv * (rmv + 3 * rpv) * xv - rmv * (rmv**2 + 3 * rmv * rpv + 4 * rpv**2)
        Wv = -lamv - 4 * av * mzv * wv * (xv - rmv) / dv + wv**2 * (xv - rmv) * Nv / (dv * (xv - rpv)) - sv - sv**2 * (xv - rpv) / (xv - rmv)
        res2 = abs(Dv * h2 + dDv * h1 + Wv * h0) / max(abs(Dv * h2), abs(dDv * h1), abs(Wv * h0))
        worst = max(worst, res2)
    return worst


for (av, mzv, wv, lamv) in (('0.8', 1, mp.mpc('0.4', '0.15'), mp.mpc('2.3', '-0.4')), ('0.95', 2, mp.mpc('0.9', '0.25'), mp.mpc('5.1', '0.7')),
                            ('0', 0, mp.mpc('-0.3', '0.2'), mp.mpc('2', '0'))):
    worst = transform_test(av, mzv, wv, lamv, [mp.mpf('2.5'), mp.mpf('3.5'), mp.mpf('6')])           # u/delta
    print("   a/m = %s, m_az = %d, omega = %s, lambda = %s: largest relative residual %s" % (av, mzv, mp.nstr(wv, 3), mp.nstr(lamv, 3), mp.nstr(worst, 3)))
    assert worst < mp.mpf(10)**(-15)
for (sv, av, mzv, wv, lamv) in ((-2, '0.8', 2, mp.mpc('0.5', '0.2'), mp.mpc('3.1', '0.6')), (-1, '0.6', -1, mp.mpc('0.7', '0.3'), mp.mpc('1.4', '-0.2')),
                                 (1, '0.8', 1, mp.mpc('0.6', '0.12'), mp.mpc('0.9', '0.3'))):       # s = 1: g ~ (y - delta)^(2 xi - 1), Re(2 xi - 1) = -0.36
    worst = transform_test(av, mzv, wv, lamv, [mp.mpf('2.5'), mp.mpf('4')], sv=sv)
    print("   s = %d, a/m = %s, m_az = %d, omega = %s, lambda = %s: largest relative residual %s" % (sv, av, mzv, mp.nstr(wv, 3), mp.nstr(lamv, 3), mp.nstr(worst, 3)))
    assert worst < mp.mpf(10)**(-15 if sv <= 0 else -10)        # s = 1: integrable singularity of g at the horizon (less accurate quadrature)
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("C. angular equation with a complex frequency: Im(A conj(omega))")
for (mzv, av, wv, idx) in ((0, 0.9, 0.7 + 0.3j, 0), (1, 0.8, 0.4 + 0.15j, 0), (2, 0.99, -1.1 + 0.6j, 1), (1, 0.6, 2.0 + 1.5j, 2)):
    nb = 60
    ls = np.arange(abs(mzv), abs(mzv) + nb)
    X = np.zeros((nb, nb))
    for i, l_ in enumerate(ls[:-1]):
        X[i, i + 1] = X[i + 1, i] = np.sqrt(((l_ + 1)**2 - mzv**2) / ((2 * l_ + 1) * (2 * l_ + 3)))      # matrix of cos(theta)
    cc = av * wv
    Mat = np.diag(ls * (ls + 1.0)).astype(complex) - cc**2 * (X @ X)        # A = l(l+1) - c^2 cos^2(theta) on the eigenspace
    ev, vec = np.linalg.eig(Mat)
    order = np.argsort(ev.real)
    Aev, cvec = ev[order[idx]], vec[:, order[idx]]
    assert abs(cvec[-1]) < 1e-12 * np.linalg.norm(cvec)                     # truncation
    n2 = np.sum(abs(cvec)**2)
    grad = np.sum(ls * (ls + 1.0) * abs(cvec)**2)                           # int (|S'|^2 + m^2 |S|^2/sin^2) sin
    cos2 = np.linalg.norm(X @ cvec)**2                                      # int cos^2 |S|^2 sin
    lhs_ = (Aev * np.conj(wv)).imag * n2
    rhs_ = -wv.imag * (grad + av**2 * abs(wv)**2 * cos2)
    assert abs(lhs_ - rhs_) < 1e-9 * abs(rhs_) and lhs_ < 0
    print("   m_az = %d, a omega = %s: A = %s, Im(A conj(omega)) = %.6f" % (mzv, np.round(cc, 6), np.round(Aev, 6), (Aev * np.conj(wv)).imag))
# spin weight s <= 0: Im(A conj(omega)) J_0 = -Im(omega) [J_1 - s J_0 + a^2 |omega|^2 J_2],  J_1 - s J_0 >= -2 s J_0
from scipy.special import roots_jacobi, eval_jacobi
for (sv, mzv, av, wv, idx) in ((-2, 2, 0.9, 0.6 + 0.2j, 0), (-2, 0, 0.99, -0.8 + 0.5j, 1), (-1, 1, 0.7, 1.3 + 0.4j, 0), (-2, -3, 0.5, 0.2 + 1.1j, 2)):
    nb = 50
    al, be = abs(mzv + sv), abs(mzv - sv)
    xg, wg = roots_jacobi(nb + 8, al, be)
    Pv = np.array([eval_jacobi(k_, al, be, xg) for k_ in range(nb)])
    Pv /= np.sqrt(np.sum(wg * Pv**2, axis=1))[:, None]
    lmin = max(abs(mzv), abs(sv))
    A0 = np.array([(lmin + k_ - sv) * (lmin + k_ + sv + 1) for k_ in range(nb)], dtype=float)       # eigenvalues at c = 0
    assert A0.min() >= -2 * sv
    X1, X2 = (Pv * wg * xg) @ Pv.T, (Pv * wg * xg**2) @ Pv.T
    cc = av * wv
    ev, vec = np.linalg.eig(np.diag(A0).astype(complex) - cc**2 * X2 + 2 * cc * sv * X1)
    order = np.argsort(ev.real)
    Aev, cvec = ev[order[idx]], vec[:, order[idx]]
    assert abs(cvec[-1]) < 1e-12 * np.linalg.norm(cvec)
    # integrals J_0, J_1, J_2 from their definitions (Gauss-Legendre quadrature in x = cos(theta); the integrands are polynomials)
    xq, wq = np.polynomial.legendre.leggauss(3 * nb + 40)
    norms = np.sqrt(np.array([np.sum(wg * eval_jacobi(k_, al, be, xg)**2) for k_ in range(nb)]))
    wf = (1 - xq)**(al / 2) * (1 + xq)**(be / 2)
    dwf = wf * (-al / (2 * (1 - xq)) + be / (2 * (1 + xq)))
    phi = np.array([wf * eval_jacobi(k_, al, be, xq) / norms[k_] for k_ in range(nb)])
    dP = np.array([np.zeros_like(xq) if k_ == 0 else 0.5 * (k_ + al + be + 1) * eval_jacobi(k_ - 1, al + 1, be + 1, xq) for k_ in range(nb)])
    dphi = np.array([(dwf * eval_jacobi(k_, al, be, xq) + wf * dP[k_]) / norms[k_] for k_ in range(nb)])
    Sq, dSq = cvec @ phi, cvec @ dphi                  # S and dS/dx
    J0 = np.sum(wq * abs(Sq)**2)
    J1 = np.sum(wq * ((1 - xq**2) * abs(dSq)**2 + (mzv + sv * xq)**2 / (1 - xq**2) * abs(Sq)**2))     # |dS/dtheta|^2 = (1-x^2)|dS/dx|^2
    J2 = np.sum(wq * xq**2 * abs(Sq)**2)
    assert abs(J0 - np.sum(abs(cvec)**2)) < 1e-10 * J0
    assert abs((J1 - sv * J0) - np.sum(A0 * abs(cvec)**2)) < 1e-8 * J1           # quadratic form of the c = 0 operator
    assert J1 + sv * J0 > -1e-10 * J1 and J1 - sv * J0 >= -2 * sv * J0 * (1 - 1e-10)
    lhs_ = (Aev * np.conj(wv)).imag * J0
    rhs_ = -wv.imag * (J1 - sv * J0 + av**2 * abs(wv)**2 * J2)
    assert abs(lhs_ - rhs_) < 1e-8 * abs(rhs_) and -(Aev * np.conj(wv)).imag >= -2 * sv * wv.imag
    print("   s = %d, m_az = %d, a omega = %s: A = %s, -Im(A conj(omega))/Im(omega) = %.4f >= %d" % (sv, mzv, np.round(cc, 6), np.round(Aev, 6), -(Aev * np.conj(wv)).imag / wv.imag, -2 * sv))
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
