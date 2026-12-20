#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 7 (teu), Section "Conservation relations and energy fluxes": checks.

A. symbolic: the conserved sesquilinear form, the Wronskian constant at the horizon (leading terms), the algebra leading
   to the conservation relations for s = +2 and s = -2, the scalar energy current, the Weyl scalars of plane waves;
B. high-precision numerics (mpmath, Taylor/Frobenius/asymptotic series): amplitudes B^inc, B^ref, C^up, C^ref
   of the solutions R^in and R^up for s in {0, +-1, +-2}; test of all the relations of the section.

Run:  python3 teu_check5.py        (about 40 s)
"""
import time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.special import roots_jacobi, eval_jacobi

T0 = time.time()
I = sp.I

# ---------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, m, a, w, lam = sp.symbols('r m a omega lambda', real=True)
kk = sp.Symbol('m_az', real=True)                      # azimuthal number
s = sp.Symbol('s', integer=True)
Dl = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * kk


def radial_op(R, s_, w_, k_, lam_):
    K_ = (r**2 + a**2) * w_ - a * k_
    return Dl**(-s_) * sp.diff(Dl**(s_ + 1) * sp.diff(R, r), r) + ((K_**2 - 2 * I * s_ * (r - m) * K_) / Dl + 4 * I * s_ * w_ * r - lam_) * R


def sec_der(R, s_, w_, k_, lam_):
    """R'' from the radial equation."""
    K_ = (r**2 + a**2) * w_ - a * k_
    return -((s_ + 1) * sp.diff(Dl, r) * sp.diff(R, r) + ((K_**2 - 2 * I * s_ * (r - m) * K_) / Dl + 4 * I * s_ * w_ * r - lam_) * R) / Dl


# 1. conserved form.  R1: solution for (s, lambda);  R2: solution for (-s, lambda + 2s);  Q := conj(R2) obeys the
#    conjugate equation, i.e. (for real omega, lambda) the equation with (-s, -omega, -m_az, lambda + 2s)  [Property radial_sym]
R1, Q = sp.Function('R1')(r), sp.Function('Q')(r)
for sv in (0, 1, 2, -1, -2, 3):
    Wform = Dl * (R1 * sp.diff(Q, r) - Q * sp.diff(R1, r)) - sv * sp.diff(Dl, r) * R1 * Q
    # equality with the Wronskian of R1 and Delta^(-s) Q
    assert sp.simplify(Wform - Dl**(sv + 1) * (R1 * sp.diff(Dl**(-sv) * Q, r) - Dl**(-sv) * Q * sp.diff(R1, r))) == 0
    # derivative, using the two equations
    e1 = sec_der(R1, sv, w, kk, lam)
    e2 = sec_der(Q, -sv, -w, -kk, lam + 2 * sv)
    assert sp.simplify(radial_op(R1, sv, w, kk, lam).subs(sp.diff(R1, r, 2), e1)) == 0
    dW = sp.diff(Wform, r).subs({sp.diff(R1, r, 2): e1, sp.diff(Q, r, 2): e2})
    assert sp.simplify(dW) == 0
print("   d/dr [ Delta (R_s conj(R_-s)' - conj(R_-s) R_s') - s Delta' R_s conj(R_-s) ] = 0  (s = 0, +-1, +-2, 3): OK")

# 2. algebra of the constants
k, kap, mrp = sp.symbols('k kappa mu', positive=True)          # mu stands for 2 m r_+ ;  r_+ - r_- = 2 mu kappa
Gam = I * k * (2 * kap - I * k) * (k**2 + kap**2) / kap**4
q_ = k / (2 * kap)
assert sp.simplify(Gam - (2 - 2 * I * q_) * (1 - 2 * I * q_) * (-2 * I * q_) * (-1 - 2 * I * q_)) == 0
N = (2 * mrp * kap)**4 * Gam
assert sp.simplify(N - 16 * mrp**4 * k * (k + 2 * I * kap) * (k**2 + kap**2)) == 0
C = sp.Symbol('C', positive=True)                                # Starobinsky constant
# (b) for s = 2:  omega [ B_2^inc conj(B_-2^inc) - B_2^ref conj(B_-2^ref) ] = mu (k - 2 i kappa),
#     with conj(B_-2^inc) = conj(N) conj(B_2^inc)/(16 w^4),  conj(B_-2^ref) = 16 w^4 conj(N) conj(B_2^ref)/C
bracket = mrp * (k - 2 * I * kap) / (w * sp.conjugate(N))        # = |B_2^inc|^2/(16 w^4) - 16 w^4 |B_2^ref|^2/C
assert sp.simplify(bracket - 1 / (16 * mrp**3 * w * k * (k**2 + kap**2))) == 0
# same relation in terms of the s = -2 amplitudes: |B_2^inc|^2 = 256 w^8 |B_-2^inc|^2/|N|^2, |B_2^ref|^2 = C^2 |B_-2^ref|^2/(256 w^8 |N|^2)
bi, br = sp.symbols('beta_i beta_r', positive=True)
N2 = sp.simplify(N * sp.conjugate(N))
rel = (256 * w**8 * bi / N2) / (16 * w**4) - 16 * w**4 * (C**2 * br / (256 * w**8 * N2)) / C - 1 / (16 * mrp**3 * w * k * (k**2 + kap**2))
rel2 = 16 * w**4 * bi - C * br / (16 * w**4) - 16 * mrp**5 * k * (k**2 + kap**2) * (k**2 + 4 * kap**2) / w
assert sp.simplify(rel * N2 - rel2) == 0
# |d|^2 for the Sasaki-Nakamura amplitude  d = 4 mu^(5/2) (kappa - i k)(2 kappa - i k)
dd = 4 * mrp**sp.Rational(5, 2) * (kap - I * k) * (2 * kap - I * k)
assert sp.simplify(dd * sp.conjugate(dd) - 16 * mrp**5 * (k**2 + kap**2) * (k**2 + 4 * kap**2)) == 0
# Starobinsky constant: expression of the text versus the expression |C|^2 of Teukolsky-Press / Brito-Cardoso-Pani (Q = lambdabar + 2)
lb_ = sp.Symbol('lambdabar', real=True)
aw_ = a * w
C_text = lb_**2 * (lb_ + 2)**2 - 8 * lb_ * (aw_ * (aw_ - kk) * (5 * lb_ + 6) - 12 * aw_**2) + 144 * aw_**2 * (aw_ - kk)**2 + 144 * m**2 * w**2
Q_ = lb_ + 2
B2_ = Q_**2 + 4 * kk * a * w - 4 * a**2 * w**2
C_lit = B2_ * ((Q_ - 2)**2 + 36 * a * w * kk - 36 * a**2 * w**2) + (2 * Q_ - 1) * (96 * a**2 * w**2 - 48 * a * w * kk) + 144 * w**2 * (m**2 - a**2)
assert sp.expand(C_text - C_lit) == 0
print("   N = (r_+ - r_-)^4 Gamma = 16 (2 m r_+)^4 k (k + 2 i kappa)(k^2 + kappa^2); conservation relations for s = +-2; |d|^2: OK")

# 3. horizon value of the Wronskian constant:  Delta^(s+1) W[ Delta^(-s) e^(-i k r_*), e^(i k r_*) ] -> 2 i (r_+^2 + a^2)(k - i s kappa)
rs = sp.Function('rstar')(r)
kH = sp.Symbol('k', real=True)
for sv in (0, 1, 2, -1, -2):
    f1, f2 = Dl**(-sv) * sp.exp(-I * kH * rs), sp.exp(I * kH * rs)
    Wr = Dl**(sv + 1) * (f1 * sp.diff(f2, r) - f2 * sp.diff(f1, r))
    Wr = sp.simplify(Wr.subs(sp.Derivative(rs, r), (r**2 + a**2) / Dl))
    rp = m + sp.sqrt(m**2 - a**2)
    val = sp.simplify(Wr.subs(r, rp))
    kappa_ = sp.sqrt(m**2 - a**2) / (2 * m * rp)
    assert sp.simplify(val - 2 * I * 2 * m * rp * (kH - I * sv * kappa_)) == 0
print("   Wronskian constant at the horizon = 4 i m r_+ (k - i s kappa): OK")

# 4. scalar field: radial component of the energy current in Boyer-Lindquist coordinates
th, t, ph = sp.symbols('theta t varphi', real=True)
rho2 = r**2 + a**2 * sp.cos(th)**2
gdd = sp.zeros(4, 4)                                     # Kerr metric, coordinates (t, r, theta, phi)
gdd[0, 0] = -(1 - 2 * m * r / rho2)
gdd[0, 3] = gdd[3, 0] = -2 * a * m * r * sp.sin(th)**2 / rho2
gdd[1, 1] = rho2 / Dl
gdd[2, 2] = rho2
gdd[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
guu = sp.simplify(gdd.inv())
assert sp.simplify(guu[1, 1] - Dl / rho2) == 0 and guu[1, 0] == 0 and guu[1, 2] == 0 and guu[1, 3] == 0
assert sp.simplify(gdd.det() + rho2**2 * sp.sin(th)**2) == 0
print("   g^{rr} = Delta/rho^2, g^{r mu} = 0 (mu != r), det g = - rho^4 sin^2(theta): OK  (%d s)" % (time.time() - T0))

# 5. plane gravitational waves on Minkowski spacetime: linearized Riemann tensor and Weyl scalars
X = sp.symbols('t x y z', real=True)
hp, hx = sp.Function('h_plus'), sp.Function('h_cross')
for sgn in (+1, -1):                                   # direction of propagation: sgn * d/dz
    u_ = X[0] - sgn * X[3]
    h = sp.zeros(4, 4)
    h[1, 1], h[2, 2], h[1, 2], h[2, 1] = hp(u_), -hp(u_), hx(u_), hx(u_)
    def riem(a_, b_, c_, d_):
        return sp.Rational(1, 2) * (sp.diff(h[a_, d_], X[b_], X[c_]) + sp.diff(h[b_, c_], X[a_], X[d_]) - sp.diff(h[a_, c_], X[b_], X[d_]) - sp.diff(h[b_, d_], X[a_], X[c_]))
    lv = [1 / sp.sqrt(2), 0, 0, 1 / sp.sqrt(2)]
    kv = [1 / sp.sqrt(2), 0, 0, -1 / sp.sqrt(2)]
    mv_ = [0, 1 / sp.sqrt(2), I / sp.sqrt(2), 0]
    mb_ = [sp.conjugate(c) for c in mv_]
    def comp(v1, v2, v3, v4):
        return sp.simplify(sum(riem(a_, b_, c_, d_) * v1[a_] * v2[b_] * v3[c_] * v4[d_] for a_ in range(4) for b_ in range(4) for c_ in range(4) for d_ in range(4)))
    psi4, psi0 = comp(kv, mb_, kv, mb_), comp(lv, mv_, lv, mv_)
    ddp, ddx = sp.diff(hp(u_), X[0], 2), sp.diff(hx(u_), X[0], 2)
    if sgn > 0:
        assert sp.simplify(psi4 + (ddp - I * ddx)) == 0 and psi0 == 0
    else:
        assert sp.simplify(psi0 + (ddp + I * ddx)) == 0 and psi4 == 0
print("   plane waves: delta Psi_4 = -(h_+'' - i h_x'') (direction +z), delta Psi_0 = -(h_+'' + i h_x'') (direction -z): OK  (%d s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------
print("B. high-precision numerics")


def eigen_m2(mz, cv, idx, nb=40):
    """Eigenvalue _{-2}A_{l m}(c) of the angular equation (Galerkin method of teu_check2.py, double precision); l = max(|m|,2) + idx."""
    kp_, km_ = abs(mz - 2) / 2, abs(mz + 2) / 2
    xg, wg = roots_jacobi(nb + 6, 2 * kp_, 2 * km_)
    Pv = np.array([eval_jacobi(k_, 2 * kp_, 2 * km_, xg) for k_ in range(nb)])
    Pv /= np.sqrt(np.sum(wg * Pv**2, axis=1))[:, None]
    lmin = max(abs(mz), 2)
    A0 = np.array([(lmin + k_ + 2) * (lmin + k_ - 1) for k_ in range(nb)], dtype=float)
    Mx = np.diag(A0) - cv**2 * (Pv * wg * xg**2) @ Pv.T - 4 * cv * (Pv * wg * xg) @ Pv.T
    return float(np.sort(np.linalg.eigvalsh(Mx))[idx])


def lbar_true(l_, mz, av, wv):
    return eigen_m2(mz, av * wv, l_ - max(abs(mz), 2)) - 2 * av * mz * wv + (av * wv)**2
mp.mp.dps = 60
j = mp.mpc(0, 1)


class Radial:
    """Radial Teukolsky equation  Delta^2 R'' + (s+1) Delta' Delta R' + [K^2 - 2 i s (r-m) K + Delta (4 i s w r - lam)] R = 0."""

    def __init__(self, sv, mv, av, wv, mz, lamv):
        self.s, self.m, self.a, self.w, self.mz, self.lam = sv, mp.mpf(mv), mp.mpf(av), mp.mpf(wv), mz, mp.mpf(lamv)
        self.rp = self.m + mp.sqrt(self.m**2 - self.a**2)
        self.rm = self.m - mp.sqrt(self.m**2 - self.a**2)
        self.eps = self.rp - self.rm
        self.kap = self.eps / (4 * self.m * self.rp)
        self.k = self.w - self.mz * self.a / (2 * self.m * self.rp)
        self.q = self.k / (2 * self.kap)

    def polys(self, r0):
        """Coefficients (lists, increasing powers of x = r - r0) of p2 = Delta^2, p1 = (s+1) Delta' Delta, p0."""
        sv, m_, a_, w_, mz, lam_ = self.s, self.m, self.a, self.w, self.mz, self.lam
        D = [r0**2 - 2 * m_ * r0 + a_**2, 2 * (r0 - m_), mp.mpf(1)]                 # Delta
        Dp = [2 * (r0 - m_), mp.mpf(2)]                                             # Delta'
        Kp = [(r0**2 + a_**2) * w_ - a_ * mz, 2 * r0 * w_, w_]                      # K
        rm_ = [r0 - m_, mp.mpf(1)]                                                  # r - m
        rr = [r0, mp.mpf(1)]                                                        # r

        def mul(u, v):
            out = [mp.mpc(0)] * (len(u) + len(v) - 1)
            for i_, ui in enumerate(u):
                for j_, vj in enumerate(v):
                    out[i_ + j_] += ui * vj
            return out

        def add(u, v):
            n_ = max(len(u), len(v))
            return [(u[i_] if i_ < len(u) else 0) + (v[i_] if i_ < len(v) else 0) for i_ in range(n_)]

        p2 = mul(D, D)
        p1 = [(sv + 1) * c for c in mul(Dp, D)]
        p0 = add(add(mul(Kp, Kp), [-2 * j * sv * c for c in mul(rm_, Kp)]), mul(D, add([4 * j * sv * w_ * c for c in rr], [-lam_])))
        return p2, p1, p0

    def taylor_step(self, r0, R0, dR0, r1, nt=260):
        """Analytic continuation of (R, R') from r0 to r1 by the Taylor series at r0 (|r1 - r0| <= (r0 - r_+)/2)."""
        p2, p1, p0 = self.polys(r0)
        c = [mp.mpc(R0), mp.mpc(dR0)]
        for n in range(nt):
            acc = mp.mpc(0)
            for jj, pj in enumerate(p2):
                i_ = n - jj + 2
                if jj > 0 and 0 <= i_:
                    acc += pj * i_ * (i_ - 1) * c[i_]
            for jj, pj in enumerate(p1):
                i_ = n - jj + 1
                if 0 <= i_:
                    acc += pj * i_ * c[i_]
            for jj, pj in enumerate(p0):
                i_ = n - jj
                if 0 <= i_:
                    acc += pj * c[i_]
            c.append(-acc / (p2[0] * (n + 2) * (n + 1)))
        h = r1 - r0
        R = sum(cn * h**n for n, cn in enumerate(c))
        dR = sum(n * cn * h**(n - 1) for n, cn in enumerate(c) if n > 0)
        return R, dR

    def frobenius(self, alpha, x, nt=200):
        """Solution (r - r_+)^alpha (1 + f_1 x + ...) and its derivative at r = r_+ + x."""
        p2, p1, p0 = self.polys(self.rp)
        f = [mp.mpc(1)]
        for n in range(1, nt):
            acc = mp.mpc(0)
            for jj, pj in enumerate(p2):
                i_ = n - jj + 2
                if 0 <= i_ < n:
                    acc += pj * (alpha + i_) * (alpha + i_ - 1) * f[i_]
            for jj, pj in enumerate(p1):
                i_ = n - jj + 1
                if 0 <= i_ < n:
                    acc += pj * (alpha + i_) * f[i_]
            for jj, pj in enumerate(p0):
                i_ = n - jj
                if 0 <= i_ < n:
                    acc += pj * f[i_]
            ind = p2[2] * (alpha + n) * (alpha + n - 1) + p1[1] * (alpha + n) + p0[0]
            f.append(-acc / ind)
        R = sum(fn * x**(alpha + n) for n, fn in enumerate(f))
        dR = sum((alpha + n) * fn * x**(alpha + n - 1) for n, fn in enumerate(f))
        return R, dR

    def horizon_basis(self, x):
        """(R, R') at r_+ + x of the solutions equivalent to Delta^(-s) e^(-i k r_*) and to e^(i k r_*)."""
        e0 = (2 * self.m)**(j * self.q) * mp.exp(-j * self.k * (self.rp - 2 * self.m * self.rm / self.eps * mp.log(self.eps / (2 * self.m))))
        Rin, dRin = self.frobenius(-self.s - j * self.q, x)
        Rout, dRout = self.frobenius(j * self.q, x)
        n_in = self.eps**(-self.s) * e0
        return (n_in * Rin, n_in * dRin), (mp.conj(e0) * Rout, mp.conj(e0) * dRout)

    def infinity_series(self, sign, rr):
        """(R, R') at rr of R^{infty,out} (sign = +1) or R^{infty,in} (sign = -1), from the asymptotic series (optimal truncation)."""
        sv, m_, w_ = self.s, self.m, self.w
        p2, p1, p0 = self.polys(mp.mpf(0))
        p2 = p2 + [0] * (5 - len(p2))
        p1 = p1 + [0] * (5 - len(p1))
        p0 = p0 + [0] * (5 - len(p0))
        Lam = sign * j * w_
        mu = (-2 * sv - 1 + 2 * j * m_ * w_) if sign > 0 else (-1 - 2 * j * m_ * w_)
        # contribution of a_n to the coefficient of r^(mu - e), e = n - jj + d
        def contrib(n, e):
            tot = mp.mpc(0)
            for jj in range(5):
                d = e - n + jj
                if d == 0:
                    tot += p0[jj] + p1[jj] * Lam + p2[jj] * Lam**2
                elif d == 1:
                    tot += (p1[jj] + 2 * Lam * p2[jj]) * (mu - n)
                elif d == 2:
                    tot += p2[jj] * (mu - n) * (mu - n - 1)
            return tot
        assert abs(contrib(0, -4)) < mp.mpf(10)**(-50) and abs(contrib(0, -3)) < mp.mpf(10)**(-50)       # characteristic equations
        aN = [mp.mpc(1)]
        R = mp.mpc(0)
        dR = mp.mpc(0)
        last = mp.inf
        for n in range(0, 400):
            if n > 0:
                e = n - 3
                acc = sum(contrib(i_, e) * aN[i_] for i_ in range(max(0, n - 5), n))
                aN.append(-acc / contrib(n, e))
            term = aN[n] * rr**(-n)
            if n > 5 and abs(term) > last:
                break
            last = abs(term)
            R += term
            dR += aN[n] * (Lam + (mu - n) / rr) * rr**(-n)
        pref = mp.exp(Lam * rr) * rr**mu * (2 * m_)**(-sign * 2 * j * m_ * w_)
        self.trunc = last
        return pref * R, pref * dR

    def amplitudes(self, rmax=None):
        """B^inc, B^ref (R^in) and C^up, C^ref (R^up)."""
        if rmax is None:
            rmax = 90 / abs(self.w)
        x0 = self.eps / 4
        (Rin, dRin), (Rout, dRout) = self.horizon_basis(x0)
        # R^in: outward
        r0, R, dR = self.rp + x0, Rin, dRin
        while r0 < rmax:
            r1 = min(rmax, r0 + (r0 - self.rp) / 2)
            R, dR = self.taylor_step(r0, R, dR, r1)
            r0 = r1
        (Ro, dRo), (Ri, dRi) = self.infinity_series(+1, rmax), self.infinity_series(-1, rmax)
        det = Ri * dRo - Ro * dRi
        Binc = (R * dRo - Ro * dR) / det
        Bref = (Ri * dR - R * dRi) / det
        # R^up: inward
        r0, R, dR = rmax, Ro, dRo
        while r0 > self.rp + x0:
            r1 = max(self.rp + x0, r0 - (r0 - self.rp) / 2)
            R, dR = self.taylor_step(r0, R, dR, r1)
            r0 = r1
        det = Rout * dRin - Rin * dRout
        Cup = (R * dRin - Rin * dR) / det
        Cref = (Rout * dR - R * dRout) / det
        return Binc, Bref, Cup, Cref


def starobinsky(lb, av, wv, mz, mv):
    aw = av * wv
    return lb**2 * (lb + 2)**2 - 8 * lb * (aw * (aw - mz) * (5 * lb + 6) - 12 * aw**2) + 144 * aw**2 * (aw - mz)**2 + 144 * mv**2 * wv**2


tol = mp.mpf(10)**(-25)
worst = mp.mpf(0)


def close(x_, y_):
    global worst
    err = abs(x_ - y_) / max(abs(x_), abs(y_), mp.mpf(10)**(-40))
    worst = max(worst, err)
    return err < tol


# parameter sets: (m, a, m_az, omega, lambda for the spin weight -|s|)
cases = [(1, '0.6', 2, '0.5', '3.2'), (1, '0.9', 2, '0.35', '2.1'), (1, '0.8', -1, '0.7', '5.5'), ('1.3', '0.5', 0, '0.4', '4.0'),
         (1, '0.95', 3, '0.6', '6.3'), (1, 0, 1, '0.45', '4.0'),
         # true separation constants of the spheroidal harmonics for s = -2 (l, m_az) = (2,2), (3,2), (2,2), (2,-2); the last one has omega < 0
         (1, '0.7', 2, '0.3', repr(lbar_true(2, 2, 0.7, 0.3))), (1, '0.95', 2, '0.5', repr(lbar_true(3, 2, 0.95, 0.5))), (1, '0.95', 2, '0.5', repr(lbar_true(2, 2, 0.95, 0.5))),
         (1, '0.7', -2, '-0.3', repr(lbar_true(2, -2, 0.7, -0.3)))]
assert abs(lbar_true(2, 2, 0.9, 0.826141) + 0.833447) < 2e-6            # value quoted in Sec. 7.8
assert abs(lbar_true(2, -2, 0.7, -0.3) - lbar_true(2, 2, 0.7, 0.3)) < 1e-10   # symmetry (m_az, omega) -> (-m_az, -omega)
# normalization of the horizon basis: R^in / (Delta^(-s) e^(-i k r_*)) -> 1 and R^{H,out} hat / e^(i k r_*) -> 1 when r -> r_+
for sv in (0, 2, -2, 1):
    eq = Radial(sv, 1, '0.8', '0.7', 1, '3.3')
    xs = mp.mpf(10)**(-12)
    (Rin_, _), (Rout_, _) = eq.horizon_basis(xs)
    rr_ = eq.rp + xs
    rstar = rr_ + 2 * eq.m * eq.rp / eq.eps * mp.log(xs / (2 * eq.m)) - 2 * eq.m * eq.rm / eq.eps * mp.log((rr_ - eq.rm) / (2 * eq.m))
    Dl_ = xs * (rr_ - eq.rm)
    assert abs(Rin_ / (Dl_**(-sv) * mp.exp(-j * eq.k * rstar)) - 1) < mp.mpf(10)**(-10)
    assert abs(Rout_ / mp.exp(j * eq.k * rstar) - 1) < mp.mpf(10)**(-10)
print("   normalization of the solutions at the horizon (constant e_0): OK")
for sv in (0, 1, 2):
    for (mv, av, mz, wv, lamv) in cases:
        lam_minus = mp.mpf(lamv)                     # separation constant for the spin weight -s
        lam_plus = lam_minus - 2 * sv               # and for the spin weight +s
        eqp = Radial(sv, mv, av, wv, mz, lam_plus)
        eqm = Radial(-sv, mv, av, wv, mz, lam_minus)
        Bip, Brp, Cup_p, Cr_p = eqp.amplitudes()
        Bim, Brm, Cup_m, Cr_m = (Bip, Brp, Cup_p, Cr_p) if sv == 0 else eqm.amplitudes()
        mu_ = 2 * eqp.m * eqp.rp
        k_, kp_, w_ = eqp.k, eqp.kap, eqp.w
        # Wronskian constants (W_basis) on the actual solutions, at r_+ + eps/4 and at r = 90/|omega|
        x0_ = eqp.eps / 4
        (Ra, dRa), (Rb, dRb) = eqp.horizon_basis(x0_)
        assert close((x0_ * (x0_ + eqp.eps))**(sv + 1) * (Ra * dRb - Rb * dRa), 2 * j * mu_ * (k_ - j * sv * kp_))
        rbig = 90 / abs(w_)
        (Ro_, dRo_), (Ri_, dRi_) = eqp.infinity_series(+1, rbig), eqp.infinity_series(-1, rbig)
        assert close((rbig**2 - 2 * eqp.m * rbig + eqp.a**2)**(sv + 1) * (Ri_ * dRo_ - Ro_ * dRi_), 2 * j * w_)
        for (S_, Bi_, Br_, Cu_, Cr_, Bi2, Br2, Cu2, Cr2) in ((sv, Bip, Brp, Cup_p, Cr_p, Bim, Brm, Cup_m, Cr_m), (-sv, Bim, Brm, Cup_m, Cr_m, Bip, Brp, Cup_p, Cr_p)):
            h_ = mu_ * (k_ - j * S_ * kp_)
            assert close(w_ * Bi_, h_ * Cu_)                                                    # (in, up)
            assert close(w_ * (Bi_ * mp.conj(Bi2) - Br_ * mp.conj(Br2)), h_)                    # (in, in)
            assert close(h_ * (Cu_ * mp.conj(Cu2) - Cr_ * mp.conj(Cr2)), w_)                    # (up, up)
            assert close(w_ * Br_, -h_ * mp.conj(Cr2))                                          # (in, up) of opposite spin weights
        if sv == 0:
            assert close(abs(Bip)**2 - abs(Brp)**2, mu_ * k_ / w_)
        if sv == 2:
            Cst = starobinsky(lam_minus, eqp.a, w_, mz, eqp.m)
            Nn = 16 * mu_**4 * k_ * (k_ + 2 * j * kp_) * (k_**2 + kp_**2)
            # Teukolsky-Starobinsky relations between the amplitudes of the two spin weights
            assert close(Bip, 16 * w_**4 * Bim / Nn) and close(Brp, Cst * Brm / (16 * w_**4 * Nn))
            assert close(Cup_m, mp.conj(Nn) * Cup_p / (16 * w_**4)) and close(Cr_m, Cst * Cr_p / (16 * w_**4 * Nn))
            # conservation relations
            assert close(abs(Bip)**2 / (16 * w_**4) - 16 * w_**4 * abs(Brp)**2 / Cst, 1 / (16 * mu_**3 * w_ * k_ * (k_**2 + kp_**2)))
            assert close(16 * w_**4 * abs(Bim)**2 - Cst * abs(Brm)**2 / (16 * w_**4), 16 * mu_**5 * k_ * (k_**2 + kp_**2) * (k_**2 + 4 * kp_**2) / w_)
            assert close(mu_**5 * k_ * (k_**2 + kp_**2) * (k_**2 + 4 * kp_**2) * abs(Cup_p)**2 - Cst * abs(Cr_p)**2 / (256 * mu_**3 * k_ * (k_**2 + kp_**2)), w_**5)
            Rfl = 256 * w_**8 * abs(Brp)**2 / (Cst * abs(Bip)**2)
            assert close(Rfl, Cst * abs(Brm)**2 / (256 * w_**8 * abs(Bim)**2))
            assert close(1 - Rfl, w_**3 / (mu_**3 * k_ * (k_**2 + kp_**2) * abs(Bip)**2))
            print("   s = +-2, a/m = %s, m_az = %2d, m omega = %s, k = %+.4f: reflectivity = %s" % (mp.nstr(eqp.a / eqp.m, 4), mz, mp.nstr(w_ * eqp.m, 4), float(k_), mp.nstr(Rfl, 15)))
        if sv == 0:
            print("   s = 0,   a/m = %s, m_az = %2d, m omega = %s, k = %+.4f: |B_ref/B_inc|^2 = %s" % (mp.nstr(eqp.a / eqp.m, 4), mz, mp.nstr(w_ * eqp.m, 4), float(k_), mp.nstr(abs(Brp / Bip)**2, 15)))
    print("   s = +-%d: relations (in,up), (in,in), (up,up), (in,up)' for %d parameter sets: OK  (%d s)" % (sv, len(cases), time.time() - T0))
print("   largest relative discrepancy: %s" % mp.nstr(worst, 3))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
