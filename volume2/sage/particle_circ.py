#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.8: a particle on a circular equatorial orbit of the Kerr black hole (module).

Units: mass of the black hole m = 1, mass of the particle m_0 = 1.  Conventions of the book:
  - Kinnersley tetrad (l, k, m, mbar), k being the ingoing vector; zeta = r - i a cos(theta);
  - modes e^{-i omega t + i mz phi}, omega = mz Omega; harmonics S = _{-2}S_{l mz}^{a omega}(theta), real, of unit norm for
    sin(theta) d(theta), with the sign of sqrt(2 pi) _{-2}Y_{l mz}(theta, 0) at a omega = 0 (continuity in a omega);
  - R^in = Delta^2 e^{-i k r_*} (1 + ...) at the horizon, R^up = r^3 e^{i omega r_*} (1 + ...) at infinity,
    Wronskian W = Delta^{-1} (R^in R^up' - R^up R^in') = 2 i omega B^inc;
  - amplitudes Z^infty = I[R^in]/W, Z^H = I[R^up]/W with (Property rec:Z_particle)
        I[R] = u^t/(2 r_0^3) { sigma_0^2 (r_0 S_2 - 2 i a S_1) R + 2 i r_0 sigma_0 varpi_0 S_1 (D R - 2 R/r_0)
                                - varpi_0^2 S_0 (r_0 D D R - 2 D R) },
    sigma_0 = 1 - a Omega, varpi_0 = (r_0^2 + a^2) Omega - a, D = d/dr - i K/Delta, S_0 = S(pi/2), S_1 = S'(pi/2) - mz sigma_0 S_0,
    S_2 = - 2 mz sigma_0 S_1 - lambda S_0.

Functions: orbit, swsh (spin-weighted spheroidal harmonics, spectral method in mpmath), radial (R^in, R^up and their Wronskian at r_0),
amplitudes (Z^infty, Z^H of a mode).  Used by rec_check15.py.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmath as mp
import teu_radial as tr

j = mp.mpc(0, 1)


def orbit(a, r0, sign=1):
    """Circular equatorial geodesic of radius r0 (sign = +1: prograde, -1: retrograde; a >= 0).  Returns a dict with Omega, u^t,
    sigma_0, varpi_0, the specific energy eps and angular momentum ell (Volume 1, Eqs. (e:gek:Omega_circ), (e:gek:ut_circ_orb),
    (e:gek:veps_circ), (e:gek:ell_circ))."""
    a, r0 = mp.mpf(a), mp.mpf(r0)
    sq = mp.sqrt(r0)
    Om = sign / (r0 * sq + sign * a)
    den = mp.sqrt(r0**2 - 3 * r0 + sign * 2 * a * sq)
    ut = (r0 + sign * a / sq) / den
    eps = (r0**2 - 2 * r0 + sign * a * sq) / (r0 * den)
    ell = sign * (r0**2 + a**2 - sign * 2 * a * sq) / (sq * den)
    return dict(a=a, r0=r0, Om=Om, ut=ut, sig=1 - a * Om, vp=(r0**2 + a**2) * Om - a, eps=eps, ell=ell, D0=r0**2 - 2 * r0 + a**2)


def goldberg(s, l, mz, th):
    """sqrt(2 pi) _sY_{l mz}(theta, 0), from the formula (e:swh:Goldberg) of Appendix A."""
    f = mp.factorial
    pref = (-1)**mz * mp.sqrt(f(l + mz) * f(l - mz) * (2 * l + 1) / (4 * mp.pi * f(l + s) * f(l - s))) * mp.sin(th / 2)**(2 * l)
    tot = mp.mpf(0)
    for rr in range(max(0, mz - s), min(l - s, l + mz) + 1):
        tot += mp.binomial(l - s, rr) * mp.binomial(l + s, rr + s - mz) * (-1)**(l - rr - s) * mp.cot(th / 2)**(2 * rr + s - mz)
    return mp.sqrt(2 * mp.pi) * pref * tot


def _jacobi_basis(al, be, N):
    """Three-term recurrence of the orthonormal Jacobi polynomials p_k (weight (1-x)^al (1+x)^be): x p_k = A_{k+1} p_{k+1} + B_k p_k + A_k p_{k-1}."""
    A = [mp.mpf(0)] * (N + 1)
    B = [mp.mpf(0)] * (N + 1)
    for k in range(N + 1):
        c = 2 * k + al + be
        B[k] = mp.mpf(be**2 - al**2) / (c * (c + 2)) if c != 0 else mp.mpf(be - al) / (al + be + 2)
        if k >= 1:
            A[k] = 2 / mp.mpf(c) * mp.sqrt(mp.mpf(k) * (k + al) * (k + be) * (k + al + be) / ((c - 1) * (c + 1)))
    return A, B


def _theta_k(al, be, k, x, deriv=True):
    """Normalized c = 0 eigenfunction (1-x)^{al/2} (1+x)^{be/2} p_k(x) and (if deriv) its derivative with respect to x."""
    h = 2**(al + be + 1) * mp.gamma(k + al + 1) * mp.gamma(k + be + 1) / ((2 * k + al + be + 1) * mp.factorial(k) * mp.gamma(k + al + be + 1))
    P = mp.jacobi(k, al, be, x)
    w = (1 - x)**(mp.mpf(al) / 2) * (1 + x)**(mp.mpf(be) / 2)
    if not deriv:
        return w * P / mp.sqrt(h), None
    dP = (k + al + be + 1) / mp.mpf(2) * mp.jacobi(k - 1, al + 1, be + 1, x) if k >= 1 else mp.mpf(0)
    dw = w * (-mp.mpf(al) / (2 * (1 - x)) + mp.mpf(be) / (2 * (1 + x)))
    return w * P / mp.sqrt(h), (dw * P + w * dP) / mp.sqrt(h)


def swsh(s, l, mz, c, N=None):
    """Spin-weighted spheroidal harmonic _sS_{l mz}^c: returns (A, S), where A is the eigenvalue _sA_{l mz}(c) and S(theta) -> (S, dS/dtheta)
    [S(theta, deriv=False) -> S only].
    Spectral method: in the orthonormal basis of the c = 0 eigenfunctions, the angular operator is diag(A_k(0)) - c^2 x^2 + 2 c s x
    (x = cos theta), x being the tridiagonal Jacobi matrix.  The sign is fixed by continuity from c = 0, where S = sqrt(2 pi) _sY_{l mz}(theta, 0)."""
    c = mp.mpf(c)
    al, be = abs(mz + s), abs(mz - s)
    lmin = max(abs(mz), abs(s))
    idx = l - lmin
    if N is None:
        N = idx + 24 + int(4 * abs(c))
    A_, B_ = _jacobi_basis(al, be, N + 2)
    J = mp.zeros(N + 2, N + 2)
    for k in range(N + 2):
        J[k, k] = B_[k]
        if k + 1 < N + 2:
            J[k, k + 1] = J[k + 1, k] = A_[k + 1]
    J2 = (J * J)[:N, :N]
    J1 = J[:N, :N]
    A0 = mp.diag([mp.mpf((lmin + k - s) * (lmin + k + s + 1)) for k in range(N)])
    # sign of the c = 0 basis function with respect to the convention of the book
    th0 = mp.mpf(1)
    sgn0 = mp.sign(_theta_k(al, be, idx, mp.cos(th0))[0] * goldberg(s, l, mz, th0))
    # continuation in c (steps of at most 1/2), the eigenvector keeping a positive overlap with the previous one
    nstep = max(1, int(mp.ceil(abs(c) * 2)))
    vprev = mp.matrix(N, 1)
    vprev[idx] = 1
    Aval = None
    for i in range(1, nstep + 1):
        ci = c * i / nstep
        E, Qm = mp.eigsy(A0 - ci**2 * J2 + 2 * ci * s * J1)
        order = sorted(range(N), key=lambda n_: E[n_])
        n_ = order[idx]
        v = Qm[:, n_]
        if (v.T * vprev)[0] < 0:
            v = -v
        vprev, Aval = v, E[n_]
    if c == 0:
        Aval = mp.mpf((l - s) * (l + s + 1))
    coef = [sgn0 * vprev[k] for k in range(N)]

    def S(th, deriv=True):
        x = mp.cos(th)
        val = dval = mp.mpf(0)
        for k in range(N):
            if coef[k] != 0:
                t, dt = _theta_k(al, be, k, x, deriv)
                val += coef[k] * t
                if deriv:
                    dval += coef[k] * dt
        return (val, -mp.sin(th) * dval) if deriv else val
    return Aval, S


def radial(a, w, mz, lam, r0, rmax=None, binc_inf=False, guard=25, s=-2):
    """Homogeneous solutions of the radial Teukolsky equation of spin weight s (default -2; lam is the separation constant
    for that spin weight) at r0: returns ((R^in, R^in'), (R^up, R^up'), W), where
    W = Delta^(s+1) (R^in R^up' - R^up R^in') is the Wronskian (e:rec:Wronskian), evaluated at r0 (W = 2 i omega B^inc).
    R^in is continued from the horizon (Frobenius series), R^up from rmax (asymptotic series), by Taylor expansions.
    Far from the hole the solutions oscillate as e^{+- i omega r}: the Taylor steps are limited to 3/|omega| (the terms of the
    series of e^{i omega h} reach e^{|omega| h} before decreasing) and `guard` additional digits are used, since the error on
    R^up at r0 is amplified by a factor of order (rmax/r0)^4 with respect to the error at rmax (R^up is the dominant solution at
    infinity only).  With binc_inf=True, the value of 2 i omega B^inc obtained from the behaviour of R^in at rmax is returned in
    addition, for comparison."""
    dps0 = mp.mp.dps
    mp.mp.dps = dps0 + guard
    try:
        eq = tr.Radial(s, 1, a, w, mz, lam)
        r0 = mp.mpf(r0)
        hmax = 3 / abs(mp.mpf(w))
        if rmax is None:
            rmax = max((60 + 2.4 * dps0) / abs(w), 2 * r0)
        x0 = min(eq.eps / 4, (r0 - eq.rp) / 2)          # starting point of the continuation, between the horizon and r0
        (R, dR), _ = eq.horizon_basis(x0)
        rc = eq.rp + x0
        Rin0 = None
        while rc < (rmax if binc_inf else r0):
            r1 = min(rmax, rc + min((rc - eq.rp) / 2, hmax))
            if Rin0 is None and r1 >= r0:
                Rin0 = eq.taylor_step(rc, R, dR, r0)
                if not binc_inf:
                    break
            R, dR = eq.taylor_step(rc, R, dR, r1)
            rc = r1
        (Ro, dRo) = eq.infinity_series(+1, rmax)
        if binc_inf:
            (Ri, dRi) = eq.infinity_series(-1, rmax)
            Winf = 2 * j * w * (R * dRo - Ro * dR) / (Ri * dRo - Ro * dRi)
        R, dR, rc = Ro, dRo, rmax
        while rc > r0:
            r1 = max(r0, rc - min((rc - eq.rp) / 2, hmax))
            R, dR = eq.taylor_step(rc, R, dR, r1)
            rc = r1
        W = (Rin0[0] * dR - R * Rin0[1]) * (r0**2 - 2 * r0 + mp.mpf(a)**2)**(s + 1)
    finally:
        mp.mp.dps = dps0
    if binc_inf:
        return tuple(+v for v in Rin0), (+R, +dR), +W, +Winf
    return tuple(+v for v in Rin0), (+R, +dR), +W


def second_derivative(a, w, mz, lam, r0, R, dR):
    """R'' from the homogeneous radial equation (s = -2): Delta R'' - Delta' R' + [(K^2 + 4 i (r-1) K)/Delta - 8 i w r - lam] R = 0."""
    D0 = r0**2 - 2 * r0 + a**2
    K = (r0**2 + a**2) * w - a * mz
    return (2 * (r0 - 1) * dR - ((K**2 + 4 * j * (r0 - 1) * K) / D0 - 8 * j * w * r0 - lam) * R) / D0


def source_coefficients(orb, mz, lam, S0, dS0):
    """Coefficients (c_0, c_1, c_2) such that I[R] = c_0 R(r_0) + c_1 R'(r_0) + c_2 R''(r_0), for any function R (Property rec:Z_particle)."""
    a, r0, Om, ut, sig, vp, D0 = (orb[k_] for k_ in ('a', 'r0', 'Om', 'ut', 'sig', 'vp', 'D0'))
    w = mz * Om
    K = mz * vp                                  # K(r_0) = mz varpi_0
    kap = K / D0
    dkap = (2 * r0 * w * D0 - K * 2 * (r0 - 1)) / D0**2      # (K/Delta)'(r_0)
    S1 = dS0 - mz * sig * S0                     # L_2^+ S at the equator, Q = - mz sigma_0
    S2 = -2 * mz * sig * S1 - lam * S0           # L_1^+ L_2^+ S at the equator
    pre = ut / (2 * r0**3)
    # D R = R' - i kap R ;  D D R = R'' - 2 i kap R' - (i kap' + kap^2) R
    c2 = pre * (-vp**2 * S0 * r0)
    c1 = pre * (2 * j * r0 * sig * vp * S1 - vp**2 * S0 * (r0 * (-2 * j * kap) - 2))
    c0 = pre * (sig**2 * (r0 * S2 - 2 * j * a * S1) + 2 * j * r0 * sig * vp * S1 * (-j * kap - 2 / r0)
                - vp**2 * S0 * (r0 * (-(j * dkap + kap**2)) + 2 * j * kap))
    return c0, c1, c2


def amplitudes(a, r0, l, mz, sign=1, full=False):
    """Amplitudes Z^infty and Z^H of the mode (l, mz), mz != 0, for the circular equatorial geodesic of radius r0."""
    orb = orbit(a, r0, sign)
    w = mz * orb['Om']
    A, S = swsh(-2, l, mz, orb['a'] * w)
    lam = A - 2 * orb['a'] * mz * w + (orb['a'] * w)**2
    S0, dS0 = S(mp.pi / 2)
    (Rin, dRin), (Rup, dRup), W = radial(orb['a'], w, mz, lam, orb['r0'])
    Binc = W / (2 * j * w)
    c0, c1, c2 = source_coefficients(orb, mz, lam, S0, dS0)
    d2in = second_derivative(orb['a'], w, mz, lam, orb['r0'], Rin, dRin)
    d2up = second_derivative(orb['a'], w, mz, lam, orb['r0'], Rup, dRup)
    Zinf = (c0 * Rin + c1 * dRin + c2 * d2in) / W
    ZH = (c0 * Rup + c1 * dRup + c2 * d2up) / W
    if full:
        return dict(orb=orb, w=w, lam=lam, A=A, S0=S0, dS0=dS0, Rin=(Rin, dRin, d2in), Rup=(Rup, dRup, d2up), Binc=Binc, W=W,
                    c=(c0, c1, c2), Zinf=Zinf, ZH=ZH)
    return Zinf, ZH


if __name__ == '__main__':
    mp.mp.dps = 30
    a_, r0_, lmax = mp.mpf(sys.argv[1]), mp.mpf(sys.argv[2]), int(sys.argv[3])
    for mz_ in range(1, lmax + 1):
        tot = 0
        for l_ in range(max(2, mz_), lmax + 1):
            Zi, Zh = amplitudes(a_, r0_, l_, mz_)
            w_ = mz_ * orbit(a_, r0_)['Om']
            P = 2 * abs(Zi)**2 / (2 * w_**2)
            tot += P
            print('l=%d m=%d  Zinf=%s  2|Z|^2/(2w^2)=%s' % (l_, mz_, mp.nstr(Zi, 15), mp.nstr(P, 15)))
        print('   m=%d total (l<=%d): %s' % (mz_, lmax, mp.nstr(tot, 12)))
