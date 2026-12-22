#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 7 (teu): high-precision solutions of the radial Teukolsky equation (module used by teu_check5.py and teu_check7.py).

Frobenius series at the horizon, analytic continuation by Taylor expansions (the equation has polynomial coefficients),
asymptotic series at infinity, projections on function and derivative.
"""
import numpy as np
import mpmath as mp
from scipy.special import roots_jacobi, eval_jacobi

j = mp.mpc(0, 1)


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


def eigen_s(s, mz, cv, idx, nb=40):
    """Eigenvalue _sA_{l m}(c) of the angular Teukolsky equation for any spin weight s (Galerkin method on Jacobi polynomials,
    double precision); l = max(|m|,|s|) + idx.  The operator is  A = A(c=0) - c^2 x^2 + 2 c s x  in the basis of the c = 0 eigenfunctions."""
    al, be = abs(mz + s), abs(mz - s)
    xg, wg = roots_jacobi(nb + 6, al, be)
    Pv = np.array([eval_jacobi(k_, al, be, xg) for k_ in range(nb)])
    Pv /= np.sqrt(np.sum(wg * Pv**2, axis=1))[:, None]
    lmin = max(abs(mz), abs(s))
    A0 = np.array([(lmin + k_ - s) * (lmin + k_ + s + 1) for k_ in range(nb)], dtype=float)
    Mx = np.diag(A0) - cv**2 * (Pv * wg * xg**2) @ Pv.T + 2 * cv * s * (Pv * wg * xg) @ Pv.T
    return float(np.sort(np.linalg.eigvalsh(Mx))[idx])


def lambda_true(s, l_, mz, av, wv):
    """Separation constant _s lambda_{l m} = A - 2 a m omega + a^2 omega^2 (mass m = 1)."""
    return eigen_s(s, mz, av * wv, l_ - max(abs(mz), abs(s))) - 2 * av * mz * wv + (av * wv)**2


def lbar_true(l_, mz, av, wv):
    return eigen_m2(mz, av * wv, l_ - max(abs(mz), 2)) - 2 * av * mz * wv + (av * wv)**2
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


def in_amplitudes(eq, rmax=None):
    """B^inc, B^ref of the solution R^in ~ Delta^(-s) e^(-i k r_*) (k != 0) of the equation eq (a Radial instance)."""
    if rmax is None:
        rmax = 90 / abs(eq.w)
    x0 = eq.eps / 4
    (R, dR), _ = eq.horizon_basis(x0)
    r0 = eq.rp + x0
    while r0 < rmax:
        r1 = min(rmax, r0 + (r0 - eq.rp) / 2)
        R, dR = eq.taylor_step(r0, R, dR, r1)
        r0 = r1
    (Ro, dRo), (Ri, dRi) = eq.infinity_series(+1, rmax), eq.infinity_series(-1, rmax)
    det = Ri * dRo - Ro * dRi
    return (R * dRo - Ro * dR) / det, (Ri * dR - R * dRi) / det

