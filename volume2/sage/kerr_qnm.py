#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin): quasinormal modes of the Kerr black hole computed from their definition (module used by rin_check.py).

 * angular eigenvalues for complex c = a omega: Galerkin matrix on Jacobi polynomials (double precision, complex symmetric)
   and Leaver's continued fraction of Property "Leaver's series for the angular equation" of Chap. 7 (mpmath);
 * radial Teukolsky equation for complex omega and lambda (class RadialC, built on teu_radial.Radial):
     - R^in : Frobenius series at the horizon (exponent -s - i q), continued along the real axis;
     - R^up : asymptotic series at a far point of a half-line  r_c + sigma e^{i theta}  along which e^{i omega r} decays,
              continued inwards along this half-line by Taylor expansions (the equation has polynomial coefficients);
 * quasinormal frequencies: zeros of the Wronskian  Delta^{s+1} (R^in dR^up/dr - R^up dR^in/dr), the separation constant
   being  lambda = A - 2 a m omega + a^2 omega^2  with A the angular eigenvalue followed by continuity.

Units: mass m = 1 by default.
"""
import numpy as np
import mpmath as mp
from scipy.special import roots_jacobi, eval_jacobi
from teu_radial import Radial

j = mp.mpc(0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# angular equation
def galerkin_matrix(s, mz, nb=40):
    """Matrices of x and x^2 in the orthonormal basis of the c = 0 eigenfunctions, and the c = 0 eigenvalues."""
    al, be = abs(mz + s), abs(mz - s)
    xg, wg = roots_jacobi(nb + 8, al, be)
    Pv = np.array([eval_jacobi(k_, al, be, xg) for k_ in range(nb)])
    Pv /= np.sqrt(np.sum(wg * Pv**2, axis=1))[:, None]
    lmin = max(abs(mz), abs(s))
    A0 = np.array([(lmin + k_ - s) * (lmin + k_ + s + 1) for k_ in range(nb)], dtype=float)
    return A0, (Pv * wg * xg) @ Pv.T, (Pv * wg * xg**2) @ Pv.T


_GAL = {}


def angular_spectrum(s, mz, c, nb=40):
    """All the eigenvalues A of the angular equation given by the Galerkin matrix (complex c)."""
    key = (s, mz, nb)
    if key not in _GAL:
        _GAL[key] = galerkin_matrix(s, mz, nb)
    A0, X1, X2 = _GAL[key]
    c = complex(c)
    return np.linalg.eigvals(np.diag(A0).astype(complex) - c**2 * X2 + 2 * c * s * X1)


def angular_cf(s, mz, c, A, ninv=0, depth=300):
    """Leaver's continued-fraction function for the angular equation (inversion number ninv); it vanishes iff A is an eigenvalue."""
    kp, km = mp.mpf(abs(mz + s)) / 2, mp.mpf(abs(mz - s)) / 2
    lmin = max(abs(mz), abs(s))
    C0 = A + s * (s + 1) + c**2 - lmin * (lmin + 1) + 2 * c * (2 * km + s + 1)
    al = lambda n: 2 * (n + 1) * (n + 2 * km + 1)
    be = lambda n: C0 + 4 * c * n - n * (n + 2 * lmin + 1)
    ga = lambda n: -2 * c * (n + lmin + s)
    # infinite part: al_n ga_{n+1} / (be_{n+1} - al_{n+1} ga_{n+2} / (...))
    tail = mp.mpc(0)
    for n in range(depth, ninv, -1):
        tail = al(n - 1) * ga(n) / (be(n) - tail)
    # finite part: be_n - al_{n-1} ga_n / (be_{n-1} - ... al_0 ga_1 / be_0)
    head = be(0)
    for n in range(1, ninv + 1):
        head = be(n) - al(n - 1) * ga(n) / head
    return head - tail


def angular_eig(s, l, mz, c, guess=None, refine=True):
    """Eigenvalue _sA_{l m}(c) for complex c: nearest Galerkin eigenvalue to `guess` (default: followed from c = 0 by continuity),
    refined with the continued fraction."""
    lmin = max(abs(mz), abs(s))
    if guess is None:
        guess = complex((l - s) * (l + s + 1))
        cc = complex(c)
        nstep = max(1, int(abs(cc) / 0.05))
        for i_ in range(1, nstep + 1):
            ev = angular_spectrum(s, mz, cc * i_ / nstep)
            guess = ev[np.argmin(abs(ev - guess))]
    else:
        ev = angular_spectrum(s, mz, c)
        guess = ev[np.argmin(abs(ev - complex(guess)))]
    if not refine or c == 0:
        return mp.mpc(guess)
    f = lambda A: angular_cf(s, mz, c, A, ninv=l - lmin)
    g0 = mp.mpc(guess)
    return mp.findroot(f, (g0, g0 * (1 + mp.mpf(10)**(-6)) + mp.mpf(10)**(-6)), solver='secant', tol=mp.mpf(10)**(-mp.mp.dps + 8), maxsteps=40)


# ---------------------------------------------------------------------------------------------------------------------
# radial equation
class RadialC(Radial):
    """Radial Teukolsky equation for complex omega and lambda."""

    def __init__(self, sv, mv, av, wv, mz, lamv):
        self.s, self.m, self.a, self.w, self.mz, self.lam = sv, mp.mpf(mv), mp.mpf(av), mp.mpc(wv), mz, mp.mpc(lamv)
        self.rp = self.m + mp.sqrt(self.m**2 - self.a**2)
        self.rm = self.m - mp.sqrt(self.m**2 - self.a**2)
        self.eps = self.rp - self.rm
        self.kap = self.eps / (4 * self.m * self.rp)
        self.k = self.w - self.mz * self.a / (2 * self.m * self.rp)
        self.q = self.k / (2 * self.kap)

    def Delta(self, r):
        return r**2 - 2 * self.m * r + self.a**2

    def infinity_series(self, sign, rr, nmax=400):
        """(R, R') at the complex point rr of the solution e^{+-i omega r_*} r^{-2s-1} or r^{-1} times (1 + a_1/r + ...):
        asymptotic series summed to its smallest term (same algorithm as teu_radial.Radial.infinity_series, complex omega)."""
        sv, m_, w_ = self.s, self.m, self.w
        p2, p1, p0 = self.polys(mp.mpf(0))
        p2 = p2 + [0] * (5 - len(p2))
        p1 = p1 + [0] * (5 - len(p1))
        p0 = p0 + [0] * (5 - len(p0))
        Lam = sign * j * w_
        mu = (-2 * sv - 1 + 2 * j * m_ * w_) if sign > 0 else (-1 - 2 * j * m_ * w_)

        def contrib(n, e):                       # contribution of a_n to the coefficient of r^(mu - e)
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
        small = mp.mpf(10)**(-mp.mp.dps + 6) * (1 + abs(w_))**2
        assert abs(contrib(0, -4)) < small and abs(contrib(0, -3)) < small          # characteristic equations
        aN = [mp.mpc(1)]
        R = dR = mp.mpc(0)
        last = mp.inf
        for n in range(0, nmax):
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
        self.coef = aN
        return pref * R, pref * dR

    def path(self, r0, R, dR, r1, nt=150):
        """Continuation of (R, R') from r0 to r1 along the segment [r0, r1]; the steps are at most half the distance to r_+
        (convergence of the Taylor series) and at most 6/|omega| (to avoid cancellations in the series of e^{i omega r})."""
        while r0 != r1:
            step = r1 - r0
            hmax = min(abs(r0 - self.rp) / 2, 6 / abs(self.w))
            rn = r1 if abs(step) <= hmax else r0 + step / abs(step) * hmax
            R, dR = self.taylor_step(r0, R, dR, rn, nt=nt)
            r0 = rn
        return R, dR

    def in_at(self, rc):
        """(R^in, dR^in/dr) at the real point rc; R^in = Delta^{-s} e^{-i k r_*} (1 + o(1)) at the horizon."""
        x0 = self.eps / 4
        n_in = self.eps**(-self.s) * (2 * self.m)**(j * self.q) * mp.exp(-j * self.k * (self.rp - 2 * self.m * self.rm / self.eps * mp.log(self.eps / (2 * self.m))))
        R, dR = self.frobenius(-self.s - j * self.q, x0)
        return self.path(self.rp + x0, n_in * R, n_in * dR, mp.mpf(rc))

    def admissible(self):
        """Interval of the angles theta in (-pi/2, pi/2) such that Im(omega e^{i theta}) > 0 (None on the cut)."""
        psi = mp.arg(self.w)                       # in (-pi, pi]; the condition is theta + psi in (0, pi) modulo 2 pi
        for shift in (0, -2 * mp.pi):
            lo, hi = max(-mp.pi / 2, -psi + shift), min(mp.pi / 2, mp.pi - psi + shift)
            if lo < hi:
                return (lo, hi)
        return None

    def up_at(self, rc, theta=None, far=None):
        """(R^up, dR^up/dr) at the real point rc, R^up being the solution recessive along the half-line rc + sigma e^{i theta};
        normalization: R^up = e^{i omega r_*} r^{-2s-1} (1 + O(1/r))."""
        if theta is None:
            lo, hi = self.admissible()
            theta = (lo + hi) / 2
        assert mp.im(self.w * mp.exp(j * theta)) > 0
        if far is None:
            far = max(mp.mpf(60), 45 / mp.im(self.w * mp.exp(j * theta)))
        rfar = rc + far * mp.exp(j * theta)
        R, dR = self.infinity_series(+1, rfar)
        return self.path(rfar, R, dR, mp.mpf(rc))

    def wronskian(self, rc=None, theta=None):
        if rc is None:
            rc = self.rp + 2 * self.m
        (Ri, dRi), (Ru, dRu) = self.in_at(rc), self.up_at(rc, theta)
        return self.Delta(mp.mpf(rc))**(self.s + 1) * (Ri * dRu - Ru * dRi)


def wronskian(s, l, mz, a, w, A=None, m=1, theta=None, Aguess=None):
    """Wronskian of R^in and R^up for the separation constant given by the angular eigenvalue (followed from c = 0, or nearest to Aguess)."""
    if A is None:
        A = angular_eig(s, l, mz, a * w, guess=Aguess)
    lam = A - 2 * a * mz * w + a**2 * w**2
    return RadialC(s, m, a, w, mz, lam).wronskian(theta=theta), A


def qnm(s, l, mz, a, w0, m=1, tol=None, theta=None):
    """Quasinormal frequency close to w0: zero of the Wronskian. Returns (omega, A)."""
    if tol is None:
        tol = mp.mpf(10)**(-mp.mp.dps + 12)
    w0 = mp.mpc(w0)
    last = {}

    def f(w):
        W, A = wronskian(s, l, mz, a, w, m=m, theta=theta)
        last['A'] = A
        return W
    w = mp.findroot(f, (w0, w0 * (1 + mp.mpf('1e-4')), w0 * (1 - mp.mpf('1e-4') * j)), solver='muller', tol=tol, maxsteps=40, verify=False)
    f(w)
    return w, last['A']
