#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin): quasinormal modes of the Kerr black hole, computed from their definition and by Leaver's method
(module used by rin_check.py and rin_check2.py).

 * angular eigenvalues for complex c = a omega: Galerkin matrix on Jacobi polynomials (double precision, complex symmetric)
   and Leaver's continued fraction of Property "Leaver's series for the angular equation" of Chap. 7 (mpmath);
 * radial Teukolsky equation for complex omega and lambda (class RadialC, built on teu_radial.Radial):
     - R^in : Frobenius series at the horizon (exponent -s - i q), continued along the real axis;
     - R^up : asymptotic series at a far point of a half-line  r_c + sigma e^{i theta}  along which e^{i omega r} decays,
              continued inwards along this half-line by Taylor expansions (the equation has polynomial coefficients);
 * quasinormal frequencies: zeros of the Wronskian  Delta^{s+1} (R^in dR^up/dr - R^up dR^in/dr), the separation constant
   being  lambda = A - 2 a m omega + a^2 omega^2  with A the angular eigenvalue followed by continuity.

 * Leaver's method (Sec. "Leaver's method for the Kerr black hole"): radial three-term recurrence, continued fraction with
   an adaptive truncation index, root finding in double precision and with mpmath, continuation in a.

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


def angular_eig(s, l, mz, c, guess=None, refine=True, nb=40):
    """Eigenvalue _sA_{l m}(c) for complex c: nearest Galerkin eigenvalue to `guess` (default: followed from c = 0 by continuity),
    refined with the continued fraction."""
    lmin = max(abs(mz), abs(s))
    if guess is None:
        guess = complex((l - s) * (l + s + 1))
        cc = complex(c)
        nstep = max(1, int(abs(cc) / 0.05))
        for i_ in range(1, nstep + 1):
            ev = angular_spectrum(s, mz, cc * i_ / nstep, nb)
            guess = ev[np.argmin(abs(ev - guess))]
    else:
        ev = angular_spectrum(s, mz, c, nb)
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


# ---------------------------------------------------------------------------------------------------------------------
# Leaver's method (Sec. "Leaver's method for the Kerr black hole" of Chap. 9)
def leaver_coefficients(s, mz, a, w, lam, m=1):
    """Functions n -> alpha_n, beta_n, gamma_n of the three-term recurrence obeyed by the coefficients d_n of
        R = e^{i w r} (r - r_-)^{-s-1+2imw+iq} (r - r_+)^{-s-iq} sum_n d_n [(r - r_+)/(r - r_-)]^n ,
    and the constants (c1^2, c2) of the asymptotic ratio d_{n+1}/d_n = 1 -+ c1/sqrt(n) + c2/n.
    Works with mpmath numbers or with Python floats/complex."""
    mpm = isinstance(w, (mp.mpc, mp.mpf)) or isinstance(a, (mp.mpf, mp.mpc))
    sq = mp.sqrt if mpm else (lambda z: complex(z)**0.5)
    b_ = 2 * sq(m * m - a * a)                      # r_+ - r_-  (complex if a is complex: used for the exceptional points)
    if (mp.im(b_) if mpm else b_.imag) == 0:
        b_ = mp.re(b_) if mpm else b_.real
    rp = m + b_ / 2
    q = (2 * m * rp * w - a * mz) / b_
    iq2, iwr2 = 2j * q, 2j * w * rp
    c0 = -lam - s - 1 + iq2 + iwr2 + 8 * w * rp * q
    al = lambda n: (n + 1) * (n + 1 - s - iq2)
    be = lambda n: -2 * n * n - 2 * n + (2 * n + 1) * (iq2 + iwr2) + c0 - iq2 - iwr2
    ga = lambda n: (n - 4j * m * w) * (n + s - iq2)
    c1sq = -2j * w * b_
    c2 = s - 0.75 - iwr2
    return al, be, ga, c1sq, c2


def leaver_depth(c1re, digits, depth, depth_max=4000000):
    """Truncation index N of the radial continued fraction. The error made at the index N by replacing the ratio of the
    minimal solution by its asymptotic value is damped by the backward recurrence as exp(-4 Re(c1) sqrt(N)); N is taken
    such that this factor is below 10^(-digits) e^(-7), and at least `depth`."""
    need = (2.302585093 * digits + 7) / (4 * max(float(c1re), 1e-12))
    return int(min(max(depth, need * need + 1), depth_max))


def leaver_radial(s, mz, a, w, lam, ninv=0, depth=2000, m=1, adaptive=True):
    """Leaver's continued-fraction function with inversion number ninv; it vanishes iff (d_n) is the minimal solution.
    The tail is started at n = N with the asymptotic ratio of the minimal solution; N = depth if adaptive is False,
    otherwise N = leaver_depth(...) >= depth (N must be large when Re(c1) is small, i.e. for frequencies close to the
    negative imaginary axis or for a close to m)."""
    al, be, ga, c1sq, c2 = leaver_coefficients(s, mz, a, w, lam, m)
    mpm = isinstance(w, (mp.mpc, mp.mpf))
    c1 = mp.sqrt(c1sq) if mpm else complex(c1sq)**0.5
    if (mp.re(c1) if mpm else c1.real) < 0:
        c1 = -c1
    N = leaver_depth(mp.re(c1) if mpm else c1.real, mp.mp.dps if mpm else 16, depth) if adaptive else depth
    Rb = 1 - c1 / (mp.sqrt(N) if mpm else N**0.5) + c2 / N           # d_{N+1}/d_N for the minimal solution
    for n in range(N - 1, ninv - 1, -1):
        Rb = -ga(n + 1) / (be(n + 1) + al(n + 1) * Rb)               # d_{n+1}/d_n
    Rf = -be(0) / al(0)
    for n in range(1, ninv + 1):
        Rf = -(be(n) + ga(n) / Rf) / al(n)
    return Rf - Rb


def leaver_qnm(s, l, mz, a, w0, n=0, A0=None, depth=2000, m=1, tol=1e-13, maxit=60, adaptive=True):
    """Quasinormal pair (omega, A) by Leaver's method in double precision: zero of the radial continued fraction (inversion n),
    the angular eigenvalue being the Galerkin eigenvalue nearest to A0 (default: followed from c = 0)."""
    a = float(complex(a).real) if complex(a).imag == 0 else complex(a)
    st = {'A': complex(A0) if A0 is not None else None}
    nb = max(40, l - max(abs(mz), abs(s)) + 25)         # size of the Galerkin basis of the angular problem

    def f(w):
        if st['A'] is None:
            st['A'] = complex(angular_eig(s, l, mz, a * w, refine=False, nb=nb))
        ev = angular_spectrum(s, mz, a * w, nb)
        A = ev[np.argmin(abs(ev - st['A']))]
        st['A'] = A
        return leaver_radial(s, mz, a, w, A - 2 * a * mz * w + (a * w)**2, ninv=n, depth=depth, m=m, adaptive=adaptive)
    w1 = complex(w0)
    w2 = w1 * (1 + 1e-6) + 1e-7j
    f1, f2 = f(w1), f(w2)
    for _ in range(maxit):
        if f2 == f1:
            break
        w3 = w2 - f2 * (w2 - w1) / (f2 - f1)
        w1, f1, w2, f2 = w2, f2, w3, f(w3)
        if abs(w2 - w1) < tol * (1 + abs(w2)):
            break
    else:
        raise RuntimeError("leaver_qnm: no convergence")
    return w2, st['A']


def leaver_qnm_mp(s, l, mz, a, w0, n=0, depth=3000, m=1):
    """Same as leaver_qnm with mpmath arithmetic (angular eigenvalue refined by the angular continued fraction)."""
    st = {}

    def f(w):
        A = angular_eig(s, l, mz, a * w, guess=st.get('A'))
        st['A'] = A
        return leaver_radial(s, mz, a, w, A - 2 * a * mz * w + (a * w)**2, ninv=n, depth=depth, m=m)
    w0 = mp.mpc(w0)
    w = mp.findroot(f, (w0, w0 * (1 + mp.mpf('1e-5')), w0 * (1 - mp.mpf('1e-5') * j)), solver='muller', tol=mp.mpf(10)**(-mp.mp.dps + 10), maxsteps=50, verify=False)
    f(w)
    return w, st['A']


def leaver_track(s, l, mz, n, w0, a_end=0.9999, da0=0.01, tol=2e-4, da_min=1e-10, targets=(), depth=2000, m=1, tol_kappa=0.05):
    """Continuation of a quasinormal frequency from a = 0 (where it is w0) to a_end, by steps da adapted so that the
    frequency found differs from the quadratic extrapolation of the three previous ones by less than min(tol, tol_kappa kappa),
    kappa being the surface gravity (this prevents jumps to a neighbouring overtone: near the extremal limit, the frequencies
    of the overtones are separated by kappa). The values of `targets` are included in the grid. Returns the list of (a, omega, A)."""
    w, A = leaver_qnm(s, l, mz, 0.0, w0, n=n, depth=depth, m=m)
    pts = [(0.0, w, A)]
    a, da = 0.0, da0
    tg = sorted(t for t in targets if 0 < t <= a_end)
    while a < a_end - 1e-13:
        nxt = min([t for t in tg if t > a + 1e-13] + [a_end])
        an = min(a + da, nxt)
        if len(pts) >= 3:
            (a0_, w0_, _), (a1_, w1_, _), (a2_, w2_, _) = pts[-3:]
            g = (w0_ * (an - a1_) * (an - a2_) / ((a0_ - a1_) * (a0_ - a2_)) + w1_ * (an - a0_) * (an - a2_) / ((a1_ - a0_) * (a1_ - a2_))
                 + w2_ * (an - a0_) * (an - a1_) / ((a2_ - a0_) * (a2_ - a1_)))
        elif len(pts) == 2:
            g = pts[-1][1] + (pts[-1][1] - pts[-2][1]) * (an - pts[-1][0]) / (pts[-1][0] - pts[-2][0])
        else:
            g = w
        bb = (m * m - an * an)**0.5
        tl = min(tol, tol_kappa * bb / (2 * m * (m + bb)))
        try:
            wn, An = leaver_qnm(s, l, mz, an, g, n=n, A0=A, depth=depth, m=m)
            ok = abs(wn - g) < tl or len(pts) < 3
        except RuntimeError:
            ok = False
        if not ok:
            da /= 2
            if da < da_min:
                raise RuntimeError("leaver_track: step too small at a = %g" % a)
            continue
        a, w, A = an, wn, An
        pts.append((a, w, A))
        if abs(wn - g) < tl / 8 and len(pts) > 3:
            da = min(2 * da, da0)
    return pts
