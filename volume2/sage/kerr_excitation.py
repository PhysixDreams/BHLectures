#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Excitation and content of a ringdown": excitation factors of the quasinormal modes of
the Kerr black hole (module used by rin_check5.py).

Conventions (those of the text; units m = 1 by default):
  * R^in  = Delta^{-s} e^{-i k r_*} (1 + o(1)) at the horizon,   R^up = e^{i omega r_*} r^{-2s-1} (1 + O(1/r)) at infinity;
  * Wronskian  W(omega) = Delta^{s+1} (R^in dR^up/dr - R^up dR^in/dr), with lambda = A(a omega) - 2 a m omega + a^2 omega^2;
  * at a quasinormal frequency omega_n:  R^in = B^ref R^up,  and the excitation factor is
        B_n = i B^ref / (dW/d omega)(omega_n)  [= B^ref / (2 omega dB^inc/d omega)];
  * angular functions: S = sum_k b_k S^0_{lmin + k}, where S^0_l is the real normalized c = 0 eigenfunction
    (S^0_l e^{i m phi} = sqrt(2 pi) _sY_{l m}), with the bilinear normalization  sum_k b_k^2 = int S^2 dx = 1.

Three independent evaluations of dW/d omega at a quasinormal frequency are provided:
  (i)   dW_cauchy: Cauchy's formula on a small circle of the complex omega-plane (R^in and R^up computed from their
        definitions by kerr_qnm.RadialC);
  (ii)  dW_norm: the regularized integral  f Delta^s [d Pi/d omega - d lambda/d omega] R^in R^up dr  of the text
        (finite part at the horizon, complex half-line at infinity);
  (iii) (for the tests) the same with the finite part replaced by a loop integral around r_+ or, when it converges,
        by the ordinary integral.
"""
import numpy as np
import mpmath as mp
from scipy.special import roots_jacobi, eval_jacobi
import kerr_qnm as kq

j = mp.mpc(0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# angular part
def sign_table(s, mz, nb):
    """Signs eps_k such that eps_k * (k-th normalized Jacobi function of kerr_qnm.galerkin_matrix) = S^0_{lmin+k},
    the theta-dependent part of sqrt(2 pi) _sY_{l m} given by the closed-form expression (Goldberg et al.) of Appendix A."""
    from math import factorial, comb
    lmin = max(abs(mz), abs(s))
    al, be = abs(mz + s), abs(mz - s)
    th = 0.7                                     # generic angle
    x = np.cos(th)
    out = []
    for k_ in range(nb):
        l = lmin + k_
        tot = 0.0
        for r in range(max(0, mz - s), min(l - s, l + mz) + 1):
            tot += comb(l - s, r) * comb(l + s, r + s - mz) * (-1)**(l - r - s) * (1 / np.tan(th / 2))**(2 * r + s - mz)
        y = (-1)**mz * np.sqrt(factorial(l + mz) * factorial(l - mz) * (2 * l + 1) / (4 * np.pi * factorial(l + s) * factorial(l - s))) \
            * np.sin(th / 2)**(2 * l) * tot
        jac = (1 - x)**(al / 2) * (1 + x)**(be / 2) * eval_jacobi(k_, al, be, x)
        out.append(np.sign(y * jac))
    return np.array(out)


_SGN = {}


def angular_vector(s, mz, c, A, nb=40):
    """Coefficients b_k of the eigenfunction S = sum_k b_k S^0_{lmin+k} whose eigenvalue is nearest to A (complex c),
    with b.b = 1 (bilinear) and the sign fixed by Re(b_K) > 0, K being the index of the largest |b_k|. Returns (b, eigenvalue)."""
    key = (s, mz, nb)
    if key not in kq._GAL:
        kq._GAL[key] = kq.galerkin_matrix(s, mz, nb)
    if key not in _SGN:
        _SGN[key] = sign_table(s, mz, min(nb, 14))
    A0, X1, X2 = kq._GAL[key]
    c = complex(c)
    ev, V = np.linalg.eig(np.diag(A0).astype(complex) - c**2 * X2 + 2 * c * s * X1)
    i_ = np.argmin(abs(ev - complex(A)))
    b = V[:, i_]
    b = b / np.sqrt(np.sum(b * b))
    K = np.argmax(abs(b))
    sg = np.ones(nb)
    sg[:len(_SGN[key])] = _SGN[key]              # beyond 14 terms the coefficients are negligible in all our uses
    b = b * sg
    if b[K].real < 0:
        b = -b
    return b, ev[i_]


def dA_dc(s, mz, c, A, nb=40):
    """dA/dc = - int (2 c x^2 - 2 s x) S^2 dx / int S^2 dx  (bilinear Hellmann-Feynman formula of Lemma 'angular eigenvalues near c = 0')."""
    key = (s, mz, nb)
    b, _ = angular_vector(s, mz, c, A, nb)
    sg = np.ones(nb)
    sg[:len(_SGN[key])] = _SGN[key]
    b = b * sg                                   # back to the Jacobi basis, in which X1 and X2 are expressed
    A0, X1, X2 = kq._GAL[key]
    c = complex(c)
    return -(2 * c * (b @ X2 @ b) - 2 * s * (b @ X1 @ b)) / (b @ b)


def angular_values(s, mz, b, x):
    """Values of S = sum_k b_k S^0_{lmin+k} at the points x (array) of (-1, 1)."""
    nb = len(b)
    al, be = abs(mz + s), abs(mz - s)
    xg, wg = roots_jacobi(nb + 8, al, be)
    key = (s, mz, nb)
    sg = np.ones(nb)
    sg[:len(_SGN[key])] = _SGN[key]
    x = np.asarray(x, dtype=float)
    S = np.zeros(x.shape, dtype=complex)
    for k_ in range(nb):
        nrm = np.sqrt(np.sum(wg * eval_jacobi(k_, al, be, xg)**2))
        S += b[k_] * sg[k_] * (1 - x)**(al / 2) * (1 + x)**(be / 2) * eval_jacobi(k_, al, be, x) / nrm
    return S


# ---------------------------------------------------------------------------------------------------------------------
# radial part
def frob_coeffs(eq, alpha, nt=160):
    """Coefficients f_n of the Frobenius solution (r - r_+)^alpha sum_n f_n (r - r_+)^n, f_0 = 1 (same recurrence as teu_radial.Radial.frobenius)."""
    p2, p1, p0 = eq.polys(eq.rp)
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
    return f


def gauss_panels(lo, hi, npan, ng=10):
    """Nodes and weights of a composite Gauss-Legendre rule on [lo, hi] (mpmath numbers, increasing order)."""
    xg, wg = np.polynomial.legendre.leggauss(ng)
    xs, ws = [], []
    h = (hi - lo) / npan
    for p in range(npan):
        for xx, ww in zip(xg, wg):
            xs.append(lo + h * (p + (mp.mpf(float(xx)) + 1) / 2))
            ws.append(h * mp.mpf(float(ww)) / 2)
    return xs, ws


class Mode:
    """A quasinormal pair (omega, A) of the Kerr black hole for (s, l, mz), with its radial and angular functions."""

    def __init__(self, s, l, mz, a, w, A, m=1, nb=40):
        self.s, self.l, self.mz, self.a, self.m = s, l, mz, mp.mpf(a), mp.mpf(m)
        self.w, self.A = mp.mpc(w), mp.mpc(A)
        self.lam = self.A - 2 * self.a * mz * self.w + self.a**2 * self.w**2
        self.eq = kq.RadialC(s, m, self.a, self.w, mz, self.lam)
        self.nb = nb
        self.b, _ = angular_vector(s, mz, complex(self.a * self.w), complex(self.A), nb)
        self.rc = self.eq.rp + 2 * self.m
        (Ri, dRi), (Ru, dRu) = self.eq.in_at(self.rc), self.eq.up_at(self.rc)
        self.Bref = Ri / Ru
        self.W = self.eq.Delta(self.rc)**(s + 1) * (Ri * dRu - Ru * dRi)           # ~ 0
        self.defect = abs(dRi / Ri - dRu / Ru) / abs(dRu / Ru)
        self.Rc = (Ri, dRi, Ru, dRu)

    # -- derivative of the separation constant and of the potential
    def dlam(self):
        return self.a * mp.mpc(dA_dc(self.s, self.mz, complex(self.a * self.w), complex(self.A), self.nb)) \
            - 2 * self.a * self.mz + 2 * self.a**2 * self.w

    def dPi(self, r):
        """Delta * (d Pi / d omega) at fixed lambda, Pi being the potential of the radial equation: returns (numerator N, 4 i s r)."""
        s, a, m = self.s, self.a, self.m
        K = (r**2 + a**2) * self.w - a * self.mz
        N = 2 * K * (r**2 + a**2) - 2 * j * s * (r - m) * (r**2 + a**2)
        return N, 4 * j * s * r

    def weight(self, r, dl):
        """Delta^s (d Pi/d omega - d lambda/d omega) at the (complex) point r."""
        N, Q = self.dPi(r)
        D = self.eq.Delta(r)
        return D**self.s * (N / D + Q - dl)

    # -- (i) Cauchy's formula
    def dW_cauchy(self, rho=0.02, N=8):
        tot = mp.mpc(0)
        for k_ in range(N):
            e = mp.exp(2 * mp.pi * j * k_ / N)
            Wk, _ = kq.wronskian(self.s, self.l, self.mz, self.a, self.w + rho * e, m=self.m, Aguess=self.A)
            tot += Wk / e
        return tot / (N * rho)

    # -- (ii) regularized integral
    def horizon_F(self, dl, nt=160):
        """Function F analytic in |z| < r_+ - r_-, such that Delta^s (dPi/domega - dlam) R^in R^up = z^beta F(z), z = r - r_+,
        beta = -s - 1 - 2 i q, at the quasinormal frequency (R^up = R^in / B^ref)."""
        eq, s = self.eq, self.s
        alpha = -s - j * eq.q
        f = frob_coeffs(eq, alpha, nt)
        n_in = eq.eps**(-s) * (2 * eq.m)**(j * eq.q) * mp.exp(-j * eq.k * (eq.rp - 2 * eq.m * eq.rm / eq.eps * mp.log(eq.eps / (2 * eq.m))))

        def F(z):
            r = eq.rp + z
            h1 = mp.polyval(f[::-1], z)
            N, Q = self.dPi(r)
            return (z + eq.eps)**(s - 1) * (N + (Q - dl) * z * (z + eq.eps)) * n_in**2 * h1**2 / self.Bref
        return F, -s - 1 - 2 * j * eq.q

    def horizon_part(self, dl, rho=None, method='series', N=64):
        """Finite part of the integral from r_+ to r_+ + rho of Delta^s (dPi/domega - dlam) R^in R^up."""
        eq = self.eq
        if rho is None:
            rho = eq.eps / 4
        F, beta = self.horizon_F(dl)
        if method == 'series':                   # Taylor coefficients of F by a discrete Fourier transform on |z| = rho
            vals = [F(rho * mp.exp(2 * mp.pi * j * k_ / N)) for k_ in range(N)]
            tot = mp.mpc(0)
            for n in range(N // 2):
                Fn = sum(v * mp.exp(-2 * mp.pi * j * k_ * n / N) for k_, v in enumerate(vals)) / N      # F_n rho^n
                tot += Fn / (beta + n + 1)
            return rho**(beta + 1) * tot
        if method == 'loop':                     # (e^{2 pi i beta} - 1)^{-1} times the integral over the circle, from arg z = 0 to 2 pi
            ths, wts = gauss_panels(mp.mpf(0), 2 * mp.pi, 8, 12)
            tot = mp.mpc(0)
            for th, wt in zip(ths, wts):
                z = rho * mp.exp(j * th)
                tot += wt * rho**beta * mp.exp(j * beta * th) * F(z) * j * z
            return tot / (mp.exp(2 * mp.pi * j * beta) - 1)
        if method == 'direct':                   # ordinary integral (converges iff Re beta > -1)
            assert mp.re(beta) > -1
            return mp.quad(lambda z: z**beta * F(z), [0, rho / 4, rho / 2, rho])
        raise ValueError(method)

    def middle_part(self, dl, rho=None, npan=10):
        """Integral from r_+ + rho to rc along the real axis; R^in continued from the Frobenius series."""
        eq, s = self.eq, self.s
        if rho is None:
            rho = eq.eps / 4
        r0 = eq.rp + rho
        Ri, dRi = eq.in_at(r0)
        xs, ws = gauss_panels(r0, self.rc, npan)
        tot = mp.mpc(0)
        rr = r0
        for x, wt in zip(xs, ws):
            Ri, dRi = eq.path(rr, Ri, dRi, x)
            rr = x
            tot += wt * self.weight(x, dl) * Ri**2 / self.Bref
        return tot

    def outer_part(self, dl, theta=None, npan=None):
        """Integral from rc to infinity along the half-line rc + sigma e^{i theta}; R^up continued inwards from its asymptotic series."""
        eq = self.eq
        if theta is None:
            lo, hi = eq.admissible()
            theta = (lo + hi) / 2
        e = mp.exp(j * theta)
        dec = mp.im(eq.w * e)
        assert dec > 0
        far = max(mp.mpf(60), 45 / dec)
        if npan is None:
            npan = int(mp.ceil(far * max(abs(eq.w), 1) / 3))
        xs, ws = gauss_panels(mp.mpf(0), far, npan)
        rr = self.rc + far * e
        Ru, dRu = eq.infinity_series(+1, rr)
        tot = mp.mpc(0)
        for sg, wt in zip(xs[::-1], ws[::-1]):
            x = self.rc + sg * e
            Ru, dRu = eq.path(rr, Ru, dRu, x)
            rr = x
            tot += wt * e * self.weight(x, dl) * self.Bref * Ru**2
        return tot

    def dW_norm(self, method='series', theta=None):
        dl = self.dlam()
        return self.horizon_part(dl, method=method) + self.middle_part(dl) + self.outer_part(dl, theta=theta)

    # -- excitation factors
    def B(self, dW=None):
        """Excitation factor B_n = i B^ref / (dW/domega) (Teukolsky normalization; dimension m^{2s})."""
        if dW is None:
            dW = self.dW_cauchy()
        return j * self.Bref / dW

    def c0(self):
        """Constant c_0 of the Sasaki-Nakamura transformation (s = -2)."""
        lam, a, w, m = self.lam, self.a, self.w, self.m
        return lam * (lam + 2) - 12 * a * w * (a * w - self.mz) - 12 * j * m * w

    def B_SN(self, dW=None):
        """Excitation factor in the Sasaki-Nakamura normalization, B^SN = c_0 B / (16 omega^4) (s = -2)."""
        assert self.s == -2
        return self.c0() * self.B(dW) / (16 * self.w**4)

    # -- mode function on the real axis, normalized as R^up
    def R_up_real(self, rs):
        """Values of R^up_n = R^in / B^ref at the increasing real points rs (> r_+ + eps/4)."""
        eq = self.eq
        r0 = eq.rp + eq.eps / 4
        Ri, dRi = eq.in_at(r0)
        out = []
        rr = r0
        for x in rs:
            Ri, dRi = eq.path(rr, Ri, dRi, mp.mpf(x))
            rr = mp.mpf(x)
            out.append(Ri / self.Bref)
        return out


def mirror(mode):
    """The mirror mode: quasinormal pair (-conj(omega), conj(A)) for (s, -mz)."""
    return Mode(mode.s, mode.l, -mode.mz, mode.a, -mp.conj(mode.w), mp.conj(mode.A), m=mode.m, nb=mode.nb)


def bilinear_modes(M1, M2, theta=None):
    """Regularized bilinear product  << Psi_1 , Psi_2 >> = reg int int Delta^s [(w1 + w2) A + i B] psi_1 psi_2 sin(theta) dtheta dr
    of two quasinormal modes psi_i = R^up_i S_i with the same (s, mz, a), A and B being the coefficients of d_t^2 and d_t in
    the Teukolsky operator. For M1 = M2 it is the norm << psi_n , psi_n >> = (dW/domega) / B^ref of the text."""
    s, mz, a, m = M1.s, M1.mz, M1.a, M1.m
    assert (M2.s, M2.mz) == (s, mz) and M2.a == a
    key = (s, mz, M1.nb)
    A0, X1, X2 = kq._GAL[key]
    sg = np.ones(M1.nb)
    sg[:len(_SGN[key])] = _SGN[key]
    b1, b2 = M1.b * sg, M2.b * sg                 # Jacobi basis, in which X1 and X2 are expressed
    p0, p1, p2 = mp.mpc(complex(b1 @ b2)), mp.mpc(complex(b1 @ X1 @ b2)), mp.mpc(complex(b1 @ X2 @ b2))
    ws = M1.w + M2.w

    def gD(r):
        """Delta times the angular integral of [(w1 + w2) A + i B] S_1 S_2."""
        D = r**2 - 2 * m * r + a**2
        return ws * ((r**2 + a**2)**2 * p0 - a**2 * D * (p0 - p2)) \
            + j * ((4 * j * mz * m * a * r - 2 * s * (m * (r**2 - a**2) - r * D)) * p0 + 2 * j * s * a * D * p1)
    eq1, eq2 = M1.eq, M2.eq
    eps, rp = eq1.eps, eq1.rp
    # horizon: finite part by the series
    f1, f2 = frob_coeffs(eq1, -s - j * eq1.q), frob_coeffs(eq2, -s - j * eq2.q)
    nin = lambda eq: eq.eps**(-s) * (2 * eq.m)**(j * eq.q) * mp.exp(-j * eq.k * (eq.rp - 2 * eq.m * eq.rm / eq.eps * mp.log(eq.eps / (2 * eq.m))))
    pref = nin(eq1) * nin(eq2) / (M1.Bref * M2.Bref)
    beta = -s - 1 - j * (eq1.q + eq2.q)
    rho, N = eps / 4, 64

    def F(z):
        return (z + eps)**(s - 1) * gD(rp + z) * pref * mp.polyval(f1[::-1], z) * mp.polyval(f2[::-1], z)
    vals = [F(rho * mp.exp(2 * mp.pi * j * k_ / N)) for k_ in range(N)]
    hor = mp.mpc(0)
    for n in range(N // 2):
        hor += sum(v * mp.exp(-2 * mp.pi * j * k_ * n / N) for k_, v in enumerate(vals)) / N / (beta + n + 1)
    hor *= rho**(beta + 1)
    # middle: real axis from r_+ + rho to rc
    rc = M1.rc
    r0 = rp + rho
    Ra, dRa = eq1.in_at(r0)
    Rb, dRb = eq2.in_at(r0)
    xs, wts = gauss_panels(r0, rc, 10)
    mid = mp.mpc(0)
    rr = r0
    for x, wt in zip(xs, wts):
        Ra, dRa = eq1.path(rr, Ra, dRa, x)
        Rb, dRb = eq2.path(rr, Rb, dRb, x)
        rr = x
        D = x**2 - 2 * m * x + a**2
        mid += wt * D**(s - 1) * gD(x) * Ra * Rb / (M1.Bref * M2.Bref)
    # outer: common half-line
    if theta is None:
        lo = max(eq1.admissible()[0], eq2.admissible()[0])
        hi = min(eq1.admissible()[1], eq2.admissible()[1])
        assert lo < hi, "no common direction (frequencies with real parts of opposite signs)"
        theta = (lo + hi) / 2
    e = mp.exp(j * theta)
    dec = mp.im(ws * e) / 2
    assert dec > 0 and mp.im(eq1.w * e) > 0 and mp.im(eq2.w * e) > 0
    far = max(mp.mpf(60), 45 / dec)
    xs, wts = gauss_panels(mp.mpf(0), far, int(mp.ceil(far * max(abs(ws) / 2, 1) / 3)))
    rr = rc + far * e
    Ra, dRa = eq1.infinity_series(+1, rr)
    Rb, dRb = eq2.infinity_series(+1, rr)
    out = mp.mpc(0)
    for sgm, wt in zip(xs[::-1], wts[::-1]):
        x = rc + sgm * e
        Ra, dRa = eq1.path(rr, Ra, dRa, x)
        Rb, dRb = eq2.path(rr, Rb, dRb, x)
        rr = x
        D = x**2 - 2 * m * x + a**2
        out += wt * e * D**(s - 1) * gD(x) * Ra * Rb
    return hor + mid + out
