# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup): Klein-Gordon field of mass mu on the Kerr spacetime (m = 1), radial equation for complex frequencies

    Delta^2 R'' + Delta Delta' R' + [K^2 - Delta (lambda + mu^2 r^2)] R = 0,   K = (r^2 + a^2) omega - a m_az .

 - KG(a, mz, w, lam, mu): solution regular on the future horizon (Frobenius series of exponent -i q, then Taylor expansions
   around successive points), solution decaying at infinity (asymptotic series, then Taylor expansions inwards);
 - eigA(l, mz, c2): angular eigenvalue for s = 0 and a complex c^2 = a^2 (omega^2 - mu^2);
 - wronskian(...): analytic function of omega that vanishes iff the two solutions are proportional;
 - bound_state(...): quasi-bound state frequency by the secant method, from the hydrogenic value.
Set mp.mp.dps (30 to 50) before use.
"""
import mpmath as mp
j = mp.mpc(0, 1)

def padd(p, q):
    n = max(len(p), len(q)); return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]
def pmul(p, q):
    out = [mp.mpc(0)] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        for k, qk in enumerate(q):
            out[i + k] += pi * qk
    return out
def pscale(p, c): return [c * x for x in p]
def shift(p, c):
    out = [mp.mpc(0)] * len(p)
    for n, pn in enumerate(p):
        for i in range(n + 1):
            out[i] += pn * mp.binomial(n, i) * c**(n - i)
    return out

class KG:
    def __init__(self, a, mz, w, lam, mu):
        self.a, self.mz, self.w, self.lam, self.mu = mp.mpf(a), mz, mp.mpc(w), mp.mpc(lam), mp.mpf(mu)
        a = self.a
        self.rp, self.rm = 1 + mp.sqrt(1 - a**2), 1 - mp.sqrt(1 - a**2)
        D = [a**2, mp.mpf(-2), mp.mpf(1)]
        dD = [mp.mpf(-2), mp.mpf(2)]
        K = [a**2 * self.w - a * mz, 0, self.w]
        self.p2 = pmul(D, D)
        self.p1 = pmul(D, dD)
        self.p0 = padd(pmul(K, K), pscale(pmul(D, [self.lam, 0, self.mu**2]), -1))
        self.q = (2 * self.rp * self.w - a * mz) / (self.rp - self.rm)
    def frobenius(self, y, NT=120):
        A, B, C = shift(self.p2, self.rp), shift(self.p1, self.rp), shift(self.p0, self.rp)
        al = -j * self.q
        assert abs(A[2] * al * (al - 1) + B[1] * al + C[0]) < mp.mpf(10)**(-mp.mp.dps + 8) * abs(A[2])
        r = [mp.mpc(1)]
        for N in range(1, NT):
            acc = mp.mpc(0)
            for k in range(max(0, N - 4), N):
                d = N - k
                acc += r[k] * ((A[d + 2] if d + 2 < len(A) else 0) * (k + al) * (k + al - 1) + (B[d + 1] if d + 1 < len(B) else 0) * (k + al) + (C[d] if d < len(C) else 0))
            r.append(-acc / (A[2] * (N + al) * (N + al - 1) + B[1] * (N + al) + C[0]))
        R = sum(rn * y**(n + al) for n, rn in enumerate(r))
        dR = sum(rn * (n + al) * y**(n + al - 1) for n, rn in enumerate(r))
        return R, dR
    def taylor(self, r0, R0, dR0, r1, NT=110):
        A, B, C = shift(self.p2, r0), shift(self.p1, r0), shift(self.p0, r0)
        d = [mp.mpc(R0), mp.mpc(dR0)]
        for n in range(NT):
            acc = mp.mpc(0)
            for jj in range(1, 5):
                i = n - jj + 2
                if i >= 0: acc += A[jj] * i * (i - 1) * d[i]
            for jj in range(0, 4):
                i = n - jj + 1
                if i >= 0: acc += B[jj] * i * d[i]
            for jj in range(0, 5):
                i = n - jj
                if i >= 0: acc += C[jj] * d[i]
            d.append(-acc / (A[0] * (n + 2) * (n + 1)))
        h = r1 - r0
        return sum(c * h**n for n, c in enumerate(d)), sum(n * c * h**(n - 1) for n, c in enumerate(d) if n > 0)
    def from_horizon(self, r1, hcap):
        y0 = (self.rp - self.rm) / 2 if self.rp - self.rm < 2 * (r1 - self.rp) else (r1 - self.rp)
        R, dR = self.frobenius(y0)
        r0 = self.rp + y0
        while r0 < r1:
            rn = min(r1, r0 + min((r0 - self.rp) / 2, hcap))
            R, dR = self.taylor(r0, R, dR, rn)
            r0 = rn
        return R, dR
    def at_infinity(self, rr, outgoing=False):
        """Decaying solution e^{-kappa r} r^sigma sum a_n r^{-n}, kappa = sqrt(mu^2 - omega^2), Re kappa > 0.
        With outgoing=True (massless field): kappa = -i omega, i.e. the outgoing solution e^{i omega r} r^{-1 + 2 i m omega} (...),
        whatever the sign of Im omega (it coincides with the decaying solution for Im omega > 0)."""
        kap = mp.sqrt(self.mu**2 - self.w**2)
        if mp.re(kap) < 0: kap = -kap
        if outgoing:
            assert self.mu == 0
            kap = -j * self.w
        Lam = -kap
        p2, p1, p0 = self.p2 + [0], self.p1 + [0, 0], self.p0 + [0]
        g = lambda p, i: p[i] if 0 <= i < len(p) else 0
        c0 = lambda i: g(p2, i) * Lam**2 + g(p1, i) * Lam + g(p0, i)
        c1 = lambda i: 2 * Lam * g(p2, i) + g(p1, i)
        assert abs(c0(4)) < mp.mpf(10)**(-mp.mp.dps + 8)
        sig = -c0(3) / c1(4)
        a_ = [mp.mpc(1)]
        R = dR = mp.mpc(0); last = mp.inf
        for n in range(0, 400):
            if n > 0:
                acc = mp.mpc(0)
                for k in range(max(0, n - 6), n):
                    acc += a_[k] * (c0(k + 3 - n) + (sig - k) * c1(k + 4 - n) + (sig - k) * (sig - k - 1) * g(p2, k + 5 - n))
                a_.append(acc / (n * c1(4)))
            term = a_[n] * rr**(-n)
            if n > 5 and abs(term) > last: break
            last = abs(term)
            R += term
            dR += a_[n] * (Lam + (sig - n) / rr) * rr**(-n)
        pref = mp.exp(Lam * rr + sig * mp.log(rr))
        self.trunc = last
        return pref * R, pref * dR, kap, sig
    def from_infinity(self, r1, rmax, hcap, outgoing=False):
        R, dR, kap, sig = self.at_infinity(rmax, outgoing)
        r0 = rmax
        while r0 > r1:
            rn = max(r1, r0 - min((r0 - self.rp) / 2.5, hcap))
            R, dR = self.taylor(r0, R, dR, rn)
            r0 = rn
        return R, dR

def eigA(l, mz, c2, nb=16):
    """Angular eigenvalue A for s = 0: (sin S')'/sin + (c2 cos^2 - m^2/sin^2 + A) S = 0, branch l at c2 = 0."""
    ls = [abs(mz) + i for i in range(nb)]
    X = mp.zeros(nb, nb)
    for i, l_ in enumerate(ls[:-1]):
        X[i, i + 1] = X[i + 1, i] = mp.sqrt(mp.mpf((l_ + 1)**2 - mz**2) / ((2 * l_ + 1) * (2 * l_ + 3)))
    M = mp.diag([l_ * (l_ + 1) for l_ in ls]) - c2 * (X * X)
    ev = mp.eig(M, left=False, right=False)
    return min(ev, key=lambda e: abs(e - l * (l + 1)))

def wronskian(a, l, mz, mu, w, rmid, rmax, hcap):
    a = mp.mpf(a)
    A = eigA(l, mz, a**2 * (w**2 - mp.mpf(mu)**2))
    lam = A + a**2 * w**2 - 2 * a * mz * w
    eq = KG(a, mz, w, lam, mu)
    R1, dR1 = eq.from_horizon(rmid, hcap)
    R2, dR2 = eq.from_infinity(rmid, rmax, hcap)
    return dR1 / R1 - dR2 / R2, eq          # analytic function of omega, which vanishes iff the two solutions are proportional

def bound_state(a, l, mz, mu, n, w0=None, verbose=False):
    mu = mp.mpf(mu); al = mu
    wH = mu * (1 - al**2 / (2 * n**2))
    kap = mu * al / n
    rmid, rmax, hcap = 2 * n**2 / (mu * al), 80 / kap, 4 / mu
    f = lambda w: wronskian(a, l, mz, mu, w, rmid, rmax, hcap)[0]
    w0 = mp.mpc(wH) if w0 is None else w0
    w1 = w0 * (1 + mp.mpf(10)**(-6)) + j * mu * mp.mpf(10)**(-9)
    f0, f1 = f(w0), f(w1)
    for it in range(40):
        w2 = w1 - f1 * (w1 - w0) / (f1 - f0)
        if verbose: print(it, mp.nstr(w2, 20), mp.nstr(abs(f1), 3), flush=True)
        if abs(w2 - w1) < mp.mpf(10)**(-mp.mp.dps + 12) * abs(w2): return w2
        w0, f0, w1 = w1, f1, w2
        f1 = f(w1)
    raise RuntimeError('no convergence')


def refine(a, l, mz, mu, w0, rmid, rmax, hcap, tol=None):
    """Secant iteration on the matching function, from the guess w0, with prescribed integration parameters."""
    tol = mp.mpf(10)**(-mp.mp.dps + 11) if tol is None else tol
    f = lambda w: wronskian(a, l, mz, mu, w, rmid, rmax, hcap)[0]
    wa, wb = w0, w0 * (1 + mp.mpf(10)**(-6)) + j * mp.mpf(mu) * mp.mpf(10)**(-8)
    fa, fb = f(wa), f(wb)
    for it in range(40):
        wc = wb - fb * (wb - wa) / (fb - fa)
        if abs(wc - wb) < tol * abs(wc): return wc
        wa, fa, wb = wb, fb, wc
        fb = f(wb)
    raise RuntimeError('no convergence')


def sweep(a, l, mz, n, mus, verbose=False):
    """Quasi-bound frequencies of the level (n, l, mz) for an increasing list of values of mu (m = 1).

    The guess is the hydrogenic value mu (1 - mu^2/(2 n^2)) multiplied by a factor continued (linearly) from the previous
    values of mu; the root is accepted only if it lies within a quarter of the hydrogenic spacing between the levels n and
    n + 1 from the guess, which guards against a jump of the iteration to another level."""
    res, rat = [], []
    for mu in mus:
        mu = mp.mpf(mu)
        hyd = mu * (1 - mu**2 / (2 * n**2))
        if not rat: c = mp.mpc(1)
        elif len(rat) == 1: c = rat[-1][1]
        else:
            (m1, c1), (m2, c2) = rat[-2], rat[-1]
            c = c2 + (c2 - c1) * (mu - m2) / (m2 - m1)
        w0 = hyd * c
        kap = mp.sqrt(mu**2 - mp.re(w0)**2)
        if mu < mp.mpf('0.28'): rmid, rmax, hcap = 2 * n**2 / mu**2, 80 / kap, 4 / mu
        else: rmid, rmax, hcap = mp.mpf(12), 60 / kap, mp.mpf(3)
        wq = refine(a, l, mz, mu, w0, rmid, rmax, hcap)
        spacing = mu**3 / 2 * (mp.mpf(1) / n**2 - mp.mpf(1) / (n + 1)**2)
        if abs(mp.re(wq - w0)) > spacing / 4: raise RuntimeError('jump to another level at mu = %s' % mp.nstr(mu, 5))
        res.append((mu, wq)); rat.append((mu, wq / hyd))
        if verbose: print('   ', a, mp.nstr(mu, 5), mp.nstr(mp.re(wq), 12), mp.nstr(mp.im(wq), 6), flush=True)
    return res


def eigA_vec(l, mz, c2, nb=16):
    """Angular eigenvalue A (as eigA) and mean value <cos^2(theta)> with the weight |S|^2, from the eigenvector."""
    ls = [abs(mz) + i for i in range(nb)]
    X = mp.zeros(nb, nb)
    for i, l_ in enumerate(ls[:-1]):
        X[i, i + 1] = X[i + 1, i] = mp.sqrt(mp.mpf((l_ + 1)**2 - mz**2) / ((2 * l_ + 1) * (2 * l_ + 3)))
    X2 = X * X
    M = mp.diag([l_ * (l_ + 1) for l_ in ls]) - c2 * X2
    ev, ER = mp.eig(M, left=False, right=True)
    k = min(range(nb), key=lambda i: abs(ev[i] - l * (l + 1)))
    c = ER[:, k]
    nrm = sum(abs(c[i])**2 for i in range(nb))
    cos2 = sum(mp.conj(c[i]) * X2[i, k2] * c[k2] for i in range(nb) for k2 in range(nb)) / nrm
    assert abs(mp.im(cos2)) < mp.mpf(10)**(-mp.mp.dps + 10) and abs(c[nb - 1])**2 / nrm < mp.mpf(10)**(-mp.mp.dps + 5)
    return ev[k], mp.re(cos2)


def profile(eq, r1, r2, hmax, hcap=1, ng=16):
    """Solution regular on the horizon on [r1, r2]: list of (r, weight, R, R') at Gauss-Legendre nodes of successive
    intervals (for quadratures), and the values (R, R') at r1 and r2."""
    xs, ws = zip(*[(mp.mpf(x), mp.mpf(w)) for x, w in zip(*__import__('numpy').polynomial.legendre.leggauss(ng))])
    r1, r2 = +mp.mpf(r1), +mp.mpf(r2)          # rounded to the working precision (a root returned by findroot may carry extra bits)
    R, dR = eq.from_horizon(r1, hcap)
    first = (R, dR)
    out, r0 = [], r1
    while r0 < r2:
        rn = min(r2, r0 + min((r0 - eq.rp) / 2, hmax))          # steps within half the distance to the horizon
        for x, w in zip(xs, ws):
            rr = (r0 + rn) / 2 + (rn - r0) / 2 * x
            Rg, dRg = eq.taylor(r0, R, dR, rr)
            out.append((rr, w * (rn - r0) / 2, Rg, dRg))
        R, dR = eq.taylor(r0, R, dR, rn)
        r0 = rn
    return out, first, (R, dR)
