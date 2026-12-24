"""
Quasinormal modes of a massless scalar field on Reissner-Nordstrom-de Sitter
black holes (including Schwarzschild-de Sitter), by two independent methods:
Chebyshev collocation (double precision; first part of the file) and matching
of two Frobenius series (mpmath, arbitrary precision; second part).

Metric: ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2,
        f = 1 - 2 M/r + Q^2/r^2 - Lambda r^2/3
          = (Lambda/3) (r - r_n)(r - r_-)(r - r_+)(r_c - r)/r^2,
with r_n < 0 <= r_- < r_+ < r_c  (r_- = 0 iff Q = 0, r_n = -(r_- + r_+ + r_c)).

A mode  Phi = e^{-i omega t} R(r) Y_lm  obeys
        (r^2 f R')' + (omega^2 r^2/f - l(l+1)) R = 0        (r_+ < r < r_c).
Let h(r) be defined by h' = H/f, H(r) = (2 r - r_+ - r_c)/(r_c - r_+), so that
tau = t - h(r) is regular on the future event horizon (H = -1) and on the
future cosmological horizon (H = +1).  With R = e^{i omega h} psi,
        (r^2 f psi')' + i omega [2 r^2 H psi' + (r^2 H)' psi]
              + omega^2 r^2 (1 - H^2)/f psi - l(l+1) psi = 0 ,           (*)
where (1 - H^2)/f = 12 r^2 / [Lambda (r_c - r_+)^2 (r - r_-)(r - r_n)] is smooth
on [r_+, r_c].  omega is a quasinormal frequency iff (*) has a non-zero solution
psi that is smooth on the closed interval [r_+, r_c].  (*) is discretized on the
Chebyshev-Gauss-Lobatto points, which gives a quadratic eigenvalue problem.

Used by rin_check8.py (Volume 2, Chapter 9, Sec. "Beyond the Kerr spectrum").
"""
import numpy as np
import scipy.linalg as sla


def horizons(M, Q, Lam):
    """Roots (r_n, r_-, r_+, r_c) of r^2 f; r_- = 0 if Q = 0."""
    # -r^2 f * 3/Lam = r^4 - (3/Lam) r^2 + (6 M/Lam) r - 3 Q^2/Lam
    co = [1.0, 0.0, -3.0 / Lam, 6.0 * M / Lam, -3.0 * Q * Q / Lam]
    if Q == 0:
        rts = np.roots(co[:-1])
        if np.max(np.abs(rts.imag)) > 1e-9 * np.max(np.abs(rts)):
            raise ValueError("no black hole: complex roots")
        rts = np.sort(rts.real)
        return rts[0], 0.0, rts[1], rts[2]
    rts = np.roots(co)
    if np.max(np.abs(rts.imag)) > 1e-7 * np.max(np.abs(rts)):
        raise ValueError("no black hole: complex roots")
    rts = np.sort(rts.real)
    return tuple(rts)


def polish_roots(M, Q, Lam, roots, it=4):
    """Newton polishing of the roots of r^2 f (useful near extremality)."""
    out = []
    for r in roots:
        if r == 0.0:
            out.append(0.0)
            continue
        for _ in range(it):
            p = Lam / 3 * r**4 - r * r + 2 * M * r - Q * Q
            dp = 4 * Lam / 3 * r**3 - 2 * r + 2 * M
            if dp == 0:
                break
            r = r - p / dp
        out.append(r)
    return tuple(out)


def f_of(M, Q, Lam, r):
    return 1 - 2 * M / r + Q * Q / (r * r) - Lam * r * r / 3


def df_of(M, Q, Lam, r):
    return 2 * M / r**2 - 2 * Q * Q / r**3 - 2 * Lam * r / 3


def surface_gravities(M, Q, Lam):
    """(kappa_-, kappa_+, kappa_c) = |f'|/2 at the three horizons (kappa_- = nan if Q = 0)."""
    rn, rm, rp, rc = horizons(M, Q, Lam)
    km = abs(df_of(M, Q, Lam, rm)) / 2 if rm > 0 else float("nan")
    return km, abs(df_of(M, Q, Lam, rp)) / 2, abs(df_of(M, Q, Lam, rc)) / 2


def q_max(M, Lam):
    """Largest charge for which r_- <= r_+ (extremal black hole) at given M and Lambda."""
    rts = np.roots([2 * Lam / 3, 0.0, -1.0, M])
    rts = np.sort(rts[np.abs(rts.imag) < 1e-10].real)
    re_ = rts[rts > 0][0]
    return np.sqrt(M * re_ - Lam * re_**4 / 3)


def cheb(N):
    """Chebyshev differentiation matrix and points on [-1, 1] (Trefethen)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def operators(M, Q, Lam, ell, N):
    rn, rm, rp, rc = horizons(M, Q, Lam)
    D, x = cheb(N)
    r = 0.5 * (rc + rp) + 0.5 * (rc - rp) * x
    Dr = D * 2.0 / (rc - rp)
    # r^2 f in factorized form (accurate near the horizons)
    r2f = Lam / 3 * (r - rn) * (r - rm) * (r - rp) * (rc - r)
    H = (2 * r - rp - rc) / (rc - rp)
    dH = 2.0 / (rc - rp)
    A0 = Dr @ np.diag(r2f) @ Dr - ell * (ell + 1) * np.eye(N + 1)
    A1 = 1j * (2 * np.diag(r * r * H) @ Dr + np.diag(2 * r * H + r * r * dH))
    A2 = np.diag(12.0 * r**4 / (Lam * (rc - rp) ** 2 * (r - rm) * (r - rn)))
    return A0, A1, A2, r


def spectrum(M, Q, Lam, ell, N):
    """All eigenvalues of the discretized quadratic pencil A0 + w A1 + w^2 A2."""
    A0, A1, A2, r = operators(M, Q, Lam, ell, N)
    n = N + 1
    Z = np.zeros((n, n))
    I = np.eye(n)
    # (A0 + w A1 + w^2 A2) psi = 0, v = w psi:  [[A0, A1],[0, I]] [psi; v] = w [[0, -A2],[I, 0]] [psi; v]
    Mm = np.block([[A0, A1], [Z, I]])
    Nm = np.block([[Z, -A2], [I, Z]])
    w = sla.eigvals(Mm, Nm)
    return w[np.isfinite(w)]


def qnms(M, Q, Lam, ell, N1=60, N2=80, tol=1e-6, wmax=None):
    """Eigenvalues common to two resolutions (relative tolerance tol), sorted by |Im w|."""
    w1 = spectrum(M, Q, Lam, ell, N1)
    w2 = spectrum(M, Q, Lam, ell, N2)
    out = []
    for w in w2:
        if wmax is not None and abs(w) > wmax:
            continue
        d = np.min(np.abs(w1 - w))
        if d < tol * max(1.0, abs(w)):
            out.append(w)
    out = np.array(out)
    return out[np.argsort(np.abs(out.imag))]


def residual(M, Q, Lam, ell, w, N=80):
    """Smallest singular value of the pencil at w (relative), as an independent check."""
    A0, A1, A2, r = operators(M, Q, Lam, ell, N)
    P = A0 + w * A1 + w * w * A2
    s = sla.svdvals(P)
    return s[-1] / s[0]


_SPEC_CACHE = {}


def nearest(M, Q, Lam, ell, w0, N):
    """Eigenvalue of the discretized pencil (resolution N) nearest to w0."""
    key = (M, Q, Lam, ell, N)
    if key not in _SPEC_CACHE:
        _SPEC_CACHE[key] = spectrum(M, Q, Lam, ell, N)
    w = _SPEC_CACHE[key]
    return w[np.argmin(np.abs(w - w0))]


def polish(M, Q, Lam, ell, w0, N, itmax=40, tol=1e-12, window=0.03):
    """Secant iteration on 1/(c . P(w)^{-1} b) from a close starting value (no linearization); w0 if it fails."""
    A0, A1, A2, r = operators(M, Q, Lam, ell, N)
    for seed in range(1, 5):
        rng = np.random.default_rng(seed)
        b = rng.standard_normal(N + 1) + 1j * rng.standard_normal(N + 1)
        c = rng.standard_normal(N + 1) + 1j * rng.standard_normal(N + 1)

        def f(w):
            return 1.0 / np.dot(c, np.linalg.solve(A0 + w * A1 + w * w * A2, b))

        try:
            wa, wb = w0, w0 * (1 + 1e-5 * seed) + 1e-12 * (1 + 1j)
            Fa, Fb = f(wa), f(wb)
            for _ in range(itmax):
                if Fb == Fa or not np.isfinite(Fb):
                    break
                wc = wb - Fb * (wb - wa) / (Fb - Fa)
                if abs(wc - wb) < tol * max(abs(wc), 1e-30):
                    if abs(wc - w0) < window * abs(w0):
                        return wc
                    break
                wa, Fa = wb, Fb
                wb, Fb = wc, f(wc)
        except np.linalg.LinAlgError:           # exactly singular matrix: w is an eigenvalue to machine precision
            return wb
    return w0


def mode(M, Q, Lam, ell, w0, Ns=(60, 80), tol=1e-6, window=0.25):
    """Mode close to w0: nearest eigenvalue of the linearized problem at two resolutions, polished by a secant
    iteration on the quadratic pencil; the two results must agree (relative tolerance tol) and lie within
    window*|w0| of the guess."""
    w1 = polish(M, Q, Lam, ell, nearest(M, Q, Lam, ell, w0, Ns[0]), Ns[0])
    w2 = polish(M, Q, Lam, ell, nearest(M, Q, Lam, ell, w0, Ns[1]), Ns[1])
    if abs(w1 - w2) > tol * abs(w2) or abs(w2 - w0) > window * abs(w0):
        raise RuntimeError("mode not converged: %s %s (guess %s)" % (w1, w2, w0))
    return w2


# ---------------------------------------------------------------------------------------------------------------------
# Second, independent method (mpmath, arbitrary precision): matching of two Frobenius series.
#
# With P := r^2 f = -(Lambda/3) r^4 + r^2 - 2 M r + Q^2, the radial equation is
#         P^2 R'' + P P' R' + (omega^2 r^4 - l(l+1) P) R = 0 ,
# with polynomial coefficients and regular singular points at the roots of P.  At a simple root r_h, the exponents
# are +- i omega r_h^2/P'(r_h) = +- i omega/f'(r_h).  A quasinormal mode of the region r_+ < r < r_c is
#         R = (r - r_+)^(-i omega/(2 kappa_+)) x (analytic at r_+) = (r_c - r)^(-i omega/(2 kappa_c)) x (analytic at r_c).
# The two series converge in discs that reach the nearest other root of P and are matched at an interior point.
# The same series give the connection coefficients between the event horizon and the inner horizon.
import mpmath as mp


def mp_setup(M, Q, Lam):
    """High-precision data: polynomial P (increasing powers), its real roots (r_n, r_-, r_+, r_c) and f' at the roots."""
    M, Q, Lam = mp.mpf(M), mp.mpf(Q), mp.mpf(Lam)
    P = [Q * Q, -2 * M, mp.mpf(1), mp.mpf(0), -Lam / 3]
    rts = sorted([mp.re(x) for x in mp.polyroots(P[::-1], maxsteps=200, extraprec=200)])
    if Q == 0:
        rts[1] = mp.mpf(0)
    dP = [k * P[k] for k in range(1, 5)]
    fp = [(mp.polyval(dP[::-1], r) / r**2 if r != 0 else None) for r in rts]       # f'(r_h) = P'(r_h)/r_h^2
    return P, rts, fp


def _shift(co, r0):
    """Coefficients in powers of z = r - r0 of the polynomial with coefficients co (increasing powers of r)."""
    n = len(co)
    return [sum(co[k] * mp.binomial(k, i) * r0**(k - i) for k in range(i, n)) for i in range(n)]


def _mul(u, v):
    out = [mp.mpc(0)] * (len(u) + len(v) - 1)
    for i, ui in enumerate(u):
        for k, vk in enumerate(v):
            out[i + k] += ui * vk
    return out


def frob_series(P, w, ell, r0, rho, N):
    """Coefficients a_0 = 1, ..., a_N of the solution z^rho sum a_k z^k (z = r - r0) at the simple root r0 of P."""
    Pz = _shift(P, r0)
    dPz = [k * Pz[k] for k in range(1, len(Pz))]
    p2 = _mul(Pz, Pz)
    p1 = _mul(Pz, dPz)
    r4 = _shift([0, 0, 0, 0, 1], r0)
    p0 = [w * w * r4[i] - ell * (ell + 1) * Pz[i] for i in range(5)]
    g2 = lambda i: p2[i] if i < len(p2) else 0
    g1 = lambda i: p1[i] if i < len(p1) else 0
    g0 = lambda i: p0[i] if i < len(p0) else 0
    a = [mp.mpc(1)]
    for n in range(1, N + 1):
        t = mp.mpc(0)
        for k in range(max(0, n - 8), n):
            s = rho + k
            t += a[k] * (s * (s - 1) * g2(n - k + 2) + s * g1(n - k + 1) + g0(n - k))
        s = rho + n
        a.append(-t / (s * (s - 1) * p2[2] + s * p1[1] + p0[0]))
    return a


def frob_eval(a, rho, z):
    """(R, dR/dr) for R = |z|^rho sum a_k z^k at the real point z != 0."""
    S = mp.polyval(a[::-1], z)
    dS = mp.polyval([k * a[k] for k in range(1, len(a))][::-1], z)
    pw = abs(z)**rho
    return pw * S, pw * (rho * S / z + dS)


def _nterms(ratio, dps):
    return int(min(6000, max(60, (dps + 6) * mp.log(10) / (-mp.log(ratio)))))


def taylor_step(P, w, ell, r0, R0, dR0, r1, N):
    """(R, R') at r1 from (R, R') at the ordinary point r0, by the Taylor series at r0 (N terms)."""
    Pz = _shift(P, r0)
    dPz = [k * Pz[k] for k in range(1, len(Pz))]
    p2 = _mul(Pz, Pz)
    p1 = _mul(Pz, dPz)
    r4 = _shift([0, 0, 0, 0, 1], r0)
    p0 = [w * w * r4[i] - ell * (ell + 1) * Pz[i] for i in range(5)]
    b = [mp.mpc(R0), mp.mpc(dR0)]
    for n in range(N - 1):                           # coefficient of z^n determines b_{n+2}
        t = mp.mpc(0)
        for k in range(max(0, n - 8), n + 1):
            i = n - k
            if k + 2 <= n + 1 and i < len(p2):
                t += (k + 2) * (k + 1) * b[k + 2] * p2[i]
            if i < len(p1):
                t += (k + 1) * b[k + 1] * p1[i]
            if i < len(p0):
                t += b[k] * p0[i]
        b.append(-t / ((n + 2) * (n + 1) * p2[0]))
    z = r1 - r0
    return mp.polyval(b[::-1], z), mp.polyval([k * b[k] for k in range(1, len(b))][::-1], z)


def connect(P, rts, w, ell, ra, R, dR, rb):
    """Continuation of (R, R') from ra to rb (ra < rb, no root of P in [ra, rb]) by Taylor steps of half the distance
    to the nearest root of P."""
    N = _nterms(mp.mpf(1) / 2, mp.mp.dps)
    r = ra
    while r < rb:
        step = min(abs(r - x) for x in rts) / 2
        r1 = min(rb, r + step)
        R, dR = taylor_step(P, w, ell, r, R, dR, r1, N)
        r = r1
    return R, dR


def wronskian_frob(M, Q, Lam, ell, w, setup=None):
    """Wronskian R_a R_b' - R_b R_a', divided by |(R_a, R_a')| |(R_b, R_b')|, R_a being ingoing at r_+ and R_b outgoing
    at r_c.  Each Frobenius series is used up to half its radius of convergence; if the two half-discs do not overlap,
    R_a is continued by Taylor series at ordinary points."""
    P, rts, fp = setup if setup is not None else mp_setup(M, Q, Lam)
    rn, rm, rp, rc = rts
    w = mp.mpc(w)
    da = min(rp - rm, rc - rp)                       # radii of convergence
    db = min(rc - rp, rc - rm)
    r1 = rp + da / 2
    r2 = rc - db / 2
    N = _nterms(mp.mpf(1) / 2, mp.mp.dps)
    Ra, dRa = frob_eval(frob_series(P, w, ell, rp, -1j * w / fp[2], N), -1j * w / fp[2], r1 - rp)
    Rb, dRb = frob_eval(frob_series(P, w, ell, rc, 1j * w / fp[3], N), 1j * w / fp[3], r2 - rc)
    if r1 < r2:
        Ra, dRa = connect(P, rts, w, ell, r1, Ra, dRa, r2)
    elif r1 > r2:                                    # overlapping half-discs: match at the middle
        r_m = (rp + rc) / 2
        Ra, dRa = frob_eval(frob_series(P, w, ell, rp, -1j * w / fp[2], N), -1j * w / fp[2], r_m - rp)
        Rb, dRb = frob_eval(frob_series(P, w, ell, rc, 1j * w / fp[3], N), 1j * w / fp[3], r_m - rc)
    return (Ra * dRb - Rb * dRa) / mp.sqrt((abs(Ra)**2 + abs(dRa)**2) * (abs(Rb)**2 + abs(dRb)**2))


def mode_frob(M, Q, Lam, ell, w0, dps=30, bracket=None, nscan=24):
    """Quasinormal frequency by the Frobenius matching.
    Default: secant iteration on the normalized Wronskian, started at the complex number w0.
    With bracket = (alpha_1, alpha_2): purely damped mode omega = -i alpha (the series are then real); the interval is
    scanned for a sign change of the Wronskian, which is refined by a bracketing method; the result is accepted only if
    the Wronskian vanishes there (a sign change can also come from a pole, where two exponents differ by an integer)."""
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        setup = mp_setup(M, Q, Lam)
        if bracket is not None:
            fun = lambda al: mp.re(wronskian_frob(M, Q, Lam, ell, mp.mpc(0, -al), setup))
            xs = [mp.mpf(bracket[0]) + (mp.mpf(bracket[1]) - mp.mpf(bracket[0])) * k / nscan for k in range(nscan + 1)]
            fs = [fun(x) for x in xs]
            found = []
            for k in range(nscan):
                if fs[k] * fs[k + 1] < 0:
                    al = mp.findroot(fun, (xs[k], xs[k + 1]), solver='anderson', tol=mp.mpf(10)**(-dps + 10), maxsteps=80, verify=False)
                    if abs(fun(al)) < mp.mpf(10)**(-dps // 2) and xs[k] <= al <= xs[k + 1]:
                        found.append(al)
            if len(found) != 1:
                raise RuntimeError("mode_frob: %d roots in the bracket" % len(found))
            return complex(0, -found[0])
        w0 = mp.mpc(w0)
        fun = lambda w_: wronskian_frob(M, Q, Lam, ell, w_, setup)
        w = mp.findroot(fun, (w0, w0 * (1 + mp.mpf('1e-4'))), solver='secant', tol=mp.mpf(10)**(-dps + 10), maxsteps=40)
        return complex(w)
    finally:
        mp.mp.dps = old


def cauchy_coeffs(M, Q, Lam, ell, w, dps=30):
    """Coefficients (c1, c2) of R = c1 R^(1) + c2 R^(2) in r_- < r < r_+ for the solution
    R = (r_+ - r)^(-i omega/(2 kappa_+)) x (analytic, equal to 1 at r_+), which is regular on the future event horizon;
    R^(1) = (r - r_-)^(-i omega/(2 kappa_-)) h_1 and R^(2) = (r - r_-)^(+i omega/(2 kappa_-)) h_2, h_1(r_-) = h_2(r_-) = 1."""
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        P, rts, fp = mp_setup(M, Q, Lam)
        rn, rm, rp, rc = rts
        w = mp.mpc(w)
        r_m = (rm + rp) / 2
        N = _nterms(mp.mpf(1) / 2, dps) + 20
        rho_p = -1j * w / fp[2]                      # f'(r_+) = 2 kappa_+
        rho_1 = 1j * w / fp[1]                       # f'(r_-) = -2 kappa_-:  -i omega/(2 kappa_-)
        R, dR = frob_eval(frob_series(P, w, ell, rp, rho_p, N), rho_p, r_m - rp)
        R1, dR1 = frob_eval(frob_series(P, w, ell, rm, rho_1, N), rho_1, r_m - rm)
        R2, dR2 = frob_eval(frob_series(P, w, ell, rm, -rho_1, N), -rho_1, r_m - rm)
        det = R1 * dR2 - R2 * dR1
        return complex((R * dR2 - R2 * dR) / det), complex((R1 * dR - R * dR1) / det)
    finally:
        mp.mp.dps = old
