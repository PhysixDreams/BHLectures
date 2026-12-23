"""
Near-extremal Kerr black hole: zero-damped quasinormal modes by matched asymptotic expansions (Vol. 2, Sec. 9.5).

Units: m = 1.  Notations of the book: d = r_+ - r_-, sigma = d/m, q = (omega - mz Omega_H)/(2 kappa),
delta^2 = mz^2 - lambda - (s + 1/2)^2 with lambda = A - 3 mz^2/4, A being the angular eigenvalue for c = a omega = mz/2.

    A_extremal(s, l, mz)            angular eigenvalue at a = m, omega = mz/(2m)
    delta2(s, l, mz)                delta^2
    delta_root(d2)                  delta = sqrt(delta^2) if delta^2 > 0, i sqrt(-delta^2) otherwise
    calG(q, mz, delta)              Gamma(1/2 + i mz - 2 i q - i delta)/Gamma(1/2 + i mz - 2 i q + i delta)
    calC(s, mz, delta)              constant of the matching condition calG(q) = calC sigma^(2 i delta)
    q_pole(mz, delta, n)            q_n = (mz - delta)/2 - i (n + 1/2)/2
    q_first(s, mz, delta, n, sigma) q_n + first correction i (-1)^n sigma^(-2 i delta)/(2 n! Gamma(2 i delta - n) calC)
    q_matching(s, mz, delta, n, sigma)   solution of the matching condition close to q_n
    horizon(a)                      r_+, r_-, Omega_H, kappa
    exact_near_extremal(s, l, mz, n, eps_list, ...)   exact frequencies (Leaver) for 1 - a/m in eps_list
"""
import numpy as np
import mpmath as mp
import kerr_qnm as kq

HALF = mp.mpf(1) / 2


def A_extremal(s, l, mz, nb=None):
    """Angular eigenvalue A for c = mz/2 (extremal black hole at the threshold frequency), followed from c = 0."""
    if nb is None:
        nb = max(60, l - max(abs(mz), abs(s)) + 45)
    A = complex((l - s) * (l + s + 1))
    c = mz / 2
    nst = max(20, int(8 * abs(c)))
    for i in range(1, nst + 1):
        ev = kq.angular_spectrum(s, mz, c * i / nst, nb)
        A = ev[np.argmin(abs(ev - A))]
    assert abs(A.imag) < 1e-9
    if l > 8:
        return mp.mpf(A.real)                   # double precision (Galerkin matrix)
    # refinement by Leaver's angular continued fraction
    Ar = mp.mpmathify(kq.angular_eig(s, l, mz, mp.mpf(mz) / 2, guess=A.real, nb=nb))
    assert abs(Ar - A.real) < 1e-6
    return mp.re(Ar)


def delta2(s, l, mz):
    A = A_extremal(s, l, mz)
    return mz**2 - (A - mp.mpf(3) * mz**2 / 4) - (s + HALF)**2


def delta_root(d2):
    d2 = mp.mpf(d2)
    return mp.sqrt(d2) if d2 > 0 else 1j * mp.sqrt(-d2)


def calG(q, mz, delta):
    w = HALF + 1j * mz - 2j * q
    return mp.gamma(w - 1j * delta) / mp.gamma(w + 1j * delta)


def calC(s, mz, delta):
    """C = [Gamma(-2 i delta)/Gamma(2 i delta)]^2 Gamma(1/2+s-i mz+i delta) Gamma(1/2-s-i mz+i delta)
           / [Gamma(1/2+s-i mz-i delta) Gamma(1/2-s-i mz-i delta)] (-i mz)^(2 i delta),   arg(-i mz) = -pi/2 (mz > 0)."""
    g = mp.gamma
    d = delta
    C = (g(-2j * d) / g(2j * d))**2
    C *= g(HALF + s - 1j * mz + 1j * d) * g(HALF - s - 1j * mz + 1j * d) / (g(HALF + s - 1j * mz - 1j * d) * g(HALF - s - 1j * mz - 1j * d))
    return C * mp.exp(2j * d * (mp.log(mz) - 1j * mp.pi / 2))


def q_pole(mz, delta, n):
    return (mz - delta) / 2 - 1j * (n + HALF) / 2


def first_correction(s, mz, delta, n, sigma):
    return 1j * (-1)**n * mp.exp(-2j * delta * mp.log(sigma)) / (2 * mp.factorial(n) * mp.gamma(2j * delta - n) * calC(s, mz, delta))


def q_first(s, mz, delta, n, sigma):
    return q_pole(mz, delta, n) + first_correction(s, mz, delta, n, sigma)


def q_matching(s, mz, delta, n, sigma, q0=None):
    """Solution of 1/calG(q) = sigma^(-2 i delta)/calC close to the pole q_n of calG (Newton's method on a function that is
    holomorphic near q_n)."""
    rhs = mp.exp(-2j * delta * mp.log(sigma)) / calC(s, mz, delta)
    f = lambda q: 1 / calG(q, mz, delta) - rhs
    q = q_first(s, mz, delta, n, sigma) if q0 is None else mp.mpmathify(q0)
    for it in range(60):
        h = mp.mpf(10)**(-12)
        fq = f(q)
        dq = fq * 2 * h / (f(q + h) - f(q - h))
        q = q - dq
        if abs(dq) < mp.mpf(10)**(-mp.mp.dps + 8):
            return q
    raise RuntimeError("q_matching: no convergence")


def horizon(a):
    a = mp.mpf(a)
    b = mp.sqrt(1 - a * a)
    return 1 + b, 1 - b, a / (2 * (1 + b)), b / (2 * (1 + b))


def q_of_omega(w, mz, a):
    rp, rm, OmH, kap = horizon(a)
    return (mp.mpmathify(w) - mz * OmH) / (2 * kap)


def exact_near_extremal(s, l, mz, n, eps_list, q0, A0, depth=2000):
    """Exact quasinormal frequencies (Leaver's method, double precision) for 1 - a/m in eps_list (decreasing), the search being
    started from omega = mz Omega_H + 2 kappa q with q = q0 for the first value and the previous q afterwards.
    Returns the list of (eps, omega, A, q)."""
    out = []
    q, A = complex(q0), complex(A0)
    for eps in eps_list:
        a = 1 - eps
        rp, rm, OmH, kap = [float(x) for x in horizon(mp.mpf(1) - mp.mpf(eps))]
        w, A = kq.leaver_qnm(s, l, mz, a, mz * OmH + 2 * kap * q, n=n, A0=A, depth=depth)
        # q is computed with 1 - a^2 = eps (2 - eps) to avoid cancellations
        b = (eps * (2 - eps))**0.5
        OmH, kap = a / (2 * (1 + b)), b / (2 * (1 + b))
        q = (w - mz * OmH) / (2 * kap)
        out.append((eps, w, A, q))
    return out
