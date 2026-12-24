#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Black-hole spectroscopy": statistics of sums of damped sinusoids in white noise
(module used by rin_check7.py).

Conventions of the text: a mode is  A exp(-i w t),  w = 2 pi f - i/tau,  gamma = 1/tau = -Im w,  Q = pi f tau.
 * real data (one detector):    h(t) = sum_a Re[A_a exp(-i w_a t)],  t >= 0,  white noise of one-sided spectral density S:
       (x|y) = (2/S) int_0^infty x y dt ;
 * complex data (two quadratures, each with the density S):   z(t) = sum_a A_a exp(-i w_a t),
       <u, v> = int_0^infty conj(u) v dt,   rho^2 = (2/S) <z, z>.

Contents:
 * Kint, inner_real, fisher_real, snr2_real : closed forms of the inner products and of the Fisher matrix (real data);
 * gram, amplification, bias_coeff,         : Gram (Cauchy) matrix of the damped exponentials, error-amplification factors,
   transient_coeff, amplification_real        projection coefficients and row sums of the inverse (complex data, known
                                              frequencies); amplification factors for real data;
 * freq_bias_one_mode                       : first-order bias of the frequency of a one-mode fit due to a second mode;
 * matrix_pencil, fit_modes, jacobian_modes : agnostic fits of N complex exponentials to complex data and their Fisher matrix;
 * fit_one_real                             : one damped sinusoid fitted to real data (variable projection).
"""
import numpy as np
from math import factorial
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------------------------------------------------
# closed forms, real data
def Kint(n, Om):
    """int_0^infty t^n exp(-i Om t) dt = n! / (i Om)^(n+1)   (Im Om < 0)."""
    assert complex(Om).imag < 0
    return factorial(n) / (1j * Om)**(n + 1)


def inner_real(U, j, al, V, k, be, S=1.0):
    """(x|y) for x = Re[U t^j exp(-i al t)], y = Re[V t^k exp(-i be t)]."""
    return ((U * np.conj(V) * Kint(j + k, al - np.conj(be)) + U * V * Kint(j + k, al + be)).real) / S


def basis_real(ws, As):
    """Derivatives of h = sum_a Re[A_a exp(-i w_a t)] with respect to (Re A_a, Im A_a, Re w_a, Im w_a), as triples (U, j, w)."""
    out = []
    for (w, A) in zip(ws, As):
        out += [(1.0 + 0j, 0, w), (1j, 0, w), (-1j * A, 1, w), (A, 1, w)]
    return out


def fisher_real(ws, As, S=1.0):
    """Fisher matrix of h = sum_a Re[A_a exp(-i w_a t)]; parameters ordered (Re A_a, Im A_a, Re w_a, Im w_a) mode after mode."""
    b = basis_real(ws, As)
    return np.array([[inner_real(U, j, al, V, k, be, S) for (V, k, be) in b] for (U, j, al) in b])


def snr2_real(ws, As, S=1.0):
    """(h|h)."""
    return sum(inner_real(A, 0, w, A2, 0, w2, S) for (w, A) in zip(ws, As) for (w2, A2) in zip(ws, As))


def bias_real(ws, As, wx, Ax):
    """First-order bias of the parameters of the model  sum_a Re[A_a exp(-i w_a t)]  when the data contain in addition
    the unmodelled term Re[Ax exp(-i wx t)]:  Gamma^{-1} (d_i h | delta h)."""
    b = basis_real(ws, As)
    rhs = np.array([inner_real(U, j, al, Ax, 0, wx) for (U, j, al) in b])
    return np.linalg.solve(fisher_real(ws, As), rhs)


# ---------------------------------------------------------------------------------------------------------------------
# complex data, known frequencies: Cauchy matrices
def gram(ws):
    """G[b, a] = <e_b, e_a> = int_0^infty conj(e_b) e_a dt = 1 / (i (w_a - conj(w_b))),  e_a = exp(-i w_a t)."""
    ws = np.asarray(ws, dtype=complex)
    return 1.0 / (1j * (ws[None, :] - np.conj(ws[:, None])))


def amplification(ws):
    """Error-amplification factors  prod_{c != a} |w_a - conj(w_c)| / |w_a - w_c|."""
    ws = np.asarray(ws, dtype=complex)
    out = []
    for a in range(len(ws)):
        p = 1.0
        for c in range(len(ws)):
            if c != a:
                p *= abs(ws[a] - np.conj(ws[c])) / abs(ws[a] - ws[c])
        out.append(p)
    return np.array(out)


def bias_coeff(ws, wx):
    """Coefficients of the orthogonal projection of exp(-i wx t) onto span{exp(-i w_a t)}:
    c_a = prod_{c != a} (wx - w_c)/(w_a - w_c)  prod_b (w_a - conj(w_b))/(wx - conj(w_b))."""
    ws = np.asarray(ws, dtype=complex)
    out = []
    for a in range(len(ws)):
        p = 1.0 + 0j
        for c in range(len(ws)):
            if c != a:
                p *= (wx - ws[c]) / (ws[a] - ws[c])
        for b in range(len(ws)):
            p *= (ws[a] - np.conj(ws[b])) / (wx - np.conj(ws[b]))
        out.append(p)
    return np.array(out)


def transient_coeff(ws):
    """Row sums of the inverse Gram matrix,  S_a = i prod_b (w_a - conj(w_b)) / prod_{c != a} (w_a - w_c):  shift of the
    fitted amplitude A_a per unit time-integral of an unmodelled component concentrated at t = 0.  |S_a| = 2 gamma_a A_a."""
    ws = np.asarray(ws, dtype=complex)
    out = []
    for a in range(len(ws)):
        num = np.prod([ws[a] - np.conj(ws[b]) for b in range(len(ws))])
        den = np.prod([ws[a] - ws[c] for c in range(len(ws)) if c != a]) if len(ws) > 1 else 1.0
        out.append(1j * num / den)
    return np.array(out)


def amplification_real(ws, dps=40):
    """Amplification factors for REAL data (one detector), known frequencies and free complex amplitudes:
    sqrt( <|A_a - <A_a>|^2> / (4 gamma_a S) ), from the exact Fisher matrix of the 2K real amplitude parameters (the terms in
    K_0(w_a + w_b) included).  Computed with mpmath (the matrices are ill-conditioned)."""
    import mpmath as mp
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        K = len(ws)
        basis = []
        for w in ws:
            basis += [(mp.mpc(1), mp.mpc(complex(w))), (mp.mpc(0, 1), mp.mpc(complex(w)))]
        G = mp.matrix(2 * K, 2 * K)
        for i, (U, al) in enumerate(basis):
            for j, (V, be) in enumerate(basis):
                G[i, j] = mp.re(U * mp.conj(V) / (1j * (al - mp.conj(be))) + U * V / (1j * (al + be)))
        C = G**-1
        return np.array([float(mp.sqrt((C[2 * a, 2 * a] + C[2 * a + 1, 2 * a + 1]) / (4 * (-complex(ws[a]).imag)))) for a in range(K)])
    finally:
        mp.mp.dps = old


def freq_bias_one_mode(w0, w1, ratio):
    """First-order bias of the complex frequency of a one-mode fit (complex data, free amplitude and frequency) when the
    data contain a second mode of frequency w1 and relative amplitude ratio = A_1/A_0."""
    g0 = -complex(w0).imag
    return -4 * g0**2 * ratio * (w1 - w0) / (w1 - np.conj(w0))**2


# ---------------------------------------------------------------------------------------------------------------------
# agnostic fits of complex exponentials
def matrix_pencil(y, dt, M, L=None):
    """Frequencies of M complex exponentials in the uniformly sampled series y (matrix-pencil method): starting guesses."""
    N = len(y)
    L = L or N // 3
    Y = np.array([y[i:i + L + 1] for i in range(N - L)])
    _, _, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh.conj().T[:, :M]
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    return 1j * np.log(z) / dt


def design(ws, tt):
    return np.array([np.exp(-1j * w * (tt - tt[0])) for w in ws]).T


def fit_modes(tt, y, w_init):
    """Least-squares fit of y(t) by sum_a A_a exp(-i w_a (t - t_0)), free complex A_a and w_a (variable projection).
    Returns (frequencies, amplitudes at tt[0], relative residual)."""
    n = len(w_init)

    def res(p):
        M = design(p[:n] + 1j * p[n:], tt)
        r = M @ np.linalg.lstsq(M, y, rcond=None)[0] - y
        return np.concatenate([r.real, r.imag])
    sol = least_squares(res, np.concatenate([np.real(w_init), np.imag(w_init)]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    ws = sol.x[:n] + 1j * sol.x[n:]
    M = design(ws, tt)
    c = np.linalg.lstsq(M, y, rcond=None)[0]
    return ws, c, np.linalg.norm(M @ c - y) / np.linalg.norm(y)


def covariance_modes(tt, ws, As, sigma):
    """Linearized covariance of the complex parameters (A_1..A_n, w_1..w_n) of the fit of complex data with independent
    noise of variance sigma^2 on each of the real and imaginary parts of each sample:  2 sigma^2 (J^H J)^{-1}."""
    n = len(ws)
    e = design(ws, tt)
    J = np.concatenate([e, e * (-1j * (tt - tt[0]))[:, None] * np.asarray(As)[None, :]], axis=1)
    return 2 * sigma**2 * np.linalg.inv(J.conj().T @ J)


# ---------------------------------------------------------------------------------------------------------------------
# one damped sinusoid, real data
def design_real(w, tt):
    e = np.exp(-1j * w * tt)
    return np.column_stack([e.real, -e.imag])          # Re[(x + i y) e] = x Re e - y Im e


def fit_one_real(tt, d, w_init):
    """Least-squares fit of the real series d by Re[A exp(-i w t)]; returns (w, A)."""
    sc = abs(complex(w_init).imag)

    def res(p):
        M = design_real(p[0] + 1j * p[1], tt)
        return M @ np.linalg.lstsq(M, d, rcond=None)[0] - d
    sol = least_squares(res, [complex(w_init).real, complex(w_init).imag], x_scale=[sc, sc], xtol=1e-12, ftol=1e-12, gtol=1e-12)
    w = sol.x[0] + 1j * sol.x[1]
    c = np.linalg.lstsq(design_real(w, tt), d, rcond=None)[0]
    return w, c[0] + 1j * c[1]
