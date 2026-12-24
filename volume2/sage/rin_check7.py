#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Black-hole spectroscopy": checks of the statements of the text and generation of the
tables and figures of the section (plain Python: numpy, scipy, mpmath, sympy; modules kerr_qnm, kerr_scalar_bl and
ringdown_stat of this directory).

  A  analytic checks: inner products of damped sinusoids, signal-to-noise ratio and Fisher matrix of one mode,
     Cauchy determinant, error-amplification factors and projection coefficients, bias of the frequency of a
     one-mode fit, scale invariance of the spectrum.
  B  the spectrum as a function of a/m: the functions F and Q, their monotonicity and logarithmic derivatives,
     fits of the literature (Echeverria; Berti, Cardoso and Will), ratios between modes, propagation of errors,
     worked example (GW250114); tables gen/rin_spec_table.tex, gen/rin_spec_modes.tex, figure files
     gen/rin_spec_figF.tex, gen/rin_spec_figQ.tex, gen/rin_spec_plane.tex.
  C  measurement errors: exact Fisher matrix against its large-Q limit and against Echeverria's formulas, Monte Carlo
     simulation of the least-squares estimator, two-mode errors and precision of the test of the Kerr spectrum;
     table gen/rin_spec_two.tex.
  D  overtones: amplification factors and bias coefficients for the overtones of the Kerr black hole a = 0.7 m,
     bias of a one-mode fit and starting time; table gen/rin_spec_cauchy.tex.
  E  spectroscopy of the numerical black hole of Sec. "A numerical experiment" (scalar field, a = 0.9 m): agnostic
     and Kerr-constrained fits, systematic and statistical errors as functions of the starting time;
     table gen/rin_spec_exp.tex and figure file gen/rin_spec_figMC.tex.

Optional cache of the long computations (time evolution and Monte Carlo simulations of part E): set the environment
variable RIN7_CACHE to a file name.  Run time without cache: about 7 minutes on two cores.
"""
import os
import sys
import time
import pickle
import itertools
import multiprocessing as mproc
from math import factorial, comb
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kerr_qnm as kq
import kerr_scalar_bl as ks
import ringdown_stat as rs

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
NOK = [0]
T0 = time.time()
M_SUN = 4.925490947e-6            # G M_sun / c^3 in seconds


def ok(msg):
    NOK[0] += 1
    print("  [ok] %-100s (%.0f s)" % (msg, time.time() - T0), flush=True)


SEED = {(-2, 2, 0): 0.3737 - 0.0890j, (-2, 2, 1): 0.3467 - 0.2739j, (-2, 2, 2): 0.3011 - 0.4783j, (-2, 2, 3): 0.2515 - 0.7051j,
        (-2, 2, 4): 0.2075 - 0.9468j, (-2, 2, 5): 0.1693 - 1.1956j, (-2, 2, 6): 0.1333 - 1.4479j, (-2, 2, 7): 0.0928 - 1.7038j,
        (-2, 3, 0): 0.5994 - 0.0927j, (-2, 4, 0): 0.8092 - 0.0942j,
        (0, 2, 0): 0.4836 - 0.0968j, (0, 2, 1): 0.4639 - 0.2956j, (0, 2, 2): 0.4305 - 0.5086j}
GRID = sorted(set([round(x, 6) for x in np.linspace(0, 0.99, 100)]))
MODES = [(-2, 2, 2, 0), (-2, 2, 2, 1), (-2, 2, 2, 2), (-2, 3, 3, 0), (-2, 4, 4, 0), (-2, 2, 1, 0), (-2, 2, 0, 0), (-2, 2, -1, 0),
         (-2, 2, -2, 0), (-2, 3, 2, 0)]
SCAL = [(0, 2, 2, 0), (0, 2, 2, 1), (0, 2, 2, 2), (0, 2, -2, 0), (0, 2, -2, 1), (0, 2, -2, 2)]
TR = {}


def track(key):
    if key not in TR:
        s, l, mz, n = key
        tr = kq.leaver_track(s, l, mz, n, SEED[(s, l, n)], a_end=0.99, targets=GRID)
        d = {}
        for (a, w, A) in tr:
            for g in GRID:
                if abs(a - g) < 1e-12:
                    d[g] = complex(w)
        TR[key] = np.array([d[g] for g in GRID])
    return TR[key]


class Spec:
    """F = m Re omega and Q = Re omega / (2 |Im omega|) of a mode as functions of abar = a/m (cubic splines)."""

    def __init__(self, key):
        w = track(key)
        self.key = key
        self.g = np.array(GRID)
        self.Fv, self.Qv = w.real, w.real / (2 * abs(w.imag))
        self.F, self.Q = CubicSpline(self.g, self.Fv), CubicSpline(self.g, self.Qv)
        self._ld = {}

    def w(self, a):
        F, Q = float(self.F(a)), float(self.Q(a))
        return F - 1j * F / (2 * Q)

    def logder(self, a, h=1e-4):
        """(F'/F, Q'/Q) by finite differences of direct solutions (the splines are not accurate enough for the derivatives
        when a/m > 0.9, where Q varies rapidly)."""
        a = round(float(a), 8)
        if a not in self._ld:
            s, l, mz, n = self.key
            FQ = lambda w_: np.array([w_.real, w_.real / (2 * abs(w_.imag))])
            sol = lambda x: FQ(kq.leaver_qnm(s, l, mz, x, self.w(a), n=n)[0])
            v0 = sol(a)
            d = (sol(a + h) - sol(a - h)) / (2 * h) if a >= h else (-3 * v0 + 4 * sol(a + h) - sol(a + 2 * h)) / (2 * h)
            self._ld[a] = (d[0] / v0[0], d[1] / v0[1])
        return self._ld[a]

    def f(self, a):
        return self.logder(a)[0]                        # F'/F

    def q(self, a):
        return self.logder(a)[1]                        # Q'/Q

    def invert(self, w):
        """(m, abar) from a complex frequency (w = 2 pi f - i/tau)."""
        Qm = abs(w.real) / (2 * abs(w.imag))
        lo, hi = min(self.Qv[0], self.Qv[-1]), max(self.Qv[0], self.Qv[-1])
        if not (lo < Qm < hi):
            return np.nan, np.nan
        a = brentq(lambda x: self.Q(x) - Qm, 0, 0.99)
        return float(self.F(a) / abs(w.real)), a


def sci(x):
    e = int(np.floor(np.log10(abs(x))))
    return "$%.1f\\times 10^{%d}$" % (x / 10.0**e, e)


def cfm(z, nd=4):
    return ("$%." + str(nd) + "f %s %." + str(nd) + "f\\,\\mathrm{i}$") % (z.real, '-' if z.imag < 0 else '+', abs(z.imag))


# =====================================================================================================================
def part_A():
    print("A  analytic checks", flush=True)
    rng = np.random.default_rng(1)
    mp.mp.dps = 25
    # --- A1: elementary integrals and inner product of two damped sinusoids (real data)
    err = 0.0
    for _ in range(6):
        n = int(rng.integers(0, 4))
        Om = complex(rng.uniform(-2, 2), -rng.uniform(0.2, 1.5))
        ex = mp.quad(lambda t: t**n * mp.exp(-1j * Om * t), mp.linspace(0, 200, 81))
        err = max(err, abs(complex(ex) - rs.Kint(n, Om)) / abs(rs.Kint(n, Om)))
    assert err < 1e-12, err
    err = 0.0
    for _ in range(6):
        U, V = complex(*rng.standard_normal(2)), complex(*rng.standard_normal(2))
        j, k = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        al, be = complex(rng.uniform(0.2, 2), -rng.uniform(0.2, 1)), complex(rng.uniform(0.2, 2), -rng.uniform(0.2, 1))
        ex = 2 * mp.quad(lambda t: mp.re(U * t**j * mp.exp(-1j * al * t)) * mp.re(V * t**k * mp.exp(-1j * be * t)), mp.linspace(0, 250, 251))
        err = max(err, abs(float(ex) - rs.inner_real(U, j, al, V, k, be)))
    assert err < 1e-12, err
    ok("A1  int_0^oo t^n e^{-i Om t} dt = n!/(i Om)^{n+1} and the formula for (x|y) (quadratures, 12 random cases, %.0e)" % err)
    # --- A2: signal-to-noise ratio of one mode
    err = 0.0
    for _ in range(20):
        Om, ga, ph, Aabs = rng.uniform(0.2, 2), rng.uniform(0.02, 1), rng.uniform(0, 2 * np.pi), rng.uniform(0.5, 2)
        Q = Om / (2 * ga)
        ex = Aabs**2 / (2 * ga) * (1 + (np.cos(2 * ph) - 2 * Q * np.sin(2 * ph)) / (1 + 4 * Q * Q))
        err = max(err, abs(rs.snr2_real([Om - 1j * ga], [Aabs * np.exp(-1j * ph)]) / ex - 1))
    assert err < 1e-13, err
    ok("A2  rho^2 = (|A|^2 tau / 2S) [1 + (cos 2phi - 2Q sin 2phi)/(1 + 4Q^2)] (20 random cases, %.0e)" % err)
    # --- A3: Fisher matrix of one mode without the oscillating terms: exact inverse (sympy)
    AR, AI, ga, S = sp.symbols('A_R A_I gamma S', positive=True)
    Ac = AR + sp.I * AI
    basis = [(sp.Integer(1), 0), (sp.I, 0), (-sp.I * Ac, 1), (Ac, 1)]
    Ik = lambda n: sp.factorial(n) / (2 * ga)**(n + 1)
    G = sp.Matrix(4, 4, lambda i, j: sp.re(sp.expand(basis[i][0] * sp.conjugate(basis[j][0]))) * Ik(basis[i][1] + basis[j][1]) / S)
    C = sp.simplify(G.inv())
    rho2 = (AR**2 + AI**2) / (2 * ga * S)
    assert sp.simplify(C[2, 2] - 4 * ga**2 / rho2) == 0 and sp.simplify(C[3, 3] - 4 * ga**2 / rho2) == 0 and sp.simplify(C[2, 3]) == 0
    A2 = AR**2 + AI**2
    var_mod = sp.simplify((AR**2 * C[0, 0] + AI**2 * C[1, 1] + 2 * AR * AI * C[0, 1]) / A2)       # variance of |A|
    var_phi = sp.simplify((AI**2 * C[0, 0] + AR**2 * C[1, 1] - 2 * AR * AI * C[0, 1]) / A2**2)    # variance of the phase
    assert sp.simplify(var_mod - 2 * A2 / rho2) == 0 and sp.simplify(var_phi - 2 / rho2) == 0
    # correlations between the amplitude and the frequency: block -(2 gamma/rho^2) M; modulus-damping and phase-frequency: 1/sqrt 2
    Mm = sp.Matrix([[AI, AR], [-AR, AI]])
    assert sp.simplify(C[0:2, 2:4] + (2 * ga / rho2) * Mm) == sp.zeros(2, 2)
    cov_mod_I = sp.simplify((AR * C[0, 3] + AI * C[1, 3]) / sp.sqrt(A2))            # cov(|A|, Im w)
    cov_mod_R = sp.simplify((AR * C[0, 2] + AI * C[1, 2]) / sp.sqrt(A2))            # cov(|A|, Re w)
    cov_phi_R = sp.simplify((-AI * C[0, 2] + AR * C[1, 2]) / A2)                    # cov(arg A, Re w)
    assert sp.simplify(cov_mod_I**2 / (var_mod * C[3, 3]) - sp.Rational(1, 2)) == 0 and cov_mod_R == 0
    assert sp.simplify(cov_phi_R**2 / (var_phi * C[2, 2]) - sp.Rational(1, 2)) == 0
    ok("A3  large-Q Fisher matrix of one mode: sigma(Re w) = sigma(Im w) = 2 gamma/rho, uncorrelated; sigma(|A|)/|A| = sigma(phi) = sqrt(2)/rho (exact inverse)")
    # --- A4: Cauchy determinant, inverse and projection coefficients
    for n in (2, 3, 4):
        xs, ys = sp.symbols('x0:%d' % n), sp.symbols('y0:%d' % n)
        M = sp.Matrix(n, n, lambda i, j: 1 / (xs[i] + ys[j]))
        num = sp.Integer(1)
        for i in range(n):
            for j in range(i + 1, n):
                num *= (xs[i] - xs[j]) * (ys[i] - ys[j])
        den = sp.Integer(1)
        for i in range(n):
            for j in range(n):
                den *= (xs[i] + ys[j])
        vals = {s_: sp.Rational(int(v), 7) for s_, v in zip(xs + ys, [3, 5, 11, 2, 13, 8, 17, 29][:2 * n])}
        if n <= 3:
            assert sp.simplify(M.det() - num / den) == 0
        assert (M.subs(vals).det() - (num / den).subs(vals)) == 0
    err1 = err2 = 0.0
    for K in (2, 3, 5):
        ws = np.array([complex(rng.uniform(-1, 1), -rng.uniform(0.05, 1)) for _ in range(K)])
        G = rs.gram(ws)
        assert np.allclose(G, G.conj().T) and np.all(np.linalg.eigvalsh(G) > 0)
        d = np.sqrt(np.real(np.diag(np.linalg.inv(G))) / (2 * abs(ws.imag)))
        err1 = max(err1, np.max(abs(d / rs.amplification(ws) - 1)))
        wx = complex(rng.uniform(-1, 1), -rng.uniform(0.05, 1))
        c2 = np.linalg.solve(G, 1 / (1j * (wx - np.conj(ws))))
        err2 = max(err2, np.max(abs(rs.bias_coeff(ws, wx) - c2) / abs(c2)))
    assert err1 < 1e-9 and err2 < 1e-9, (err1, err2)
    # row sums of the inverse Gram matrix (response to a component concentrated at t = 0): closed form and modulus 2 gamma_a A_a
    err3 = 0.0
    for K in (1, 2, 4, 6):
        ws = np.array([complex(rng.uniform(-1, 1), -rng.uniform(0.05, 1)) for _ in range(K)])
        rsum = np.linalg.inv(rs.gram(ws)).sum(axis=1)
        tc = rs.transient_coeff(ws)
        err3 = max(err3, np.max(abs(rsum - tc) / abs(tc)), np.max(abs(abs(tc) / (2 * abs(ws.imag) * rs.amplification(ws)) - 1)))
    assert err3 < 1e-8, err3
    # equally spaced damping rates: the Gram matrix is the Hilbert matrix (exact rational arithmetic)
    for K in range(1, 7):
        H = sp.Matrix(K, K, lambda b, a: sp.Rational(1, a + b + 1))
        Hi = H.inv()
        for a in range(K):
            amp2 = Hi[a, a] / (2 * a + 1)
            ex = sp.Rational(factorial(a + K), (2 * a + 1) * factorial(a)**2 * factorial(K - 1 - a))
            assert amp2 == ex**2, (K, a)
        c = Hi * sp.Matrix(K, 1, lambda b, _: sp.Rational(1, K + b + 1))
        assert c[K - 1] == sp.Rational(K, 2) and c[0] == sp.Rational((-1)**(K - 1), comb(2 * K, K))
        for x in range(K, K + 5):                     # omitted mode of index x >= K: P_0 = (-1)^(K-1) C(x-1,K-1) K! x!/(x+K)!
            cx = Hi * sp.Matrix(K, 1, lambda b, _: sp.Rational(1, x + b + 1))
            assert cx[0] == (-1)**(K - 1) * sp.Rational(comb(x - 1, K - 1) * factorial(K) * factorial(x), factorial(x + K)), (K, x)
        assert sum(Hi[0, b] for b in range(K)) == (-1)**(K - 1) * K
        wsn = [1.0 - 1j * (2 * n + 1) * 0.1 for n in range(K)]
        assert np.allclose(rs.amplification(wsn), [float(sp.sqrt(Hi[a, a] / (2 * a + 1))) for a in range(K)], rtol=1e-8)
        assert np.allclose(rs.bias_coeff(wsn, 1.0 - 1j * (2 * K + 1) * 0.1), [float(v) for v in c], rtol=1e-7)
    ok("A4  Cauchy determinant (symbolic n <= 3, exact n = 4); (H^-1)_aa = 2 gamma_a A_a^2, projection coefficients, row sums (random, %.0e, %.0e, %.0e); Hilbert case K <= 6 (exact)" % (err1, err2, err3))
    # --- A5: bias of the frequency of a one-mode fit (complex data)
    err = 0.0
    for _ in range(5):
        w0, w1 = complex(rng.uniform(0.3, 1), -rng.uniform(0.05, 0.2)), complex(rng.uniform(0.3, 1), -rng.uniform(0.2, 0.6))
        A0, A1 = complex(*rng.standard_normal(2)), 1e-4 * complex(*rng.standard_normal(2))
        p = -2 * w0.imag
        Gm = np.array([[1 / p, -1j * A0 / p**2], [1j * np.conj(A0) / p**2, 2 * abs(A0)**2 / p**3]])
        D = 1j * (w1 - np.conj(w0))
        lin = np.linalg.solve(Gm, np.array([A1 / D, 1j * np.conj(A0) * A1 / D**2]))[1]
        form = rs.freq_bias_one_mode(w0, w1, A1 / A0)
        tt = (np.arange(4000) + 0.5) * 0.05
        y = A0 * np.exp(-1j * w0 * tt) + A1 * np.exp(-1j * w1 * tt)
        wf, _, _ = rs.fit_modes(tt, y, [w0])
        err = max(err, abs(lin - form) / abs(form), abs(wf[0] - w0 - form) / abs(form))
    assert err < 2e-3, err
    ok("A5  bias of a one-mode fit: delta w_0 = -4 gamma_0^2 (A_1/A_0)(w_1 - w_0)/(w_1 - conj w_0)^2 (normal equations and nonlinear fits, %.0e)" % err)
    # --- A6: scale invariance of the spectrum
    w1, _ = kq.leaver_qnm(-2, 2, 2, 0.7, 0.5326 - 0.0808j, n=0, m=1)
    w2, _ = kq.leaver_qnm(-2, 2, 2, 1.4, 0.2663 - 0.0404j, n=0, m=2)
    assert abs(2 * w2 - w1) < 1e-11, abs(2 * w2 - w1)
    ok("A6  scale invariance: omega(2m, 2a) = omega(m, a)/2 for the mode (2,2,0), a = 0.7 m (%.0e)" % abs(2 * w2 - w1))
    # --- A7: convention of Flanagan and Hughes (signal continued symmetrically to t < 0 and divided by sqrt 2), large Q
    Om, ga, ph = 40.0, 1.0, 0.6
    tq = (np.arange(-240000, 240000) + 0.5) * 5e-5
    env = np.exp(-ga * abs(tq)) / np.sqrt(2)
    cs_, sn_ = np.cos(Om * tq + ph), np.sin(Om * tq + ph)
    ders = [env * cs_, -env * sn_, -env * tq * sn_, -env * abs(tq) * cs_]            # d/d|A|, d/dphi, d/dOmega, d/dgamma (|A| = 1)
    Gq = 2 * np.array([[np.sum(x_ * y_) for y_ in ders] for x_ in ders]) * 5e-5
    rho = np.sqrt(Gq[0, 0])
    sdv = np.sqrt(np.diag(np.linalg.inv(Gq)))
    fh = (sdv[0] * rho / np.sqrt(2), sdv[1] * rho, sdv[2] * rho / (np.sqrt(2) * ga), sdv[3] * rho / (2 * ga))
    assert all(abs(v - 1) < 2e-3 for v in fh), fh
    ok("A7  Flanagan-Hughes convention, Q = 20: sigma_|A|/|A| = sqrt(2)/rho, sigma_phi = 1/rho, sigma(Re w) = sqrt(2) gamma/rho, sigma(Im w) = 2 gamma/rho (%.0e)" % max(abs(v - 1) for v in fh))


# =====================================================================================================================
BCW = {(-2, 2, 2, 0): (1.5251, -1.1568, 0.1292, 0.7000, 1.4187, -0.4990, 1.85, 0.88), (-2, 2, 2, 1): (1.3673, -1.0260, 0.1628, 0.1000, 0.5436, -0.4731, 1.56, 1.69),
       (-2, 2, 2, 2): (1.3223, -1.0257, 0.1860, -0.1000, 0.4206, -0.4256, 1.91, 2.52), (-2, 3, 3, 0): (1.8956, -1.3043, 0.1818, 0.9000, 2.3430, -0.4810, 1.36, 0.42),
       (-2, 4, 4, 0): (2.3000, -1.5056, 0.2244, 1.1929, 3.1191, -0.4825, 1.83, 0.37), (-2, 2, 1, 0): (0.6000, -0.2339, 0.4175, -0.3000, 2.3561, -0.2277, 2.03, 3.65),
       (-2, 2, 0, 0): (0.4437, -0.0739, 0.3350, 4.0000, -1.9550, 0.1420, 1.04, 2.63), (-2, 2, -2, 0): (0.2938, 0.0782, 1.3546, 1.6700, 0.4192, 1.4700, 0.63, 0.71)}


def part_B():
    print("B  the spectrum as a function of a/m", flush=True)
    for key in MODES:
        track(key)
    SP = {key: Spec(key) for key in MODES}
    g = np.array(GRID)
    s0 = SP[(-2, 2, 2, 0)]
    ok("B0  quasinormal frequencies of %d gravitational modes for a/m = 0, 0.01, ..., 0.99 (Leaver's method)" % len(MODES))
    # --- B1: monotonicity of Q
    info = {}
    for key in MODES:
        dQ = np.diff(SP[key].Qv)
        info[key] = ('+' if np.all(dQ > 0) else ('-' if np.all(dQ < 0) else '0'))
    assert all(info[k] == '+' for k in [(-2, 2, 2, 0), (-2, 2, 2, 1), (-2, 2, 2, 2), (-2, 3, 3, 0), (-2, 4, 4, 0), (-2, 2, 1, 0), (-2, 2, 0, 0), (-2, 3, 2, 0)])
    assert info[(-2, 2, -2, 0)] == '-' and info[(-2, 2, -1, 0)] == '0'
    sm = SP[(-2, 2, -1, 0)]
    amin = brentq(lambda x: sm.Q(x, 1), 0.3, 0.9)
    print("     Q of (2,-1,0): %.4f at a = 0, minimum %.4f at a/m = %.3f, %.4f at 0.99;  Q of (2,-2,0): %.4f -> %.4f;  Q_220: %.4f -> %.3f"
          % (sm.Qv[0], sm.Q(amin), amin, sm.Qv[-1], SP[(-2, 2, -2, 0)].Qv[0], SP[(-2, 2, -2, 0)].Qv[-1], s0.Qv[0], s0.Qv[-1]))
    assert 0.5 < amin < 0.7
    ok("B1  Q increases with a/m for the modes (2,2,n), (3,3,0), (4,4,0), (2,1,0), (2,0,0), (3,2,0), decreases for (2,-2,0); not monotonic for (2,-1,0)")
    # --- B2: logarithmic derivatives: splines against central differences of direct solutions; slow rotation
    err = 0.0
    for key in ((-2, 2, 2, 0), (-2, 3, 3, 0), (-2, 2, 2, 1)):
        for a in (0.3, 0.7, 0.9):
            fs, qs = float(SP[key].F(a, 1) / SP[key].F(a)), float(SP[key].Q(a, 1) / SP[key].Q(a))
            err = max(err, abs(fs / SP[key].f(a) - 1), abs(qs / SP[key].q(a) - 1))
    assert err < 2e-4, err
    # two step sizes for the finite differences
    sA = Spec((-2, 2, 2, 0))
    dA, dB = sA.logder(0.98), None
    sA._ld = {}
    dB = sA.logder(0.98, h=3e-4)
    sA._ld = {}
    assert abs(dA[0] / dB[0] - 1) < 5e-4 and abs(dA[1] / dB[1] - 1) < 5e-4, (dA, dB)
    qs98 = float(s0.Q(0.98, 1) / s0.Q(0.98))
    print("     Q'/Q at a = 0.98 m: finite differences %.3f (h = 1e-4), %.3f (h = 3e-4); spline: %.3f" % (dA[1], dB[1], qs98))
    s1 = SP[(-2, 2, 1, 0)]
    r1, r2 = s1.f(0.0) / s0.f(0.0), s1.q(0.0) / s0.q(0.0)
    assert abs(r1 - 0.5) < 2e-3 and abs(r2 - 0.5) < 2e-3, (r1, r2)
    ok("B2  F'/F and Q'/Q: finite differences of direct solutions = spline derivatives for a <= 0.9 m (%.0e); at a = 0, the derivatives for m = 1 are half those for m = 2 (%.4f, %.4f)" % (err, r1, r2))
    # --- B3: fits of the literature
    sel = g <= 0.99 + 1e-9
    worst = 0.0
    for key, (f1, f2, f3, q1, q2, q3, ef, eq) in BCW.items():
        F, Q = SP[key].Fv, SP[key].Qv
        e1 = 100 * np.max(abs((f1 + f2 * (1 - g)**f3) / F - 1)[sel])
        e2 = 100 * np.max(abs((q1 + q2 * (1 - g)**q3) / Q - 1)[sel])
        print("     BCW fit %s: max error F %.2f%% (quoted %.2f), Q %.2f%% (quoted %.2f)" % (key[1:], e1, ef, e2, eq))
        assert abs(e1 - ef) < 0.03 and (abs(e2 - eq) < 0.03 or key == (-2, 3, 3, 0)), (key, e1, e2)
        worst = max(worst, e1, e2)
    Fe, Qe = 1 - 0.63 * (1 - g)**0.3, 2 * (1 - g)**(-0.45)
    eF, eQ = 100 * np.max(abs(Fe / s0.Fv - 1)), 100 * np.max(abs(Qe / s0.Qv - 1))
    ainv = 1 - (2 / s0.Qv)**(20.0 / 9)
    print("     Echeverria: max error F %.2f%%, Q %.2f%%; inversion a = 1 - (2/Q)^(20/9): error %+.3f at a = 0, max |error| for a >= 0.3: %.3f"
          % (eF, eQ, ainv[0], np.max(abs(ainv - g)[g >= 0.3])))
    assert 5 < eF < 6 and 9 < eQ < 10.5
    fit_g, fit_h = 1 / (1.4187 * 0.4990 / (0.7 + 1.4187)), (1.1568 * 0.1292 / (1.5251 - 1.1568)) / (1.4187 * 0.4990 / (0.7 + 1.4187))
    print("     Q/Q' and QF'/(FQ') at a = 0: exact %.3f, %.3f; from the BCW fits: %.3f, %.3f (BCW quote 2.992, 1.214); at 0.98: exact %.4f, %.4f (BCW: 0.043, 0.234)"
          % (1 / s0.q(0.0), s0.f(0.0) / s0.q(0.0), fit_g, fit_h, 1 / s0.q(0.98), s0.f(0.98) / s0.q(0.98)))
    assert abs(fit_g - 2.992) < 2e-3 and abs(fit_h - 1.214) < 2e-3 and abs(1 / s0.q(0.0) - 2.786) < 5e-3 and abs(s0.f(0.0) / s0.q(0.0) - 0.9375) < 3e-3
    ok("B3  fits: Berti-Cardoso-Will (maximal errors reproduced, <= %.2f%%), Echeverria (%.1f%% on F, %.1f%% on Q)" % (worst, eF, eQ))
    # --- B4: ratios between modes
    rat = {}
    for key in MODES[1:]:
        s = SP[key]
        rf = s.Fv / s0.Fv
        rt = (s.Qv / s.Fv) / (s0.Qv / s0.Fv)
        rat[key] = (rf.min(), rf.max(), rt.min(), rt.max(), float(s.F(0.7) / s0.F(0.7)), float((s.Q(0.7) / s.F(0.7)) / (s0.Q(0.7) / s0.F(0.7))))
    assert rat[(-2, 3, 3, 0)][1] / rat[(-2, 3, 3, 0)][0] < 1.06 and rat[(-2, 4, 4, 0)][1] / rat[(-2, 4, 4, 0)][0] < 1.07 and rat[(-2, 2, 2, 1)][1] / rat[(-2, 2, 2, 1)][0] < 1.08
    assert rat[(-2, 2, 1, 0)][1] / rat[(-2, 2, 1, 0)][0] > 1.5
    s4 = SP[(-2, 4, 4, 0)]
    qr = 2 * s0.Fv / s4.Fv
    qd = 2 * (s0.Fv / s0.Qv) / (s4.Fv / s4.Qv)
    print("     quadratic mode 220x220 against (4,4,0): 2F_220/F_440 in [%.3f, %.3f] (%.3f at 0.7); damping rates ratio in [%.3f, %.3f]" % (qr.min(), qr.max(), 2 * s0.F(0.7) / s4.F(0.7), qd.min(), qd.max()))
    ok("B4  f_330/f_220 in [%.3f, %.3f], f_440/f_220 in [%.3f, %.3f], f_221/f_220 in [%.3f, %.3f], tau_221/tau_220 in [%.3f, %.3f] for 0 <= a/m <= 0.99"
       % (rat[(-2, 3, 3, 0)][0], rat[(-2, 3, 3, 0)][1], rat[(-2, 4, 4, 0)][0], rat[(-2, 4, 4, 0)][1], rat[(-2, 2, 2, 1)][0], rat[(-2, 2, 2, 1)][1], rat[(-2, 2, 2, 1)][2], rat[(-2, 2, 2, 1)][3]))
    # --- B5: propagation of the errors against the exact inversion
    err = 0.0
    for a in (0.2, 0.7, 0.9):
        w = s0.w(a)                                   # m = 1
        for (ef, et) in ((1e-4, 0.0), (0.0, 1e-4), (1e-4, -2e-4)):
            w2 = w.real * (1 + ef) + 1j * w.imag / (1 + et)
            m2, a2 = s0.invert(w2)
            da = (ef + et) / s0.q(a)
            dm = s0.f(a) * da - ef
            err = max(err, abs(a2 - a - da) / 1e-4, abs(m2 - 1 - dm) / 1e-4)
    assert err < 5e-3, err
    ok("B5  delta a = (df/f + dtau/tau)/(Q'/Q), dm/m = (F'/F) delta a - df/f against the exact inversion (relative error %.0e)" % err)
    # --- B6: orders of magnitude and worked example
    f220 = s0.F(0.7) / (2 * np.pi * M_SUN)
    tau220 = 2 * s0.Q(0.7) / s0.F(0.7) * M_SUN
    assert abs(f220 / 1e3 - 17.21) < 0.01 and abs(tau220 * 1e6 - 60.96) < 0.02 and abs(1 / (2 * np.pi * M_SUN) / 1e3 - 32.31) < 0.01
    ex = []
    for (f, tau, ef, et) in ((251.7, 4.09e-3, 0.02, 0.10), (247.0, 1 / 221.0, 6 / 247.0, 0.16)):
        w = 2 * np.pi * f - 1j / tau
        m_, a_ = s0.invert(w)
        da = (ef + et) / s0.q(a_)
        dm = abs(s0.f(a_) / s0.q(a_) - 1) * ef + s0.f(a_) / s0.q(a_) * et
        ex.append((f, tau * 1e3, np.pi * f * tau, a_, m_ * 1e3, m_ / M_SUN, da, dm * m_ / M_SUN))
        print("     f = %.1f Hz, tau = %.2f ms: Q = %.3f, a/m = %.3f, m = %.4f ms, M = %.1f M_sun; linear errors: delta a = %.3f, delta M = %.1f M_sun" % ex[-1])
    assert abs(ex[0][3] - 0.685) < 0.003 and abs(ex[0][5] - 67.5) < 0.2
    Qr = np.pi * 247.0 / 221.0
    print("     one mode with rho = 21, Q = %.2f: sigma_f/f = %.2f%%, sigma_gamma/gamma = %.2f%%; 90%% intervals (x 1.645): %.1f%%, %.1f%%; reported: +-%.1f%%, +%.0f%%/-%.0f%%"
          % (Qr, 100 / (Qr * 21), 100 * 2 / 21, 164.5 / (Qr * 21), 164.5 * 2 / 21, 100 * 6 / 247.0, 100 * 39 / 221.0, 100 * 32 / 221.0))
    ok("B6  f_220 = 17.21 kHz (M_sun/M), tau_220 = 60.96 mu s (M/M_sun) for a = 0.7 m; example: (251.7 Hz, 4.09 ms) -> a/m = %.3f, M(1+z) = %.1f M_sun" % (ex[0][3], ex[0][5]))
    # --- B7: tables and figures
    with open(os.path.join(GEN, 'rin_spec_table.tex'), 'w') as fh:
        for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99):
            Q = float(s0.Q(a))
            ra = np.sqrt(4 + 1 / Q**2) / s0.q(a)
            rm = np.sqrt((s0.f(a) / s0.q(a) - 1)**2 / Q**2 + 4 * (s0.f(a) / s0.q(a))**2)
            fh.write("$%s$ & $%.4f$ & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ \\\\\n" % (("%.2f" % a).rstrip('0').rstrip('.') if a > 0 else "0", s0.F(a), Q, s0.f(a), s0.q(a), ra, rm))
        fh.write("\\hline%\n")
    names = {(-2, 2, 2, 0): "(2,2,0)", (-2, 2, 2, 1): "(2,2,1)", (-2, 2, 2, 2): "(2,2,2)", (-2, 3, 3, 0): "(3,3,0)", (-2, 4, 4, 0): "(4,4,0)", (-2, 2, 1, 0): "(2,1,0)",
             (-2, 3, 2, 0): "(3,2,0)", (-2, 2, 0, 0): "(2,0,0)", (-2, 2, -2, 0): "(2,-2,0)"}
    with open(os.path.join(GEN, 'rin_spec_modes.tex'), 'w') as fh:
        for key in ((-2, 2, 2, 0), (-2, 2, 2, 1), (-2, 2, 2, 2), (-2, 3, 3, 0), (-2, 4, 4, 0), (-2, 2, 1, 0), (-2, 3, 2, 0), (-2, 2, 0, 0), (-2, 2, -2, 0)):
            s = SP[key]
            w = s.w(0.7)
            rf = s.Fv / s0.Fv
            rt = (s.Qv / s.Fv) / (s0.Qv / s0.Fv)
            fh.write("$%s$ & %s & $%.2f$ & $%.2f$ & $%.3f$ & $%.3f$ & $[%.3f,%.3f]$ & $[%.3f,%.3f]$ \\\\\n"
                     % (names[key], cfm(w), w.real / (2 * np.pi * M_SUN) / 1e3, 1e6 * M_SUN / abs(w.imag), s.Q(0.7), s.q(0.7), rf.min(), rf.max(), rt.min(), rt.max()))
        fh.write("\\hline%\n")

    def curve(xs, ys, color, style=''):
        return "\\draw[%s%s] %s;\n" % (color, (', ' + style) if style else '', " -- ".join("(%.3f,%.4f)" % (x, y) for x, y in zip(xs, ys)))
    cols = {(-2, 2, 2, 0): ('red', 'thick'), (-2, 2, 2, 1): ('red', 'dashed'), (-2, 3, 3, 0): ('blue', 'thick'), (-2, 4, 4, 0): ('green!50!black', 'thick'),
            (-2, 2, 1, 0): ('orange!90!black', 'thick'), (-2, 2, 0, 0): ('black', ''), (-2, 2, -2, 0): ('black', 'dotted')}
    with open(os.path.join(GEN, 'rin_spec_figF.tex'), 'w') as fa, open(os.path.join(GEN, 'rin_spec_figQ.tex'), 'w') as fb:
        for key, (c_, st) in cols.items():
            fa.write(curve(g, SP[key].Fv, c_, st))
            fb.write(curve(g, np.log10(SP[key].Qv), c_, st))
    a0 = 0.7
    xs = np.linspace(0.30, 0.95, 66)
    s1_, s3 = SP[(-2, 2, 2, 1)], SP[(-2, 3, 3, 0)]
    with open(os.path.join(GEN, 'rin_spec_plane.tex'), 'w') as fh:
        fh.write(curve(xs, s0.F(xs) / s0.F(a0), 'red', 'thick'))
        fh.write(curve(xs, (s0.Q(a0) / s0.F(a0)) * s0.F(xs) / s0.Q(xs), 'red', 'dashed'))
        fh.write(curve(xs, s3.F(xs) / s3.F(a0), 'blue', 'thick'))
        fh.write(curve(xs, (s1_.Q(a0) / s1_.F(a0)) * s1_.F(xs) / s1_.Q(xs), 'green!50!black', 'dashed'))
        fh.write(curve(xs, s3.F(xs) / (1.05 * s3.F(a0)), 'blue', 'dotted'))
    # slopes of the four curves at the fiducial point (d ln m / d abar)
    sl = (s0.f(a0), s0.f(a0) - s0.q(a0), s3.f(a0), s1_.f(a0) - s1_.q(a0))
    print("     slopes d ln m / d abar at a = 0.7 m of the curves f_220, tau_220, f_330, tau_221 = const: %.3f, %.3f, %.3f, %.3f" % sl)
    ok("B7  tables gen/rin_spec_table.tex, gen/rin_spec_modes.tex; figure files gen/rin_spec_figF.tex, gen/rin_spec_figQ.tex, gen/rin_spec_plane.tex")
    return SP, ex, rat


# =====================================================================================================================
def errors_two(SP, k0, k1, abar, ratio, phase, phase0=0.0):
    """rho x standard deviations of (ln f0, ln tau0, ln f1, ln tau1, abar, ln m, delta f1, delta tau1) for the two-mode signal;
    (m, abar) are deduced from the mode k0 and delta f1, delta tau1 are the relative deviations of the mode k1 from the Kerr values."""
    w0, w1 = SP[k0].w(abar), SP[k1].w(abar)
    As = [np.exp(-1j * phase0), ratio * np.exp(-1j * (phase0 + phase))]
    C = np.linalg.inv(rs.fisher_real([w0, w1], As))
    rho = np.sqrt(rs.snr2_real([w0, w1], As))
    J = np.zeros((4, 8))
    J[0, 2], J[1, 3], J[2, 6], J[3, 7] = 1 / w0.real, -1 / w0.imag, 1 / w1.real, -1 / w1.imag
    Cx = J @ C @ J.T
    f0, q0, f1, q1 = SP[k0].f(abar), SP[k0].q(abar), SP[k1].f(abar), SP[k1].q(abar)
    e = np.eye(4)
    da = (e[0] + e[1]) / q0
    dm = f0 * da - e[0]
    ddf = e[2] - ((f1 - f0) * da + e[0])
    ddt = e[3] - ((q1 - f1 + f0) * da - e[0])
    sd = lambda v: np.sqrt(v @ Cx @ v)
    crit_f = max(np.sqrt(C[2, 2]), np.sqrt(C[6, 6])) * rho / abs(w0.real - w1.real)
    crit_t = max(np.sqrt(C[3, 3]) / w0.imag**2, np.sqrt(C[7, 7]) / w1.imag**2) * rho / abs(1 / w0.imag - 1 / w1.imag)
    return rho * np.array([sd(e[0]), sd(e[1]), sd(e[2]), sd(e[3]), sd(da), sd(dm), sd(ddf), sd(ddt)]), (crit_f, crit_t)


def part_C(SP):
    print("C  measurement errors", flush=True)
    s0 = SP[(-2, 2, 2, 0)]
    phases = np.linspace(0, 2 * np.pi, 49)[:-1]
    phases0 = np.linspace(0, np.pi, 13)[:-1]            # phase of the first mode (the Fisher matrix is invariant under A -> -A)
    # --- C1: exact Fisher matrix of one mode against the large-Q limit; Echeverria's formulas
    rows, dev_e = [], 0.0
    for abar in (0.0, 0.3, 0.5, 0.7, 0.9, 0.98):
        w0 = s0.w(abar)
        Q, f0, q0 = w0.real / (2 * abs(w0.imag)), s0.f(abar), s0.q(abar)
        out = []
        for ph in phases:
            A = np.exp(-1j * ph)
            C = np.linalg.inv(rs.fisher_real([w0], [A]))
            rho = np.sqrt(rs.snr2_real([w0], [A]))
            J = np.zeros((2, 4))
            J[0, 2], J[1, 3] = 1 / w0.real, -1 / w0.imag
            Cx = J @ C @ J.T
            da = np.array([1 / q0, 1 / q0])
            dm = f0 * da - np.array([1, 0])
            out.append([rho * np.sqrt(Cx[0, 0]) * Q, rho * np.sqrt(Cx[1, 1]) / 2, rho * np.sqrt(da @ Cx @ da), rho * np.sqrt(dm @ Cx @ dm),
                        (da @ Cx @ dm) / np.sqrt((da @ Cx @ da) * (dm @ Cx @ dm)), rho * np.sqrt(C[0, 0] + C[1, 1]) / 2])
        out = np.array(out)
        la, lm = np.sqrt(4 + 1 / Q**2) / q0, np.sqrt((f0 / q0 - 1)**2 / Q**2 + 4 * (f0 / q0)**2)
        rows.append((abar, Q, out[:, 0].min(), out[:, 0].max(), out[:, 1].min(), out[:, 1].max(), out[:, 2].min(), out[:, 2].max(), la, out[:, 3].min(), out[:, 3].max(), lm,
                     out[:, 4].min(), out[:, 4].max()))
        print("     a = %.2f, Q = %.2f: Q rho sig_f/f in [%.2f, %.2f]; rho sig_tau/(2 tau) in [%.3f, %.3f]; rho sig_a in [%.3f, %.3f] (formula %.3f); rho sig_m/m in [%.3f, %.3f] (formula %.3f); corr(a, m) in [%.3f, %.3f]" % rows[-1])
        assert 0.8 < out[:, 0].min() and out[:, 0].max() < 1.3 and 0.99 < out[:, 1].min() and out[:, 1].max() < 1.13
        assert abs(np.mean(out[:, 2]) / la - 1) < 0.05 and abs(np.mean(out[:, 3]) / lm - 1) < 0.06 and out[:, 4].min() > 0.94
        if abar <= 0.9:
            ea, em = 5.9 * (1 - abar)**1.06, 2.2 * (1 - abar)**0.45
            dev_e = max(dev_e, abs(np.mean(out[:, 2]) / ea - 1), abs(np.mean(out[:, 3]) / em - 1))
    assert dev_e < 0.12, dev_e
    ok("C1  one mode, exact Fisher matrix: Q rho sigma_f/f in [0.8, 1.3], rho sigma_tau/tau in [2, 2.24]; errors on a and m within 6%% of the formulas; Echeverria's fits within %.0f%%" % (100 * dev_e))
    # --- C2: Monte Carlo simulation of the least-squares estimator (one mode, a = 0.7 m)
    w0 = s0.w(0.7)
    g0 = -w0.imag
    dt, T = 0.2, 150.0
    t = (np.arange(int(T / dt)) + 0.5) * dt
    A = np.exp(-1.0j)
    h = (A * np.exp(-1j * w0 * t)).real
    rho2_unit = rs.snr2_real([w0], [A])
    assert abs(2 * np.sum(h * h) * dt / rho2_unit - 1) < 1e-3
    Cf = np.linalg.inv(rs.fisher_real([w0], [A]))
    rng = np.random.default_rng(20261224)
    mc = []
    for rho in (100.0, 30.0, 15.0, 8.0):
        S = rho2_unit / rho**2
        sig = np.sqrt(S / (2 * dt))
        est = np.zeros((2000, 2))
        for i in range(2000):
            wf = rs.fit_one_real(t, h + sig * rng.standard_normal(len(t)), w0)[0]
            est[i] = wf.real, wf.imag
        sR, sI = est[:, 0].std(), est[:, 1].std()
        mc.append((rho, sR / np.sqrt(Cf[2, 2] * S), sI / np.sqrt(Cf[3, 3] * S), (est[:, 0].mean() - w0.real) / sR, (est[:, 1].mean() - w0.imag) / sI, sR * rho / (2 * g0), sI * rho / (2 * g0)))
        print("     rho = %5.1f: std(Re w)/Fisher = %.3f, std(Im w)/Fisher = %.3f; bias/std = %+.3f, %+.3f; std x rho/(2 gamma) = %.3f, %.3f" % mc[-1])
    assert all(abs(r[1] - 1) < 0.06 and abs(r[2] - 1) < 0.08 for r in mc[:3]) and mc[3][1] > 1.03 and mc[3][2] > 1.03 and all(abs(r[3]) < 0.1 and abs(r[4]) < 0.1 for r in mc)
    ok("C2  Monte Carlo (2000 realizations): scatter of the least-squares frequency = Fisher prediction within 8%% for rho >= 15; larger by %.0f%% and %.0f%% for rho = 8" % (100 * (mc[3][1] - 1), 100 * (mc[3][2] - 1)))
    # --- C3: two modes
    k0 = (-2, 2, 2, 0)
    cases = [((-2, 2, 2, 1), 0.5), ((-2, 2, 2, 1), 1.0), ((-2, 2, 2, 1), 2.0), ((-2, 3, 3, 0), 0.1), ((-2, 3, 3, 0), 0.2), ((-2, 3, 3, 0), 0.3), ((-2, 4, 4, 0), 0.05), ((-2, 4, 4, 0), 0.1)]
    names = {(-2, 2, 2, 1): "(2,2,1)", (-2, 3, 3, 0): "(3,3,0)", (-2, 4, 4, 0): "(4,4,0)"}
    two = {}
    lines = []
    for (k1, r) in cases:
        vals, crit = [], []
        for ph0 in phases0:
            for ph in phases[::2]:
                v, c = errors_two(SP, k0, k1, 0.7, r, ph, ph0)
                vals.append(v)
                crit.append(c)
        vals, crit = np.array(vals), np.array(crit)
        two[(k1, r)] = (vals.min(axis=0), vals.max(axis=0), crit.min(axis=0), crit.max(axis=0))
        rg = lambda i: "$%s$--$%s$" % (("%.1f" if vals[:, i].max() >= 9.95 else "%.2f") % vals[:, i].min(), ("%.1f" if vals[:, i].max() >= 9.95 else "%.2f") % vals[:, i].max())
        lines.append("$%s$ & $%.2f$ & %s & %s & %s & %s & %s & %s \\\\" % (names[k1], r, rg(0), rg(1), rg(4), rg(2), rg(3), rg(6)))
        if (k1, r) in (((-2, 2, 2, 1), 2.0), ((-2, 3, 3, 0), 0.3)):
            lines.append("\\hline")
        print("     220 + %s, ratio %.2f: rho x sig[f0, tau0, f1, tau1, a, m, delta f1, delta tau1] min: %s max: %s; rho_crit(f) in [%.0f, %.0f], rho_crit(tau) in [%.1f, %.1f]"
              % (names[k1], r, " ".join("%.2f" % x for x in vals.min(axis=0)), " ".join("%.2f" % x for x in vals.max(axis=0)), crit[:, 0].min(), crit[:, 0].max(), crit[:, 1].min(), crit[:, 1].max()))
    open(os.path.join(GEN, 'rin_spec_two.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    one_a = np.sqrt(4 + 1 / s0.Q(0.7)**2) / s0.q(0.7)
    t1 = two[((-2, 2, 2, 1), 1.0)]
    assert t1[0][4] > 2 * one_a and t1[1][4] < 8 * one_a and two[((-2, 3, 3, 0), 0.2)][1][4] < 1.7 * one_a
    assert t1[2][0] > 100 and t1[3][1] < 40
    ok("C3  two modes at a = 0.7 m: with a free overtone of equal amplitude, the error on a/m is %.1f to %.1f times that of one mode; table gen/rin_spec_two.tex" % (t1[0][4] / one_a, t1[1][4] / one_a))
    return rows, mc, two


# =====================================================================================================================
def part_D(SP):
    print("D  overtones", flush=True)
    W = {}
    for n in range(8):
        tr = kq.leaver_track(-2, 2, 2, n, SEED[(-2, 2, n)], a_end=0.7, targets=[0.7])
        W[(0.0, n)], W[(0.7, n)] = complex(tr[0][1]), complex(tr[-1][1])
    assert abs(W[(0.7, 0)] - SP[(-2, 2, 2, 0)].w(0.7)) < 1e-8 and abs(W[(0.7, 7)] - (0.4255 - 1.2871j)) < 2e-4
    print("     omega_22n (a = 0.7 m): " + " ".join("%.4f%+.4fi" % (W[(0.7, n)].real, W[(0.7, n)].imag) for n in range(8)))
    lines, tab = [], {}
    for a_ in (0.0, 0.7):
        for K in (1, 2, 3, 4, 6, 8):
            ws = [W[(a_, n)] for n in range(K)]
            amp = rs.amplification(ws)
            ampr = rs.amplification_real(ws)
            # closed form: a real signal is a sum of 2K complex exponentials (frequencies w_c and -conj(w_c)) in real noise
            wsa = np.array(ws)
            ampr_cf = np.array([amp[i] * np.prod(np.abs(wsa[i] + wsa) / np.abs(wsa[i] + np.conj(wsa))) for i in range(K)])
            assert np.allclose(ampr, ampr_cf, rtol=1e-6), (a_, K, ampr, ampr_cf)
            c = abs(rs.bias_coeff(ws, W[(a_, K)])) if K < 8 else None
            tab[(a_, K)] = (amp, c, ampr)
            print("     a = %.1f, K = %d: amplification %s; real data: %s; |P_a| %s" % (a_, K, " ".join("%.3g" % x for x in amp), " ".join("%.3g" % x for x in ampr),
                                                                                  " ".join("%.3g" % x for x in c) if c is not None else "-"))
            if a_ == 0.7:
                fmt = lambda x: ("$%.2f$" % x if x < 9.95 else ("$%.1f$" % x if x < 99.5 else ("$%.0f$" % x if x < 9999.5 else sci(x))))
                fmc = lambda x: ("$%.3f$" % x if x >= 0.0995 else sci(x))
                hil0, hilK = K, comb(2 * K - 2, K - 1)
                lines.append("$%d$ & %s & %s & %s & %s & %s & $%d$ & $%d$ & %s & %s & %s \\\\" % (
                    K, fmt(amp[0]), fmt(amp[1]) if K > 1 else "--", fmt(amp[-1]), fmt(ampr[0]), fmt(ampr[-1]), hil0, hilK,
                    fmc(c[0]) if c is not None else "--", fmc(c[-1]) if c is not None else "--", ("$%.1f$" % (K / 2.0)) if c is not None else "--"))
    open(os.path.join(GEN, 'rin_spec_cauchy.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    amp4, c4, ampr4 = tab[(0.7, 4)]
    # real data: the amplification factors are larger than those of the complex setting, especially for the overtones
    rat4, rat8 = ampr4 / amp4, tab[(0.7, 8)][2] / tab[(0.7, 8)][0]
    print("     real/complex amplification, K = 2: %s; K = 4: %s; K = 8: %s; quality factors of the overtones: %s" % (
        " ".join("%.2f" % x for x in tab[(0.7, 2)][2] / tab[(0.7, 2)][0]), " ".join("%.2f" % x for x in rat4), " ".join("%.3g" % x for x in rat8),
        " ".join("%.2f" % (W[(0.7, n)].real / (2 * abs(W[(0.7, n)].imag))) for n in range(8))))
    assert abs(tab[(0.7, 1)][2][0] - 1) < 0.02 and abs(rat4[0] - 1.18) < 0.02 and abs(rat4[3] - 2.97) < 0.05 and rat8.max() > 150 and tab[(0.7, 8)][2].max() > 1e6
    # bias of the fundamental mode by overtones beyond the first omitted one, and response to a transient at the start
    P0 = {K: [abs(rs.bias_coeff([W[(0.7, n)] for n in range(K)], W[(0.7, x)])[0]) for x in range(K, 8)] for K in (1, 2, 3, 4)}
    for K in P0:
        print("     K = %d: |P_0| for the omitted overtone n = %d, ..., 7: %s" % (K, K, " ".join("%.3f" % v for v in P0[K])))
    assert abs(P0[3][0] - 0.052) < 1e-3 and abs(P0[3][3] - 0.117) < 2e-3 and abs(P0[2][1] - 0.199) < 2e-3 and max(P0[4]) < 0.07
    tc = {K: rs.transient_coeff([W[(0.7, n)] for n in range(K)]) for K in (1, 2, 3, 4, 6)}
    g0_ = -W[(0.7, 0)].imag
    print("     |row sum of H^-1 for the fundamental mode| / (2 gamma_0): %s" % " ".join("K = %d: %.2f" % (K, abs(tc[K][0]) / (2 * g0_)) for K in tc))
    assert all(abs(abs(tc[K][0]) / (2 * g0_) / tab[(0.7, K)][0][0] - 1) < 1e-9 for K in tc)
    assert abs(amp4[0] - 3.88) < 0.02 and abs(amp4[3] - 18.2) < 0.2 and abs(c4[0] - 0.0147) < 2e-4 and abs(c4[3] - 1.96) < 0.02
    assert tab[(0.7, 8)][0][5] > 1e4 and tab[(0.7, 8)][0][0] < 8
    ok("D1  Kerr overtones (a = 0.7 m): amplification factors close to those of the Hilbert matrix (K = 4: %.2f, %.1f, %.1f, %.1f against 4, 20, 36, 20); real data: %.2f, %.1f, %.1f, %.1f; table gen/rin_spec_cauchy.tex"
       % (amp4[0], amp4[1], amp4[2], amp4[3], ampr4[0], ampr4[1], ampr4[2], ampr4[3]))
    # --- D2: bias of a one-mode fit due to the first overtone, as a function of the starting time (complex data, no noise)
    w0, w1 = W[(0.7, 0)], W[(0.7, 1)]
    g0 = -w0.imag
    tt = (np.arange(3000) + 0.5) * 0.05
    A1 = np.exp(-0.7j)
    rows = []
    for t0 in (0.0, 5.0, 10.0, 15.0, 20.0):
        sl = tt >= t0
        y = np.exp(-1j * w0 * tt[sl]) + A1 * np.exp(-1j * w1 * tt[sl])
        wf, _, _ = rs.fit_modes(tt[sl], y, [w0])
        form = rs.freq_bias_one_mode(w0, w1, A1 * np.exp(-1j * (w1 - w0) * tt[sl][0]))
        rows.append((t0, abs(wf[0] - w0) / g0, abs(form) / g0, abs(wf[0] - w0 - form) / abs(form)))
        print("     t0 = %4.1f m: |delta w_0|/gamma_0 = %.4f (first-order formula %.4f, relative difference %.2f)" % rows[-1])
    assert rows[0][3] < 0.35 and rows[2][3] < 0.1 and rows[4][3] < 0.03
    # accuracy of the first-order formula as a function of the amplitude ratio and of the relative phase
    acc = {}
    for ratio in (1.0, 0.2, 0.04):
        er = []
        for ph in np.linspace(0, 2 * np.pi, 13)[:-1]:
            Ax = ratio * np.exp(-1j * ph)
            wf, _, _ = rs.fit_modes(tt, np.exp(-1j * w0 * tt) + Ax * np.exp(-1j * w1 * tt), [w0])
            form = rs.freq_bias_one_mode(w0, w1, Ax * np.exp(-1j * (w1 - w0) * tt[0]))
            er.append(abs(wf[0] - w0 - form) / abs(form))
        acc[ratio] = (min(er), max(er))
        print("     amplitude ratio %.2f: relative error of the first-order formula for 12 relative phases: %.3f to %.3f" % (ratio, min(er), max(er)))
    assert 0.03 < acc[1.0][0] < 0.1 and 0.4 < acc[1.0][1] < 0.7 and acc[0.2][1] < 0.12 and acc[0.04][1] < 0.03
    b = np.sqrt(2) * g0 * abs(w1 - w0) / abs(w1 - np.conj(w0))**2
    b0 = np.sqrt(2) * (-W[(0.0, 0)].imag) * abs(W[(0.0, 1)] - W[(0.0, 0)]) / abs(W[(0.0, 1)] - np.conj(W[(0.0, 0)]))**2
    tau1 = -1 / w1.imag
    tmin = {rho: tau1 * np.log(b * rho) for rho in (14.0, 40.0, 200.0, 1000.0)}
    print("     |delta w_0| = %.4f gamma_0 x ratio; b = %.4f (a = 0: %.4f; equally spaced: %.4f); tau_1 = %.3f m; t0 > tau_1 ln(b r rho): %s" % (
        4 * g0 * abs(w1 - w0) / abs(w1 - np.conj(w0))**2, b, b0, np.sqrt(2) / 8, tau1, ", ".join("rho = %g: %.1f m" % (k_, v) for k_, v in tmin.items())))
    rem = {rho: rho * np.exp(-g0 * tmin[rho]) for rho in tmin}
    print("     ratio gamma_0/gamma_1 = %.4f; remaining signal-to-noise ratio at the minimal starting time: %s; (b)^(-g0/g1) = %.3f" % (
        g0 / (-w1.imag), ", ".join("%g: %.1f" % (k_, v) for k_, v in rem.items()), b**(-g0 / (-w1.imag))))
    assert abs(b - 0.177) < 2e-3 and abs(tmin[40.0] - 8.0) < 0.1 and abs(rem[40.0] - 21) < 0.5 and abs(rem[200.0] - 61) < 1 and abs(rem[1000.0] - 180) < 2
    # an overtone of equal amplitude: effect of a shift of the damping rate by gamma_0/2 on the inferred spin
    s0_ = SP[(-2, 2, 2, 0)]
    Q0 = float(s0_.Q(0.7))
    print("     Q_220(0.7) = %.3f; Q/1.5 = %.3f -> a = %.3f; 2Q = %.3f -> a = %.3f" % (Q0, Q0 / 1.5, brentq(lambda x: s0_.Q(x) - Q0 / 1.5, 0, 0.99), 2 * Q0, brentq(lambda x: s0_.Q(x) - 2 * Q0, 0, 0.99)))
    ok("D2  bias of a one-mode fit: first-order formula within %.0f%%-%.0f%% for equal amplitudes, %.0f%% for a ratio 0.2, %.0f%% for 0.04; minimal starting time tau_1 ln(%.3f r rho)"
       % (100 * acc[1.0][0], 100 * acc[1.0][1], 100 * acc[0.2][1], 100 * acc[0.04][1], b))
    return W, tab, rows, (b, tau1, tmin)


# =====================================================================================================================
EXP = dict(a=0.9, mz=2, xc=10.0, wd=6.0, xobs=40.0, T=250.0, tref=56.0, t1=130.0)
# complex amplitudes of the modes (2,2,n) and (2,-2,n)', n = 0..2, in chi_2 at t = 56 m, predicted from the initial data by the
# excitation coefficients [Eq. (e:rin:exp_prediction); computed with the functions of rin_check5.py, part E; their moduli are in
# the next-to-last column of Table "experiment" of Sec. "A numerical experiment"]
TRUE_AMP = dict(pro=(0.087061 - 0.077825j, -0.087050 - 0.259594j, -0.353159 - 0.012912j),
                mir=(0.041830 + 0.207754j, -0.063863 + 0.015199j, 0.001789 - 0.014273j))
DS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 18.0, 24.0)
NREAL = 1000                       # realizations of the noise for each configuration (statistical error on an rms: about 2.5%)
_E = {}


def kerr_freqs(m, a, K):
    sp_ = _E['spl']
    out = [(sp_[(2, n)][0](a) + 1j * sp_[(2, n)][1](a)) / m for n in range(K)]
    out += [(-sp_[(-2, n)][0](a) + 1j * sp_[(-2, n)][1](a)) / m for n in range(K)]
    return np.array(out)


def fit_kerr(tt, y, K, p0=(1.0, 0.85)):
    """Fit of y by the K first prograde modes (2,2,n) and the K first mirror modes of the scalar field on the Kerr black
    hole of parameters (m, a/m) [free], with free complex amplitudes."""
    def res(p):
        M = rs.design(kerr_freqs(p[0], p[1], K), tt)
        r = M @ np.linalg.lstsq(M, y, rcond=None)[0] - y
        return np.concatenate([r.real, r.imag])
    sol = least_squares(res, p0, bounds=([0.5, 0.31], [1.5, 0.989]), xtol=1e-13, ftol=1e-13, gtol=1e-13)
    M = rs.design(kerr_freqs(sol.x[0], sol.x[1], K), tt)
    c = np.linalg.lstsq(M, y, rcond=None)[0]
    return sol.x, c, np.linalg.norm(M @ c - y) / np.linalg.norm(y)


def mc_job(args):
    (rho, K, D, nreal, seed) = args
    ts, u = _E['ts'], _E['u']
    dt = ts[1] - ts[0]
    sl = (ts >= EXP['tref'] + D) & (ts <= EXP['t1'])
    tt, y = ts[sl], u[sl]
    sig = np.sqrt(_E['E0'] / (rho**2 * dt))               # S = 2 E0/rho^2, sigma^2 = S/(2 dt)
    x0, c0, _ = fit_kerr(tt, y, K)
    rng = np.random.default_rng(seed)
    est = np.array([fit_kerr(tt, y + sig * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y))), K, p0=x0)[0] for _ in range(nreal)])
    # linearized standard deviations from the Jacobian of the model with respect to (m, a, Re A, Im A)
    eps = 1e-6

    def model(p):
        return rs.design(kerr_freqs(p[0], p[1], K), tt) @ c0
    Jm = (model([x0[0] + eps, x0[1]]) - model([x0[0] - eps, x0[1]])) / (2 * eps)
    Ja = (model([x0[0], x0[1] + eps]) - model([x0[0], x0[1] - eps])) / (2 * eps)
    E = rs.design(kerr_freqs(x0[0], x0[1], K), tt)
    Jr = np.column_stack([Jm, Ja, E, 1j * E])
    Jr = np.concatenate([Jr.real, Jr.imag])
    cov = sig**2 * np.linalg.inv(Jr.T @ Jr)
    return (rho, K, D), dict(x0=x0, bias=est.mean(axis=0) - np.array([1.0, EXP['a']]), std=est.std(axis=0), rms=np.sqrt(np.mean((est - np.array([1.0, EXP['a']]))**2, axis=0)),
                             lin=np.sqrt(np.diag(cov)[:2]))


def save_cache(cache):
    cfile = os.environ.get('RIN7_CACHE')
    if cfile:
        pickle.dump(cache, open(cfile, 'wb'))


def setup_E(cache):
    if 'evol' in cache:
        ts, u = cache['evol']
    else:
        S = ks.ScalarBL(EXP['a'], EXP['mz'], nl=6, h=0.1)
        u0, p0 = np.zeros((len(S.x), 6)), np.zeros((len(S.x), 6))
        p0[:, 0] = ks.bump(S.x, EXP['xc'], EXP['wd'])
        ts, rec = S.evolve(u0, p0, EXP['T'], x_obs=(EXP['xobs'],), every=10)
        u = rec[:, 0, 0]
        cache['evol'] = (ts, u)
        save_cache(cache)
    ag = np.round(np.arange(0.30, 0.9901, 0.01), 4)
    spl = {}
    for (s, l, mz, n) in SCAL:
        w = track((s, l, mz, n))
        v = np.array([w[GRID.index(round(float(a), 6))] for a in ag])
        spl[(mz, n)] = (CubicSpline(ag, v.real), CubicSpline(ag, v.imag))
    dt = ts[1] - ts[0]
    sl0 = (ts >= EXP['tref']) & (ts <= EXP['t1'])
    _E.update(ts=ts, u=u, spl=spl, E0=np.sum(abs(u[sl0])**2) * dt)


def part_E(cache):
    print("E  spectroscopy of the numerical black hole (scalar field, a = 0.9 m)", flush=True)
    setup_E(cache)
    ts, u = _E['ts'], _E['u']
    dt = ts[1] - ts[0]
    assert abs(dt - 0.5) < 1e-12
    ok("E0  time evolution (h = 0.1 m, 6 harmonics): component chi_2 at r_* = 40 m, 0 <= t <= 250 m")
    sp0, spm = Spec((0, 2, 2, 0)), Spec((0, 2, -2, 0))
    wp, wm, wo = sp0.w(0.9), -np.conj(spm.w(0.9)), Spec((0, 2, 2, 1)).w(0.9)
    print("     exact frequencies (m = 1, a = 0.9): (2,2,0) %s, (2,-2,0)' %s, (2,2,1) %s" % (wp, wm, wo))
    assert abs(wp - (0.78164 - 0.06929j)) < 2e-5 and abs(wm - (-0.38780 - 0.09379j)) < 2e-5
    # --- E1: agnostic fits by two damped sinusoids
    agn = []
    for D in (2.0, 6.0, 10.0, 14.0, 24.0, 34.0):
        sl = (ts >= EXP['tref'] + D) & (ts <= EXP['t1'])
        tt, y = ts[sl], u[sl]
        ws, c, mis = rs.fit_modes(tt, y, rs.matrix_pencil(y, dt, 2))
        o = np.argsort(-ws.real)
        ws = ws[o]
        m_, a_ = sp0.invert(ws[0])
        wpred = -np.conj(spm.w(a_)) / m_
        agn.append((D, ws[0], ws[1], mis, m_, a_, ws[1].real / wpred.real - 1, wpred.imag / ws[1].imag - 1))
        print("     agnostic, t0 - 56 = %2d: w = %.5f%+.5fi, %.5f%+.5fi, residual %.1e -> m = %.4f, a = %.4f; mirror mode: delta f = %+.4f, delta tau = %+.4f"
              % (D, ws[0].real, ws[0].imag, ws[1].real, ws[1].imag, mis, m_, a_, agn[-1][6], agn[-1][7]))
    assert abs(agn[0][5] - 0.9) > 0.15 and abs(agn[-1][5] - 0.9) < 0.005 and abs(agn[-1][4] - 1) < 0.005 and abs(agn[0][6]) > 0.1 and abs(agn[-1][6]) < 0.01
    assert all(abs(agn[i + 1][5] - 0.9) < abs(agn[i][5] - 0.9) for i in range(len(agn) - 1))
    ok("E1  two free damped sinusoids: (m, a/m) = (%.3f, %.3f) for a fit starting 2 m after the arrival of the signal, (%.4f, %.4f) for 34 m" % (agn[0][4], agn[0][5], agn[-1][4], agn[-1][5]))
    # three free sinusoids: smaller bias of the fundamental frequency, larger scatter with noise (rho = 50 on [56 m, 130 m])
    rng = np.random.default_rng(5)
    sig = np.sqrt(_E['E0'] / (50.0**2 * dt))
    sl = (ts >= EXP['tref'] + 6) & (ts <= EXP['t1'])
    tt, y = ts[sl], u[sl]
    sc = {}
    for N_ in (2, 3):
        w0s, _, misN = rs.fit_modes(tt, y, rs.matrix_pencil(y, dt, N_))
        ref = w0s[np.argmin(abs(w0s - wp))]
        est = []
        for _ in range(100):
            wn, _, _ = rs.fit_modes(tt, y + sig * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y))), w0s)
            est.append(wn[np.argmin(abs(wn - ref))])
        sc[N_] = (ref, misN, np.sqrt(np.mean(abs(np.array(est) - ref)**2)), w0s)
        print("     %d free sinusoids, t0 - 56 = 6: noiseless fundamental %.4f%+.4fi (residual %.1e); rms scatter of this frequency for rho = 50: %.4f" % (N_, ref.real, ref.imag, misN, sc[N_][2]))
    assert 1.5 * sc[2][2] < sc[3][2] < 4 * sc[2][2] and abs(sc[3][0] - wp) < 0.2 * abs(sc[2][0] - wp)
    print("     bias of the fundamental frequency: %.4f (2 sinusoids), %.4f (3 sinusoids); ratio of the scatters: %.2f" % (abs(sc[2][0] - wp), abs(sc[3][0] - wp), sc[3][2] / sc[2][2]))
    w3 = sc[3][3]
    third = w3[np.argmax(-w3.imag)]
    print("     third sinusoid (noiseless, t0 - 56 = 6): %.4f%+.4fi; first prograde overtone: %.4f%+.4fi" % (third.real, third.imag, wo.real, wo.imag))
    assert abs(third - (0.692 - 0.254j)) < 3e-3 and abs(wo - (0.7777 - 0.2080j)) < 2e-4
    # one sinusoid alone does not describe the signal
    sl = (ts >= EXP['tref'] + 10) & (ts <= EXP['t1'])
    _, _, mis1 = rs.fit_modes(ts[sl], u[sl], [wp])
    assert mis1 > 0.3
    # --- E2: Kerr-constrained fits, no noise
    ker = {}
    for K in (1, 2, 3):
        for D in DS + (30.0,):
            sl = (ts >= EXP['tref'] + D) & (ts <= EXP['t1'])
            x, c, mis = fit_kerr(ts[sl], u[sl], K)
            ker[(K, D)] = (x, c, mis)
        print("     Kerr-constrained, K = %d: " % K + "; ".join("D = %g: (%.4f, %.4f)" % (D, ker[(K, D)][0][0], ker[(K, D)][0][1]) for D in DS))
    x3, c3, _ = ker[(3, 0.0)]
    x1, c1, _ = ker[(1, 0.0)]
    true = np.array(TRUE_AMP['pro'] + TRUE_AMP['mir'])
    # consistency of the reference amplitudes (moduli and phases): linear fit at the exact frequencies (4 modes per family and
    # a term t^-7 for the tail), started 8 m after the arrival of the signal and brought back to t = 56 m
    sl = (ts >= EXP['tref'] + 8) & (ts <= EXP['t1'])
    wex = np.array([Spec((0, 2, 2, n)).w(0.9) for n in range(3)] + [-np.conj(Spec((0, 2, -2, n)).w(0.9)) for n in range(3)])
    wex4 = np.concatenate([wex[:3], [0.760880 - 0.487290j], wex[3:], [-0.268199 - 0.751541j]])
    Mx = np.column_stack([rs.design(wex4, ts[sl]), (ts[sl] / 100.0)**(-7.0)])
    cx = np.linalg.lstsq(Mx, u[sl], rcond=None)[0][:8] * np.exp(1j * wex4 * 8.0)
    dref = abs(cx[[0, 1, 4]] / true[[0, 1, 3]] - 1)
    print("     reference amplitudes against a late linear fit: complex relative differences %.1e [(2,2,0)], %.1e [(2,2,1)], %.1e [(2,-2,0)']" % tuple(dref))
    assert dref[0] < 5e-3 and dref[2] < 5e-3 and dref[1] < 3e-2, dref
    cerr = abs(c3 / true - 1)                         # complex relative errors of the six fitted amplitudes
    merr = abs(c3) / abs(true)
    print("     K = 3, D = 0: |A_fit/A - 1| = %s; |A_fit|/|A| = %s  [order: (2,2,0), (2,2,1), (2,2,2), (2,-2,0)', (2,-2,1)', (2,-2,2)']"
          % (" ".join("%.2f" % v for v in cerr), " ".join("%.2f" % v for v in merr)))
    cerr1 = abs(c1 / true[[0, 3]] - 1)
    print("     K = 1, D = 0: |A_fit/A - 1| = %.2f, %.2f" % tuple(cerr1))
    c2 = ker[(2, 0.0)][1]
    cerr2 = abs(c2[[0, 2]] / true[[0, 3]] - 1)
    print("     K = 2, D = 0: |A_fit/A - 1| = %.2f, %.2f (fundamental modes)" % tuple(cerr2))
    assert 1.9 < cerr1[0] < 2.15 and 0.18 < cerr1[1] < 0.26 and 0.8 < cerr2[0] < 1.0
    assert abs(x3[1] - 0.9) < 0.006 and abs(x3[0] - 1) < 0.012 and abs(x1[1] - 0.9) > 0.08
    assert 0.15 < cerr[0] < 0.25 and 0.05 < cerr[3] < 0.13 and cerr[1] > 0.5 and cerr[2] > 0.8 and cerr[4] > 0.5 and cerr[5] > 2
    ok("E2  Kerr-constrained fits from t0 = 56 m: K = 1: (m, a) = (%.3f, %.3f); K = 3: (%.4f, %.4f), with complex amplitude errors %.0f%%, %.0f%% (fundamental modes) and %.0f%% to %.0f%% (overtones)"
       % (x1[0], x1[1], x3[0], x3[1], 100 * cerr[0], 100 * cerr[3], 100 * min(cerr[[1, 2, 4, 5]]), 100 * max(cerr[[1, 2, 4, 5]])))
    # --- E3: Monte Carlo with noise
    if 'mc' in cache:
        mc = cache['mc']
    else:
        jobs = [(rho, K, D, NREAL, 1000 * int(rho) + 100 * K + int(D)) for rho in (50.0, 200.0) for K in (1, 2, 3) for D in DS]
        with mproc.Pool(2) as pool:
            mc = dict(pool.map(mc_job, jobs, chunksize=1))
        cache['mc'] = mc
        save_cache(cache)
    best = {}
    for rho in (50.0, 200.0):
        for K in (1, 2, 3):
            rm = [(mc[(rho, K, D)]['rms'][1], D) for D in DS]
            best[(rho, K)] = min(rm)
            print("     rho = %g, K = %d: rms error on a/m: %s" % (rho, K, " ".join("%.4f" % r[0] for r in rm)))
            print("                      bias: %s" % " ".join("%+.4f" % mc[(rho, K, D)]['bias'][1] for D in DS))
            print("                      std:  %s  (linearized: %s)" % (" ".join("%.4f" % mc[(rho, K, D)]['std'][1] for D in DS), " ".join("%.4f" % mc[(rho, K, D)]['lin'][1] for D in DS)))
        print("     rho = %g: best rms error on a/m: K = 1: %.4f (D = %g), K = 2: %.4f (D = %g), K = 3: %.4f (D = %g)" % (rho, *best[(rho, 1)], *best[(rho, 2)], *best[(rho, 3)]))
    # linearized standard deviations (meaningful when the model fits the data: K >= 2)
    lin_ok = max(abs(mc[(200.0, K, D)]['std'][1] / mc[(200.0, K, D)]['lin'][1] - 1) for K in (2, 3) for D in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0))
    lin50 = max(abs(mc[(50.0, K, D)]['std'][1] / mc[(50.0, K, D)]['lin'][1] - 1) for K in (2, 3) for D in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0))
    print("     scatter against the linearized prediction, K >= 2, Delta <= 10 m: within %.0f%% for rho = 200, %.0f%% for rho = 50" % (100 * lin_ok, 100 * lin50))
    assert lin_ok < 0.2, lin_ok
    assert best[(200.0, 3)][0] < 0.65 * best[(200.0, 1)][0] and best[(200.0, 3)][1] <= 2 and best[(200.0, 1)][1] >= 10
    assert 0.8 < best[(50.0, 3)][0] / best[(50.0, 1)][0] < 1.05
    ok("E3  Monte Carlo (%d realizations): best rms error on a/m for rho = 200: %.4f (K = 1, t0 - 56 = %g), %.4f (K = 2), %.4f (K = 3, %g); for rho = 50: %.4f, %.4f, %.4f"
       % (NREAL, best[(200.0, 1)][0], best[(200.0, 1)][1], best[(200.0, 2)][0], best[(200.0, 3)][0], best[(200.0, 3)][1], best[(50.0, 1)][0], best[(50.0, 2)][0], best[(50.0, 3)][0]))
    # --- E4: table and figure
    lines = []
    agd = {r[0]: r for r in agn}
    for D in (2.0, 6.0, 10.0, 14.0, 24.0):
        r = agd[D]
        sg = lambda v: "$0.000$" if abs(v) < 5e-4 else "$%+.3f$" % v
        cells = ["$%d$" % D, "$%.3f$" % r[4], "$%.3f$" % r[5], sg(r[6]), sg(r[7])]
        for K in (1, 2, 3):
            cells += ["$%.3f$" % ker[(K, D)][0][0], "$%.3f$" % ker[(K, D)][0][1]]
        lines.append(" & ".join(cells) + " \\\\")
    r0 = ["$0$", "--", "--", "--", "--"]
    for K in (1, 2, 3):
        r0 += ["$%.3f$" % ker[(K, 0.0)][0][0], "$%.3f$" % ker[(K, 0.0)][0][1]]
    lines.insert(0, " & ".join(r0) + " \\\\")
    open(os.path.join(GEN, 'rin_spec_exp.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    cols = {1: 'blue', 2: 'green!50!black', 3: 'red'}
    with open(os.path.join(GEN, 'rin_spec_figMC.tex'), 'w') as fh:
        for ip, rho in enumerate((50.0, 200.0)):
            x0 = 0.0 if ip == 0 else 30.0
            for K in (1, 2, 3):
                pts = [(x0 + D, np.log10(mc[(rho, K, D)]['rms'][1])) for D in DS]
                fh.write("\\draw[%s, thick] %s;\n" % (cols[K], " -- ".join("(%.1f,%.3f)" % p for p in pts)))
                fh.write("".join("\\node[circle, fill=%s, inner sep=0.9pt] at (%.1f,%.3f) {};\n" % (cols[K], p[0], p[1]) for p in pts))
                ptb = [(x0 + D, np.log10(max(abs(ker[(K, D)][0][1] - EXP['a']), 1e-4))) for D in DS]
                fh.write("\\draw[%s, dashed] %s;\n" % (cols[K], " -- ".join("(%.1f,%.3f)" % p for p in ptb)))
    ok("E4  table gen/rin_spec_exp.tex and figure file gen/rin_spec_figMC.tex")
    return agn, ker, mc, best


# =====================================================================================================================
if __name__ == '__main__':
    cfile = os.environ.get('RIN7_CACHE')
    cache = pickle.load(open(cfile, 'rb')) if cfile and os.path.exists(cfile) else {}
    part_A()
    SP, ex, rat = part_B()
    part_C(SP)
    part_D(SP)
    part_E(cache)
    print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NOK[0], time.time() - T0))
