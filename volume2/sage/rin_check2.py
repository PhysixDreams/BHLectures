#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Section "Leaver's method for the Kerr black hole": checks, tables and figures.

 A. symbolic checks (SymPy): the differential equation obeyed by y(u), with R = e^{i w r} (r-r_-)^p (r-r_+)^sigma y(u),
    u = (r-r_+)/(r-r_-): coefficients B_0, B_1, B_2, C_0, C_1 (step-by-step expressions of the text and final forms);
    recurrence coefficients alpha_n, beta_n, gamma_n; Leaver's own coefficients (units 2m = 1); asymptotic ratio of the
    solutions of a recurrence with a double characteristic root; Laguerre generating function for the present parameters;
 B. numerical checks (mpmath, module kerr_qnm.py):
    B1  the series reproduces the Frobenius solution R^{H,in} (generic frequencies);
    B2  behaviour of the coefficients: dominant solution (generic frequency) and minimal solution (quasinormal frequency);
    B3  Laguerre polynomials with complex parameters: generating function, Perron's formula, comparison with d_n;
    B4  Leaver's criterion: the zeros of the continued fraction are the quasinormal frequencies of the definition
        (zeros of the Wronskian of R^in and R^up, computed along complex half-lines); summability of the d_n;
    B5  robustness of the double-precision solver (truncation index of the continued fraction, comparison with 30 digits);
    B6  a priori bound on the solutions of W'' + Q W = 0 along rays (lemma used in the proof of Leaver's criterion);
    B7  at a quasinormal frequency: y(u) is bounded on the closed unit disc and  R^{H,in} = e^{-i w r_+} d^{-p} (2m)^{2imw} (sum d_n) R^up;
 C. tables and figures of the spectrum (written to Notes2/gen/rin_*.tex), with the checks of the statements of the text.

Run:  python3 rin_check2.py        (about 4 min)
"""
import os
import sys
import time
import sympy as sp
import mpmath as mp
import numpy as np
import kerr_qnm as kq

T0 = time.time()
j = mp.mpc(0, 1)
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
u, w, lam, s, am, rp, rm, n = sp.symbols('u omega lambda s am r_p r_m n')        # am = a * m_z
I = sp.I
b = rp - rm
m = (rp + rm) / 2
a2 = rp * rm
q = (2 * m * rp * w - am) / b
qm = (2 * m * rm * w - am) / b
p = -s - 1 + 2 * I * m * w + I * q
sig = -s - I * q
X = b / (1 - u)                 # r - r_-
xp = b * u / (1 - u)            # r - r_+
r = rm + X
L = I * w + p / X + sig / xp
Lp = -p / X**2 - sig / xp**2
K = (r**2 + a2) * w - am
V = (K**2 - 2 * I * s * (r - m) * K) / (X * xp) + 4 * I * s * w * r - lam

# A1. coefficient of y': Delta (y_rr + 2 L y_r) + (s+1) Delta' y_r = u (1-u)^2 y_uu + (B0 + B1 u + B2 u^2) y_u
dudr = (1 - u)**2 / b
yf = sp.Function('y')(u)
yr = dudr * sp.diff(yf, u)
yrr = dudr * sp.diff(yr, u)
part = sp.expand(sp.simplify(X * xp * (yrr + 2 * L * yr) + (s + 1) * (X + xp) * yr))
B0, B1, B2 = 1 - s - 2 * I * q, -4 + 4 * I * m * w + 4 * I * q + 2 * I * w * b, s + 3 - 4 * I * m * w - 2 * I * q
target = u * (1 - u)**2 * sp.diff(yf, u, 2) + (B0 + B1 * u + B2 * u**2) * sp.diff(yf, u)
assert sp.simplify(part - sp.expand(target)) == 0
print("   A1. terms in y'' and y': u (1-u)^2 y'' + (B_0 + B_1 u + B_2 u^2) y' with the stated B_i: OK")

# A2. coefficient of y: C = Delta (L' + L^2) + (s+1) Delta' L + V = C_0 + C_1 u
Cc = sp.cancel(sp.together(X * xp * (Lp + L**2) + (s + 1) * (X + xp) * L + V))
num, den = sp.fraction(Cc)
P = sp.Poly(sp.expand(num), u)
assert P.degree() == 1 and not den.has(u)
C0 = sp.simplify(P.coeff_monomial(1) / den)
C1 = sp.simplify(P.coeff_monomial(u) / den)
C1_text = (s + 1 - 2 * I * q) * (1 - 4 * I * m * w)
C0_text = -lam - s - 1 + 2 * I * q + 2 * I * w * rp + 8 * w * rp * q
assert sp.simplify(C1 - C1_text) == 0 and sp.simplify(C0 - C0_text) == 0
# intermediate expressions of the text
C1_step = p * (p + s) + qm * (qm + I * s)
C0_step = (w**2 * (rm**2 + 2 * m * rm + 4 * m**2 + a2) - 2 * am * w - lam - I * w * b * (2 * p + 2 * s + 1) + sig**2 - sig + 2 * p * sig
           + (s + 1) * (p + 2 * sig) - qm * (qm + I * s))
assert sp.simplify(C1 - C1_step) == 0 and sp.simplify(C0 - C0_step) == 0
# the individual identities used in the text
Kp, Km = sp.simplify(K.subs(u, 0)), (rm**2 + a2) * w - am
assert sp.simplify(Kp - b * q) == 0 and sp.simplify(Km - b * qm) == 0 and sp.simplify(q - qm - 2 * m * w) == 0
assert sp.simplify(b * (sig**2 + s * sig) + Kp**2 / b - I * s * Kp) == 0                     # cancellation of the pole at r_+
rr = sp.Symbol('r')
Kr = (rr**2 + a2) * w - am
quo, rem = sp.div(sp.expand(Kr**2), sp.expand((rr - rp) * (rr - rm)), rr)
assert sp.simplify(quo - (w**2 * rr**2 + 2 * m * w**2 * rr + (4 * m**2 - a2) * w**2 + 2 * w * (w * a2 - am))) == 0
assert sp.simplify(p + sig + 2 * s + 1 - 2 * I * m * w) == 0                                  # cancellation of the terms linear in r
print("   A2. term in y: C_0 + C_1 u with C_0 = -lambda - s - 1 + 2iq + 2i omega r_+ + 8 omega r_+ q, C_1 = (s+1-2iq)(1-4im omega): OK")

# A3. recurrence coefficients
al = (n + 1) * (n + 1 - s - 2 * I * q)
be = -2 * n**2 - 2 * n + (2 * n + 1) * (2 * I * q + 2 * I * w * rp) - lam - s - 1 + 8 * w * rp * q
ga = (n - 4 * I * m * w) * (n + s - 2 * I * q)
assert sp.simplify(al - (n + 1) * (n + B0)) == 0
assert sp.simplify(be - (-2 * n * (n - 1) + B1 * n + C0)) == 0
assert sp.simplify(ga - ((n - 1) * (n - 2) + B2 * (n - 1) + C1)) == 0
assert sp.simplify(B0 + B1 + B2 - 2 * I * w * b) == 0
# Leaver's coefficients (units 2m = 1): r_+ = (1+bb)/2, r_- = (1-bb)/2
bb, A_, a_, mz_ = sp.symbols('b A a m_z')
subsL = {rp: (1 + bb) / 2, rm: (1 - bb) / 2}
Y = (w / 2 - a_ * mz_) / bb
c0L = 1 - s - I * w - 2 * I * Y
c1L = -4 + 2 * I * w * (2 + bb) + 4 * I * Y
c2L = s + 3 - 3 * I * w - 2 * I * Y
c3L = w**2 * (4 + 2 * bb - a_**2) - 2 * a_ * mz_ * w - s - 1 + (2 + bb) * I * w - A_ + (4 * w + 2 * I) * Y
c4L = s + 1 - 2 * w**2 - (2 * s + 3) * I * w - (4 * w + 2 * I) * Y
toL = lambda e: sp.simplify(e.subs(subsL).subs({am: a_ * mz_, lam: A_ - 2 * a_ * mz_ * w + a_**2 * w**2}).subs(a_**2, (1 - bb**2) / 4))
for ours, theirs in ((al, n**2 + (c0L + 1) * n + c0L), (be, -2 * n**2 + (c1L + 2) * n + c3L), (ga, n**2 + (c2L - 3) * n + c4L - c2L + 2)):
    assert sp.simplify(sp.expand(toL(ours) - theirs.subs(a_**2, (1 - bb**2) / 4))) == 0
print("   A3. alpha_n = (n+1)(n+1-s-2iq), beta_n, gamma_n = (n-4im omega)(n+s-2iq); agreement with Leaver's coefficients c_0..c_4 (2m = 1): OK")

# A4. asymptotic ratio: alpha_n = n^2 + a1 n + a0, beta_n = -2 n^2 + b1 n + b0, gamma_n = n^2 + g1 n + g0;
#     rho_n = d_{n+1}/d_n = 1 + c1 x + c2 x^2 + c3 x^3 + ..., x = n^{-1/2}:  c1^2 = -(a1 + b1 + g1), c2 = c1^2/2 + 1/4 - (a1 - g1)/2
x = sp.Symbol('x', positive=True)
a1, a0, b1, b0, g1, g0, c1, c3 = sp.symbols('a1 a0 b1 b0 g1 g0 c1 c3')
c2 = c1**2 / 2 + sp.Rational(1, 4) - (a1 - g1) / 2
nn = 1 / x**2
rho = lambda xx: 1 + c1 * xx + c2 * xx**2 + c3 * xx**3
xm = x / sp.sqrt(1 - x**2)                                    # (n-1)^{-1/2}
expr = (nn**2 + a1 * nn + a0) * rho(x) + (-2 * nn**2 + b1 * nn + b0) + (nn**2 + g1 * nn + g0) / rho(xm)
ser = sp.series(expr.subs(b1, -a1 - g1 - c1**2), x, 0, 0).removeO()         # terms x^-4 .. x^-1 must vanish
assert sp.simplify(ser) == 0
al_p, ga_p = sp.expand(al).coeff(n, 1), sp.expand(ga).coeff(n, 1)
assert sp.simplify(al_p - ga_p - (2 - 2 * s + 4 * I * m * w)) == 0
c2K = (-2 * I * w * b) / 2 + sp.Rational(1, 4) - (al_p - ga_p) / 2
assert sp.simplify(c2K - (s - sp.Rational(3, 4) - 2 * I * w * rp)) == 0
assert sp.simplify(c2K - (-2 * I * w * b) / 2 - (s - sp.Rational(3, 4) - 2 * I * m * w)) == 0
print("   A4. d_{n+1}/d_n = 1 +- c_1/sqrt(n) + c_2/n: c_1^2 = -2i omega (r_+-r_-), c_2 = s - 3/4 - 2i omega r_+, exponent kappa = s - 3/4 - 2im omega: OK")

# A5. Laguerre generating function with x_0 = 2 i omega b, alpha = 2s - 1 - 4 i m omega:
#     (1-u)^{-alpha-1} exp(-x_0 u/(1-u)) = (1-u)^{4 i m omega - 2s} exp(-2 i omega (r - r_+))
alp = 2 * s - 1 - 4 * I * m * w
x0 = 2 * I * w * b
assert sp.simplify(-alp - 1 - (4 * I * m * w - 2 * s)) == 0 and sp.simplify(-x0 * u / (1 - u) + 2 * I * w * xp) == 0
assert sp.simplify(alp / 2 - sp.Rational(1, 4) - (s - sp.Rational(3, 4) - 2 * I * m * w)) == 0
print("   A5. Laguerre generating function for x = 2i omega (r_+-r_-), alpha = 2s-1-4im omega is (1-u)^{4im omega-2s} e^{-2i omega (r-r_+)}: OK")

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical checks")
mp.mp.dps = 34
a7 = mp.mpf('0.7')


def dseq(sv, mzv, av, wv, lv, N):
    """Coefficients d_0..d_N of Leaver's series (forward recurrence, d_0 = 1)."""
    al_, be_, ga_, c1sq, c2_ = kq.leaver_coefficients(sv, mzv, av, wv, lv)
    d = [mp.mpc(1), -be_(0) / al_(0)]
    for k in range(1, N):
        d.append(-(be_(k) * d[k] + ga_(k) * d[k - 1]) / al_(k))
    return d, mp.sqrt(c1sq) if mp.re(mp.sqrt(c1sq)) > 0 else -mp.sqrt(c1sq), c2_


# B1. the series is the Frobenius solution
worst = 0
for (sv, wv, lv, mzv) in ((-2, mp.mpc('0.5', '-0.1'), mp.mpc('3', '0.2'), 2), (2, mp.mpc('0.6', '0.05'), mp.mpc('-1', '0.1'), 2),
                          (0, mp.mpc('-0.3', '-0.35'), mp.mpc('1.7', '0.4'), 1), (-1, mp.mpc('0.4', '0'), mp.mpc('2', '0'), -1),
                          (1, mp.mpc('0.45', '-0.2'), mp.mpc('1.3', '-0.3'), 1)):
    eq = kq.RadialC(sv, 1, a7, wv, mzv, lv)
    d, _, _ = dseq(sv, mzv, a7, wv, lv, 500)
    pv = -sv - 1 + 2 * j * wv + j * eq.q
    for xv in (mp.mpf('0.3'), mp.mpf('1.0')):
        rv = eq.rp + xv
        uv = xv / (rv - eq.rm)
        Rser = mp.exp(j * wv * rv) * (rv - eq.rm)**pv * xv**(-sv - j * eq.q) * sum(dn * uv**k for k, dn in enumerate(d))
        Rfro, _ = eq.frobenius(-sv - j * eq.q, xv)
        dev = abs(Rser / (mp.exp(j * wv * eq.rp) * eq.eps**pv * Rfro) - 1)
        worst = max(worst, dev)
        assert dev < mp.mpf(10)**(-25), (sv, wv, xv, dev)
print("   B1. e^{i w r} (r-r_-)^p (r-r_+)^{-s-iq} sum d_n u^n = e^{i w r_+} (r_+-r_-)^p R^{H,in} (5 cases, s = -2, ..., 2, 2 points): max deviation %s" % mp.nstr(worst, 3))

# B2. behaviour of the coefficients
sv, mzv, wv, lv = -2, 2, mp.mpc('0.5', '-0.1'), mp.mpc('3', '0.2')
d, c1v, c2v = dseq(sv, mzv, a7, wv, lv, 4100)
res = {}
for N in (1000, 4000):
    res[N] = abs(d[N + 1] / d[N] - (1 + c1v / mp.sqrt(N) + c2v / N)) * mp.mpf(N)**1.5
assert res[4000] < 2 * res[1000] and res[1000] < 50, res               # remainder O(n^{-3/2})
kap = sv - mp.mpf(3) / 4 - 2 * j * wv
t1, t2 = [d[N] / (mp.mpf(N)**kap * mp.exp(2 * c1v * mp.sqrt(N))) for N in (1000, 4000)]
assert abs(t2 / t1 - 1) < 0.1                                     # correction of relative order n^{-1/2}
# minimal solution at a quasinormal frequency (30-digit value)
mp.mp.dps = 30
w220, A220 = kq.leaver_qnm_mp(-2, 2, 2, a7, mp.mpc('0.5326', '-0.0808'))
mp.mp.dps = 34
l220 = A220 - 2 * a7 * 2 * w220 + (a7 * w220)**2
al_, be_, ga_, c1sq, c2q = kq.leaver_coefficients(-2, 2, a7, w220, l220)
c1q = mp.sqrt(c1sq) if mp.re(mp.sqrt(c1sq)) > 0 else -mp.sqrt(c1sq)
Nbig = 40000
Rb = 1 - c1q / mp.sqrt(Nbig) + c2q / Nbig
ratios = {}
for k in range(Nbig - 1, -1, -1):
    Rb = -ga_(k + 1) / (be_(k + 1) + al_(k + 1) * Rb)
    if k in (1000, 4000) or k < 1500:
        ratios[k] = Rb                                                # d_{k+1}/d_k for the minimal solution
res = {N: abs(ratios[N] - (1 - c1q / mp.sqrt(N) + c2q / N)) * mp.mpf(N)**1.5 for N in (1000, 4000)}
assert res[4000] < 2 * res[1000] and res[1000] < 50, res
assert abs(be_(0) + al_(0) * Rb) < mp.mpf(10)**(-20) * abs(be_(0))          # the continued-fraction equation holds
# forward recurrence at the quasinormal frequency: the coefficients decay like exp(-2 Re(c1) sqrt(n)) and are summable
dq = [mp.mpc(1), -be_(0) / al_(0)]
for k in range(1, 400):
    dq.append(-(be_(k) * dq[k] + ga_(k) * dq[k - 1]) / al_(k))
assert abs(dq[400]) < mp.mpf(10)**(-9) and abs(d[400]) > mp.mpf(10)**3
print("   B2. generic frequency: d_{n+1}/d_n = 1 + c_1/sqrt(n) + c_2/n + O(n^{-3/2}), d_n ~ n^kappa e^{2 c_1 sqrt(n)}; quasinormal frequency: minimal solution, ratio 1 - c_1/sqrt(n) + c_2/n, |d_400| = %s (generic: %s): OK"
      % (mp.nstr(abs(dq[400]), 3), mp.nstr(abs(d[400]), 3)))
sys.stdout.flush()

# B3. Laguerre polynomials with complex parameters
bv = 2 * mp.sqrt(1 - a7**2)
alv = 2 * sv - 1 - 4 * j * wv
x0v = 2 * j * wv * bv
Ln = [mp.mpc(1), 1 + alv - x0v]
for k in range(1, 4100):
    Ln.append(((2 * k + 1 + alv - x0v) * Ln[k] - (k + alv) * Ln[k - 1]) / (k + 1))
uu = mp.mpc('0.3', '0.25')
gf = sum(Ln[k] * uu**k for k in range(600))
assert abs(gf / ((1 - uu)**(-alv - 1) * mp.exp(-x0v * uu / (1 - uu))) - 1) < mp.mpf(10)**(-25)
perron = lambda N: mp.exp(x0v / 2) / (2 * mp.sqrt(mp.pi)) * (-x0v)**(-alv / 2 - mp.mpf(1) / 4) * mp.mpf(N)**(alv / 2 - mp.mpf(1) / 4) * mp.exp(2 * mp.sqrt(-x0v * N))
e1, e2 = [abs(Ln[N] / perron(N) - 1) for N in (1000, 4000)]
assert e1 < 0.3 and 0.4 < e2 / e1 < 0.6, (e1, e2)                   # relative error O(n^{-1/2})
assert abs(mp.sqrt(-x0v) - c1v) < mp.mpf(10)**(-25)
r1, r2 = d[1000] / Ln[1000], d[4000] / Ln[4000]
assert abs(r2 / r1 - 1) < 0.1
print("   B3. Laguerre generating function and Perron's formula for complex alpha and x (relative error %s at n = 1000, halved at n = 4000); d_n / L_n^(alpha)(x_0) -> const: OK" % mp.nstr(e1, 3))
sys.stdout.flush()

# B4. Leaver's criterion against the definition
mp.mp.dps = 30
cases = ((-2, 2, 2, 0, '0.7', mp.mpc('0.5326', '-0.0808')), (-2, 2, 2, 1, '0.7', mp.mpc('0.5211', '-0.2442')), (-2, 3, 3, 0, '0.9', mp.mpc('1.0', '-0.07')),
         (-2, 2, -1, 0, '0.5', mp.mpc('0.35', '-0.088')), (2, 2, 2, 0, '0.7', mp.mpc('0.5326', '-0.0808')), (0, 1, 1, 0, '0.5', mp.mpc('0.34', '-0.095')),
         (-1, 1, 1, 0, '0.9', mp.mpc('0.38', '-0.07')), (-2, 2, 2, 5, '0.95', mp.mpc('0.516', '-0.724')))
worst = 0
LV = {}
for (sv, l, mzv, nv, av, g) in cases:
    av = mp.mpf(av)
    if nv <= 1 and abs(sv) == 2 and mzv == 2 and l == 2:
        g0 = g
    wl, Al = kq.leaver_qnm_mp(sv, l, mzv, av, complex(kq.leaver_qnm(sv, l, mzv, float(av), complex(g), n=nv)[0]) if nv < 5 else g, n=nv)
    wd, Ad = kq.qnm(sv, l, mzv, av, wl * (1 + mp.mpf('1e-4')))
    dev = abs(wl - wd) + abs(Al - Ad)
    worst = max(worst, dev)
    LV[(sv, l, mzv, nv, float(av))] = wl
    assert dev < mp.mpf(10)**(-17), (sv, l, mzv, nv, av, wl, wd)
print("   B4. zeros of the continued fraction = zeros of the Wronskian of R^in and R^up (8 modes, s = -2, -1, 0, 2, n up to 5): max difference %s" % mp.nstr(worst, 3))
for key in LV:
    print("        %s: m omega = %s" % (key, mp.nstr(LV[key], 14)))
sys.stdout.flush()

# B5. robustness of the double-precision solver
#     (i) modes with Re(c1) not small: a fixed truncation index N = 500, 2000 or 8000 gives the same result
for (sv, l, mzv, nv, av) in ((-2, 2, 2, 0, 0.7), (-2, 2, 2, 1, 0.7), (-2, 3, 3, 0, 0.9), (0, 1, 1, 0, 0.5), (-2, 2, 2, 5, 0.95)):
    ref = LV[(sv, l, mzv, nv, av)]
    for depth in (500, 2000, 8000):
        wdp = kq.leaver_qnm(sv, l, mzv, av, complex(ref) * (1 + 1e-3), n=nv, depth=depth, adaptive=False)[0]
        assert abs(wdp - complex(ref)) < 2e-12, (sv, l, mzv, nv, av, depth, wdp)
    assert abs(kq.leaver_qnm(sv, l, mzv, av, complex(ref) * (1 + 1e-3), n=nv)[0] - complex(ref)) < 2e-12
#     (ii) modes with a small Re(c1) (high overtones close to the imaginary axis, or a close to m): the error of a fixed N is
#          damped only as exp(-4 Re(c1) sqrt(N)); the adaptive choice N >= [(16 ln 10 + 7)/(4 Re c1)]^2 of kerr_qnm.leaver_depth cures this
slow = []
w7 = [kq.leaver_qnm(-2, 2, 2, 0.0, 0.0928 - 1.7038j, n=7, depth=N, adaptive=False)[0] for N in (500, 2000, 8000, 400000)]
w7a = kq.leaver_qnm(-2, 2, 2, 0.0, 0.0928 - 1.7038j, n=7)[0]
slow.append(("(2,2,7), a = 0", [abs(w - w7[-1]) for w in w7[:3]], abs(w7a - w7[-1])))
assert 1e-7 < abs(w7[0] - w7[-1]) < 1e-5 and 1e-10 < abs(w7[1] - w7[-1]) < 1e-8 and abs(w7a - w7[-1]) < 1e-12
t5 = kq.leaver_track(-2, 2, 2, 5, 0.1693 - 1.1956j, a_end=0.9999)
w5x, A5x = t5[-1][1], t5[-1][2]
w5 = [kq.leaver_qnm(-2, 2, 2, 0.9999, w5x, n=5, A0=A5x, depth=N, adaptive=False)[0] for N in (500, 2000, 8000, 1000000)]
slow.append(("(2,2,5), a = 0.9999 m", [abs(w - w5[-1]) for w in w5[:3]], abs(w5x - w5[-1])))
assert 1e-4 < abs(w5[0] - w5[-1]) < 1e-2 and 1e-7 < abs(w5[1] - w5[-1]) < 1e-5 and abs(w5[2] - w5[-1]) < 1e-10 and abs(w5x - w5[-1]) < 1e-11
ts = kq.leaver_track(0, 0, 0, 0, 0.1105 - 0.1049j, a_end=0.999)
wsx, Asx = ts[-1][1], ts[-1][2]
wsc = [kq.leaver_qnm(0, 0, 0, 0.999, wsx, n=0, A0=Asx, depth=N, adaptive=False)[0] for N in (500, 2000, 8000, 400000)]
slow.append(("s = 0, (0,0,0), a = 0.999 m", [abs(w - wsc[-1]) for w in wsc[:3]], abs(wsx - wsc[-1])))
assert 1e-7 < abs(wsc[0] - wsc[-1]) < 1e-5 and 1e-10 < abs(wsc[1] - wsc[-1]) < 1e-9 and abs(wsx - wsc[-1]) < 1e-11
c1_7 = complex(-2j * w7[-1] * 2)**0.5
c1_5 = complex(-2j * w5[-1] * 2 * (1 - 0.9999**2)**0.5)**0.5
c1_s = complex(-2j * wsc[-1] * 2 * (1 - 0.999**2)**0.5)**0.5
print("   B5. double precision: (i) 5 modes, fixed N = 500/2000/8000 and adaptive N: agreement with the 30-digit values to 2e-12;")
for (name, errs, erra), c1x in zip(slow, (c1_7, c1_5, c1_s)):
    print("        (ii) %s, Re c_1 = %.3f: error %.1e (N = 500), %.1e (N = 2000), %.1e (N = 8000); adaptive N = %d: %.1e"
          % (name, abs(c1x.real), errs[0], errs[1], errs[2], kq.leaver_depth(abs(c1x.real), 16, 2000), erra))
sys.stdout.flush()

# B6. a priori bound (Lemma "a priori bound along the rays"): if |r (Q - w^2)| <= c_Q for |r| >= r_1, every solution of W'' + Q W = 0 obeys
#     |W(tau e^{i theta})| <= M_theta (tau/r_1)^{c_Q/|w|} exp(|Im(w e^{i theta})| (tau - r_1)),  M_theta = |W| + |W'|/|w| at r_1 e^{i theta}
mp.mp.dps = 25
r1v = mp.mpf(6)
worst6, nb6, info6 = 0, 0, []
for (sv, mzv, wv, lv) in ((-2, 2, mp.mpc('0.5', '-0.1'), mp.mpc('3', '0.2')), (0, 1, mp.mpc('0.5', '0.3'), mp.mpc('2', '-0.3')), (2, 2, mp.mpc('-0.6', '-0.2'), mp.mpc('-1', '0.5'))):
    eq = kq.RadialC(sv, 1, a7, wv, mzv, lv)

    def Qteuk(r):
        D = eq.Delta(r)
        K = (r * r + a7 * a7) * wv - a7 * mzv
        return (K * K - 2 * j * sv * (r - 1) * K) / D**2 + (4 * j * sv * wv * r - lv - sv - 1) / D + (1 - sv * sv) * (r - 1)**2 / D**2

    # r (Q - w^2) is holomorphic for |r| >= r_1, infinity included: its modulus is maximal on the circle |r| = r_1
    cQ = max(abs(r1v * mp.exp(j * t) * (Qteuk(r1v * mp.exp(j * t)) - wv * wv)) for t in mp.linspace(-mp.pi, mp.pi, 721))
    assert abs(cQ - max(abs(r1v * mp.exp(j * t) * (Qteuk(r1v * mp.exp(j * t)) - wv * wv)) for t in mp.linspace(-mp.pi, mp.pi, 1441))) < 1e-4 * cQ
    cQ *= mp.mpf('1.001')
    assert all(abs(rr * (Qteuk(rr) - wv * wv)) <= cQ for rr in (mp.mpc(7, 3), mp.mpc(-20, 1), mp.mpc(0, 100), mp.mpc(300, -200)))
    kexp = cQ / abs(wv)
    info6.append("c_Q = %s, b_Q = %s" % (mp.nstr(cQ, 3), mp.nstr(kexp, 3)))
    sqD = lambda r: r**(sv + 1) * ((1 - eq.rp / r) * (1 - eq.rm / r))**(mp.mpf(sv + 1) / 2)     # Delta^{(s+1)/2}, holomorphic for |r| > r_+
    x0 = eq.eps / 4
    Rh, dRh = eq.frobenius(-sv - j * eq.q, x0)
    for (c_in, c_gen) in ((1, 0), (1, mp.mpc('0.3', '-2'))):                 # R^{H,in}, and another solution (different data at r_+ + x0)
        for th in (-mp.pi / 2, -mp.pi / 3, -mp.pi / 6, mp.mpf(0), mp.pi / 8, mp.pi / 4, mp.pi / 2):
            e = mp.exp(j * th)
            Rv, dRv = eq.path(eq.rp + x0, c_in * Rh, c_in * dRh + c_gen * Rh, r1v * e)
            W0 = sqD(r1v * e) * Rv
            dW0 = sqD(r1v * e) * (dRv + mp.mpf(sv + 1) / 2 * (2 * r1v * e - 2) / eq.Delta(r1v * e) * Rv)
            M0 = abs(W0) + abs(dW0) / abs(wv)
            mu = abs(mp.im(wv * e))
            rprev = r1v * e
            for tau in (mp.mpf('6.2'), mp.mpf('6.5'), 7, 8, 10, 20, 40, 80):
                Rv, dRv = eq.path(rprev, Rv, dRv, tau * e)
                rprev = tau * e
                ratio = abs(sqD(rprev) * Rv) / (M0 * (tau / r1v)**kexp * mp.exp(mu * (tau - r1v)))
                worst6 = max(worst6, ratio)
                nb6 += 1
                assert ratio <= 1, (sv, th, tau, ratio)
print("   B6. a priori bound |W| <= M (|r|/r_1)^{b_Q} e^{|mu| (|r| - r_1)} along 7 rays, 2 solutions, 3 sets of parameters (%s): %d points, largest ratio lhs/rhs = %s: OK"
      % ("; ".join(info6), nb6, mp.nstr(worst6, 3)))
sys.stdout.flush()

# B7. at the quasinormal pair (w220, A220): y is bounded on the closed disc, and the sum of the d_n gives the factor between R^{H,in} and R^up
mp.mp.dps = 34
eqq = kq.RadialC(-2, 1, a7, w220, 2, l220)
dfw = dq                                                                  # forward recurrence (the admixture of the dominant solution,
dq = [mp.mpc(1)]                                                          # of order 1e-30, is amplified); minimal solution from the backward ratios:
for k in range(0, 1400):
    dq.append(dq[k] * ratios[k])
assert all(abs(dfw[k] - dq[k]) < mp.mpf(10)**(-10) * abs(dq[k]) for k in range(0, 100))
assert abs(dq[1400]) < mp.mpf(10)**(-25)
dmax = max(abs(x) for x in dq[:1400])
assert dmax < 100                                                         # bounded sequence (in fact summable)
ysum = lambda uv: sum(dn * uv**k for k, dn in enumerate(dq[:1400]))
ymax = max(abs(ysum(mp.exp(j * t))) for t in mp.linspace(0, 2 * mp.pi, 201))
y1 = ysum(mp.mpf(1))
pq = 1 + 2 * j * w220 + j * eqq.q                                         # p = -s - 1 + 2 i m w + i q with s = -2
rc = eqq.rp + 1
Rfro, _ = eqq.frobenius(2 - j * eqq.q, mp.mpf(1))
Rup, _ = eqq.up_at(rc)
fac = mp.exp(-j * w220 * eqq.rp) * eqq.eps**(-pq) * mp.mpf(2)**(2 * j * w220) * y1
dev7 = abs(Rfro / (fac * Rup) - 1)
assert dev7 < mp.mpf(10)**(-18), dev7
print("   B7. quasinormal pair (2,2,0), a = 0.7 m: max |y| on |u| = 1 is %s, y(1) = sum d_n = %s; R^{H,in} = e^{-i w r_+} d^{-p} (2m)^{2imw} y(1) R^up: relative deviation %s"
      % (mp.nstr(ymax, 4), mp.nstr(y1, 8), mp.nstr(dev7, 3)))
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------------------------
print("C. spectrum: tables and figures")
ALIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
SEED = {(-2, 2, 0): 0.3737 - 0.0890j, (-2, 2, 1): 0.3467 - 0.2739j, (-2, 2, 2): 0.3011 - 0.4783j, (-2, 2, 3): 0.2515 - 0.7051j, (-2, 2, 4): 0.2075 - 0.9468j,
        (-2, 2, 5): 0.1693 - 1.1956j, (-2, 2, 6): 0.1333 - 1.4479j, (-2, 2, 7): 0.0928 - 1.7038j,
        (-2, 3, 0): 0.5994 - 0.0927j, (-2, 4, 0): 0.8092 - 0.0942j,
        (0, 0, 0): 0.1105 - 0.1049j, (0, 1, 0): 0.2929 - 0.0977j, (0, 2, 0): 0.4836 - 0.0968j, (-1, 1, 0): 0.2483 - 0.0925j, (-1, 2, 0): 0.4576 - 0.0950j}
TR = {}


def track(sv, l, mzv, nv, a_end=0.9999):
    key = (sv, l, mzv, nv)
    if key not in TR:
        TR[key] = kq.leaver_track(sv, l, mzv, nv, SEED[(sv, l, nv)], a_end=a_end, targets=ALIST + [0.9999])
    return TR[key]


def at(sv, l, mzv, nv, av):
    for (a_, w_, A_) in track(sv, l, mzv, nv):
        if abs(a_ - av) < 1e-12:
            return w_
    raise KeyError(av)


fmt = lambda z: "$%.6f %s %.6f\\,\\mathrm{i}$" % (z.real, '-' if z.imag < 0 else '+', abs(z.imag))
fmt5 = lambda z: "$%.5f %s %.5f\\,\\mathrm{i}$" % (z.real, '-' if z.imag < 0 else '+', abs(z.imag))
aname = lambda av: ("%.3f" % av).rstrip('0').rstrip('.') if av not in (0.0,) else "0"

# table 1: s = -2, l = m = 2, n = 0, 1, 2
with open(os.path.join(GEN, 'rin_table_22n.tex'), 'w') as fh:
    for av in ALIST:
        fh.write("$%s$ & %s & %s & %s \\\\\n" % (aname(av), fmt(at(-2, 2, 2, 0, av)), fmt(at(-2, 2, 2, 1, av)), fmt(at(-2, 2, 2, 2, av))))
    fh.write("\\hline%\n")
# table 2: s = -2, l = 2, n = 0, m = 1, 0, -1, -2
with open(os.path.join(GEN, 'rin_table_l2.tex'), 'w') as fh:
    for av in ALIST:
        fh.write("$%s$ & %s \\\\\n" % (aname(av), " & ".join(fmt5(at(-2, 2, mzv, 0, av)) for mzv in (1, 0, -1, -2))))
    fh.write("\\hline%\n")
# table 3: s = -2: (3,3,0), (3,2,0), (4,4,0);  table 4: s = 0: (0,0,0), (1,1,0), (2,2,0); s = -1: (1,1,0)
ALIST2 = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
with open(os.path.join(GEN, 'rin_table_l34.tex'), 'w') as fh:
    for av in ALIST2:
        fh.write("$%s$ & %s & %s & %s \\\\\n" % (aname(av), fmt(at(-2, 3, 3, 0, av)), fmt(at(-2, 3, 2, 0, av)), fmt(at(-2, 4, 4, 0, av))))
    fh.write("\\hline%\n")
with open(os.path.join(GEN, 'rin_table_s01.tex'), 'w') as fh:
    for av in ALIST2:
        fh.write("$%s$ & %s \\\\\n" % (aname(av), " & ".join(fmt5(at(sv, l, mzv, 0, av)) for (sv, l, mzv) in ((0, 0, 0), (0, 1, 1), (0, 2, 2), (-1, 1, 1)))))
    fh.write("\\hline%\n")
print("   tables written  (%.0f s)" % (time.time() - T0))
sys.stdout.flush()

# checks of the tabulated values against 30-digit computations (a sample) and against well-known published values
mp.mp.dps = 30
for (sv, l, mzv, nv, av) in ((-2, 2, 2, 0, 0.9), (-2, 2, 2, 2, 0.6), (-2, 2, 0, 0, 0.8), (-2, 2, -2, 0, 0.99), (-2, 3, 2, 0, 0.95), (-2, 4, 4, 0, 0.7), (0, 0, 0, 0, 0.9), (-1, 1, 1, 0, 0.6), (-2, 2, 2, 1, 0.999)):
    wdp = at(sv, l, mzv, nv, av)
    wmp, _ = kq.leaver_qnm_mp(sv, l, mzv, mp.mpf(str(av)), wdp, n=nv)
    assert abs(wmp - wdp) < 5e-12, (sv, l, mzv, nv, av, wdp, wmp)
assert abs(at(-2, 2, 2, 0, 0.9) - (0.671614 - 0.064869j)) < 2e-6 and abs(at(-2, 2, 2, 0, 0.5) - (0.464123 - 0.085639j)) < 2e-6
assert abs(at(0, 0, 0, 0, 0.0) - (0.110455 - 0.104896j)) < 2e-6 and abs(at(-1, 1, 1, 0, 0.0) - (0.248263 - 0.092488j)) < 2e-6
assert abs(at(-2, 3, 3, 0, 0.0) - (0.599443 - 0.092703j)) < 2e-6 and abs(at(-2, 4, 4, 0, 0.0) - (0.809178 - 0.094164j)) < 2e-6

# statements of the text
w0 = {av: at(-2, 2, 2, 0, av) for av in ALIST + [0.9999]}
Qf = {av: w0[av].real / (2 * abs(w0[av].imag)) for av in w0}
print("   quality factor of the mode (2,2,0): " + ", ".join("a=%s: %.2f" % (aname(av), Qf[av]) for av in (0.0, 0.7, 0.9, 0.99, 0.999)))
assert all(w0[ALIST[i + 1]].real > w0[ALIST[i]].real and abs(w0[ALIST[i + 1]].imag) < abs(w0[ALIST[i]].imag) for i in range(len(ALIST) - 1))
# near extremality: overtones of l = m = 2
ext = {nv: at(-2, 2, 2, nv, 0.9999) for nv in range(8)}
rat = {nv: ext[nv].imag / ext[0].imag for nv in range(8)}
print("   a = 0.9999 m, l = m = 2: m omega_n = " + ", ".join("%d: %.5f%+.5fi" % (nv, ext[nv].real, ext[nv].imag) for nv in range(8)))
print("        Im omega_n / Im omega_0 = " + ", ".join("%d: %.3f" % (nv, rat[nv]) for nv in range(8)))
for nv, expd in ((1, 3), (2, 5), (3, 7), (4, 9), (6, 11), (7, 13)):
    assert abs(rat[nv] - expd) < 0.01 and abs(ext[nv].real - ext[0].real) < 2e-5
assert abs(ext[5] - (0.5035 - 0.7074j)) < 2e-4
# closest approach of the overtones 5 and 6
t5, t6 = track(-2, 2, 2, 5), track(-2, 2, 2, 6)
grid = np.linspace(0.80, 0.98, 361)
interp = lambda tr, av: np.interp(av, [p_[0] for p_ in tr], [p_[1].real for p_ in tr]) + 1j * np.interp(av, [p_[0] for p_ in tr], [p_[1].imag for p_ in tr])
dist = [abs(interp(t5, av) - interp(t6, av)) for av in grid]
imin = int(np.argmin(dist))
print("   overtones 5 and 6 of l = m = 2: minimal distance %.4f/m at a = %.3f m (omega_5 = %.4f%+.4fi, omega_6 = %.4f%+.4fi)"
      % (dist[imin], grid[imin], interp(t5, grid[imin]).real, interp(t5, grid[imin]).imag, interp(t6, grid[imin]).real, interp(t6, grid[imin]).imag))
# other modes at a = 0.9999
for key in ((-2, 2, 1, 0), (-2, 2, 0, 0), (-2, 2, -1, 0), (-2, 2, -2, 0), (-2, 3, 3, 0), (-2, 3, 2, 0), (-2, 4, 4, 0), (0, 0, 0, 0), (0, 1, 1, 0), (0, 2, 2, 0), (-1, 1, 1, 0)):
    z = at(*key, 0.9999)
    print("        a = 0.9999 m, (s,l,m,n) = %s: m omega = %.5f%+.5fi" % (key, z.real, z.imag))
sys.stdout.flush()

# further statements of the text
# steps of the damping rates of the overtones at a = 0
sch = [at(-2, 2, 2, nv, 0.0) for nv in range(8)]
steps = [sch[nv].imag - sch[nv + 1].imag for nv in range(7)]
assert abs(steps[0] - 0.185) < 1e-3 and abs(steps[-1] - 0.256) < 1e-3 and all(steps[i + 1] > steps[i] for i in range(6))
print("   a = 0: steps of the damping rates of the overtones l = 2: " + ", ".join("%.3f" % x for x in steps))
# dependence on the spin weight: scalar versus gravitational l = m = 2
for av, pc in ((0.0, 29), (0.7, 23), (0.999, 2)):
    assert abs(100 * (at(0, 2, 2, 0, av).real / at(-2, 2, 2, 0, av).real - 1) - pc) < 0.6
# l = 2, m = 1: the overtones n = 0, 1 keep a finite damping rate when a -> m (damped modes), the next ones tend to m Omega_H = 1/2
b21 = {nv: track(-2, 2, 1, nv)[-1][1] for nv in range(0, 8)}
print("   a = 0.9999 m, (l,m) = (2,1): m omega_n = " + ", ".join("%d: %.5f%+.5fi" % (nv, b21[nv].real, b21[nv].imag) for nv in b21))
assert abs(b21[0] - (0.58135 - 0.03835j)) < 2e-5 and abs(b21[1] - (0.53894 - 0.11873j)) < 2e-5
kap4 = (1 - 0.9999**2)**0.5 / (2 * (1 + (1 - 0.9999**2)**0.5))
for nv in (2, 3, 4, 5, 6, 7):
    assert abs(b21[nv].real - 0.5) < 2e-3 and abs(b21[nv].imag / kap4 + (nv - 2 + 2.45)) < 0.15    # equidistant, spacing kappa
t211 = track(-2, 2, 1, 1)
amax211 = max(t211, key=lambda p_: p_[1].real)
print("        Re(omega_211) is maximal at a = %.4f m: m omega = %.4f%+.4fi" % (amax211[0], amax211[1].real, amax211[1].imag))
assert 0.98 < amax211[0] < 0.99 and amax211[1].real > b21[1].real + 0.005
# approach to the extremal limit: (omega - m Omega_H)/kappa for 1 - a/m = 1e-5, 1e-6


def horizon(av):
    rp = 1 + (1 - av * av)**0.5
    return av / (2 * rp), (1 - av * av)**0.5 / (2 * rp)


NE = {}
for key in ((-2, 2, 2, 0), (-2, 3, 3, 0), (-2, 4, 4, 0), (0, 2, 2, 0), (0, 1, 1, 0), (-1, 1, 1, 0), (-2, 2, 1, 0), (-2, 3, 2, 0), (-2, 2, 2, 5)):
    tg = (1 - 1e-5, 1 - 1e-6)
    tr = kq.leaver_track(key[0], key[1], key[2], key[3], SEED[(key[0], key[1], key[3])], a_end=1 - 1e-6, targets=tg)
    NE[key] = [w_ for (a_, w_, A_) in tr if min(abs(a_ - t) for t in tg) < 1e-12]
    assert len(NE[key]) == 2
print("   approach to the extremal limit, (omega - m Omega_H)/kappa at 1 - a/m = 1e-5, 1e-6:")
for key in ((-2, 2, 2, 0), (-2, 3, 3, 0), (-2, 4, 4, 0), (0, 2, 2, 0), (0, 1, 1, 0)):
    zz = [(w_ - key[2] * horizon(av)[0]) / horizon(av)[1] for w_, av in zip(NE[key], (1 - 1e-5, 1 - 1e-6))]
    print("        (s,l,m,n) = %s: %.3f%+.3fi, %.3f%+.3fi" % (key, zz[0].real, zz[0].imag, zz[1].real, zz[1].imag))
    if key != (0, 1, 1, 0):
        assert abs(zz[1].imag + 0.5) < 0.005
        assert abs(zz[1].imag + (0.502 if key[0] == 0 else 0.500)) < 6e-4
    else:
        assert abs(zz[1].imag + 1.17) < 0.005 and zz[1].real > 1 and NE[key][1].real > 0.5      # damping rate 1.17 kappa, Re(omega) > 1/2
# electromagnetic mode l = m = 1: -Im(omega)/kappa at 1 - a/m = 1e-4, 1e-5, 1e-6
zem = [(-(w_ - horizon(av)[0]) / horizon(av)[1]).imag for w_, av in zip([at(-1, 1, 1, 0, 0.9999)] + NE[(-1, 1, 1, 0)], (0.9999, 1 - 1e-5, 1 - 1e-6))]
print("        (s,l,m,n) = (-1, 1, 1, 0): -Im(omega)/kappa = %.3f, %.3f, %.3f at 1 - a/m = 1e-4, 1e-5, 1e-6" % tuple(zem))
assert abs(zem[0] - 0.546) < 3e-3 and abs(zem[1] - 0.529) < 3e-3 and abs(zem[2] - 0.503) < 3e-3
# spacing of the zero-damped overtones of (2,1) at a = 0.9999 m, in units of kappa
assert abs((b21[2].imag - b21[3].imag) / kap4 - 1) < 0.03 and abs((b21[3].imag - b21[4].imag) / kap4 - 1) < 0.03 and abs(kap4 - 0.0070) < 5e-5
# damped modes: finite limits, compared with the values computed directly at a = m in arXiv:2610.39095 for (2,1,0) and (2,2,5)
print("        1 - a/m = 1e-6: (2,1,0): %.6f%+.6fi; (3,2,0): %.6f%+.6fi; (2,2,5): %.6f%+.6fi"
      % (NE[(-2, 2, 1, 0)][1].real, NE[(-2, 2, 1, 0)][1].imag, NE[(-2, 3, 2, 0)][1].real, NE[(-2, 3, 2, 0)][1].imag, NE[(-2, 2, 2, 5)][1].real, NE[(-2, 2, 2, 5)][1].imag))
assert abs(NE[(-2, 2, 1, 0)][1] - (0.581433 - 0.038255j)) < 3e-6 and abs(NE[(-2, 2, 2, 5)][1] - (0.503460 - 0.707399j)) < 3e-6
assert abs(NE[(-2, 3, 2, 0)][1] - (1.02855 - 0.01858j)) < 2e-5 and abs(NE[(-2, 3, 2, 0)][0] - NE[(-2, 3, 2, 0)][1]) < 5e-5
# exceptional point near the avoided crossing of the overtones 5 and 6: complex a at which the two frequencies coincide.
# z(a) := (omega_5 - omega_6)^2 and (omega_5 + omega_6)/2 are analytic functions of a near this point, where z has a simple zero.
# The two roots are followed from a = 0.897 along segments of the complex a-plane; two secant steps on z give a first estimate
# a_c; z is then evaluated on a circle |a - a_c| = 0.003 (on which the two roots are well separated) and the zero a_0 is
# obtained from the residue of 1/z:  a_0 = (oint a da/z) / (oint da/z),  f(a_0) = (oint f da/z) / (oint da/z)  (trapezoidal rule).
g5 = kq.leaver_qnm(-2, 2, 2, 0.897, interp(t5, 0.897), n=5)
g6 = kq.leaver_qnm(-2, 2, 2, 0.897, interp(t6, 0.897), n=5)
assert abs(abs(g5[0] - g6[0]) - dist[imin]) < 2e-4 and abs(dist[imin] - 0.0667) < 2e-4 and abs(grid[imin] - 0.897) < 1.1e-3
st = dict(a=0.897 + 0j, w5=g5[0], A5=g5[1], w6=g6[0], A6=g6[1])


def zgap(ac):
    nst = max(1, int(abs(ac - st['a']) / 2e-4) + 1)
    a0c = st['a']
    for k in range(1, nst + 1):
        ak = a0c + (ac - a0c) * k / nst
        r5 = kq.leaver_qnm(-2, 2, 2, ak, st['w5'], n=5, A0=st['A5'])
        r6 = kq.leaver_qnm(-2, 2, 2, ak, st['w6'], n=5, A0=st['A6'])
        st.update(a=ak, w5=r5[0], A5=r5[1], w6=r6[0], A6=r6[1])
    assert abs(st['w5'] - st['w6']) > 1e-3
    return (st['w5'] - st['w6'])**2, 0.5 * (st['w5'] + st['w6'])


ac1, ac2 = 0.897 + 0j, 0.897 + 0.002j
z1, z2 = zgap(ac1)[0], zgap(ac2)[0]
acen = ac2 - z2 * (ac2 - ac1) / (z2 - z1)
KC, rho = 16, 0.003
num_a = num_w = den = 0
gmin = 1.0
for k in range(KC):
    e = np.exp(2j * np.pi * k / KC)
    zk, wk = zgap(acen + rho * e)
    gmin = min(gmin, abs(zk)**0.5)
    num_a += (acen + rho * e) * e / zk
    num_w += wk * e / zk
    den += e / zk
aEP, wEP = num_a / den, num_w / den
assert abs(aEP - acen) < 0.5 * rho and gmin > 0.02
print("   exceptional point: omega_225 = omega_226 for a/m = %.5f%+.5fi, where m omega = %.4f%+.4fi (smallest gap on the circle of radius %.3f: %.3f)"
      % (aEP.real, aEP.imag, wEP.real, wEP.imag, rho, gmin))
assert abs(aEP - (0.89767 + 0.00863j)) < 1e-5 and abs(wEP - (0.5529 - 0.7561j)) < 1e-4
sys.stdout.flush()

# figure 1: l = 2, n = 0, all m, in the complex plane
cols = {-2: 'blue', -1: 'blue!60!green', 0: 'black', 1: 'orange!90!black', 2: 'red'}
with open(os.path.join(GEN, 'rin_fig_l2.tex'), 'w') as fh:
    for mzv in (-2, -1, 0, 1, 2):
        tr = track(-2, 2, mzv, 0)
        fh.write("\\draw[thick, %s] plot coordinates {%s};\n" % (cols[mzv], " ".join("(%.5f,%.5f)" % (w_.real, w_.imag) for (a_, w_, A_) in tr)))
        for av in (0.5, 0.9, 0.99, 0.999):
            z = at(-2, 2, mzv, 0, av)
            fh.write("\\node[circle, fill=%s, inner sep=1.1pt] at (%.5f,%.5f) {};\n" % (cols[mzv], z.real, z.imag))
    z = at(-2, 2, 2, 0, 0.0)
    fh.write("\\node[circle, fill=black, inner sep=1.5pt] at (%.5f,%.5f) {};\n" % (z.real, z.imag))
# figure 2: overtones n = 0..7 of l = m = 2
ocol = ['red', 'orange!90!black', 'olive', 'green!60!black', 'teal', 'blue', 'violet', 'magenta']
with open(os.path.join(GEN, 'rin_fig_overtones.tex'), 'w') as fh:
    for nv in range(8):
        tr = track(-2, 2, 2, nv)
        fh.write("\\draw[thick, %s] plot coordinates {%s};\n" % (ocol[nv], " ".join("(%.5f,%.5f)" % (w_.real, w_.imag) for (a_, w_, A_) in tr)))
        z = at(-2, 2, 2, nv, 0.0)
        fh.write("\\node[circle, fill=%s, inner sep=1.3pt] at (%.5f,%.5f) {};\n" % (ocol[nv], z.real, z.imag))
        fh.write("\\node[%s, left] at (%.5f,%.5f) {\\small $%d$};\n" % (ocol[nv], z.real - 0.01, z.imag, nv))
        for av in (0.5, 0.9, 0.99):
            z = at(-2, 2, 2, nv, av)
            fh.write("\\node[circle, draw=%s, fill=white, inner sep=1.0pt] at (%.5f,%.5f) {};\n" % (ocol[nv], z.real, z.imag))
print("   figures written")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
