#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.6 "From the Weyl scalars to the Hertz potential", second part
(Secs. 10.6.4 and 10.6.5): checks.

Usage:  python3 rec_check7.py          (SymPy + mpmath; one to two minutes)

Kerr, m = 1, a = 3/5, Boyer-Lindquist coordinates.  "Relative difference" of X and Y means |X - Y|/(|X| + |Y|); for power series,
max |X_n - Y_n| / (max |X_n| + max |Y_n|) over the coefficients compared.

Part A  (40 digits, two points, generic complex functions psi which are NOT solutions of the Teukolsky equation)
        proof of Property p:rec:linear_term, step by step: the commutation relations (e:rec:lt_comm); the weighted components
        (e:rec:lt_X) with N_r, N_theta and the function N of (e:rec:lt_N); the structure (e:rec:lt_B); (e:rec:lt_ANr), (e:rec:lt_LN),
        (e:rec:lt_AN), (e:rec:lt_step3a) and its angular analogue; the expressions (e:rec:lt_G) of G_1, G_2, with the reduced
        operators c_1, c_2 and with their unreduced forms; the six displayed lines of Step 5; the remainder (e:rec:lt_R); the operator
        identity (e:rec:linear_term)
Part B  (60 digits; local solutions at r_0 = 31/10, cos(theta_0) = 3/5, for omega = 3/10, azimuthal number 2, lbar = 17/5, which is not
        an eigenvalue: the solutions are local, not regular on the axis)
        - truncated power series in one variable: angular identities (S_{+2} := L^+L^+L^+L^+ S_{-2}/D solves the equation for s = 2 and
          L^-L^-L^-L^- S_{+2} = D S_{-2}); radial identity (e:teu:TS_radial); the relations (e:rec:TS_modes_1), (e:rec:TS_modes_2),
          (e:rec:inversion_Psi4), (e:rec:Starobinsky_complex) for the radial functions (e:rec:R_modes)
        - symbolic, at the base point: the two-mode potential (e:rec:psi_two_modes) solves T_{-2} psi = 0; its Weyl scalars computed
          with (e:rec:Weyl_full) against the mode decomposition (e:rec:Weyl_modes)
        - power series in two variables (an implementation of the operators independent of the symbolic one, the formulas
          (e:rec:IRG_Kerr) and (e:rec:P4_Kerr) being shared): zeta^4 P_4 (S_0^dagger psi) = - (3/4) m d_t psi on each of the two terms
          of the potential; the relation (e:rec:TS_relation) as a consequence of (e:rec:Weyl_full), on a generic function

What is NOT tested here: the tetrad forms of P_0, P_4 and the reduced Kerr forms (rec_check6.py); regular spheroidal harmonics and
global radial solutions (the parity statement of Sec. 10.6.5 is not tested); the outgoing radiation gauge.
"""
import sys
import time
import random
import sympy as sp
import mpmath as mp

T0 = time.time()
I = sp.I
t, r, th, ph = sp.symbols('t r theta varphi', real=True)
a, m = sp.Rational(3, 5), sp.Integer(1)
De = r**2 - 2 * m * r + a**2
Dep = sp.diff(De, r)
sn, cs = sp.sin(th), sp.cos(th)
cot = cs / sn
ze, zb = r - I * a * cs, r + I * a * cs
rho2 = r**2 + a**2 * cs**2
s_, x_ = I * a * sn, I * a * cs
F_ = ze / zb
q_ = (ze - zb) * s_
s2 = sp.sqrt(2)
NCHECK = [0]


def ok(label, value, tol):
    v = float(value)
    assert v < tol, "FAILED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-108s %.1e" % (label, v), flush=True)


def big(label, value, floor):
    v = float(value)
    assert v > floor, "NEGATIVE CONTROL NOT DETECTED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-108s %.1e (must be > %.0e)" % (label, v, floor), flush=True)


Kop = lambda G: (r**2 + a**2) * sp.diff(G, t) + a * sp.diff(G, ph)
Qop = lambda G: I * a * sn * sp.diff(G, t) + I / sn * sp.diff(G, ph)
Dp = lambda n, G: sp.diff(G, r) + Kop(G) / De + n * Dep / De * G
Dm = lambda n, G: sp.diff(G, r) - Kop(G) / De + n * Dep / De * G
Lp = lambda n, G: sp.diff(G, th) + Qop(G) + n * cot * G
Lm = lambda n, G: sp.diff(G, th) - Qop(G) + n * cot * G
D = lambda G: Dp(0, G)
A = lambda n, G: De * Dm(n, G)
Er = lambda G: A(-1, D(G))
Et = lambda G: Lm(-1, Lp(2, G))
W = lambda G: Er(G) + Et(G) + 6 * zb * sp.diff(G, t)


def Teuk(s, G):
    """Teukolsky operator (e:teu:def_T)"""
    return (((r**2 + a**2)**2 / De - a**2 * sn**2) * sp.diff(G, t, 2) + 4 * m * a * r / De * sp.diff(G, t, ph) + (a**2 / De - 1 / sn**2) * sp.diff(G, ph, 2)
            - De**(-s) * sp.diff(De**(s + 1) * sp.diff(G, r), r) - sp.diff(sn * sp.diff(G, th), th) / sn
            - 2 * s * (a * (r - m) / De + I * cs / sn**2) * sp.diff(G, ph) - 2 * s * (m * (r**2 - a**2) / De - r - I * a * cs) * sp.diff(G, t) + (s**2 * cot**2 - s) * G)


class Env:
    """the functions zeta, zetabar, Delta and the operators D_n^+-, L_n^+- in a given representation (symbolic, or power series)"""
    pass


SYM = Env()
SYM.ze, SYM.zb, SYM.De, SYM.s2, SYM.Dp, SYM.Dm, SYM.Lp, SYM.Lm = ze, zb, De, s2, Dp, Dm, Lp, Lm


def S0dag(psi, E=SYM):
    """(e:rec:IRG_Kerr): components kk, mbar-mbar, k-mbar"""
    ze, zb = E.ze, E.zb
    pt_ = psi / ze**3
    return (-E.Lp(1, ze**4 * E.Lp(2, pt_)) / (4 * ze * zb**2), -E.Dp(0, ze**4 * E.Dp(0, pt_)) / (2 * ze),
            -zb / (4 * E.s2 * ze) * (E.Dp(0, ze**4 / zb**2 * E.Lp(2, pt_)) + E.Lp(2, ze**4 / zb**2 * E.Dp(0, pt_))))


def P4_Kerr(h_kk, h_kmb, h_mbmb, E=SYM):
    """(e:rec:P4_Kerr)"""
    ze, zb, De = E.ze, E.zb, E.De
    return -(E.Lm(-1, E.Lm(0, ze**2 * zb * h_kk)) + De**2 / 2 * E.Dm(0, E.Dm(0, ze**2 / zb * h_mbmb))
             + De / E.s2 * (E.Dm(-1, E.Lm(-1, ze**2 * zb**2 * h_kmb) / zb**2) + E.Lm(-1, E.Dm(-1, ze**2 * zb**2 * h_kmb) / zb**2))) / (4 * ze**4 * zb)


def cj(e):
    return sp.sympify(e).xreplace({sp.I: -sp.I})


JJ = sp.Symbol('JJ')


def evaluator(exprs):
    f = sp.lambdify((t, r, th, ph, JJ), [sp.sympify(e).xreplace({sp.I: JJ}) for e in exprs], modules='mpmath', cse=True)
    return lambda pt: [mp.mpc(v) for v in f(*pt, mp.mpc(0, 1))]


def rel(X, Y, pts):
    ev = evaluator([X, Y])
    out = mp.mpf(0)
    for pt in pts:
        v = ev(pt)
        assert abs(v[0]) > mp.mpf(10)**(-12), "trivial comparison"
        out = max(out, abs(v[0] - v[1]) / (abs(v[0]) + abs(v[1])))
    return out


def tiny(exprs, refs, pts):
    ev = evaluator(list(exprs) + list(refs))
    out = mp.mpf(0)
    n = len(exprs)
    for pt in pts:
        v = ev(pt)
        ref = max(abs(z) for z in v[n:])
        assert ref > mp.mpf(10)**(-12)
        out = max(out, max(abs(z) for z in v[:n]) / ref)
    return out


# ==================================================================================================================
print("Part A: proof of Property p:rec:linear_term (generic psi)", flush=True)
mp.mp.dps = 40
PTS = [(mp.mpf(1) / 3, mp.mpf('3.1'), mp.mpf('0.7'), mp.mpf(2) / 7), (mp.mpf(1) / 3, mp.mpf('2.3'), mp.mpf('2.1'), mp.mpf(2) / 7)]
random.seed(5)


def rf():
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5)) \
        * sp.exp(I * (sp.Rational(random.randint(-5, 5), 7) * t + random.randint(-2, 2) * ph))


psi = rf() + rf()
dt = lambda G: sp.diff(G, t)
ok("T_{-2} = - W, W = E_r + E_theta + 6 zetabar d_t", rel(Teuk(-2, psi), -W(psi), PTS), 1e-30)
ok("(e:rec:lt_comm) A_0 D = D A_{-1} + 4 r d_t + 2 (applied to D psi)", rel(A(0, D(D(psi))), D(Er(psi)) + 4 * r * dt(D(psi)) + 2 * D(psi), PTS), 1e-30)
ok("(e:rec:lt_comm) L~_0 L_1 = L_2 L~_{-1} + 4 x d_t - 2 (applied to L_2 psi)", rel(Lm(0, Lp(1, Lp(2, psi))), Lp(2, Et(psi)) + 4 * x_ * dt(Lp(2, psi)) - 2 * Lp(2, psi), PTS), 1e-30)
big("negative control: + 2 instead of - 2 in the angular commutation relation", rel(Lm(0, Lp(1, Lp(2, psi))), Lp(2, Et(psi)) + 4 * x_ * dt(Lp(2, psi)) + 2 * Lp(2, psi), PTS), 1e-4)
tkk, tmm, tkm = S0dag(psi)
Nr = ze * D(D(psi)) - 2 * D(psi)
Nt = ze * Lp(1, Lp(2, psi)) - 2 * s_ * Lp(2, psi)
NN = rho2 * D(Lp(2, psi)) - 2 * r * Lp(2, psi) + q_ * D(psi)
ok("(e:rec:lt_X) weighted components of S_0^dagger psi in terms of N_theta, N_r, N",
   max(rel(ze**2 * zb * tkk, -F_ / 4 * Nt, PTS), rel(ze**2 / zb * tmm, -F_ / 2 * Nr, PTS), rel(ze**2 * zb**2 * tkm, -ze / (2 * s2) * NN, PTS)), 1e-30)
G1 = Lm(0, F_ * Nt) + A(-1, ze * NN) / zb**2
G2 = A(0, F_ * Nr) + Lm(-1, ze * NN) / zb**2
Y = ze**4 * P4_Kerr(tkk, tkm, tmm)
ok("(e:rec:lt_B) zeta^4 P_4 t = [L~_{-1} G_1 + A_{-1} G_2]/(16 zetabar)", rel(Y, (Lm(-1, G1) + A(-1, G2)) / (16 * zb), PTS), 1e-30)
ok("(e:rec:lt_ANr) A_0 N_r and Delta N_r",
   max(rel(A(0, Nr), ze * D(Er(psi)) - Er(psi) + 4 * r * ze * dt(D(psi)) + 2 * ze * D(psi) + 2 * Kop(D(psi)) - Dep * D(psi), PTS),
       rel(De * Nr, ze * Er(psi) + ze * (2 * Kop(D(psi)) + Dep * D(psi)) - 2 * De * D(psi), PTS)), 1e-30)
ok("(e:rec:lt_LN) L~_{-1} N", rel(Lm(-1, NN), rho2 * D(Et(psi)) - 2 * r * Et(psi) - 2 * q_ * Qop(D(psi)) - 2 * a**2 * (1 + cs**2) * D(psi), PTS), 1e-30)
ok("(e:rec:lt_AN) A_{-1} N", rel(A(-1, NN), rho2 * Lp(2, Er(psi)) + q_ * Er(psi) + 4 * r * Kop(Lp(2, psi)) + (2 * r * Dep - 2 * De) * Lp(2, psi), PTS), 1e-30)
g1 = 2 * m - F_ * Dep + 2 * De / zb
g2 = 2 * m - 2 * F_ * x_ + 2 * s_**2 / zb
c1 = lambda G: -2 * F_ * Kop(G) + g1 * G
c2 = lambda G: 2 * F_ * Kop(G) - 2 * ze**2 * dt(G) + g2 * G
# unreduced forms of the operators (Steps 3c and 4c)
c_r = lambda G: F_ * (4 * r * ze * dt(G) + 2 * ze * G + 2 * Kop(G) - Dep * G) + (zb - ze) / zb**2 * (ze * (2 * Kop(G) + Dep * G) - 2 * De * G)
c_t = lambda G: F_ * (4 * x_ * ze * dt(G) - 2 * ze * G + 2 * s_ * Qop(G) - 2 * x_ * G) + 2 * r / zb**2 * (2 * ze * (s_ * Qop(G) + x_ * G) - 2 * s_**2 * G)
c2raw = lambda G: c_r(G) - 6 * ze**2 * dt(G) - ze / zb**2 * (2 * q_ * Qop(G) + 2 * a**2 * (1 + cs**2) * G)
c1raw = lambda G: c_t(G) - 6 * ze**2 * dt(G) + ze / zb**2 * (4 * r * Kop(G) + (2 * r * Dep - 2 * De) * G)
gen = rf()
ok("reduction of the operators c_1 and c_2 (Steps 3d and 4d), on a generic function", max(rel(c1raw(gen), c1(gen), PTS), rel(c2raw(gen), c2(gen), PTS)), 1e-30)
Wp = W(psi)
ok("(e:rec:lt_G1) G_1", rel(G1, ze**2 * Lp(2, Wp / zb) - F_ * s_ * Er(psi) + De / zb**2 * NN + c1(Lp(2, psi)), PTS), 1e-30)
ok("(e:rec:lt_G2) G_2", rel(G2, ze**2 * D(Wp / zb) - F_ * Et(psi) + s_ / zb**2 * NN + c2(D(psi)), PTS), 1e-30)
big("negative control: gamma_2 with 2 m replaced by m", rel(G2, ze**2 * D(Wp / zb) - F_ * Et(psi) + s_ / zb**2 * NN + c2(D(psi)) - m * D(psi), PTS), 1e-6)
ok("(e:rec:lt_step3a) A_0 (F N_r) = zeta^2 D (E_r psi/zetabar) + c_r D psi, and its angular analogue",
   max(rel(A(0, F_ * Nr), ze**2 * D(Er(psi) / zb) + c_r(D(psi)), PTS), rel(Lm(0, F_ * Nt), ze**2 * Lp(2, Et(psi) / zb) + c_t(Lp(2, psi)), PTS)), 1e-30)
dg1, dg2 = sp.diff(g1, th), sp.diff(g2, r)
ok("Step 5, lines 1 and 2: L~_{-1} (- F s E_r psi) and A_{-1} (- F E_theta psi)",
   max(rel(Lm(-1, -F_ * s_ * Er(psi)), -F_ * s_ * Lm(0, Er(psi)) - 2 * r * s_**2 / zb**2 * Er(psi), PTS),
       rel(A(-1, -F_ * Et(psi)), -F_ * A(-1, Et(psi)) - (zb - ze) * De / zb**2 * Et(psi), PTS)), 1e-30)
ok("Step 5, lines 3 and 4: L~_{-1} (Delta N/zetabar^2) and A_{-1} (s N/zetabar^2)",
   max(rel(Lm(-1, De / zb**2 * NN), F_ * De * D(Et(psi)) - 2 * r * De / zb**2 * Et(psi)
           - De / zb**2 * (2 * q_ * Qop(D(psi)) + 2 * a**2 * (1 + cs**2) * D(psi)) + 2 * s_ * De / zb**3 * NN, PTS),
       rel(A(-1, s_ / zb**2 * NN), F_ * s_ * Lp(2, Er(psi)) + s_ * q_ / zb**2 * Er(psi)
           + s_ / zb**2 * (4 * r * Kop(Lp(2, psi)) + (2 * r * Dep - 2 * De) * Lp(2, psi)) - 2 * s_ * De / zb**3 * NN, PTS)), 1e-30)
ok("Step 5, lines 5 and 6: L~_{-1} (c_1 L_2 psi) and A_{-1} (c_2 D psi)",
   max(rel(Lm(-1, c1(Lp(2, psi))), c1(Et(psi)) - 4 * r * s_ / zb**2 * Kop(Lp(2, psi)) + dg1 * Lp(2, psi), PTS),
       rel(A(-1, c2(D(psi))), c2(Er(psi)) + De * (2 * (zb - ze) / zb**2 * Kop(D(psi)) + 4 * r * F_ * dt(D(psi)) - 4 * ze * dt(D(psi)) + dg2 * D(psi)), PTS)), 1e-30)
big("negative control: the term 4 r F d_t (commutator of D and K) omitted in line 6",
    rel(A(-1, c2(D(psi))), c2(Er(psi)) + De * (2 * (zb - ze) / zb**2 * Kop(D(psi)) - 4 * ze * dt(D(psi)) + dg2 * D(psi)), PTS), 1e-4)
R1 = -F_ * s_ * Er(psi) + De / zb**2 * NN + c1(Lp(2, psi))
R2 = -F_ * Et(psi) + s_ / zb**2 * NN + c2(D(psi))
ok("(e:rec:lt_R) remainder = 2 m W psi - 12 m zetabar d_t psi", rel(Lm(-1, R1) + A(-1, R2), 2 * m * Wp - 12 * m * zb * dt(psi), PTS), 1e-30)
Tp = Teuk(-2, psi)
rhs = -sp.Rational(3, 4) * m * dt(psi) - (Lm(-1, ze**2 * Lp(2, Tp / zb)) + De * Dm(-1, ze**2 * Dp(0, Tp / zb)) + 2 * m * Tp) / (16 * zb)
ok("(e:rec:linear_term) operator identity for zeta^4 P_4 (S_0^dagger psi), generic psi", rel(Y, rhs, PTS), 1e-30)
big("negative control: coefficient - 1/2 instead of - 3/4", rel(Y, rhs + sp.Rational(1, 4) * m * dt(psi), PTS), 1e-8)
big("negative control: the term 2 m T_{-2} psi omitted", rel(Y, rhs + 2 * m * Tp / (16 * zb), PTS), 1e-8)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part B: modes (local solutions)", flush=True)
mp.mp.dps = 60
NS = 26                                                   # length of the truncated power series (each derivative spoils the last one)
w0, mz0, lam = sp.Rational(3, 10), 2, sp.Rational(17, 5)
r0, c0_, s0_ = sp.Rational(31, 10), sp.Rational(3, 5), sp.Rational(4, 5)
tht0 = sp.acos(c0_)
BASE = [(mp.mpf(0), mp.mpf(31) / 10, mp.acos(mp.mpf(3) / 5), mp.mpf(0))]
am, mm_, wm, mzm, lamm = mp.mpf(3) / 5, mp.mpf(1), mp.mpf(3) / 10, mp.mpf(2), mp.mpf(17) / 5
awm = am * wm
D2 = lamm**2 * (lamm + 2)**2 - 8 * lamm * (awm * (awm - mzm) * (5 * lamm + 6) - 12 * awm**2) + 144 * awm**2 * (awm - mzm)**2     # (e:teu:Starobinsky_D)
assert D2 > 0
Dst = mp.sqrt(D2)
Cst = D2 + 144 * mm_**2 * wm**2                           # (e:teu:C_D)
J = mp.mpc(0, 1)

# ---- truncated power series in h = r - r0 or h = theta - theta0 (lists of NS complex numbers, 60 digits)
const = lambda c: [mp.mpc(c)] + [mp.mpc(0)] * (NS - 1)
s_add = lambda *xs: [mp.fsum(c) for c in zip(*xs)]
s_scal = lambda c, x: [c * v for v in x]
s_mul = lambda x, y: [mp.fsum(x[k] * y[n - k] for k in range(n + 1)) for n in range(NS)]
s_der = lambda x: [(n + 1) * x[n + 1] for n in range(NS - 1)] + [mp.mpc(0)]
cmp_s = lambda x, y, n=4: max(abs(x[k] - y[k]) for k in range(n)) / (max(abs(x[k]) for k in range(n)) + max(abs(y[k]) for k in range(n)))


def s_inv(x):
    y = [1 / x[0]]
    for n in range(1, NS):
        y.append(-mp.fsum(x[k] * y[n - k] for k in range(1, n + 1)) / x[0])
    return y


def s_ode(p, q, y0, y1):
    """series solution of y'' + p y' + q y = 0"""
    y = [mp.mpc(y0), mp.mpc(y1)]
    for n in range(NS - 2):
        y.append(-mp.fsum(p[k] * (n - k + 1) * y[n - k + 1] + q[k] * y[n - k] for k in range(n + 1)) / ((n + 2) * (n + 1)))
    return y


# radial series
rs = [mp.mpf(31) / 10, mp.mpf(1)] + [mp.mpf(0)] * (NS - 2)
De_s = s_add(s_mul(rs, rs), s_scal(-2 * mm_, rs), const(am**2))
Dep_s = s_add(s_scal(2, rs), const(-2 * mm_))
iDe_s = s_inv(De_s)
K_s = s_add(s_scal(wm, s_add(s_mul(rs, rs), const(am**2))), const(-am * mzm))
KoD = s_mul(K_s, iDe_s)
dp_s = lambda f: s_add(s_der(f), s_scal(-J, s_mul(KoD, f)))            # D_0^+ on a mode (e:teu:DL_modes)
dm_s = lambda f: s_add(s_der(f), s_scal(J, s_mul(KoD, f)))             # D_0^-


def radial_solution(y0, y1, s=-2):
    """third equation (e:teu:eqs_reduced): Delta^{-s} (Delta^{s+1} R')' + Pi R = 0"""
    Pi = s_add(s_mul(s_add(s_mul(K_s, K_s), s_scal(-2 * J * s, s_mul(s_add(rs, const(-mm_)), K_s))), iDe_s), s_scal(4 * J * s * wm, rs), const(-lamm))
    return s_ode(s_scal(s + 1, s_mul(Dep_s, iDe_s)), s_mul(Pi, iDe_s), y0, y1)


# angular series
cosh = [(-1)**(n // 2) / mp.factorial(n) if n % 2 == 0 else mp.mpf(0) for n in range(NS)]
sinh_ = [(-1)**(n // 2) / mp.factorial(n) if n % 2 == 1 else mp.mpf(0) for n in range(NS)]
c0m, s0m = mp.mpf(3) / 5, mp.mpf(4) / 5
sn_s = s_add(s_scal(s0m, cosh), s_scal(c0m, sinh_))
cs_s = s_add(s_scal(c0m, cosh), s_scal(-s0m, sinh_))
isn_s = s_inv(sn_s)
cot_s = s_mul(cs_s, isn_s)
Q_s = s_add(s_scal(awm, sn_s), s_scal(-mzm, isn_s))                     # Q of (e:teu:DL_modes)
lp_s = lambda n, f: s_add(s_der(f), s_mul(Q_s, f), s_scal(n, s_mul(cot_s, f)))
lm_s = lambda n, f: s_add(s_der(f), s_scal(-1, s_mul(Q_s, f)), s_scal(n, s_mul(cot_s, f)))


def angular_potential(s, lam_):
    Aang = lam_ + 2 * awm * mzm - awm**2
    u = s_add(const(mzm), s_scal(s, cs_s))
    return s_add(s_scal(awm**2, s_mul(cs_s, cs_s)), s_scal(-2 * awm * s, cs_s), s_scal(-1, s_mul(s_mul(u, u), s_mul(isn_s, isn_s))), const(s + Aang))


Sm_s = s_ode(cot_s, angular_potential(-2, lamm), 1, mp.mpf(1) / 3)       # real local solution, s = -2, separation constant lam
Sp_s = s_scal(1 / Dst, lp_s(-1, lp_s(0, lp_s(1, lp_s(2, Sm_s)))))        # S_{+2} := L^+L^+L^+L^+ S_{-2} / D
res = s_add(s_der(s_der(Sp_s)), s_mul(cot_s, s_der(Sp_s)), s_mul(angular_potential(2, lamm - 4), Sp_s))
ok("L^+L^+L^+L^+ S_{-2} solves the angular equation for s = 2 with the constant lbar - 4 (Taylor coefficients 0..5 at theta_0)",
   max(abs(v) for v in res[:6]) / abs(Sp_s[0]), 1e-45)
back = lm_s(-1, lm_s(0, lm_s(1, lm_s(2, Sp_s))))
ok("L^-L^-L^-L^- S_{+2} = D S_{-2} with S_{+2} := L^+L^+L^+L^+ S_{-2}/D, D^2 from (e:teu:Starobinsky_D) (coefficients 0..5)",
   max(abs(back[n] - Dst * Sm_s[n]) for n in range(6)) / abs(Sm_s[0]), 1e-45)
Dwrong = mp.sqrt(D2 - 144 * awm**2 * (awm - mzm)**2)
big("negative control: D^2 with the term 144 a^2 w^2 (a w - m)^2 omitted", cmp_s(back, s_scal(Dwrong, Sm_s), 6), 1e-3)
P_s = radial_solution(mp.mpf(2) / 3 + J / 5, mp.mpf(-1) / 4 + J / 2)
Pt_s = radial_solution(mp.mpf(-1) / 2 + J / 3, mp.mpf(3) / 5 - J / 4)
d4 = lambda f: dp_s(dp_s(dp_s(dp_s(f))))
Rp_s, Rpp_s = s_scal(mp.mpf(1) / 8, d4(Pt_s)), s_scal(mp.mpf(1) / 8, d4(P_s))                     # R_{+2}, R'_{+2}   (e:rec:R_modes)
Rm_s = s_add(s_scal(Dst / 32, Pt_s), s_scal(3 * J * mm_ * wm / 8, P_s))                           # R_{-2}
Rmp_s = s_add(s_scal(Dst / 32, P_s), s_scal(3 * J * mm_ * wm / 8, Pt_s))                          # R'_{-2}
De2 = s_mul(De_s, De_s)
TSm = lambda f: s_mul(De2, dm_s(dm_s(dm_s(dm_s(s_mul(De2, f))))))                                 # Delta^2 (D_0^-)^4 [Delta^2 . ]
chk = TSm(d4(P_s))
ok("(e:teu:TS_radial) Delta^2 (D_0^-)^4 Delta^2 (D_0^+)^4 P = C P on the local solution (coefficients 0..3 at r_0)", cmp_s(chk, s_scal(Cst, P_s)), 1e-42)
ok("(e:rec:TS_modes_1) (D_0^+)^4 R_{-2} = D R_{+2}/4 + 3 i m w R'_{+2}", cmp_s(d4(Rm_s), s_add(s_scal(Dst / 4, Rp_s), s_scal(3 * J * mm_ * wm, Rpp_s))), 1e-42)
lhs = TSm(Rp_s)
ok("(e:rec:TS_modes_2) Delta^2 (D_0^-)^4 [Delta^2 R_{+2}] = 4 D R_{-2} - 48 i m w R'_{-2}", cmp_s(lhs, s_add(s_scal(4 * Dst, Rm_s), s_scal(-48 * J * mm_ * wm, Rmp_s))), 1e-42)
ok("(e:rec:TS_modes_2) Delta^2 (D_0^-)^4 [Delta^2 R'_{+2}] = 4 D R'_{-2} - 48 i m w R_{-2}",
   cmp_s(TSm(Rpp_s), s_add(s_scal(4 * Dst, Rmp_s), s_scal(-48 * J * mm_ * wm, Rm_s))), 1e-42)
big("negative control: sign of the term 48 i m w R'_{-2}", cmp_s(lhs, s_add(s_scal(4 * Dst, Rm_s), s_scal(48 * J * mm_ * wm, Rmp_s))), 1e-4)
ok("(e:rec:inversion_Psi4) P and P~ from R_{-2}, R'_{-2}",
   max(cmp_s(s_scal(32 / Cst, s_add(s_scal(Dst, Rmp_s), s_scal(-12 * J * mm_ * wm, Rm_s))), P_s),
       cmp_s(s_scal(32 / Cst, s_add(s_scal(Dst, Rm_s), s_scal(-12 * J * mm_ * wm, Rmp_s))), Pt_s)), 1e-50)
for eps in (1, -1):                                                                               # definite parity: P~ = eps P
    Rm_e = s_scal(eps * Dst / 32 + 3 * J * mm_ * wm / 8, P_s)
    Rp_e = s_scal(mp.mpf(eps) / 8, d4(P_s))
    Ce = Dst + 12 * J * eps * mm_ * wm
    ok("(e:rec:Starobinsky_complex) eps = %+d: (D_0^+)^4 R_{-2} = C_eps R_{+2}/4 and Delta^2 (D_0^-)^4 [Delta^2 R_{+2}] = 4 conj(C_eps) R_{-2}" % eps,
       max(cmp_s(d4(Rm_e), s_scal(Ce / 4, Rp_e)), cmp_s(TSm(Rp_e), s_scal(4 * mp.conj(Ce), Rm_e))), 1e-42)
    big("negative control, eps = %+d: C_eps not conjugated in the second relation" % eps, cmp_s(TSm(Rp_e), s_scal(4 * Ce, Rm_e)), 1e-4)
    assert abs(abs(Ce)**2 - Cst) < mp.mpf(10)**(-50)

# ---- PDE level: the two-mode potential (Taylor polynomials of degree 6 at the base point)
NT = 7
fl = lambda z: sp.Float(mp.re(z), 60) + sp.I * sp.Float(mp.im(z), 60)
pol_r = lambda x, N=NT: sum(fl(x[n]) * (r - r0)**n for n in range(N))
pol_th = lambda x, N=NT: sum(fl(x[n]) * (th - tht0)**n for n in range(N))
mode = sp.exp(-I * w0 * t + I * mz0 * ph)
psi2 = mode * pol_th(Sm_s) * pol_r(P_s) + cj(mode * pol_th(Sp_s) * pol_r(Pt_s))
tpsi = Teuk(-2, psi2)
ok("the two-mode potential (e:rec:psi_two_modes) solves T_{-2} psi = 0 at the base point, with its derivatives up to order 2",
   tiny([tpsi, sp.diff(tpsi, r), sp.diff(tpsi, th), sp.diff(tpsi, r, 2), sp.diff(tpsi, th, 2), sp.diff(tpsi, r, th)], [psi2], BASE), 1e-40)
psib = cj(psi2)
Psi0 = Dp(0, Dp(0, Dp(0, Dp(0, psib)))) / 8                                                       # (e:rec:Weyl_full)
Phi4 = (Lm(-1, Lm(0, Lm(1, Lm(2, psib)))) - 12 * m * sp.diff(psi2, t)) / 32
ok("(e:rec:Weyl_modes) Psi_0 = mode S_{+2} R_{+2} + conj(mode S_{-2} R'_{+2}) at the base point",
   rel(Psi0, mode * pol_th(Sp_s) * pol_r(Rp_s, 3) + cj(mode * pol_th(Sm_s) * pol_r(Rpp_s, 3)), BASE), 1e-40)
ok("(e:rec:Weyl_modes) rho^{-4} Psi_4 = mode S_{-2} R_{-2} + conj(mode S_{+2} R'_{-2}) at the base point",
   rel(Phi4, mode * pol_th(Sm_s) * pol_r(Rm_s, 3) + cj(mode * pol_th(Sp_s) * pol_r(Rmp_s, 3)), BASE), 1e-40)
big("negative control: R_{-2} and R'_{-2} exchanged", rel(Phi4, mode * pol_th(Sm_s) * pol_r(Rmp_s, 3) + cj(mode * pol_th(Sp_s) * pol_r(Rm_s, 3)), BASE), 1e-4)
# ---- the linear term on each of the two modes of the potential: power series in (r - r0, theta - theta0), N2 x N2 coefficients;
#      d_t and d_phi act on exp(-i w' t + i m' phi) as - i w' and i m'
N2 = 10


class Ser2:
    def __init__(self, c):
        self.c = c

    @staticmethod
    def outer(xr, xt):
        return Ser2([[mp.mpc(xr[i]) * xt[j] for j in range(N2)] for i in range(N2)])

    def _coerce(self, o):
        return o if isinstance(o, Ser2) else Ser2([[mp.mpc(o) if (i == 0 and j == 0) else mp.mpc(0) for j in range(N2)] for i in range(N2)])

    def __add__(self, o):
        o = self._coerce(o)
        return Ser2([[self.c[i][j] + o.c[i][j] for j in range(N2)] for i in range(N2)])
    __radd__ = __add__

    def __neg__(self):
        return Ser2([[-v for v in row] for row in self.c])

    def __sub__(self, o):
        return self + (-self._coerce(o))

    def __mul__(self, o):
        if not isinstance(o, Ser2):
            o = mp.mpc(o)
            return Ser2([[o * v for v in row] for row in self.c])
        return Ser2([[mp.fsum(self.c[k][l] * o.c[i - k][j - l] for k in range(i + 1) for l in range(j + 1)) for j in range(N2)] for i in range(N2)])
    __rmul__ = __mul__

    def inv(self):
        y = [[mp.mpc(0)] * N2 for _ in range(N2)]
        for i in range(N2):
            for j in range(N2):
                acc = mp.mpc(1) if (i == 0 and j == 0) else mp.mpc(0)
                acc -= mp.fsum(self.c[k][l] * y[i - k][j - l] for k in range(i + 1) for l in range(j + 1) if (k, l) != (0, 0))
                y[i][j] = acc / self.c[0][0]
        return Ser2(y)

    def __truediv__(self, o):
        return self * o.inv() if isinstance(o, Ser2) else self * (1 / mp.mpc(o))

    def __pow__(self, n):
        out = self
        for _ in range(n - 1):
            out = out * self
        return out

    def dr(self):
        return Ser2([[(i + 1) * self.c[i + 1][j] if i + 1 < N2 else mp.mpc(0) for j in range(N2)] for i in range(N2)])

    def dth(self):
        return Ser2([[(j + 1) * self.c[i][j + 1] if j + 1 < N2 else mp.mpc(0) for j in range(N2)] for i in range(N2)])


one_r, one_t = [mp.mpf(1)] + [mp.mpf(0)] * (N2 - 1), [mp.mpf(1)] + [mp.mpf(0)] * (N2 - 1)
fr = lambda x: Ser2.outer(x[:N2], one_t)                  # a function of r
ft = lambda x: Ser2.outer(one_r, x[:N2])                  # a function of theta


def series_env(wp, mzp):
    """operators on functions exp(-i wp t + i mzp phi) f(r, theta)"""
    E = Env()
    E.ze, E.zb, E.De, E.s2 = fr(rs) - J * am * ft(cs_s), fr(rs) + J * am * ft(cs_s), fr(De_s), mp.sqrt(2)
    Kp = fr(s_mul(s_add(s_scal(wp, s_add(s_mul(rs, rs), const(am**2))), const(-am * mzp)), iDe_s))        # K'/Delta
    DpD = fr(s_mul(Dep_s, iDe_s))
    Qp = ft(s_add(s_scal(am * wp, sn_s), s_scal(-mzp, isn_s)))
    ctg = ft(cot_s)
    E.Dp = lambda n, f: f.dr() - J * (Kp * f) + n * (DpD * f)
    E.Dm = lambda n, f: f.dr() + J * (Kp * f) + n * (DpD * f)
    E.Lp = lambda n, f: f.dth() + Qp * f + n * (ctg * f)
    E.Lm = lambda n, f: f.dth() - Qp * f + n * (ctg * f)
    return E


low = lambda f, n=3: [f.c[i][j] for i in range(n) for j in range(n)]
for name, wp, mzp, f0 in (("mode S_{-2} P", wm, mzm, Ser2.outer(P_s, Sm_s)), ("conj(mode S_{+2} P~)", -wm, -mzm, Ser2.outer([mp.conj(v) for v in Pt_s], Sp_s))):
    E = series_env(wp, mzp)
    Wf = E.De * E.Dm(-1, E.Dp(0, f0)) + E.Lm(-1, E.Lp(2, f0)) + 6 * (-J * wp) * (E.zb * f0)             # - T_{-2} f
    ok("series: T_{-2} psi = 0 for the term %s of the potential (coefficients of order < 3 in each variable)" % name,
       max(abs(v) for v in low(Wf)) / abs(f0.c[0][0]), 1e-45)
    tkk_, tmm_, tkm_ = S0dag(f0, E)
    Ys = E.ze**4 * P4_Kerr(tkk_, tkm_, tmm_, E)
    target = (-mp.mpf(3) / 4 * mm_ * (-J * wp)) * f0
    ok("series: zeta^4 P_4 (S_0^dagger psi) = - (3/4) m d_t psi for the term %s (coefficients of order < 3 in each variable)" % name,
       max(abs(x - y) for x, y in zip(low(Ys), low(target))) / abs(target.c[0][0]), 1e-42)
    big("negative control: coefficient + 3/4", max(abs(x + y) for x, y in zip(low(Ys), low(target))) / abs(target.c[0][0]), 1e-4)
# ---- (e:rec:TS_relation) from (e:rec:Weyl_full), for a generic function g exp(-i w t + i m phi) (not a solution): the relation splits into
#      a component of mode (-w, -m), which expresses that (D_0^+)^4 commutes with L^-L^-L^-L^-, and a component of mode (w, m), which
#      expresses that D_0^+ is a real operator
random.seed(11)
rnd = lambda: mp.mpf(random.randint(-9, 9)) / 7 + J * mp.mpf(random.randint(-9, 9)) / 5
g = Ser2([[rnd() for j in range(N2)] for i in range(N2)])
gbar = Ser2([[mp.conj(v) for v in row] for row in g.c])
Ep, Em = series_env(wm, mzm), series_env(-wm, -mzm)
D4 = lambda E, f: E.Dp(0, E.Dp(0, E.Dp(0, E.Dp(0, f))))
L4 = lambda E, f: E.Lm(-1, E.Lm(0, E.Lm(1, E.Lm(2, f))))
Psi0_m = D4(Em, gbar) * (mp.mpf(1) / 8)                                     # Psi_0 (mode (-w, -m))
Phi4_m, Phi4_p = L4(Em, gbar) * (mp.mpf(1) / 32), g * (-12 * mm_ * (-J * wm) / 32)   # the two components of rho^{-4} Psi_4
lhs_m, lhs_p = D4(Em, Phi4_m), D4(Ep, Phi4_p)
rhs_m = L4(Em, Psi0_m) * (mp.mpf(1) / 4)
rhs_p = Ser2([[mp.conj(v) for v in row] for row in Psi0_m.c]) * (-3 * mm_ * (-J * wm))
ok("series: (e:rec:TS_relation) from (e:rec:Weyl_full) on a generic function, both components (coefficients of order < 2 in each variable)",
   max(max(abs(x - y) for x, y in zip(low(lhs_m, 2), low(rhs_m, 2))) / abs(lhs_m.c[0][0]), max(abs(x - y) for x, y in zip(low(lhs_p, 2), low(rhs_p, 2))) / abs(lhs_p.c[0][0])), 1e-42)
big("negative control: + 3 m d_t conj(Psi_0)", max(abs(x + y) for x, y in zip(low(lhs_p, 2), low(rhs_p, 2))) / abs(lhs_p.c[0][0]), 1e-4)
print("  (%.0f s)" % (time.time() - T0), flush=True)
print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
