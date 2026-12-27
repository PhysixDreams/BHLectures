#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. "Solving the sourced equation".

  A  (Kerr, symbolic expressions evaluated with 40 digits)  conjugation rules of the operators D_n^pm, L_n^pm; reduced forms
     of the sources rho^2 T^[s] of the master equation, s = +2, -2, +1, -1, against their definitions through the tetrad
     operators and the Kinnersley spin coefficients, for arbitrary components (with a negative control); action of the
     Teukolsky operator on exp(-i omega t + i m phi) psi(r, theta) for an arbitrary psi.
  B  formal adjoints of D_n^pm and L_n^pm: the integrated-by-parts expression of the amplitudes (s = -2, term by term,
     for the azimuthal numbers 2, 1, 0, -1, -2, so that each component is non-zero on the rotation axis in some case;
     and s = -1), by a double Gauss-Legendre quadrature in double precision; behaviour of sin(theta) L_2^+ f on the axis.
  C  (60 digits; module teu_radial.py)  radial Green function: constancy of the Wronskian and its two expressions; the
     amplitudes Z^infty and Z^H of a source of compact support, checked by integrating the sourced radial equation as an
     initial value problem across the support (scipy, DOP853); cases s = -2 and s = 0.
  D  Sasaki-Nakamura form: equation for chi with a source and inverse formula, for generic functions (symbolic);
     Wronskian of X^in, X^up; the amplitudes computed from the Sasaki-Nakamura source against those of part C.

Not checked here: Property "radial equation with a source of non-compact support" (an analytic statement) and the
formal manipulations of the section on the retarded solution.

Run time: about 15 seconds.
"""
import os
import sys
import time
import random
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import teu_radial as tr

T0 = time.time()
NCHK = [0]


def ok(msg):
    NCHK[0] += 1
    print("  [ok] %-118s (%.0f s)" % (msg, time.time() - T0), flush=True)


# ------------------------------------------------------------------------------------------------------------------
print("A. Sources of the master equation in terms of the operators D_n^pm and L_n^pm (Kerr, Kinnersley tetrad)")
random.seed(11)
mp.mp.dps = 40
r, th = sp.symbols('r theta', positive=True)
I = sp.I
m_, a_, w_, mz = sp.Integer(1), sp.Rational(7, 10), sp.Rational(3, 5), 2
De = r**2 - 2 * m_ * r + a_**2
Dep = sp.diff(De, r)
K = (r**2 + a_**2) * w_ - a_ * mz
Q = a_ * w_ * sp.sin(th) - mz / sp.sin(th)
ze = r - I * a_ * sp.cos(th)
zb = r + I * a_ * sp.cos(th)
rho2 = ze * zb
cot = sp.cos(th) / sp.sin(th)
s2 = sp.sqrt(2)


def Dp(n, f): return sp.diff(f, r) - I * K * f / De + n * Dep * f / De      # D_n^+ on mode amplitudes
def Dm(n, f): return sp.diff(f, r) + I * K * f / De + n * Dep * f / De      # D_n^-
def Lp(n, f): return sp.diff(f, th) + Q * f + n * cot * f                   # L_n^+
def Lm(n, f): return sp.diff(f, th) - Q * f + n * cot * f                   # L_n^-


# tetrad derivatives (e:teu:tetrad_ops) and Kinnersley spin coefficients (e:teu:spin_zeta), with their conjugates
def D(f): return Dp(0, f)
def Dk(f): return -De / (2 * rho2) * Dm(0, f)
def de(f): return Lp(0, f) / (s2 * zb)
def deb(f): return Lm(0, f) / (s2 * ze)


rho, rhob = -1 / ze, -1 / zb
mu, mub = -De / (2 * rho2 * ze), -De / (2 * rho2 * zb)
gam, gamb = mu + Dep / (4 * rho2), mub + Dep / (4 * rho2)
tau, taub = -I * a_ * sp.sin(th) / (s2 * rho2), I * a_ * sp.sin(th) / (s2 * rho2)
pi_, pib = I * a_ * sp.sin(th) / (s2 * ze**2), -I * a_ * sp.sin(th) / (s2 * zb**2)
bet, betb = cot / (2 * s2 * zb), cot / (2 * s2 * ze)
alp, alpb = pi_ - betb, pib - bet


def rf():
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5))


PTS = [(mp.mpf('3.1'), mp.mpf('0.7')), (mp.mpf('2.3'), mp.mpf('2.1')), (mp.mpf('7.9'), mp.mpf('1.3'))]


def num(e, pt):
    return mp.mpc(sp.N(e.subs({r: sp.Float(str(pt[0]), 45), th: sp.Float(str(pt[1]), 45)}), 40))


def rel(x, y):
    out = 0
    for pt in PTS:
        X, Y = num(x, pt), num(y, pt)
        assert abs(X) > mp.mpf(10)**(-6), "trivial test"
        out = max(out, abs(X - Y) / (abs(X) + abs(Y)))
    return out


# A1: conjugation rules (e:rec:conjugation)
psi = rf()
res = 0
for (n, j, p, q) in [(0, 0, 4, 1), (-1, 0, 7, 0), (2, -2, -3, 2), (1, 3, 2, -1)]:
    res = max(res, rel(Dp(n, ze**p * zb**q * De**j * psi), ze**p * zb**q * De**j * (Dp(n + j, psi) + (p / ze + q / zb) * psi)))
    res = max(res, rel(Dm(n, ze**p * zb**q * De**j * psi), ze**p * zb**q * De**j * (Dm(n + j, psi) + (p / ze + q / zb) * psi)))
    res = max(res, rel(Lp(n, ze**p * zb**q * psi), ze**p * zb**q * (Lp(n, psi) + I * a_ * sp.sin(th) * (p / ze - q / zb) * psi)))
    res = max(res, rel(Lm(n, ze**p * zb**q * psi), ze**p * zb**q * (Lm(n, psi) + I * a_ * sp.sin(th) * (p / ze - q / zb) * psi)))
assert res < mp.mpf(10)**(-30), res
ok("A1  conjugation rules of D_n^pm and L_n^pm by powers of zeta, zetabar, Delta (16 cases, residual %s)" % mp.nstr(res, 2))

# A2: reduced sources against the definitions (e:rec:def_S0), (e:rec:def_S4), (e:rec:def_em_ops)
Tll, Tlm, Tmm, Tkk, Tkmb, Tmbmb = [rf() for _ in range(6)]
jl, jk, jm, jmb = [rf() for _ in range(4)]


def opA(f, op, c): return op(f) + c * f


S0 = sp.Rational(1, 2) * opA(opA(Tlm, de, 2 * pib - 2 * bet) - opA(Tmm, D, -rhob), D, -4 * rho - rhob) \
    - sp.Rational(1, 2) * opA(opA(Tll, de, pib - 2 * alpb - 2 * bet) - opA(Tlm, D, -2 * rhob), de, pib - alpb - 3 * bet - 4 * tau)
S4 = sp.Rational(1, 2) * opA(opA(Tkmb, deb, -2 * taub + 2 * alp) - opA(Tmbmb, Dk, 2 * gam - 2 * gamb + mub), Dk, 3 * gam - gamb + 4 * mu + mub) \
    - sp.Rational(1, 2) * opA(opA(Tkk, deb, -taub + 2 * betb + 2 * alp) - opA(Tkmb, Dk, 2 * gam + 2 * mub), deb, -taub + betb + 3 * alp + 4 * pi_)
Sp0 = sp.Rational(1, 2) * (opA(jm, D, -2 * rho - rhob) - opA(jl, de, -bet - alpb - 2 * tau + pib))
Sp2 = -sp.Rational(1, 2) * (opA(jmb, Dk, gam - gamb + 2 * mu + mub) - opA(jk, deb, alp + betb + 2 * pi_ - taub))
# reduced forms (e:rec:sources_BL); for s = +-1 the factor mu_0/(4 pi) is left out
red_p2 = ze**-3 * (-Lp(-1, ze**4 * Lp(0, Tll / zb)) + s2 * (Dp(0, ze**4 * zb**-2 * Lp(-1, zb**2 * Tlm)) + Lp(-1, ze**4 * zb**-2 * Dp(0, zb**2 * Tlm)))
                   - 2 * Dp(0, ze**4 * Dp(0, zb * Tmm)))


def red_m2_terms(tkk, tkmb, tmbmb):
    return [Lm(-1, ze**4 * Lm(0, ze**2 * zb * tkk)), De / s2 * Dm(-1, ze**4 * zb**-2 * Lm(-1, ze**2 * zb**2 * tkmb)),
            De / s2 * Lm(-1, ze**4 * zb**-2 * Dm(-1, ze**2 * zb**2 * tkmb)), De**2 / 2 * Dm(0, ze**4 * Dm(0, ze**2 / zb * tmbmb))]


red_m2 = -ze**-3 * sum(red_m2_terms(Tkk, Tkmb, Tmbmb))
red_p1 = (Dp(0, ze**2 * zb * jm) - Lp(0, ze**2 * jl) / s2) / ze
red_m1 = (De / 2 * Dm(0, ze**3 * jmb) + Lm(0, ze**3 * zb * jk) / s2) / ze
r1 = rel(4 * rho2 * S0, red_p2)                 # rho^2 T^[2]  = 4 rho^2 S_0 T
r2 = rel(4 * ze**4 * rho2 * S4, red_m2)         # rho^2 T^[-2] = 4 rho^2 varrho^-4 S_4 T
r3 = rel(2 * rho2 * Sp0, red_p1)                # (4 pi/mu_0) rho^2 T^[1]  = 2 rho^2 S_phi0 j
r4 = rel(2 * ze**2 * rho2 * Sp2, red_m1)        # (4 pi/mu_0) rho^2 T^[-1] = 2 rho^2 varrho^-2 S_phi2 j
assert max(r1, r2, r3, r4) < mp.mpf(10)**(-30), (r1, r2, r3, r4)
bad = -ze**-3 * (Lm(-1, ze**4 * Lm(0, ze**2 * zb * Tkk)) + De / s2 * (Dm(-1, ze**4 * zb**-2 * Lm(-1, ze**2 * zb**2 * Tkmb))
                 + Lm(-1, ze**4 * zb**-2 * Dm(0, ze**2 * zb**2 * Tkmb))) + De**2 / 2 * Dm(0, ze**4 * Dm(0, ze**2 / zb * Tmbmb)))
ctrl = rel(4 * ze**4 * rho2 * S4, bad)
assert ctrl > mp.mpf(10)**(-4)
ok("A2  reduced forms of rho^2 T^[s], s = 2, -2, 1, -1, against the definitions (residuals %s, %s, %s, %s; control %s)"
   % tuple(mp.nstr(x, 2) for x in (r1, r2, r3, r4, ctrl)))

# A3: T_s [ e^{-i w t + i m phi} psi(r, theta) ] = - e^{...} (R_s + S_s) psi  for an arbitrary psi and any constant lambda
t, ph = sp.symbols('t phi', real=True)
lamc = sp.Rational(17, 5) + I / 3
res = 0
for s in (0, -1, -2, 1, 2):
    psi = rf()
    E = sp.exp(-I * w_ * t + I * mz * ph)
    F = E * psi
    Tpsi = ((r**2 + a_**2)**2 / De - a_**2 * sp.sin(th)**2) * sp.diff(F, t, 2) + 4 * m_ * a_ * r / De * sp.diff(F, t, ph) \
        + (a_**2 / De - 1 / sp.sin(th)**2) * sp.diff(F, ph, 2) - De**(-s) * sp.diff(De**(s + 1) * sp.diff(F, r), r) \
        - sp.diff(sp.sin(th) * sp.diff(F, th), th) / sp.sin(th) - 2 * s * (a_ * (r - m_) / De + I * sp.cos(th) / sp.sin(th)**2) * sp.diff(F, ph) \
        - 2 * s * (m_ * (r**2 - a_**2) / De - r - I * a_ * sp.cos(th)) * sp.diff(F, t) + (s**2 * cot**2 - s) * F
    A_ = lamc + 2 * a_ * mz * w_ - a_**2 * w_**2
    Rpsi = De**(-s) * sp.diff(De**(s + 1) * sp.diff(psi, r), r) + ((K**2 - 2 * I * s * (r - m_) * K) / De + 4 * I * s * w_ * r - lamc) * psi
    Spsi = sp.diff(sp.sin(th) * sp.diff(psi, th), th) / sp.sin(th) \
        + (a_**2 * w_**2 * sp.cos(th)**2 - 2 * a_ * w_ * s * sp.cos(th) - (mz + s * sp.cos(th))**2 / sp.sin(th)**2 + s + A_) * psi
    res = max(res, rel((Tpsi / E).subs({t: sp.Rational(1, 3), ph: sp.Rational(2, 7)}), -(Rpsi + Spsi)))
assert res < mp.mpf(10)**(-30), res
ok("A3  T_s[e^{-i w t + i m phi} psi] = - e^{...} (R_s + S_s) psi for an arbitrary psi(r, theta), s = 0, +-1, +-2 (residual %s)" % mp.nstr(res, 2))

# ------------------------------------------------------------------------------------------------------------------
print("B. Formal adjoints: the amplitudes as integrals of the source against the mode functions")
ra_, rb_ = sp.Integer(3), sp.Integer(6)
bump = ((r - ra_) * (rb_ - r))**4
x = sp.cos(th)
Rr = (1 + r**2 / 10) * sp.exp(I * r / 3)                                 # any smooth function of r
Sth = (1 + x)**2 * (1 + sp.Rational(3, 10) * x)                           # behaviour of a harmonic of spin weight -2, m = 2


def integ(e, nr=60, nt=120):
    fn = sp.lambdify((r, th), e * sp.sin(th), 'numpy')
    xr, wr = np.polynomial.legendre.leggauss(nr)
    xt, wt = np.polynomial.legendre.leggauss(nt)
    RR, TT = np.meshgrid(4.5 + 1.5 * xr, np.pi / 2 * (xt + 1), indexing='ij')
    return np.sum(fn(RR, TT) * np.outer(wr * 1.5, wt * np.pi / 2))


def axis(sig, mq):
    """Behaviour on the axis of a smooth function of spin weight sig and azimuthal number mq: (1-x)^(|mq+sig|/2) (1+x)^(|mq-sig|/2)."""
    return (s2 * sp.sin(th / 2))**abs(mq + sig) * (s2 * sp.cos(th / 2))**abs(mq - sig)


res, sizes = [], []
for mq in (2, 1, 0, -1, -2):
    Kq = (r**2 + a_**2) * w_ - a_ * mq
    Qq = a_ * w_ * sp.sin(th) - mq / sp.sin(th)
    def Dpq(n, g): return sp.diff(g, r) - I * Kq * g / De + n * Dep * g / De
    def Dmq(n, g): return sp.diff(g, r) + I * Kq * g / De + n * Dep * g / De
    def Lpq(n, g): return sp.diff(g, th) + Qq * g + n * cot * g
    def Lmq(n, g): return sp.diff(g, th) - Qq * g + n * cot * g
    h1 = ze**2 * zb * bump * axis(0, mq) * (1 + x / 3) * sp.exp(I * r / 5)                  # zeta^2 zetabar T_kk
    h2 = ze**2 * zb**2 * bump * axis(-1, mq) * (2 - x) * (1 + I * r / 7)                    # zeta^2 zetabar^2 T_kmbar
    h3 = ze**2 / zb * bump * axis(-2, mq) * (1 + x / 2) * sp.exp(-I * r / 3)                # zeta^2 T_mbarmbar / zetabar
    fq = ze**-3 * De**-2 * Rr * axis(-2, mq) * (1 + sp.Rational(3, 10) * x)                 # f^sharp
    lhs = [fq * Lmq(-1, ze**4 * Lmq(0, h1)), fq * De / s2 * Dmq(-1, ze**4 * zb**-2 * Lmq(-1, h2)),
           fq * De / s2 * Lmq(-1, ze**4 * zb**-2 * Dmq(-1, h2)), fq * De**2 / 2 * Dmq(0, ze**4 * Dmq(0, h3))]
    rhs = [h1 * Lpq(1, ze**4 * Lpq(2, fq)), h2 / s2 * Lpq(2, ze**4 * zb**-2 * Dpq(1, De * fq)),
           h2 / s2 * Dpq(1, ze**4 * zb**-2 * Lpq(2, De * fq)), h3 / 2 * Dpq(0, ze**4 * Dpq(0, De**2 * fq))]
    for u, v in zip(lhs, rhs):
        A, B = integ(u), integ(v)
        assert abs(A) > 1
        res.append(abs(A - B) / abs(A))
    # values on the axis: which of the three components is non-zero at theta = 0 or pi
    sizes.append([abs(complex(sp.N((h / bump).subs({r: 4, th: tv})))) > 1e-3 for h in (h1, h2, h3) for tv in (sp.Float(1e-9), sp.pi - sp.Float(1e-9))])
assert max(res) < 1e-11, res
nonzero = [any(sz[2 * i_] or sz[2 * i_ + 1] for sz in sizes) for i_ in range(3)]
assert all(nonzero), sizes
ok("B1  s = -2, m = 2, 1, 0, -1, -2: the four terms of the integrated-by-parts amplitude (20 integrals, largest relative difference %.1e)" % max(res))
f = ze**-3 * De**-2 * Rr * Sth
jmb_ = bump * sp.sin(th) * (1 + x) * (1 + I * r / 9)
jk_ = bump * sp.sin(th)**2 * (1 - x / 4) * sp.exp(I * r / 4)
f1 = Rr * sp.sin(th) * (1 + x) * (1 + x / 5) / (ze * De)
A = integ(-f1 * (De / 2 * Dm(0, ze**3 * jmb_) + Lm(0, ze**3 * zb * jk_) / s2))
B = integ(ze**3 * jmb_ * Dp(0, De * f1) / 2 + ze**3 * zb * jk_ * Lp(1, f1) / s2)
assert abs(A) > 1 and abs(A - B) / abs(A) < 1e-11
ok("B2  s = -1: integrated-by-parts amplitude (relative difference %.1e)" % (abs(A - B) / abs(A)))
# sin(theta) L_2^+ f -> 0 on the axis although f does not vanish at theta = 0 (case m = -s)
g = sp.lambdify(th, (sp.sin(th) * Lp(2, f)).subs(r, 4), 'mpmath')
f0 = sp.lambdify(th, f.subs(r, 4), 'mpmath')
v1, v2, v3 = abs(g(mp.mpf('1e-4'))), abs(g(mp.mpf('1e-8'))), abs(f0(mp.mpf('1e-8')))
assert v2 < 1e-12 and v1 / v2 > 1e3 and v3 > 1e-3
ok("B3  sin(theta) L_2^+ f = %s, %s at theta = 1e-4, 1e-8, whereas |f| = %s there" % (mp.nstr(v1, 2), mp.nstr(v2, 2), mp.nstr(v3, 3)))

# ------------------------------------------------------------------------------------------------------------------
print("C. Radial Green function and amplitudes (60 digits)")
mp.mp.dps = 60
j = mp.mpc(0, 1)
ra, rb = mp.mpf(3), mp.mpf(6)
NQ = 40
xg, wg = np.polynomial.legendre.leggauss(NQ)
nodes = [(ra + rb) / 2 + (rb - ra) / 2 * mp.mpf(float(v)) for v in xg]
wts = [(rb - ra) / 2 * mp.mpf(float(v)) for v in wg]


def Tsrc(rr): return ((rr - ra) * (rb - rr))**4 * mp.exp(j * rr / 2)
def dTsrc(rr): return (4 * ((rr - ra) * (rb - rr))**3 * (ra + rb - 2 * rr) + j / 2 * ((rr - ra) * (rb - rr))**4) * mp.exp(j * rr / 2)


def march(eq, r0, R, dR, targets):
    out = []
    for rt in targets:
        while rt != r0:
            step = (r0 - eq.rp) / 2
            r1 = rt if abs(rt - r0) <= step else (r0 + step if rt > r0 else r0 - step)
            R, dR = eq.taylor_step(r0, R, dR, r1)
            r0 = r1
        out.append((R, dR))
    return out


CASES = {}
for (s, av, wv, mzv, lv) in [(-2, '0.7', '0.6', 2, 2), (0, '0.9', '0.45', 1, 3)]:
    a2, w2 = mp.mpf(av), mp.mpf(wv)
    lam = mp.mpf(tr.lambda_true(s, lv, mzv, float(a2), float(w2)))      # eigenvalue in double precision, then treated as exact
    eq = tr.Radial(s, 1, a2, w2, mzv, lam)
    def Delta(rr): return rr * rr - 2 * rr + a2**2
    x0 = eq.eps / 4
    (Ri0, dRi0), _ = eq.horizon_basis(x0)
    vin = march(eq, eq.rp + x0, Ri0, dRi0, [ra] + nodes + [rb])
    rmax = mp.mpf(150)
    Ro, dRo = eq.infinity_series(+1, rmax)
    vup = march(eq, rmax, Ro, dRo, [rb] + nodes[::-1] + [ra])[::-1]
    allr = [ra] + nodes + [rb]
    Ws = [Delta(rr)**(s + 1) * (vin[i][0] * vup[i][1] - vup[i][0] * vin[i][1]) for i, rr in enumerate(allr)]
    W = Ws[0]
    Binc, Bref, Cup, Cref = eq.amplitudes()
    e1 = max(abs(w - W) for w in Ws) / abs(W)
    e2 = abs(W / (2 * j * w2 * Binc) - 1)
    e3 = abs(W / (4 * j * eq.rp * (eq.k - j * s * eq.kap) * Cup) - 1)
    assert max(e1, e2, e3) < mp.mpf(10)**(-25) and abs(W) > mp.mpf('0.01'), (e1, e2, e3)
    Iin = sum(wts[i] * vin[i + 1][0] * Delta(nodes[i])**s * Tsrc(nodes[i]) for i in range(NQ))
    Iup = sum(wts[i] * vup[i + 1][0] * Delta(nodes[i])**s * Tsrc(nodes[i]) for i in range(NQ))
    Zinf, ZH = Iin / W, Iup / W
    # independent check: the solution equal to Z^H R^in at r_a, integrated through the source, is Z^infty R^up at r_b
    af, wf = float(a2), float(w2)

    def rhs_(rr, y, s=s, af=af, wf=wf, mzv=mzv, lam=float(lam)):
        D_ = rr * rr - 2 * rr + af**2
        K_ = (rr * rr + af**2) * wf - af * mzv
        Pi = (K_ * K_ - 2j * s * (rr - 1) * K_) / D_ + 4j * s * wf * rr - lam
        Ts = ((rr - 3) * (6 - rr))**4 * np.exp(0.5j * rr)
        return [y[1], (Ts - Pi * y[0] - (s + 1) * 2 * (rr - 1) * y[1]) / D_]

    sol = solve_ivp(rhs_, [3.0, 6.0], [complex(ZH * vin[0][0]), complex(ZH * vin[0][1])], method='DOP853', rtol=1e-13, atol=1e-13)
    yb = sol.y[:, -1]
    e4 = max(abs(yb[0] - complex(Zinf * vup[-1][0])) / abs(yb[0]), abs(yb[1] - complex(Zinf * vup[-1][1])) / abs(yb[1]))
    assert e4 < 1e-10, e4
    CASES[s] = dict(eq=eq, lam=lam, a=a2, w=w2, mz=mzv, vin=vin, vup=vup, W=W, Iin=Iin, Iup=Iup, Zinf=Zinf, ZH=ZH)
    ok("C%d  s = %d, a = %s, omega = %s, m = %d, l = %d: W constant (%s), W = 2 i w B^inc (%s), W = 4 i m r_+ (k - i s kappa) C^up (%s)"
       % (1 if s else 3, s, av, wv, mzv, lv, mp.nstr(e1, 2), mp.nstr(e2, 2), mp.nstr(e3, 2)))
    ok("C%d  ... Z^infty = %s, Z^H = %s; initial value problem across the source: relative difference %.1e"
       % (2 if s else 4, mp.nstr(Zinf, 8), mp.nstr(ZH, 8), e4))

# ------------------------------------------------------------------------------------------------------------------
print("D. Sasaki-Nakamura form of the sourced equation")
rs = sp.symbols('r')
Df, Vf, alf, bef, Tf, Rf = [sp.Function(n)(rs) for n in ('Delta', 'V', 'alpha', 'beta', 'T', 'R')]
R2 = (sp.diff(Df, rs) / Df) * sp.diff(Rf, rs) + (Vf * Rf + Tf) / Df          # Delta^2 (R'/Delta)' = V R + T


def dd(e): return sp.diff(e, rs).subs(sp.Derivative(Rf, (rs, 2)), R2)


pf = alf + sp.diff(bef, rs) / Df
af_ = sp.diff(alf, rs) + bef * Vf / Df**2
etaf = alf * pf - bef / Df * af_
chi = alf * Rf + bef / Df * sp.diff(Rf, rs)
chi1 = dd(chi)
chi2 = dd(chi1)
U1 = Df / etaf * ((sp.diff(af_, rs) + pf * Vf / Df) * pf - (af_ + sp.diff(pf, rs) + pf * sp.diff(Df, rs) / Df) * af_)
lhs_chi = Df * chi2 - sp.diff(Df, rs) * chi1 - Df * sp.diff(etaf, rs) / etaf * chi1 - U1 * chi
Tchi = bef / Df * sp.diff(Tf, rs) + (alf + 2 * sp.diff(bef, rs) / Df - 3 * bef * sp.diff(Df, rs) / Df**2 - bef * sp.diff(etaf, rs) / (etaf * Df)) * Tf
assert sp.simplify(lhs_chi - Tchi) == 0
assert sp.simplify(chi1 - (af_ * Rf + pf * sp.diff(Rf, rs) + bef * Tf / Df**2)) == 0
assert sp.simplify((pf * chi - bef / Df * (chi1 - bef * Tf / Df**2)) / etaf - Rf) == 0
# passage to X = (r^2+a^2)^(1/2) chi / Delta and to the tortoise coordinate, for generic chi, eta, U_1 (Kerr Delta)
a_s = sp.symbols('a', positive=True)
chig, etag, U1g = [sp.Function(n)(rs) for n in ('chi', 'eta', 'U_1')]
Dk_ = rs**2 - 2 * rs + a_s**2
def ds(e): return Dk_ / (rs**2 + a_s**2) * sp.diff(e, rs)
Xg = sp.sqrt(rs**2 + a_s**2) / Dk_ * chig
Fg = ds(etag) / etag
Gg = -2 * (rs - 1) / (rs**2 + a_s**2) + rs * Dk_ / (rs**2 + a_s**2)**2
Ug = Dk_ * U1g / (rs**2 + a_s**2)**2 + Gg**2 + ds(Gg) - Fg * Gg
lhsX = ds(ds(Xg)) - Fg * ds(Xg) - Ug * Xg
lhsc = Dk_**2 * sp.diff(sp.diff(chig, rs) / Dk_, rs) - Dk_ * sp.diff(etag, rs) / etag * sp.diff(chig, rs) - U1g * chig
assert sp.simplify(lhsX - lhsc / (rs**2 + a_s**2)**sp.Rational(3, 2)) == 0
ok("D1  equation for chi with the source T_chi, chi', inverse formula (generic functions); T_X = T_chi/(r^2+a^2)^(3/2) (symbolic)")

c = CASES[-2]
eq, lam, a2, w2, mzv = c['eq'], c['lam'], c['a'], c['w'], c['mz']
aw = a2 * w2
c0 = lam * (lam + 2) - 12 * aw * (aw - mzv) - 12 * j * w2
c1 = 8 * j * a2 * (3 * aw - lam * (aw - mzv))
c2 = -24 * j * a2 * (aw - mzv) + 12 * a2**2 * (1 - 2 * (aw - mzv)**2)
c3 = 24 * j * a2**3 * (aw - mzv) - 24 * a2**2
c4 = 12 * a2**4


def SN(rr):
    D_ = rr * rr - 2 * rr + a2**2
    Dp_ = 2 * (rr - 1)
    K_ = (rr * rr + a2**2) * w2 - a2 * mzv
    V_ = -(K_ * K_ + 4 * j * (rr - 1) * K_) / D_ + 8 * j * w2 * rr + lam
    be = 2 * D_ * (-j * K_ + rr - 1 - 2 * D_ / rr)
    bep = 2 * Dp_ * (-j * K_ + rr - 1 - 2 * D_ / rr) + 2 * D_ * (-2 * j * rr * w2 + 1 - 2 * Dp_ / rr + 2 * D_ / rr**2)
    al = -j * K_ * be / D_**2 + 6 * j * w2 * rr + lam + 6 * D_ / rr**2
    alp_ = -j * (2 * rr * w2 * be + K_ * bep) / D_**2 + 2 * j * K_ * be * Dp_ / D_**3 + 6 * j * w2 + 6 * Dp_ / rr**2 - 12 * D_ / rr**3
    eta = c0 + c1 / rr + c2 / rr**2 + c3 / rr**3 + c4 / rr**4
    etap = -c1 / rr**2 - 2 * c2 / rr**3 - 3 * c3 / rr**4 - 4 * c4 / rr**5
    return dict(D=D_, Dp=Dp_, V=V_, al=al, alp=alp_, be=be, bep=bep, eta=eta, etap=etap)


def Xpair(rr, R, dR):
    """X and dX/dr_* of a solution of the homogeneous equation."""
    q = SN(rr)
    chi_ = q['al'] * R + q['be'] / q['D'] * dR
    dchi = (q['alp'] + q['be'] * q['V'] / q['D']**2) * R + (q['al'] + q['bep'] / q['D']) * dR
    ups = mp.sqrt(rr * rr + a2**2) / q['D']
    dups = rr / mp.sqrt(rr * rr + a2**2) / q['D'] - mp.sqrt(rr * rr + a2**2) * q['Dp'] / q['D']**2
    return ups * chi_, q['D'] / (rr * rr + a2**2) * (dups * chi_ + ups * dchi), q


# eta of (e:teu:SN_eta) against its definition alpha p - beta a / Delta, and the Wronskian of X^in, X^up
e_eta, e_w = 0, 0
for i in (5, 20, 33):
    rr = nodes[i]
    Xi, dXi, q = Xpair(rr, *c['vin'][i + 1])
    Xu, dXu, _ = Xpair(rr, *c['vup'][i + 1])
    eta_def = q['al'] * (q['al'] + q['bep'] / q['D']) - q['be'] / q['D'] * (q['alp'] + q['be'] * q['V'] / q['D']**2)
    e_eta = max(e_eta, abs(eta_def / q['eta'] - 1))
    e_w = max(e_w, abs((Xi * dXu - Xu * dXi) / (q['eta'] * c['W']) - 1))
assert e_eta < mp.mpf(10)**(-30) and e_w < mp.mpf(10)**(-30), (e_eta, e_w)
ok("D2  eta = alpha p - beta a/Delta (%s); X^in dX^up/dr_* - X^up dX^in/dr_* = eta W (%s)" % (mp.nstr(e_eta, 2), mp.nstr(e_w, 2)))
IXin, IXup, etamin = 0, 0, mp.inf
for i in range(NQ):
    rr = nodes[i]
    Xi, _, q = Xpair(rr, *c['vin'][i + 1])
    Xu, _, _ = Xpair(rr, *c['vup'][i + 1])
    Tchi_ = q['be'] / q['D'] * dTsrc(rr) + (q['al'] + 2 * q['bep'] / q['D'] - 3 * q['be'] * q['Dp'] / q['D']**2 - q['be'] * q['etap'] / (q['eta'] * q['D'])) * Tsrc(rr)
    TX = Tchi_ / (rr * rr + a2**2)**mp.mpf('1.5')
    jac = (rr * rr + a2**2) / q['D']                      # dr_* = jac dr
    IXin += wts[i] * Xi * TX / q['eta'] * jac
    IXup += wts[i] * Xu * TX / q['eta'] * jac
    etamin = min(etamin, abs(q['eta']))
e5, e6 = abs(IXin / c['Iin'] - 1), abs(IXup / c['Iup'] - 1)
assert max(e5, e6) < mp.mpf(10)**(-12) and etamin > 1, (e5, e6, etamin)
ok("D3  Z^infty and Z^H from the Sasaki-Nakamura source = those of part C (relative differences %s, %s; min |eta| = %s)"
   % (mp.nstr(e5, 2), mp.nstr(e6, 2), mp.nstr(etamin, 4)))

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHK[0], time.time() - T0))
