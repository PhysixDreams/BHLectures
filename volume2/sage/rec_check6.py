#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.6 "From the Weyl scalars to the Hertz potential", first part: checks.

Usage:  python3 rec_check6.py          (SymPy + mpmath, module kerr_np.py; about ten minutes;
        REC6_FAST=1 python3 rec_check6.py skips the covariant check of Part D and takes about four minutes)

Kerr, m = 1, a = 3/5, Boyer-Lindquist coordinates; two tetrads: Kinnersley, and its image by a rotation of class III with
non-constant parameters (eps != 0).  Numerical comparisons with 40 digits at two points; "relative difference" of X and Y means
|X - Y|/(|X| + |Y|).

Part A  identities of the background: D pibar + delta rhobar = (alphabar + beta) rhobar + (eps - epsbar) pibar   (e:rec:D_pib),
        delta pibar = - pibar^2 - (alphabar - beta) pibar, and the commutation lemma with four weights   (e:rec:commutator_gen)
Part B  tetrad form of the operators P_0 and P_4: delta Riem(l,m,l,m) and delta Riem(k,mbar,k,mbar) of a generic h (ten unrelated
        components) against (e:rec:P0_tetrad), (e:rec:P4_tetrad); (L_xi g)(m,m) = 2 (delta - beta + alphabar) xi_m; the two
        operator identities (e:rec:P0_gauge_a), (e:rec:P0_gauge_b) of the proof
Part C  Kerr: reduced forms (e:rec:P0_Kerr), (e:rec:P4_Kerr) with the operators D_n^+-, L_n^+-
Part D  Weyl scalars of Re S_0^dagger psi for a generic psi: P_0 (S_0^dagger psi) = 0, Psi_0 = (1/8) (D_0^+)^4 psibar   (e:rec:Psi0_IRG),
        zeta^4 P_4 (conj S_0^dagger psi) = (1/16) L_{-1}^- L_0^- L_1^- L_2^- psibar   (e:rec:Psi4_IRG); kernel examples
Part E  modes: Psi_0 of the potential e^{-i w t + i m phi} S P for local solutions of the radial and angular equations; inversion
        formula with the Starobinsky constant   (e:rec:inversion_mode); preview of the second part: for a solution psi of
        T_{-2} psi = 0, zeta^4 P_4 (S_0^dagger psi) equals - (3/4) m d_t psi at the base point (not proved in this part)
"""
import os
import sys
import time
import random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import mpmath as mp
import kerr_np as kn

T0 = time.time()
FAST = bool(os.environ.get('REC6_FAST'))          # skips the covariant check of Part D (about 6 minutes)
I = sp.I
half = sp.Rational(1, 2)
s2 = sp.sqrt(2)
NCHECK = [0]


def ok(label, value, tol, extra=""):
    v = float(value)
    assert v < tol, "FAILED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-100s %.1e %s" % (label, v, extra), flush=True)


def big(label, value, floor):
    v = float(value)
    assert v > floor, "NEGATIVE CONTROL NOT DETECTED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-100s %.1e (must be > %.0e)" % (label, v, floor), flush=True)


K = kn.setup()
t, r, th, ph = K.X
a, m = K.a, K.m
KIN = kn.kinnersley(K)
ROT = kn.rotate(K, KIN, 1 + r / 7 + sp.cos(th) / 5, r / 3 + sp.sin(th) / 2)
ze, zb, De, Sig = K.zet, K.zetb, K.Dl, K.Sig
sn, cs = sp.sin(th), sp.cos(th)
cot = cs / sn
random.seed(23)


def rf():
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5)) \
        * sp.exp(I * (sp.Rational(random.randint(-5, 5), 7) * t + random.randint(-2, 2) * ph))


def cj(e):
    """complex conjugate of an expression built on real symbols"""
    return sp.sympify(e).xreplace({sp.I: -sp.I})


mp.mp.dps = 40
JJ = sp.Symbol('JJ')
PTS = [(mp.mpf(1) / 3, mp.mpf('3.1'), mp.mpf('0.7'), mp.mpf(2) / 7), (mp.mpf(1) / 3, mp.mpf('2.3'), mp.mpf('2.1'), mp.mpf(2) / 7)]


def evaluator(exprs):
    f = sp.lambdify((t, r, th, ph, JJ), [sp.sympify(e).xreplace({sp.I: JJ}) for e in exprs], modules='mpmath', cse=True)
    return lambda pt: [mp.mpc(v) for v in f(*pt, mp.mpc(0, 1))]


def rel_list(pairs, pts=None):
    ev = evaluator([x for pr in pairs for x in pr])
    out = mp.mpf(0)
    for pt in (pts or PTS):
        v = ev(pt)
        for i in range(len(pairs)):
            X_, Y_ = v[2 * i], v[2 * i + 1]
            assert abs(X_) > mp.mpf(10)**(-12), "trivial comparison (pair %d)" % i
            out = max(out, abs(X_ - Y_) / (abs(X_) + abs(Y_)))
    return out


def tiny_list(exprs, refs, pts=None):
    ev = evaluator(list(exprs) + list(refs))
    out = mp.mpf(0)
    n = len(exprs)
    for pt in (pts or PTS):
        v = ev(pt)
        ref = max(abs(x) for x in v[n:])
        assert ref > mp.mpf(10)**(-12)
        out = max(out, max(abs(x) for x in v[:n]) / ref)
    return out


def contract(M, u, v):
    return sum(M[A, B] * u[A] * v[B] for A in range(4) for B in range(4))


def names(T):
    c = T['c']
    return (c['eps'], c['epsb'], c['rho'], c['rhob'], c['mu'], c['mub'], c['gam'], c['gamb'],
            c['tau'], c['taub'], c['pi'], c['pib'], c['bet'], c['betb'], c['alp'], c['alpb'])


def P0_tetrad(T, h_ll, h_lm, h_mm):
    """(e:rec:P0_tetrad)"""
    eps, epb, rho, rhb, mu, mub, gam, gab, tau, tab, pi_, pib, bet, beb, alp, alb = names(T)
    D, de = kn.vec(K, T['l']), kn.vec(K, T['m'])
    A1 = lambda F: D(F) + (-3 * eps + epb - rhb) * F
    A2 = lambda F: D(F) + (-2 * eps + 2 * epb - rhb) * F
    C1 = lambda F: de(F) + (-3 * bet - alb + pib) * F
    C2 = lambda F: de(F) + (-2 * bet - 2 * alb + pib) * F
    Mop = lambda F: A1(de(F) + (2 * pib - 2 * bet) * F) + C1(D(F) + (-2 * rhb - 2 * eps) * F)
    return -half * (C1(C2(h_ll)) + A1(A2(h_mm)) - Mop(h_lm))


def P4_tetrad(T, h_kk, h_kmb, h_mbmb):
    """(e:rec:P4_tetrad)"""
    eps, epb, rho, rhb, mu, mub, gam, gab, tau, tab, pi_, pib, bet, beb, alp, alb = names(T)
    Dk, deb = kn.vec(K, T['k']), kn.vec(K, T['mb'])
    A1 = lambda F: Dk(F) + (3 * gam - gab + mub) * F
    A2 = lambda F: Dk(F) + (2 * gam - 2 * gab + mub) * F
    C1 = lambda F: deb(F) + (3 * alp + beb - tab) * F
    C2 = lambda F: deb(F) + (2 * alp + 2 * beb - tab) * F
    Mop = lambda F: A1(deb(F) + (-2 * tab + 2 * alp) * F) + C1(Dk(F) + (2 * mub + 2 * gam) * F)
    return -half * (C1(C2(h_kk)) + A1(A2(h_mbmb)) - Mop(h_kmb))


# ==================================================================================================================
print("Part A: identities of the background", flush=True)
F = rf()
pw, pp, qw, qt = sp.Rational(3, 2), sp.Rational(-5, 3), sp.Rational(2, 7), sp.Rational(-4, 5)       # p, p', q, q~
for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    eps, epb, rho, rhb, mu, mub, gam, gab, tau, tab, pi_, pib, bet, beb, alp, alb = names(T)
    D, de = kn.vec(K, T['l']), kn.vec(K, T['m'])
    e = rel_list([(D(pib) + de(rhb), (alb + bet) * rhb + (eps - epb) * pib),
                  (de(pib), -pib**2 - (alb - bet) * pib),
                  (D(rhb), rhb**2 + (eps + epb) * rhb),
                  (D(alb) - de(epb), (rhb + eps - 2 * epb) * alb - bet * epb + (epb + rhb) * pib)])
    ok("A [%s] D pib + delta rhob, delta pib, D rhob, D alphab - delta epsb" % name, e, 1e-30)
    lhs = (lambda G: D(G) + (-(pw + 1) * eps - (pp - 1) * epb + qw * rho + (qt - 1) * rhb) * G)(de(F) + (-pw * bet - pp * alb + qw * tau - qt * pib) * F)
    rhs = (lambda G: de(G) + (-(pw + 1) * bet - (pp + 1) * alb + qw * tau + (1 - qt) * pib) * G)(D(F) + (-pw * eps - pp * epb + qw * rho + qt * rhb) * F)
    ok("A [%s] commutation lemma with the weights (p, p', q, q~): difference = - p' rhob pib F" % name, rel_list([(lhs - rhs, -pp * rhb * pib * F)]), 1e-28)
    if name == "Kinnersley":
        big("A negative control: the two sides compared without the term - p' rhob pib F", rel_list([(lhs, rhs)]), 1e-8)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part B: tetrad form of P_0 and P_4", flush=True)
hc = [[None] * 4 for _ in range(4)]
for A in range(4):
    for B in range(A, 4):
        hc[A][B] = hc[B][A] = rf()
h = sp.Matrix(4, 4, lambda A, B: hc[A][B])
tc = time.time()
Xr, dRic = kn.curvature(K, h)
print("  linearized Riemann tensor of a generic h: %.0f s" % (time.time() - tc), flush=True)


def riem4(u1, u2, u3, u4):
    return sum(Xr[(A, B, C, D_)] * u1[A] * u2[B] * u3[C] * u4[D_] for A in range(4) for B in range(4) for C in range(4) for D_ in range(4)
               if Xr[(A, B, C, D_)] != 0)


for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    l, k, mv, mb = T['l'], T['k'], T['m'], T['mb']
    P0 = riem4(l, mv, l, mv)
    P4 = riem4(k, mb, k, mb)
    f0 = P0_tetrad(T, contract(h, l, l), contract(h, l, mv), contract(h, mv, mv))
    f4 = P4_tetrad(T, contract(h, k, k), contract(h, k, mb), contract(h, mb, mb))
    ok("B [%s] P_0 h and P_4 h against the tetrad forms (e:rec:P0_tetrad), (e:rec:P4_tetrad)" % name, rel_list([(P0, f0), (P4, f4)]), 1e-28)
    if name == "Kinnersley":
        eps, epb, rho, rhb, mu, mub, gam, gab, tau, tab, pi_, pib, bet, beb, alp, alb = names(T)
        D, de = kn.vec(K, T['l']), kn.vec(K, T['m'])
        bad = f0 + rhb * rhb * contract(h, mv, mv)
        big("B negative control: a term 2 rhob^2 h_mm subtracted from the bracket of (e:rec:P0_tetrad)", rel_list([(P0, bad)]), 1e-4)
# gauge vectors
xi_up = [rf() for _ in range(4)]
xi_cov = [sum(K.g[A, B] * xi_up[B] for B in range(4)) for A in range(4)]
Lg = sp.Matrix(4, 4, lambda A, B: sum(xi_up[C] * sp.diff(K.g[A, B], K.X[C]) + K.g[C, B] * sp.diff(xi_up[C], K.X[A]) + K.g[A, C] * sp.diff(xi_up[C], K.X[B]) for C in range(4)))
for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    eps, epb, rho, rhb, mu, mub, gam, gab, tau, tab, pi_, pib, bet, beb, alp, alb = names(T)
    D, de = kn.vec(K, T['l']), kn.vec(K, T['m'])
    x_l, x_m = [sum(xi_cov[A] * T[n][A] for A in range(4)) for n in ('l', 'm')]
    ok("B [%s] (L_xi g)(m,m) = 2 (delta - beta + alphabar) xi_m" % name, rel_list([(contract(Lg, T['m'], T['m']), 2 * (de(x_m) + (alb - bet) * x_m))]), 1e-30)
    A1 = lambda G: D(G) + (-3 * eps + epb - rhb) * G
    A2 = lambda G: D(G) + (-2 * eps + 2 * epb - rhb) * G
    C1 = lambda G: de(G) + (-3 * bet - alb + pib) * G
    C2 = lambda G: de(G) + (-2 * bet - 2 * alb + pib) * G
    Mop = lambda G: A1(de(G) + (2 * pib - 2 * bet) * G) + C1(D(G) + (-2 * rhb - 2 * eps) * G)
    ida = (2 * A1(A2(de(F) + (alb - bet) * F)), Mop(D(F) + (-eps + epb + rhb) * F))
    idb = (Mop(de(F) + (-alb - bet - pib) * F), 2 * C1(C2(D(F) + (-eps - epb) * F)))
    ok("B [%s] operator identities (e:rec:P0_gauge_a), (e:rec:P0_gauge_b)" % name, rel_list([ida, idb]), 1e-26)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part C: reduced forms on the Kerr spacetime", flush=True)
Kop = lambda G: (r**2 + a**2) * sp.diff(G, t) + a * sp.diff(G, ph)
Qop = lambda G: I * a * sn * sp.diff(G, t) + I / sn * sp.diff(G, ph)
Dp = lambda n, G: sp.diff(G, r) + Kop(G) / De + n * sp.diff(De, r) / De * G
Dm = lambda n, G: sp.diff(G, r) - Kop(G) / De + n * sp.diff(De, r) / De * G
Lp = lambda n, G: sp.diff(G, th) + Qop(G) + n * cot * G
Lm = lambda n, G: sp.diff(G, th) - Qop(G) + n * cot * G


def P0_Kerr(h_ll, h_lm, h_mm):
    """(e:rec:P0_Kerr)"""
    return -(Lp(-1, Lp(0, h_ll / zb)) + 2 * Dp(0, Dp(0, zb * h_mm))
             - s2 * (Dp(0, Lp(-1, zb**2 * h_lm) / zb**2) + Lp(-1, Dp(0, zb**2 * h_lm) / zb**2))) / (4 * zb)


def P4_Kerr(h_kk, h_kmb, h_mbmb):
    """(e:rec:P4_Kerr)"""
    return -(Lm(-1, Lm(0, ze**2 * zb * h_kk)) + De**2 / 2 * Dm(0, Dm(0, ze**2 / zb * h_mbmb))
             + De / s2 * (Dm(-1, Lm(-1, ze**2 * zb**2 * h_kmb) / zb**2) + Lm(-1, Dm(-1, ze**2 * zb**2 * h_kmb) / zb**2))) / (4 * ze**4 * zb)


l, k, mv, mb = KIN['l'], KIN['k'], KIN['m'], KIN['mb']
g1, g2, g3 = rf(), rf(), rf()
ok("C reduced forms (e:rec:P0_Kerr), (e:rec:P4_Kerr) against the tetrad forms, generic components",
   rel_list([(P0_tetrad(KIN, g1, g2, g3), P0_Kerr(g1, g2, g3)), (P4_tetrad(KIN, g1, g2, g3), P4_Kerr(g1, g2, g3))]), 1e-28)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part D: Weyl scalars of the perturbation generated by a Hertz potential (generic psi)", flush=True)


def S0dag_Kerr(psi):
    """components kk, mbar-mbar, k-mbar of the complex tensor S_0^dagger psi   (e:rec:IRG_Kerr)"""
    pt_ = psi / ze**3
    hkk = -Lp(1, ze**4 * Lp(2, pt_)) / (4 * ze * zb**2)
    hmbmb = -Dp(0, ze**4 * Dp(0, pt_)) / (2 * ze)
    hkmb = -zb / (4 * s2 * ze) * (Dp(0, ze**4 / zb**2 * Lp(2, pt_)) + Lp(2, ze**4 / zb**2 * Dp(0, pt_)))
    return hkk, hmbmb, hkmb


psi = rf() + rf()
psib = cj(psi)
tkk, tmbmb, tkmb = S0dag_Kerr(psi)
# t = t_kk l l + t_mbmb m m - t_kmb (l m + m l);  tbar = conj
# Psi_0 of Re t = (1/2) P_0(tbar) (P_0 t = 0 since t(l,.) = 0 and t(m,m) = 0): components of tbar: (l,l) = 0, (l,m) = 0, (m,m) = conj(t_mbmb)
Psi0 = half * P0_Kerr(0, 0, cj(tmbmb))
D4 = Dp(0, Dp(0, Dp(0, Dp(0, psib))))
ok("D Psi_0 [Re S_0^dagger psi] = (1/8) (D_0^+)^4 psibar   (e:rec:Psi0_IRG)", rel_list([(Psi0, D4 / 8)]), 1e-28)
big("D negative control: coefficient 1/4 instead of 1/8", rel_list([(Psi0, D4 / 4)]), 1e-1)
# Psi_4: tbar has the components (k,k) = conj(t_kk), (k,mbar) = 0, (mbar,mbar) = 0
Psi4_bar = half * P4_Kerr(cj(tkk), 0, 0)
L4 = Lm(-1, Lm(0, Lm(1, Lm(2, psib))))
ok("D zeta^4 x [part of Psi_4 that is antilinear in psi] = (1/32) L_{-1}^- L_0^- L_1^- L_2^- psibar   (e:rec:Psi4_IRG)", rel_list([(ze**4 * Psi4_bar, L4 / 32)]), 1e-28)
psi1 = sp.exp(I * (sp.Rational(2, 7) * t - ph)) * (r + 2 / r) * sp.cos(th + sp.Rational(3, 5)) * (1 + I / 3)
if not FAST:
    # check on the full tensor, through the covariant definition, for a simpler potential (one term)
    COV = kn.covectors(K, KIN)
    l_, k_, m_, mb_ = COV['l'], COV['k'], COV['m'], COV['mb']
    tkk1, tmm1, tkm1 = S0dag_Kerr(psi1)
    tt = sp.Matrix(4, 4, lambda A, B: tkk1 * l_[A] * l_[B] + tmm1 * m_[A] * m_[B] - tkm1 * (l_[A] * m_[B] + m_[A] * l_[B]))
    hre = (tt + tt.applyfunc(cj)) / 2
    tc = time.time()
    Xr, _ = kn.curvature(K, hre)
    print("  linearized Riemann tensor of Re S_0^dagger psi: %.0f s" % (time.time() - tc), flush=True)
    P0_cov = riem4(l, mv, l, mv)
    P4_cov = riem4(k, mb, k, mb)
    psi1b = cj(psi1)
    ok("D covariant check: delta Riem(l,m,l,m) of Re S_0^dagger psi = (1/8) (D_0^+)^4 psibar", rel_list([(P0_cov, Dp(0, Dp(0, Dp(0, Dp(0, psi1b)))) / 8)]), 1e-26)
    P4_lin = half * P4_Kerr(tkk1, tkm1, tmm1)
    ok("D covariant check: zeta^4 delta Riem(k,mb,k,mb) = (1/32) L^-L^-L^-L^- psibar + (1/2) zeta^4 P_4 (S_0^dagger psi)",
       rel_list([(ze**4 * P4_cov, Lm(-1, Lm(0, Lm(1, Lm(2, psi1b)))) / 32 + ze**4 * P4_lin)]), 1e-26)
# kernel: psi = zeta^3 A + B (Lemma p:rec:kernel_S0) and psi_J
c0 = sp.Rational(1, 7) + I / 3
psiJ = 4 * I * m * (cs**3 - 3 * cs + 3 * c0) / (3 * sn**2)
assert sp.simplify(sp.diff(psiJ, r)) == 0
e = sp.simplify(Lm(-1, Lm(0, Lm(1, Lm(2, cj(psiJ))))))
assert e == 0
NCHECK[0] += 1
print("  [ok] (D_0^+)^4 conj(psi_J) = 0 and L_{-1}^- L_0^- L_1^- L_2^- conj(psi_J) = 0   (exact)", flush=True)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part E: modes", flush=True)
w0, mz0, lam = sp.Rational(3, 10), 2, sp.Rational(17, 5)
r0, c0_, s0_ = sp.Rational(31, 10), sp.Rational(3, 5), sp.Rational(4, 5)
tht0 = sp.acos(c0_)
Dep = sp.diff(De, r)


def local_solution(s, lam_, Rdata, Sdata, N, w=w0, mz=mz0):
    """Exact Taylor coefficients at the base point, up to order N-1, of local solutions R(r), S(theta) of the radial and angular
    Teukolsky equations (e:teu:radial_op), (e:teu:angular_op) (same construction as in rec_check3.py)."""
    Kf = (r**2 + a**2) * w - a * mz
    Pi = (Kf**2 - 2 * I * s * (r - m) * Kf) / De + 4 * I * s * w * r - lam_
    A_, B_ = [sp.Integer(1), sp.Integer(0)], [sp.Integer(0), sp.Integer(1)]
    for n in range(1, N):
        An, Bn = A_[-1], B_[-1]
        A_.append(sp.diff(An, r) - Bn * Pi / De)
        B_.append(An + sp.diff(Bn, r) - Bn * (s + 1) * Dep / De)
    Rn = [sp.simplify((A_[n] * Rdata[0] + B_[n] * Rdata[1]).subs(r, r0)) for n in range(N)]
    Aang = lam_ + 2 * a * mz * w - a**2 * w**2
    Qf = a**2 * w**2 * cs**2 - 2 * a * w * s * cs - (mz + s * cs)**2 / sn**2 + s + Aang
    A_, B_ = [sp.Integer(1), sp.Integer(0)], [sp.Integer(0), sp.Integer(1)]
    for n in range(1, N):
        An, Bn = A_[-1], B_[-1]
        A_.append(sp.diff(An, th) - Bn * Qf)
        B_.append(An + sp.diff(Bn, th) - Bn * cot)
    Sn = [sp.simplify((A_[n] * Sdata[0] + B_[n] * Sdata[1]).subs({cs: c0_, sn: s0_})) for n in range(N)]
    Rpol = sum(Rn[n] * (r - r0)**n / sp.factorial(n) for n in range(N))
    Spol = sum(Sn[n] * (th - tht0)**n / sp.factorial(n) for n in range(N))
    return Rpol, Spol, Rn, Sn


def Teuk(s, F_):
    """Teukolsky operator (e:teu:def_T)"""
    return (((r**2 + a**2)**2 / De - a**2 * sn**2) * sp.diff(F_, t, 2) + 4 * m * a * r / De * sp.diff(F_, t, ph) + (a**2 / De - 1 / sn**2) * sp.diff(F_, ph, 2)
            - De**(-s) * sp.diff(De**(s + 1) * sp.diff(F_, r), r) - sp.diff(sn * sp.diff(F_, th), th) / sn
            - 2 * s * (a * (r - m) / De + I * cs / sn**2) * sp.diff(F_, ph) - 2 * s * (m * (r**2 - a**2) / De - r - I * a * cs) * sp.diff(F_, t) + (s**2 * cot**2 - s) * F_)


mp.mp.dps = 60
BASE = [(mp.mpf(0), mp.mpf(31) / 10, mp.acos(mp.mpf(3) / 5), mp.mpf(0))]
ok("E T_{-2} = - (Delta D_{-1}^- D_0^+ + L_{-1}^- L_2^+ + 6 zetabar d_t) on a generic function",
   rel_list([(Teuk(-2, psi), -(De * Dm(-1, Dp(0, psi)) + Lm(-1, Lp(2, psi)) + 6 * zb * sp.diff(psi, t)))]), 1e-28)
NT = 7
# potential: a mode solution of T_{-2} psi = 0 (separation constant lam, real, arbitrary: local solutions)
Rdat, Sdat = (sp.Rational(2, 3) + I / 5, sp.Rational(-1, 4) + I / 2), (sp.Integer(1), sp.Rational(1, 3))
Rp, Sp, Rn, Sn = local_solution(-2, lam, Rdat, Sdat, NT)
mode = sp.exp(-I * w0 * t + I * mz0 * ph)
psi = mode * Rp * Sp
tpsi = Teuk(-2, psi)
ok("E the local mode solves T_{-2} psi = 0 at the base point, with its derivatives up to order 2",
   tiny_list([tpsi, sp.diff(tpsi, r), sp.diff(tpsi, th), sp.diff(tpsi, r, 2), sp.diff(tpsi, th, 2), sp.diff(tpsi, r, th)], [psi], BASE), 1e-40)
# Psi_0 of the mode: (1/8) conj{ mode S (D_0^+)^4 P } is a solution of T_2
Psi0m = Dp(0, Dp(0, Dp(0, Dp(0, cj(psi))))) / 8
tP = Teuk(2, Psi0m)
ok("E Psi_0 = (1/8) (D_0^+)^4 psibar solves T_2 Psi_0 = 0 at the base point", tiny_list([tP], [Psi0m / r**2], BASE), 1e-38)
# radial functions only: ordinary operators (e:teu:DL_modes), exact arithmetic at the base point
Kf = (r**2 + a**2) * w0 - a * mz0
dp = lambda f: sp.diff(f, r) - I * Kf / De * f
dm = lambda f: sp.diff(f, r) + I * Kf / De * f
aw = a * w0
lb = lam
Cst = lb**2 * (lb + 2)**2 - 8 * lb * (aw * (aw - mz0) * (5 * lb + 6) - 12 * aw**2) + 144 * aw**2 * (aw - mz0)**2 + 144 * m**2 * w0**2
P9, _, _, _ = local_solution(-2, lam, Rdat, Sdat, 11)
X = dp(dp(dp(dp(P9))))                                   # (D_0^+)^4 P_{-2}, exact at r0 up to its 6th derivative
# X solves the radial equation for s = 2 with the separation constant lam - 4 (Property p:teu:TS_radial)
RX = De**(-2) * sp.diff(De**3 * sp.diff(X, r), r) + ((Kf**2 - 4 * I * (r - m) * Kf) / De + 8 * I * w0 * r - (lam - 4)) * X
vX = sp.N(X.subs(r, r0), 50)
ok("E (D_0^+)^4 P_{-2} solves the radial equation for s = 2, separation constant lbar - 4 (exact arithmetic at r0)", abs(sp.N(RX.subs(r, r0), 50)) / abs(vX), 1e-40)
back = De**2 * dm(dm(dm(dm(De**2 * X))))
ok("E inversion: (8/C) Delta^2 (D_0^-)^4 [Delta^2 X] with X = (D_0^+)^4 P/8 gives back P   (e:rec:inversion_mode)",
   abs(sp.N((back / Cst - P9).subs(r, r0), 50)) / abs(sp.N(P9.subs(r, r0), 50)), 1e-40)
vb_, vp_ = sp.N((back / (Cst - 144 * m**2 * w0**2)).subs(r, r0), 50), sp.N(P9.subs(r, r0), 50)
big("E negative control: the term 144 m^2 w^2 of the Starobinsky constant omitted", abs(vb_ - vp_) / (abs(vb_) + abs(vp_)), 1e-3)
# conjugate mode (Lemma p:rec:conj_mode): conj{ mode S_{-2} X } solves T_2, with X as above and S_{-2} the angular solution for s = -2
X6 = sum(sp.diff(X, r, n).subs(r, r0) * (r - r0)**n / sp.factorial(n) for n in range(5))
Psi_t = cj(mode * Sp * X6)
tP = Teuk(2, Psi_t)
ok("E Lemma p:rec:conj_mode: conj{ mode S_{-2} X } solves T_2 at the base point", tiny_list([tP], [Psi_t / r**2], BASE), 1e-38)
big("E negative control: without the complex conjugation, mode S_{-2} X does not solve T_2", tiny_list([Teuk(2, mode * Sp * X6)], [Psi_t / r**2], BASE), 1e-3)
# preview of the second part: the part of Psi_4 that is linear in psi
tkk, tmbmb, tkmb = S0dag_Kerr(psi)
Y = ze**4 * P4_Kerr(tkk, tkmb, tmbmb)
ev = evaluator([Y, sp.diff(psi, t), psi])
v = ev(BASE[0])
coef = v[0] / (m * v[1])
print("  preview: zeta^4 P_4 (S_0^dagger psi) / (m d_t psi) at the base point = %s" % mp.nstr(coef, 15), flush=True)
ok("E preview (second part): zeta^4 P_4 (S_0^dagger psi) = - (3/4) m d_t psi for a solution of T_{-2} psi = 0, |ratio + 3/4|", abs(coef + mp.mpf(3) / 4), 1e-30)
Ygen = ze**4 * P4_Kerr(*[S0dag_Kerr(psi1)[i] for i in (0, 2, 1)])
big("E control: for a generic psi (not a solution), zeta^4 P_4 (S_0^dagger psi) differs from - (3/4) m d_t psi", rel_list([(Ygen, -sp.Rational(3, 4) * m * sp.diff(psi1, t))]), 1e-3)

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
