#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.5 "Radiation gauges", first part (existence): computer algebra checks.

Usage:  python3 rec_check4.py          (SymPy + mpmath, module kerr_np.py; about a minute and a half, most of it in part B)

The discrepancies printed for the negative controls are max |X - Y|/(|X| + |Y|) over the two test points.

Kerr metric, m = 1, a = 3/5, Boyer-Lindquist coordinates; Kinnersley tetrad and a tetrad with eps != 0 (class III rotation).

Part A  tetrad components of the Lie derivative of the metric, (e:rec:Lie_components):  (L_xi g)(l,l), (l,m), (l,k), (m,mbar)
        for a generic vector field xi, against the Lie derivative computed in coordinates
Part B  linearized Sachs equation in the gauge h_ab l^b = 0  (Property p:rec:trace_equation):
        delta R_ab l^a l^b = -(D - 2 rho - eps - epsb)(D + rho - rhob) h_{m mbar}
                           = -[(D - eps - epsb) D - (rho + rhob) D - (rho - rhob)^2] h_{m mbar}
        for a generic complex h with h_ab l^b = 0 (six unrelated components), delta R computed in coordinates; negative controls
Part C  solutions of the trace equation: a0 (rho + rhob) and b0 (rho/rhob + rhob/rho), Wronskian -4 rho rhob  (Lemma p:rec:trace_solutions)
Part D  residual gauge vectors on Kerr (Property p:rec:residual_Kerr): xi_l = 0, xi_m = C zetabar, xi_k = sqrt2 a^2 sin cos (C/zeta + cc) + f,
        with C, f functions of the retarded coordinates (u, theta, phi~):  l^b (L_xi g)_ab = 0 and
        m^a mbar^b (L_xi g)_ab = b0 (rho/rhob + rhob/rho) + a0 (rho + rhob) with the stated a0, b0;
        the vectors with xi_l = -F: first two conditions (the third one is a quadrature, not tested)
Part E  flat spacetime (Example x:rec:gauge_flat), exact
"""
import sys, os, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import mpmath as mp
import kerr_np as kn

T0 = time.time()
I = sp.I
half = sp.Rational(1, 2)
s2 = sp.sqrt(2)
NCHECK = [0]


def ok(label, value, tol, extra=""):
    v = float(value)
    assert v < tol, "FAILED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-86s %.1e %s" % (label, v, extra), flush=True)


def big(label, value, floor):
    v = float(value)
    assert v > floor, "NEGATIVE CONTROL NOT DETECTED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-86s %.1e (must be > %.0e)" % (label, v, floor), flush=True)


K = kn.setup()
t, r, th, ph = K.X
a, m = K.a, K.m
KIN = kn.kinnersley(K)
ROT = kn.rotate(K, KIN, 1 + r / 7 + sp.cos(th) / 5, r / 3 + sp.sin(th) / 2)
ze, zb, De, Sig = K.zet, K.zetb, K.Dl, K.Sig
random.seed(17)


def rf():
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5)) \
        * sp.exp(I * (sp.Rational(random.randint(-5, 5), 7) * t + random.randint(-2, 2) * ph))


mp.mp.dps = 40
JJ = sp.Symbol('JJ')
PTS = [(mp.mpf(1) / 3, mp.mpf('3.1'), mp.mpf('0.7'), mp.mpf(2) / 7), (mp.mpf(1) / 3, mp.mpf('2.3'), mp.mpf('2.1'), mp.mpf(2) / 7)]


def evaluator(exprs):
    f = sp.lambdify((t, r, th, ph, JJ), [sp.sympify(e).xreplace({sp.I: JJ}) for e in exprs], modules='mpmath', cse=True)
    return lambda pt: [mp.mpc(v) for v in f(*pt, mp.mpc(0, 1))]


def rel_list(pairs):
    """max relative difference of a list of pairs of expressions, at the two test points"""
    ev = evaluator([x for pr in pairs for x in pr])
    out = mp.mpf(0)
    for pt in PTS:
        v = ev(pt)
        for i in range(len(pairs)):
            X_, Y_ = v[2 * i], v[2 * i + 1]
            assert abs(X_) > mp.mpf(10)**(-10), "trivial comparison (pair %d)" % i
            out = max(out, abs(X_ - Y_) / (abs(X_) + abs(Y_)))
    return out


def lie_metric(xi_up):
    """(L_xi g)_{ab} in coordinates, xi given by its contravariant components."""
    X, g = K.X, K.g
    return sp.Matrix(4, 4, lambda A, B: sum(xi_up[C] * sp.diff(g[A, B], X[C]) + g[C, B] * sp.diff(xi_up[C], X[A]) + g[A, C] * sp.diff(xi_up[C], X[B]) for C in range(4)))


def contract(M, u, v):
    return sum(M[A, B] * u[A] * v[B] for A in range(4) for B in range(4))


# ==================================================================================================================
print("Part A: tetrad components of the Lie derivative of the metric", flush=True)
xi_up = [rf() for _ in range(4)]
xi_cov = [sum(K.g[A, B] * xi_up[B] for B in range(4)) for A in range(4)]
L = lie_metric(xi_up)
for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    c = T['c']
    D, Dk, de, deb = [kn.vec(K, T[n]) for n in ('l', 'k', 'm', 'mb')]
    x_l, x_k, x_m, x_mb = [sum(xi_cov[A] * T[n][A] for A in range(4)) for n in ('l', 'k', 'm', 'mb')]
    eps, epb, rho, rhb, mu, mub, gam, gab = c['eps'], c['epsb'], c['rho'], c['rhob'], c['mu'], c['mub'], c['gam'], c['gamb']
    tau, tab, pi_, pib, bet, beb, alp, alb = c['tau'], c['taub'], c['pi'], c['pib'], c['bet'], c['betb'], c['alp'], c['alpb']
    f_ll = 2 * (D(x_l) - (eps + epb) * x_l)
    f_lm = D(x_m) + (-eps + epb + rhb) * x_m + de(x_l) - (alb + bet + pib) * x_l
    f_lk = D(x_k) + (eps + epb) * x_k + Dk(x_l) - (gam + gab) * x_l + (tab - pi_) * x_m + (tau - pib) * x_mb
    f_mmb = de(x_mb) + (bet - alb) * x_mb + deb(x_m) + (beb - alp) * x_m + (rho + rhb) * x_k - (mu + mub) * x_l
    e = rel_list([(contract(L, T['l'], T['l']), f_ll), (contract(L, T['l'], T['m']), f_lm), (contract(L, T['l'], T['k']), f_lk), (contract(L, T['m'], T['mb']), f_mmb)])
    ok("A [%s] (L_xi g)(l,l), (l,m), (l,k), (m,mbar)  (e:rec:Lie_components)" % name, e, 1e-30)
    if name == "eps != 0":
        bad = D(x_m) + (-eps + epb - rhb) * x_m + de(x_l) - (alb + bet + pib) * x_l
        big("A negative control: sign of rhob in the (l,m) component", rel_list([(contract(L, T['l'], T['m']), bad)]), 1e-3)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part B: linearized Sachs equation in the gauge h_ab l^b = 0", flush=True)
COV = kn.covectors(K, KIN)
l_, k_, m_, mb_ = COV['l'], COV['k'], COV['m'], COV['mb']
c1, c2, c3, c4, c5, c6 = [rf() for _ in range(6)]
h = sp.Matrix(4, 4, lambda A, B: c1 * l_[A] * l_[B] + c2 * (l_[A] * m_[B] + l_[B] * m_[A]) + c3 * (l_[A] * mb_[B] + l_[B] * mb_[A])
              + c4 * m_[A] * m_[B] + c5 * mb_[A] * mb_[B] + c6 * (m_[A] * mb_[B] + mb_[A] * m_[B]))
tc = time.time()
Xr, dRic = kn.curvature(K, h)
dR_ll_kin = contract(dRic, KIN['l'], KIN['l'])
print("  linearized Ricci tensor of a generic h with h_ab l^b = 0: %.0f s" % (time.time() - tc), flush=True)
H = c6
pairs_gauge = [(contract(h, KIN['m'], KIN['mb']), H)]
ok("B h_{m mbar} = c6 for the tensor used", rel_list(pairs_gauge), 1e-30)
ev = evaluator([sum(h[A, B] * KIN['l'][B] for B in range(4)) for A in range(4)] + [h[0, 1]])
ok("B h_ab l^b = 0", max(max(abs(v) for v in ev(pt)[:4]) / abs(ev(pt)[4]) for pt in PTS), 1e-30)
for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    c = T['c']
    D = kn.vec(K, T['l'])
    eps, epb, rho, rhb = c['eps'], c['epsb'], c['rho'], c['rhob']
    Y = D(H) + (rho - rhb) * H
    fact = -(D(Y) - (2 * rho + eps + epb) * Y)
    DH = D(H)
    realform = -(D(DH) - (eps + epb) * DH - (rho + rhb) * DH - (rho - rhb)**2 * H)
    dR_ll = contract(dRic, T['l'], T['l'])
    ok("B [%s] delta R_ll = -(D - 2 rho - eps - epsb)(D + rho - rhob) h_mmbar" % name, rel_list([(dR_ll, fact)]), 1e-28)
    ok("B [%s] delta R_ll = -[(D - eps - epsb) D - (rho + rhob) D - (rho - rhob)^2] h_mmbar" % name, rel_list([(dR_ll, realform)]), 1e-28)
    if name == "Kinnersley":
        bad = -(D(DH) - (rho + rhb) * DH + (rho - rhb)**2 * H)
        big("B negative control: sign of the twist term", rel_list([(dR_ll, bad)]), 1e-3)
        bad = -(D(DH) + (rho + rhb) * DH - (rho - rhb)**2 * H)
        big("B negative control: sign of the expansion term", rel_list([(dR_ll, bad)]), 1e-3)
# the other components of h do not enter: delta R_ll of the same tensor without its trace part
h0 = h - c6 * sp.Matrix(4, 4, lambda A, B: m_[A] * mb_[B] + mb_[A] * m_[B])
tc = time.time()
_, dRic0 = kn.curvature(K, h0)
ev = evaluator([contract(dRic0, KIN['l'], KIN['l']), dR_ll_kin])
ok("B delta R_ll = 0 when h_ab l^b = 0 and h_mmbar = 0 (five other components arbitrary)", max(abs(ev(pt)[0]) / abs(ev(pt)[1]) for pt in PTS), 1e-28,
   "(%.0f s)" % (time.time() - tc))
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part C: solutions of the trace equation", flush=True)


def trace_op(T, Hf):
    c = T['c']
    D = kn.vec(K, T['l'])
    DH = D(Hf)
    return D(DH) - (c['eps'] + c['epsb']) * DH - (c['rho'] + c['rhob']) * DH - (c['rho'] - c['rhob'])**2 * Hf


def tiny(expr, ref):
    ev = evaluator([expr, ref])
    return max(abs(ev(pt)[0]) / abs(ev(pt)[1]) for pt in PTS)


c = KIN['c']
D = kn.vec(K, KIN['l'])
H1, H2 = c['rho'] + c['rhob'], c['rho'] / c['rhob'] + c['rhob'] / c['rho']
ok("C [Kinnersley] rho + rhob is a solution", tiny(trace_op(KIN, H1), D(D(H1))), 1e-30)
ok("C [Kinnersley] rho/rhob + rhob/rho is a solution", tiny(trace_op(KIN, H2), D(D(H2))), 1e-30)
ok("C Wronskian H1 D H2 - H2 D H1 = -4 rho rhob", rel_list([(H1 * D(H2) - H2 * D(H1), -4 * c['rho'] * c['rhob'])]), 1e-30)
ok("C Kerr values: H1 = -2r/rho^2, H2 = 2 (r^2 - a^2 cos^2)/rho^2", rel_list([(H1, -2 * r / Sig), (H2, 2 * (r**2 - a**2 * sp.cos(th)**2) / Sig)]), 1e-30)
big("C negative control: 1/rho^2 is not a solution", tiny(trace_op(KIN, 1 / Sig), D(D(1 / Sig))), 1e-3)
cR = ROT['c']
DR = kn.vec(K, ROT['l'])
Ab = 1 + r / 7 + sp.cos(th) / 5
H1R = (cR['rho'] + cR['rhob']) / Ab          # a0 = 1/A obeys (D + eps + epsb) a0 = 0
ok("C [eps != 0] (D + eps + epsb)(1/A) = 0", tiny(DR(1 / Ab) + (cR['eps'] + cR['epsb']) / Ab, DR(1 / Ab)), 1e-30)
ok("C [eps != 0] a0 (rho + rhob) with (D + eps + epsb) a0 = 0 is a solution", tiny(trace_op(ROT, H1R), DR(DR(H1R))), 1e-30)
H2R = cR['rho'] / cR['rhob'] + cR['rhob'] / cR['rho']
ok("C [eps != 0] rho/rhob + rhob/rho is a solution", tiny(trace_op(ROT, H2R), DR(DR(H2R))), 1e-30)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part D: residual gauge vectors on Kerr", flush=True)
rp, rm_ = 1 + sp.sqrt(1 - a**2), 1 - sp.sqrt(1 - a**2)          # m = 1
rstar = r + (rp**2 + a**2) / (rp - rm_) * sp.log(r - rp) - (rm_**2 + a**2) / (rp - rm_) * sp.log(r - rm_)
rsharp = sp.log((r - rp) / (r - rm_)) / (rp - rm_)
assert sp.simplify(sp.diff(rstar, r) - (r**2 + a**2) / De) == 0 and sp.simplify(sp.diff(rsharp, r) - 1 / De) == 0
uu = t - rstar
pp = ph - a * rsharp
D, Dk, de, deb = [kn.vec(K, KIN[n]) for n in ('l', 'k', 'm', 'mb')]
assert sp.simplify(D(uu)) == 0 and sp.simplify(D(pp)) == 0
NCHECK[0] += 1
print("  [ok] u = t - r_* and phi~ = phi - a r_sharp are constant along l (exact)")
w1, w2 = sp.Rational(3, 7), sp.Rational(-2, 5)
# real and imaginary parts of C, and f: explicit real functions of (u, theta, phi~)
C1 = sp.cos(w1 * uu + 2 * pp) * (1 + sp.sin(th)**2) + sp.Rational(1, 3) * sp.cos(th + 1)
C2 = sp.sin(w2 * uu - pp + sp.Rational(1, 5)) * sp.cos(th) + sp.Rational(2, 7)
fR = sp.cos(w2 * uu + pp) * sp.sin(th + sp.Rational(1, 2)) + sp.Rational(3, 4)
Cc, Cb = C1 + I * C2, C1 - I * C2
sn, cs = sp.sin(th), sp.cos(th)
x_m, x_mb = Cc * zb, Cb * ze
x_k = s2 * a**2 * sn * cs * (Cc / ze + Cb / zb) + fR
xi_up = [-x_k * KIN['l'][A] + x_mb * KIN['m'][A] + x_m * KIN['mb'][A] for A in range(4)]
L = lie_metric(xi_up)
ev = evaluator([sum(L[A, B] * KIN['l'][B] for B in range(4)) for A in range(4)] + [L[2, 2]])
ok("D l^b (L_xi g)_ab = 0 for the vectors (e:rec:residual_Kerr)", max(max(abs(v) for v in ev(pt)[:4]) / abs(ev(pt)[4]) for pt in PTS), 1e-30)


def eth_t(F_):          # (i a sin d_u + d_theta + (i/sin) d_phi~) on a function of (u, theta, phi~), written with BL derivatives: d_u = d_t, d_phi~ = d_phi
    return I * a * sn * sp.diff(F_, t) + sp.diff(F_, th) + I / sn * sp.diff(F_, ph)


Bfun = (eth_t(Cb) + cs / sn * Cb) / s2
Bbar = (sp.diff(Cc, th) - I * a * sn * sp.diff(Cc, t) - I / sn * sp.diff(Cc, ph) + cs / sn * Cc) / s2
b0 = (Bfun + Bbar) / 2                       # Re B
ImB = (Bfun - Bbar) / (2 * I)
a0 = fR - 2 * a * cs * ImB - s2 * a * sn * C2
rho, rhb = c['rho'], c['rhob']
ok("D m^a mbar^b (L_xi g)_ab = b0 (rho/rhob + rhob/rho) + a0 (rho + rhob)  (e:rec:residual_trace)",
   rel_list([(contract(L, KIN['m'], KIN['mb']), b0 * (rho / rhb + rhb / rho) + a0 * (rho + rhb))]), 1e-30)
ok("D a0 and b0 are constant along l", max(tiny(D(a0), a0), tiny(D(b0), b0)), 1e-30)
big("D negative control: a0 without the term in Im C", rel_list([(contract(L, KIN['m'], KIN['mb']), b0 * (rho / rhb + rhb / rho) + (a0 + s2 * a * sn * C2) * (rho + rhb))]), 1e-4)
# real C: b0 = (1/(sqrt2 sin)) d_theta (sin C)
xi2 = [-(2 * s2 * a**2 * sn * cs * r * C1 / Sig) * KIN['l'][A] + C1 * (ze * KIN['m'][A] + zb * KIN['mb'][A]) for A in range(4)]
L2 = lie_metric(xi2)
b0r = sp.diff(sn * C1, th) / (s2 * sn)
a0r = -2 * a * cs * (a * sn * sp.diff(C1, t) + sp.diff(C1, ph) / sn) / s2
ok("D real C, f = 0: b0 = d_theta(sin C)/(sqrt2 sin), a0 = -sqrt2 a cos (a sin d_u + (1/sin) d_phi~) C",
   rel_list([(contract(L2, KIN['m'], KIN['mb']), b0r * (rho / rhb + rhb / rho) + a0r * (rho + rhb))]), 1e-30)
# vector with xi_l = F: first two conditions
Ff = sp.cos(w1 * uu - pp) * (2 + sp.cos(th)) + sp.Rational(1, 2)
x_mF = (eth_t(Ff) + I * a * sn * Ff / zb) / s2
e = max(tiny(D(Ff), sp.diff(Ff, t)),
        tiny(D(x_mF) + rhb * x_mF + de(Ff) - (c['alpb'] + c['bet'] + c['pib']) * Ff, de(Ff)))
ok("D xi_l = -F, xi_m = -(delta-ring F + i a sin F/zetabar)/sqrt2: conditions (l,l) and (l,m)", e, 1e-30)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part E: flat spacetime (Example x:rec:gauge_flat), exact", flush=True)
u_, r_, th_, ph_ = sp.symbols('u r theta phi', real=True)
Xf = (u_, r_, th_, ph_)
eta = sp.Matrix([[-1, -1, 0, 0], [-1, 0, 0, 0], [0, 0, r_**2, 0], [0, 0, 0, r_**2 * sp.sin(th_)**2]])
Ffl = sp.Function('F')(u_, th_, ph_)
Gfl = sp.Function('G')(u_, th_, ph_)
V1 = sp.Function('V1')(u_, th_, ph_)
V2 = sp.Function('V2')(u_, th_, ph_)
xi_f = [Ffl, -r_ * sp.diff(Ffl, u_) + Gfl, -sp.diff(Ffl, th_) / r_ + V1, -sp.diff(Ffl, ph_) / (r_ * sp.sin(th_)**2) + V2]
Lf = sp.Matrix(4, 4, lambda A, B: sum(xi_f[C] * sp.diff(eta[A, B], Xf[C]) + eta[C, B] * sp.diff(xi_f[C], Xf[A]) + eta[A, C] * sp.diff(xi_f[C], Xf[B]) for C in range(4)))
assert all(sp.simplify(Lf[A, 1]) == 0 for A in range(4))                       # l = d_r
Hf = sp.simplify((Lf[2, 2] / r_**2 + Lf[3, 3] / (r_**2 * sp.sin(th_)**2)) / 2)   # h_{m mbar} = (1/2) trace on the spheres
lapF = sp.diff(sp.sin(th_) * sp.diff(Ffl, th_), th_) / sp.sin(th_) + sp.diff(Ffl, ph_, 2) / sp.sin(th_)**2
divV = sp.diff(sp.sin(th_) * V1, th_) / sp.sin(th_) + sp.diff(V2, ph_)
b0f = -sp.diff(Ffl, u_) + divV / 2
a0f = -Gfl + lapF / 2
assert sp.simplify(Hf - (2 * b0f + a0f * (-2 / r_))) == 0
# the vectors are the general solution: the three conditions integrate to xi^u = F, xi^r = -r d_u F + G, xi^A = -D^A F/r + V^A
NCHECK[0] += 1
print("  [ok] the vectors (e:rec:residual_flat) obey l^b (L_xi eta)_ab = 0 and h_mmbar = 2 b0 - 2 a0/r, b0 = -d_u F + div V/2, a0 = -G + Lap F/2 (exact)")

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
