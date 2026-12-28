#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rec_check13.py -- Volume 2, Chapter 10 (rec), Sec. 10.7.5 (s:rec:corrector): the corrector tensor.

  1  exact Einstein tensor of the spherically symmetric metric  -F(u,r) du^2 - 2 du dr + R(u,r)^2 dOmega^2:
     components (rr), (ur), (uu) against the classical formula (e:rec:G_spherical); vanishing of the mixed components;
  2  linearization on the Schwarzschild metric in retarded coordinates, x = X(u,r) du^2 + r^2 H(u,r) dOmega^2:
     (e:rec:corr_sph_eqs), computed independently from the linearized Ricci tensor (e:lin:delta_Ricci);
     the charge (e:rec:corr_charge) from the superpotential (e:rec:def_U) and its derivatives (e:rec:corr_charge_der); behind the source, the decomposition
     (e:rec:corr_behind) into the mass perturbation and a pure gauge term; the three equations (e:rec:corr_Schw_eqs)
     for a general tensor of corrector type on Schwarzschild (functions of the four coordinates);
  3  reduced Bianchi identities used in the proof of Property p:rec:corrector_sph;
  4  integral formulas (e:rec:corr_sph_sol) on an explicit source (tensor of class C^2 only at r1: inversion test);
  5  the shell of null dust of Example x:rec:Vaidya_in: its perturbation behind the shell is of corrector type and
     obeys the homogeneous transport equations; the "constant" of the third equation is 2 delta m;
  6  Kerr (a = 3/5, m = 1), numerical, at one point, for functions with generic 2-jets: triangular structure of the
     components (l,l), (l,m), (l,k) of the linearized Einstein tensor of a tensor of corrector type (which components of
     x enter which equation), and first transport equation.
Negative controls are marked as such; they are evaluated numerically on explicit functions (function nz), so that they
cannot pass merely because a symbolic simplification failed.

Usage: python3 rec_check13.py        (about 2 minutes)
"""
import sys
import time
import sympy as sp
import mpmath as mp

mp.mp.dps = 40
T0 = time.time()
NCHK = [0, 0]
FAIL = []
TOL = mp.mpf(10)**(-30)


def ok(name, cond, neg=False):
    NCHK[0] += 1
    if neg:
        NCHK[1] += 1
    if not cond:
        FAIL.append(name)
    print(('  [ok]   ' if cond else '  [FAIL] ') + name + ('   (negative control)' if neg else '') + '   [%d s]' % (time.time() - T0), flush=True)


u, r, th, ph = sp.symbols('u r theta phi', real=True)
m = sp.symbols('m', positive=True)
X4 = (u, r, th, ph)
NUMPT = {u: sp.Rational(3, 10), r: sp.Rational(37, 10), th: sp.Rational(11, 10), ph: sp.Rational(2, 5), m: 1}


def nz(expr, repl=None):
    """robust negative control: after substitution of explicit functions, the expression (or one entry of the matrix)
    is numerically non-zero at a point (a symbolic test 'simplify(e) != 0' would also pass if the simplification failed)"""
    es = list(expr) if isinstance(expr, sp.MatrixBase) else [expr]
    for e in es:
        e = e.subs(repl or {}).doit()
        v = sp.N(e.subs(NUMPT), 30)
        if abs(v) > sp.Float('1e-6'):
            return True
    return False


def christoffel(g, X):
    gi = g.inv()
    n = len(X)
    return gi, [[[sum(gi[i, l] * (sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in range(n)) / 2
                  for k in range(n)] for j in range(n)] for i in range(n)]


def ricci(g, X):
    gi, G = christoffel(g, X)
    n = len(X)
    Ric = sp.zeros(n, n)
    for j in range(n):
        for k in range(j, n):
            e = sum(sp.diff(G[i][j][k], X[i]) - sp.diff(G[i][j][i], X[k]) + sum(G[i][i][l] * G[l][j][k] - G[i][k][l] * G[l][j][i] for l in range(n)) for i in range(n))
            Ric[j, k] = Ric[k, j] = sp.simplify(e)
    return gi, Ric


# ---------------------------------------------------------------------------------------------------------------------
print('1  exact Einstein tensor of -F du^2 - 2 du dr + R^2 dOmega^2')
F = sp.Function('F')(u, r)
R = sp.Function('R')(u, r)
g = sp.diag(-F, 0, R**2, R**2 * sp.sin(th)**2)
g[0, 1] = g[1, 0] = -1
gi, Ric = ricci(g, X4)
Rs = sp.simplify(sum(gi[i, j] * Ric[i, j] for i in range(4) for j in range(4)))
Gein = (Ric - g * Rs / 2).applyfunc(sp.simplify)
d = sp.diff
box = -2 * d(R, u, r) + d(F, r) * d(R, r) + F * d(R, r, 2)
grad2 = -2 * d(R, u) * d(R, r) + F * d(R, r)**2
ok('1  G_rr = -2 R\'\'/R', sp.simplify(Gein[1, 1] + 2 * d(R, r, 2) / R) == 0)
Gur = -2 / R * (-d(R, u, r) + d(F, r) * d(R, r) / 2 + F * d(R, r, 2)) + (1 - grad2) / R**2
ok('1  G_ur = -(2/R)(-d_u d_r R + F\' R\'/2 + F R\'\') + (1 - |grad R|^2)/R^2', sp.simplify(Gein[0, 1] - Gur) == 0)
nabuu = d(R, u, 2) + d(F, r) * d(R, u) / 2 - (d(F, u) / 2 + F * d(F, r) / 2) * d(R, r)
Guu = -2 / R * (nabuu + F * box) + F * (1 - grad2) / R**2
ok('1  G_uu = -(2/R)(nabla_u nabla_u R + F box R) + F (1 - |grad R|^2)/R^2', sp.simplify(Gein[0, 0] - Guu) == 0)
ok('1    G_ur with the wrong sign of the term (1 - |grad R|^2)/R^2',
   nz(Gein[0, 1] - (Gur - 2 * (1 - grad2) / R**2), {F: 1 - 2 / r + u * r / 7, R: r + u**2 / 3 + r**2 / 5}), neg=True)
ok('1  G_(r theta) = G_(u theta) = G_(theta phi) = 0, G_(phi phi) = sin^2 G_(theta theta)',
   all(Gein[i, j] == 0 for (i, j) in ((1, 2), (0, 2), (2, 3), (0, 3), (1, 3))) and sp.simplify(Gein[3, 3] - sp.sin(th)**2 * Gein[2, 2]) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('2  linearization on Schwarzschild: x = X du^2 + r^2 H dOmega^2')
f = 1 - 2 * m / r
Xf = sp.Function('X')(u, r)
H = sp.Function('H')(u, r)
g0 = sp.diag(-f, 0, r**2, r**2 * sp.sin(th)**2)
g0[0, 1] = g0[1, 0] = -1
x = sp.diag(Xf, 0, r**2 * H, r**2 * H * sp.sin(th)**2)
g0i, G0 = christoffel(g0, X4)


def lin_einstein(h):
    """linearized Einstein tensor (lower indices) on the Ricci-flat background g0, from delta Gamma"""
    nh = [[[sp.diff(h[a, b], X4[c]) - sum(G0[e][c][a] * h[e, b] + G0[e][c][b] * h[a, e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
    dG = [[[sum(g0i[i, l] * (nh[l][k][j] + nh[l][j][k] - nh[j][k][l]) for l in range(4)) / 2 for k in range(4)] for j in range(4)] for i in range(4)]

    def ddG(i, j, k, c):
        return sp.diff(dG[i][j][k], X4[c]) + sum(G0[i][c][e] * dG[e][j][k] - G0[e][c][j] * dG[i][e][k] - G0[e][c][k] * dG[i][j][e] for e in range(4))
    dR = sp.zeros(4, 4)
    for j in range(4):
        for k in range(j, 4):
            dR[j, k] = dR[k, j] = sp.simplify(sum(ddG(i, j, k, i) - ddG(i, j, i, k) for i in range(4)))
    sc = sp.simplify(sum(g0i[i, j] * dR[i, j] for i in range(4) for j in range(4)))
    return (dR - g0 * sc / 2).applyfunc(sp.simplify)


dGx = lin_einstein(x)
Err = -(d(H, r, 2) + 2 * d(H, r) / r)
Eur = (d(r * Xf, r) + d(r**2 * d(H, u), r) - d(f * r * d(r * H, r), r) + m * d(H, r)) / r**2
ok('2  (e:rec:corr_sph_eqs): delta G_rr = -(H\'\' + 2H\'/r)', sp.simplify(dGx[1, 1] - Err) == 0)
ok('2  (e:rec:corr_sph_eqs): r^2 delta G_ur = (rX)\' + (r^2 d_u H)\' - (f r (rH)\')\' + m H\'', sp.simplify(dGx[0, 1] - Eur) == 0)
EXPL = {Xf: sp.cos(u) * r**2 + 1 / r, H: sp.sin(u) * r + u * r**2 + 2}
ok('2    with -m H\' instead of +m H\'', nz(dGx[0, 1] - (Eur - 2 * m * d(H, r) / r**2), EXPL), neg=True)
ok('2  delta G_(r A) = delta G_(u A) = 0 and delta G_(phi phi) = sin^2 delta G_(theta theta)',
   all(dGx[i, j] == 0 for (i, j) in ((1, 2), (0, 2), (2, 3), (0, 3), (1, 3))) and sp.simplify(dGx[3, 3] - sp.sin(th)**2 * dGx[2, 2]) == 0)
# the same from the exact formulas of section 1, linearized
eps = sp.Symbol('epsilon')
subsF = {F: f - eps * Xf, R: r * sp.sqrt(1 + eps * H)}
lin = lambda e: sp.simplify(sp.diff(e.subs(subsF).doit(), eps).subs(eps, 0))
ok('2  linearization of the exact G_rr and G_ur of section 1 gives the same expressions', sp.simplify(lin(-2 * d(R, r, 2) / R) - Err) == 0 and sp.simplify(lin(Gur) - Eur) == 0)

# charge of d/du over the sphere (u, r): Q = -(1/8 pi) int U^{ur} sqrt(-g) dtheta dphi = -r^2 U^{ur}/2, with (e:rec:def_U)
def superpot_ur(h, K):
    tr = sum(g0i[i, j] * h[i, j] for i in range(4) for j in range(4))
    Hb = g0i * (h - g0 * tr / 2) * g0i
    D = [[[sp.diff(Hb[a, b], X4[c]) + sum(G0[a][c][e] * Hb[e, b] + G0[b][c][e] * Hb[a, e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
    Kl = [sum(g0[i, j] * K[j] for j in range(4)) for i in range(4)]
    DK = [[sp.diff(K[a], X4[c]) + sum(G0[a][c][e] * K[e] for e in range(4)) for c in range(4)] for a in range(4)]
    divH = [sum(D[a][b][b] for b in range(4)) for a in range(4)]
    Dup = lambda a, b, mu: sum(g0i[mu, c] * D[a][b][c] for c in range(4))
    mu, al = 0, 1
    e = sum(Kl[n] * (Dup(n, al, mu) - Dup(n, mu, al)) for n in range(4)) + K[al] * divH[mu] - K[mu] * divH[al] \
        + sum(Hb[al, b] * DK[mu][b] - Hb[mu, b] * DK[al][b] for b in range(4))
    return sp.simplify(e / 2)


Uur = superpot_ur(x, [1, 0, 0, 0])
Qx = sp.simplify(-r**2 * Uur / 2)
massf = (r * Xf + r**2 * d(H, u) - f * r * d(r * H, r) + m * H) / 2
ok('2  (e:rec:corr_charge): Q_(d/du)[x; S_(u,r)] = -r^2 U^{ur}/2 = (1/2)[r X + r^2 d_u H - f r (rH)\' + m H]', sp.simplify(Qx - massf) == 0)
ok('2  d_r of this charge is r^2 delta G_ur / 2 (Gauss law: third transport equation)', sp.simplify(d(massf, r) - r**2 * Eur / 2) == 0)
ok('2  (e:rec:corr_charge_der): d_u of this charge is r^2 delta G^r_u / 2 = (r^2/2)(-delta G_uu + f delta G_ur)',
   sp.simplify(d(massf, u) - r**2 * (-dGx[0, 0] + f * dGx[0, 1]) / 2) == 0)

# behind the source (point 5 of Property p:rec:corrector_sph): H = 2 b0(u) - 2 a0(u)/r, constant charge M0;
# then x = M0 h_M + Lie_xi g with xi = A0(u) d_u + (b0 r - a0) d_r, dA0/du = -b0
A0 = sp.Function('A_0')(u)
a0 = sp.Function('a_0')(u)
M0 = sp.Symbol('M_0')
b0 = -sp.diff(A0, u)
Hb_ = 2 * b0 - 2 * a0 / r
Xb_ = (2 * M0 - r**2 * sp.diff(Hb_, u) + f * r * sp.diff(r * Hb_, r) - m * Hb_) / r
xb = sp.diag(Xb_, 0, r**2 * Hb_, r**2 * Hb_ * sp.sin(th)**2)


def lie_g(xi):
    L = sp.zeros(4, 4)
    for a in range(4):
        for b in range(4):
            L[a, b] = sum(xi[c] * sp.diff(g0[a, b], X4[c]) + g0[c, b] * sp.diff(xi[c], X4[a]) + g0[a, c] * sp.diff(xi[c], X4[b]) for c in range(4))
    return L


hM = sp.zeros(4, 4)
hM[0, 0] = 2 / r
ok('2  (e:rec:corr_behind): behind the source, x = M0 h_M + Lie_xi g with xi = A0 d_u + (b0 r - a0) d_r, A0\' = -b0',
   (xb - M0 * hM - lie_g([A0, b0 * r - a0, 0, 0])).applyfunc(sp.simplify) == sp.zeros(4, 4))
EXPL5 = {A0: sp.sin(u), a0: sp.cos(u) + 2, M0: sp.Rational(7, 10)}
ok('2    with xi^r = b0 r + a0', nz(xb - M0 * hM - lie_g([A0, b0 * r + a0, 0, 0]), EXPL5), neg=True)
ok('2  this x is a vacuum solution (all components of delta G vanish) and its charge is M0',
   lin_einstein(xb) == sp.zeros(4, 4) and sp.simplify(massf.subs({Xf: Xb_, H: Hb_}).doit() - M0) == 0)
ok('2    with a charge depending on u, it is not a vacuum solution',
   nz(lin_einstein(xb.subs(M0, sp.Function('M')(u))), {A0: sp.sin(u), a0: sp.cos(u) + 2, sp.Function('M')(u): sp.sin(u) + u**2}), neg=True)

# general tensor of corrector type on Schwarzschild (no symmetry): x = x_uu du^2 + 2 x_uA du dx^A + r^2 H q
Xg = sp.Function('X')(*X4)
Yt = sp.Function('Y_theta')(*X4)
Yp = sp.Function('Y_phi')(*X4)
Hg = sp.Function('H')(*X4)
xg = sp.zeros(4, 4)
xg[0, 0] = Xg
xg[0, 2] = xg[2, 0] = Yt
xg[0, 3] = xg[3, 0] = Yp
xg[2, 2] = r**2 * Hg
xg[3, 3] = r**2 * sp.sin(th)**2 * Hg
dGg = lin_einstein(xg)
lapS = lambda Fn: d(sp.sin(th) * d(Fn, th), th) / sp.sin(th) + d(Fn, ph, 2) / sp.sin(th)**2
divY = d(sp.sin(th) * Yt, th) / sp.sin(th) + d(Yp, ph) / sp.sin(th)**2
brk = r * Xg + r**2 * d(Hg, u) - f * r * d(r * Hg, r) + m * Hg
ok('2  (e:rec:corr_Schw_eqs), first: delta G_rr = -(H\'\' + 2H\'/r) for a general tensor of corrector type', sp.simplify(dGg[1, 1] + d(Hg, r, 2) + 2 * d(Hg, r) / r) == 0)
ok('2  (e:rec:corr_Schw_eqs), second: delta G_rA = -x_uA\'\'/2 + x_uA/r^2 - d_r d_A H/2',
   sp.simplify(dGg[1, 2] - (-d(Yt, r, 2) / 2 + Yt / r**2 - d(Hg, r, th) / 2)) == 0 and sp.simplify(dGg[1, 3] - (-d(Yp, r, 2) / 2 + Yp / r**2 - d(Hg, r, ph) / 2)) == 0)
ok('2  (e:rec:corr_Schw_eqs), third: r^2 delta G_ur = d_r[bracket] - Lap_S H/2 - d_r(r^2 D^A x_uA)/(2 r^2)',
   sp.simplify(r**2 * dGg[0, 1] - (d(brk, r) - lapS(Hg) / 2 - d(r**2 * divY, r) / (2 * r**2))) == 0)
ok('2    third equation without the term in D^A x_uA',
   nz(r**2 * dGg[0, 1] - (d(brk, r) - lapS(Hg) / 2), {Xg: r * sp.cos(th), Yt: r**2 * sp.sin(th) * sp.cos(ph) + u * r, Yp: r * sp.sin(th)**2, Hg: r * sp.cos(th) * sp.sin(ph + u)}), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('3  reduced Bianchi identities')
Euu = sp.Function('E_uu')(u, r)
Eth = sp.Function('E_S')(u, r)
E = sp.diag(Euu, 0, r**2 * Eth, r**2 * Eth * sp.sin(th)**2)
Eup = g0i * E * g0i
div = [sp.simplify(sum(sp.diff(Eup[mu, nu], X4[mu]) + sum(G0[mu][mu][e] * Eup[e, nu] + G0[nu][mu][e] * Eup[mu, e] for e in range(4)) for mu in range(4))) for nu in range(4)]
divl = [sp.simplify(sum(g0[nu, k] * div[k] for k in range(4))) for nu in range(4)]
ok('3  for E = E_uu du^2 + r^2 E_S dOmega^2: (div E)_r = -2 E_S/r and (div E)_u = -(1/r^2) d_r(r^2 E_uu)',
   sp.simplify(divl[1] + 2 * Eth / r) == 0 and sp.simplify(divl[0] + sp.diff(r**2 * Euu, r) / r**2) == 0)
divx = [sp.simplify(sum(sp.diff((g0i * dGx * g0i)[mu, nu], X4[mu]) + sum(G0[mu][mu][e] * (g0i * dGx * g0i)[e, nu] + G0[nu][mu][e] * (g0i * dGx * g0i)[mu, e] for e in range(4)) for mu in range(4))) for nu in range(4)]
ok('3  linearized Bianchi identity: the divergence of delta G[x] vanishes identically', all(e == 0 for e in divx))

# ---------------------------------------------------------------------------------------------------------------------
print('4  integral formulas on an explicit source')
r1 = sp.Rational(3)
s_ = sp.Symbol('s', positive=True)
m0 = sp.Rational(1)
H0 = (r - r1)**3 * (1 + u**2) / r**2
X0 = (r - r1)**4 * sp.cos(u) / r
x0 = sp.diag(X0, 0, r**2 * H0, r**2 * H0 * sp.sin(th)**2)
dG0x = lin_einstein(x0).subs(m, m0)
Trr, Tur = dG0x[1, 1] / (8 * sp.pi), dG0x[0, 1] / (8 * sp.pi)
Hint = -8 * sp.pi / r * sp.integrate(((r - s_) * s_ * Trr.subs(r, s_)), (s_, r1, r))
ok('4  H = -(8 pi/r) int_(r1)^r (r - s) s T_rr(s) ds reproduces H for T := delta G[x]/8 pi with x vanishing to third order at r1', sp.simplify(Hint - H0) == 0)
f0 = 1 - 2 * m0 / r
Xint = 8 * sp.pi / r * sp.integrate(s_**2 * Tur.subs(r, s_), (s_, r1, r)) - r * sp.diff(H0, u) + f0 * sp.diff(r * H0, r) - m0 * H0 / r
ok('4  X = (8 pi/r) int_(r1)^r s^2 T_ur(s) ds - r d_u H + f (rH)\' - m H/r reproduces X', sp.simplify(Xint - X0) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('5  the shell of null dust (Example x:rec:Vaidya_in), behind the shell')
dm = sp.Symbol('delta_m', positive=True)
r0 = sp.Function('r0')(u)
f0s = 1 - 2 * m / r0
Hs = -4 * dm / f0s * (1 / r0 - 1 / r)
Xs = 2 * dm * f * (r - r0)**2 / (r * r0**2 * f0s)
xs = sp.diag(Xs, 0, r**2 * Hs, r**2 * Hs * sp.sin(th)**2)
rule = {sp.Derivative(r0, u): -f0s / 2}
dGs = lin_einstein(xs)
dGs = dGs.applyfunc(lambda e: sp.simplify(e.subs(sp.Derivative(r0, (u, 2)), sp.diff(-f0s / 2, u)).subs(rule).subs(rule)))
ok('5  (e:rec:shell_h) is a vacuum solution behind the shell (all components of delta G vanish with dr0/du = -f0/2)', dGs == sp.zeros(4, 4))
cst = r * Xs + r**2 * sp.diff(Hs, u) - f * r * sp.diff(r * Hs, r) + m * Hs
cst = sp.simplify(cst.subs(rule))
ok('5  r X + r^2 d_u H - f r (rH)\' + m H = 2 delta m behind the shell (integral of 8 pi r^2 T_ur across the shell)', sp.simplify(cst - 2 * dm) == 0)
# static particle in flat spacetime (remark at the end of Sec. 10.7.5): second equation with m = 0, H = H^+
rp, mm_ = sp.symbols('r_p m_p', positive=True)
Ypart = 4 * sp.pi * mm_ * (r - rp)**2 * (r + 2 * rp) / (3 * r * rp**2)
ok('5  (e:rec:corr_particle): Y\'\' - 2Y/r^2 = 8 pi m/r^2 for r > r0, Y(r0) = Y\'(r0) = 0',
   sp.simplify(sp.diff(Ypart, r, 2) - 2 * Ypart / r**2 - 8 * sp.pi * mm_ / r**2) == 0 and Ypart.subs(r, rp) == 0 and sp.simplify(sp.diff(Ypart, r).subs(r, rp)) == 0)
b0s, a0s = -2 * dm / (r0 * f0s), -2 * dm / f0s
cfun = lambda rr: 4 * sp.log(rr / (2 * m) - 1) - 4 * rr / (rr - 2 * m)
ok('5  identification with (e:rec:corr_behind): H = 2 b0 - 2 a0/r, b0 r - a0 = -2 dm (r - r0)/(r0 f0), d/du[-dm c(r0)] = -b0',
   sp.simplify(Hs - (2 * b0s - 2 * a0s / r)) == 0 and sp.simplify(b0s * r - a0s + 2 * dm * (r - r0) / (r0 * f0s)) == 0
   and sp.simplify(sp.diff(-dm * cfun(r0), u).subs(rule) + b0s) == 0)
dGw = lin_einstein(xs)[0, 0].subs(sp.Derivative(r0, (u, 2)), sp.diff(f0s / 2, u)).subs({sp.Derivative(r0, u): f0s / 2}).subs({sp.Derivative(r0, u): f0s / 2})
ok('5    with dr0/du = +f0/2 (outgoing shell), (e:rec:shell_h) is not a vacuum solution', nz(dGw, {r0: 5 + u / 3, dm: 1}), neg=True)
ok('5  H and X vanish on the shell, H = b + a/r with a, b functions of u',
   sp.simplify(Hs.subs(r, r0)) == 0 and sp.simplify(Xs.subs(r, r0)) == 0 and sp.simplify(sp.diff(r**2 * sp.diff(Hs, r), r)) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('6  Kerr: triangular structure for a tensor of corrector type (numerical, one point)')
t = sp.Symbol('t', real=True)
XK = (t, r, th, ph)
av, mv = sp.Rational(3, 5), sp.Integer(1)
rho2 = r**2 + av**2 * sp.cos(th)**2
Dl = r**2 - 2 * mv * r + av**2
gK = sp.zeros(4, 4)
gK[0, 0] = -(1 - 2 * mv * r / rho2)
gK[0, 3] = gK[3, 0] = -2 * mv * av * r * sp.sin(th)**2 / rho2
gK[1, 1] = rho2 / Dl
gK[2, 2] = rho2
gK[3, 3] = (r**2 + av**2 + 2 * mv * av**2 * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
gKi, GK = christoffel(gK, XK)


def lin_einstein_K(h):
    nh = [[[sp.diff(h[a, b], XK[c]) - sum(GK[e][c][a] * h[e, b] + GK[e][c][b] * h[a, e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
    dG = [[[sum(gKi[i, l] * (nh[l][k][j] + nh[l][j][k] - nh[j][k][l]) for l in range(4)) / 2 for k in range(4)] for j in range(4)] for i in range(4)]

    def ddG(i, j, k, c):
        return sp.diff(dG[i][j][k], XK[c]) + sum(GK[i][c][e] * dG[e][j][k] - GK[e][c][j] * dG[i][e][k] - GK[e][c][k] * dG[i][j][e] for e in range(4))
    dR = sp.zeros(4, 4)
    for j in range(4):
        for k in range(j, 4):
            dR[j, k] = dR[k, j] = sum(ddG(i, j, k, i) - ddG(i, j, i, k) for i in range(4))
    sc = sum(gKi[i, j] * dR[i, j] for i in range(4) for j in range(4))
    return dR - gK * sc / 2


I = sp.I
zb = r + I * av * sp.cos(th)
lup = [(r**2 + av**2) / Dl, 1, 0, av / Dl]
kup = [(r**2 + av**2) / (2 * rho2), -Dl / (2 * rho2), 0, av / (2 * rho2)]
mup = [I * av * sp.sin(th) / (sp.sqrt(2) * zb), 0, 1 / (sp.sqrt(2) * zb), I / (sp.sin(th) * sp.sqrt(2) * zb)]
low = lambda v: [sum(gK[i, j] * v[j] for j in range(4)) for i in range(4)]
lc, kc, mc = low(lup), low(kup), low(mup)
mbc = [sp.conjugate(c) for c in mc]
mbup = [sp.conjugate(c) for c in mup]
PT = (mp.mpf('0.3'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4'))


def generic(seed):
    """real function with a generic 2-jet at PT: quadratic polynomial in the four coordinates with all 15 coefficients
    non-zero, plus a transcendental term depending on the four coordinates"""
    cs = [sp.Rational(((seed * 7919 + 104729 * i) % 37) - 18 or 5, 11) for i in range(1, 16)]
    mon = [1] + list(XK) + [XK[i] * XK[j] for i in range(4) for j in range(i, 4)]
    return sum(c * mo for c, mo in zip(cs, mon)) + sp.sin(t + 2 * r - th + 3 * ph + seed) / 3


a1, a2, a3, a4 = generic(1), generic(2), generic(3), generic(4)


def comps(h):
    dG = lin_einstein_K(h)
    con = lambda v, w: sum(dG[i, j] * v[i] * w[j] for i in range(4) for j in range(4))
    fn = sp.lambdify(XK, [con(lup, lup), con(lup, mup), con(lup, kup)], 'mpmath', cse=True)
    return [abs(z) for z in fn(*PT)]


x_kk = sp.Matrix(4, 4, lambda i, j: a1 * lc[i] * lc[j])
c_kk = comps(x_kk)
ok('6  x = x_kk l l: (E x)_ll = (E x)_lm = 0 and (E x)_lk non-zero  (%s, %s, %s)' % tuple(mp.nstr(z, 2) for z in c_kk), c_kk[0] < TOL and c_kk[1] < TOL and c_kk[2] > mp.mpf('0.001'))
cc = a2 + I * a3
x_km = sp.Matrix(4, 4, lambda i, j: -(cc * (lc[i] * mbc[j] + mbc[i] * lc[j]) + sp.conjugate(cc) * (lc[i] * mc[j] + mc[i] * lc[j])))
c_km = comps(x_km)
ok('6  x of components x_km, x_kmbar only: (E x)_ll = 0, (E x)_lm non-zero  (%s, %s, %s)' % tuple(mp.nstr(z, 2) for z in c_km), c_km[0] < TOL and c_km[1] > mp.mpf('0.001'))
# separation of x_km and x_kmbar (complex tensors; the linearized Einstein operator is linear over C)
x_km1 = sp.Matrix(4, 4, lambda i, j: -cc * (lc[i] * mbc[j] + mbc[i] * lc[j]))       # x(k,m) = cc, x(k,mbar) = 0
x_km2 = sp.Matrix(4, 4, lambda i, j: -cc * (lc[i] * mc[j] + mc[i] * lc[j]))         # x(k,mbar) = cc, x(k,m) = 0
c1, c2 = comps(x_km1), comps(x_km2)
ok('6  the component (l,m) contains x_km and not x_kmbar; the component (l,k) contains both  (%s, %s; %s, %s)' % (mp.nstr(c1[1], 2), mp.nstr(c2[1], 2), mp.nstr(c1[2], 2), mp.nstr(c2[2], 2)),
   c1[1] > mp.mpf('0.001') and c2[1] < TOL and c1[2] > mp.mpf('0.001') and c2[2] > mp.mpf('0.001') and c1[0] < TOL and c2[0] < TOL)
x_mm = sp.Matrix(4, 4, lambda i, j: a4 * (mc[i] * mbc[j] + mbc[i] * mc[j]))
dGm = lin_einstein_K(x_mm)
ll = sum(dGm[i, j] * lup[i] * lup[j] for i in range(4) for j in range(4))
# first transport equation in Boyer-Lindquist coordinates: D = l^mu d_mu, (E x)_ll = -[D^2 + (2r/rho^2) D + 4 a^2 cos^2/rho^4] x_mmbar
Dop = lambda fn: sum(lup[i] * sp.diff(fn, XK[i]) for i in range(4))
tr = -(Dop(Dop(a4)) + 2 * r / rho2 * Dop(a4) + 4 * av**2 * sp.cos(th)**2 / rho2**2 * a4)
fn = sp.lambdify(XK, [ll - tr, ll], 'mpmath', cse=True)
v = fn(*PT)
ok('6  x of component x_mmbar = H only: (E x)_ll = -[D^2 + (2r/rho^2) D + 4a^2 cos^2/rho^4] H  (residual %s, size %s)' % (mp.nstr(abs(v[0]), 2), mp.nstr(abs(v[1]), 2)),
   abs(v[0]) < TOL and abs(v[1]) > mp.mpf('0.001'))
x_mmc = sp.Matrix(4, 4, lambda i, j: cc * mbc[i] * mbc[j] + sp.conjugate(cc) * mc[i] * mc[j])
c_mm = comps(x_mmc)
ok('6    a tensor of components x_mm, x_mbarmbar (not of corrector type) does not contribute to (E x)_lm either', c_mm[1] > mp.mpf('0.001'), neg=True)
c_m4 = comps(x_mm)
ok('6  x of component x_mmbar only contributes to (E x)_lm and (E x)_lk as well (sources of the second and third equations)  (%s, %s)' % (mp.nstr(c_m4[1], 2), mp.nstr(c_m4[2], 2)),
   c_m4[1] > mp.mpf('0.001') and c_m4[2] > mp.mpf('0.001'))

print()
if FAIL:
    print('%d CHECK(S) FAILED:' % len(FAIL))
    for nme in FAIL:
        print('   ', nme)
    sys.exit(1)
print('ALL CHECKS PASSED (%d checks, of which %d negative controls, %d s)' % (NCHK[0], NCHK[1], time.time() - T0))
