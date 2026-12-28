#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rec_check14.py -- Volume 2, Chapter 10 (rec), Sec. 10.7.6 (s:rec:other): other reconstructions; the Lorenz gauge.

  1  generalities on a Ricci-flat background (Schwarzschild, arbitrary scalar kappa of the four coordinates):
     Box(nabla kappa) = nabla(Box kappa); trace of Lie_(nabla kappa) g = 2 Box kappa; divergence V of the trace-reversed
     pure gauge perturbation Lie_xi g is Box xi (e:lin:gauge_V);
  2  the mass perturbation of the Schwarzschild black hole in the Lorenz gauge (Property p:rec:Lorenz_mass):
     h0 = dg/dm is traceless and V[h0] = d(ln f/m); scaling identity 2 g = m h0 + Lie_N g, N = t d_t + r d_r;
     V[Lie_(t d_t) g] = -m V[h0]; V[Lie_(P d_r) g]; the family (e:rec:Lorenz_family) is in the Lorenz gauge (the vacuum
     equation is tested on h0 and on (e:rec:Lorenz_mass) only, the other terms being Lie derivatives of g);
     particular solution P_0; components in the ingoing Eddington-Finkelstein coordinates;
     splitting of h_vr into a pole, a logarithm and a regular part (proof of point 4); regularity on the future
     horizon for alpha = dm/m and the stated c_2; asymptotic values;
     the solution (e:rec:Lorenz_mass); jump of alpha across a source (e:rec:Lorenz_alpha_jump); comparison with the
     explicit Lorenz-gauge monopole of a particle on a circular orbit written by Barack & Lousto (2005);
  3  Kerr (exact, Boyer-Lindquist coordinates): scaling identity 2 g = m dg/dm + a dg/da + Lie_N g; dg/dm is traceless;
     Kerr, numerical (a = 3/5, m = 1, two points): V[dg/dm] = dS with S = (2/(r_+ - r_-)) ln((r - r_+)/(r - r_-)).
Negative controls are marked as such (evaluated numerically on explicit functions).

Usage: python3 rec_check14.py        (one to two minutes)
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


t, r, th, ph = sp.symbols('t r theta phi', real=True)
m = sp.symbols('m', positive=True)
X = (t, r, th, ph)
NUMPT = {t: sp.Rational(3, 10), r: sp.Rational(37, 10), th: sp.Rational(11, 10), ph: sp.Rational(2, 5), m: 1}


def nz(expr, repl=None):
    es = list(expr) if isinstance(expr, (sp.MatrixBase, list, tuple)) else [expr]
    for e in es:
        e = sp.sympify(e).subs(repl or {}).doit()
        if abs(sp.N(e.subs(NUMPT), 30)) > sp.Float('1e-6'):
            return True
    return False


class Bg:
    def __init__(self, g, simp=True):
        self.g = g
        self.gi = g.inv()
        if simp:
            self.gi = self.gi.applyfunc(sp.simplify)
        s = sp.simplify if simp else (lambda e: e)
        self.G = [[[s(sum(self.gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4)) / 2)
                    for c in range(4)] for b in range(4)] for a in range(4)]

    def trace(self, h):
        return sum(self.gi[i, j] * h[i, j] for i in range(4) for j in range(4))

    def V(self, h, simp=True):
        """V_a = nabla^b hbar_(ba)  (e:lin:def_V)"""
        g, gi, G = self.g, self.gi, self.G
        hb = h - g * self.trace(h) / 2
        D = [[[sp.diff(hb[a, b], X[c]) - sum(G[e][c][a] * hb[e, b] + G[e][c][b] * hb[a, e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
        out = [sum(gi[b, c] * D[a][b][c] for b in range(4) for c in range(4)) for a in range(4)]
        return [sp.simplify(e) for e in out] if simp else out

    def lie(self, xi):
        g = self.g
        return sp.Matrix(4, 4, lambda a, b: sum(xi[c] * sp.diff(g[a, b], X[c]) + g[c, b] * sp.diff(xi[c], X[a]) + g[a, c] * sp.diff(xi[c], X[b]) for c in range(4)))

    def box_scalar(self, k):
        sq = self.sq if hasattr(self, 'sq') else sp.sqrt(-self.g.det())
        return sum(sp.diff(sq * self.gi[a, b] * sp.diff(k, X[b]), X[a]) for a in range(4) for b in range(4)) / sq

    def box_vector_low(self, xi_low):
        """(Box xi)_a for a covector field"""
        gi, G = self.gi, self.G
        D1 = [[sp.diff(xi_low[a], X[b]) - sum(G[e][b][a] * xi_low[e] for e in range(4)) for b in range(4)] for a in range(4)]
        D2 = [[[sp.diff(D1[a][b], X[c]) - sum(G[e][c][a] * D1[e][b] + G[e][c][b] * D1[a][e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
        return [sum(gi[b, c] * D2[a][b][c] for b in range(4) for c in range(4)) for a in range(4)]

    def lin_einstein(self, h):
        g, gi, G = self.g, self.gi, self.G
        nh = [[[sp.diff(h[a, b], X[c]) - sum(G[e][c][a] * h[e, b] + G[e][c][b] * h[a, e] for e in range(4)) for c in range(4)] for b in range(4)] for a in range(4)]
        dG = [[[sum(gi[i, l] * (nh[l][k][j] + nh[l][j][k] - nh[j][k][l]) for l in range(4)) / 2 for k in range(4)] for j in range(4)] for i in range(4)]

        def ddG(i, j, k, c):
            return sp.diff(dG[i][j][k], X[c]) + sum(G[i][c][e] * dG[e][j][k] - G[e][c][j] * dG[i][e][k] - G[e][c][k] * dG[i][j][e] for e in range(4))
        dR = sp.zeros(4, 4)
        for j in range(4):
            for k in range(j, 4):
                dR[j, k] = dR[k, j] = sp.simplify(sum(ddG(i, j, k, i) - ddG(i, j, i, k) for i in range(4)))
        sc = sp.simplify(sum(gi[i, j] * dR[i, j] for i in range(4) for j in range(4)))
        return (dR - g * sc / 2).applyfunc(sp.simplify)


f = 1 - 2 * m / r
gS = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
S = Bg(gS)
S.sq = r**2 * sp.sin(th)          # sqrt(-g)

# ---------------------------------------------------------------------------------------------------------------------
print('1  generalities (Schwarzschild background, arbitrary functions of the four coordinates)')
kap = sp.Function('kappa')(*X)
dk = [sp.diff(kap, x) for x in X]
bx = S.box_vector_low(dk)
ok('1  (e:rec:Lorenz_grad): Box(nabla_a kappa) = nabla_a(Box kappa)', all(sp.simplify(bx[a] - sp.diff(S.box_scalar(kap), X[a])) == 0 for a in range(4)))
xi_up = [sum(S.gi[a, b] * dk[b] for b in range(4)) for a in range(4)]
Lk = S.lie(xi_up)
ok('1  trace of Lie_(nabla kappa) g = 2 Box kappa', sp.simplify(S.trace(Lk) - 2 * S.box_scalar(kap)) == 0)
ok('1  (e:lin:gauge_V): V[Lie_(nabla kappa) g] = nabla(Box kappa)', all(sp.simplify(e - sp.diff(S.box_scalar(kap), X[a])) == 0 for a, e in enumerate(S.V(Lk))))
xg = [sp.Function('xi%d' % i)(*X) for i in range(4)]
xg_low = [sum(gS[a, b] * xg[b] for b in range(4)) for a in range(4)]
Vg = S.V(S.lie(xg))
bxg = S.box_vector_low(xg_low)
ok('1  (e:lin:gauge_V): V[Lie_xi g] = Box xi for an arbitrary vector field', all(sp.simplify(Vg[a] - bxg[a]) == 0 for a in range(4)))

# ---------------------------------------------------------------------------------------------------------------------
print('2  the mass perturbation of the Schwarzschild black hole in the Lorenz gauge')
h0 = sp.diff(gS, m)
ok('2  h0 = dg/dm = (2/r) dt^2 + (2/(r f^2)) dr^2, traceless', (h0 - sp.diag(2 / r, 2 / (r * f**2), 0, 0)).applyfunc(sp.simplify) == sp.zeros(4, 4) and sp.simplify(S.trace(h0)) == 0)
Sfun = sp.log(f) / m
V0 = S.V(h0)
ok('2  (e:rec:Lorenz_V_mass): V[h0] = d(ln f/m), i.e. V_r = 2/(r^2 f)', V0[0] == 0 and V0[2] == 0 and V0[3] == 0 and sp.simplify(V0[1] - sp.diff(Sfun, r)) == 0 and sp.simplify(V0[1] - 2 / (r**2 * f)) == 0)
ok('2    V[h0] = 0 (h0 in the Lorenz gauge)', nz(V0), neg=True)
Nv = [t, r, 0, 0]
ok('2  (e:rec:scaling): 2 g = m dg/dm + Lie_N g, N = t d_t + r d_r', (2 * gS - m * h0 - S.lie(Nv)).applyfunc(sp.simplify) == sp.zeros(4, 4))
Vt = S.V(S.lie([t, 0, 0, 0]))
ok('2  V[Lie_(t d_t) g] = -m V[h0], Lie_(t d_t) g = -2 f dt^2', all(sp.simplify(Vt[a] + m * V0[a]) == 0 for a in range(4)) and (S.lie([t, 0, 0, 0]) - sp.diag(-2 * f, 0, 0, 0)).applyfunc(sp.simplify) == sp.zeros(4, 4))
P = sp.Function('P')(r)
VP = S.V(S.lie([0, P, 0, 0]))
ok('2  V[Lie_(P d_r) g] = (P\'\' + 2P\'/r - 2P/r^2) dr', VP[0] == 0 and VP[2] == 0 and VP[3] == 0 and sp.simplify(VP[1] - (sp.diff(P, r, 2) + 2 * sp.diff(P, r) / r - 2 * P / r**2)) == 0)
LP = S.lie([0, P, 0, 0])
ok('2  Lie_(P d_r) g = -P f\' dt^2 + (2P\'/f - P f\'/f^2) dr^2 + 2 r P q',
   (LP - sp.diag(-P * sp.diff(f, r), 2 * sp.diff(P, r) / f - P * sp.diff(f, r) / f**2, 2 * r * P, 2 * r * P * sp.sin(th)**2)).applyfunc(sp.simplify) == sp.zeros(4, 4))
bet = sp.Function('beta')(r)
Lb = S.lie([bet, 0, 0, 0])
Vb = S.V(Lb)
ok('2  Lie_(beta(r) d_t) g has the only components (t,r) = -f beta\'; its V has only a t component',
   sp.simplify(Lb[0, 1] + f * sp.diff(bet, r)) == 0 and all(sp.simplify(Lb[i, j]) == 0 for i in range(4) for j in range(4) if (i, j) not in ((0, 1), (1, 0))) and Vb[1] == 0 and Vb[2] == 0 and Vb[3] == 0)
# particular solution P0 of P'' + 2P'/r - 2P/r^2 = -2/(r^2 f)
P0 = -((r - 8 * m**3 / r**2) * sp.log(f) - m - 4 * m**2 / r - 8 * m**3 / r**2 * sp.log(r / (2 * m))) / (3 * m)
ode = lambda Pf: sp.diff(Pf, r, 2) + 2 * sp.diff(Pf, r) / r - 2 * Pf / r**2
ok('2  (e:rec:Lorenz_P0): P_0 solves P\'\' + 2P\'/r - 2P/r^2 = -2/(r^2 f)', sp.simplify(ode(P0) + 2 / (r**2 * f)) == 0)
ok('2  r and 1/r^2 solve the homogeneous equation', sp.simplify(ode(r)) == 0 and sp.simplify(ode(1 / r**2)) == 0)
al, c1, c2, b1, dm = sp.symbols('alpha c_1 c_2 b_1 delta_m', real=True)
Pfam = (dm - al * m) * P0 + c1 * r + c2 / r**2
hodd = sp.zeros(4, 4)
hodd[0, 1] = hodd[1, 0] = 1 / (r**2 * f)
ok('2  the term in b_1: (dt dr + dr dt)/(r^2 f) = Lie_xi g with xi = d_t/(r - 2m), and its divergence V vanishes',
   (S.lie([1 / (r - 2 * m), 0, 0, 0]) - hodd).applyfunc(sp.simplify) == sp.zeros(4, 4) and all(sp.simplify(e) == 0 for e in S.V(hodd)))
hfam = dm * h0 + al * S.lie([t, 0, 0, 0]) + S.lie([0, Pfam, 0, 0]) + b1 * hodd
Vfam = S.V(hfam)
ok('2  (e:rec:Lorenz_family): h = dm h0 + alpha Lie_(t d_t) g + Lie_(P d_r) g + b_1 h_odd with P = (dm - alpha m) P_0 + c_1 r + c_2/r^2 is in the Lorenz gauge', all(sp.simplify(e) == 0 for e in Vfam))
ok('2    with P = delta_m P_0 + c_1 r + c_2/r^2 for alpha different from 0', nz(S.V(dm * h0 + al * S.lie([t, 0, 0, 0]) + S.lie([0, dm * P0 + c1 * r + c2 / r**2, 0, 0])), {al: sp.Rational(1, 3), c1: 1, c2: 2, dm: 1}), neg=True)
ok('2  h0 is a solution of the linearized Einstein equation in vacuum', S.lin_einstein(h0) == sp.zeros(4, 4))
ok('2  (e:rec:Lorenz_comp): h_tt = 2 dm/r - 2 alpha f - P f\', h_tr = b_1/(r^2 f), h_rr = 2 dm/(r f^2) - P f\'/f^2 + 2P\'/f, h_AB = 2 r P q_AB',
   sp.simplify(hfam[0, 0] - (2 * dm / r - 2 * al * f - Pfam * sp.diff(f, r))) == 0 and sp.simplify(hfam[1, 1] - (2 * dm / (r * f**2) - Pfam * sp.diff(f, r) / f**2 + 2 * sp.diff(Pfam, r) / f)) == 0
   and sp.simplify(hfam[2, 2] - 2 * r * Pfam) == 0 and sp.simplify(hfam[0, 1] - b1 / (r**2 * f)) == 0)
# asymptotics
ok('2  point 3: P_0 -> 1, r(P_0 - 1) -> 2m, h_tt -> -2 alpha, h_rr -> 2 c_1, h_(theta theta)/r^2 -> 2 c_1 for r -> infinity',
   sp.limit(P0, r, sp.oo) == 1 and sp.simplify(sp.limit(r * (P0 - 1), r, sp.oo) - 2 * m) == 0 and sp.limit(hfam[0, 0], r, sp.oo) == -2 * al
   and sp.simplify(sp.limit(hfam[1, 1], r, sp.oo) - 2 * c1) == 0 and sp.simplify(sp.limit(hfam[2, 2] / r**2, r, sp.oo) - 2 * c1) == 0)
# horizon: P_0(2m) = 1; logarithmic derivative
ok('2  P_0(2m) = 1', sp.simplify(sp.limit(P0, r, 2 * m, '+') - 1) == 0)
dP0 = sp.diff(P0, r)
ok('2  P_0\' ~ -(1/m) ln f at the horizon (limit of P_0\'/ln f is -1/m): h_(theta theta) = 2 r P is not C^1 there unless alpha = dm/m',
   sp.simplify(sp.limit(dP0 / sp.log(f), r, 2 * m, '+') + 1 / m) == 0)
# the regular family: alpha = dm/m, P = c1 r + c2/r^2 with P(2m) = 2 dm - b1/(2m)
Preg = c1 * r + (8 * m**2 * dm - 8 * m**3 * c1 - 2 * m * b1) / r**2
hreg = dm * h0 + dm * S.lie([t, 0, 0, 0]) / m + S.lie([0, Preg, 0, 0]) + b1 * hodd
EF_vr = sp.simplify(-hreg[0, 0] / f + hreg[0, 1])                             # (e:rec:Lorenz_EF), t = v - r_*
EF_rr = sp.simplify(hreg[1, 1] + hreg[0, 0] / f**2 - 2 * hreg[0, 1] / f)
Nfun = 2 * dm / r - Preg * sp.diff(f, r) - b1 / r**2
nfun = sp.cancel(sp.together(Nfun / (r - 2 * m)))
ok('2  proof of point 4: N = (r - 2m) n with n regular at r = 2m, h_vr = -r n + 2 dm/m, h_rr^EF = -(r^3 n)\'/m',
   sp.simplify(sp.denom(nfun).subs(r, 2 * m)) != 0 and sp.simplify(EF_vr - (-r * nfun + 2 * dm / m)) == 0 and sp.simplify(EF_rr + sp.diff(r**3 * nfun, r) / m) == 0)
den = lambda e: sp.denom(sp.cancel(sp.together(e)))
ok('2  for alpha = dm/m and c_2 = 8 m^2 dm - 8 m^3 c_1 - 2 m b_1: the components h_vv, h_vr, h_rr in ingoing Eddington-Finkelstein coordinates are rational functions of r without pole at r = 2m (all c_1, b_1)',
   all(sp.simplify(den(e).subs(r, 2 * m)) != 0 for e in (sp.simplify(hreg[0, 0]), EF_vr, EF_rr)))
Pbad = c1 * r + c2 / r**2
hbad = h0 + S.lie([t, 0, 0, 0]) / m + S.lie([0, Pbad, 0, 0])
# proof of point 4, (i) => (ii): h_vr = -N_reg/f - (2 beta/3) (r^2 + 2mr + 4m^2)/r^3 ln f + 2 alpha for the whole family
beta_ = dm - al * m
P0reg = (m + 4 * m**2 / r + 8 * m**3 / r**2 * sp.log(r / (2 * m))) / (3 * m)
Nreg = 2 * dm / r - (beta_ * P0reg + c1 * r + c2 / r**2) * sp.diff(f, r) - b1 / r**2
hvr_fam = -hfam[0, 0] / f + hfam[0, 1]
ok('2  (e:rec:Lorenz_hvr) and its splitting: P_0 = -(r - 8m^3/r^2) ln f/(3m) + P_0^reg and h_vr = -N^reg/f - (2 beta/3)(r^2 + 2mr + 4m^2)/r^3 ln f + 2 alpha',
   sp.simplify(P0 - (-(r - 8 * m**3 / r**2) * sp.log(f) / (3 * m) + P0reg)) == 0
   and sp.simplify(hvr_fam - (-Nreg / f - sp.Rational(2, 3) * beta_ * (r**2 + 2 * m * r + 4 * m**2) / r**3 * sp.log(f) + 2 * al)) == 0)
ok('2  coefficient of ln f at r = 2m is -beta/m; N^reg(2m) = delta m/m - (beta + 2 m c_1 + c_2/(4 m^2))/(2m) - b_1/(4 m^2) (P_0^reg(2m) = 1)',
   sp.simplify((-sp.Rational(2, 3) * beta_ * (r**2 + 2 * m * r + 4 * m**2) / r**3).subs(r, 2 * m) + beta_ / m) == 0
   and sp.simplify(Nreg.subs(r, 2 * m) - (dm / m - (beta_ + 2 * m * c1 + c2 / (4 * m**2)) / (2 * m) - b1 / (4 * m**2))) == 0)
c2tuned = sp.solve(Nreg.subs(r, 2 * m), c2)[0]
num4 = {m: 1, dm: 1, al: sp.Rational(1, 4), c1: sp.Rational(1, 3), b1: sp.Rational(1, 5)}
hv = lambda expr, x: sp.N(expr.subs(num4).subs(r, 2 + sp.Rational(1, 10)**x), 30)
gen = hvr_fam.subs(c2, 1)
tun = hvr_fam.subs(c2, c2tuned)
ok('2  numerically (m = dm = 1, alpha = 1/4): for a generic c_2, (r - 2m) h_vr tends to a non-zero constant; for the tuned c_2, h_vr/ln f tends to -beta/m = -3/4',
   abs(hv(gen, 8) * sp.Rational(1, 10)**8 / (hv(gen, 6) * sp.Rational(1, 10)**6) - 1) < sp.Float('1e-3') and abs(hv(gen, 8) * sp.Rational(1, 10)**8) > sp.Float('1e-2')
   and abs((hv(tun, 12) - hv(tun, 8)) / (sp.log(sp.Rational(1, 10)**12) - sp.log(sp.Rational(1, 10)**8)) + sp.Rational(3, 4)) < sp.Float('1e-3'))
num4b = dict(num4)
num4b[al] = 1                                                   # alpha = dm/m
hvb = lambda x: sp.N(hvr_fam.subs(c2, c2tuned).subs(num4b).subs(r, 2 + sp.Rational(1, 10)**x), 30)
ok('2    for alpha = dm/m and the tuned c_2, h_vr still diverges', abs(hvb(12) - hvb(8)) < sp.Float('1e-6'), neg=True)
ok('2    for alpha = 1/m, dm = 1 without the condition on c_2, h_vr is regular at r = 2m',
   sp.simplify(den(sp.simplify(-hbad[0, 0] / f)).subs(r, 2 * m)) == 0 and nz(sp.simplify(-hbad[0, 0] * (r - 2 * m) / f), {c1: 1, c2: 1, r: 2}), neg=True)
hL = hreg.subs({c1: 0, b1: 0, dm: 1})
ok('2  (e:rec:Lorenz_mass): for c_1 = 0, h_tt = -2/m + 6/r - 16 m^3/r^4, h_rr = (2/r - 16 m^3/r^4)/f^2 - 32 m^2/(r^3 f), h_AB = (16 m^2/r) q_AB',
   sp.simplify(hL[0, 0] - (-2 / m + 6 / r - 16 * m**3 / r**4)) == 0 and sp.simplify(hL[1, 1] - ((2 / r - 16 * m**3 / r**4) / f**2 - 32 * m**2 / (r**3 * f))) == 0
   and sp.simplify(hL[2, 2] - 16 * m**2 / r) == 0)
ok('2  it is in the Lorenz gauge, solves the vacuum equation, and h_tt -> -2/m at infinity', all(sp.simplify(e) == 0 for e in S.V(hL)) and S.lin_einstein(hL) == sp.zeros(4, 4) and sp.limit(hL[0, 0], r, sp.oo) == -2 / m)
ok('2  (e:rec:Lorenz_mass) in Eddington-Finkelstein coordinates: h_vr = 2/m - 2/r - 4m/r^2 - 8m^2/r^3, h_rr = -2/m + 8m/r^2',
   sp.simplify(-hL[0, 0] / f - (2 / m - 2 / r - 4 * m / r**2 - 8 * m**2 / r**3)) == 0 and sp.simplify(hL[1, 1] + hL[0, 0] / f**2 - (-2 / m + 8 * m / r**2)) == 0)
ok('2  scaling solution: (2/m) g = h0 + (1/m) Lie_(t d_t + r d_r) g is the member alpha = 1/m, c_1 = 1/m, c_2 = 0', (hreg.subs({c1: 1 / m, b1: 0, dm: 1}) - 2 * gS / m).applyfunc(sp.simplify) == sp.zeros(4, 4))
# Example x:rec:Lorenz_particle: jump of alpha across a source located on r = r0
r0 = sp.Symbol('r_0', positive=True)
dmp, dmm, alp, alm, Pp, Pm = sp.symbols('dm_p dm_m alpha_p alpha_m P_p P_m', real=True)
f0 = 1 - 2 * m / r0
htt = lambda d_, a_, P_: 2 * d_ / r0 - 2 * a_ * f0 - P_ * 2 * m / r0**2
sol = sp.solve([Pp - Pm, htt(dmp, alp, Pp) - htt(dmm, alm, Pm)], [Pp, alp], dict=True)[0]
ok('2  (e:rec:Lorenz_alpha_jump): continuity of h_AB and h_tt at r_0 gives alpha^+ - alpha^- = (dm^+ - dm^-)/(r_0 - 2m)', sp.simplify(sol[alp] - alm - (dmp - dmm) / (r0 - 2 * m)) == 0)
eps_c = (r0 - 2 * m) / sp.sqrt(r0 * (r0 - 3 * m))
ok('2  with E = m_p eps, eps = (r_0 - 2m)/sqrt(r_0 (r_0 - 3m)): 2E/(r_0 - 2m) = 2 m_p/sqrt(r_0 (r_0 - 3m))', sp.simplify(2 * eps_c / (r0 - 2 * m) - 2 / sp.sqrt(r0 * (r0 - 3 * m))) == 0)

# the solution with alpha^+ = 0 (Berndtson): Barack-Lousto member + dm_minus h^L_M, dm_minus = -m E/(r0 - 2m)
En = sp.Symbol('E_p', positive=True)
dmminus = -m * En / (r0 - 2 * m)
ok('2  (e:rec:Lorenz_Berndtson): alpha^+ = E/(r_0 - 2m) + dm^-/m = 0, dm^+ = E (r_0 - 3m)/(r_0 - 2m) = m_p sqrt(1 - 3m/r_0) for E = m_p eps',
   sp.simplify(En / (r0 - 2 * m) + dmminus / m) == 0 and sp.simplify(dmminus + En - En * (r0 - 3 * m) / (r0 - 2 * m)) == 0
   and sp.simplify((eps_c * (r0 - 3 * m) / (r0 - 2 * m))**2 - (1 - 3 * m / r0)) == 0)
# the regular pure gauge member with b1: dm = alpha = c1 = 0, c2 = -2 m b1
hodd_reg = hreg.subs({dm: 0, c1: 0})
ok('2  (e:rec:Lorenz_odd): components in Eddington-Finkelstein coordinates b_1 [4m^2/r^4, (r + 2m)/r^3, -2/r^2, -(4m/r) q]',
   sp.simplify(hodd_reg[0, 0] - 4 * m**2 * b1 / r**4) == 0 and sp.simplify(-hodd_reg[0, 0] / f + hodd_reg[0, 1] - b1 * (r + 2 * m) / r**3) == 0
   and sp.simplify(hodd_reg[1, 1] + hodd_reg[0, 0] / f**2 - 2 * hodd_reg[0, 1] / f + 2 * b1 / r**2) == 0 and sp.simplify(hodd_reg[2, 2] + 4 * m * b1 / r) == 0)
ok('2  it is Lie_xi g with xi = b_1 [d_t/(r - 2m) - (2m/r^2) d_r], and it is in the Lorenz gauge',
   (S.lie([b1 / (r - 2 * m), -2 * m * b1 / r**2, 0, 0]) - hodd_reg).applyfunc(sp.simplify) == sp.zeros(4, 4) and all(sp.simplify(e) == 0 for e in S.V(hodd_reg)))
# comparison with the explicit Lorenz-gauge monopole of Barack & Lousto, Phys. Rev. D 72, 104026 (2005), Eqs. (46) and (49)
# (particle of mass mu and specific energy E on a circular orbit of radius r0; formulas transcribed from the article)
mu_, E_ = sp.symbols('mu E', positive=True)
PBL = r**2 + 2 * m * r + 4 * m**2
QBL = r**3 - m * r**2 - 2 * m**2 * r + 12 * m**3
ABL = 2 * mu_ * E_ / (3 * m * r0 * f0) * (m - (r0 - 3 * m) * sp.log(f0))
BLin = (-ABL * f * m * PBL / r**3, ABL * QBL / (r**3 * f), ABL * f * PBL)
BLout = (2 * mu_ * E_ / (3 * r**4 * r0 * f0) * (3 * r**3 * (r0 - r) + m**2 * (r0**2 - 12 * m * r0 + 8 * m**2) + (r0 - 3 * m) * (-r * m * (r + 4 * m) + r * PBL * f * sp.log(f) + 8 * m**3 * sp.log(r0 / r))),
         -2 * mu_ * E_ / (3 * r**4 * r0 * f0 * f**2) * (-r**3 * r0 - 2 * m * r * (r0**2 - 6 * m * r0 - 10 * m**2) + 3 * m**2 * (r0**2 - 12 * m * r0 + 8 * m**2)
                                                    + (r0 - 3 * m) * (5 * m * r**2 + (r / m) * QBL * f * sp.log(f) - 8 * m**2 * (2 * r - 3 * m) * sp.log(r0 / r))),
         -2 * mu_ * E_ / (9 * r * r0 * f0) * (3 * r0**2 * m - 80 * m**2 * r0 + 156 * m**3 + (r0 - 3 * m) * (-3 * r**2 - 12 * m * r + 3 * (r / m) * PBL * f * sp.log(f) + 44 * m**2 + 24 * m**2 * sp.log(r0 / r))))
comp = lambda d_, a_, P_: (2 * d_ / r - 2 * a_ * f - P_ * sp.diff(f, r), 2 * d_ / (r * f**2) - P_ * sp.diff(f, r) / f**2 + 2 * sp.diff(P_, r) / f, 2 * r * P_)
Pin = (ABL / 2) * (r - 8 * m**3 / r**2)                     # interior: delta m = 0, alpha = 0, c_1 = A/2, c_2 = -8 m^3 c_1
ok('2  Barack-Lousto, interior (their Eq. 46) = member delta m = 0, alpha = 0, P = (A/2)(r - 8m^3/r^2) of the family (exact)',
   all(sp.simplify(x - y) == 0 for x, y in zip(comp(0, 0, Pin), BLin)))
dmo, alo = mu_ * E_, mu_ * E_ / (r0 * f0)
c2o = r0**2 * (Pin.subs(r, r0) - (dmo - alo * m) * P0.subs(r, r0))                 # continuity of P at r0
Pout = (dmo - alo * m) * P0 + c2o / r**2
vals = {m: sp.Rational(13, 10), mu_: sp.Rational(7, 10), E_: sp.Rational(9, 10), r0: sp.Rational(91, 10)}
res = max(abs(sp.N((x - y).subs(vals).subs(r, rv), 40)) for x, y in zip(comp(dmo, alo, Pout), BLout) for rv in (sp.Rational(101, 10), sp.Rational(173, 10)))
ok('2  Barack-Lousto, exterior (their Eq. 49) = member delta m = mu E, alpha = mu E/(r_0 f_0), c_1 = 0, c_2 from the continuity of P at r_0  (numerical, 2 radii: residual %s)' % sp.N(res, 2),
   res < sp.Float('1e-30'))
res2 = max(abs(sp.N((x - y).subs(vals).subs(r, sp.Rational(101, 10)), 40)) for x, y in zip(comp(dmo, 0, Pout), BLout))
ok('2    the same with alpha = 0 in the exterior', res2 > sp.Float('1e-3'), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('3  Kerr')
a = sp.symbols('a', positive=True)
rho2 = r**2 + a**2 * sp.cos(th)**2
Dl = r**2 - 2 * m * r + a**2
gK = sp.zeros(4, 4)
gK[0, 0] = -(1 - 2 * m * r / rho2)
gK[0, 3] = gK[3, 0] = -2 * m * a * r * sp.sin(th)**2 / rho2
gK[1, 1] = rho2 / Dl
gK[2, 2] = rho2
gK[3, 3] = (r**2 + a**2 + 2 * m * a**2 * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
hM = sp.diff(gK, m)
ha = sp.diff(gK, a)
LN = sp.Matrix(4, 4, lambda i, j: sum(Nv[c] * sp.diff(gK[i, j], X[c]) + gK[c, j] * sp.diff(Nv[c], X[i]) + gK[i, c] * sp.diff(Nv[c], X[j]) for c in range(4)))
ok('3  (e:rec:scaling_Kerr): 2 g = m dg/dm + a dg/da + Lie_N g, N = t d_t + r d_r (exact)', (2 * gK - m * hM - a * ha - LN).applyfunc(sp.simplify) == sp.zeros(4, 4))
ok('3    without the term a dg/da', nz(2 * gK - m * hM - LN, {a: sp.Rational(3, 5)}), neg=True)
gKi = gK.inv().applyfunc(sp.simplify)
ok('3  dg/dm (at fixed a and Boyer-Lindquist coordinates) is traceless', sp.simplify(sum(gKi[i, j] * hM[i, j] for i in range(4) for j in range(4))) == 0)
# numerical: V[dg/dm] = dS
av, mv = sp.Rational(3, 5), sp.Integer(1)
K = Bg(gK.subs({a: av, m: mv}), simp=False)
hMn = hM.subs({a: av, m: mv})
Vn = K.V(hMn, simp=False)
rp, rm = mv + sp.sqrt(mv**2 - av**2), mv - sp.sqrt(mv**2 - av**2)
SK = 2 / (rp - rm) * sp.log((r - rp) / (r - rm))
dSK = [sp.diff(SK, x) for x in X]
fn = sp.lambdify(X, [Vn[i] - dSK[i] for i in range(4)] + [Vn[1]], 'mpmath', cse=True)
for PT in ((mp.mpf('0.3'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4')), (mp.mpf('-1.2'), mp.mpf('2.3'), mp.mpf('2.4'), mp.mpf('5.1'))):
    v = [abs(z) for z in fn(*PT)]
    ok('3  (e:rec:Lorenz_V_Kerr): V[dg/dm] = d[(2/(r_+ - r_-)) ln((r - r_+)/(r - r_-))] at r = %s, theta = %s  (residual %s, size %s)' % (mp.nstr(PT[1], 3), mp.nstr(PT[2], 3), mp.nstr(max(v[:4]), 2), mp.nstr(v[4], 2)),
       max(v[:4]) < TOL and v[4] > mp.mpf('0.001'))
SKw = 2 / (rp - rm) * sp.log((r - rp) / r)
fn2 = sp.lambdify(X, Vn[1] - sp.diff(SKw, r), 'mpmath', cse=True)
ok('3    with ln((r - r_+)/r) instead', abs(fn2(mp.mpf('0.3'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4'))) > mp.mpf('0.001'), neg=True)
Van = K.V(ha.subs({a: av, m: mv}), simp=False)
fn3 = sp.lambdify(X, Van, 'mpmath', cse=True)
va = [abs(z) for z in fn3(mp.mpf('0.3'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4'))]
ok('3  V[dg/da] does not vanish: dg/da at fixed Boyer-Lindquist coordinates is not in the Lorenz gauge  (%s)' % mp.nstr(max(va), 2), max(va) > mp.mpf('0.001'))

print()
if FAIL:
    print('%d CHECK(S) FAILED:' % len(FAIL))
    for nme in FAIL:
        print('   ', nme)
    sys.exit(1)
print('ALL CHECKS PASSED (%d checks, of which %d negative controls, %d s)' % (NCHK[0], NCHK[1], time.time() - T0))
