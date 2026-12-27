#!/usr/bin/env python3
"""
Chapter 2 (lin) -- numerical checks (mpmath, 40 digits) of the formulas of linear and
second-order perturbation theory, with the conventions of Vol. 1 (MTW signs):

  g(eps) = g + eps h  on a background without any symmetry (parts A-C) or on the
  Schwarzschild background (parts D-E); "delta" = d/d eps at eps = 0.

 A. first order: delta Gamma, delta Riem, delta Ric (two forms), delta R, delta G,
    Lorenz-gauge (Lichnerowicz) form;
 B. gauge: delta Ric [Lie_xi g] = Lie_xi Ric  (Stewart-Walker mechanism);
 C. second order: (1/2) d^2/d eps^2 Ric = R^(2)[h];
 D. Schwarzschild background: delta G in terms of the trace-reversed perturbation,
    linearized Bianchi identity nabla^mu delta G_{mu nu} = 0;
 E. symplectic current: nabla_mu w^mu[h1,h2] = (1/16 pi) (h2^{ab} dG_ab[h1] - h1^{ab} dG_ab[h2]).
"""
import itertools
import sympy as sp
import mpmath as mp

mp.mp.dps = 40
TOL = mp.mpf(10) ** (-18)
R4 = range(4)
I4 = list(itertools.product(R4, repeat=4))


class Background:
    """metric g + eps*h given symbolically; numerical curvature at a point for any eps"""

    def __init__(self, X, g, h):
        self.X = X
        eps = sp.Symbol('eps')
        self.eps = eps
        G = g + eps * h
        args = list(X) + [eps]
        self.f_g = sp.lambdify(args, G, 'mpmath')
        self.f_dg = sp.lambdify(args, [[[sp.diff(G[i, j], c) for j in R4] for i in R4] for c in X], 'mpmath')
        self.f_ddg = sp.lambdify(args, [[[[sp.diff(G[i, j], c, d) for j in R4] for i in R4] for d in X] for c in X],
                                 'mpmath')
        self.f_h = sp.lambdify(list(X), h, 'mpmath')
        self.f_dh = sp.lambdify(list(X), [[[sp.diff(h[i, j], c) for j in R4] for i in R4] for c in X], 'mpmath')
        self.f_ddh = sp.lambdify(list(X), [[[[sp.diff(h[i, j], c, d) for j in R4] for i in R4] for d in X] for c in X],
                                 'mpmath')

    def geom(self, pt, eps=0):
        """returns dict with g, ginv, Chr[a][b][c] = Gamma^a_{bc}, dChr[e][a][b][c] = d_e Gamma^a_{bc},
        Riem[(a,b,c,d)] = R^a_{bcd}, Ric (matrix), Rs"""
        a_ = list(pt) + [eps]
        g = mp.matrix(self.f_g(*a_)); ginv = g**-1
        dg = self.f_dg(*a_); ddg = self.f_ddg(*a_)
        Chr = [[[sum(ginv[a, d] * (dg[c][d][b] + dg[b][d][c] - dg[d][b][c]) for d in R4) / 2
                 for c in R4] for b in R4] for a in R4]
        dginv = [-(ginv * mp.matrix(dg[c]) * ginv) for c in R4]
        dChr = [[[[sum(dginv[e][a, d] * (dg[c][d][b] + dg[b][d][c] - dg[d][b][c])
                       + ginv[a, d] * (ddg[e][c][d][b] + ddg[e][b][d][c] - ddg[e][d][b][c]) for d in R4) / 2
                   for c in R4] for b in R4] for a in R4] for e in R4]
        Riem = {}
        for a, b, c, d in I4:
            Riem[(a, b, c, d)] = dChr[c][a][b][d] - dChr[d][a][b][c] \
                + sum(Chr[a][c][f] * Chr[f][b][d] - Chr[a][d][f] * Chr[f][b][c] for f in R4)
        Ric = mp.matrix(4, 4)
        for b in R4:
            for d in R4:
                Ric[b, d] = sum(Riem[(a, b, a, d)] for a in R4)
        Rs = sum(ginv[a, b] * Ric[a, b] for a in R4 for b in R4)
        return dict(g=g, ginv=ginv, Chr=Chr, dChr=dChr, Riem=Riem, Ric=Ric, Rs=Rs)

    def cov(self, pt, B=None):
        """h, nabla_a h_bc =: c1[a][b][c], nabla_a nabla_b h_cd =: c2[a][b][c][d] w.r.t. the background (eps=0)"""
        B = B or self.geom(pt)
        Chr, dChr = B['Chr'], B['dChr']
        h = mp.matrix(self.f_h(*pt)); dh = self.f_dh(*pt); ddh = self.f_ddh(*pt)
        c1 = [[[dh[a][b][c] - sum(Chr[d][a][b] * h[d, c] + Chr[d][a][c] * h[b, d] for d in R4)
                for c in R4] for b in R4] for a in R4]
        # partial_a (nabla_b h_cd)
        pc1 = [[[[ddh[a][b][c][d] - sum(dChr[a][e][b][c] * h[e, d] + Chr[e][b][c] * dh[a][e][d]
                                         + dChr[a][e][b][d] * h[c, e] + Chr[e][b][d] * dh[a][c][e] for e in R4)
                  for d in R4] for c in R4] for b in R4] for a in R4]
        c2 = [[[[pc1[a][b][c][d] - sum(Chr[e][a][b] * c1[e][c][d] + Chr[e][a][c] * c1[b][e][d]
                                       + Chr[e][a][d] * c1[b][c][e] for e in R4)
                  for d in R4] for c in R4] for b in R4] for a in R4]
        return h, c1, c2


def deps(F, order=1):
    """d^order/d eps^order at eps = 0 of the real function F(eps)"""
    return mp.diff(F, 0, order)


def check(name, pairs, scale=1):
    worst = max(abs(a - b) for a, b in pairs)
    assert worst < TOL * scale, (name, worst)
    print("   %-72s max |diff| = %s" % (name, mp.nstr(worst, 3)))


# ===================================================================== generic background
t, x, y, z = sp.symbols('t x y z', real=True)
X = [t, x, y, z]
Af = 1 + x**2 / 5 + y * z / 7 + t / 9
Bf = 1 + sp.sin(y) / 3 + t * z / 11
Cf = 2 + sp.cos(x) / 4 + z**2 / 13 + t * y / 17
Ef = sp.Rational(3, 2) + x * y / 8 + sp.sin(t) / 6
g0 = sp.diag(-Af**2, Bf**2, Cf**2, Ef**2)
g0[0, 1] = g0[1, 0] = x * y / 9 + z / 14          # make it non-diagonal
g0[2, 3] = g0[3, 2] = sp.sin(t + x) / 10


def sym_matrix(entries):
    M = sp.zeros(4, 4)
    k = 0
    for i in R4:
        for j in range(i, 4):
            M[i, j] = M[j, i] = entries[k]; k += 1
    return M


h_gen = sym_matrix([sp.sin(x * y) / 3, t * z / 5, y**2 / 7, sp.cos(z) / 6, x * t / 4 + sp.sin(y) / 5,
                    z * x / 6, t**2 / 9 + y / 8, sp.cos(t * x) / 4, y * z / 5 + t / 7, sp.sin(x + z) / 3])
pt = [mp.mpf('0.31'), mp.mpf('0.47'), mp.mpf('-0.23'), mp.mpf('0.58')]
bg = Background(X, g0, h_gen)
B = bg.geom(pt)
g, ginv, Chr, Riem, Ric, Rs = B['g'], B['ginv'], B['Chr'], B['Riem'], B['Ric'], B['Rs']
h, c1, c2 = bg.cov(pt, B)


def up(M):
    return ginv * M * ginv


hup = up(h)                                   # h^{ab}
htr = sum(ginv[a, b] * h[a, b] for a in R4 for b in R4)
Rdn = {k: sum(g[k[0], f] * Riem[(f, k[1], k[2], k[3])] for f in R4) for k in I4}   # R_{abcd}

print("A. first-order perturbation of the curvature (generic background, generic h)")
# (A1) delta Gamma^l_{mn} = 1/2 g^{lr} (nabla_m h_{nr} + nabla_n h_{mr} - nabla_r h_{mn})
dGam = [[[sum(ginv[l, r] * (c1[m][n][r] + c1[n][m][r] - c1[r][m][n]) for r in R4) / 2
          for n in R4] for m in R4] for l in R4]
check("delta Gamma", [(dGam[l][m][n], deps(lambda e: bg.geom(pt, e)['Chr'][l][m][n]))
                      for l, m, n in [(0, 1, 2), (1, 1, 3), (2, 0, 0), (3, 2, 1), (0, 0, 3), (1, 2, 3)]])
# (A2) delta R^r_{smn} = nabla_m dGam^r_{ns} - nabla_n dGam^r_{ms}
def dRiem(r, s, m, n):
    return sum(ginv[r, l] * (c2[m][n][s][l] + c2[m][s][n][l] - c2[m][l][n][s]
                             - c2[n][m][s][l] - c2[n][s][m][l] + c2[n][l][m][s]) for l in R4) / 2
num_dRiem_cache = {}
check("delta Riem", [(dRiem(*k), deps(lambda e, k=k: bg.geom(pt, e)['Riem'][k]))
                     for k in [(0, 1, 0, 1), (1, 2, 0, 3), (2, 3, 1, 2), (3, 0, 2, 3), (0, 2, 1, 3)]])
# (A3) delta R_{mn} = 1/2 (nabla^r nabla_m h_{nr} + nabla^r nabla_n h_{mr} - box h_{mn} - nabla_m nabla_n h)
box_h = [[sum(ginv[a, b] * c2[a][b][m][n] for a in R4 for b in R4) for n in R4] for m in R4]
ddtr = [[sum(ginv[a, b] * c2[m][n][a][b] for a in R4 for b in R4) for n in R4] for m in R4]   # nabla_m nabla_n h
divgrad = [[sum(ginv[r, s] * c2[s][m][n][r] for r in R4 for s in R4) for n in R4] for m in R4]  # nabla^r nabla_m h_{nr}
dRic = mp.matrix(4, 4)
for m in R4:
    for n in R4:
        dRic[m, n] = (divgrad[m][n] + divgrad[n][m] - box_h[m][n] - ddtr[m][n]) / 2
num_dRic = mp.matrix(4, 4)
for m in R4:
    for n in range(m, 4):
        num_dRic[m, n] = num_dRic[n, m] = deps(lambda e: bg.geom(pt, e)['Ric'][m, n])
check("delta Ric (form with nabla^r nabla_m)", [(dRic[m, n], num_dRic[m, n]) for m in R4 for n in R4])
# (A4) commuted form: nabla^r nabla_m h_{nr} = nabla_m nabla^r h_{nr} + R_{sm} h^s_n - R_{m r n s} h^{rs}
graddiv = [[sum(ginv[r, s] * c2[m][s][n][r] for r in R4 for s in R4) for n in R4] for m in R4]   # nabla_m nabla^r h_{nr}
hmix = ginv * h                                  # h^a_b
Rh = [[sum(Ric[s, m] * hmix[s, n] for s in R4) for n in R4] for m in R4]          # R_{sm} h^s_n
Riem_h = [[sum(Rdn[(m, r, n, s)] * hup[r, s] for r in R4 for s in R4) for n in R4] for m in R4]  # R_{mrns} h^{rs}
check("commutation of nabla^r and nabla_m on h", [(divgrad[m][n], graddiv[m][n] + Rh[m][n] - Riem_h[m][n])
                                                  for m in R4 for n in R4])
# (A5) Lorenz-gauge form: delta R_{mn} = -1/2 [box h_{mn} + 2 R_{mrns} h^{rs} - R_{sm} h^s_n - R_{sn} h^s_m]
#                                        + 1/2 (nabla_m V_n + nabla_n V_m),  V_n = nabla^r hbar_{rn}
gradV = [[graddiv[m][n] - ddtr[m][n] / 2 for n in R4] for m in R4]      # nabla_m V_n
check("delta Ric (Lichnerowicz form + gauge term)",
      [(dRic[m, n], -(box_h[m][n] + 2 * Riem_h[m][n] - Rh[m][n] - Rh[n][m]) / 2 + (gradV[m][n] + gradV[n][m]) / 2)
       for m in R4 for n in R4])
# (A6) delta R = - R^{mn} h_{mn} + nabla^m nabla^n h_{mn} - box h
Ricup = up(Ric)
ddiv = sum(ginv[m, a] * ginv[n, b] * c2[a][b][m][n] for m in R4 for n in R4 for a in R4 for b in R4)
boxtr = sum(ginv[m, n] * ddtr[m][n] for m in R4 for n in R4)
dRs = -sum(Ricup[m, n] * h[m, n] for m in R4 for n in R4) + ddiv - boxtr
check("delta R (Ricci scalar)", [(dRs, deps(lambda e: bg.geom(pt, e)['Rs']))])


# (A7) delta G_{mn} = delta R_{mn} - 1/2 g_{mn} delta R - 1/2 h_{mn} R
def einstein(Bq):
    return Bq['Ric'] - Bq['g'] * Bq['Rs'] / 2
dG = dRic - g * dRs / 2 - h * Rs / 2
check("delta G (Einstein tensor)", [(dG[m, n], deps(lambda e: einstein(bg.geom(pt, e))[m, n]))
                                    for m, n in [(0, 0), (0, 2), (1, 1), (1, 3), (2, 3), (3, 3)]])

print("B. gauge transformations")
xi = [sp.sin(x) * y / 3 + t / 5, z * t / 4 + sp.cos(y) / 6, x**2 / 5 - z / 7, sp.sin(t * z) / 3 + x * y / 9]   # xi^a
hxi = sp.zeros(4, 4)
for a in R4:
    for b in R4:
        hxi[a, b] = sum(xi[c] * sp.diff(g0[a, b], X[c]) + g0[c, b] * sp.diff(xi[c], X[a])
                        + g0[a, c] * sp.diff(xi[c], X[b]) for c in R4)
bgx = Background(X, g0, hxi)
num = mp.matrix(4, 4)
f_xi = sp.lambdify(X, xi, 'mpmath'); f_dxi = sp.lambdify(X, [[sp.diff(c, v) for c in xi] for v in X], 'mpmath')
xin = f_xi(*pt); dxin = f_dxi(*pt)          # dxin[a][c] = d_a xi^c


def ric_at(q):
    return bg.geom(q)['Ric']


def pd(F, mu):   # partial derivative of the real function F(point) w.r.t. coordinate mu
    def f(s):
        q = list(pt); q[mu] = s
        return F(q)
    return mp.diff(f, pt[mu])


pairs = []
for m, n in [(0, 0), (0, 1), (1, 2), (2, 2), (0, 3), (3, 3)]:
    lhs = deps(lambda e: bgx.geom(pt, e)['Ric'][m, n])
    lie = sum(xin[c] * pd(lambda q: ric_at(q)[m, n], c) + Ric[c, n] * dxin[m][c] + Ric[m, c] * dxin[n][c] for c in R4)
    pairs.append((lhs, lie))
check("delta Ric [h = Lie_xi g] = Lie_xi Ric", pairs)
# (B2) h = Lie_xi g = nabla_a xi_b + nabla_b xi_a
hx = mp.matrix(bgx.f_h(*pt))
xidn = [sum(g[a, b] * xin[b] for b in R4) for a in R4]
f_dg0 = bg.f_dg(*(list(pt) + [0]))
nab_xi = [[sum(g[b, c] * (dxin[a][c] + sum(Chr[c][a][d] * xin[d] for d in R4)) for c in R4) for b in R4] for a in R4]
check("Lie_xi g = nabla_a xi_b + nabla_b xi_a", [(hx[a, b], nab_xi[a][b] + nab_xi[b][a]) for a in R4 for b in R4])

print("C. second-order perturbation of the Ricci tensor")
# R^(2)_{mn}[h] := 1/2 d^2/d eps^2 Ric_{mn}[g + eps h]
#  = 1/2 [ 1/2 nabla_m h^{ab} nabla_n h_{ab} + h^{ab} (nabla_n nabla_m h_{ab} + nabla_b nabla_a h_{mn}
#           - nabla_b nabla_n h_{am} - nabla_b nabla_m h_{an})
#         + nabla^b h^a_n (nabla_b h_{am} - nabla_a h_{bm})
#         - nabla_b (h^{ab} - 1/2 h g^{ab}) (nabla_n h_{am} + nabla_m h_{an} - nabla_a h_{mn}) ]
c1up = [[[sum(ginv[b, e] * ginv[c, f] * c1[a][e][f] for e in R4 for f in R4) for c in R4] for b in R4] for a in R4]  # nabla_a h^{bc}
dtr = [sum(ginv[b, c] * c1[a][b][c] for b in R4 for c in R4) for a in R4]        # nabla_a h
divhbar_up = [sum(c1up[b][a][b] for b in R4) - sum(ginv[a, b] * dtr[b] for b in R4) / 2 for a in R4]  # nabla_b hbar^{ab}
R2 = mp.matrix(4, 4)
for m in R4:
    for n in R4:
        T1 = sum(c1up[m][a][b] * c1[n][a][b] for a in R4 for b in R4) / 2
        T2 = sum(hup[a, b] * (c2[n][m][a][b] + c2[b][a][m][n] - c2[b][n][a][m] - c2[b][m][a][n]) for a in R4 for b in R4)
        T3 = sum(ginv[b, e] * ginv[a, f] * c1[e][f][n] * (c1[b][a][m] - c1[a][b][m]) for a in R4 for b in R4 for e in R4 for f in R4)
        T4 = -sum(divhbar_up[a] * (c1[n][a][m] + c1[m][a][n] - c1[a][m][n]) for a in R4)
        R2[m, n] = (T1 + T2 + T3 + T4) / 2
check("R^(2)[h] = 1/2 d^2 Ric / d eps^2",
      [(R2[m, n], deps(lambda e: bg.geom(pt, e)['Ric'][m, n], 2) / 2) for m, n in [(0, 0), (0, 1), (1, 2), (2, 2), (1, 3), (3, 3)]],
      scale=mp.mpf(10)**6)

# compact form: R^(2)_{mn} = - nabla_r (h^r_l C^l_{mn}) + nabla_n (h^r_l C^l_{rm}) + C^r_{rl} C^l_{mn} - C^r_{nl} C^l_{rm},
# with C^l_{mn} = delta Gamma^l_{mn}[h]
nabC = [[[[sum(ginv[l, r_] * (c2[e][m][n][r_] + c2[e][n][m][r_] - c2[e][r_][m][n]) for r_ in R4) / 2
           for n in R4] for m in R4] for l in R4] for e in R4]          # nabla_e C^l_{mn}
nab_hmix = [[[sum(ginv[a, f] * c1[e][f][b] for f in R4) for b in R4] for a in R4] for e in R4]   # nabla_e h^a_b
pairs = []
for m in R4:
    for n in R4:
        v = -sum(nab_hmix[r_][r_][l] * dGam[l][m][n] + hmix[r_, l] * nabC[r_][l][m][n] for r_ in R4 for l in R4) \
            + sum(nab_hmix[n][r_][l] * dGam[l][r_][m] + hmix[r_, l] * nabC[n][l][r_][m] for r_ in R4 for l in R4) \
            + sum(dGam[r_][r_][l] * dGam[l][m][n] - dGam[r_][n][l] * dGam[l][r_][m] for r_ in R4 for l in R4)
        pairs.append((v, R2[m, n]))
check("compact form of R^(2)[h] in terms of C = delta Gamma", pairs)
# second-order perturbation of the connection for g + eps h: d^2 Gamma / d eps^2 = - 2 h^l_s C^s_{mn}
check("d^2 Gamma/d eps^2 = -2 h^l_s C^s_mn",
      [(-2 * sum(hmix[l, s] * dGam[s][m][n] for s in R4), deps(lambda e: bg.geom(pt, e)['Chr'][l][m][n], 2))
       for l, m, n in [(0, 1, 2), (1, 1, 3), (2, 0, 0), (3, 2, 1)]], scale=mp.mpf(10)**6)

# gauge transformation of V_n = nabla^r hbar_{rn}:  V[Lie_xi g]_n = box xi_n + R_{nm} xi^m
xi_dn_sym = [sum(g0[a, b] * xi[b] for b in R4) for a in R4]
f_x1 = sp.lambdify(X, xi_dn_sym, 'mpmath')
f_dx1 = sp.lambdify(X, [[sp.diff(c_, v) for c_ in xi_dn_sym] for v in X], 'mpmath')
f_ddx1 = sp.lambdify(X, [[[sp.diff(c_, v, w_) for c_ in xi_dn_sym] for w_ in X] for v in X], 'mpmath')
x1 = f_x1(*pt); dx1 = f_dx1(*pt); ddx1 = f_ddx1(*pt)
dChr = B['dChr']
n1 = [[dx1[a][b] - sum(Chr[d][a][b] * x1[d] for d in R4) for b in R4] for a in R4]          # nabla_a xi_b
pn1 = [[[ddx1[a][b][c_] - sum(dChr[a][d][b][c_] * x1[d] + Chr[d][b][c_] * dx1[a][d] for d in R4) for c_ in R4] for b in R4] for a in R4]
n2 = [[[pn1[a][b][c_] - sum(Chr[d][a][b] * n1[d][c_] + Chr[d][a][c_] * n1[b][d] for d in R4) for c_ in R4] for b in R4] for a in R4]
box_xi = [sum(ginv[a, b] * n2[a][b][c_] for a in R4 for b in R4) for c_ in R4]
hX, cX1, _ = bgx.cov(pt, B)
VX = [sum(ginv[r_, s] * cX1[s][r_][n] for r_ in R4 for s in R4) - sum(ginv[a, b] * cX1[n][a][b] for a in R4 for b in R4) / 2 for n in R4]
check("V[Lie_xi g]_n = box xi_n + R_nm xi^m", [(VX[n], box_xi[n] + sum(Ric[n, m] * xin[m] for m in R4)) for n in R4])

# ===================================================================== Schwarzschild background
print("D. Schwarzschild background")
ts, r, th, ph = sp.symbols('t r theta phi', real=True)
XS = [ts, r, th, ph]
M = sp.Rational(13, 10)
f = 1 - 2 * M / r
gS = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
h1s = sym_matrix([sp.sin(r) / 3 + ts * sp.cos(th) / 7, r * ts / 9, sp.cos(th) * r / 5, sp.sin(ph + r) / 4, r**2 / 11 + sp.sin(ts) / 5,
                  sp.sin(th) * ts / 6, r * sp.cos(ph) / 8, r**2 * sp.sin(ts * th) / 5, r * sp.sin(th) * sp.cos(ph) / 3,
                  r**2 * sp.sin(th)**2 * sp.cos(ts + r) / 4])
h2s = sym_matrix([sp.cos(r * ts) / 5, sp.sin(th) / 6 + r / 13, r * sp.sin(ph) / 7, ts * sp.sin(th) / 9, sp.cos(th + ts) / 4,
                  r * sp.cos(ts) / 5, sp.sin(r) * sp.sin(ph) / 6, r**2 * sp.cos(r) / 7, r * sp.cos(th + ph) / 5,
                  r**2 * sp.sin(th)**2 * sp.sin(ts) / 3])
ptS = [mp.mpf('0.2'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4')]
bgS1 = Background(XS, gS, h1s)
bgS2 = Background(XS, gS, h2s)


def lin_objects(bgq, q):
    """background quantities, h, nabla h, and delta G_{ab} at the point q (Ricci-flat background)"""
    Bq = bgq.geom(q)
    gq, gi, Rm = Bq['g'], Bq['ginv'], Bq['Riem']
    hq, d1, d2 = bgq.cov(q, Bq)
    box = [[sum(gi[a, b] * d2[a][b][m][n] for a in R4 for b in R4) for n in R4] for m in R4]
    ddt = [[sum(gi[a, b] * d2[m][n][a][b] for a in R4 for b in R4) for n in R4] for m in R4]
    dvg = [[sum(gi[r_, s] * d2[s][m][n][r_] for r_ in R4 for s in R4) for n in R4] for m in R4]
    dR = mp.matrix(4, 4)
    for m in R4:
        for n in R4:
            dR[m, n] = (dvg[m][n] + dvg[n][m] - box[m][n] - ddt[m][n]) / 2
    dRs_ = sum(gi[m, n] * dR[m, n] for m in R4 for n in R4)     # background Ricci-flat
    dG_ = dR - gq * dRs_ / 2
    return dict(B=Bq, h=hq, c1=d1, c2=d2, dG=dG_, box=box, ddt=ddt, dvg=dvg)


L1 = lin_objects(bgS1, ptS)
assert max(abs(L1['B']['Ric'][a, b]) for a in R4 for b in R4) < TOL, "Schwarzschild is Ricci-flat"
gq, gi = L1['B']['g'], L1['B']['ginv']
# (D1) delta G_{mn} = -1/2 [ box hbar_{mn} + 2 R_{mrns} hbar^{rs} ] + 1/2 (nabla_m V_n + nabla_n V_m) - 1/2 g_{mn} nabla^r V_r
hq = L1['h']; trh = sum(gi[a, b] * hq[a, b] for a in R4 for b in R4)
hbar = hq - gq * trh / 2
hbarup = gi * hbar * gi
Rd = {k: sum(gq[k[0], f_] * L1['B']['Riem'][(f_, k[1], k[2], k[3])] for f_ in R4) for k in I4}
boxtrh = sum(gi[m, n] * L1['ddt'][m][n] for m in R4 for n in R4)
c2 = L1['c2']
gdv = [[sum(gi[r_, s] * c2[m][s][n][r_] for r_ in R4 for s in R4) for n in R4] for m in R4]
gV = [[gdv[m][n] - L1['ddt'][m][n] / 2 for n in R4] for m in R4]
divV = sum(gi[m, n] * gV[m][n] for m in R4 for n in R4)
pairs = []
for m in R4:
    for n in R4:
        box_hbar = L1['box'][m][n] - gq[m, n] * boxtrh / 2
        Rhb = sum(Rd[(m, r_, n, s)] * hbarup[r_, s] for r_ in R4 for s in R4)
        pairs.append((L1['dG'][m, n], -(box_hbar + 2 * Rhb) / 2 + (gV[m][n] + gV[n][m]) / 2 - gq[m, n] * divV / 2))
check("delta G = -1/2 (box hbar + 2 Riem hbar) + nabla_(m V_n) - 1/2 g div V", pairs)
num = [(L1['dG'][m, n], deps(lambda e: einstein(bgS1.geom(ptS, e))[m, n])) for m, n in [(0, 0), (0, 1), (1, 1), (2, 3), (1, 3)]]
check("delta G vs d/d eps of the Einstein tensor", num)


# (D2) linearized Bianchi identity  nabla^m delta G_{mn} = 0
def sqrtg(q):
    return mp.sqrt(-mp.det(mp.matrix(bgS1.f_g(*(list(q) + [0])))))


def pdS(F, mu, q0=ptS):
    def fq(s):
        q = list(q0); q[mu] = s
        return F(q)
    return mp.diff(fq, q0[mu])


def dG_mixed(bgq, q, m, n):   # sqrt(-g) delta G^m_n
    Lq = lin_objects(bgq, q)
    return sqrtg(q) * sum(Lq['B']['ginv'][m, a] * Lq['dG'][a, n] for a in R4)


ChS = L1['B']['Chr']
dGmix = gi * L1['dG']
pairs = []
for n in R4:
    div = sum(pdS(lambda q, m=m: dG_mixed(bgS1, q, m, n), m) for m in R4) / sqrtg(ptS) \
        - sum(ChS[l][m][n] * dGmix[m, l] for l in R4 for m in R4)
    pairs.append((div, 0))
check("linearized Bianchi identity: nabla^m delta G_{mn}[h] = 0 (any h)", pairs)

print("E. symplectic current on the Schwarzschild background")
# theta^m[h] = (1/16 pi) (nabla_n h^{mn} - nabla^m h)
# w^m[h1,h2] = (1/16 pi) P^{mabcde} (h2_{ab} nabla_c h1_{de} - h1_{ab} nabla_c h2_{de})
# P^{abcdef} = g^{ae}g^{fb}g^{cd} - 1/2 g^{ad}g^{be}g^{fc} - 1/2 g^{ab}g^{cd}g^{ef} - 1/2 g^{bc}g^{ae}g^{fd} + 1/2 g^{bc}g^{ad}g^{ef}
I6 = list(itertools.product(R4, repeat=5))


def wvec(q):
    Bq = bgS1.geom(q)
    gi_ = Bq['ginv']
    ha, a1, _ = bgS1.cov(q, Bq)
    hb, b1, _ = bgS2.cov(q, Bq)
    w = []
    for a in R4:
        tot = 0
        for b, c, d, e, f_ in I6:
            P = gi_[a, e] * gi_[f_, b] * gi_[c, d] - gi_[a, d] * gi_[b, e] * gi_[f_, c] / 2 - gi_[a, b] * gi_[c, d] * gi_[e, f_] / 2 \
                - gi_[b, c] * gi_[a, e] * gi_[f_, d] / 2 + gi_[b, c] * gi_[a, d] * gi_[e, f_] / 2
            if P != 0:
                tot += P * (hb[b, c] * a1[d][e][f_] - ha[b, c] * b1[d][e][f_])
        w.append(tot / (16 * mp.pi))
    return w


divw = sum(pdS(lambda q, a=a: sqrtg(q) * wvec(q)[a], a) for a in R4) / sqrtg(ptS)
L2 = lin_objects(bgS2, ptS)
h1up = gi * L1['h'] * gi; h2up = gi * L2['h'] * gi
s12 = sum(h1up[a, b] * L2['dG'][a, b] for a in R4 for b in R4)
s21 = sum(h2up[a, b] * L1['dG'][a, b] for a in R4 for b in R4)
ratio = divw / (s21 - s12) * 16 * mp.pi
assert abs(ratio - 1) < TOL * 10**6, ratio
print("   nabla_m w^m[h1,h2] = (1/16 pi) (h2^{ab} dG_ab[h1] - h1^{ab} dG_ab[h2])                    ratio - 1 = %s"
      % mp.nstr(ratio - 1, 3))


# w^a[h1,h2] = (1/sqrt(-g)) { d/d eps [ sqrt(-g_eps) theta^a(g + eps h1; h2) ] - (1 <-> 2) }
# with theta^a(g; h) = (1/16 pi) (nabla_b h^{ab} - nabla^a h)   [Vol. 1, Eq. (17.x)]
def theta_dens(bg_bkg, bg_h, a, e):
    Bq = bg_bkg.geom(ptS, e)
    gi_ = Bq['ginv']
    _, d1, _ = bg_h.cov(ptS, Bq)
    val = sum(gi_[a, c] * gi_[b, d] * d1[b][c][d] - gi_[a, b] * gi_[c, d] * d1[b][c][d] for b in R4 for c in R4 for d in R4)
    return mp.sqrt(-mp.det(Bq['g'])) * val / (16 * mp.pi)


w0 = wvec(ptS)
pairs = []
for a in R4:
    v = (deps(lambda e: theta_dens(bgS1, bgS2, a, e)) - deps(lambda e: theta_dens(bgS2, bgS1, a, e))) / sqrtg(ptS)
    pairs.append((w0[a], v))
check("w^a = delta_1 theta^a[h2] - delta_2 theta^a[h1] (densitized)", pairs)
print("ALL CHECKS PASSED")
