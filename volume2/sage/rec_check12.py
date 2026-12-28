#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rec_check12.py -- Volume 2, Chapter 10 (rec), Sec. 10.7.4 (s:rec:charges): superpotential of a Killing vector,
                  charges (mass and angular momentum) of the perturbations of the Kerr spacetime.

Kerr metric in Boyer-Lindquist coordinates (t, r, theta, phi) with numerical parameters (a = 3/5, m = 1; a = 0 for the
Schwarzschild checks); the tensor expressions are built symbolically (sympy) and evaluated with 40 digits (mpmath).
  1  identity nabla_alpha U^{mu alpha} = delta G^{mu nu} K_nu (e:rec:superpotential) for an ARBITRARY symmetric tensor h
     (not a solution), K = d/dt and d/dphi on Kerr, and a rotation that is not d/dphi on Schwarzschild;
  2  Komar form (e:rec:U_Komar) of the superpotential, and Lambda = derivative of sqrt(-g) nabla^mu K^alpha along the
     Kerr family;
  3  Komar integrals of the Kerr metric; charges of dg/dm and dg/da (e:rec:charges_Kerr); fluxes of the vector Z;
  4  the representative h_M = (2r/rho^2) l l of the mass perturbation: Z = (2/rho^2) l, charges; the perturbation h_J
     of Property p:rec:h_J from its tetrad components; exact components of dg/da;
  5  a static axisymmetric Hertz potential on Kerr, psi = Delta^2 sin^2(theta): the perturbation Re(S_0^dagger psi) is a
     vacuum solution and its charges vanish (Property p:rec:charges_zero);
  6  flat spacetime, particle at rest (Sec. 10.7.3): energy and mass dipole of h^L inside and outside the particle;
  7  large-r behaviour of U^{tr} sqrt(-g) for dg/da;
  8  Schwarzschild: explicit form of U^{tr} for d/dphi; the charges of axisymmetric multipoles (all coefficients) vanish
     except for l = 0 (d/dt) and for the odd multipole l = 1 (d/dphi).
Negative controls are marked as such.

Usage: python3 rec_check12.py        (about 5 minutes)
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
X = (t, r, th, ph)
A_, M_ = sp.symbols('a m', positive=True)


def kerr(a, m):
    rho2 = r**2 + a**2 * sp.cos(th)**2
    Dl = r**2 - 2 * m * r + a**2
    g = sp.zeros(4, 4)
    g[0, 0] = -(1 - 2 * m * r / rho2)
    g[0, 3] = g[3, 0] = -2 * m * a * r * sp.sin(th)**2 / rho2
    g[1, 1] = rho2 / Dl
    g[2, 2] = rho2
    g[3, 3] = (r**2 + a**2 + 2 * m * a**2 * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
    return g


class Bg:
    """background metric g (coordinates X), sq = sqrt(-g)"""

    def __init__(self, g, sq):
        self.g, self.gi, self.sq = g, g.inv(), sq
        gi = self.gi
        self.Gam = [[[sum(gi[i, l] * (sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in range(4)) / 2
                      for k in range(4)] for j in range(4)] for i in range(4)]

    def trace(self, h):
        return sum(self.gi[i, j] * h[i, j] for i in range(4) for j in range(4))

    def nab_low2(self, h):
        G = self.Gam
        return [[[sp.diff(h[a, b], X[c]) - sum(G[e][c][a] * h[e, b] + G[e][c][b] * h[a, e] for e in range(4)) for c in range(4)]
                 for b in range(4)] for a in range(4)]

    def nab_up2(self, H):
        G = self.Gam
        return [[[sp.diff(H[a, b], X[c]) + sum(G[a][c][e] * H[e, b] + G[b][c][e] * H[a, e] for e in range(4)) for c in range(4)]
                 for b in range(4)] for a in range(4)]

    def nabK(self, K):
        """DK[a][c] = nabla_c K^a"""
        G = self.Gam
        return [[sp.diff(K[a], X[c]) + sum(G[a][c][e] * K[e] for e in range(4)) for c in range(4)] for a in range(4)]

    def superpot(self, h, K):
        """(e:rec:def_U): U^{mu al} = (1/2)[K_nu nabla^mu hb^{nu al} - K_nu nabla^al hb^{nu mu} + K^al nabla_b hb^{mu b}
                                             - K^mu nabla_b hb^{al b} + hb^{al b} nabla_b K^mu - hb^{mu b} nabla_b K^al]"""
        g, gi = self.g, self.gi
        Hb = gi * (h - g * self.trace(h) / 2) * gi
        D = self.nab_up2(Hb)
        Kl = [sum(g[i, j] * K[j] for j in range(4)) for i in range(4)]
        DK = self.nabK(K)
        divH = [sum(D[a][b][b] for b in range(4)) for a in range(4)]
        Dup = lambda a, b, mu: sum(gi[mu, c] * D[a][b][c] for c in range(4))
        U = sp.zeros(4, 4)
        for mu in range(4):
            for al in range(mu + 1, 4):
                e = sum(Kl[n] * (Dup(n, al, mu) - Dup(n, mu, al)) for n in range(4)) + K[al] * divH[mu] - K[mu] * divH[al] \
                    + sum(Hb[al, b] * DK[mu][b] - Hb[mu, b] * DK[al][b] for b in range(4))
                U[mu, al] = e / 2
                U[al, mu] = -e / 2
        return U

    def komar_form(self, h, K):
        """(e:rec:U_Komar): Lambda^{mu al} and Z^mu, with indices raised"""
        g, gi = self.g, self.gi
        Hu = gi * h * gi
        tr = self.trace(h)
        D = self.nab_up2(Hu)
        Kl = [sum(g[i, j] * K[j] for j in range(4)) for i in range(4)]
        DK = self.nabK(K)
        DKup = [[sum(gi[mu, c] * DK[a][c] for c in range(4)) for a in range(4)] for mu in range(4)]     # nabla^mu K^a
        Dup = lambda a, b, mu: sum(gi[mu, c] * D[a][b][c] for c in range(4))
        Z = [sum(D[mu][b][b] for b in range(4)) - sum(gi[mu, c] * sp.diff(tr, X[c]) for c in range(4)) for mu in range(4)]
        Lam = sp.zeros(4, 4)
        for mu in range(4):
            for al in range(4):
                Lam[mu, al] = tr * DKup[mu][al] / 2 + sum(Hu[s_, al] * DK[mu][s_] - Hu[s_, mu] * DK[al][s_] for s_ in range(4)) / 2 \
                    + sum(Kl[b] * (Dup(al, b, mu) - Dup(mu, b, al)) for b in range(4)) / 2
        return Lam, Z, DKup

    def div_antisym(self, U):
        return [sum(sp.diff(self.sq * U[mu, al], X[al]) for al in range(4)) / self.sq for mu in range(4)]

    def dG_up(self, h):
        """linearized Einstein tensor on a Ricci-flat background, from (e:lin:delta_Ricci), upper indices"""
        g, gi, G = self.g, self.gi, self.Gam
        D1 = self.nab_low2(h)

        def D2(a, b, c, d):
            return sp.diff(D1[a][b][c], X[d]) - sum(G[e][d][a] * D1[e][b][c] + G[e][d][b] * D1[a][e][c] + G[e][d][c] * D1[a][b][e] for e in range(4))
        tr = self.trace(h)
        dtr = [sp.diff(tr, x) for x in X]
        dR = sp.zeros(4, 4)
        for al in range(4):
            for be in range(al, 4):
                e = sum(gi[mu, nu] * (D2(be, mu, al, nu) + D2(al, mu, be, nu) - D2(al, be, mu, nu)) for mu in range(4) for nu in range(4)) \
                    - (sp.diff(dtr[be], X[al]) - sum(G[s_][al][be] * dtr[s_] for s_ in range(4)))
                dR[al, be] = dR[be, al] = e / 2
        sc = sum(gi[i, j] * dR[i, j] for i in range(4) for j in range(4))
        return gi * (dR - g * sc / 2) * gi


def lam(exprs):
    return sp.lambdify(X, exprs, 'mpmath', cse=True)


def sphere(expr, rv, tv=0):
    """integral over the sphere (t, r) = const of an axisymmetric expression (theta, phi measure d theta d phi)"""
    f = lam(expr)
    return 2 * mp.pi * mp.quad(lambda x: f(tv, rv, x, 0), [0, mp.pi / 4, mp.pi / 2, 3 * mp.pi / 4, mp.pi])


av, mv = sp.Rational(3, 5), sp.Integer(1)
sub = {A_: av, M_: mv}
gs = kerr(A_, M_)
g = gs.subs(sub)
rho2 = r**2 + av**2 * sp.cos(th)**2
Dl = r**2 - 2 * mv * r + av**2
B = Bg(g, rho2 * sp.sin(th))
Kt, Kp = [1, 0, 0, 0], [0, 0, 0, 1]
PTS = [(mp.mpf('0.3'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4')), (mp.mpf('-1.2'), mp.mpf('5.3'), mp.mpf('2.2'), mp.mpf('2.9'))]


def arbitrary_h():
    h = sp.zeros(4, 4)
    ent = {(0, 0): r * sp.cos(th) + t, (0, 3): sp.sin(th)**2 * r * sp.sin(ph), (1, 2): r + t**2, (2, 2): r**2 * sp.cos(ph + t), (1, 3): sp.sin(th)**2 * t}
    for (i, j), v in ent.items():
        h[i, j] = h[j, i] = v
    return h


# ---------------------------------------------------------------------------------------------------------------------
print('1  superpotential identity for an arbitrary symmetric tensor h')
h_arb = arbitrary_h()
dG = B.dG_up(h_arb)
for nm, K in (('d/dt', Kt), ('d/dphi', Kp)):
    U = B.superpot(h_arb, K)
    dv = B.div_antisym(U)
    Kl = [sum(g[i, j] * K[j] for j in range(4)) for i in range(4)]
    f = lam([dv[mu] - sum(dG[mu, nu] * Kl[nu] for nu in range(4)) for mu in range(4)] + list(dv))
    res, ref = 0, 0
    for pt in PTS:
        v = f(*pt)
        res = max(res, max(abs(x) for x in v[:4]))
        ref = max(ref, max(abs(x) for x in v[4:]))
    ok('1  Kerr, K = %s: nabla_al U^{mu al} = dG^{mu nu} K_nu  (residual %s, size %s)' % (nm, mp.nstr(res, 2), mp.nstr(ref, 2)), res < TOL and ref > mp.mpf('0.001'))
    if nm == 'd/dt':
        f2 = lam([dv[mu] + sum(dG[mu, nu] * Kl[nu] for nu in range(4)) for mu in range(4)])
        ok('1    with the opposite sign', max(abs(x) for x in f2(*PTS[0])) > mp.mpf('0.001'), neg=True)
# Schwarzschild, rotation about the x axis
g0 = kerr(sp.Integer(0), mv)
B0 = Bg(g0, r**2 * sp.sin(th))
Kx = [0, 0, -sp.sin(ph), -sp.cos(th) / sp.sin(th) * sp.cos(ph)]
LK = sp.Matrix(4, 4, lambda i, j: sum(Kx[k] * sp.diff(g0[i, j], X[k]) + g0[k, j] * sp.diff(Kx[k], X[i]) + g0[i, k] * sp.diff(Kx[k], X[j]) for k in range(4)))
ok('1  Schwarzschild: K_x = -sin(phi) d/dtheta - cot(theta) cos(phi) d/dphi is a Killing vector', LK.applyfunc(sp.simplify) == sp.zeros(4, 4))
dG0 = B0.dG_up(h_arb)
U0 = B0.superpot(h_arb, Kx)
dv0 = B0.div_antisym(U0)
Kl0 = [sum(g0[i, j] * Kx[j] for j in range(4)) for i in range(4)]
f = lam([dv0[mu] - sum(dG0[mu, nu] * Kl0[nu] for nu in range(4)) for mu in range(4)] + list(dv0))
res = max(max(abs(x) for x in f(*pt)[:4]) for pt in PTS)
ref = max(max(abs(x) for x in f(*pt)[4:]) for pt in PTS)
ok('1  Schwarzschild, K = K_x: same identity  (residual %s, size %s)' % (mp.nstr(res, 2), mp.nstr(ref, 2)), res < TOL and ref > mp.mpf('0.001'))
# a vector that is not Killing: the identity must fail
Kbad = [1, 0, 0, r]
Ub = B0.superpot(h_arb, Kbad)
dvb = B0.div_antisym(Ub)
Klb = [sum(g0[i, j] * Kbad[j] for j in range(4)) for i in range(4)]
fb = lam([dvb[mu] - sum(dG0[mu, nu] * Klb[nu] for nu in range(4)) for mu in range(4)])
ok('1    identity for the non-Killing vector d/dt + r d/dphi', max(abs(x) for x in fb(*PTS[0])) > mp.mpf('0.001'), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('2  Komar form of the superpotential')
for nm, K in (('d/dt', Kt), ('d/dphi', Kp)):
    U = B.superpot(h_arb, K)
    Lam, Z, DKup = B.komar_form(h_arb, K)
    E = [U[mu, al] - Lam[mu, al] - (K[al] * Z[mu] - K[mu] * Z[al]) / 2 for mu in range(4) for al in range(4)]
    sym = [Lam[mu, al] + Lam[al, mu] for mu in range(4) for al in range(mu, 4)]
    f = lam(E + list(U))
    v = f(*PTS[0])
    ok('2  Kerr, K = %s, arbitrary h: U = Lambda + (K^al Z^mu - K^mu Z^al)/2  (residual %s)' % (nm, mp.nstr(max(abs(x) for x in v[:16]), 2)),
       max(abs(x) for x in v[:16]) < TOL and max(abs(x) for x in v[16:]) > mp.mpf('0.001'))
# Lambda^{tr} sqrt(-g) = d/d(lambda) [sqrt(-g) nabla^t K^r] along the Kerr family, lambda = m, a
Bs_pts = (mp.mpf('0'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0'))
for lamb, nml in ((M_, 'm'), (A_, 'a')):
    hl = gs.diff(lamb).subs(sub)
    for nm, K in (('d/dt', Kt), ('d/dphi', Kp)):
        Lam, Z, DKup = B.komar_form(hl, K)
        # nabla^t K^r for the family, symbolic in (a, m): g^{t s} Gamma^r_{s b} K^b
        gsi = gs.inv()
        Gr = lambda s_, b: sum(gsi[1, l] * (sp.diff(gs[l, s_], X[b]) + sp.diff(gs[l, b], X[s_]) - sp.diff(gs[s_, b], X[l])) for l in range(4)) / 2
        nabtKr = sum(gsi[0, s_] * sum(Gr(s_, b) * K[b] for b in range(4)) for s_ in (0, 3))
        dens = ((r**2 + A_**2 * sp.cos(th)**2) * sp.sin(th) * nabtKr).diff(lamb).subs(sub)
        f = lam([Lam[0, 1] * B.sq - dens, dens])
        v = f(*Bs_pts)
        ok('2  Kerr family, lambda = %s, K = %s: sqrt(-g) Lambda^{tr} = d/d(lambda)[sqrt(-g) nabla^t K^r]  (residual %s, size %s)' % (nml, nm, mp.nstr(abs(v[0]), 2), mp.nstr(abs(v[1]), 2)),
           abs(v[0]) < TOL and abs(v[1]) > mp.mpf('0.0001'))

# ---------------------------------------------------------------------------------------------------------------------
print('3  Komar integrals and charges of the Kerr family')


def charge(h, K, rv, bg=B, tv=0):
    """Q_K[h; S_(t,r)] = -(1/8 pi) int U^{tr} sqrt(-g) dtheta dphi"""
    U = bg.superpot(h, K)
    return -sphere(U[0, 1] * bg.sq, rv, tv) / (8 * mp.pi)


DKt = B.nabK(Kt)
DKp = B.nabK(Kp)
nabt = lambda DK: sum(B.gi[0, c] * DK[1][c] for c in range(4))          # nabla^t K^r
rv = mp.mpf(3)
MK = -sphere(nabt(DKt) * B.sq, rv) / (4 * mp.pi)
JK = sphere(nabt(DKp) * B.sq, rv) / (8 * mp.pi)
ok('3  Komar mass and angular momentum of Kerr over the sphere r = 3: M = m, J = a m  (%s, %s)' % (mp.nstr(MK, 12), mp.nstr(JK, 12)),
   abs(MK - mv) < TOL and abs(JK - av * mv) < TOL)
hM = gs.diff(M_).subs(sub)
hA = gs.diff(A_).subs(sub)
vals = {}
for rv in (mp.mpf(3), mp.mpf(7)):
    vals[rv] = (charge(hM, Kt, rv), -charge(hM, Kp, rv), charge(hA, Kt, rv), -charge(hA, Kp, rv))
    ok('3  r = %s: Q_t[dg/dm] = 1, -Q_phi[dg/dm] = a, Q_t[dg/da] = 0, -Q_phi[dg/da] = m' % mp.nstr(rv, 2),
       abs(vals[rv][0] - 1) < TOL and abs(vals[rv][1] - av) < TOL and abs(vals[rv][2]) < TOL and abs(vals[rv][3] - mv) < TOL)
ok('3    -Q_phi[dg/dm] = 0', abs(vals[mp.mpf(3)][1]) > mp.mpf('0.1'), neg=True)
rv = mp.mpf(3)
for nml, hl, tgt in (('m', hM, mp.mpf(1) / 2), ('a', hA, mp.mpf(0))):
    Lam, Z, DKup = B.komar_form(hl, Kt)
    zf = sphere(Z[1] * B.sq, rv) / (16 * mp.pi)
    ok('3  flux of Z for dg/d%s (Boyer-Lindquist): (1/16 pi) int Z^r sqrt(-g) = %s  (%s)' % (nml, mp.nstr(tgt, 3), mp.nstr(zf, 12)), abs(zf - tgt) < TOL)

# ---------------------------------------------------------------------------------------------------------------------
print('4  the representative h_M of the mass perturbation')
lcov = [-1, rho2 / Dl, 0, av * sp.sin(th)**2]
lup = [(r**2 + av**2) / Dl, 1, 0, av / Dl]
ok('4  l_alpha = g_(alpha beta) l^beta for the Kinnersley vector', all(sp.simplify(sum(g[i, j] * lup[j] for j in range(4)) - lcov[i]) == 0 for i in range(4)))
hMr = sp.Matrix(4, 4, lambda i, j: 2 * r / rho2 * lcov[i] * lcov[j])
Lam, Z, DKup = B.komar_form(hMr, Kt)
f = lam([Z[mu] - 2 / rho2 * lup[mu] for mu in range(4)] + [B.trace(hMr)])
v = f(*PTS[0])
ok('4  h_M = (2r/rho^2) l l: traceless and Z^mu = (2/rho^2) l^mu  (residual %s)' % mp.nstr(max(abs(x) for x in v), 2), max(abs(x) for x in v) < TOL)
qM = (charge(hMr, Kt, mp.mpf(3)), -charge(hMr, Kp, mp.mpf(3)))
ok('4  Q_t[h_M] = 1, -Q_phi[h_M] = a  (%s, %s)' % (mp.nstr(qM[0], 12), mp.nstr(qM[1], 12)), abs(qM[0] - 1) < TOL and abs(qM[1] - av) < TOL)

# the perturbation h_J of Property p:rec:h_J, from its tetrad components (e:rec:h_J)
I = sp.I
zb_ = r + I * av * sp.cos(th)
mcov_ = [(-I * av * sp.sin(th)) / (sp.sqrt(2) * zb_), 0, rho2 / (sp.sqrt(2) * zb_), I * (r**2 + av**2) * sp.sin(th) / (sp.sqrt(2) * zb_)]
hkk = -2 * mv * av * r * (1 + sp.cos(th)**2) / rho2**2
hkmb = sp.sqrt(2) * I * mv * r * sp.sin(th) / (rho2 * zb_)
hJ = sp.Matrix(4, 4, lambda i, j: hkk * lcov[i] * lcov[j] - hkmb * (lcov[i] * mcov_[j] + mcov_[i] * lcov[j]) - sp.conjugate(hkmb) * (lcov[i] * sp.conjugate(mcov_[j]) + sp.conjugate(mcov_[i]) * lcov[j]))
dGJ = B.dG_up(hJ)
fJ = lam(list(dGJ) + list(hJ))
vJ = fJ(*PTS[0])
qJ = (charge(hJ, Kt, mp.mpf(3)), -charge(hJ, Kp, mp.mpf(3)))
ok('4  h_J (e:rec:h_J) is a vacuum solution (max |dG| = %s, max |h| = %s) and Q_t[h_J] = 0, -Q_phi[h_J] = m  (%s, %s)' % (mp.nstr(max(abs(x) for x in vJ[:16]), 2), mp.nstr(max(abs(x) for x in vJ[16:]), 3), mp.nstr(abs(qJ[0]), 2), mp.nstr(mp.re(qJ[1]), 12)),
   max(abs(x) for x in vJ[:16]) < TOL and max(abs(x) for x in vJ[16:]) > mp.mpf('0.01') and abs(qJ[0]) < TOL and abs(qJ[1] - mv) < TOL)
# exact components of dg/da quoted in the proof of Property p:rec:charges_Kerr
rs, Ds = r**2 + A_**2 * sp.cos(th)**2, r**2 - 2 * M_ * r + A_**2
hAs = gs.diff(A_)
ok('4  components of dg/da at fixed Boyer-Lindquist coordinates (exact)',
   sp.simplify(hAs[0, 0] + 4 * M_ * A_ * r * sp.cos(th)**2 / rs**2) == 0
   and sp.simplify(hAs[0, 3] + 2 * M_ * r * sp.sin(th)**2 * (r**2 - A_**2 * sp.cos(th)**2) / rs**2) == 0
   and sp.simplify(hAs[1, 1] + 2 * A_ * (r**2 * sp.sin(th)**2 + 2 * M_ * r * sp.cos(th)**2) / Ds**2) == 0
   and sp.simplify(hAs[2, 2] - 2 * A_ * sp.cos(th)**2) == 0
   and sp.simplify(hAs[3, 3] - 2 * A_ * sp.sin(th)**2 - 4 * M_ * A_ * r**3 * sp.sin(th)**4 / rs**2) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('5  a static axisymmetric Hertz potential on Kerr: psi = Delta^2 sin^2(theta)')
I = sp.I
ze, zb = r - I * av * sp.cos(th), r + I * av * sp.cos(th)
Dp = lambda fn: sp.diff(fn, r)
Lp = lambda n, fn: sp.diff(fn, th) + n * sp.cos(th) / sp.sin(th) * fn
mcov = [(-I * av * sp.sin(th)) / (sp.sqrt(2) * zb), 0, rho2 / (sp.sqrt(2) * zb), I * (r**2 + av**2) * sp.sin(th) / (sp.sqrt(2) * zb)]
mup = [I * av * sp.sin(th) / (sp.sqrt(2) * zb), 0, 1 / (sp.sqrt(2) * zb), I / (sp.sin(th) * sp.sqrt(2) * zb)]
ok('5  m_alpha = g_(alpha beta) m^beta for the Kinnersley vector m', all(sp.simplify(sum(g[i, j] * mup[j] for j in range(4)) - mcov[i]) == 0 for i in range(4)))


def hertz(psi):
    """real part of S_0^dagger psi, from (e:rec:IRG_Kerr), static axisymmetric psi"""
    pt_ = psi / ze**3
    tkk = -Lp(1, ze**4 * Lp(2, pt_)) / (4 * ze * zb**2)
    tmm = -Dp(ze**4 * Dp(pt_)) / (2 * ze)
    tkm = -zb / (4 * sp.sqrt(2) * ze) * (Dp(ze**4 / zb**2 * Lp(2, pt_)) + Lp(2, ze**4 / zb**2 * Dp(pt_)))
    Tc = sp.Matrix(4, 4, lambda i, j: tkk * lcov[i] * lcov[j] + tmm * mcov[i] * mcov[j] - tkm * (lcov[i] * mcov[j] + mcov[i] * lcov[j]))
    return Tc.applyfunc(lambda e: (e + sp.conjugate(e)) / 2)


psi = Dl**2 * sp.sin(th)**2
ok('5  psi = Delta^2 sin^2(theta) obeys the static axisymmetric Teukolsky equation of spin -2: Delta^2 (R\'/Delta)\' = 4R, (sin^2)-harmonic',
   sp.simplify(Dl**2 * sp.diff(sp.diff(Dl**2, r) / Dl, r) - 4 * Dl**2) == 0)
hH = hertz(psi)
dGH = B.dG_up(hH)
f = lam(list(dGH) + list(hH))
v = f(*PTS[0])
ok('5  Re(S_0^dagger psi) is a solution of the linearized vacuum Einstein equation on Kerr  (max |dG| = %s, max |h| = %s)' % (mp.nstr(max(abs(x) for x in v[:16]), 2), mp.nstr(max(abs(x) for x in v[16:]), 3)),
   max(abs(x) for x in v[:16]) < TOL and max(abs(x) for x in v[16:]) > 1)
qH = (charge(hH, Kt, mp.mpf(3)), charge(hH, Kp, mp.mpf(3)))
ok('5  its charges vanish on the sphere r = 3: Q_t = %s, Q_phi = %s' % (mp.nstr(abs(qH[0]), 2), mp.nstr(abs(qH[1]), 2)), abs(qH[0]) < TOL and abs(qH[1]) < TOL)
Uc = B.superpot(hH, Kp)
fU = lam(Uc[0, 1] * B.sq)
ok('5    (non-vacuity) the integrand U^{tr} sqrt(-g) of Q_phi is not identically zero  (%s at theta = 1.1)' % mp.nstr(abs(fU(0, 3, mp.mpf('1.1'), 0)), 3),
   abs(fU(0, 3, mp.mpf('1.1'), 0)) > mp.mpf('0.001'), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('6  flat spacetime: particle of mass 1 at rest at r0 = 13/10 on the axis (Sec. 10.7.3)')
gf = kerr(sp.Integer(0), sp.Integer(0))
Bf = Bg(gf, r**2 * sp.sin(th))
r0 = sp.Rational(13, 10)
Rr = sp.sqrt(r**2 + r0**2 - 2 * r * r0 * sp.cos(th))
dtc = [1, 0, 0, 0]
hL = sp.Matrix(4, 4, lambda i, j: 2 / Rr * (gf[i, j] + 2 * dtc[i] * dtc[j]))
Kb = [r * sp.cos(th), t * sp.cos(th), -t * sp.sin(th) / r, 0]            # boost t d/dz + z d/dt
LKb = sp.Matrix(4, 4, lambda i, j: sum(Kb[k] * sp.diff(gf[i, j], X[k]) + gf[k, j] * sp.diff(Kb[k], X[i]) + gf[i, k] * sp.diff(Kb[k], X[j]) for k in range(4)))
ok('6  the boost t d/dz + z d/dt is a Killing vector of the Minkowski metric in spherical coordinates', LKb.applyfunc(sp.simplify) == sp.zeros(4, 4))
qi, qo = charge(hL, Kt, mp.mpf('0.6'), Bf), charge(hL, Kt, mp.mpf('2.5'), Bf)
ok('6  Q_t[h^L; S_r] = 0 for r < r0 and = 1 for r > r0  (%s, %s)' % (mp.nstr(qi, 3), mp.nstr(qo, 15)), abs(qi) < TOL and abs(qo - 1) < TOL)
bi, bo = charge(hL, Kb, mp.mpf('0.6'), Bf, tv=mp.mpf('0.7')), charge(hL, Kb, mp.mpf('2.5'), Bf, tv=mp.mpf('0.7'))
ok('6  charge of the boost (mass dipole): 0 for r < r0 and r0 for r > r0, at t = 0.7  (%s, %s)' % (mp.nstr(bi, 3), mp.nstr(bo, 15)), abs(bi) < TOL and abs(bo - r0) < TOL)

# ---------------------------------------------------------------------------------------------------------------------
print('7  large-r behaviour for dg/da')
Ua = B.superpot(hA, Kt)
fa = lam(Ua[0, 1] * B.sq)
v1, v2 = abs(fa(0, mp.mpf(10)**4, mp.mpf('0.8'), 0)), abs(fa(0, mp.mpf(10)**5, mp.mpf('0.8'), 0))
ok('7  U^{tr} sqrt(-g) for dg/da and K = d/dt is O(1/r): values %s, %s at r = 1e4, 1e5 (theta = 0.8)' % (mp.nstr(v1, 3), mp.nstr(v2, 3)),
   v1 < mp.mpf('0.001') and abs(v1 / v2 - 10) < mp.mpf('0.01'))

# ---------------------------------------------------------------------------------------------------------------------
print('8  Schwarzschild: only the multipoles l = 0 and l = 1 contribute to the charges (Property p:rec:completion)')
fS = 1 - 2 * mv / r
U0p = B0.superpot(h_arb, Kp)
Hu0 = B0.gi * h_arb * B0.gi
G0s = B0.Gam
nab_t_phr = sp.diff(Hu0[3, 1], t) + G0s[1][0][0] * Hu0[3, 0]
nab_r_pht = sp.diff(Hu0[3, 0], r) + (G0s[3][1][3] + G0s[0][1][0]) * Hu0[3, 0]
disp = (r * fS * sp.sin(th)**2 * Hu0[0, 3] + r**2 * sp.sin(th)**2 * (B0.gi[0, 0] * nab_t_phr - B0.gi[1, 1] * nab_r_pht)) / 2
f8 = lam([U0p[0, 1] - disp, U0p[0, 1]])
v8 = f8(*PTS[0])
ok('8  K = d/dphi, arbitrary h: U^{tr} = (1/2)[r f sin^2 h^{t phi} + r^2 sin^2 (g^{tt} nabla_t h^{phi r} - g^{rr} nabla_r h^{phi t})]  (residual %s, size %s)' % (mp.nstr(abs(v8[0]), 2), mp.nstr(abs(v8[1]), 2)),
   abs(v8[0]) < TOL and abs(v8[1]) > mp.mpf('0.001'))
Ft, Fr = t * r + r**2, sp.cos(t) / r                      # arbitrary coefficients h_t(t, r), h_r(t, r)


def odd_multipole(ell):
    Xph = sp.sin(th) * sp.diff(sp.legendre(ell, sp.cos(th)), th)
    h = sp.zeros(4, 4)
    h[0, 3] = h[3, 0] = Ft * Xph
    h[1, 3] = h[3, 1] = Fr * Xph
    return h


q1 = charge(odd_multipole(1), Kp, mp.mpf(3), B0, tv=mp.mpf('0.4'))
q2 = charge(odd_multipole(2), Kp, mp.mpf(3), B0, tv=mp.mpf('0.4'))
q3 = charge(odd_multipole(3), Kp, mp.mpf(3), B0, tv=mp.mpf('0.4'))
ok('8  Q_phi of odd-parity multipoles (l, 0) with coefficients h_t, h_r only (fixed functions, not solutions): zero for l = 2, 3 (%s, %s), not for l = 1 (%s)' % (mp.nstr(abs(q2), 2), mp.nstr(abs(q3), 2), mp.nstr(q1, 5)),
   abs(q2) < TOL and abs(q3) < TOL and abs(q1) > mp.mpf('0.01'))


def sphere_harm(ell):
    """axisymmetric scalar, vector and tensor harmonics of order ell on the unit sphere (components theta, phi), unnormalized"""
    Y = sp.legendre(ell, sp.cos(th))
    dY = sp.diff(Y, th)
    Yv = [dY, 0]                                              # Y_A = D_A Y
    Xv = [0, sp.sin(th) * dY]                                 # X_A = -eps_A^B D_B Y
    DD = [[sp.diff(Y, th, 2), 0], [0, sp.sin(th) * sp.cos(th) * dY]]     # D_A D_B Y
    q = [[1, 0], [0, sp.sin(th)**2]]
    Yt = [[DD[a][b] + sp.Rational(ell * (ell + 1), 2) * q[a][b] * Y for b in range(2)] for a in range(2)]
    # X_AB = -(1/2)(eps_A^C D_B D_C Y + eps_B^C D_A D_C Y), eps_theta^phi = 1/sin, eps_phi^theta = -sin
    Xtp = -(DD[0][0] / sp.sin(th) - sp.sin(th) * DD[1][1] / sp.sin(th)**2) / 2 * sp.sin(th)**2 / sp.sin(th)**2
    Xtp = -(sp.sin(th) * DD[0][0] - DD[1][1] / sp.sin(th)) / 2
    Xt = [[0, Xtp], [Xtp, 0]]
    return Y, Yv, Xv, Yt, Xt


def even_multipole(ell):
    """all seven coefficients h_tt, h_tr, h_rr, j_t, j_r, K, G: fixed functions of (t, r), not solutions"""
    Y, Yv, Xv, Yt, Xt = sphere_harm(ell)
    h = sp.zeros(4, 4)
    h[0, 0] = (t + r**2) * Y
    h[1, 1] = sp.cos(t) * r * Y
    h[0, 1] = h[1, 0] = t * r * Y
    jt, jr, Kc, Gc = r**2 + t, sp.sin(t) * r, r + t**2, (t * r if ell >= 2 else 0)
    for A in range(2):
        h[0, 2 + A] = h[2 + A, 0] = jt * Yv[A]
        h[1, 2 + A] = h[2 + A, 1] = jr * Yv[A]
        for Bq in range(2):
            qAB = [[1, 0], [0, sp.sin(th)**2]][A][Bq]
            h[2 + A, 2 + Bq] = r**2 * (Kc * qAB * Y + Gc * Yt[A][Bq])
    return h


def odd_full(ell):
    """all three coefficients h_t, h_r, h_2"""
    Y, Yv, Xv, Yt, Xt = sphere_harm(ell)
    h = sp.zeros(4, 4)
    h2 = (r**2 * t if ell >= 2 else 0)
    for A in range(2):
        h[0, 2 + A] = h[2 + A, 0] = Ft * Xv[A]
        h[1, 2 + A] = h[2 + A, 1] = Fr * Xv[A]
        for Bq in range(2):
            h[2 + A, 2 + Bq] = h2 * Xt[A][Bq]
    return h


tv8, rv8 = mp.mpf('0.4'), mp.mpf(3)
TOL8 = mp.mpf(10)**(-25)
e0 = charge(even_multipole(0), Kt, rv8, B0, tv=tv8)
ev = [abs(charge(even_multipole(l_), K_, rv8, B0, tv=tv8)) for l_ in (1, 2, 3) for K_ in (Kt, Kp)]
ok('8  even-parity multipoles (l, 0), all seven coefficients (fixed functions of (t, r), not solutions): Q_t and Q_phi vanish for l = 1, 2, 3 (max %s); Q_t does not for l = 0 (%s)' % (mp.nstr(max(ev), 2), mp.nstr(e0, 5)),
   max(ev) < TOL8 and abs(e0) > mp.mpf('0.01'))
ov = [abs(charge(odd_full(l_), Kt, rv8, B0, tv=tv8)) for l_ in (1, 2, 3)] + [abs(charge(odd_full(l_), Kp, rv8, B0, tv=tv8)) for l_ in (2, 3)]
o1 = charge(odd_full(1), Kp, rv8, B0, tv=tv8)
ok('8  odd-parity multipoles (l, 0), all three coefficients: Q_t vanishes for l = 1, 2, 3 and Q_phi for l = 2, 3 (max %s); Q_phi does not for l = 1 (%s)' % (mp.nstr(max(ov), 2), mp.nstr(o1, 5)),
   max(ov) < TOL8 and abs(o1) > mp.mpf('0.01') and abs(o1 - q1) < TOL8)
ok('8    Q_phi of the odd dipole vanishes', abs(q1) > mp.mpf('0.01'), neg=True)

print()
if FAIL:
    print('%d CHECK(S) FAILED:' % len(FAIL))
    for nme in FAIL:
        print('   ', nme)
    sys.exit(1)
print('ALL CHECKS PASSED (%d checks, of which %d negative controls, %d s)' % (NCHK[0], NCHK[1], time.time() - T0))
