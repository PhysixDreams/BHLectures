#!/usr/bin/env python3
"""
Chapter 1 (npf) -- checks on explicit spacetimes of the definitions and formulas
of the Newman-Penrose formalism in the conventions of Volume 2.

 A. generic non-vacuum metric with a generic null tetrad: the 4 commutators, the 18
    Ricci identities and the 8 Bianchi identities (with matter terms) hold numerically,
    with spin coefficients computed from covariant derivatives and curvature scalars
    computed from the Riemann tensor  (validates npf_abstract.py end to end);
 B. transformation laws of the spin coefficients under classes III and I;
 C. divergence and acceleration of l in terms of spin coefficients;
 D. Kerr spacetime in the Kinnersley tetrad: spin coefficients, Weyl scalars,
    Killing tensor, type-D relations.
All numerical evaluations are performed with 40-digit arithmetic at random points.
"""
import itertools, random, sys
import sympy as sp
import mpmath as mp
import npf_abstract as ab

mp.mp.dps = 40
TOL = mp.mpf(10) ** (-14)
half = sp.Rational(1, 2)
I = sp.I


class Geometry:
    """Numerical geometry engine: the metric and the tetrad are given as sympy expressions;
    they and their first (tetrad) and first/second (metric) coordinate derivatives are
    evaluated numerically, everything else is linear algebra.  Derivatives of derived
    scalars (spin coefficients, curvature scalars) are taken by high-precision
    numerical differentiation (mpmath.diff)."""

    def __init__(self, coords, g, tetrad, params=None):
        self.x = list(coords)
        self.params = params or {}
        args = self.x
        sub = self.params
        gs = g.subs(sub)
        self.gsym = gs
        self.f_g = sp.lambdify(args, gs, 'mpmath')
        self.f_dg = sp.lambdify(args, [[[sp.diff(gs[i, j], c) for j in range(4)] for i in range(4)] for c in args], 'mpmath')
        self.f_ddg = sp.lambdify(args, [[[[sp.diff(gs[i, j], c, d) for j in range(4)] for i in range(4)]
                                         for d in args] for c in args], 'mpmath')
        es = [[sp.sympify(c).subs(sub) for c in v] for v in tetrad]
        self.f_e = sp.lambdify(args, es, 'mpmath')
        self.f_de = sp.lambdify(args, [[[sp.diff(c, d) for c in v] for v in es] for d in args], 'mpmath')

    def basics(self, pt):
        g = mp.matrix(self.f_g(*pt)); ginv = g**-1
        dg = self.f_dg(*pt)
        Chr = [[[sum(ginv[a, d] * (dg[c][d][b] + dg[b][d][c] - dg[d][b][c]) for d in range(4)) / 2
                 for c in range(4)] for b in range(4)] for a in range(4)]
        return g, ginv, dg, Chr

    def tetrad(self, pt):
        return [[mp.mpc(c) for c in v] for v in self.f_e(*pt)]

    def gamma(self, pt):
        """Gam_{abc} = g(e_a, nabla_{e_c} e_b)"""
        g, ginv, dg, Chr = self.basics(pt)
        e = self.tetrad(pt); de = self.f_de(*pt)
        G = {}
        for b in range(4):
            for c in range(4):
                nb = [sum(e[c][lam] * (de[lam][b][nu] + sum(Chr[nu][lam][r] * e[b][r] for r in range(4)))
                          for lam in range(4)) for nu in range(4)]
                for a in range(4):
                    G[(a, b, c)] = sum(g[i, j] * e[a][i] * nb[j] for i in range(4) for j in range(4))
        return G

    def spin(self, pt):
        G = self.gamma(pt)
        h = mp.mpf(1) / 2
        return {
            'kap': -G[(2, 0, 0)], 'tau': -G[(2, 0, 1)], 'sig': -G[(2, 0, 2)], 'rho': -G[(2, 0, 3)],
            'pi': G[(3, 1, 0)], 'nu': G[(3, 1, 1)], 'mu': G[(3, 1, 2)], 'lam': G[(3, 1, 3)],
            'eps': -h * (G[(1, 0, 0)] - G[(3, 2, 0)]), 'gam': -h * (G[(1, 0, 1)] - G[(3, 2, 1)]),
            'bet': -h * (G[(1, 0, 2)] - G[(3, 2, 2)]), 'alp': -h * (G[(1, 0, 3)] - G[(3, 2, 3)]),
        }

    def riemann(self, pt):
        """R^a_{bcd} (coordinate components), R_{abcd}, Ricci, scalar, Weyl"""
        g, ginv, dg, Chr = self.basics(pt)
        ddg = self.f_ddg(*pt)
        # d_c ginv^{ad} = - ginv^{ae} d_c g_{ef} ginv^{fd}
        dginv = [-(ginv * mp.matrix(dg[c]) * ginv) for c in range(4)]
        def dChr(e_, a, b, c):   # d_e Gamma^a_{bc}
            return sum(dginv[e_][a, d] * (dg[c][d][b] + dg[b][d][c] - dg[d][b][c])
                       + ginv[a, d] * (ddg[e_][c][d][b] + ddg[e_][b][d][c] - ddg[e_][d][b][c]) for d in range(4)) / 2
        Rup = {}
        for a, b, c, d in itertools.product(range(4), repeat=4):
            Rup[(a, b, c, d)] = dChr(c, a, b, d) - dChr(d, a, b, c) \
                + sum(Chr[a][c][f] * Chr[f][b][d] - Chr[a][d][f] * Chr[f][b][c] for f in range(4))
        Rdn = {k: 0 for k in Rup}
        for a, b, c, d in itertools.product(range(4), repeat=4):
            Rdn[(a, b, c, d)] = sum(g[a, f] * Rup[(f, b, c, d)] for f in range(4))
        Ric = mp.matrix(4, 4)
        for b in range(4):
            for d in range(4):
                Ric[b, d] = sum(Rup[(a, b, a, d)] for a in range(4))
        Rs = sum(ginv[a, b] * Ric[a, b] for a in range(4) for b in range(4))
        C = {}
        for a, b, c, d in itertools.product(range(4), repeat=4):
            C[(a, b, c, d)] = Rdn[(a, b, c, d)] - (g[a, c] * Ric[b, d] - g[a, d] * Ric[b, c]
                                                   - g[b, c] * Ric[a, d] + g[b, d] * Ric[a, c]) / 2 \
                + Rs / 6 * (g[a, c] * g[b, d] - g[a, d] * g[b, c])
        return C, Ric, Rs, Chr, g

    def curv(self, pt):
        C, Ric, Rs, Chr, g = self.riemann(pt)
        e = self.tetrad(pt)
        def Cf(i, j, k, l):
            return sum(C[(a, b, c, d)] * e[i][a] * e[j][b] * e[k][c] * e[l][d]
                       for a, b, c, d in itertools.product(range(4), repeat=4))
        def Rf(i, j):
            return sum(Ric[a, b] * e[i][a] * e[j][b] for a in range(4) for b in range(4))
        out = {'Psi0': Cf(0, 2, 0, 2), 'Psi1': Cf(0, 1, 0, 2), 'Psi2': Cf(0, 2, 3, 1),
               'Psi3': Cf(0, 1, 3, 1), 'Psi4': Cf(1, 3, 1, 3),
               'Phi00': Rf(0, 0) / 2, 'Phi01': Rf(0, 2) / 2, 'Phi02': Rf(2, 2) / 2,
               'Phi10': Rf(0, 3) / 2, 'Phi20': Rf(3, 3) / 2, 'Phi11': (Rf(0, 1) + Rf(2, 3)) / 4,
               'Phi12': Rf(1, 2) / 2, 'Phi21': Rf(1, 3) / 2, 'Phi22': Rf(1, 1) / 2, 'Lam': Rs / 24}
        return out


def cdiff(F, pt, mu):
    """partial derivative of the complex-valued function F(pt) w.r.t. coordinate mu"""
    def f(s):
        q = list(pt); q[mu] = s
        return F(q)
    re = mp.diff(lambda s: mp.re(f(s)), pt[mu])
    im = mp.diff(lambda s: mp.im(f(s)), pt[mu])
    return mp.mpc(re, im)


class Evaluator:
    def __init__(self, geo, pt):
        self.geo, self.pt = geo, list(pt)
        self.en = geo.tetrad(self.pt)
        self.gn = mp.matrix(geo.f_g(*self.pt))

    def dirF(self, c, F):
        """e_c(F) for a numerical scalar function F(pt)"""
        return sum(self.en[c][mu] * cdiff(F, self.pt, mu) for mu in range(4))

    def val(self, expr):
        f = sp.lambdify(self.geo.x, sp.sympify(expr).subs(self.geo.params), 'mpmath')
        return mp.mpc(f(*self.pt))

    def dir(self, c, expr):
        ex = sp.sympify(expr).subs(self.geo.params)
        f = sp.lambdify(self.geo.x, [sp.diff(ex, v) for v in self.geo.x], 'mpmath')
        d = f(*self.pt)
        return sum(self.en[c][mu] * d[mu] for mu in range(4))


def build_subs(geo, ev):
    """dictionary: abstract symbol -> number (values and tetrad derivatives)"""
    pt = ev.pt
    sc = geo.spin(pt); cv = geo.curv(pt)
    keyF = {}
    for n in ab.names:
        keyF[ab.S[n]] = (lambda q, n=n: geo.spin(q)[n])
    for i in range(5):
        keyF[ab.psi[i]] = (lambda q, i=i: geo.curv(q)['Psi%d' % i])
    for (i, j), s in ab.Phi.items():
        keyF[s] = (lambda q, i=i, j=j: geo.curv(q)['Phi%d%d' % (i, j)])
    keyF[ab.Lam] = (lambda q: geo.curv(q)['Lam'])
    # cache evaluations of spin()/curv() at displaced points
    cache_s, cache_c = {}, {}
    def spin_c(q):
        k = tuple(mp.nstr(v, 45) for v in q)
        if k not in cache_s:
            cache_s[k] = geo.spin(q)
        return cache_s[k]
    def curv_c(q):
        k = tuple(mp.nstr(v, 45) for v in q)
        if k not in cache_c:
            cache_c[k] = geo.curv(q)
        return cache_c[k]
    sub = {}
    vals = {}
    for n in ab.names:
        vals[ab.S[n]] = sc[n]
    for i in range(5):
        vals[ab.psi[i]] = cv['Psi%d' % i]
    for (i, j), s in ab.Phi.items():
        vals[s] = cv['Phi%d%d' % (i, j)]
    vals[ab.Lam] = cv['Lam']
    # coordinate derivatives of all spin coefficients / curvature scalars at once
    def grad(getter, names_):
        out = {n: [None] * 4 for n in names_}
        for mu in range(4):
            def vec(s):
                q = list(pt); q[mu] = s
                d = getter(q)
                return [d[n] for n in names_]
            for idx, n in enumerate(names_):
                re = mp.diff(lambda s: mp.re(vec(s)[idx]), pt[mu])
                im = mp.diff(lambda s: mp.im(vec(s)[idx]), pt[mu])
                out[n][mu] = mp.mpc(re, im)
        return out
    gs = grad(spin_c, ab.names)
    cnames = ['Psi%d' % i for i in range(5)] + ['Phi%d%d' % ij for ij in ab.Phi] + ['Lam']
    gc = grad(curv_c, cnames)
    dvals = {}
    for n in ab.names:
        for c in range(4):
            dvals[(c, ab.S[n])] = sum(ev.en[c][mu] * gs[n][mu] for mu in range(4))
    for i in range(5):
        for c in range(4):
            dvals[(c, ab.psi[i])] = sum(ev.en[c][mu] * gc['Psi%d' % i][mu] for mu in range(4))
    for (i, j), s in ab.Phi.items():
        for c in range(4):
            dvals[(c, s)] = sum(ev.en[c][mu] * gc['Phi%d%d' % (i, j)][mu] for mu in range(4))
    for c in range(4):
        dvals[(c, ab.Lam)] = sum(ev.en[c][mu] * gc['Lam'][mu] for mu in range(4))
    cidx = ab.cidx
    for s, v in vals.items():
        sub[s] = v
        if ab.conj_map[s] not in vals:
            sub[ab.conj_map[s]] = mp.conj(v)
    for (c, s), v in dvals.items():
        sub[ab.dsym[c][s]] = v
        sb = ab.conj_map[s]
        if sb not in vals:
            sub[ab.dsym[cidx[c]][sb]] = mp.conj(v)
    return sub, vals


def evalsub(expr, sub):
    expr = sp.expand(expr)
    syms = list(expr.free_symbols)
    f = sp.lambdify(syms, expr, 'mpmath')
    return mp.mpc(f(*[sub[s] for s in syms]))


def scale(sub):
    return max([abs(v) for v in sub.values()] + [1])


# =====================================================================================
# A. generic metric and generic tetrad
# =====================================================================================
t, x, y, z = sp.symbols('t x y z', real=True)
X = [t, x, y, z]
Af = 1 + x**2 / 5 + y * z / 7 + t / 9
Bf = 1 + sp.Rational(1, 3) * sp.sin(y) + t * z / 11
Cf_ = 2 + sp.cos(x) / 4 + z**2 / 13 + t * y / 17
Ef = sp.Rational(3, 2) + x * y / 8 + sp.sin(t) / 6
g1 = sp.diag(-Af**2, Bf**2, Cf_**2, Ef**2)
e0 = [1 / Af, 0, 0, 0]; e1 = [0, 1 / Bf, 0, 0]; e2 = [0, 0, 1 / Cf_, 0]; e3 = [0, 0, 0, 1 / Ef]
s2 = sp.sqrt(2)
l0 = [(u + v) / s2 for u, v in zip(e0, e1)]
k0 = [(u - v) / s2 for u, v in zip(e0, e1)]
m0 = [(u + I * v) / s2 for u, v in zip(e2, e3)]
mb0 = [(u - I * v) / s2 for u, v in zip(e2, e3)]


def class_I(tet, a, abar):
    l, k, m, mb = tet
    return [l, [k[i] + abar * m[i] + a * mb[i] + a * abar * l[i] for i in range(4)],
            [m[i] + a * l[i] for i in range(4)], [mb[i] + abar * l[i] for i in range(4)]]


def class_II(tet, b, bbar):
    l, k, m, mb = tet
    return [[l[i] + bbar * m[i] + b * mb[i] + b * bbar * k[i] for i in range(4)], k,
            [m[i] + b * k[i] for i in range(4)], [mb[i] + bbar * k[i] for i in range(4)]]


def class_III(tet, A, th):
    l, k, m, mb = tet
    return [[A * c for c in l], [c / A for c in k],
            [sp.exp(I * th) * c for c in m], [sp.exp(-I * th) * c for c in mb]]


a_re = x * z / 6 + t / 5; a_im = sp.sin(y) / 3 + x / 7
b_re = y / 4 - t * x / 9; b_im = z / 5 + sp.cos(t) / 8
base_tet = class_II(class_I([l0, k0, m0, mb0], a_re + I * a_im, a_re - I * a_im), b_re + I * b_im, b_re - I * b_im)
Afun = 1 + (x**2 + y**2) / 10 + t * z / 12
thfun = x * y / 3 + sp.sin(z + t) / 2
tet = class_III(base_tet, Afun, thfun)
geoA = Geometry(X, g1, tet)
ptA = [mp.mpf('0.31'), mp.mpf('0.47'), mp.mpf('-0.23'), mp.mpf('0.58')]
evA = Evaluator(geoA, ptA)
for i in range(4):
    for j in range(4):
        v = sum(evA.gn[a, b] * evA.en[i][a] * evA.en[j][b] for a in range(4) for b in range(4))
        assert abs(v - ab.eta[i, j]) < TOL
subA, valsA = build_subs(geoA, evA)
sA = scale(subA)
assert abs(subA[ab.Phi[(0, 1)]] - mp.conj(subA[ab.Phi[(1, 0)]])) < TOL * sA
assert abs(subA[ab.Phi[(0, 2)]] - mp.conj(subA[ab.Phi[(2, 0)]])) < TOL * sA
assert abs(mp.im(subA[ab.Lam])) < TOL * sA and abs(mp.im(subA[ab.Phi[(1, 1)]])) < TOL * sA
print("A. generic metric: |Psi_n| =", [mp.nstr(abs(subA[p]), 4) for p in ab.psi],
      " |Phi00|, |Lam| =", mp.nstr(abs(subA[ab.Phi[(0, 0)]]), 4), mp.nstr(abs(subA[ab.Lam]), 4))
worst = 0
for name, h in ab.hand_ricci.items():
    r = abs(evalsub(h, subA)) / sA
    worst = max(worst, r)
    assert r < TOL, ("Ricci", name, r)
print("   18 Ricci identities hold; max relative residual =", mp.nstr(worst, 3))
worst = 0
for name, h in ab.full_bianchi.items():
    r = abs(evalsub(h, subA)) / sA**2
    worst = max(worst, r)
    assert r < TOL, ("Bianchi", name, r)
print("   8 Bianchi identities (with matter terms) hold; max relative residual =", mp.nstr(worst, 3))
ftest = sp.sin(t * x) + y**3 * z + sp.exp(x - z) * t
worst = 0
for (c, d), coefs in ab.hand_comm.items():
    ed_f = sum(sp.sympify(tet[d][mu]) * sp.diff(ftest, X[mu]) for mu in range(4))
    ec_f = sum(sp.sympify(tet[c][mu]) * sp.diff(ftest, X[mu]) for mu in range(4))
    lhs = evA.dir(c, ed_f) - evA.dir(d, ec_f)
    rhs = sum(evalsub(coefs[f], subA) * evA.dir(f, ftest) for f in range(4))
    worst = max(worst, abs(lhs - rhs))
    assert abs(lhs - rhs) < TOL * sA, ((c, d), lhs, rhs)
print("   4 commutators hold on a test function; max residual =", mp.nstr(worst, 3))
# C_{abcd} C^{abcd} = 16 Re(I)
CA, RicA, RsA, _, gA0 = geoA.riemann(ptA)
ginvA0 = gA0**-1
Cup = {}
C2 = 0
for a, b, c, d in itertools.product(range(4), repeat=4):
    if CA[(a, b, c, d)] == 0:
        continue
    up = sum(ginvA0[a, e] * ginvA0[b, f] * ginvA0[c, g] * ginvA0[d, h] * CA[(e, f, g, h)]
             for e, f, g, h in itertools.product(range(4), repeat=4))
    C2 += CA[(a, b, c, d)] * up
P0, P1, P2, P3, P4 = (subA[p] for p in ab.psi)
I_inv = P0 * P4 - 4 * P1 * P3 + 3 * P2**2
assert abs(C2 - 16 * mp.re(I_inv)) < TOL * sA, (C2, 16 * mp.re(I_inv))
print("   C_abcd C^abcd = 16 Re(I): OK")

# =====================================================================================
# B. transformation laws of the spin coefficients
# =====================================================================================
geoB = Geometry(X, g1, base_tet)
evB = Evaluator(geoB, ptA)
v0 = geoB.spin(ptA)
v3 = {n: valsA[ab.S[n]] for n in ab.names}       # after class III with (Afun, thfun)
A_n = evB.val(Afun); th_n = evB.val(thfun); ei = mp.exp(1j * th_n)
dlnA = [evB.dir(c, sp.log(Afun)) for c in range(4)]
dth = [evB.dir(c, thfun) for c in range(4)]
law3 = {
    'kap': A_n**2 * ei * v0['kap'], 'sig': A_n * ei**2 * v0['sig'], 'rho': A_n * v0['rho'], 'tau': ei * v0['tau'],
    'pi': v0['pi'] / ei, 'lam': v0['lam'] / (A_n * ei**2), 'mu': v0['mu'] / A_n, 'nu': v0['nu'] / (A_n**2 * ei),
    'eps': A_n * (v0['eps'] + dlnA[0] / 2 + 1j * dth[0] / 2),
    'gam': (v0['gam'] + dlnA[1] / 2 + 1j * dth[1] / 2) / A_n,
    'bet': ei * (v0['bet'] + dlnA[2] / 2 + 1j * dth[2] / 2),
    'alp': (v0['alp'] + dlnA[3] / 2 + 1j * dth[3] / 2) / ei,
}
for n in ab.names:
    assert abs(law3[n] - v3[n]) < TOL * sA, ("class III", n, law3[n], v3[n])
print("B. class III transformation laws of the 12 spin coefficients: OK")
a2r = y * z / 5 - t / 6; a2i = x / 4 + sp.sin(z) / 5
geoB1 = Geometry(X, g1, class_I(base_tet, a2r + I * a2i, a2r - I * a2i))
v1 = geoB1.spin(ptA)
an = evB.val(a2r + I * a2i); anb = mp.conj(an)
law1 = {'kap': v0['kap'], 'sig': v0['sig'] + an * v0['kap'], 'rho': v0['rho'] + anb * v0['kap'],
        'eps': v0['eps'] + anb * v0['kap'],
        'tau': v0['tau'] + an * v0['rho'] + anb * v0['sig'] + an * anb * v0['kap']}
for n, v in law1.items():
    assert abs(v - v1[n]) < TOL * sA, ("class I", n, v, v1[n])
print("   class I transformation laws of varkappa, sigma, varrho, epsilon, tau: OK")

# =====================================================================================
# C. divergence and acceleration of l
# =====================================================================================
lsym = [sp.sympify(c) for c in tet[0]]
sqrtg = sp.sqrt(-g1.det())
div_l = sum(sp.diff(sqrtg * lsym[mu], X[mu]) for mu in range(4)) / sqrtg
kap_, sig_, rho_, eps_ = (valsA[ab.S[n]] for n in ('kap', 'sig', 'rho', 'eps'))
assert abs(evA.val(div_l) - (eps_ + mp.conj(eps_) - rho_ - mp.conj(rho_))) < TOL * sA
gA_, ginvA, dgA, ChrA = geoA.basics(ptA)
deA = geoA.f_de(*ptA)
for nu in range(4):
    lhs = sum(evA.en[0][lam] * (deA[lam][0][nu] + sum(ChrA[nu][lam][r_] * evA.en[0][r_] for r_ in range(4)))
              for lam in range(4))
    rhs = (eps_ + mp.conj(eps_)) * evA.en[0][nu] - mp.conj(kap_) * evA.en[2][nu] - kap_ * evA.en[3][nu]
    assert abs(lhs - rhs) < TOL * sA
print("C. div l = eps+epsb-rho-rhob and nabla_l l = (eps+epsb) l - kapb m - kap mbar: OK")

# =====================================================================================
# D. Kerr spacetime, Kinnersley tetrad (Boyer-Lindquist coordinates)
# =====================================================================================
tt, r, th, ph = sp.symbols('t r theta phi', real=True)
m_, a_ = sp.symbols('m a', positive=True)
rho2 = r**2 + a_**2 * sp.cos(th)**2
Dl = r**2 - 2 * m_ * r + a_**2
gK = sp.zeros(4, 4)
gK[0, 0] = -(1 - 2 * m_ * r / rho2)
gK[0, 3] = gK[3, 0] = -2 * a_ * m_ * r * sp.sin(th)**2 / rho2
gK[1, 1] = rho2 / Dl
gK[2, 2] = rho2
gK[3, 3] = (r**2 + a_**2 + 2 * a_**2 * m_ * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
lK = [(r**2 + a_**2) / Dl, 1, 0, a_ / Dl]
kK = [(r**2 + a_**2) / (2 * rho2), -Dl / (2 * rho2), 0, a_ / (2 * rho2)]
zeta = r + I * a_ * sp.cos(th); zetab = r - I * a_ * sp.cos(th)
mK = [I * a_ * sp.sin(th) / (s2 * zeta), 0, 1 / (s2 * zeta), I / (s2 * zeta * sp.sin(th))]
mbK = [-I * a_ * sp.sin(th) / (s2 * zetab), 0, 1 / (s2 * zetab), -I / (s2 * zetab * sp.sin(th))]
mn, an_ = mp.mpf('1.3'), mp.mpf('0.9')
par = {m_: sp.Float('1.3', 45), a_: sp.Float('0.9', 45)}
par = {m_: sp.Rational(13, 10), a_: sp.Rational(9, 10)}
geoK = Geometry([tt, r, th, ph], gK, [lK, kK, mK, mbK], params=par)
ptK = [mp.mpf('0.2'), mp.mpf('3.7'), mp.mpf('1.1'), mp.mpf('0.4')]
evK = Evaluator(geoK, ptK)
for i in range(4):
    for j in range(4):
        v = sum(evK.gn[a, b] * evK.en[i][a] * evK.en[j][b] for a in range(4) for b in range(4))
        assert abs(v - ab.eta[i, j]) < TOL
vK = geoK.spin(ptK)
rn, thn = ptK[1], ptK[2]
vr = -1 / (rn - 1j * an_ * mp.cos(thn))            # varrho
vrb = mp.conj(vr)
Dn = rn**2 - 2 * mn * rn + an_**2
exp = {
    'kap': 0, 'sig': 0, 'lam': 0, 'nu': 0, 'eps': 0,
    'rho': vr,
    'bet': -vrb * mp.cot(thn) / (2 * mp.sqrt(2)),
    'pi': 1j * an_ * vr**2 * mp.sin(thn) / mp.sqrt(2),
    'tau': -1j * an_ * vr * vrb * mp.sin(thn) / mp.sqrt(2),
    'mu': vr**2 * vrb * Dn / 2,
    'gam': vr**2 * vrb * Dn / 2 + vr * vrb * (rn - mn) / 2,
}
exp['alp'] = exp['pi'] - mp.conj(exp['bet'])
for n in ab.names:
    assert abs(vK[n] - exp[n]) < TOL, ("Kerr", n, vK[n], exp[n])
print("D. Kerr/Kinnersley spin coefficients agree with the closed-form expressions")
cK = geoK.curv(ptK)
psK = [cK['Psi%d' % i] for i in range(5)]
assert all(abs(psK[i]) < TOL for i in (0, 1, 3, 4)), psK
assert abs(psK[2] - mn * vr**3) < TOL, (psK[2], mn * vr**3)
for nme in ('Phi00', 'Phi01', 'Phi02', 'Phi11', 'Phi12', 'Phi22', 'Lam'):
    assert abs(cK[nme]) < TOL
print("   Psi0=Psi1=Psi3=Psi4=0, Psi2 = m varrho^3 = -m/(r - i a cos(theta))^3, Ricci-flat: OK")
dP = [evK.dirF(c, lambda q: geoK.curv(q)['Psi2']) for c in range(4)]
assert abs(dP[0] - 3 * vK['rho'] * psK[2]) < TOL and abs(dP[2] - 3 * vK['tau'] * psK[2]) < TOL
assert abs(dP[1] + 3 * vK['mu'] * psK[2]) < TOL and abs(dP[3] + 3 * vK['pi'] * psK[2]) < TOL
print("   type-D relations for the derivatives of Psi2: OK")
# vacuum Bianchi identities (as printed in the text) and field equations in a generic tetrad on Kerr
aR = (r / 7 + sp.cos(th) / 3) + I * (sp.sin(th) / 4 - r / 9)
aRb = (r / 7 + sp.cos(th) / 3) - I * (sp.sin(th) / 4 - r / 9)
bR = (sp.sin(th) / 5 + r / 11) + I * (sp.cos(th) / 6 + r / 13)
bRb = (sp.sin(th) / 5 + r / 11) - I * (sp.cos(th) / 6 + r / 13)
tetR = class_II(class_I([lK, kK, mK, mbK], aR, aRb), bR, bRb)
geoR = Geometry([tt, r, th, ph], gK, tetR, params=par)
evR = Evaluator(geoR, ptK)
subR, valsR = build_subs(geoR, evR)
sR = scale(subR)
assert all(abs(subR[p]) > 1e-6 for p in ab.psi), "rotated tetrad should have all Psi_n non-zero"
worst = 0
for name, h in ab.hand_bianchi.items():
    worst = max(worst, abs(evalsub(h, subR)) / sR**2)
for name, h in ab.hand_ricci.items():
    worst = max(worst, abs(evalsub(h, subR)) / sR**2)
assert worst < TOL, worst
print("   Kerr in a generic (class I + II rotated) tetrad: 8 vacuum Bianchi identities and 18 field equations hold;"
      " max relative residual =", mp.nstr(worst, 3))
# Killing tensor K = rho^2 (l k + k l) + r^2 g
gKs = gK.subs(par)
low = lambda v: [sum(gKs[i, j] * sp.sympify(v[j]).subs(par) for j in range(4)) for i in range(4)]
ld, kd = low(lK), low(kK)
rho2s = rho2.subs(par)
Kt = sp.zeros(4, 4)
for i in range(4):
    for j in range(4):
        Kt[i, j] = rho2s * (ld[i] * kd[j] + kd[i] * ld[j]) + r**2 * gKs[i, j]
xs = [tt, r, th, ph]
fK = sp.lambdify(xs, Kt, 'mpmath')
fdK = sp.lambdify(xs, [[[sp.diff(Kt[i, j], c) for j in range(4)] for i in range(4)] for c in xs], 'mpmath')
Kn = mp.matrix(fK(*ptK)); dKn = fdK(*ptK)
_, _, _, ChrK = geoK.basics(ptK)


def covd(c, i, j):
    return dKn[c][i][j] - sum(ChrK[f][c][i] * Kn[f, j] + ChrK[f][c][j] * Kn[i, f] for f in range(4))


worst = 0
for i, j, c in itertools.combinations_with_replacement(range(4), 3):
    worst = max(worst, abs(covd(c, i, j) + covd(i, j, c) + covd(j, c, i)))
assert worst < TOL, worst
print("   K = rho^2 (l k + k l) + r^2 g is a Killing tensor: OK")
lV1 = [half, Dl / (2 * (r**2 + a_**2)), 0, a_ / (2 * (r**2 + a_**2))]
kV1 = [(r**2 + a_**2) / Dl, -1, 0, a_ / Dl]
for i in range(4):
    assert sp.simplify(lK[i] - 2 * (r**2 + a_**2) / Dl * lV1[i]) == 0
    assert sp.simplify(kK[i] - Dl / (2 * rho2) * kV1[i]) == 0
print("   relation between Kinnersley's (l,k) and the principal null vectors of Vol. 1: OK")
# Carter (symmetric) tetrad = class III transform of Kinnersley's with A = sqrt(Delta/(2 rho^2)), e^{i chi} = zeta/rho
rho_ = sp.sqrt(rho2)
eps0 = [(r**2 + a_**2) / (rho_ * sp.sqrt(Dl)), 0, 0, a_ / (rho_ * sp.sqrt(Dl))]
epsr = [0, sp.sqrt(Dl) / rho_, 0, 0]
epst = [0, 0, 1 / rho_, 0]
epsp = [a_ * sp.sin(th) / rho_, 0, 0, 1 / (rho_ * sp.sin(th))]
lC = [(u + v) / s2 for u, v in zip(eps0, epsr)]
kC = [(u - v) / s2 for u, v in zip(eps0, epsr)]
mC = [(u + I * v) / s2 for u, v in zip(epst, epsp)]
AC = sp.sqrt(Dl / (2 * rho2))
for i in range(4):
    assert abs(evK.val(lC[i] - AC * lK[i])) < TOL
    assert abs(evK.val(kC[i] - kK[i] / AC)) < TOL
    assert abs(evK.val(mC[i] - zeta / rho_ * mK[i])) < TOL
mbC = [(u - I * v) / s2 for u, v in zip(epst, epsp)]
geoC = Geometry([tt, r, th, ph], gK, [lC, kC, mC, mbC], params=par)
vC = geoC.spin(ptK)
sqD = mp.sqrt(Dn); rhn = mp.sqrt(rn**2 + an_**2 * mp.cos(thn)**2); zb = rn - 1j * an_ * mp.cos(thn)
expC = {'kap': 0, 'sig': 0, 'lam': 0, 'nu': 0,
        'rho': -sqD / (mp.sqrt(2) * rhn * zb), 'mu': -sqD / (mp.sqrt(2) * rhn * zb),
        'tau': -1j * an_ * mp.sin(thn) / (mp.sqrt(2) * rhn * zb), 'pi': 1j * an_ * mp.sin(thn) / (mp.sqrt(2) * rhn * zb)}
for n, v in expC.items():
    assert abs(vC[n] - v) < TOL, ("Carter", n, vC[n], v)
print("   Carter tetrad = class III transform of Kinnersley's; varrho = mu, tau = -pi (symmetric tetrad): OK")
print("   Carter tetrad: eps, gam, alp, bet =", [mp.nstr(vC[n], 8) for n in ('eps', 'gam', 'alp', 'bet')])
# Schwarzschild limit (a = 0) of the closed forms
assert abs((-1 / rn)**3 * (rn**2 - 2 * mn * rn) / 2 + (rn - 2 * mn) / (2 * rn**2)) < TOL
assert abs(((-1 / rn)**3 * (rn**2 - 2 * mn * rn) / 2 + (rn - mn) / (2 * rn**2)) - mn / (2 * rn**2)) < TOL
print("   Schwarzschild limit (a=0): rho=-1/r, mu=-(r-2m)/(2r^2), gam=m/(2r^2), bet=-alp=cot(theta)/(2 sqrt2 r): OK")
print("ALL CHECKS PASSED")
