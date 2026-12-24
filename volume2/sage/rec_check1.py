#!/usr/bin/env python3
"""
Volume 2, Chapter 10 (rec), Sec. "The Teukolsky equations with sources".

  A  (abstract, formal symbols; uses npf_abstract.py)  Ricci parts of the tetrad components of the Riemann tensor; lists of
     non-vanishing terms and values of the six covariant derivatives of the proof of the Bianchi identities (1) and (5) with
     matter terms; matter terms of (4) and (8) by the prime operation.
  B  (Kerr, exact symbolic expressions evaluated with 40 digits at random points)  electromagnetic field: for an ARBITRARY
     potential A (no field equation imposed), with j := div F, the Maxwell scalars phi_0 and phi_2 obey the decoupled
     equations with sources, for the Kinnersley tetrad and for a tetrad rotated by a class III transformation with variable
     parameters (so that epsilon != 0); reduced forms of the decoupled operators, identification with the Teukolsky
     operators T_{+1}, T_{-1}, intermediate formulas of the hand proof.
  C  (Kerr)  gravitational case: for an ARBITRARY symmetric tensor h (no field equation imposed), the operator identities
     S_0 E = O_0 P_0 and S_4 E = O_4 P_4, for the same two tetrads.  The curvature perturbations are computed symbolically
     from h; the outer second-order operators are applied by high-precision numerical differentiation.  Pure-gauge h.

Limitations: h and A are complex and proportional to exp(-i omega t + i m phi) (the identities are C-linear); the rotation
parameters depend on (r, theta) only.

Run time: about 7 minutes.
"""
import sys
import io
import time
import random
import itertools
import contextlib
import sympy as sp
import mpmath as mp

T0 = time.time()
NCHK = [0]


def ok(msg):
    NCHK[0] += 1
    print("  [ok] %-110s (%.0f s)" % (msg, time.time() - T0), flush=True)


# =====================================================================================================================
print("A. Newman-Penrose Bianchi identities with matter terms (formal symbols)")
with contextlib.redirect_stdout(io.StringIO()):
    import npf_abstract as ab
S, Sb, Phi, Lam = ab.S, ab.Sb, ab.Phi, ab.Lam
kap, sig, rho, tau, eps, bet, alp, gam, pi_, lam, mu, nu = [S[n] for n in ab.names]
kapb, sigb, rhob, taub, epsb, betb, alpb, gamb, pib, lamb, mub, nub = [Sb[n] for n in ab.names]
zeroW = {p: 0 for p in ab.psi + ab.psib}
D_ = lambda x: ab.dsym[0][x]
K_ = lambda x: ab.dsym[1][x]
d_ = lambda x: ab.dsym[2][x]
db_ = lambda x: ab.dsym[3][x]


def RicPart(a_, b_, c_, d__):
    return sp.expand(ab.Rcurv(a_, b_, c_, d__).xreplace(zeroW))


# A1: Ricci parts of the components used in the text (R = 24 Lam)
Rs = 24 * Lam
table = {(2, 3, 0, 2): Phi[(0, 1)], (0, 3, 0, 2): Phi[(0, 0)], (1, 3, 0, 2): -Rs / 12, (2, 1, 0, 2): Phi[(0, 2)], (2, 3, 3, 2): 2 * Phi[(1, 1)] + Rs / 12,
         (3, 0, 0, 2): -Phi[(0, 0)], (1, 0, 0, 2): -Phi[(0, 1)], (3, 2, 0, 2): -Phi[(0, 1)], (3, 0, 3, 2): -Phi[(1, 0)], (3, 0, 0, 1): -Phi[(1, 0)],
         (0, 1, 0, 2): Phi[(0, 1)], (0, 2, 3, 2): -Phi[(0, 1)], (0, 2, 0, 1): Phi[(0, 1)], (0, 2, 0, 2): 0,
         (1, 2, 0, 2): -Phi[(0, 2)], (1, 2, 3, 2): -Phi[(1, 2)], (1, 2, 0, 1): -Phi[(1, 2)], (2, 0, 0, 2): 0, (2, 0, 3, 2): Phi[(0, 1)],
         (2, 0, 0, 1): -Phi[(0, 1)], (3, 1, 0, 2): Rs / 12, (0, 1, 0, 1): 2 * Phi[(1, 1)] - Rs / 12}
for key, val in table.items():
    assert sp.expand(RicPart(*key) - val) == 0, key
ok("A1  Ricci parts of %d tetrad components of the Riemann tensor" % len(table))


def nabla_ric(e, a_, b_, c_, d__):
    """Ricci part of nabla_e R_abcd: (derivative term, list of (Gamma, component) products with their sign, total)."""
    idx = [a_, b_, c_, d__]
    R0 = RicPart(*idx)
    tot = ab.der(e, R0) if R0 != 0 else sp.Integer(0)
    terms = []
    for slot in range(4):
        for g_ in range(4):
            G = ab.Gup(g_, idx[slot], e)
            if G == 0:
                continue
            idx2 = list(idx)
            idx2[slot] = g_
            Rg = RicPart(*idx2)
            if Rg == 0:
                continue
            terms.append((slot, g_, sp.expand(G), Rg))
            tot -= G * Rg
    return R0, terms, sp.expand(tot)


# A2: Bianchi identity (1): cyclic sum (0,2,3 | 0,2); the three lines of the text
_, t1, L1 = nabla_ric(0, 2, 3, 0, 2)
_, t2, L2 = nabla_ric(2, 3, 0, 0, 2)
_, t3, L3 = nabla_ric(3, 0, 2, 0, 2)
# the non-vanishing terms are exactly those listed in the text: (index position, value of the summation index g)
slots = lambda tl: sorted((sl, g_) for sl, g_, _, _ in tl)
assert slots(t1) == [(0, 0), (0, 1), (0, 2), (1, 1), (1, 3), (2, 0), (2, 3), (3, 2)]
assert slots(t2) == [(0, 1), (0, 3), (1, 0), (1, 2), (2, 0), (2, 3), (3, 1), (3, 2)]
assert slots(t3) == [(0, 3), (1, 1), (2, 3), (3, 1)]
P = Phi
assert sp.expand(L1 - (D_(P[(0, 1)]) - pib * P[(0, 0)] - 2 * eps * P[(0, 1)] + kapb * P[(0, 2)] + 2 * kap * P[(1, 1)])) == 0
assert sp.expand(L2 - (-d_(P[(0, 0)]) + 2 * (alpb + bet) * P[(0, 0)] - 2 * rhob * P[(0, 1)] - 2 * sig * P[(1, 0)])) == 0
assert L3 == 0
S1 = sp.expand(L1 + L2 + L3)
full1 = ab.full_bianchi[1]            # D Psi1 - deltabar Psi0 - (vacuum right-hand side) + matter terms = 0
hand1 = D_(ab.psi[1]) - db_(ab.psi[0]) - (-3 * kap * ab.psi[2] + (2 * eps + 4 * rho) * ab.psi[1] - (4 * alp - pi_) * ab.psi[0]) - S1
assert sp.expand(full1 - hand1) == 0
ok("A2  Bianchi identity (1) with matter: D Psi1 - deltabar Psi0 = (vacuum terms) + S_1; lists of non-vanishing terms and values of the three covariant derivatives")

# A3: Bianchi identity (5): cyclic sum (0,1,2 | 0,2)
_, u1, M1 = nabla_ric(0, 1, 2, 0, 2)
_, u2, M2 = nabla_ric(1, 2, 0, 0, 2)
_, u3, M3 = nabla_ric(2, 0, 1, 0, 2)
assert slots(u1) == [(0, 1), (0, 3), (1, 0), (1, 2), (2, 0), (2, 3), (3, 1), (3, 2)]
assert slots(u2) == [(0, 1), (1, 3), (2, 3), (3, 1)]
assert slots(u3) == [(0, 0), (0, 2), (0, 3), (1, 1), (1, 3), (2, 0), (3, 1), (3, 2)]
NTERMS = [len(x) for x in (t1, t2, t3, u1, u2, u3)]
assert sp.expand(M1 - (-D_(P[(0, 2)]) + 2 * pib * P[(0, 1)] + 2 * (eps - epsb) * P[(0, 2)] - 2 * kap * P[(1, 2)])) == 0
assert M2 == 0
assert sp.expand(M3 - (d_(P[(0, 1)]) - lamb * P[(0, 0)] - 2 * bet * P[(0, 1)] + rhob * P[(0, 2)] + 2 * sig * P[(1, 1)])) == 0
S5 = sp.expand(M1 + M2 + M3)
full5 = ab.full_bianchi[5]
hand5 = K_(ab.psi[0]) - d_(ab.psi[1]) - ((4 * gam - mu) * ab.psi[0] - (4 * tau + 2 * bet) * ab.psi[1] + 3 * sig * ab.psi[2]) - S5
assert sp.expand(full5 - hand5) == 0
ok("A3  Bianchi identity (5) with matter: Dk Psi0 - delta Psi1 = (vacuum terms) + S_5; numbers of non-vanishing terms of the six derivatives: %s" % NTERMS)

# A4: final forms of the text
S1_text = (D_(P[(0, 1)]) - 2 * (eps + rhob) * P[(0, 1)]) - (d_(P[(0, 0)]) + (pib - 2 * alpb - 2 * bet) * P[(0, 0)]) + kapb * P[(0, 2)] - 2 * sig * P[(1, 0)] + 2 * kap * P[(1, 1)]
S5_text = (d_(P[(0, 1)]) + (2 * pib - 2 * bet) * P[(0, 1)]) - (D_(P[(0, 2)]) + (-2 * eps + 2 * epsb - rhob) * P[(0, 2)]) - lamb * P[(0, 0)] + 2 * sig * P[(1, 1)] - 2 * kap * P[(1, 2)]
assert sp.expand(S1 - S1_text) == 0 and sp.expand(S5 - S5_text) == 0
# primed identities (8) and (4): matter terms obtained from S_1, S_5 by the prime operation
prime = {kap: -nu, nu: -kap, sig: -lam, lam: -sig, rho: -mu, mu: -rho, tau: -pi_, pi_: -tau, eps: -gam, gam: -eps, bet: -alp, alp: -bet}
prime.update({kapb: -nub, nub: -kapb, sigb: -lamb, lamb: -sigb, rhob: -mub, mub: -rhob, taub: -pib, pib: -taub, epsb: -gamb, gamb: -epsb, betb: -alpb, alpb: -betb})
pPhi = {(0, 0): (2, 2), (0, 1): (2, 1), (0, 2): (2, 0), (1, 0): (1, 2), (1, 1): (1, 1), (1, 2): (1, 0), (2, 0): (0, 2), (2, 1): (0, 1), (2, 2): (0, 0)}
for key, val in pPhi.items():
    prime[P[key]] = P[val]
pdir = {0: 1, 1: 0, 2: 3, 3: 2}
for c_ in range(4):
    for key, val in pPhi.items():
        prime[ab.dsym[c_][P[key]]] = ab.dsym[pdir[c_]][P[val]]
S8 = sp.expand(S1.xreplace(prime))        # (1)' = (8): Dk Psi3 - delta Psi4 = (vacuum terms) + S_8
S4 = sp.expand(S5.xreplace(prime))        # (5)' = (4): D Psi4 - deltabar Psi3 = (vacuum terms) + S_4
p3, p4 = ab.psi[3], ab.psi[4]
hand8 = K_(p3) - d_(p4) - (3 * nu * ab.psi[2] - (2 * gam + 4 * mu) * p3 + (4 * bet - tau) * p4) - S8
hand4 = D_(p4) - db_(p3) - (-(4 * eps - rho) * p4 + (4 * pi_ + 2 * alp) * p3 - 3 * lam * ab.psi[2]) - S4
assert sp.expand(ab.full_bianchi[8] - hand8) == 0 and sp.expand(ab.full_bianchi[4] - hand4) == 0
S8_text = (K_(P[(2, 1)]) + 2 * (gam + mub) * P[(2, 1)]) - (db_(P[(2, 2)]) + (-taub + 2 * betb + 2 * alp) * P[(2, 2)]) - nub * P[(2, 0)] + 2 * lam * P[(1, 2)] - 2 * nu * P[(1, 1)]
S4_text = (db_(P[(2, 1)]) + (-2 * taub + 2 * alp) * P[(2, 1)]) - (K_(P[(2, 0)]) + (2 * gam - 2 * gamb + mub) * P[(2, 0)]) + sigb * P[(2, 2)] - 2 * lam * P[(1, 1)] + 2 * nu * P[(1, 0)]
assert sp.expand(S8 - S8_text) == 0 and sp.expand(S4 - S4_text) == 0
ok("A4  final forms of S_1, S_5; identities (8) and (4) with matter from the prime operation (S_8, S_4)")

# =====================================================================================================================
print("B. Kerr spacetime: electromagnetic field")
mp.mp.dps = 40
I = sp.I
t, r, th, ph = sp.symbols('t r theta phi', real=True)
X = (t, r, th, ph)
m, a = sp.Integer(1), sp.Rational(3, 5)
w, kk = sp.Rational(7, 10), sp.Integer(2)
sn, cs = sp.sin(th), sp.cos(th)
Sig = r**2 + a**2 * cs**2
Dl = r**2 - 2 * m * r + a**2
zet, zetb = r - I * a * cs, r + I * a * cs
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * m * r / Sig)
g[0, 3] = g[3, 0] = -2 * m * a * r * sn**2 / Sig
g[1, 1] = Sig / Dl
g[2, 2] = Sig
g[3, 3] = (r**2 + a**2 + 2 * m * a**2 * r * sn**2 / Sig) * sn**2
gi = sp.zeros(4, 4)
det2 = sp.simplify(g[0, 0] * g[3, 3] - g[0, 3]**2)
gi[0, 0], gi[3, 3] = sp.simplify(g[3, 3] / det2), sp.simplify(g[0, 0] / det2)
gi[0, 3] = gi[3, 0] = sp.simplify(-g[0, 3] / det2)
gi[1, 1], gi[2, 2] = 1 / g[1, 1], 1 / g[2, 2]
sqrtg = Sig * sn                                       # sqrt(-det g)
assert sp.simplify(-det2 * g[1, 1] * g[2, 2] - sqrtg**2) == 0
Gam = [[[sp.simplify(sum(gi[A, D] * (sp.diff(g[D, C], X[B]) + sp.diff(g[D, B], X[C]) - sp.diff(g[B, C], X[D])) for D in range(4)) / 2)
         for C in range(4)] for B in range(4)] for A in range(4)]


def vec(v):
    return lambda F: sum(v[A] * sp.diff(F, X[A]) for A in range(4) if v[A] != 0)


def kinnersley():
    """Kinnersley tetrad of the Kerr spacetime (Boyer-Lindquist components) and its spin coefficients (Chap. 1)."""
    T = {}
    T['l'] = [(r**2 + a**2) / Dl, 1, 0, a / Dl]
    T['k'] = [(r**2 + a**2) / (2 * Sig), -Dl / (2 * Sig), 0, a / (2 * Sig)]
    T['m'] = [I * a * sn / (sp.sqrt(2) * zetb), 0, 1 / (sp.sqrt(2) * zetb), I / sn / (sp.sqrt(2) * zetb)]
    T['mb'] = [-I * a * sn / (sp.sqrt(2) * zet), 0, 1 / (sp.sqrt(2) * zet), -I / sn / (sp.sqrt(2) * zet)]
    c = {}
    c['rho'], c['rhob'] = -1 / zet, -1 / zetb
    c['mu'] = Dl / 2 * c['rho']**2 * c['rhob']
    c['mub'] = Dl / 2 * c['rhob']**2 * c['rho']
    c['gam'] = c['mu'] + (r - m) / 2 * c['rho'] * c['rhob']
    c['gamb'] = c['mub'] + (r - m) / 2 * c['rho'] * c['rhob']
    c['tau'] = -I * a * sn / sp.sqrt(2) * c['rho'] * c['rhob']
    c['taub'] = I * a * sn / sp.sqrt(2) * c['rho'] * c['rhob']
    c['pi'] = I * a * sn / sp.sqrt(2) * c['rho']**2
    c['pib'] = -I * a * sn / sp.sqrt(2) * c['rhob']**2
    c['bet'] = -cs / sn / (2 * sp.sqrt(2)) * c['rhob']
    c['betb'] = -cs / sn / (2 * sp.sqrt(2)) * c['rho']
    c['alp'] = c['pi'] - c['betb']
    c['alpb'] = c['pib'] - c['bet']
    c['eps'] = c['epsb'] = sp.Integer(0)
    c['Psi2'] = m * c['rho']**3
    T['c'] = c
    return T


def rotate(T, Ab, chi):
    """Class III rotation l' = A l, k' = k/A, m' = e^{i chi} m of a tetrad, with the transformation laws of Chap. 1."""
    D0, K0, d0, db0 = vec(T['l']), vec(T['k']), vec(T['m']), vec(T['mb'])
    ex, exb = sp.exp(I * chi), sp.exp(-I * chi)
    lnA = sp.log(Ab)
    c, n = T['c'], {}
    n['rho'], n['rhob'] = Ab * c['rho'], Ab * c['rhob']
    n['mu'], n['mub'] = c['mu'] / Ab, c['mub'] / Ab
    n['tau'], n['taub'] = ex * c['tau'], exb * c['taub']
    n['pi'], n['pib'] = exb * c['pi'], ex * c['pib']
    n['eps'] = Ab * (c['eps'] + D0(lnA) / 2 + I * D0(chi) / 2)
    n['epsb'] = Ab * (c['epsb'] + D0(lnA) / 2 - I * D0(chi) / 2)
    n['gam'] = (c['gam'] + K0(lnA) / 2 + I * K0(chi) / 2) / Ab
    n['gamb'] = (c['gamb'] + K0(lnA) / 2 - I * K0(chi) / 2) / Ab
    n['bet'] = ex * (c['bet'] + d0(lnA) / 2 + I * d0(chi) / 2)
    n['betb'] = exb * (c['betb'] + db0(lnA) / 2 - I * db0(chi) / 2)
    n['alp'] = exb * (c['alp'] + db0(lnA) / 2 + I * db0(chi) / 2)
    n['alpb'] = ex * (c['alpb'] + d0(lnA) / 2 - I * d0(chi) / 2)
    n['Psi2'] = c['Psi2']
    return {'l': [Ab * x for x in T['l']], 'k': [x / Ab for x in T['k']], 'm': [ex * x for x in T['m']], 'mb': [exb * x for x in T['mb']], 'c': n}


KIN = kinnersley()
A_rot = 1 + r / 7 + sp.cos(th) / 5                      # arbitrary boost and spin, functions of (r, theta)
chi_rot = r / 3 + sp.sin(th) / 2
ROT = rotate(KIN, A_rot, chi_rot)
for T in (KIN, ROT):
    for (u, v, val) in (('l', 'k', -1), ('m', 'mb', 1), ('l', 'l', 0), ('k', 'k', 0), ('m', 'm', 0), ('l', 'm', 0), ('k', 'm', 0)):
        assert sp.simplify(sum(g[A, B] * T[u][A] * T[v][B] for A in range(4) for B in range(4)) - val) == 0
E = sp.exp(-I * w * t + I * kk * ph)
random.seed(20261224)


def randfun():
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5))


PTS = [(mp.mpf('3.1'), mp.mpf('0.7')), (mp.mpf('2.3'), mp.mpf('2.1')), (mp.mpf('7.9'), mp.mpf('1.3'))]


def num(expr, pt):
    return mp.mpc(sp.N(expr.subs({t: sp.Rational(1, 3), ph: sp.Rational(2, 7)}).subs({r: sp.Float(str(pt[0]), 45), th: sp.Float(str(pt[1]), 45)}), 40))


def relres(lhs, rhs):
    out = 0
    for pt in PTS:
        L, R_ = num(lhs, pt), num(rhs, pt)
        assert abs(L) > mp.mpf(10)**(-12), "trivial test"
        out = max(out, abs(L - R_) / (abs(L) + abs(R_)))
    return out


# arbitrary potential, field, current (mu_0 = 1)
Apot = [E * randfun() for _ in range(4)]
F = sp.Matrix(4, 4, lambda A, B: sp.diff(Apot[B], X[A]) - sp.diff(Apot[A], X[B]))
Fup = gi * F * gi
jup = [sum(sp.diff(sqrtg * Fup[A, B], X[B]) for B in range(4)) / sqrtg for A in range(4)]     # j^a = nabla_b F^{ab}
jdn = [sum(g[A, B] * jup[B] for B in range(4)) for A in range(4)]


def em_objects(T):
    """Maxwell scalars, current components, decoupled operators and sources for the tetrad T (general spin coefficients)."""
    c = T['c']
    Dop, Kop, dop, dbop = vec(T['l']), vec(T['k']), vec(T['m']), vec(T['mb'])
    con = lambda u, v: sum(F[A, B] * u[A] * v[B] for A in range(4) for B in range(4) if u[A] != 0 and v[B] != 0)
    o = {'Dop': Dop, 'Kop': Kop, 'dop': dop, 'dbop': dbop}
    o['phi0'], o['phi2'] = con(T['l'], T['m']), con(T['mb'], T['k'])
    o['phi1'] = (con(T['l'], T['k']) + con(T['mb'], T['m'])) / 2
    o['Jl'], o['Jk'], o['Jm'], o['Jmb'] = [sum(jdn[A] * v[A] for A in range(4)) for v in (T['l'], T['k'], T['m'], T['mb'])]
    a1 = lambda H: Dop(H) + (-c['eps'] + c['epsb'] - 2 * c['rho'] - c['rhob']) * H
    a2 = lambda H: dop(H) + (-c['bet'] - c['alpb'] - 2 * c['tau'] + c['pib']) * H
    b1 = lambda H: Kop(H) + (c['gam'] - c['gamb'] + 2 * c['mu'] + c['mub']) * H
    b2 = lambda H: dbop(H) + (c['alp'] + c['betb'] + 2 * c['pi'] - c['taub']) * H
    o['O1'] = lambda G: a1(Kop(G) + (c['mu'] - 2 * c['gam']) * G) - a2(dbop(G) + (c['pi'] - 2 * c['alp']) * G)
    o['Om1'] = lambda G: b1(Dop(G) + (2 * c['eps'] - c['rho']) * G) - b2(dop(G) + (2 * c['bet'] - c['tau']) * G)
    o['S0'] = (a1(o['Jm']) - a2(o['Jl'])) / 2                    # S_{phi_0} j
    o['S2'] = -(b1(o['Jmb']) - b2(o['Jk'])) / 2                  # S_{phi_2} j
    o['blocks'] = (a1, a2, b1, b2)
    return o


EMK, EMR = em_objects(KIN), em_objects(ROT)
cK = KIN['c']
# B0: the two Maxwell equations used in the text (Chap. 2), with sources
r0 = 0
for T, O in ((KIN, EMK), (ROT, EMR)):
    c = T['c']
    r0 = max(r0, relres(O['Dop'](O['phi1']) - O['dbop'](O['phi0']), (c['pi'] - 2 * c['alp']) * O['phi0'] + 2 * c['rho'] * O['phi1'] - O['Jl'] / 2),
             relres(O['dop'](O['phi1']) - O['Kop'](O['phi0']), (c['mu'] - 2 * c['gam']) * O['phi0'] + 2 * c['tau'] * O['phi1'] - O['Jm'] / 2))
assert r0 < mp.mpf(10)**(-30), r0
ok("B0  Maxwell equations with current used in the text, for an arbitrary potential; Kinnersley and rotated tetrads (residual %s)" % mp.nstr(r0, 2))

r1 = max(relres(EMK['O1'](EMK['phi0']), EMK['S0']), relres(EMK['Om1'](EMK['phi2']), EMK['S2']))
r2 = max(relres(EMR['O1'](EMR['phi0']), EMR['S0']), relres(EMR['Om1'](EMR['phi2']), EMR['S2']))
assert r1 < mp.mpf(10)**(-28) and r2 < mp.mpf(10)**(-28), (r1, r2)
assert sp.simplify(ROT['c']['eps']) != 0
ok("B1  O_phi0 P_phi0 A = S_phi0 E_em A and O_phi2 P_phi2 A = S_phi2 E_em A for an arbitrary A: Kinnersley tetrad (%s), rotated tetrad with eps != 0 (%s)" % (mp.nstr(r1, 2), mp.nstr(r2, 2)))


def Teuk(s, G):
    return (((r**2 + a**2)**2 / Dl - a**2 * sn**2) * sp.diff(G, t, 2) + 4 * m * a * r / Dl * sp.diff(G, t, ph) + (a**2 / Dl - 1 / sn**2) * sp.diff(G, ph, 2)
            - Dl**(-s) * sp.diff(Dl**(s + 1) * sp.diff(G, r), r) - sp.diff(sn * sp.diff(G, th), th) / sn
            - 2 * s * (a * (r - m) / Dl + I * cs / sn**2) * sp.diff(G, ph) - 2 * s * (m * (r**2 - a**2) / Dl - r - I * a * cs) * sp.diff(G, t)
            + (s**2 * cs**2 / sn**2 - s) * G)


Kc = lambda G: (r**2 + a**2) * sp.diff(G, t) + a * sp.diff(G, ph)
Qc = lambda G: I * a * sn * sp.diff(G, t) + I / sn * sp.diff(G, ph)
Dn = lambda n, sgn: (lambda G: sp.diff(G, r) + sgn * Kc(G) / Dl + n * sp.diff(Dl, r) / Dl * G)
Ln = lambda n, sgn: (lambda G: sp.diff(G, th) + sgn * Qc(G) + n * cs / sn * G)
psi_t = E * randfun()
O1, Om1 = EMK['O1'], EMK['Om1']
red_p1 = -Dn(0, 1)(Dl * Dn(1, -1)(psi_t)) - Ln(0, 1)(Ln(1, -1)(psi_t)) + 2 * zetb * sp.diff(psi_t, t)
red_m1 = -Dl * Dn(0, -1)(Dn(0, 1)(psi_t)) - Ln(0, -1)(Ln(1, 1)(psi_t)) - 2 * zetb * sp.diff(psi_t, t)
r3 = max(relres(2 * Sig * O1(psi_t), red_p1), relres(2 * Sig * cK['rho']**(-2) * Om1(cK['rho']**2 * psi_t), red_m1))
r4 = max(relres(red_p1, Teuk(1, psi_t)), relres(red_m1, Teuk(-1, psi_t)))
assert r3 < mp.mpf(10)**(-28) and r4 < mp.mpf(10)**(-28), (r3, r4)
ok("B2  2 rho^2 O_phi0 = T_{+1} and 2 rho^2 varrho^-2 O_phi2 varrho^2 = T_{-1}, through the reduced forms (residuals %s, %s)" % (mp.nstr(r3, 2), mp.nstr(r4, 2)))
# intermediate formulas of the hand proof: radial and angular blocks for s = 1 and s = -1, expansions
a1, a2, b1, b2 = EMK['blocks']
Dop, Kop, dop, dbop = EMK['Dop'], EMK['Kop'], EMK['dop'], EMK['dbop']
ias = I * a * sn / zet
blk = [(a1(Kop(psi_t) + (cK['mu'] - 2 * cK['gam']) * psi_t),
        -(Dn(0, 1)(Dl * (Dn(1, -1)(psi_t) - psi_t / zet)) + Dl * (Dn(1, -1)(psi_t) - psi_t / zet) / zet) / (2 * Sig)),
       (a2(dbop(psi_t) + (cK['pi'] - 2 * cK['alp']) * psi_t),
        (Ln(0, 1)(Ln(1, -1)(psi_t) - ias * psi_t) + ias * (Ln(1, -1)(psi_t) - ias * psi_t)) / (2 * Sig)),
       (Dn(0, 1)(Dl * (Dn(1, -1)(psi_t) - psi_t / zet)) + Dl * (Dn(1, -1)(psi_t) - psi_t / zet) / zet, Dn(0, 1)(Dl * Dn(1, -1)(psi_t)) - 2 * Kc(psi_t) / zet),
       (Ln(0, 1)(Ln(1, -1)(psi_t) - ias * psi_t) + ias * (Ln(1, -1)(psi_t) - ias * psi_t), Ln(0, 1)(Ln(1, -1)(psi_t)) - 2 * ias * Qc(psi_t)),
       # s = -1, acting on psi/zeta^2
       (b1(Dop(psi_t / zet**2) - cK['rho'] * psi_t / zet**2), -(Dl * Dn(0, -1)(Dn(0, 1)(psi_t)) + 2 * Kc(psi_t) / zet) / (2 * Sig * zet**2)),
       (dop(psi_t / zet**2) + (2 * cK['bet'] - cK['tau']) * psi_t / zet**2, (Ln(1, 1)(psi_t) - ias * psi_t) / (sp.sqrt(2) * zetb * zet**2)),
       (b2(dop(psi_t / zet**2) + (2 * cK['bet'] - cK['tau']) * psi_t / zet**2), (Ln(0, -1)(Ln(1, 1)(psi_t)) + 2 * ias * Qc(psi_t)) / (2 * Sig * zet**2)),
       # expansions
       (Dn(0, 1)(Dl * Dn(1, -1)(psi_t)), sp.diff(Dl**2 * sp.diff(psi_t, r), r) / Dl - Kc(Kc(psi_t)) / Dl + 2 * (r - m) / Dl * Kc(psi_t) - 2 * r * sp.diff(psi_t, t) + 2 * psi_t),
       (Ln(0, 1)(Ln(1, -1)(psi_t)), sp.diff(sn * sp.diff(psi_t, th), th) / sn - Qc(Qc(psi_t)) + 2 * I * cs / sn**2 * sp.diff(psi_t, ph) - psi_t / sn**2),
       (Dl * Dn(0, -1)(Dn(0, 1)(psi_t)), Dl * sp.diff(psi_t, r, 2) - Kc(Kc(psi_t)) / Dl - 2 * (r - m) / Dl * Kc(psi_t) + 2 * r * sp.diff(psi_t, t)),
       (Ln(0, -1)(Ln(1, 1)(psi_t)), sp.diff(sn * sp.diff(psi_t, th), th) / sn - Qc(Qc(psi_t)) - 2 * I * cs / sn**2 * sp.diff(psi_t, ph) - psi_t / sn**2)]
r5 = max(relres(x, y) for x, y in blk)
assert r5 < mp.mpf(10)**(-28), r5
ok("B3  %d intermediate formulas of the hand proof of the reduced forms and of their expansions, s = 1 and s = -1 (residual %s)" % (len(blk), mp.nstr(r5, 2)))

# =====================================================================================================================
print("C. Kerr spacetime: gravitational case, operator identities S E = O P for an arbitrary h")
H = sp.zeros(4, 4)
for A in range(4):
    for B in range(A, 4):
        H[A, B] = H[B, A] = randfun()
h = E * H


def curvature(hh):
    """g_{ae} delta R^e_{bcd} = nabla_c deltaGamma_{abd} - nabla_d deltaGamma_{abc} and delta R_{bd}, for the perturbation hh."""
    dG = [[[(sp.diff(hh[A, B], X[C]) + sp.diff(hh[A, C], X[B]) - sp.diff(hh[B, C], X[A])) / 2 - sum(hh[A, e] * Gam[e][B][C] for e in range(4))
            for C in range(4)] for B in range(4)] for A in range(4)]              # delta Gamma_{a bc} (first index lowered)

    def nab(A, B, D, C):       # nabla_C deltaGamma_{A B D}, without the term that is symmetric in (C, D)
        return sp.diff(dG[A][B][D], X[C]) - sum(Gam[e][C][A] * dG[e][B][D] + Gam[e][C][B] * dG[A][e][D] for e in range(4))

    Xr = {}
    for A, B in itertools.product(range(4), repeat=2):
        for C in range(4):
            Xr[(A, B, C, C)] = sp.Integer(0)
            for D in range(C + 1, 4):
                v = nab(A, B, D, C) - nab(A, B, C, D)
                Xr[(A, B, C, D)] = v
                Xr[(A, B, D, C)] = -v
    dRic = sp.zeros(4, 4)
    for B in range(4):
        for D in range(B, 4):
            dRic[B, D] = dRic[D, B] = sum(gi[A, C] * Xr[(A, B, C, D)] for A in range(4) for C in range(4) if gi[A, C] != 0)
    return Xr, dRic


def con4(Xr, v1, v2, v3, v4):
    return sum(Xr[(A, B, C, D)] * v1[A] * v2[B] * v3[C] * v4[D] for A, B, C, D in itertools.product(range(4), repeat=4)
               if v1[A] != 0 and v2[B] != 0 and v3[C] != 0 and v4[D] != 0 and C != D)


def con2(dRic, v1, v2):
    return sum(dRic[B, D] * v1[B] * v2[D] for B in range(4) for D in range(4) if v1[B] != 0 and v2[D] != 0) / 2


Xr, dRic = curvature(h)
lv, kv, mv, mbv = KIN['l'], KIN['k'], KIN['m'], KIN['mb']
sy_fun = {'Psi0': con4(Xr, lv, mv, lv, mv), 'Psi4': con4(Xr, kv, mbv, kv, mbv),
          'P00': con2(dRic, lv, lv), 'P01': con2(dRic, lv, mv), 'P02': con2(dRic, mv, mv),
          'P22': con2(dRic, kv, kv), 'P21': con2(dRic, kv, mbv), 'P20': con2(dRic, mbv, mbv)}
print("     symbolic curvature perturbations: %.0f s" % (time.time() - T0), flush=True)
# numerical functions of (r, theta) at t = phi = 0 (all the quantities are proportional to exp(-i w t + i k phi))
mp.mp.dps = 50
nfK = {key: sp.lambdify((r, th), val.subs({t: 0, ph: 0}), 'mpmath') for key, val in sy_fun.items()}
NAMES = ('rho', 'rhob', 'mu', 'mub', 'gam', 'gamb', 'tau', 'taub', 'pi', 'pib', 'bet', 'betb', 'alp', 'alpb', 'eps', 'epsb', 'Psi2')
coefK = {nm: sp.lambdify((r, th), KIN['c'][nm], 'mpmath') for nm in NAMES}
coefR = {nm: sp.lambdify((r, th), ROT['c'][nm], 'mpmath') for nm in NAMES}
An = sp.lambdify((r, th), A_rot, 'mpmath')
chin = sp.lambdify((r, th), chi_rot, 'mpmath')
Sign = sp.lambdify((r, th), Sig, 'mpmath')
Dln = sp.lambdify((r, th), Dl, 'mpmath')
wn, kn, an, mn = mp.mpf(7) / 10, mp.mpf(2), mp.mpf(3) / 5, mp.mpf(1)
J = mp.mpc(0, 1)


def nD(f):
    return lambda rr, tt: ((rr**2 + an**2) * (-J * wn) + an * (J * kn)) / Dln(rr, tt) * f(rr, tt) + mp.diff(lambda x: f(x, tt), rr)


def nK(f):
    return lambda rr, tt: (((rr**2 + an**2) * (-J * wn) + an * (J * kn)) * f(rr, tt) - Dln(rr, tt) * mp.diff(lambda x: f(x, tt), rr)) / (2 * Sign(rr, tt))


def nd(f):
    return lambda rr, tt: ((J * an * mp.sin(tt) * (-J * wn) + J / mp.sin(tt) * (J * kn)) * f(rr, tt) + mp.diff(lambda x: f(rr, x), tt)) / (mp.sqrt(2) * (rr + J * an * mp.cos(tt)))


def ndb(f):
    return lambda rr, tt: ((-J * an * mp.sin(tt) * (-J * wn) - J / mp.sin(tt) * (J * kn)) * f(rr, tt) + mp.diff(lambda x: f(rr, x), tt)) / (mp.sqrt(2) * (rr - J * an * mp.cos(tt)))


def scal(fac, op):         # f -> fac * op(f), fac a function of (r, theta)
    def new(f):
        of = op(f)
        return lambda rr, tt: fac(rr, tt) * of(rr, tt)
    return new


def mult(fac, f):
    return lambda rr, tt: fac(rr, tt) * f(rr, tt)


OPS_K = (nD, nK, nd, ndb)
OPS_R = (scal(An, nD), scal(lambda rr, tt: 1 / An(rr, tt), nK), scal(lambda rr, tt: mp.exp(J * chin(rr, tt)), nd), scal(lambda rr, tt: mp.exp(-J * chin(rr, tt)), ndb))
bw = lambda b, s_: (lambda rr, tt: An(rr, tt)**b * mp.exp(J * s_ * chin(rr, tt)))          # factor A^b e^{i s chi}
nfR = {'Psi0': mult(bw(2, 2), nfK['Psi0']), 'Psi4': mult(bw(-2, -2), nfK['Psi4']),
       'P00': mult(bw(2, 0), nfK['P00']), 'P01': mult(bw(1, 1), nfK['P01']), 'P02': mult(bw(0, 2), nfK['P02']),
       'P22': mult(bw(-2, 0), nfK['P22']), 'P21': mult(bw(-1, -1), nfK['P21']), 'P20': mult(bw(0, -2), nfK['P20'])}


def identities(ops, coef, nf):
    """The two sides of (S_0 E h, O_0 P_0 h) and of (S_4 E h, O_4 P_4 h), with all the spin coefficients (epsilon included)."""
    oD, oK, od, odb = ops

    def plus(op, cf):
        def new(f):
            of = op(f)
            return lambda rr, tt: of(rr, tt) + sum(wgt * coef[nm](rr, tt) for nm, wgt in cf.items()) * f(rr, tt)
        return new

    def comb(*terms):
        return lambda rr, tt: sum(sg * f(rr, tt) for sg, f in terms)

    DA = {'eps': -3, 'epsb': 1, 'rho': -4, 'rhob': -1}
    dA = {'pib': 1, 'alpb': -1, 'bet': -3, 'tau': -4}
    src0 = comb((1, plus(oD, DA)(comb((1, plus(od, {'pib': 2, 'bet': -2})(nf['P01'])), (-1, plus(oD, {'eps': -2, 'epsb': 2, 'rhob': -1})(nf['P02']))))),
                (-1, plus(od, dA)(comb((1, plus(od, {'pib': 1, 'alpb': -2, 'bet': -2})(nf['P00'])), (-1, plus(oD, {'eps': -2, 'rhob': -2})(nf['P01']))))))
    lhs0 = comb((1, plus(oD, DA)(plus(oK, {'gam': -4, 'mu': 1})(nf['Psi0']))),
                (-1, plus(od, dA)(plus(odb, {'pi': 1, 'alp': -4})(nf['Psi0']))),
                (-3, lambda rr, tt: coef['Psi2'](rr, tt) * nf['Psi0'](rr, tt)))
    KA = {'gam': 3, 'gamb': -1, 'mu': 4, 'mub': 1}
    bA = {'taub': -1, 'betb': 1, 'alp': 3, 'pi': 4}
    src4 = comb((1, plus(oK, KA)(comb((1, plus(odb, {'taub': -2, 'alp': 2})(nf['P21'])), (-1, plus(oK, {'gam': 2, 'gamb': -2, 'mub': 1})(nf['P20']))))),
                (-1, plus(odb, bA)(comb((1, plus(odb, {'taub': -1, 'betb': 2, 'alp': 2})(nf['P22'])), (-1, plus(oK, {'gam': 2, 'mub': 2})(nf['P21']))))))
    lhs4 = comb((1, plus(oK, KA)(plus(oD, {'eps': 4, 'rho': -1})(nf['Psi4']))),
                (-1, plus(odb, bA)(plus(od, {'tau': -1, 'bet': 4})(nf['Psi4']))),
                (-3, lambda rr, tt: coef['Psi2'](rr, tt) * nf['Psi4'](rr, tt)))
    return lhs0, src0, lhs4, src4


resid = {}
for name, ops, coef, nf in (('Kinnersley tetrad', OPS_K, coefK, nfK), ('rotated tetrad (eps != 0)', OPS_R, coefR, nfR)):
    lhs0, src0, lhs4, src4 = identities(ops, coef, nf)
    res0, res4 = 0, 0
    for pt in PTS[:2]:
        L0, R0 = lhs0(*pt), src0(*pt)
        L4, R4 = lhs4(*pt), src4(*pt)
        assert abs(L0) > mp.mpf(10)**(-8) and abs(L4) > mp.mpf(10)**(-8)
        res0 = max(res0, abs(L0 - R0) / (abs(L0) + abs(R0)))
        res4 = max(res4, abs(L4 - R4) / (abs(L4) + abs(R4)))
        print("     %s, (r, theta) = (%s, %s): O_0 P_0 h = %s, S_0 E h = %s; O_4 P_4 h = %s, S_4 E h = %s"
              % (name, mp.nstr(pt[0], 3), mp.nstr(pt[1], 3), mp.nstr(L0, 10), mp.nstr(R0, 10), mp.nstr(L4, 10), mp.nstr(R4, 10)), flush=True)
    assert res0 < mp.mpf(10)**(-40) and res4 < mp.mpf(10)**(-40), (name, res0, res4)
    resid[name] = (res0, res4)
assert abs(coefR['eps'](*PTS[0])) > mp.mpf('0.01')
ok("C1  O_0 P_0 h = S_0 E h and O_4 P_4 h = S_4 E h for an arbitrary symmetric h on Kerr: Kinnersley tetrad (%s, %s), rotated tetrad (%s, %s)"
   % tuple(mp.nstr(x, 2) for x in resid['Kinnersley tetrad'] + resid['rotated tetrad (eps != 0)']))

# C2: pure gauge.  P_0 (Lie_xi g) = P_4 (Lie_xi g) = 0 for an arbitrary vector field xi, P_0 and P_4 being computed without the term
# h_{ae} R^e_{bcd} of delta(R_abcd), as allowed by Lemma "the operators P_0 and P_4 give the perturbed Weyl scalars"
xi = [E * randfun() for _ in range(4)]
xidn = [sum(g[A, B] * xi[B] for B in range(4)) for A in range(4)]
hg = sp.Matrix(4, 4, lambda A, B: sp.diff(xidn[B], X[A]) + sp.diff(xidn[A], X[B]) - 2 * sum(Gam[e][A][B] * xidn[e] for e in range(4)))
Xg, dRicg = curvature(hg)
mp.mp.dps = 40
gP0 = sp.lambdify((r, th), con4(Xg, lv, mv, lv, mv).subs({t: 0, ph: 0}), 'mpmath')
gP4 = sp.lambdify((r, th), con4(Xg, kv, mbv, kv, mbv).subs({t: 0, ph: 0}), 'mpmath')
gR = sp.lambdify((r, th), dRicg[1, 2].subs({t: 0, ph: 0}), 'mpmath')
vg = max(max(abs(gP0(*pt)), abs(gP4(*pt)), abs(gR(*pt))) for pt in PTS[:2])
hsize = abs(mp.mpc(sp.N(hg[1, 2].subs({t: 0, ph: 0, r: sp.Float('3.1', 45), th: sp.Float('0.7', 45)}), 40)))
assert vg < mp.mpf(10)**(-30) and hsize > mp.mpf('0.01'), (vg, hsize)
ok("C2  pure gauge: P_0 (Lie_xi g) = P_4 (Lie_xi g) = 0 and delta Ric [Lie_xi g] = 0 for an arbitrary vector field xi (largest value %s)" % mp.nstr(vg, 2))

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHK[0], time.time() - T0))
