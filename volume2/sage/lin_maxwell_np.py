#!/usr/bin/env python3
"""
Chapter 2 (lin) -- Maxwell equations in the Newman-Penrose formalism, derived formally
(no metric specified) with the machinery of npf_abstract.py.

Maxwell scalars:  phi0 = F(l, m),  phi1 = (1/2) [F(l, k) + F(mbar, m)],  phi2 = F(mbar, k).
Maxwell equations of Vol. 1:  dF = 0  and  nabla_mu F^{alpha mu} = mu0 j^alpha.
"""
import itertools
import sympy as sp
import npf_abstract as ab
from npf_abstract import S, Sb, G, Gup, eta, etainv, cidx, conj_map

k_, s_, r_, t_, e_, b_, a_, g_, p_, l_, m_, n_ = (S[n] for n in ['kap', 'sig', 'rho', 'tau', 'eps', 'bet', 'alp', 'gam', 'pi', 'lam', 'mu', 'nu'])
ph = [sp.Symbol('phi%d' % i) for i in range(3)]
phb = [sp.Symbol('phi%db' % i) for i in range(3)]
jsym = [sp.Symbol('j%d' % i) for i in range(4)]      # j_a = j(e_a), frame components of the current 1-form
mu0 = sp.Symbol('mu0')
fields = ph + phb
d = {c: {f: sp.Symbol('d%d_%s' % (c, f.name)) for f in fields} for c in range(4)}


def der(c, expr):
    expr = sp.sympify(expr)
    out = sum(sp.diff(expr, f) * d[c][f] for f in fields)
    return sp.expand(out)


F = sp.zeros(4, 4)


def setF(a, b, v):
    F[a, b] = v; F[b, a] = -v


setF(0, 2, ph[0]); setF(0, 3, phb[0]); setF(3, 1, ph[2]); setF(2, 1, phb[2])
setF(0, 1, ph[1] + phb[1]); setF(3, 2, ph[1] - phb[1])
assert sp.expand((F[0, 1] + F[3, 2]) / 2 - ph[1]) == 0


def nabF(c, a, b):
    """nabla_c F_{ab}"""
    return sp.expand(der(c, F[a, b]) - sum(Gup(f, a, c) * F[f, b] + Gup(f, b, c) * F[a, f] for f in range(4)))


# divergence: nabla^c F_{ac} - mu0 j_a = 0   [index-lowered form of nabla_mu F^{alpha mu} = mu0 j^alpha]
div = [sp.expand(sum(etainv[c, f] * nabF(f, a, c) for c in range(4) for f in range(4)) - mu0 * jsym[a]) for a in range(4)]
# dF = 0
cyc = {}
for (a, b, c) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
    cyc[(a, b, c)] = sp.expand(nabF(a, b, c) + nabF(b, c, a) + nabF(c, a, b))
basis = div + list(cyc.values())
names = ['div0', 'div1', 'div2', 'div3'] + ['cyc%d%d%d' % k for k in cyc]

D = lambda f: d[0][f]; Dk = lambda f: d[1][f]; dl = lambda f: d[2][f]; dlb = lambda f: d[3][f]
hand = {
    1: D(ph[1]) - dlb(ph[0]) - ((p_ - 2 * a_) * ph[0] + 2 * r_ * ph[1] - k_ * ph[2]),
    2: D(ph[2]) - dlb(ph[1]) - (-l_ * ph[0] + 2 * p_ * ph[1] + (r_ - 2 * e_) * ph[2]),
    3: dl(ph[1]) - Dk(ph[0]) - ((m_ - 2 * g_) * ph[0] + 2 * t_ * ph[1] - s_ * ph[2]),
    4: dl(ph[2]) - Dk(ph[1]) - (-n_ * ph[0] + 2 * m_ * ph[1] + (t_ - 2 * b_) * ph[2]),
}
cs = sp.symbols('c0:8')
for name, h in hand.items():
    expr = sp.expand(h - sum(c * bq for c, bq in zip(cs, basis)))
    # all coefficients of the monomials in the field symbols / derivative symbols / currents must vanish,
    # except the current terms, which give the source
    syms = fields + [d[c][f] for c in range(4) for f in fields]
    eqs = []
    poly = sp.Poly(expr, *syms)
    for mon, coef in poly.terms():
        if any(mon):
            eqs.append(coef)
    sol = sp.solve(eqs, cs, dict=True)
    assert len(sol) == 1, (name, sol)
    sol = sol[0]
    rest = sp.expand(expr.xreplace(sol).xreplace({c: 0 for c in cs}))
    comb = {nm: sol.get(c, c) for nm, c in zip(names, cs) if sol.get(c, c) != 0}
    # rest = hand - combination = + sum c_a mu0 j_a  (since div contains - mu0 j_a)  => hand_vacuum_form = source
    print("Maxwell (%d) = combination %s ; with sources:  LHS - RHS = %s" % (name, comb, sp.factor(rest)))
    assert all(v.free_symbols == set() for v in comb.values())
    assert rest.free_symbols <= set(jsym) | {mu0}
# energy-momentum tensor components: T_ab = (1/mu0) (F_{ac} F_b^c - 1/4 g_ab F_cd F^cd)
Fup = etainv * F * etainv.T
F2 = sp.expand(sum(F[a, b] * Fup[a, b] for a in range(4) for b in range(4)))
T = sp.zeros(4, 4)
for a in range(4):
    for b in range(4):
        T[a, b] = sp.expand(sum(F[a, c] * F[b, f] * etainv[c, f] for c in range(4) for f in range(4)) - eta[a, b] * F2 / 4)
print("mu0 T(l,l) =", sp.factor(T[0, 0]), "; mu0 T(k,k) =", sp.factor(T[1, 1]), "; mu0 T(l,k) =", sp.factor(T[0, 1]),
      "; mu0 T(m,mbar) =", sp.factor(T[2, 3]), "; mu0 T(l,m) =", sp.factor(T[0, 2]), "; mu0 T(m,m) =", sp.factor(T[2, 2]),
      "; mu0 T(k,m) =", sp.factor(T[1, 2]))
print("F_ab F^ab =", sp.factor(F2), "; trace of T:", sp.expand(sum(etainv[a, b] * T[a, b] for a in range(4) for b in range(4))))
assert sp.expand(T[0, 0] - 2 * ph[0] * phb[0]) == 0 and sp.expand(T[1, 1] - 2 * ph[2] * phb[2]) == 0
assert sp.expand(T[0, 1] - 2 * ph[1] * phb[1]) == 0 and sp.expand(T[2, 3] - 2 * ph[1] * phb[1]) == 0
assert sp.expand(T[0, 2] - 2 * ph[0] * phb[1]) == 0 and sp.expand(T[2, 2] - 2 * ph[0] * phb[2]) == 0
assert sp.expand(T[1, 2] - 2 * ph[1] * phb[2]) == 0
print("ALL CHECKS PASSED")
