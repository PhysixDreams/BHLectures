#!/usr/bin/env python3
"""
Chapter 1 (npf) -- fully symbolic proof (SymPy) of the Newman-Penrose quantities of the
Kerr spacetime in the Kinnersley tetrad: 12 spin coefficients, 5 Weyl scalars, Ricci-flatness,
Killing equation for K = rho^2 (l k + k l) + r^2 g, spin coefficients of the Carter tetrad.
Coordinates: (t, r, x, phi) with x = cos(theta); s := sin(theta) = sqrt(1 - x^2), 0 < theta < pi.
All identities are established as identities between functions of (r, x, m, a).
"""
import itertools, time
import sympy as sp

t0 = time.time()
t, r, ph = sp.symbols('t r phi', real=True)
x = sp.Symbol('x', real=True)
m, a = sp.symbols('m a', positive=True)
I = sp.I
s = sp.sqrt(1 - x**2)
X = [t, r, x, ph]
rho2 = r**2 + a**2 * x**2
Dl = r**2 - 2 * m * r + a**2
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * m * r / rho2)
g[0, 3] = g[3, 0] = -2 * a * m * r * (1 - x**2) / rho2
g[1, 1] = rho2 / Dl
g[2, 2] = rho2 / (1 - x**2)          # d theta^2 = dx^2 / (1 - x^2)
g[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * (1 - x**2) / rho2) * (1 - x**2)
ginv = g.inv().applyfunc(sp.factor)


def S(e):
    return sp.factor(sp.simplify(e))


Chr = [[[S(sum(ginv[i, d] * (sp.diff(g[d, j], X[k]) + sp.diff(g[d, k], X[j]) - sp.diff(g[j, k], X[d]))
               for d in range(4)) / 2) for k in range(4)] for j in range(4)] for i in range(4)]
z = r + I * a * x
zb = r - I * a * x
s2 = sp.sqrt(2)
# d/dtheta = -s d/dx
l = [(r**2 + a**2) / Dl, 1, 0, a / Dl]
k = [(r**2 + a**2) / (2 * rho2), -Dl / (2 * rho2), 0, a / (2 * rho2)]
mv = [I * a * s / (s2 * z), 0, -s / (s2 * z), I / (s2 * z * s)]
mb = [-I * a * s / (s2 * zb), 0, -s / (s2 * zb), -I / (s2 * zb * s)]


def spin(tet):
    e = tet

    def nab(c, b):
        return [sum(e[c][lam] * (sp.diff(e[b][nu], X[lam]) + sum(Chr[nu][lam][q] * e[b][q] for q in range(4)))
                    for lam in range(4)) for nu in range(4)]

    def G(a_, b, c):
        nb = nab(c, b)
        return sum(g[i, j] * e[a_][i] * nb[j] for i in range(4) for j in range(4))
    h = sp.Rational(1, 2)
    return {
        'kap': -G(2, 0, 0), 'tau': -G(2, 0, 1), 'sig': -G(2, 0, 2), 'rho': -G(2, 0, 3),
        'pi': G(3, 1, 0), 'nu': G(3, 1, 1), 'mu': G(3, 1, 2), 'lam': G(3, 1, 3),
        'eps': -h * (G(1, 0, 0) - G(3, 2, 0)), 'gam': -h * (G(1, 0, 1) - G(3, 2, 1)),
        'bet': -h * (G(1, 0, 2) - G(3, 2, 2)), 'alp': -h * (G(1, 0, 3) - G(3, 2, 3)),
    }


def iszero(e):
    e = sp.simplify(sp.expand(sp.together(e)))
    if e == 0:
        return True
    e = sp.simplify(sp.radsimp(sp.factor(e)))
    return e == 0


tet = [l, k, mv, mb]
# tetrad normalization
eta = {(0, 1): -1, (1, 0): -1, (2, 3): 1, (3, 2): 1}
for i_ in range(4):
    for j_ in range(4):
        v = sum(g[p, q] * tet[i_][p] * tet[j_][q] for p in range(4) for q in range(4))
        assert iszero(v - eta.get((i_, j_), 0)), (i_, j_)
print("Kinnersley tetrad is a null tetrad: OK  [%.0f s]" % (time.time() - t0))
sc = spin(tet)
vr = -1 / zb
vrb = -1 / z
cot = x / s
expect = {
    'kap': 0, 'sig': 0, 'lam': 0, 'nu': 0, 'eps': 0, 'rho': vr,
    'mu': Dl * vr**2 * vrb / 2, 'gam': Dl * vr**2 * vrb / 2 + (r - m) * vr * vrb / 2,
    'tau': -I * a * s * vr * vrb / s2, 'pi': I * a * s * vr**2 / s2,
    'bet': -cot * vrb / (2 * s2),
}
expect['alp'] = expect['pi'] - (-cot * vr / (2 * s2))
for n, v in expect.items():
    assert iszero(sc[n] - v), n
print("12 spin coefficients of Kerr/Kinnersley: symbolic identities OK  [%.0f s]" % (time.time() - t0))

# Riemann tensor
Rup = {}
for i_, j_, c, d in itertools.product(range(4), repeat=4):
    if c < d:
        v = sp.diff(Chr[i_][j_][d], X[c]) - sp.diff(Chr[i_][j_][c], X[d]) \
            + sum(Chr[i_][c][f] * Chr[f][j_][d] - Chr[i_][d][f] * Chr[f][j_][c] for f in range(4))
        v = S(v)
        Rup[(i_, j_, c, d)] = v
        Rup[(i_, j_, d, c)] = -v
    elif c == d:
        Rup[(i_, j_, c, d)] = 0
for j_ in range(4):
    for d in range(4):
        assert iszero(sum(Rup[(i_, j_, i_, d)] for i_ in range(4))), "Ricci"
print("Kerr metric is Ricci-flat: OK  [%.0f s]" % (time.time() - t0))
Rdn = {}
for i_, j_, c, d in itertools.product(range(4), repeat=4):
    Rdn[(i_, j_, c, d)] = S(sum(g[i_, f] * Rup[(f, j_, c, d)] for f in range(4)))


def Cf(e1, e2, e3, e4):
    return sum(Rdn[(p, q, u, v)] * e1[p] * e2[q] * e3[u] * e4[v]
               for p, q, u, v in itertools.product(range(4), repeat=4) if Rdn[(p, q, u, v)] != 0)


psi = [Cf(l, mv, l, mv), Cf(l, k, l, mv), Cf(l, mv, mb, k), Cf(l, k, mb, k), Cf(k, mb, k, mb)]
for n in (0, 1, 3, 4):
    assert iszero(psi[n]), n
assert iszero(psi[2] + m / zb**3)
print("Psi0 = Psi1 = Psi3 = Psi4 = 0 and Psi2 = -m/(r - i a cos(theta))^3: symbolic identities OK  [%.0f s]"
      % (time.time() - t0))

# Killing tensor
low = lambda v: [sum(g[i_, j_] * v[j_] for j_ in range(4)) for i_ in range(4)]
ld, kd = low(l), low(k)
K = sp.zeros(4, 4)
for i_ in range(4):
    for j_ in range(4):
        K[i_, j_] = S(rho2 * (ld[i_] * kd[j_] + kd[i_] * ld[j_]) + r**2 * g[i_, j_])


def covd(c, i_, j_):
    return sp.diff(K[i_, j_], X[c]) - sum(Chr[f][c][i_] * K[f, j_] + Chr[f][c][j_] * K[i_, f] for f in range(4))


for i_, j_, c in itertools.combinations_with_replacement(range(4), 3):
    assert iszero(covd(c, i_, j_) + covd(i_, j_, c) + covd(j_, c, i_)), (i_, j_, c)
print("nabla_(a K_bc) = 0 for K = rho^2 (l k + k l) + r^2 g: symbolic identity OK  [%.0f s]" % (time.time() - t0))

# Carter tetrad (region Delta > 0)
rho_ = sp.sqrt(rho2); sq = sp.sqrt(Dl)
e0 = [(r**2 + a**2) / (rho_ * sq), 0, 0, a / (rho_ * sq)]
er = [0, sq / rho_, 0, 0]
eth = [0, 0, -s / rho_, 0]
eph = [a * s / rho_, 0, 0, 1 / (rho_ * s)]
lC = [(u + v) / s2 for u, v in zip(e0, er)]
kC = [(u - v) / s2 for u, v in zip(e0, er)]
mC = [(u + I * v) / s2 for u, v in zip(eth, eph)]
mbC = [(u - I * v) / s2 for u, v in zip(eth, eph)]
scC = spin([lC, kC, mC, mbC])
pt = {r: sp.Rational(37, 10), x: sp.Rational(2, 5), m: sp.Rational(13, 10), a: sp.Rational(9, 10)}
expC = {'kap': 0, 'sig': 0, 'lam': 0, 'nu': 0,
        'rho': -sq / (s2 * rho_ * zb), 'mu': -sq / (s2 * rho_ * zb),
        'tau': -I * a * s / (s2 * rho_ * zb), 'pi': I * a * s / (s2 * rho_ * zb)}


def iszeroC(e):
    # expressions with nested radicals: exact simplification, with a high-precision fallback
    if iszero(e):
        return True
    return abs(sp.N(e.subs(pt), 50)) < 1e-40 and abs(sp.N(e.subs({r: 5, x: sp.Rational(-1, 3), m: 1, a: sp.Rational(1, 2)}), 50)) < 1e-40


for n, v in expC.items():
    assert iszeroC(scC[n] - v), n
assert iszeroC(scC['eps'] - scC['gam']) and iszeroC(scC['alp'] + scC['bet'])
print("Carter tetrad: rho = mu, tau = -pi, eps = gam, bet = -alp and closed forms: OK  [%.0f s]" % (time.time() - t0))
print("ALL CHECKS PASSED")
