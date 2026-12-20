#!/usr/bin/env python3
"""
Chapter 5 (stb): threshold mode of the Gregory-Laflamme instability of the five-dimensional black string.

  1. linearized Ricci tensor of  g_Schw + dz^2 + eps cos(kz) [A dt^2 + B dr^2 + K r^2 dOmega^2]
  2. reduction: trace condition, first-order relations, second-order equation for K
  3. regular solution at the horizon, critical wave number k_c (m = 1)
"""
import time
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

T0 = time.time()
t, r, th, ph, z, eps, k, m = sp.symbols('t r theta phi z epsilon k m', positive=True)
A, B, K = [sp.Function(n)(r) for n in 'ABK']
f = 1 - 2 * m / r
X = [t, r, th, ph, z]
c = sp.cos(k * z)
g = sp.diag(-f + eps * c * A, 1 / f + eps * c * B, r**2 * (1 + eps * c * K), r**2 * sp.sin(th)**2 * (1 + eps * c * K), 1)
ginv = g.inv()
n = 5
Gam = [[[sum(ginv[a, d] * (sp.diff(g[d, b], X[cc]) + sp.diff(g[d, cc], X[b]) - sp.diff(g[b, cc], X[d])) for d in range(n)) / 2
         for cc in range(n)] for b in range(n)] for a in range(n)]


def ricci(b, d):
    e = 0
    for a in range(n):
        e += sp.diff(Gam[a][b][d], X[a]) - sp.diff(Gam[a][b][a], X[d])
        for l in range(n):
            e += Gam[a][a][l] * Gam[l][b][d] - Gam[a][d][l] * Gam[l][b][a]
    return e


print("1. linearized Ricci tensor (5D)")
dR = {}
for b in range(n):
    for d in range(b, n):
        R = ricci(b, d)
        assert sp.simplify(R.subs(eps, 0)) == 0                               # the background is Ricci-flat
        dR[(b, d)] = sp.simplify(sp.diff(R, eps).subs(eps, 0))
nonzero = sorted(kk for kk, v in dR.items() if v != 0)
assert nonzero == [(0, 0), (1, 1), (1, 4), (2, 2), (3, 3), (4, 4)], nonzero
assert sp.simplify(dR[(3, 3)] - sp.sin(th)**2 * dR[(2, 2)]) == 0
Ett, Err, Ethth, Ezz = [sp.simplify(dR[q] / c) for q in ((0, 0), (1, 1), (2, 2), (4, 4))]
Erz = sp.simplify(dR[(1, 4)] / sp.sin(k * z))
assert all(not e.has(z) for e in (Ett, Err, Ethth, Ezz, Erz))
# zz: trace condition
assert sp.simplify(Ezz - k**2 * (-A / f + f * B + 2 * K) / 2) == 0          # delta R_zz = (k^2/2) cos(kz) g^{mu nu} h_{mu nu}
print("   non-vanishing components: tt, rr, rz, thth, phph, zz;  zz <=> -A/f + f B + 2K = 0: OK")

# four-dimensional interpretation: delta R^(5)_{mu nu} = cos(kz) [ delta R^(4)_{mu nu} + (k^2/2) h_{mu nu} ], and the rz component is the divergence
for e, hcomp in ((Ett, A), (Err, B), (Ethth, r**2 * K)):
    assert sp.simplify(e - e.subs(k, 0) - k**2 * hcomp / 2) == 0
g4 = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
g4i = g4.inv()
h4 = sp.diag(A, B, r**2 * K, r**2 * sp.sin(th)**2 * K)
X4 = [t, r, th, ph]
G4 = [[[sum(g4i[a, d] * (sp.diff(g4[d, b], X4[cc]) + sp.diff(g4[d, cc], X4[b]) - sp.diff(g4[b, cc], X4[d])) for d in range(4)) / 2
        for cc in range(4)] for b in range(4)] for a in range(4)]
def div_h(nu):          # nabla^mu h_{mu nu}
    tot = 0
    for mu in range(4):
        cov = sp.diff(h4[mu, nu], X4[mu]) - sum(G4[l][mu][mu] * h4[l, nu] + G4[l][mu][nu] * h4[mu, l] for l in range(4))
        tot += g4i[mu, mu] * cov
    return sp.simplify(tot)
assert div_h(0) == 0 and div_h(2) == 0 and div_h(3) == 0
tr = -A / f + f * B + 2 * K
assert sp.simplify(Erz + k / 2 * (div_h(1) - sp.diff(tr, r))) == 0
print("   4D form: delta R^(4) + (k^2/2) h;  rz component = -(k/2) [ (div h)_r - d_r (tr h) ]: OK")
# an additional term C(r) (dt dr + dr dt) cos(kz) contributes to delta R_tr by (k^2/2) C cos(kz) (and to delta R_tz only)
Cf = sp.Function('C')(r)
g_save, ginv_save, Gam_save = g, ginv, Gam
g = sp.Matrix(5, 5, lambda i, j: 0)
for i in range(5):
    g[i, i] = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2, 1)[i, i]
g[0, 1] = g[1, 0] = eps * c * Cf
ginv = g.inv()
Gam = [[[sum(ginv[a, d] * (sp.diff(g[d, b], X[cc]) + sp.diff(g[d, cc], X[b]) - sp.diff(g[b, cc], X[d])) for d in range(n)) / 2
         for cc in range(n)] for b in range(n)] for a in range(n)]
dRC = {(b, d): sp.simplify(sp.diff(ricci(b, d), eps).subs(eps, 0)) for b in range(n) for d in range(b, n)}
assert sorted(kk for kk, v in dRC.items() if v != 0) == [(0, 1), (0, 4)]
assert sp.simplify(dRC[(0, 1)] - k**2 * Cf * c / 2) == 0
g, ginv, Gam = g_save, ginv_save, Gam_save
print("   term C(r) dt dr: delta R_tr = (k^2/2) C cos(kz), delta R_tz != 0, other components unchanged: OK")

print("2. reduction")
bf = sp.Function('b')(r)
sub = {A: f * (bf + 2 * K), B: bf / f}
S = lambda e: sp.simplify(e.subs(sub).doit())
assert S(Ezz) == 0
# rz component: b' = 2[(r-3m)K - (r-m)b] / (r(r-2m))
bprime = 2 * ((r - 3 * m) * K - (r - m) * bf) / (r * (r - 2 * m))
assert sp.simplify(S(Erz).subs(sp.Derivative(bf, r), bprime)) == 0
assert sp.diff(S(Erz), sp.Derivative(bf, r)) != 0 and not S(Erz).has(sp.Derivative(K, r))
# rr component, after elimination of b' and b'': 2r(r-3m)K' = k^2 r^3 b + 2(6m-r)K + 2(r-2m)b
def elim_b(e):
    e = S(e)
    e = e.subs(sp.Derivative(bf, (r, 2)), sp.diff(bprime, r)).subs(sp.Derivative(bf, r), bprime)
    return sp.simplify(e.subs(sp.Derivative(bf, r), bprime))
Rrr = elim_b(Err)
rel = 2 * r * (r - 3 * m) * sp.diff(K, r) - (k**2 * r**3 * bf + 2 * (6 * m - r) * K + 2 * (r - 2 * m) * bf)
ratio = sp.simplify(Rrr / rel)
assert not ratio.has(K) and not ratio.has(bf) and ratio != 0
b_of_K = (2 * r * (r - 3 * m) * sp.diff(K, r) - 2 * (6 * m - r) * K) / (k**2 * r**3 + 2 * (r - 2 * m))
assert sp.simplify(rel.subs(bf, b_of_K)) == 0
# second-order equation for K
Pc = 2 * (k**2 * r**3 * (r - m) + 4 * (r - 2 * m)**2) / (r * (r - 2 * m) * (k**2 * r**3 + 2 * (r - 2 * m)))
Qc = -k**2 * r * (k**2 * r**3 + 4 * (r - 4 * m)) / ((r - 2 * m) * (k**2 * r**3 + 2 * (r - 2 * m)))
Kpp = -Pc * sp.diff(K, r) - Qc * K
ode = sp.diff(b_of_K, r) - bprime.subs(bf, b_of_K)
assert sp.simplify(ode.subs(sp.Derivative(K, (r, 2)), Kpp)) == 0
# all the components of the linearized Ricci tensor vanish on the solutions of the K equation
def on_shell(e):
    e = e.subs(A, f * (b_of_K + 2 * K)).subs(B, b_of_K / f).doit()
    for _ in range(3):
        e = e.subs(sp.Derivative(K, (r, 4)), sp.diff(Kpp, r, 2)).subs(sp.Derivative(K, (r, 3)), sp.diff(Kpp, r)).subs(sp.Derivative(K, (r, 2)), Kpp)
        e = e.doit()
    return sp.simplify(e)
for name, e in (('tt', Ett), ('rr', Err), ('thth', Ethth), ('rz', Erz), ('zz', Ezz)):
    assert on_shell(e) == 0, name
print("   b' relation, rr relation, K'' + P K' + Q K = 0; all components vanish on its solutions: OK")
# singular point r = 2m: exponents 0, 0; regular solution: K'(2m)/K(2m) = (2 k^2 m^2 - 2)/m ... computed below
p0 = sp.limit(Pc * (r - 2 * m), r, 2 * m)
q0 = sp.limit(Qc * (r - 2 * m)**2, r, 2 * m)
q1 = sp.limit(Qc * (r - 2 * m), r, 2 * m)
assert p0 == 1 and q0 == 0
slope = sp.simplify(-q1 / p0)                                                  # K'(2m) for K(2m) = 1
assert sp.simplify(slope - (2 * k**2 * m**2 - 2) / m) == 0
assert sp.simplify(b_of_K.subs(sp.Derivative(K, r), slope * K).subs(r, 2 * m) + K.subs(r, 2 * m)) == 0     # b(2m) = -K(2m)
print("   regular solution at the horizon: K'(2m) = 2(k^2 m^2 - 1) K(2m)/m, b(2m) = -K(2m): OK")

print("3. critical wave number (m = 1)")
Pn = sp.lambdify((r, k), Pc.subs(m, 1))
Qn = sp.lambdify((r, k), Qc.subs(m, 1))
x = sp.symbols('x')


def shoot(kv, r_end):
    # three-term Frobenius expansion K = 1 + c1 x + c2 x^2, x = r - 2
    Px = sp.series(Pc.subs({m: 1, k: sp.Float(kv, 30), r: 2 + x}) * x, x, 0, 3).removeO()
    Qx = sp.series(Qc.subs({m: 1, k: sp.Float(kv, 30), r: 2 + x}) * x**2, x, 0, 4).removeO()
    p = [Px.coeff(x, j) for j in range(3)]
    q = [Qx.coeff(x, j) for j in range(4)]
    c1 = -q[1] / p[0]
    c2 = -(p[1] * c1 + q[1] * c1 + q[2]) / (2 + 2 * p[0])
    e = 1e-3
    y0 = [float(1 + c1 * e + c2 * e**2), float(c1 + 2 * c2 * e)]
    sol = solve_ivp(lambda rr, y: [y[1], -Pn(rr, kv) * y[1] - Qn(rr, kv) * y[0]], [2 + e, r_end], y0, rtol=1e-11, atol=1e-13, method='DOP853')
    return sol.y[0, -1] * np.exp(-kv * r_end), sol


vals = [brentq(lambda kv: shoot(kv, re)[0], 0.40, 0.48, xtol=1e-10) for re in (40.0, 60.0, 80.0)]
kc = vals[-1]
assert max(vals) - min(vals) < 1e-6 and abs(kc - 0.438) < 1e-3
scan = np.concatenate([np.arange(0.03, 0.4, 0.01), np.arange(0.4, 0.5, 0.005), np.arange(0.5, 4.001, 0.035)])
signs = np.sign([shoot(kv, 30.0 if kv > 1 else 60.0)[0] for kv in scan])
assert np.sum(signs[1:] != signs[:-1]) == 1 and signs[0] < 0 and signs[-1] > 0
val, sol = shoot(kc, 60.0)
assert np.all(sol.y[0][sol.t < 40] > 0)                                         # no node
print("   scan of %d values of k m in [0.03, 4]: a single change of sign" % len(scan))
print("   k_c m = %.6f (r_end = 40, 60, 80: %.7f, %.7f, %.7f);  k_c r_h = %.5f;  -k_c^2 m^2 = %.5f;  K has no zero"
      % (kc, vals[0], vals[1], vals[2], 2 * kc, -kc**2))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
