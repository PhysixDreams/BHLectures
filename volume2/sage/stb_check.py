#!/usr/bin/env python3
"""
Chapter 5 (stb): stability of the Schwarzschild black hole -- symbolic and numerical checks (m = 1 in the numerics).

  1. multiplier identities (Morawetz and Lagrangian) for -psi_tt + psi_xx - V psi = 0
  2. Morawetz weight for g = 1 - 3m/r and the Regge-Wheeler potentials: closed form and positivity
  3. red-shift identity for Lambda = (psi_x - psi_t)/f
  4. static solutions, the auxiliary field zeta and the bound on the L^2 norm
  5. numerical evolution: energy conservation, uniform bounds, Morawetz identity, red-shift bound, local decay
"""
import time
import numpy as np
import sympy as sp
from scipy.special import lambertw
from scipy.linalg import solve_banded

T0 = time.time()
# ----------------------------------------------------------------------------------------------
print("1. multiplier identities")
t, x = sp.symbols('t x')
psi = sp.Function('psi')(t, x)
g, V, chi = sp.Function('g')(x), sp.Function('V')(x), sp.Function('chi')(x)
box = -sp.diff(psi, t, 2) + sp.diff(psi, x, 2) - V * psi
pt, px = sp.diff(psi, t), sp.diff(psi, x)
# Morawetz: box * (g psi_x + g' psi / 2) = -d_t P + d_x F - [ g' psi_x^2 - (g V'/2 + g'''/4) psi^2 ]
P = g * pt * px + sp.diff(g, x) * psi * pt / 2
F = g * (pt**2 + px**2) / 2 - g * V * psi**2 / 2 + sp.diff(g, x) * psi * px / 2 - sp.diff(g, x, 2) * psi**2 / 4
bulk = sp.diff(g, x) * px**2 - (g * sp.diff(V, x) / 2 + sp.diff(g, x, 3) / 4) * psi**2
assert sp.expand(box * (g * px + sp.diff(g, x) * psi / 2) - (-sp.diff(P, t) + sp.diff(F, x) - bulk)) == 0
# Lagrangian: box * chi psi = -d_t(chi psi psi_t) + d_x(chi psi psi_x - chi' psi^2/2) + chi psi_t^2 - chi psi_x^2 - chi V psi^2 + chi'' psi^2/2
assert sp.expand(box * chi * psi - (-sp.diff(chi * psi * pt, t) + sp.diff(chi * psi * px - sp.diff(chi, x) * psi**2 / 2, x)
                                     + chi * pt**2 - chi * px**2 - chi * V * psi**2 + sp.diff(chi, x, 2) * psi**2 / 2)) == 0
# energy: box * psi_t = -d_t e + d_x(psi_t psi_x)
e_dens = (pt**2 + px**2 + V * psi**2) / 2
assert sp.expand(box * pt - (-sp.diff(e_dens, t) + sp.diff(pt * px, x))) == 0
print("   OK")

# ----------------------------------------------------------------------------------------------
print("2. Morawetz weight")
r, m, L, s = sp.symbols('r m L s', positive=True)
f = 1 - 2 * m / r
dx = lambda e: f * sp.diff(e, r)                      # d/dx = f d/dr
gr = 1 - 3 * m / r
Vs = f * (L / r**2 + 2 * m * (1 - s**2) / r**3)
assert sp.simplify(dx(gr) - 3 * m * f / r**2) == 0
assert sp.simplify(dx(dx(dx(gr))) - 3 * m * f * (6 * r**2 - 40 * m * r + 60 * m**2) / r**6) == 0
w = sp.simplify(-(gr * dx(Vs) / 2 + dx(dx(dx(gr))) / 4))
bracket = L * r * (r - 3 * m)**2 + m * (1 - s**2) * (r - 3 * m) * (3 * r - 8 * m) - sp.Rational(3, 4) * m * (6 * r**2 - 40 * m * r + 60 * m**2)
assert sp.simplify(w - f * bracket / r**6) == 0
# positivity for l >= max(s, 1): the bracket increases with L; at L = L_min it is a cubic polynomial, positive on [2m, infinity)
y = sp.symbols('y', real=True)                        # y = r/m
for (ss, Lmin, target, minval) in ((0, 2, 2 * y**3 - sp.Rational(27, 2) * y**2 + 31 * y - 21, 3),
                                   (1, 2, 2 * y**3 - sp.Rational(33, 2) * y**2 + 48 * y - 45, 1),
                                   (2, 6, 6 * y**3 - sp.Rational(99, 2) * y**2 + 135 * y - 117, 3)):
    pol = sp.expand(bracket.subs({s: ss, L: Lmin, r: y * m}) / m**3)
    assert sp.expand(pol - target) == 0
    assert pol.subs(y, 2) == minval and pol.subs(y, 3) == sp.Rational(9, 2)
    crit = sp.solve(sp.diff(pol, y), y)
    crit = [c for c in crit if c.is_real and c > 2]
    assert all(pol.subs(y, c) > 0 for c in crit) and sp.limit(pol, y, sp.oo) == sp.oo
    assert min([pol.subs(y, 2)] + [pol.subs(y, c) for c in crit]) == minval          # minimum on [2, oo) attained at r = 2m
    if ss < 2:
        assert sp.discriminant(sp.diff(pol, y), y) < 0                                 # monotonic
    else:
        assert sorted(crit) == [sp.Rational(5, 2), 3]
# scalar l = 0: the bracket is negative at large r
assert sp.expand(bracket.subs({s: 0, L: 0, r: y * m}) / m**3 - (-sp.Rational(3, 2) * y**2 + 13 * y - 21)) == 0
# g_x^2 <= (9/4) f/r^2 * (m^2 f / r^2) <= (9/16) f / r^2
assert sp.simplify(dx(gr)**2 - 9 * (f / r**2) * (m**2 * f / r**2)) == 0
yy = np.linspace(2.0, 60.0, 5801)
for ss in (0, 1, 2):
    for ll in range(max(ss, 1), 41):
        Lv = ll * (ll + 1)
        assert np.all(Lv * yy * (yy - 3)**2 + (1 - ss**2) * (yy - 3) * (3 * yy - 8) - 0.75 * (6 * yy**2 - 40 * yy + 60) > 0)
print("   w = f [L r (r-3m)^2 + m(1-s^2)(r-3m)(3r-8m) - (3m/4)(6r^2-40mr+60m^2)] / r^6 > 0 for l >= max(s,1): OK")

# ----------------------------------------------------------------------------------------------
print("3. red-shift identity")
u_, v_ = sp.symbols('u v')
psiuv = sp.Function('psi')(u_, v_)
rf = sp.Function('r')(u_, v_)                          # r(u, v): dr/dv = f/2, dr/du = -f/2
ff = 1 - 2 * m / rf
Vf = sp.Function('V')(rf)
Lam = -2 * sp.diff(psiuv, u_) / ff
dLam = sp.diff(Lam, v_).subs(sp.Derivative(rf, v_), ff / 2)
dLam = dLam.subs(sp.Derivative(psiuv, u_, v_), -Vf * psiuv / 4)        # wave equation 4 psi_uv + V psi = 0
assert sp.simplify(dLam + (m / rf**2) * Lam - Vf * psiuv / (2 * ff)) == 0
assert sp.diff(f, r).subs(r, 2 * m) / 2 == 1 / (4 * m)
print("   d_v Lambda + (m/r^2) Lambda = V psi / (2f): OK")

# higher transverse derivatives: in coordinates (v, r), D := d_v|_u = d_v|_r + (f/2) d_r; Lambda_k := d_r^k psi
vv = sp.symbols('v')
psivr = sp.Function('psi')(vv, r)
Vr = sp.Function('V')(r)
Dop = lambda e: sp.diff(e, vv) + (f / 2) * sp.diff(e, r)
# wave equation in (v, r): 2 psi_vr + d_r(f psi_r) - (V/f) psi = 0, i.e. D(psi_r) + (m/r^2) psi_r = V psi/(2f)
eq1 = Dop(sp.diff(psivr, r)) + (m / r**2) * sp.diff(psivr, r) - Vr * psivr / (2 * f)
assert sp.simplify(eq1 - (2 * sp.diff(psivr, vv, r) + sp.diff(f * sp.diff(psivr, r), r) - Vr * psivr / f) / 2) == 0
for k in range(2, 5):
    lhs = Dop(sp.diff(psivr, r, k)) + k * (m / r**2) * sp.diff(psivr, r, k)
    rest = sp.expand(sp.simplify(lhs - sp.diff(eq1, r, k - 1)))
    # the remainder must contain neither v-derivatives nor r-derivatives of order >= k
    assert not rest.has(sp.Derivative(psivr, vv)) and all(not rest.has(sp.Derivative(psivr, (r, j))) for j in range(k, k + 2)), k
    assert all(not d.has(vv) or d.variables.count(vv) == 0 for d in rest.atoms(sp.Derivative) if d.expr == psivr), k
print("   D Lambda_k + k (m/r^2) Lambda_k = lower-order terms, k <= 4: OK")

# inequalities used in the Morawetz estimate
z = sp.symbols('z', positive=True)
assert sp.solve(sp.diff(z**2 * (1 - 2 * z), z), z) == [sp.Rational(1, 3)] and (z**2 * (1 - 2 * z)).subs(z, sp.Rational(1, 3)) == sp.Rational(1, 27)
for (ss, ll) in ((0, 1), (1, 1), (2, 2)):
    # V - 2f/r^2 = f [ (L-2) r + 2m(1-s^2) ] / r^3 >= 0 for r >= 2m, L >= L_min
    num = sp.expand(sp.simplify((Vs - 2 * f / r**2) * r**3 / f).subs(s, ss))
    assert sp.expand(num - ((L - 2) * r + 2 * m * (1 - ss**2))) == 0
    assert num.subs({L: ll * (ll + 1), r: 2 * m}) >= 0 and sp.diff(num, r).subs(L, ll * (ll + 1)) >= 0 and sp.diff(num, L) > 0
print("   m^2 f/r^2 <= 1/27 and V >= 2f/r^2: OK")

# Lemma (static solutions) on explicit examples, in units 2m = 1 (rho = r/2m)
rho, rp = sp.symbols('rho rho_p', positive=True)
for (ss, ll, Rin) in ((2, 2, rho**3), (0, 1, rho * (2 * rho - 1))):
    fr = 1 - 1 / rho
    Vrho = fr * (ll * (ll + 1) / rho**2 + (1 - ss**2) / rho**3)
    ddx = lambda e: fr * sp.diff(e, rho)
    assert sp.simplify(ddx(ddx(Rin)) - Vrho * Rin) == 0 and Rin.subs(rho, 1) == 1
    integrand = 1 / ((1 - 1 / rp) * Rin.subs(rho, rp)**2)                # dx' = d rho'/f
    I = sp.integrate(integrand, (rp, rho, sp.oo))
    Rdec = Rin * I
    assert sp.simplify(sp.diff(I, rho) + 1 / (fr * Rin**2)) == 0
    assert sp.simplify(Rin * ddx(Rdec) - Rdec * ddx(Rin) + 1) == 0       # Wronskian = -1
    assert sp.simplify(ddx(ddx(Rdec)) - Vrho * Rdec) == 0
    for val in (1.001, 1.1, 1.5, 3.0, 10.0, 100.0):
        Rd, dRd = float(Rdec.subs(rho, val)), float(ddx(Rdec).subs(rho, val))
        Ri, dRi = float(Rin.subs(rho, val)), float(ddx(Rin).subs(rho, val))
        assert 0 < Rd <= 1 / dRi * (1 + 1e-9) and -1 / Ri * (1 + 1e-9) <= dRd <= 0, (ss, ll, val)
    assert sp.limit(Rdec * rho**ll, rho, sp.oo) == 1 / ((2 * ll + 1) * sp.LC(sp.Poly(Rin, rho)))      # R_dec ~ rho^(-l)
print("   static solutions (2,2) and (0,1): R_dec'' = V R_dec, Wr = -1, bounds, R_dec ~ rho^(-l): OK")

# ----------------------------------------------------------------------------------------------
print("4-5. numerical evolution (s = 2, l = 2 and s = 0, l = 1)")
M = 1.0


def grid_functions(xg, ell, spin):
    W = np.real(lambertw(np.exp(np.minimum(xg, 600.0) / (2 * M) - 1)))
    rr = 2 * M * (1 + W)
    fg = W / (1 + W)
    hi = xg >= 600.0
    if hi.any():
        rh = xg[hi] - 2 * M * np.log(xg[hi] / (2 * M))
        for _ in range(40):
            rh = rh - (rh + 2 * M * np.log(rh / (2 * M) - 1) - xg[hi]) * (1 - 2 * M / rh)
        rr[hi], fg[hi] = rh, 1 - 2 * M / rh
    Lv = ell * (ell + 1)
    Vg = fg * (Lv / rr**2 + 2 * M * (1 - spin**2) / rr**3)
    gg = 1 - 3 * M / rr
    gx = 3 * M * fg / rr**2
    wg = fg * (Lv * rr * (rr - 3 * M)**2 + M * (1 - spin**2) * (rr - 3 * M) * (3 * rr - 8 * M) - 0.75 * M * (6 * rr**2 - 40 * M * rr + 60 * M**2)) / rr**6
    return rr, fg, Vg, gg, gx, wg


def run(ell, spin, T=400.0, h=0.05, x_c=6.0, width=1.5):
    X = T + 40.0
    n_x = int(round(2 * X / h)) + 1
    xg = -X + h * np.arange(n_x)
    rr, fg, Vg, gg, gx, wg = grid_functions(xg, ell, spin)
    assert wg.min() > 0
    psi1 = np.exp(-(xg - x_c)**2 / (2 * width**2))
    psi0 = 0.5 * np.exp(-(xg - x_c - 2.0)**2 / (2 * width**2))
    # static problem chi'' - V chi = psi_1 (chi' -> 0 on the left, chi -> 0 on the right; l >= 1)
    ab = np.zeros((3, n_x))
    ab[0, 1:] = 1.0 / h**2
    ab[2, :-1] = 1.0 / h**2
    ab[1, :] = -2.0 / h**2 - Vg
    ab[1, 0] = -1.0 / h**2 - Vg[0]            # Neumann condition on the left
    chi = solve_banded((1, 1), ab, psi1)
    dchi = np.gradient(chi, h)
    E_zeta = 0.5 * h * np.sum(psi0**2 + dchi**2 + Vg * chi**2)
    assert abs(h * np.sum(dchi**2 + Vg * chi**2) + h * np.sum(chi * psi1)) < 2e-3 * abs(h * np.sum(chi * psi1))     # = - int chi psi_1
    # evolution
    old = psi0.copy()
    d2 = np.zeros(n_x)
    d2[1:-1] = (psi0[2:] - 2 * psi0[1:-1] + psi0[:-2]) / h**2
    cur = psi0 + h * psi1 + 0.5 * h**2 * (d2 - Vg * psi0)
    n_t = int(round(T / h))
    rec = dict(t=[], E=[], L2=[], sup=[], B=[], bulk=[], lam=[], Eloc=[], psi5=[])
    near = (rr < 3.0)                                        # region r <= 3m for the red-shift bound
    comp = (np.abs(xg) < 20.0)                               # compact region for the local energy
    j5 = np.argmin(np.abs(xg - 5.0))
    bulk_int = 0.0
    for n in range(1, n_t):
        new = np.empty(n_x)
        new[1:-1] = (cur[2:] + cur[:-2]) * (1 - 0.5 * h**2 * Vg[1:-1]) - old[1:-1]
        new[0] = new[-1] = 0.0
        # centred quantities at time level n
        p_t = (new - old) / (2 * h)
        p_x = np.gradient(cur, h)
        if n % 10 == 0 or n == 1:
            bulk_now = h * np.sum(gx * p_x**2 + wg * cur**2)
            if rec['t']:
                bulk_int += 0.5 * (bulk_now + rec['bulk_now']) * (n * h - rec['t'][-1])
            rec['bulk_now'] = bulk_now
            rec['t'].append(n * h)
            rec['E'].append(0.5 * h * np.sum(p_t**2 + p_x**2 + Vg * cur**2))
            rec['L2'].append(h * np.sum(cur**2))
            rec['sup'].append(np.max(np.abs(cur)))
            rec['B'].append(h * np.sum(gg * p_t * p_x + 0.5 * gx * cur * p_t))
            rec['bulk'].append(bulk_int)
            rec['lam'].append(np.max(np.abs((p_x - p_t)[near] / fg[near])))
            rec['Eloc'].append(0.5 * h * np.sum((p_t**2 + p_x**2 + cur**2)[comp]))
            rec['psi5'].append(cur[j5])
        old, cur = cur, new
    for k in rec:
        if k != 'bulk_now':
            rec[k] = np.array(rec[k])
    lam0 = np.max(np.abs((np.gradient(psi0, h) - psi1)[near] / fg[near]))
    supVf = np.max((Vg / fg)[near])
    return rec, E_zeta, lam0, supVf


for (ell, spin) in ((2, 2), (1, 0)):
    rec, E_zeta, lam0, supVf = run(ell, spin)
    E = rec['E']
    assert np.max(np.abs(E / E[0] - 1)) < 2e-3                                   # energy conservation
    assert np.max(rec['L2']) <= 2 * E_zeta * 1.002                               # ||psi(t)||^2 <= 2 E[zeta]
    assert np.max(rec['sup'])**2 <= 4 * np.sqrt(E_zeta * E[0])                   # sup |psi|^2 <= 4 sqrt(E[zeta] E[psi])
    # Morawetz identity: int_0^T int (g_x psi_x^2 + w psi^2) = B(0) - B(T), and bound |B| <= (3/2) E
    lhs = rec['bulk'][-1]
    rhs = rec['B'][0] - rec['B'][-1]
    assert abs(lhs - rhs) < 0.02 * abs(lhs), (lhs, rhs)
    assert np.max(np.abs(rec["B"])) <= 1.5 * E[0] and lhs <= 3 * E[0]                # |B| <= (3/2) E
    # red-shift bound for r <= 3m: |Lambda| <= sup|Lambda_0| + (r_1^2 / 2m) sup(V/f) sup|psi|
    assert np.max(rec['lam']) <= lam0 + (9.0 / 2) * supVf * np.max(rec['sup'])
    # local decay
    assert rec['Eloc'][-1] < 1e-8 * rec['Eloc'].max()
    print("   s = %d, l = %d: E = %.4f (conserved to %.0e); max ||psi||^2 / (2 E[zeta]) = %.3f; sup|psi|^2 / bound = %.3f;"
          % (spin, ell, E[0], np.max(np.abs(E / E[0] - 1)), np.max(rec['L2']) / (2 * E_zeta), np.max(rec['sup'])**2 / (4 * np.sqrt(E_zeta * E[0]))))
    print("      Morawetz: bulk integral = %.4f, B(0) - B(T) = %.4f, bound 3E = %.4f; max|Lambda| (r<3m) = %.3f (bound %.3f); E_loc(T)/max = %.1e"
          % (lhs, rhs, 3 * E[0], np.max(rec['lam']), lam0 + 4.5 * supVf * np.max(rec['sup']), rec['Eloc'][-1] / rec['Eloc'].max()))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
