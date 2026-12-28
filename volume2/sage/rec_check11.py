#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rec_check11.py -- Volume 2, Chapter 10 (rec), Sec. 10.7.3 (s:rec:strings): a particle at rest in Minkowski spacetime,
                  half-string, full-string and no-string perturbations in the ingoing radiation gauge.

Exact checks (sympy).  Retarded coordinates (u, r, theta, phi), g = -du^2 - 2 du dr + r^2 dOmega^2, l = d/dr;
particle of mass M (sans-serif m of the text) at r = r0, theta = 0;  R = distance to the particle;
D_+ = R + r0 - r cos(theta),  D_- = R + r - r0 cos(theta).
  1  the Lorenz-gauge perturbation h^L = (2M/R)(eta + 2 dt dt) has a vanishing linearized Ricci tensor away from the
     particle (Cartesian coordinates);
  2  algebraic identities between R, D_+ and D_-;
  3  the gauge vectors xi_+ and xi_- solve the equations of the gauge h.l = 0, and the trace vanishes;
  4  closed forms (e:rec:h_plus), (e:rec:h_minus) of the tetrad components against h^L + Lie_xi g in coordinates;
  5  behaviour near the axis theta = 0 on both sides of the particle, at theta = pi and at the origin;
  6  coefficients of the Dirac distributions in the trace (limits of sin(theta) xi^theta) and comparison with the
     Green function of Property p:rec:trace_source for a = 0;
  7  difference of the two gauge vectors, jump of the no-string perturbation across the sphere r = r0;
  8  linearized Ricci tensor of the gauge field cut off by a function chi(r): (e:rec:no_string_Ricci), its component
     along l; gauge field of the cut-off vector (term in chi'); multipoles l = 0, 1 of ln sin^2(theta/2);
  9  the three terms of the divergence of the gauge vectors, behaviour at infinity and at the origin.
Negative controls (wrong variants, or tests that a quantity does not vanish identically) are marked as such.

Usage: python3 rec_check11.py        (about 20 seconds)
"""
import sys
import time
import sympy as sp

T0 = time.time()
NCHK = [0, 0]
FAIL = []


def ok(name, cond, neg=False):
    NCHK[0] += 1
    if neg:
        NCHK[1] += 1
    if not cond:
        FAIL.append(name)
    print(('  [ok]   ' if cond else '  [FAIL] ') + name + ('   (negative control)' if neg else ''))


u, th, ph = sp.symbols('u theta phi', real=True)
r = sp.symbols('r', positive=True)
M, r0 = sp.symbols('M r0', positive=True)
c, s = sp.cos(th), sp.sin(th)
Q = r**2 + r0**2 - 2 * r * r0 * c
R = sp.sqrt(Q)
Rs = sp.Symbol('R', positive=True)


def zero(e):
    """exact test: R is replaced by a symbol, the expression is reduced to a polynomial numerator modulo R^2 = Q"""
    e = sp.together(sp.expand_log(e, force=True).subs(R, Rs))
    num = sp.numer(e)
    num = sp.expand(sp.expand_trig(num))
    num = sp.rem(sp.Poly(num, Rs), sp.Poly(Rs**2 - Q, Rs)).as_expr()
    return sp.simplify(num) == 0


# ---------------------------------------------------------------------------------------------------------------------
print('1  Lorenz-gauge perturbation in Cartesian coordinates')
t, x, y, z = sp.symbols('t x y z', real=True)
Xc = (t, x, y, z)
Rc = sp.sqrt(x**2 + y**2 + (z - r0)**2)
eta = sp.diag(-1, 1, 1, 1)
hc = sp.Matrix(4, 4, lambda i, j: 2 * M / Rc * (eta[i, j] + (2 if i == 0 and j == 0 else 0)))
tr = sum(eta[i, i] * hc[i, i] for i in range(4))
dRic = sp.Matrix(4, 4, lambda a, b: sp.Rational(1, 2) * (sum(eta[m_, m_] * (sp.diff(hc[b, m_], Xc[m_], Xc[a]) + sp.diff(hc[a, m_], Xc[m_], Xc[b])
                                                             - sp.diff(hc[a, b], Xc[m_], 2)) for m_ in range(4)) - sp.diff(tr, Xc[a], Xc[b])))
ok('1  delta Ric[h^L] = 0 away from the particle', all(sp.simplify(dRic[a, b]) == 0 for a in range(4) for b in range(4)))
hbar_tt = hc[0, 0] - sp.Rational(1, 2) * eta[0, 0] * tr
ok('1  trace-reversed perturbation: hbar_tt = 4M/R, other components zero; trace of h^L = 4M/R',
   sp.simplify(hbar_tt - 4 * M / Rc) == 0 and all(sp.simplify(hc[i, i] - sp.Rational(1, 2) * eta[i, i] * tr) == 0 for i in (1, 2, 3)) and sp.simplify(tr - 4 * M / Rc) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('2  identities')
Dp = R + r0 - r * c
Dm = R + r - r0 * c
ok('2  D_+ (R - r0 + r cos) = r^2 sin^2', zero(Dp * (R - r0 + r * c) - r**2 * s**2))
ok('2  D_- (R - r + r0 cos) = r0^2 sin^2', zero(Dm * (R - r + r0 * c) - r0**2 * s**2))
ok('2  D_+ D_- = (1 - cos)(R + r + r0)^2/2', zero(Dp * Dm - (1 - c) * (R + r + r0)**2 / 2))
ok('2    with (1 + cos)', not zero(Dp * Dm - (1 + c) * (R + r + r0)**2 / 2), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('3  gauge vectors')
X = (u, r, th, ph)
g = sp.Matrix([[-1, -1, 0, 0], [-1, 0, 0, 0], [0, 0, r**2, 0], [0, 0, 0, r**2 * s**2]])
dt_ = [1, 1, 0, 0]
hL = sp.Matrix(4, 4, lambda i, j: 2 * M / R * (g[i, j] + 2 * dt_[i] * dt_[j]))


def lie(xi):
    return sp.Matrix(4, 4, lambda i, j: sum(xi[k] * sp.diff(g[i, j], X[k]) + g[k, j] * sp.diff(xi[k], X[i]) + g[i, k] * sp.diff(xi[k], X[j]) for k in range(4)))


xp = [2 * M * sp.log((R + r + r0)**2 / (2 * r0 * Dp)) + M * u / r0, -M * r / r0, -2 * M * r * s / (r0 * Dp), 0]
xm = [2 * M * sp.log(Dm / (2 * r0)), -M, -2 * M * r0 * s / (r * Dm), 0]
for nm, xi in (('+', xp), ('-', xm)):
    ok(f'3  xi_{nm}: d_r xi^u = 2M/R, d_r xi^r = - d_u xi^u, d_r xi^theta = d_theta xi^u/r^2',
       zero(sp.diff(xi[0], r) - 2 * M / R) and zero(sp.diff(xi[1], r) + sp.diff(xi[0], u)) and zero(sp.diff(xi[2], r) - sp.diff(xi[0], th) / r**2))
    H = 2 * M / R + 2 * xi[1] / r + sp.diff(xi[2], th) + c / s * xi[2]
    ok(f'3  xi_{nm}: H = 2M/R + 2 xi^r/r + (1/sin) d_theta(sin xi^theta) = 0', zero(H))
ok('3  xi_+^u: (R + r + r0)^2/(2 r0 D_+) = D_-/(r0 (1 - cos)), and xi_+^theta = 2M (r0 - r cos - R)/(r0 r sin)',
   zero((R + r + r0)**2 / (2 * r0 * Dp) - Dm / (r0 * (1 - c))) and zero(xp[2] - 2 * M * (r0 - r * c - R) / (r0 * r * s)))
xq = [xp[0] - M * u / r0, 0, xp[2], 0]
Hq = 2 * M / R + 2 * xq[1] / r + sp.diff(xq[2], th) + c / s * xq[2]
ok('3  without the vector field -(M/r0)(r d_r - u d_u): H = 2M/r0', zero(Hq - 2 * M / r0))
ok('3    H = 0 without it', not zero(Hq), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('4  components')
hp = hL + lie(xp)
hm = hL + lie(xm)
comp = {'+': (2 * M * (1 / R - 1 / r0), sp.sqrt(2) * M * r * s / (R * Dp), 2 * M * r**2 * s**2 * (R + r0) / (r0 * R * Dp**2)),
        '-': (2 * M / R, -sp.sqrt(2) * M * r0 * s * (R + r) / (r * R * Dm), 2 * M * r0**2 * s**2 * (R + r) / (r * R * Dm**2))}
for nm, h in (('+', hp), ('-', hm)):
    kk, kmb, mbmb = comp[nm]
    ok(f'4  h^{nm}: h_(r a) = 0, h_(u phi) = h_(theta phi) = 0', all(zero(h[1, j]) for j in range(4)) and zero(h[0, 3]) and zero(h[2, 3]))
    ok(f'4  h^{nm}: h_uu = h_kk, h_(u theta) = sqrt2 r h_(k mbar), h_(theta theta) = r^2 h_(mbar mbar) = - h_(phi phi)/sin^2',
       zero(h[0, 0] - kk) and zero(h[0, 2] - sp.sqrt(2) * r * kmb) and zero(h[2, 2] - r**2 * mbmb) and zero(h[3, 3] + s**2 * r**2 * mbmb))
ok('4    h^+ with the component (k, mbar) of h^-', not zero(hp[0, 2] - sp.sqrt(2) * r * comp['-'][1]), neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('5  behaviour near the axis and at the origin')
d = sp.symbols('d', positive=True)
eps = sp.symbols('epsilon', positive=True)


def lead(expr, side, power):
    """limit of theta^power * expr for theta -> 0, at r = r0 + d (side = +1) or r = r0 - d with d < r0 (side = -1)"""
    e = expr.subs(r, r0 + side * d).subs(th, eps)
    return sp.simplify(sp.limit(sp.simplify(e) * eps**power, eps, 0, '+'))


rr = lambda side: r0 + side * d
ok('5  h^+ behind the particle: theta^2 h_(mbar mbar) -> 8M (r - r0)/(r0 r), theta h_(k mbar) -> 2 sqrt2 M/r',
   sp.simplify(lead(comp['+'][2], 1, 2) - 8 * M * d / (r0 * rr(1))) == 0 and sp.simplify(lead(comp['+'][1], 1, 1) - 2 * sp.sqrt(2) * M / rr(1)) == 0)
ok('5  h^+ in front of the particle: h_(mbar mbar) and h_(k mbar) -> 0 on the axis', lead(comp['+'][2], -1, 0) == 0 and lead(comp['+'][1], -1, 0) == 0)
ok('5  h^- in front of the particle: theta^2 h_(mbar mbar) -> 8M (r0 - r)/(r0 r), theta h_(k mbar) -> -2 sqrt2 M/r',
   sp.simplify(lead(comp['-'][2], -1, 2) - 8 * M * d / (r0 * rr(-1))) == 0 and sp.simplify(lead(comp['-'][1], -1, 1) + 2 * sp.sqrt(2) * M / rr(-1)) == 0)
ok('5  h^- behind the particle: h_(mbar mbar) and h_(k mbar) -> 0 on the axis', lead(comp['-'][2], 1, 0) == 0 and lead(comp['-'][1], 1, 0) == 0)
atpi = lambda e: sp.simplify(e.subs(th, sp.pi))
ok('5  on the axis theta = pi: R = r + r0, D_+ = D_- = 2 (r + r0), the components (k, mbar) and (mbar, mbar) of h^+ and h^- vanish',
   sp.expand(Q.subs(th, sp.pi) - (r + r0)**2) == 0 and sp.simplify((Dp - R).subs(th, sp.pi) - (r + r0)) == 0 and sp.simplify((Dm - R).subs(th, sp.pi) - (r + r0)) == 0
   and all(atpi(comp[nm][i]) == 0 for nm in '+-' for i in (1, 2)))
ok('5  at the origin: the three components of h^+ tend to zero', all(sp.limit(comp['+'][i], r, 0, '+') == 0 for i in range(3)))

# ---------------------------------------------------------------------------------------------------------------------
print('6  Dirac terms of the trace')
fl_p = lead(xp[2] * sp.sin(th), 1, 0)          # limit of sin(theta) xi_+^theta behind the particle
fl_m = lead(xm[2] * sp.sin(th), -1, 0)
ok('6  lim sin(theta) xi_+^theta = -4M (r - r0)/(r0 r) behind the particle, 0 in front', sp.simplify(fl_p + 4 * M * d / (r0 * rr(1))) == 0 and lead(xp[2] * sp.sin(th), -1, 0) == 0)
ok('6  lim sin(theta) xi_-^theta = -4M (r0 - r)/(r0 r) in front of the particle, 0 behind', sp.simplify(fl_m + 4 * M * d / (r0 * rr(-1))) == 0 and lead(xm[2] * sp.sin(th), 1, 0) == 0)
# H = 2 pi lim(sin xi^theta) delta_N ; Green function at a = 0: -(8 pi/r^2)(r - r')(r r') x M/r0^2 at r' = r0
Gp = -(8 * sp.pi / rr(1)**2) * (rr(1) - r0) * rr(1) * r0 * M / r0**2
ok('6  2 pi lim(sin xi_+^theta) = -8 pi M (1/r0 - 1/r) = value given by (e:rec:trace_Green) with T_ll = M delta(r - r0) delta_N/r^2',
   sp.simplify(2 * sp.pi * fl_p - Gp) == 0 and sp.simplify(Gp + 8 * sp.pi * M * (1 / r0 - 1 / rr(1))) == 0)
Gm = -(8 * sp.pi / rr(-1)**2) * (-1) * (rr(-1) - r0) * rr(-1) * r0 * M / r0**2      # integral from r_1 > r0 down to r < r0
ok('6  2 pi lim(sin xi_-^theta) = -8 pi M (1/r - 1/r0) = value given by (e:rec:trace_Green) for r < r0 < r_1',
   sp.simplify(2 * sp.pi * fl_m - Gm) == 0 and sp.simplify(Gm + 8 * sp.pi * M * (1 / rr(-1) - 1 / r0)) == 0)
ok('6    with the opposite sign', sp.simplify(2 * sp.pi * fl_p + Gp) != 0, neg=True)

# ---------------------------------------------------------------------------------------------------------------------
print('7  the two gauges')
dxi = [xp[0] - xm[0], xp[1] - xm[1], xp[2] - xm[2], 0]
arg_ratio = ((R + r + r0)**2 / (2 * r0 * Dp)) / (Dm / (2 * r0))        # ratio of the arguments of the two logarithms
ok('7  xi_+ - xi_-: u-component 2M ln(2/(1 - cos)) + M u/r0, r-component M (1 - r/r0), theta-component [2M (r0 - r)/(r0 r)] cot(theta/2)',
   zero(arg_ratio - 2 / (1 - c)) and sp.simplify(sp.diff(xp[0] - xm[0], u) - M / r0) == 0 and sp.simplify(dxi[1] - M * (1 - r / r0)) == 0 and zero(dxi[2] - 2 * M * (r0 - r) / (r0 * r) * (1 + c) / s))
ok('7  (1 + cos)/sin = cot(theta/2) and 2/(1 - cos) = 1/sin^2(theta/2)', sp.simplify(sp.expand_trig(((1 + c) / s - sp.cot(th / 2)).subs(th, 2 * eps))) == 0 and sp.simplify(sp.expand_trig((2 / (1 - c) - 1 / sp.sin(th / 2)**2).subs(th, 2 * eps))) == 0)
jump = [sp.simplify((comp['-'][i] - comp['+'][i]).subs(r, r0)) for i in range(3)]
R0 = sp.sqrt(2 * r0**2 * (1 - c))
ok('7  jump h^- - h^+ at r = r0: 2M/r0 for (k,k), -(sqrt2 M/r0)(1 + cos)/sin for (k, mbar), 0 for (mbar, mbar)',
   sp.simplify(jump[0] - 2 * M / r0) == 0 and sp.simplify(jump[1] + sp.sqrt(2) * M / r0 * (1 + c) / s) == 0 and sp.simplify(jump[2]) == 0)
ok('7    no jump of the component (k, mbar)', sp.simplify(jump[1]) != 0, neg=True)
ok('7  on the sphere r = r0, xi_+ - xi_- has only a u-component', sp.simplify(dxi[1].subs(r, r0)) == 0 and sp.simplify(dxi[2].subs(r, r0)) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('8  the cut-off gauge field chi(r) Lie_(xi_Delta) g')
xd = [-4 * M * sp.log(sp.sin(th / 2)) + M * u / r0, M * (1 - r / r0), 2 * M * (r0 - r) / (r0 * r) * sp.cot(th / 2), 0]
q = lie(xd).applyfunc(sp.simplify)
ok('8  Lie_(xi_Delta) g: uu-component -2M/r0, components independent of u, no (r, a) component',
   sp.simplify(q[0, 0] + 2 * M / r0) == 0 and all(sp.simplify(sp.diff(q[i, j], u)) == 0 for i in range(4) for j in range(4)) and all(sp.simplify(q[1, j]) == 0 for j in range(4)))
chi = sp.Function('chi')(r)
hq = chi * q
gi = g.inv()
G0 = [[[sum(gi[i, l] * (sp.diff(g[l, j], X[k]) + sp.diff(g[l, k], X[j]) - sp.diff(g[j, k], X[l])) for l in range(4)) / 2 for k in range(4)] for j in range(4)] for i in range(4)]
nh = [[[sp.diff(hq[a, b], X[cc]) - sum(G0[e][cc][a] * hq[e, b] + G0[e][cc][b] * hq[a, e] for e in range(4)) for cc in range(4)] for b in range(4)] for a in range(4)]
dG = [[[sum(gi[i, l] * (nh[l][k][j] + nh[l][j][k] - nh[j][k][l]) for l in range(4)) / 2 for k in range(4)] for j in range(4)] for i in range(4)]


def ddG(i, j, k, m_):
    return sp.diff(dG[i][j][k], X[m_]) + sum(G0[i][m_][e] * dG[e][j][k] - G0[e][m_][j] * dG[i][e][k] - G0[e][m_][k] * dG[i][j][e] for e in range(4))


dRuu = sp.simplify(sum(ddG(i, 0, 0, i) - ddG(i, 0, i, 0) for i in range(4)))
ok('8  (e:rec:no_string_Ricci): delta R_uu[chi Lie_(xi_Delta) g] = (M/r0)(chi\'\' + 2 chi\'/r), from the covariant formula in the retarded coordinates',
   sp.simplify(dRuu - M / r0 * (sp.diff(chi, r, 2) + 2 * sp.diff(chi, r) / r)) == 0)
ok('8    (non-vacuity) it does not vanish identically', sp.simplify(dRuu) != 0, neg=True)
ok('8  1-form of xi_Delta at r = r0: -xi^u (du + dr)', sp.simplify((g * sp.Matrix(xd)).subs(r, r0)[0] + xd[0]) == 0 and sp.simplify((g * sp.Matrix(xd)).subs(r, r0)[1] + xd[0]) == 0
   and sp.simplify((g * sp.Matrix(xd)).subs(r, r0)[2]) == 0)

tt = sp.Symbol('t', positive=True)


def half(e):
    """exact simplification of a trigonometric expression: theta = 2 atan(t), everything rational in t"""
    e = sp.simplify(sp.expand_trig(e).subs(th, 2 * sp.atan(tt)))
    e = e.subs(sp.tan(2 * sp.atan(tt)), 2 * tt / (1 - tt**2)).subs(sp.sin(2 * sp.atan(tt)), 2 * tt / (1 + tt**2)).subs(sp.cos(2 * sp.atan(tt)), (1 - tt**2) / (1 + tt**2))
    return sp.factor(sp.simplify(e))


def dRic(j, k):
    return sum(ddG(i, j, k, i) - ddG(i, j, i, k) for i in range(4))


ok('8  the linearized Ricci tensor of chi Lie_(xi_Delta) g obeys delta R(l, l) = delta R_rr = 0', half(dRic(1, 1)) == 0)
target_lm = -M / (r * r0) * sp.cot(th / 2) * (r * r0 * sp.diff(chi, r, 2) + 2 * (r - r0) * sp.diff(chi, r))
ok('8  but delta R_(r theta) = -(M/(r r0)) cot(theta/2) [r r0 chi\'\' + 2 (r - r0) chi\'] and delta R_(r phi) = 0: delta R(l, m) is non-zero',
   half(dRic(1, 2) - target_lm) == 0 and half(dRic(1, 3)) == 0)
ok('8    with the opposite sign', half(dRic(1, 2) + target_lm) != 0, neg=True)
ok('8  coefficient of chi\'\' in delta R_(r theta) is -M cot(theta/2), that of chi\' vanishes at r = r0 (for chi = Theta(r0 - r): M cot(theta/2) delta\'(r - r0))',
   half(sp.expand(target_lm).coeff(sp.diff(chi, r, 2)) + M * sp.cot(th / 2)) == 0 and half(sp.expand(target_lm).coeff(sp.diff(chi, r)).subs(r, r0)) == 0
   and sp.expand(target_lm).coeff(sp.diff(chi, r)) != 0)
ok('8  delta R_(u theta) = -M chi\'\' cot(theta/2), delta R_(u r) = (M/(r^2 r0)) [r^2 chi\'\' + (2r - r0) chi\']',
   half(dRic(0, 2) + M * sp.diff(chi, r, 2) * sp.cot(th / 2)) == 0
   and half(dRic(0, 1) - M / (r**2 * r0) * (r**2 * sp.diff(chi, r, 2) + (2 * r - r0) * sp.diff(chi, r))) == 0)
# the gauge field of the cut-off vector chi xi_Delta: regular part + term in chi'
xdl = (g * sp.Matrix(xd))
layer = sp.Matrix(4, 4, lambda i, j: sp.diff(chi, r) * ((1 if i == 1 else 0) * xdl[j] + (1 if j == 1 else 0) * xdl[i]))
ok('8  Lie_(chi xi_Delta) g = chi Lie_(xi_Delta) g + chi\' (dr xi_flat + xi_flat dr)',
   (lie([chi * v for v in xd]) - chi * q - layer).applyfunc(sp.simplify) == sp.zeros(4, 4))
ok('8  at r = r0 the term in chi\' is -chi\' xi^u (dr dt + dt dr), dt = du + dr: components (u r) = -chi\' xi^u, (r r) = -2 chi\' xi^u, others 0',
   sp.simplify(layer.subs(r, r0)[0, 1] + sp.diff(chi, r).subs(r, r0) * xd[0]) == 0
   and sp.simplify(layer.subs(r, r0)[1, 1] + 2 * sp.diff(chi, r).subs(r, r0) * xd[0]) == 0
   and all(sp.simplify(layer.subs(r, r0)[i, j]) == 0 for i in range(4) for j in range(4) if (i, j) not in ((0, 1), (1, 0), (1, 1))))
# Legendre projections of ln sin^2(theta/2) = ln((1 - x)/2), x = cos(theta)
xx = sp.Symbol('x')
lg = sp.log((1 - xx) / 2)
c0 = sp.integrate(lg, (xx, -1, 1)) / 2
c1 = sp.Rational(3, 2) * sp.integrate(xx * lg, (xx, -1, 1))
ok('8  ln sin^2(theta/2) = -1 - (3/2) cos(theta) + (terms l >= 2)', sp.simplify(c0 + 1) == 0 and sp.simplify(c1 + sp.Rational(3, 2)) == 0)
# residual form (e:rec:residual_flat) of xi_Delta
F_, G_, V_ = xd[0], M, -2 * M / r0 * sp.cot(th / 2)
ok('8  xi_Delta is of the residual form (e:rec:residual_flat) with F = xi^u, G = M, V^theta = -(2M/r0) cot(theta/2)',
   sp.simplify(xd[1] - (-r * sp.diff(F_, u) + G_)) == 0 and sp.simplify(xd[2] - (-sp.diff(F_, th) / r + V_)) == 0)

# ---------------------------------------------------------------------------------------------------------------------
print('9  complements: terms of the divergence, behaviour at infinity and at the origin')
for nm, xi, tg in (('xi_+', xp, (M / r0, -3 * M / r0, 2 * M / r0 - 2 * M / R)), ('xi_-', xm, (0, -2 * M / r, 2 * M / r - 2 * M / R))):
    t1 = sp.diff(xi[0], u)
    t2 = sp.diff(r**2 * xi[1], r) / r**2
    t3 = sp.diff(s * xi[2], th) / s
    ok('9  the three terms of the divergence of ' + nm + ' away from the axis (sum -2M/R)',
       sp.simplify(t1 - tg[0]) == 0 and sp.simplify(t2 - tg[1]) == 0 and zero(t3 - tg[2]) and sp.simplify(sum(tg) + 2 * M / R) == 0)
hp_kk, hp_km, hp_mm = 2 * M * (1 / R - 1 / r0), sp.sqrt(2) * M * r * s / (R * Dp), 2 * M * r**2 * s**2 * (R + r0) / (r0 * R * Dp**2)
hm_kk, hm_km, hm_mm = 2 * M / R, -sp.sqrt(2) * M * r0 * s * (R + r) / (r * R * Dm), 2 * M * r0**2 * s**2 * (R + r) / (r * R * Dm**2)
num = {M: sp.Rational(7, 10), r0: sp.Rational(13, 10), th: 1}
big = sp.Integer(10)**12


def at_inf(e, power=0):
    return sp.N((e * r**power).subs(num).subs(r, big), 30)


ok('9  r -> infinity at fixed theta: h+_kk -> -2M/r0 and h+_mm -> (2M/r0) cot^2(theta/2) (h^+ is not asymptotically flat), r h+_km -> sqrt(2) M cot(theta/2)',
   abs(at_inf(hp_kk) - sp.N((-2 * M / r0).subs(num), 30)) < sp.Rational(1, 10**10)
   and abs(at_inf(hp_mm) - sp.N((2 * M / r0 * sp.cot(th / 2)**2).subs(num), 30)) < sp.Rational(1, 10**10)
   and abs(at_inf(hp_km, 1) - sp.N((sp.sqrt(2) * M * sp.cot(th / 2)).subs(num), 30)) < sp.Rational(1, 10**10))
ok('9  r -> infinity at fixed theta: r h-_kk -> 2M, r^2 h-_km -> -sqrt(2) M r0 sin(theta), r^3 h-_mm -> M r0^2 sin^2(theta) (h^- decays)',
   abs(at_inf(hm_kk, 1) - sp.N((2 * M).subs(num), 30)) < sp.Rational(1, 10**10)
   and abs(at_inf(hm_km, 2) - sp.N((-sp.sqrt(2) * M * r0 * s).subs(num), 30)) < sp.Rational(1, 10**10)
   and abs(at_inf(hm_mm, 3) - sp.N((M * r0**2 * s**2).subs(num), 30)) < sp.Rational(1, 10**10))
ok('9    h+_kk -> 0 at infinity', abs(at_inf(hp_kk)) > sp.Rational(1, 10), neg=True)
# Cartesian component h^+_(tz) = -cos(theta) h_uu - (sin(theta)/r) h_(u theta) near the origin
htz = -c * hp[0, 0] - s / r * hp[0, 2]
lead_tz = sp.limit(sp.simplify(htz / r), r, 0)
ok('9  near the origin h+_(tz) = -(M/r0^2) r (1 + cos^2(theta)) + O(r^2): continuous, not differentiable at O',
   sp.simplify(lead_tz + M / r0**2 * (1 + c**2)) == 0)

# jump of d_r H across the particle required by H'' + (2/r) H' = -8 pi M delta_P, delta_P = delta(r - r0) delta_N / r^2
cHp = -8 * sp.pi * M * (1 / r0 - 1 / r)       # coefficient of delta_N in H^+ for r > r0 (0 for r < r0)
cHm = -8 * sp.pi * M * (1 / r - 1 / r0)       # coefficient of delta_N in H^- for r < r0 (0 for r > r0)
ok('9  trace equation at the particle: the coefficients of delta_N in H^+ and H^- are of the form b + a/r, vanish at r0, and d_r H jumps by -8 pi M/r0^2',
   sp.simplify(sp.diff(r**2 * sp.diff(cHp, r), r)) == 0 and sp.simplify(sp.diff(r**2 * sp.diff(cHm, r), r)) == 0
   and cHp.subs(r, r0) == 0 and cHm.subs(r, r0) == 0
   and sp.simplify(sp.diff(cHp, r).subs(r, r0) + 8 * sp.pi * M / r0**2) == 0 and sp.simplify(-sp.diff(cHm, r).subs(r, r0) + 8 * sp.pi * M / r0**2) == 0)
ok('9  H^+ - H^- = b + a/r with a = 8 pi M delta_N, b = -8 pi M delta_N/r0; the trace generated by F = -(4 pi M/r0) u delta_N, G = -4 pi M delta_N + Lap(F)/2 is -H^+',
   sp.simplify(cHp + cHm) == 0 and sp.simplify(cHp - (-8 * sp.pi * M / r0 + 8 * sp.pi * M / r)) == 0
   and sp.simplify((-2 * (-4 * sp.pi * M / r0)) + 2 * (-4 * sp.pi * M) / r + cHp) == 0)

print()
if FAIL:
    print(f'{len(FAIL)} CHECK(S) FAILED:')
    for n_ in FAIL:
        print('   ', n_)
    sys.exit(1)
print(f'ALL CHECKS PASSED ({NCHK[0]} checks, of which {NCHK[1]} negative controls, {time.time() - T0:.0f} s)')
