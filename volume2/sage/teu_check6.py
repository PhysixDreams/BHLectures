#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 7 (teu), Section "Hidden symmetry: the Carter operator": symbolic checks (SymPy).

 1. splitting T_s = T_s^r + T_s^theta of the Teukolsky operator (general s);
 2. the Carter operator K_s = rho^(-2) (a^2 cos^2(theta) T_s^r - r^2 T_s^theta) commutes with rho^(-2) T_s (general s),
    and the two expressions of K_s;
 3. action on the separated functions: eigenvalue -lambda;
 4. s = 0: K_0 Phi = nabla_a (K^{ab} nabla_b Phi), with K the Walker-Penrose Killing tensor built from the Kinnersley tetrad;
    rho^2 Box = - T_0;  Killing equation for K (in the form of the conservation of K^{ab} p_a p_b along geodesics: Poisson bracket).

Run:  python3 teu_check6.py      (about 7 min, mostly for the commutator on an arbitrary function and for item 4a)
"""
import time
import sympy as sp

T0 = time.time()
I = sp.I
t, r, x, ph = sp.symbols('t r x varphi', real=True)          # x = cos(theta)
m, a = sp.symbols('m a', positive=True)
s = sp.Symbol('s')
Dl = r**2 - 2 * m * r + a**2
rho2 = r**2 + a**2 * x**2
sin2 = 1 - x**2

# derivative with respect to theta of a function of x:  d/dtheta = - sin(theta) d/dx ;
# (1/sin) d/dtheta (sin d/dtheta) = d/dx ((1 - x^2) d/dx)


def lap_th(f):
    return sp.diff(sin2 * sp.diff(f, x), x)


def Kop(f):                                                   # calK = (r^2+a^2) d/dt + a d/dphi
    return (r**2 + a**2) * sp.diff(f, t) + a * sp.diff(f, ph)


def Q2(f):                                                    # calQ^2 = - (a sin d/dt + (1/sin) d/dphi)^2
    return -(a**2 * sin2 * sp.diff(f, t, 2) + 2 * a * sp.diff(f, t, ph) + sp.diff(f, ph, 2) / sin2)


def cotQ(f):                                                  # cot(theta) calQ = i a cos d/dt + i (cos/sin^2) d/dphi
    return I * a * x * sp.diff(f, t) + I * x / sin2 * sp.diff(f, ph)


def T_full(f):                                                # Teukolsky operator, Eq. (def_T)
    return (((r**2 + a**2)**2 / Dl - a**2 * sin2) * sp.diff(f, t, 2) + 4 * m * a * r / Dl * sp.diff(f, t, ph) + (a**2 / Dl - 1 / sin2) * sp.diff(f, ph, 2)
            - rad2(f) - lap_th(f) - 2 * s * (a * (r - m) / Dl + I * x / sin2) * sp.diff(f, ph)
            - 2 * s * (m * (r**2 - a**2) / Dl - r - I * a * x) * sp.diff(f, t) + (s**2 * x**2 / sin2 - s) * f)


def T_r(f):
    return Kop(Kop(f)) / Dl - s * sp.diff(Dl, r) * Kop(f) / Dl + 4 * s * r * sp.diff(f, t) - rad2(f)


def T_th(f):
    return Q2(f) - 2 * s * cotQ(f) + 4 * I * s * a * x * sp.diff(f, t) - lap_th(f) + (s**2 * x**2 / sin2 - s) * f


def H(f):
    return (T_r(f) + T_th(f)) / rho2


def Carter(f):
    return (a**2 * x**2 * T_r(f) - r**2 * T_th(f)) / rho2


def rad2(f):                                                  # Delta^(-s) d/dr (Delta^(s+1) df/dr), expanded
    return Dl * sp.diff(f, r, 2) + (s + 1) * sp.diff(Dl, r) * sp.diff(f, r)


def zero(e):
    return sp.simplify(sp.numer(sp.together(sp.expand(e.doit())))) == 0


sv_ = sp.Symbol('sigma')
ftest = sp.Function('f')(r)
assert sp.simplify((Dl**(-sv_) * sp.diff(Dl**(sv_ + 1) * sp.diff(ftest, r), r) - (Dl * sp.diff(ftest, r, 2) + (sv_ + 1) * sp.diff(Dl, r) * sp.diff(ftest, r))).rewrite(sp.exp)) == 0
F = sp.Function('F')(t, r, x, ph)
assert zero(T_full(F) - T_r(F) - T_th(F))
print("1. T_s = T_s^r + T_s^theta: OK  (%d s)" % (time.time() - T0))

assert zero(Carter(F) - (T_r(F) - r**2 * H(F))) and zero(Carter(F) - (a**2 * x**2 * H(F) - T_th(F)))
# commutators.  T_r and T_th commute; [H, Carter] = 0
assert zero(T_r(T_th(F)) - T_th(T_r(F)))
print("2a. [T_s^r, T_s^theta] = 0, K_s = T_s^r - r^2 H_s = a^2 cos^2 H_s - T_s^theta: OK  (%d s)" % (time.time() - T0))
comm = H(Carter(F)) - Carter(H(F))
assert zero(comm)
print("2b. [rho^(-2) T_s, K_s] = 0 on an arbitrary function (general s): OK  (%d s)" % (time.time() - T0))

# 3. separated functions
w, lam = sp.symbols('omega lambda')
mz = sp.Symbol('m_az')
R, S = sp.Function('R')(r), sp.Function('S')(x)
K_ = (r**2 + a**2) * w - a * mz
A_ = lam + 2 * a * mz * w - a**2 * w**2
radR = rad2(R) + ((K_**2 - 2 * I * s * (r - m) * K_) / Dl + 4 * I * s * w * r - lam) * R
angS = lap_th(S) + (a**2 * w**2 * x**2 - 2 * a * w * s * x - (mz + s * x)**2 / sin2 + s + A_) * S
E = sp.exp(-I * w * t + I * mz * ph)
assert zero(T_r(E * R * S) / E + S * (radR + lam * R))
assert zero(T_th(E * R * S) / E + R * (angS - lam * S))
assert zero(Carter(E * R * S) / E + lam * R * S - (r**2 * R * angS - a**2 * x**2 * S * radR) / rho2)
# negative controls (numerical evaluation at a point, on explicit functions)
num = {t: sp.Rational(1, 3), r: sp.Rational(7, 2), x: sp.Rational(2, 5), ph: sp.Rational(1, 7), m: 1, a: sp.Rational(3, 5), s: 2,
       w: sp.Rational(1, 2), mz: 2, lam: sp.Rational(5, 3)}
Rt, St = r**3, x**2 + 1


def val(e):
    return abs(sp.N(e.doit().subs(num), 30))


Et = E * Rt * St
radRt, angSt = radR.subs(R, Rt).doit(), angS.subs(S, St).doit()
assert val(T_r(Et) / E + St * (radRt + lam * Rt)) < 1e-25
assert val(T_r(Et) / E + St * (radRt + (lam + 2 * a * mz * w) * Rt)) > 1e-3
bad = lambda f: (a**2 * x**2 * T_r(f) + r**2 * T_th(f)) / rho2
assert val(H(Carter(Et)) - Carter(H(Et))) < 1e-25 and val(H(bad(Et)) - bad(H(Et))) > 1e-3
print("3. T^r, T^theta and K_s on separated functions (eigenvalue -lambda): OK  (%d s)" % (time.time() - T0))

# 4. s = 0: geometric form.  Coordinates (t, r, theta, phi) -> here (t, r, x, phi) with x = cos(theta).
th = sp.Symbol('theta', positive=True)
X = (t, r, th, ph)
st, ct = sp.sin(th), sp.cos(th)
rho2t = r**2 + a**2 * ct**2
ell = sp.Matrix([(r**2 + a**2) / Dl, 1, 0, a / Dl])
kk = sp.Matrix([(r**2 + a**2), -Dl, 0, a]) / (2 * rho2t)
mm = sp.Matrix([I * a * st, 0, 1, I / st]) / (sp.sqrt(2) * (r + I * a * ct))
mb = mm.conjugate()
ginv = (-(ell * kk.T + kk * ell.T) + mm * mb.T + mb * mm.T).applyfunc(sp.simplify)
Kup = (a**2 * ct**2 * (ell * kk.T + kk * ell.T) + r**2 * (mm * mb.T + mb * mm.T)).applyfunc(sp.simplify)
# metric
gdd = sp.zeros(4, 4)
gdd[0, 0] = -(1 - 2 * m * r / rho2t)
gdd[0, 3] = gdd[3, 0] = -2 * a * m * r * st**2 / rho2t
gdd[1, 1] = rho2t / Dl
gdd[2, 2] = rho2t
gdd[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * st**2 / rho2t) * st**2
assert (ginv * gdd).applyfunc(sp.simplify) == sp.eye(4)
# K^{ab} = g^{ac} g^{bd} K_{cd} with the covariant tensor of Volume 1:  K = (r^2+a^2)(k ell + ell k)_{V1} + r^2 g = rho^2 (ell k + k ell) + r^2 g
# principal null vectors of Volume 1 (k ingoing, ell outgoing; k.ell = - rho^2/(r^2+a^2))
k1 = sp.Matrix([(r**2 + a**2) / Dl, -1, 0, a / Dl])
l1 = sp.Matrix([sp.Rational(1, 2), Dl / (2 * (r**2 + a**2)), 0, a / (2 * (r**2 + a**2))])
assert sp.simplify((k1.T * gdd * l1)[0] + rho2t / (r**2 + a**2)) == 0 and sp.simplify((k1.T * gdd * k1)[0]) == 0 and sp.simplify((l1.T * gdd * l1)[0]) == 0
k1_d, l1_d = gdd * k1, gdd * l1
Kdd = (r**2 + a**2) * (k1_d * l1_d.T + l1_d * k1_d.T) + r**2 * gdd
assert (ginv * Kdd * ginv - Kup).applyfunc(sp.simplify) == sp.zeros(4, 4)
Phi = sp.Function('Phi')(t, r, th, ph)
sqrtg = rho2t * st
dPhi = sp.Matrix([sp.diff(Phi, c) for c in X])
box = sum(sp.diff(sqrtg * (ginv * dPhi)[i], X[i]) for i in range(4)) / sqrtg
KPhi = sum(sp.diff(sqrtg * (Kup * dPhi)[i], X[i]) for i in range(4)) / sqrtg
# the operators above, for s = 0, on a function of (t, r, theta, phi): substitute x = cos(theta)
G = sp.Function('G')(t, r, x, ph)


def to_theta(expr):
    """Expression in derivatives of G(t,r,x,phi) -> the same in terms of Phi(t,r,theta,phi), with x = cos(theta)."""
    e = expr.subs(s, 0).doit()
    # chain rule: G_x = - Phi_theta / sin, G_xx = (Phi_thth - cot Phi_th)/sin^2 ; mixed derivatives similarly
    reps = {}
    for d in e.atoms(sp.Derivative):
        nx = sum(c for v, c in d.variable_count if v == x)
        others = [(v, c) for v, c in d.variable_count if v != x]
        base = Phi
        if nx == 1:
            base = -sp.diff(Phi, th) / st
        elif nx == 2:
            base = (sp.diff(Phi, th, 2) - ct / st * sp.diff(Phi, th)) / st**2
        elif nx > 2:
            raise ValueError
        for v, c in others:
            base = sp.diff(base, v, c)
        reps[d] = base
    return e.subs(reps).subs(G, Phi).subs(x, ct)


assert sp.simplify(to_theta(T_r(G) + T_th(G)) + rho2t * box) == 0
assert sp.simplify(to_theta(Carter(G)) - KPhi) == 0
print("4a. rho^2 Box = -T_0 and K_0 Phi = nabla_a (K^{ab} nabla_b Phi): OK  (%d s)" % (time.time() - T0))
# quadratic forms K^{ab} p_a p_b and g^{ab} p_a p_b
p = sp.symbols('p_t p_r p_theta p_varphi', real=True)
pv = sp.Matrix(p)
Hg = (pv.T * ginv * pv)[0]
HK = (pv.T * Kup * pv)[0]
br_r = ((r**2 + a**2) * p[0] + a * p[3])**2 / Dl - Dl * p[1]**2
br_th = p[2]**2 + (p[3] / st + a * st * p[0])**2
assert sp.simplify(HK - (a**2 * ct**2 * br_r + r**2 * br_th) / rho2t) == 0
assert sp.simplify(Hg - (br_th - br_r) / rho2t) == 0
# Killing equation: {K^{ab} p_a p_b, g^{cd} p_c p_d} = 0 (Poisson bracket on the cotangent bundle) <=> nabla_(a K_bc) = 0.
# The bracket is computed in the coordinates (t, r, x = cos(theta), phi), with p_theta = - sin(theta) p_x (canonical transformation).
px = sp.Symbol('p_x', real=True)
Y = (t, r, x, ph)
q = (p[0], p[1], px, p[3])
br_r_x = br_r
br_th_x = sin2 * px**2 + p[3]**2 / sin2 + 2 * a * p[0] * p[3] + a**2 * sin2 * p[0]**2
assert sp.simplify(sp.expand(br_th_x.subs(x, ct).subs(px, -p[2] / st) - br_th)) == 0
HKx = (a**2 * x**2 * br_r_x + r**2 * br_th_x) / rho2
Hgx = (br_th_x - br_r_x) / rho2
PB = sum(sp.diff(HKx, Y[i]) * sp.diff(Hgx, q[i]) - sp.diff(HKx, q[i]) * sp.diff(Hgx, Y[i]) for i in range(4))
assert sp.simplify(sp.numer(sp.together(PB))) == 0
print("4b. K(p,p) and g(p,p) in terms of the two brackets; Poisson bracket {K(p,p), g(p,p)} = 0: OK  (%d s)" % (time.time() - T0))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
