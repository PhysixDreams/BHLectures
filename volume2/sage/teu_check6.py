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

Run:  python3 teu_check6.py      (about 5 min, mostly for the commutator on an arbitrary function)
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

# 4. s = 0: geometric form, in the coordinates (t, r, x = cos(theta), phi); y := sin(theta) = sqrt(1 - x^2);
#    d/dtheta = - y d/dx; components along d/dx = - y * (components along d/dtheta); sqrt(-g) = rho^2 in these coordinates.
y = sp.sqrt(sin2)
Y = (t, r, x, ph)
zb = r + I * a * x                                               # conj(zeta)
ell = sp.Matrix([(r**2 + a**2) / Dl, 1, 0, a / Dl])              # Kinnersley tetrad
kk = sp.Matrix([(r**2 + a**2), -Dl, 0, a]) / (2 * rho2)
mm = sp.Matrix([I * a * y, 0, -y, I / y]) / (sp.sqrt(2) * zb)
mb = sp.Matrix([-I * a * y, 0, -y, -I / y]) / (sp.sqrt(2) * (r - I * a * x))


def msimp(M_):
    return M_.applyfunc(lambda e: sp.factor(sp.radsimp(sp.expand(sp.together(e)))))


ginv = msimp(-(ell * kk.T + kk * ell.T) + mm * mb.T + mb * mm.T)
Kup = msimp(a**2 * x**2 * (ell * kk.T + kk * ell.T) + r**2 * (mm * mb.T + mb * mm.T))
# Kerr metric in the coordinates (t, r, x, phi): g_xx = rho^2/(1 - x^2)
gdd = sp.zeros(4, 4)
gdd[0, 0] = -(1 - 2 * m * r / rho2)
gdd[0, 3] = gdd[3, 0] = -2 * a * m * r * sin2 / rho2
gdd[1, 1] = rho2 / Dl
gdd[2, 2] = rho2 / sin2
gdd[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * sin2 / rho2) * sin2
assert msimp(ginv * gdd) == sp.eye(4)
assert sp.simplify(gdd.det() + rho2**2) == 0
# K^{ab} = g^{ac} g^{bd} K_{cd} with the covariant tensor of Volume 1:  K = (r^2+a^2)(k ell + ell k)_{V1} + r^2 g
# principal null vectors of Volume 1 (k ingoing, ell outgoing; k.ell = - rho^2/(r^2+a^2))
k1 = sp.Matrix([(r**2 + a**2) / Dl, -1, 0, a / Dl])
l1 = sp.Matrix([sp.Rational(1, 2), Dl / (2 * (r**2 + a**2)), 0, a / (2 * (r**2 + a**2))])
assert sp.simplify((k1.T * gdd * l1)[0] + rho2 / (r**2 + a**2)) == 0 and sp.simplify((k1.T * gdd * k1)[0]) == 0 and sp.simplify((l1.T * gdd * l1)[0]) == 0
k1_d, l1_d = gdd * k1, gdd * l1
Kdd = (r**2 + a**2) * (k1_d * l1_d.T + l1_d * k1_d.T) + r**2 * gdd
assert msimp(ginv * Kdd * ginv - Kup) == sp.zeros(4, 4)
# components (K_contravariant):  rho^2 K = a^2 x^2 (-Delta d_r d_r + calK calK/Delta) + r^2 (d_theta d_theta + Qt Qt)
calK = sp.Matrix([r**2 + a**2, 0, 0, a])
Qt = sp.Matrix([a * y, 0, 0, 1 / y])
dr_, dth_ = sp.Matrix([0, 1, 0, 0]), sp.Matrix([0, 0, -y, 0])
P_r = -Dl * dr_ * dr_.T + calK * calK.T / Dl
P_th = dth_ * dth_.T + Qt * Qt.T
assert msimp(rho2 * Kup - (a**2 * x**2 * P_r + r**2 * P_th)) == sp.zeros(4, 4)
assert msimp(rho2 * ginv - (P_th - P_r)) == sp.zeros(4, 4)
G = sp.Function('G')(t, r, x, ph)
dG = sp.Matrix([sp.diff(G, c) for c in Y])
box = sum(sp.diff(rho2 * (ginv * dG)[i], Y[i]) for i in range(4)) / rho2
KG = sum(sp.diff(rho2 * (Kup * dG)[i], Y[i]) for i in range(4)) / rho2
assert zero((T_r(G) + T_th(G)).subs(s, 0) + rho2 * box)
assert zero(Carter(G).subs(s, 0) - KG)
print("4a. inverse metric, K^{ab} (tetrad form = Vol. 1 form = Eq. K_contravariant), rho^2 Box = -T_0, K_0 Phi = nabla_a (K^{ab} nabla_b Phi): OK  (%d s)" % (time.time() - T0))
# quadratic forms and Killing equation: {K^{ab} p_a p_b, g^{cd} p_c p_d} = 0 (Poisson bracket) <=> nabla_(a K_bc) = 0
q = sp.symbols('p_t p_r p_x p_varphi', real=True)
qv = sp.Matrix(q)
HK = sp.factor(sp.together((qv.T * Kup * qv)[0]))
Hg = sp.factor(sp.together((qv.T * ginv * qv)[0]))
PB = sum(sp.diff(HK, Y[i]) * sp.diff(Hg, q[i]) - sp.diff(HK, q[i]) * sp.diff(Hg, Y[i]) for i in range(4))
assert sp.simplify(sp.numer(sp.together(PB))) == 0
# Eq. (Carter_constant), with p_theta = - sin(theta) p_x, E = -p_t, L = p_phi
En, Ln, pth = sp.symbols('E L p_theta', real=True)
Kc = (a**2 * x**2 * (((r**2 + a**2) * En - a * Ln)**2 / Dl - Dl * q[1]**2) + r**2 * (pth**2 + (Ln / y - a * En * y)**2)) / rho2
assert sp.simplify(HK.subs({q[0]: -En, q[3]: Ln, q[2]: -pth / y}) - Kc) == 0
print("4b. Poisson bracket {K(p,p), g(p,p)} = 0; expression of K(p,p) in terms of E, L, p_r, p_theta: OK  (%d s)" % (time.time() - T0))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
