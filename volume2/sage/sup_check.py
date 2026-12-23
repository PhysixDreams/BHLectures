#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Extraction of energy by waves: the mechanism": checks (SymPy, NumPy).

 1. inverse Kerr metric in advanced Kerr coordinates, determinant, gradient of r, chi null on the horizon, area element;
 2. scalar field: P^r - Omega_H M^r on the horizon; helical symmetry: omega M^r = m_az P^r;
 3. electromagnetic field: T(chi,chi) = g(e,e)/mu_0 >= 0 on the horizon, computed with mu_0 = 4 pi (random field tensors);
 4. the step model.

Run:  python3 sup_check.py      (about 30 s)
"""
import time
import numpy as np
import sympy as sp

T0 = time.time()
I = sp.I
v, r, th, ph = sp.symbols('v r theta varphi', real=True)
m, a = sp.symbols('m a', positive=True)
X = (v, r, th, ph)
st, ct = sp.sin(th), sp.cos(th)
rho2 = r**2 + a**2 * ct**2
Dl = r**2 - 2 * m * r + a**2

# 1. metric of Volume 1, Eq. (ker:metric_Kerr_coord), coordinates (v, r, theta, tilde-phi)
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * m * r / rho2)
g[0, 1] = g[1, 0] = 1
g[0, 3] = g[3, 0] = -2 * a * m * r * st**2 / rho2
g[1, 3] = g[3, 1] = -a * st**2
g[2, 2] = rho2
g[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * st**2 / rho2) * st**2
dr_ = sp.Matrix([0, 1, 0, 0])
dth_ = sp.Matrix([0, 0, 1, 0])
calK = sp.Matrix([r**2 + a**2, 0, 0, a])
Qt = sp.Matrix([a * st, 0, 0, 1 / st])
ginv = (Dl * dr_ * dr_.T + dr_ * calK.T + calK * dr_.T + dth_ * dth_.T + Qt * Qt.T) / rho2
assert (ginv * g).applyfunc(sp.simplify) == sp.eye(4)
assert sp.simplify(g.det() + rho2**2 * st**2) == 0
rp = m + sp.sqrt(m**2 - a**2)
OmH = a / (2 * m * rp)
chi = sp.Matrix([1, 0, 0, OmH])
gradr = ginv[:, 1]
assert sp.simplify(sp.simplify((rho2 * gradr - (rp**2 + a**2) * chi).subs(r, rp))) == sp.zeros(4, 1)
assert sp.simplify((chi.T * g * chi)[0].subs(r, rp)) == 0
assert sp.simplify(OmH - a / (rp**2 + a**2)) == 0
# area element of the cross-sections of the horizon
q2 = g.extract([2, 3], [2, 3]).subs(r, rp)
assert sp.simplify(q2.det() - (rp**2 + a**2)**2 * st**2) == 0
print("1. inverse metric, determinant, grad r = (r_+^2+a^2) chi / rho^2 on H, chi null on H, area element: OK  (%d s)" % (time.time() - T0))

# 2. scalar field (mass mu): T_ab = d_a Phi d_b Phi - (1/2) g_ab (dPhi.dPhi + mu^2 Phi^2)
mu = sp.Symbol('mu', positive=True)
Phi = sp.Function('Phi')(*X)
dPhi = sp.Matrix([sp.diff(Phi, c) for c in X])
norm = (dPhi.T * ginv * dPhi)[0] + mu**2 * Phi**2
Tdd = dPhi * dPhi.T - g * norm / 2
Tud = ginv * Tdd                                     # T^a_b
xi, eta = sp.Matrix([1, 0, 0, 0]), sp.Matrix([0, 0, 0, 1])
Pr = -(Tud * xi)[1]
Mr = (Tud * eta)[1]
chiPhi = sp.diff(Phi, v) + OmH * sp.diff(Phi, ph)
# derivatives of Phi evaluated at r = r_+ : replace by independent symbols
d_v, d_r, d_p, d_t = sp.symbols('Phi_v Phi_r Phi_p Phi_th')
def at_horizon(e):
    e = e.subs({sp.diff(Phi, v): d_v, sp.diff(Phi, r): d_r, sp.diff(Phi, ph): d_p, sp.diff(Phi, th): d_t})
    return sp.simplify(e.subs(r, rp))
e2 = at_horizon(rho2 * (Pr - OmH * Mr) + (rp**2 + a**2) * chiPhi**2)
assert e2 == 0
# helical symmetry: Phi = f(r, theta, m_az*phi - omega*v)  =>  omega M^r = m_az P^r  (all r)
w, mz = sp.symbols('omega m_az', real=True)
f = sp.Function('f')
Phih = f(r, th, mz * ph - w * v)
f1, f2, f3 = sp.symbols('f_r f_th f_u')                 # partial derivatives of f with respect to its three arguments
dPh = sp.Matrix([-w * f3, f1, f2, mz * f3])
normh = (dPh.T * ginv * dPh)[0] + mu**2 * Phih**2
Tudh = ginv * (dPh * dPh.T - g * normh / 2)
assert sp.simplify(w * (Tudh * eta)[1] + mz * (Tudh * xi)[1]) == 0
# negative control: without the helical symmetry (generic derivatives), the relation fails
gen = sp.Matrix([d_v, d_r, d_t, d_p])
Tg = ginv * (gen * gen.T - g * ((gen.T * ginv * gen)[0]) / 2)
assert sp.simplify(w * (Tg * eta)[1] + mz * (Tg * xi)[1]) != 0
print("2. scalar field: rho^2 (P^r - Omega_H M^r) = -(r_+^2+a^2) (chi Phi)^2 on H; omega M^r = m_az P^r: OK  (%d s)" % (time.time() - T0))

# 3. electromagnetic field on the horizon: T(chi,chi) = g(e,e)/(4 pi) in Gaussian units (g(e,e)/mu_0 in the units of the text),
#    e_a = F_{ab} chi^b, and it is >= 0
rng = np.random.default_rng(1)
for trial in range(200):
    mv, av = 1.0, rng.uniform(0.05, 0.99)
    thv = rng.uniform(0.2, np.pi - 0.2)
    rpv = mv + np.sqrt(mv**2 - av**2)
    num = {m: mv, a: av, th: thv, r: rpv}
    gn = np.array(g.subs(num), dtype=float)
    gi = np.linalg.inv(gn)
    chin = np.array([1.0, 0.0, 0.0, av / (2 * mv * rpv)])
    assert abs(chin @ gn @ chin) < 1e-12
    F = rng.normal(size=(4, 4))
    F = F - F.T
    Fud = F @ gi                                              # F_a^mu
    Tem = (F @ gi @ F.T - 0.25 * gn * np.trace(F @ gi @ F.T @ gi)) / (4 * np.pi)   # F_{a mu} F_b^mu - (1/4) g F^2
    e = F @ chin
    lhs = chin @ Tem @ chin
    rhs = (e @ gi @ e) / (4 * np.pi)
    assert abs(lhs - rhs) < 1e-9 * (1 + abs(lhs)) and rhs > -1e-10
print("3. electromagnetic field: T(chi,chi) = g(e,e)/(4 pi) >= 0 on H (200 random field tensors): OK")

# 4. step model
k = sp.Symbol('k', real=True)
Ainc, Aref = (w + k) / (2 * w), (w - k) / (2 * w)
assert sp.simplify(Ainc + Aref - 1) == 0 and sp.simplify(w * (Ainc - Aref) - k) == 0
assert sp.simplify(Ainc**2 - Aref**2 - k / w) == 0
assert sp.simplify(Aref**2 / Ainc**2 - 1 + 4 * w * k / (w + k)**2) == 0
# scalar potential: V -> k^2 at the horizon and omega^2 at infinity (s = 0)
lam = sp.Symbol('lambda', real=True)
Kf = (r**2 + a**2) * w - a * mz
G = r * Dl / (r**2 + a**2)**2
V = (Kf**2 - lam * Dl) / (r**2 + a**2)**2 - G**2 - Dl / (r**2 + a**2) * sp.diff(G, r)
assert sp.simplify(V.subs(r, rp) - (w - mz * OmH)**2) == 0 and sp.limit(V, r, sp.oo) == w**2
# conservation relation of the one-dimensional model on a smooth potential W = k^2 + (w^2 - k^2)(1 + tanh x)/2 + bump
from scipy.integrate import solve_ivp
for (wv, kv) in ((1.3, 0.7), (0.8, -0.5), (0.6, -1.4), (-0.9, 0.4)):
    Wf = lambda xx: kv**2 + (wv**2 - kv**2) * (1 + np.tanh(xx)) / 2 + 0.8 * np.exp(-(xx - 1.0)**2)
    x0, x1 = -25.0, 25.0
    y0 = [np.exp(-1j * kv * x0), -1j * kv * np.exp(-1j * kv * x0)]
    sol = solve_ivp(lambda xx, y: [y[1], -Wf(xx) * y[0]], [x0, x1], y0, rtol=1e-11, atol=1e-13)
    Y1, dY1 = sol.y[0, -1], sol.y[1, -1]
    Ai = (Y1 + dY1 / (-1j * wv)) / 2 * np.exp(1j * wv * x1)
    Ar = (Y1 - dY1 / (-1j * wv)) / 2 * np.exp(-1j * wv * x1)
    assert abs(abs(Ai)**2 - abs(Ar)**2 - kv / wv) < 1e-7
print("4. step model; limits of the potential of the scalar field; |A_inc|^2 - |A_ref|^2 = k/omega on a smooth potential: OK  (%d s)" % (time.time() - T0))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
