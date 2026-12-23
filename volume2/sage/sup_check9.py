#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "The extremal Kerr black hole": checks.

 A. symbolic (SymPy):
    A1. rho^2 Box in advanced Kerr coordinates, from the metric;
    A2. commutation with Y = d_r (at fixed v): equation obeyed by Phi_n := Y^n Phi, n = 1, 2, 3;
    A3. horizon identities (any a <= m, axisymmetric fields; and with the azimuthal terms);
    A4. wave equation in the coordinates (tt = v - r, r, theta) used by the evolution code;
    A5. extremal case: tortoise functions, radial equation in the variable zeta = 1/(r - m), radial equation for the
        function f of the Kerr coordinates, recurrence of its formal series, exponents at the threshold frequency;
    A6. sphere means of the Legendre polynomials; axisymmetric modes carry no Aretakis charge;
    A7. similarity solution near the extremal horizon.
 B. radial equation of the extremal black hole (mpmath): divergence of the formal series at the horizon; solution
    regular on the horizon, energy fluxes and amplification factor Z at a = m; exponents delta^2 at the threshold.
 C. time evolution of axisymmetric fields (module kerr_axi_wave.py): conservation of the Aretakis charge and horizon
    identities for a/m = 1, 0.999, 0.9; non-decay of Y Phi and linear growth of Y^2 Phi for a = m; data supported
    away from the horizon; convergence test; similarity profile near the horizon.  Produces gen/sup_aretakis_fig.tex and gen/sup_aretakis_table.tex.

Run:  python3 sup_check9.py            (about 15 min on two cores; part A and B1-B3 alone, with the option --fast: a few seconds)
"""
import sys
import time
import os
import pickle
import subprocess
import numpy as np
import sympy as sp
import mpmath as mp

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAST = '--fast' in sys.argv

# ======================================================================================================================
print("A. symbolic checks")
v, r, th, ph = sp.symbols('v r theta tph', real=True)
a, m = sp.symbols('a m', positive=True)
rho2 = r**2 + a**2 * sp.cos(th)**2
Delta = r**2 - 2 * m * r + a**2
s2 = sp.sin(th)**2
X = [v, r, th, ph]
g = sp.zeros(4)                                                           # Kerr metric in advanced Kerr coordinates (Vol. 1, Eq. (ker:metric_Kerr_coord))
g[0, 0] = -(1 - 2 * m * r / rho2)
g[0, 1] = g[1, 0] = 1
g[0, 3] = g[3, 0] = -2 * a * m * r * s2 / rho2
g[1, 3] = g[3, 1] = -a * s2
g[2, 2] = rho2
g[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * s2 / rho2) * s2
ginv = sp.simplify(g.inv())
assert sp.simplify(g.det() + rho2**2 * s2) == 0
Phi = sp.Function('Phi')(v, r, th, ph)
sq = rho2 * sp.sin(th)
box = sum(sp.diff(sq * ginv[i, j] * sp.diff(Phi, X[j]), X[i]) for i in range(4) for j in range(4)) / sq


def L0(F):
    """rho^2 Box in advanced Kerr coordinates."""
    return (sp.diff(Delta * sp.diff(F, r), r) + 2 * (r**2 + a**2) * sp.diff(F, v, r) + 2 * r * sp.diff(F, v) + 2 * a * sp.diff(F, r, ph)
            + a**2 * s2 * sp.diff(F, v, 2) + 2 * a * sp.diff(F, v, ph) + sp.diff(sp.sin(th) * sp.diff(F, th), th) / sp.sin(th) + sp.diff(F, ph, 2) / s2)


assert sp.simplify(sp.expand(rho2 * box - L0(Phi))) == 0
print("   A1. rho^2 Box Phi = d_r(Delta d_r Phi) + 2(r^2+a^2) d_v d_r Phi + 2 r d_v Phi + 2a d_r d_tph Phi + a^2 sin^2 d_v^2 Phi + 2a d_v d_tph Phi + Lap_S2 Phi + sin^-2 d_tph^2 Phi: OK")

# A2. level equations
for n in range(1, 4):
    Pn = sp.diff(Phi, r, n)
    lhs = sp.diff(L0(Phi), r, n)
    rhs = (L0(Pn) + n * sp.diff(Delta, r) * sp.diff(Pn, r) + n * (n + 1) * Pn + 4 * n * r * sp.diff(Pn, v) + 2 * n**2 * sp.diff(Phi, v, r, n - 1))
    assert sp.simplify(sp.expand(lhs - rhs)) == 0
print("   A2. Y^n (rho^2 Box Phi) = rho^2 Box Phi_n + n Delta' Y Phi_n + n(n+1) Phi_n + 4 n r d_v Phi_n + 2 n^2 d_v Phi_{n-1}, n = 1, 2, 3 (general a, no symmetry): OK")

# A3. horizon identities: evaluate the level equation at r = r_+ (Delta = 0, Delta' = r_+ - r_-)
rpl, rmi = sp.symbols('r_+ r_-', positive=True)
par = {m: (rpl + rmi) / 2, a: sp.sqrt(rpl * rmi)}
for n in range(0, 4):
    Pn = sp.diff(Phi, r, n)
    lev = L0(Pn) + n * sp.diff(Delta, r) * sp.diff(Pn, r) + n * (n + 1) * Pn + 4 * n * r * sp.diff(Pn, v) + (2 * n**2 * sp.diff(Phi, v, r, n - 1) if n else 0)
    Pn1 = sp.diff(Phi, r, n + 1)
    kap = (rpl - rmi) / (4 * m * rpl)
    OmH = a / (2 * m * rpl)
    ident = (4 * m * rpl * (sp.diff(Pn1, v) + OmH * sp.diff(Pn1, ph) + (n + 1) * kap * Pn1) + (4 * n + 2) * rpl * sp.diff(Pn, v) + n * (n + 1) * Pn
             + (2 * n**2 * sp.diff(Phi, v, r, n - 1) if n else 0) + a**2 * s2 * sp.diff(Pn, v, 2) + 2 * a * sp.diff(Pn, v, ph)
             + sp.diff(sp.sin(th) * sp.diff(Pn, th), th) / sp.sin(th) + sp.diff(Pn, ph, 2) / s2)
    diff = (lev - ident).subs(par).doit()
    # at r = r_+ : Delta = 0, so the terms Delta * (...) drop; substitute Delta = (r - r_+)(r - r_-)
    diff = sp.simplify(sp.expand(diff).subs(r, rpl))
    assert diff == 0, (n, diff)
print("   A3. on the horizon: 4 m r_+ [chi + (n+1) kappa] Phi_{n+1} + (4n+2) r_+ d_v Phi_n + n(n+1) Phi_n + 2 n^2 d_v Phi_{n-1} + a^2 sin^2 d_v^2 Phi_n + 2a d_v d_tph Phi_n + Lap_S2 Phi_n + sin^-2 d_tph^2 Phi_n = 0, n = 0..3: OK")

# A4. coordinates (tt = v - r, r, theta), axisymmetric field
tt = sp.Symbol('tt', real=True)
Psi = sp.Function('Psi')(tt, r, th)
G = sp.Function('G')(v, r, th)
L0G = L0(G)
# chain rule: G(v, r, th) = Psi(v - r, r, th):  d_v -> d_tt,  d_r|_v -> d_r - d_tt
Dr = lambda F: sp.diff(F, r) - sp.diff(F, tt)
L0Psi = (Dr(Delta * Dr(Psi)) + 2 * (r**2 + a**2) * sp.diff(Dr(Psi), tt) + 2 * r * sp.diff(Psi, tt) + a**2 * s2 * sp.diff(Psi, tt, 2)
         + sp.diff(sp.sin(th) * sp.diff(Psi, th), th) / sp.sin(th))
KS = (-(r**2 + 2 * m * r + a**2 * sp.cos(th)**2) * sp.diff(Psi, tt, 2) + 4 * m * r * sp.diff(Psi, tt, r) + 2 * m * sp.diff(Psi, tt)
      + sp.diff(Delta * sp.diff(Psi, r), r) + sp.diff(sp.sin(th) * sp.diff(Psi, th), th) / sp.sin(th))
assert sp.simplify(sp.expand(L0Psi - KS)) == 0
# explicit test of the chain rule on a function
Gex = sp.exp(-v**2 / 5) * sp.cos(th) * (1 + r**3) + sp.sin(v * r) * sp.sin(th)**2
Pex = Gex.subs(v, tt + r)
lhs = L0(Gex).subs(v, tt + r)
rhs = KS.subs(Psi, Pex).doit()
assert sp.simplify(lhs - rhs) == 0
print("   A4. (rho^2 + 2 m r) Phi_tt,tt - 4 m r Phi_tt,r - 2 m Phi_tt = d_r(Delta d_r Phi) + Lap_S2 Phi in the coordinates (tt = v - r, r, theta): OK")

# A5. extremal case
x, om, lam, mz, k = sp.symbols('x omega lambda mm k', real=True)
zeta = sp.Symbol('zeta', positive=True)
rs_ext = (m + x) + 2 * m * sp.log(x / m) - 2 * m**2 / x                    # r_*  for a = m, x = r - m
arsharp = -m / x                                                          # a r_sharp
assert sp.simplify(sp.diff(rs_ext, x) - ((m + x)**2 + m**2) / x**2) == 0 and sp.simplify(sp.diff(arsharp, x) - m / x**2) == 0
Kx = ((m + x)**2 + m**2) * om - m * mz
kk = om - mz / (2 * m)
assert sp.expand(Kx - (2 * m**2 * kk + 2 * m * om * x + om * x**2)) == 0
Rf = sp.Function('R')
# radial equation: (Delta R')' + (K^2/Delta - lambda) R = 0 with Delta = x^2;  with zeta = 1/x:  R_zz + (K^2 - lambda/zeta^2) R = 0
Rz = Rf(zeta)
Rx = Rz.subs(zeta, 1 / x)
eqx = sp.diff(x**2 * sp.diff(Rx, x), x) + (Kx**2 / x**2 - lam) * Rx
eqz = (sp.diff(Rz, zeta, 2) + (Kx.subs(x, 1 / zeta)**2 - lam / zeta**2) * Rz)
test = sp.exp(sp.I * 3 * zeta) * zeta**2 + sp.sin(zeta)                   # explicit test function
e1 = eqx.subs(Rf, sp.Lambda(zeta, test)).doit()
e2 = (zeta**2 * eqz).subs(Rz, test).doit().subs(zeta, 1 / x)
assert sp.simplify(e1 - e2) == 0
# equation for f, R = exp(-i(omega r_* - a mm r_sharp)) f :  x^2 f'' + (2x - 2 i K) f' - (2 i omega r + lambda) f = 0
f = sp.Function('f')(x)
phase = sp.exp(-sp.I * (om * rs_ext - mz * arsharp))
Rphys = phase * f
eqR = sp.diff(x**2 * sp.diff(Rphys, x), x) + (Kx**2 / x**2 - lam) * Rphys
eqf = x**2 * sp.diff(f, x, 2) + (2 * x - 2 * sp.I * Kx) * sp.diff(f, x) - (2 * sp.I * om * (m + x) + lam) * f
assert sp.simplify(sp.expand(eqR / phase - eqf)) == 0
# the same equation follows from A1 with Phi = exp(-i omega v + i mm tph) f(r) S(theta)   (radial part, Delta = x^2)
# threshold k = 0: regular singular point, indicial equation alpha(alpha+1) + mm^2 - lambda = 0 for R
al = sp.Symbol('alpha')
ind = sp.limit((sp.expand((eqx.subs(Rf, sp.Lambda(zeta, zeta**(-al))).doit()) / x**al)).subs(om, mz / (2 * m)), x, 0)
assert sp.simplify(ind - (al * (al + 1) + mz**2 - lam)) == 0
# recurrence for f = sum c_n x^n:  -2 i K_0 (n+1) c_{n+1} + [n(n+1) - 4 i m omega n - 2 i omega m - lambda] c_n - 2 i omega (n-1) c_{n-1} - 2 i omega c_{n-1} = 0
nn = sp.Symbol('n', integer=True)
cs = sp.symbols('c0:8')
fser = sum(cs[i] * x**i for i in range(8))
eqser = sp.expand(eqf.subs(f, fser).doit())
K0 = 2 * m**2 * kk
for i in range(1, 6):
    coeff = eqser.coeff(x, i)
    rec = (-2 * sp.I * K0 * (i + 1) * cs[i + 1] + (i * (i + 1) - 4 * sp.I * m * om * i - 2 * sp.I * om * m - lam) * cs[i] - 2 * sp.I * om * i * cs[i - 1])
    assert sp.simplify(sp.expand(coeff - rec)) == 0
print("   A5. extremal case: r_*, r_sharp; R_zeta,zeta + (K^2 - lambda/zeta^2) R = 0; equation and recurrence for f; exponents -1/2 +- (1/4 - mm^2 + lambda)^(1/2) at k = 0: OK")

# A6. sphere means
mu = sp.Symbol('mu')
for l in range(0, 9):
    P = sp.legendre(l, mu)
    assert sp.integrate(P, (mu, -1, 1)) == (2 if l == 0 else 0)
    val = sp.integrate((1 - mu**2) * P, (mu, -1, 1))
    assert val == {0: sp.Rational(4, 3), 2: -sp.Rational(4, 15)}.get(l, 0)
print("   A6. <P_l> = 2 delta_{l0}; <sin^2 P_l> = 4/3 (l = 0), -4/15 (l = 2), 0 otherwise: OK")

# A7. similarity solution near the extremal horizon:  Phibar = F(xi)/v,  xi = x v/m^2,  F = -c/(xi + 4)
xi_, c_, vpos = sp.symbols('xi c v_', positive=True)
Fsim = -c_ / (xi_ + 4)
assert sp.simplify(sp.diff(xi_**2 * sp.diff(Fsim, xi_), xi_) + 4 * xi_ * sp.diff(Fsim, xi_, 2)) == 0
Phib = (Fsim / vpos).subs(xi_, x * vpos / m**2)                           # function of (v, x)
Eop = sp.diff(x**2 * sp.diff(Phib, x), x) + 2 * ((m + x)**2 + m**2) * sp.diff(Phib, vpos, x) + 2 * (m + x) * sp.diff(Phib, vpos)
Eop_xi = sp.simplify(Eop.subs(x, xi_ * m**2 / vpos))                      # at fixed xi
assert sp.limit(Eop_xi * vpos, vpos, sp.oo) == 0 and sp.limit(Eop_xi * vpos**2, vpos, sp.oo).is_finite
H0s = sp.Symbol('H_0', positive=True)
An = lambda n_: 2 * sp.diff(Phib.subs(c_, 2 * m * H0s), x, n_).subs(x, 0)  # A_n = 2 d_r^n Phibar on the horizon
for n_ in range(0, 5):
    assert sp.simplify(An(n_) - (-1)**(n_ + 1) * sp.factorial(n_) * H0s * vpos**(n_ - 1) / (4**n_ * m**(2 * n_ - 1))) == 0
    assert sp.simplify(4 * m**2 * sp.diff(An(n_ + 1), vpos) + n_ * (n_ + 1) * An(n_)) == 0
print("   A7. similarity solution Phibar = -2 m^3 H_0/(v [4 m^2 + (r-m) v]): leading-order equation, A_n = (-1)^(n+1) n! H_0 v^(n-1)/(4^n m^(2n-1)), 4 m^2 A_{n+1}' = -n(n+1) A_n: OK")

# ======================================================================================================================
print("B. radial equation of the extremal black hole")
mp.mp.dps = 40
from kerr_axi_wave import mu2_matrix


def eig_axi(c2, l, lmax=40):
    """eigenvalue A and Legendre coefficients of the axisymmetric angular function: Lap S + (c2 mu^2 + A) S = 0."""
    ls = list(range(l % 2, lmax + 1, 2))
    C = mu2_matrix(ls)
    Mx = np.diag([q * (q + 1.0) for q in ls]) - c2 * C
    w_, V_ = np.linalg.eig(Mx)
    order = np.argsort(w_.real)
    idx = order[ls.index(l)]
    return w_[idx].real, dict(zip(ls, V_[:, idx].real))


# axisymmetric modes carry no Aretakis charge:  lambda <S> = a^2 omega^2 <sin^2 S>   (lambda = A + a^2 omega^2 for mm = 0)
for c2 in (0.04, 0.5, 2.0):
    for l in (0, 2, 4):
        A_, co = eig_axi(c2, l)
        meanS = 2 * co[0]
        meanS2 = 4.0 / 3 * co[0] - 4.0 / 15 * co[2]
        assert abs((A_ + c2) * meanS - c2 * meanS2) < 1e-10 * (abs(meanS) + 1e-3), (c2, l)
print("   B1. axisymmetric modes: lambda <S> = a^2 omega^2 <sin^2 S>, hence zero Aretakis charge (9 cases): OK")

# exponents at the threshold for the scalar field: delta^2 = mm^2 - lambda - 1/4, lambda = lambda_{l mm}(mm/2)
import kg_radial as kg
d2 = {}
for (l, mz_) in ((1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4), (5, 5), (6, 5), (8, 7), (4, 2), (6, 3)):
    c2 = mp.mpf(mz_)**2 / 4
    A_ = kg.eigA(l, mz_, c2, nb=24)
    lam_ = A_ + c2 - mz_**2                                               # lambda = A + a^2 omega^2 - 2 a mm omega, a omega = mm/2
    d2[(l, mz_)] = mz_**2 - lam_ - mp.mpf(1) / 4
    print("       (l, mm) = (%d, %d): delta^2 = %s" % (l, mz_, mp.nstr(d2[(l, mz_)], 6)))
assert abs(d2[(1, 1)] + mp.mpf('0.450')) < mp.mpf('1e-3')                 # value quoted in Sec. 8.5
assert d2[(1, 1)] < 0 and d2[(2, 1)] < 0 and all(d2[(q, q)] > 0 for q in (2, 3, 4, 5))
assert d2[(3, 2)] < 0 and d2[(4, 3)] < 0 and d2[(5, 4)] < 0 and d2[(6, 5)] > 0 and d2[(8, 7)] > 0
print("   B2. delta^2 < 0 for mm = 1 and for (l, mm) = (2, 1), (3, 2), (4, 3), (5, 4); delta^2 > 0 for l = mm = 2..5 and for (6, 5), (8, 7): OK")


class KGext(kg.KG):
    """radial Klein-Gordon equation of kg_radial for a = m = 1, massless field (only the routines at infinity are used)."""

    def __init__(self, mz_, w_, lam_):
        self.a, self.mz, self.w, self.lam, self.mu = mp.mpf(1), mz_, mp.mpc(w_), mp.mpc(lam_), mp.mpf(0)
        self.rp = self.rm = mp.mpf(1)
        D = [mp.mpf(1), mp.mpf(-2), mp.mpf(1)]
        dD = [mp.mpf(-2), mp.mpf(2)]
        K = [self.w - mz_, 0, self.w]
        self.p2 = kg.pmul(D, D)
        self.p1 = kg.pmul(D, dD)
        self.p0 = kg.padd(kg.pmul(K, K), kg.pscale(kg.pmul(D, [self.lam, 0, self.mu**2]), -1))
        self.q = None


class Extremal:
    """radial equation of the scalar field on the extremal Kerr black hole (m = 1), in the form
       x^2 f'' + (2x - 2iK) f' - (2 i omega r + lambda) f = 0,  R = exp(-i(omega r_* - mm a r_sharp)) f,  x = r - 1."""

    def __init__(self, om_, mz_, lam_):
        self.om, self.mz, self.lam = mp.mpf(om_), mz_, mp.mpf(lam_)
        self.k = self.om - mp.mpf(mz_) / 2
        self.K0 = 2 * self.k

    def series(self, nmax):
        om_, lam_, K0 = self.om, self.lam, self.K0
        c = [mp.mpc(1)]
        for i in range(0, nmax):
            prev = c[i - 1] if i >= 1 else 0
            c.append(((i * (i + 1) - 4j * om_ * i - 2j * om_ - lam_) * c[i] - 2j * om_ * i * prev) / (2j * K0 * (i + 1)))
        return c

    def start(self, x0):
        """f and f' at x0 from the optimally truncated formal series; returns also the size of the smallest term."""
        c = self.series(400)
        terms = [abs(c[i]) * x0**i for i in range(len(c))]
        ibest = min(range(5, len(c)), key=lambda i: terms[i])
        f0 = sum(c[i] * x0**i for i in range(ibest))
        f1 = sum(i * c[i] * x0**(i - 1) for i in range(1, ibest))
        return f0, f1, terms[ibest], ibest

    def rhs(self, x_, y):
        Kx_ = 2 * self.k + 2 * self.om * x_ + self.om * x_**2
        return [y[1], (-(2 * x_ - 2j * Kx_) * y[1] + (2j * self.om * (1 + x_) + self.lam) * y[0]) / x_**2]

    def integrate(self, x0, x1):
        f0, f1, err, ib = self.start(x0)
        sol = mp.odefun(self.rhs, x0, [f0, f1], tol=mp.mpf(10)**(-25))
        y = sol(x1)
        return y[0], y[1], err

    def amplitudes(self, x1=mp.mpf(60)):
        """B^inc, B^ref (R ~ B^inc e^{-i omega r_*}/r + B^ref e^{+i omega r_*}/r) from the values at r = 1 + x1,
        using the asymptotic series of the two solutions at infinity (module kg_radial, massless field, a = 1)."""
        fx, dfx, err = self.integrate(min(mp.mpf('0.02'), abs(self.k) / 10), x1)   # truncation error of the series ~ exp(-4|k|/x0)
        rs = (1 + x1) + 2 * mp.log(x1) - 2 / x1
        ph_ = mp.exp(-1j * (self.om * rs + self.mz / x1))                 # exp(-i(omega r_* - mm a r_sharp)), a r_sharp = -1/x
        dph = -1j * (self.om * ((1 + x1)**2 + 1) / x1**2 - self.mz / x1**2) * ph_
        R, dR = ph_ * fx, dph * fx + ph_ * dfx
        eq = KGext(self.mz, self.om, self.lam)
        r1 = 1 + x1
        Ro, dRo = eq.at_infinity(r1, outgoing=True)[:2]                   # ~ e^{+i omega r_*}/r  (up to its own normalization)
        # the ingoing solution at infinity is the complex conjugate of the outgoing one (real omega, lambda)
        Ri, dRi = mp.conj(Ro), mp.conj(dRo)
        det = Ri * dRo - Ro * dRi
        Binc = (R * dRo - Ro * dR) / det
        Bref = (Ri * dR - R * dRi) / det
        return Binc, Bref, Ro, dRo, r1, err


def check_extremal(om_, l, mz_):
    c2 = mp.mpf(om_)**2
    A_ = kg.eigA(l, mz_, c2)
    lam_ = A_ + c2 - 2 * mz_ * mp.mpf(om_)
    ex = Extremal(om_, mz_, lam_)
    Binc, Bref, Ro, dRo, r1, err = ex.amplitudes()
    # conserved current Delta Im(conj(R) R'):  -2 m^2 k |f(0)|^2 at the horizon (f(0) = 1);  W_out (|Bref|^2 - |Binc|^2) at infinity
    Wout = (r1 - 1)**2 * mp.im(mp.conj(Ro) * dRo)
    lhs = -2 * ex.k
    rhs = Wout * (abs(Bref)**2 - abs(Binc)**2)
    Z = abs(Bref)**2 / abs(Binc)**2 - 1
    return ex, lhs, rhs, Z, err


# divergence of the formal series: |c_{n+1}/c_n| ~ n/(4 m^2 |k|)
ex0 = Extremal('0.3', 1, 1.9)
cser = ex0.series(120)
ratio = abs(cser[120] / cser[119]) / (119 / (4 * abs(ex0.k)))
assert abs(ratio - 1) < 0.05, ratio
print("   B3. formal series of f at the horizon: |c_{n+1}/c_n| / (n/(4 m^2 |k|)) = %s at n = 119 (factorial divergence): OK" % mp.nstr(ratio, 5))

if not FAST:
    Zext = {}
    for (om_, l, mz_) in (('0.30', 1, 1), ('0.40', 1, 1), ('0.45', 1, 1), ('0.60', 1, 1), ('0.80', 2, 2), ('0.95', 2, 2), ('0.20', 1, 0)):
        ex, lhs, rhs, Z, err = check_extremal(om_, l, mz_)
        assert abs(lhs - rhs) < mp.mpf(10)**(-8) * (1 + abs(lhs)), (om_, l, mz_, lhs, rhs, err)
        assert (Z > 0) == (ex.om * ex.k < 0)
        Zext[(om_, l, mz_)] = Z
        print("       a = m, (l, mm) = (%d, %d), m omega = %s: k = %s, Z = %s  [flux balance %s; truncation %s]" % (l, mz_, om_, mp.nstr(ex.k, 4), mp.nstr(Z, 6), mp.nstr(abs(lhs - rhs), 2), mp.nstr(err, 2)))

    def Z_sub(a_, l, mz_, om_):
        """amplification factor for a < m, from the Frobenius solution at the horizon (module kg_radial)."""
        a_, om_ = mp.mpf(a_), mp.mpf(om_)
        c2 = a_**2 * om_**2
        lam_ = kg.eigA(l, mz_, c2) + c2 - 2 * a_ * mz_ * om_
        eq = kg.KG(a_, mz_, om_, lam_, mp.mpf(0))
        r1 = mp.mpf(61)
        R_, dR_ = eq.from_horizon(r1, mp.mpf(1))
        Ro, dRo = eq.at_infinity(r1, outgoing=True)[:2]
        Ri, dRi = mp.conj(Ro), mp.conj(dRo)
        det = Ri * dRo - Ro * dRi
        return abs((Ri * dR_ - R_ * dRi) / det)**2 / abs((R_ * dRo - Ro * dR_) / det)**2 - 1

    z999, z99999 = Z_sub('0.999', 1, 1, '0.40'), Z_sub('0.99999', 1, 1, '0.40')
    print("       continuity at a = m: Z_11(m omega = 0.40) = %s (a = 0.999 m), %s (a = 0.99999 m), %s (a = m)" % (mp.nstr(z999, 6), mp.nstr(z99999, 6), mp.nstr(Zext[('0.40', 1, 1)], 6)))
    assert abs(z99999 / Zext[('0.40', 1, 1)] - 1) < 2e-4 and abs(z999 / Zext[('0.40', 1, 1)] - 1) < 1e-2
    print("   B4. a = m: solution regular on the horizon (resummed formal series), flux balance -2 m^2 k = omega(|B_ref|^2 - |B_inc|^2) in the appropriate normalization, Z > 0 iff 0 < omega < mm/(2m): OK")

# ======================================================================================================================
if FAST:
    print("ALL CHECKS OF PART A AND OF B1-B3 PASSED; B4 (radial solution at a = m) and part C were skipped  (%.0f s)" % (time.time() - T0))
    sys.exit(0)

# ======================================================================================================================
print("C. time evolution of axisymmetric fields on the horizon (kerr_axi_wave.py)")
CACHE = os.environ.get('SUP9_CACHE', '/tmp/sup_check9_cache')
os.makedirs(CACHE, exist_ok=True)
RUNS = [  # tag, a/m, centre of the Gaussian, ds, dt, T
    ('ext', 1.0, 2.0, 0.01, 0.02, 300.0),
    ('a999', 0.999, 2.0, 0.01, 0.02, 300.0),
    ('far', 1.0, 12.0, 0.01, 0.02, 300.0),
    ('a9', 0.9, 2.0, 0.01, 0.02, 300.0),
    ('extc', 1.0, 2.0, 0.02, 0.04, 300.0),
]
DRIVER = r'''
import sys, pickle
sys.path.insert(0, %r)
import numpy as np
from kerr_axi_wave import run, hierarchy_residuals
tag, a, rc, ds, dt, T = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
w, o = run(a, rc, 1.5, {0: 1.0, 2: 0.5}, T=T, every=int(round(0.5 / dt)), lmax=8, ds=ds, eps=2e-3, xmax=T / 2 + 60.0, dt=dt, nlev=2)
G0, res = hierarchy_residuals(w, o)
o['G0'], o['res0'], o['res1'] = G0, res[0], res[1]
o['par'] = dict(a=a, rc=rc, ds=ds, dt=dt, T=T, N=w.N, rp=w.rp, d=w.d, kappa=w.kappa)
pickle.dump(o, open(sys.argv[7], 'wb'))
''' % HERE
drv = os.path.join(CACHE, 'driver.py')
open(drv, 'w').write(DRIVER)
pending = [rn for rn in RUNS if not os.path.exists(os.path.join(CACHE, 'run_%s.pkl' % rn[0]))]
procs = []
while pending or procs:                                                   # two runs at a time
    procs = [p for p in procs if p.poll() is None]
    while pending and len(procs) < 2:
        rn = pending.pop(0)
        procs.append(subprocess.Popen([sys.executable, drv] + [str(q) for q in rn] + [os.path.join(CACHE, 'run_%s.pkl' % rn[0])]))
    time.sleep(2)
R = {rn[0]: pickle.load(open(os.path.join(CACHE, 'run_%s.pkl' % rn[0]), 'rb')) for rn in RUNS}
for rn in RUNS:
    p = R[rn[0]]['par']
    assert (p['a'], p['rc'], p['ds'], p['dt'], p['T']) == rn[1:], "stale cache: remove %s" % CACHE


def at(o, vv, key, col=None):
    i = int(np.argmin(np.abs(o['v'] - vv)))
    return o[key][i] if col is None else o[key][i, col]


# C1. horizon identities (n = 0, 1) in all the runs
for tag in ('ext', 'a999', 'a9', 'far', 'extc'):
    o = R[tag]
    scale0 = np.max(np.abs(4 * o['par']['rp'] * o['A'][:, 1]))            # size of the largest term of G_0
    scale1 = np.max(np.abs(4 * o['par']['rp'] * o['A'][:, 2]))            # size of the largest term of G_1
    e0 = np.max(np.abs(o['res0'] - o['res0'][0])) / scale0
    e1 = np.max(np.abs(o['res1'] - o['res1'][0])) / max(scale1, 1.0)
    print("       %-5s a/m = %-6s grid %5d: n = 0 identity violated by %.1e (relative), n = 1 by %.1e; level constraint %.1e; top-l coefficient %.1e"
          % (tag, o['par']['a'], o['par']['N'], e0, e1, np.max(o['cons']), np.max(o['top'])))
    tol = {'extc': 4e-3, 'far': 2e-2}.get(tag, 1.5e-3)                    # the pulse of the run 'far' is sharper when it reaches the horizon
    assert e0 < tol and e1 < tol and np.max(o['cons']) < 10 * tol and np.max(o['top']) < 1e-4
e_f = np.max(np.abs(R['ext']['res0'] - R['ext']['res0'][0]))
e_c = np.max(np.abs(R['extc']['res0'] - R['extc']['res0'][0]))
assert 2.5 < e_c / e_f < 6
print("   C1. sphere means of the horizon identities n = 0 and n = 1 satisfied in all runs; error ratio coarse/fine = %.2f (second-order convergence): OK" % (e_c / e_f))

# C2. extremal black hole, data with non-zero charge
o = R['ext']
H0 = o['G0'][0]                                                           # = m H_0  (m = 1)
A1_300, A0_300 = at(o, 300, 'A', 1), at(o, 300, 'A', 0)
i2, i3 = int(np.argmin(np.abs(o['v'] - 200))), int(np.argmin(np.abs(o['v'] - 300)))
slope = (o['A'][i3, 2] - o['A'][i2, 2]) / (o['v'][i3] - o['v'][i2])
print("       a = m: H_0 = %.5f (drift %.1e);  A_1(300) = %.5f vs H_0/4m = %.5f;  dA_2/dv on [200, 300] = %.5f vs -H_0/(8 m^3) = %.5f;  v A_0(v)/(m H_0) at v = 100, 200, 300: %.4f, %.4f, %.4f"
      % (H0, np.max(np.abs(o['G0'] - H0)), A1_300, H0 / 4, slope, -H0 / 8, *[at(o, q, 'A', 0) * q / H0 for q in (100, 200, 300)]))
assert np.max(np.abs(o['G0'] - H0)) < 1e-3 * H0
assert abs(A1_300 - H0 / 4) < 0.01 * H0 / 4 and abs(A1_300 - (H0 - 2 * A0_300 - at(o, 300, 'Bp', 0)) / 4) < 2e-3
assert abs(slope + H0 / 8) < 0.015 * H0 / 8
assert abs(at(o, 300, 'A', 0) * 300 / H0 + 1) < 0.02
d1, d2_ = abs(at(R['extc'], 300, 'A', 1) - A1_300), abs(at(R['extc'], 300, 'A', 2) - at(o, 300, 'A', 2))
assert d1 < 3e-3 and d2_ < 0.5
print("   C2. a = m: charge conserved; Y Phi does not decay (A_1 -> H_0/4m); Y^2 Phi grows linearly (slope -H_0/(8 m^3)); A_0 ~ -m H_0/v; coarse-fine differences at v = 300: %.1e (A_1), %.1e (A_2): OK" % (d1, d2_))

# C3. near-extremal and non-extremal black holes
o9, o999 = R['a9'], R['a999']
rate = np.log(at(o999, 100, 'A', 1) / at(o999, 200, 'A', 1)) / (at(o999, 200, 'v') - at(o999, 100, 'v'))
imax = int(np.argmax(np.abs(o999['A'][:, 2])))
print("       a = 0.999 m: kappa = %.5f, decay rate of A_1 on [100, 200]: %.5f;  max |A_2| = %.3f at v = %.1f;  A_1(300) = %.2e, A_2(300) = %.2e"
      % (o999['par']['kappa'], rate, abs(o999['A'][imax, 2]), o999['v'][imax], at(o999, 300, 'A', 1), at(o999, 300, 'A', 2)))
print("       a = 0.9 m:   kappa = %.5f;  A_1 and A_2 at v = 20, 50, 100: %s" % (o9['par']['kappa'], ", ".join("%.1e / %.1e" % (at(o9, q, 'A', 1), at(o9, q, 'A', 2)) for q in (20, 50, 100))))
assert abs(rate / o999['par']['kappa'] - 1) < 0.15 and 20 < o999['v'][imax] < 60 and abs(at(o999, 300, 'A', 2)) < 0.01 * abs(o999['A'][imax, 2])
assert abs(at(o9, 100, 'A', 1)) < 1e-3 and abs(at(o9, 100, 'A', 2)) < 1e-3
print("   C3. a < m: transverse derivatives decay (rate kappa for a = 0.999 m, after a transient growth of Y^2 Phi up to v ~ 1/kappa): OK")

# C4. extremal black hole, data supported away from the horizon
of = R['far']
late = of['v'] > 50
print("       a = m, data centred at r = 12 m: m H_0 = %.1e initially, |G_0| < %.1e for v > 50 (largest term of G_0: %.1f);  A_1 at v = 100, 200, 300: %.3e, %.3e, %.3e;  A_2: %.5f, %.5f, %.5f"
      % (abs(of['G0'][0]), np.max(np.abs(of['G0'][late])), np.max(np.abs(4 * of['A'][:, 1])), *[at(of, q, 'A', 1) for q in (100, 200, 300)], *[at(of, q, 'A', 2) for q in (100, 200, 300)]))
assert abs(of['G0'][0]) < 1e-15 and np.max(np.abs(of['G0'][late])) < 5e-4
assert abs(at(of, 300, 'A', 1)) < 0.2 * abs(at(of, 100, 'A', 1)) and abs(at(of, 300, 'A', 2)) > 10 * abs(at(of, 300, 'A', 1))
assert abs(at(of, 300, 'A', 2) / at(of, 200, 'A', 2) - 1) < 0.1
# identity (A2_far): 4 m^2 A_2 + 6 m A_1 + 2 A_0 + m^2 B_1' = (1/m) int A_0 dv + B_0/2  for data vanishing near the horizon
IA0 = np.concatenate([[0.0], np.cumsum(0.5 * (of['A'][1:, 0] + of['A'][:-1, 0]) * np.diff(of['v']))])
for q, tolq in ((100, 1e-3), (300, 3e-2)):
    i = int(np.argmin(np.abs(of['v'] - q)))
    lhs_ = 4 * of['A'][i, 2] + 6 * of['A'][i, 1] + 2 * of['A'][i, 0] + of['Bp'][i, 1]
    rhs_ = IA0[i] + 0.5 * of['B'][i, 0]
    print("       v = %d: 4 m^2 A_2 + ... = %.5f,  int A_0 dv/m + B_0/2 = %.5f" % (q, lhs_, rhs_))
    assert abs(lhs_ - rhs_) < tolq
print("   C4. a = m, H_0 = 0: Y Phi decays, Y^2 Phi tends to a non-zero constant, equal to the time integral of A_0 divided by 4 m^3 (identity checked to 7e-4 at v = 100 m): OK")

# C5. similarity profile near the horizon (coarse grid, a = m, data centred at 2 m)
from kerr_axi_wave import AxiWave
wv = AxiWave(1.0, lmax=8, ds=0.02, eps=2e-3, xmax=160.0, dt=0.04, nlev=2)
wv.set_gaussian(2.0, 1.5, {0: 1.0, 2: 0.5})
A_, Bp_, _ = wv.means()
H0c = 4 * A_[1] + 2 * A_[0] + Bp_[0]
snaps = {}
for i in range(int(round(200 / wv.dt)) + 1):
    for Tq in (100, 200):
        if abs(wv.t - Tq) < 0.5 * wv.dt:
            snaps[Tq] = (wv.t + 1.0, wv.fields(0)[0][:, 0].copy())
    wv.step()
worst = 0.0
for Tq in (100, 200):
    vq, phi0 = snaps[Tq]
    for xi_v in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        num = vq * np.interp(xi_v / vq, wv.x, phi0)                       # v * Phibar at (r - m) v = xi
        worst = max(worst, abs(num / (-2 * H0c / (xi_v + 4)) - 1))
assert worst < 0.015, worst
print("   C5. a = m: v Phibar(v, r) = -2 m H_0/(xi + 4), xi = (r-m) v/m^2, within %.1f %% for 0 <= xi <= 8 at v = 100 m and 200 m: OK" % (100 * worst))

# figure and table
GEN = os.path.join(HERE, '..', 'Notes2', 'gen')
W_, Hh = 6.4, 5.0
with open(os.path.join(GEN, 'sup_aretakis_fig.tex'), 'w') as fh:
    for panel, x0 in ((1, 0.0), (2, 8.2)):
        for tag, style in (('ext', 'thick'), ('a999', 'blue, thick'), ('a9', 'red, thick')):
            o = R[tag]
            sel = np.arange(0, len(o['v']), 2)
            sel = sel[o['v'][sel] <= 300.0]
            if panel == 1:
                pts = [(x0 + W_ * o['v'][i] / 300.0, Hh * o['A'][i, 1] / 2.5) for i in sel if o['A'][i, 1] > -0.05]
            else:
                pts = [(x0 + W_ * o['v'][i] / 300.0, Hh * (np.log10(max(abs(o['A'][i, 2]), 1e-30)) + 4) / 7.0) for i in sel]
                pts = [q for q in pts if q[1] > -0.3]
            fh.write("\\draw[%s] plot coordinates {%s};\n" % (style, " ".join("(%.3f,%.3f)" % q for q in pts)))
def fmt(val, nd=4, floor=None):
    """number for a table: fixed point, or scientific notation when small; '<' sign under the numerical floor."""
    if floor is not None and abs(val) < floor:
        mant, expo = ("%.0e" % floor).split('e')
        return "$<%s\\times 10^{%d}$" % (mant, int(expo))
    if abs(val) >= 10**(-nd + 2):
        return "$%.*f$" % (nd, val)
    mant, expo = ("%.2e" % val).split('e')
    return "$%s\\times 10^{%d}$" % (mant, int(expo))


with open(os.path.join(GEN, 'sup_aretakis_table.tex'), 'w') as fh:
    for q in (10, 20, 50, 100, 200, 300):
        a1f = at(R['far'], q, 'A', 1)                                     # accuracy of the run 'far': about 2e-4 on A_1, 5e-3 on A_2
        a1s = ("$%.2f$" % a1f) if abs(a1f) >= 0.01 else ("$<2\\times 10^{-4}$" if abs(a1f) < 2e-4 else "$%d\\times 10^{%d}$" % tuple(int(z) for z in ("%.0e" % a1f).split('e')))
        fh.write("$%d$ & %s & %s & $%.2f$ & $%.4f$ & %s & $%.2f$ \\\\\n"
                 % (q, fmt(at(R['ext'], q, 'A', 0)), fmt(at(R['ext'], q, 'A', 1)), at(R['ext'], q, 'A', 2), at(R['ext'], q, 'G0'), a1s, at(R['far'], q, 'A', 2)))
    fh.write("\\hline\n")
print("   figure gen/sup_aretakis_fig.tex and table gen/sup_aretakis_table.tex written")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
