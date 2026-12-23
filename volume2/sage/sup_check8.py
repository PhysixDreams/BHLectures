#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "From mode stability to stability": checks.

 A. energy of a scalar field on the Kerr spacetime with respect to xi = d/dt, on the hypersurfaces t = const
    (Boyer-Lindquist coordinates): energy identity deduced from the wave operator, comparison with the current
    -T(xi, .), sign of the coefficient of (d Phi/d phi)^2, flux through the horizon (axisymmetric and general fields);
 B. null geodesics with 0 < E/L < Omega_H: polynomial identities of the proof; numerical test on random parameters
    (exactly two simple roots of Carter's radial polynomial outside the horizon, allowed region r >= r_2 for E > 0
    and r <= r_1 for E < 0, no trapped orbit); spherical photon
    orbits: E/L > Omega_H, with E/L -> Omega_H for the prograde equatorial orbit when a -> m.

Run:  python3 sup_check8.py        (about 5 s)
"""
import random
import time
import sympy as sp
import mpmath as mp

T0 = time.time()
print("A. energy with respect to xi in Boyer-Lindquist coordinates")
t, r, th, ph = sp.symbols('t r theta phi', real=True)
a, m = sp.symbols('a m', positive=True)
Delta = r**2 - 2 * m * r + a**2
rho2 = r**2 + a**2 * sp.cos(th)**2
W = (r**2 + a**2)**2 / Delta - a**2 * sp.sin(th)**2
Phi = sp.Function('Phi')(t, r, th, ph)
# rho^2 Box Phi = - T_0 Phi (Teukolsky operator of spin weight 0, Eq. (teu:def_T))
T0Phi = (W * sp.diff(Phi, t, 2) + 4 * m * a * r / Delta * sp.diff(Phi, t, ph) + (a**2 / Delta - 1 / sp.sin(th)**2) * sp.diff(Phi, ph, 2)
         - sp.diff(Delta * sp.diff(Phi, r), r) - sp.diff(sp.sin(th) * sp.diff(Phi, th), th) / sp.sin(th))
# independent check of rho^2 Box = - T_0 from the metric
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * m * r / rho2)
g[0, 3] = g[3, 0] = -2 * a * m * r * sp.sin(th)**2 / rho2
g[1, 1] = rho2 / Delta
g[2, 2] = rho2
g[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
ginv = sp.simplify(g.inv())
X = (t, r, th, ph)
sqrtg = rho2 * sp.sin(th)
box = sum(sp.diff(sqrtg * ginv[i, k] * sp.diff(Phi, X[k]), X[i]) for i in range(4) for k in range(4)) / sqrtg
assert sp.simplify(rho2 * box + T0Phi) == 0
print("   A1. rho^2 Box Phi = - T_0 Phi (Boyer-Lindquist form of the wave operator): OK")
# energy identity: - sin(th) Phi_t T_0 Phi = - d_t(e) + d_r(.) + d_th(.) + d_ph(.)
Pt, Pr, Pth, Pph = [sp.diff(Phi, x) for x in X]
cphi = (Delta - a**2 * sp.sin(th)**2) / (Delta * sp.sin(th)**2)                 # = 1/sin^2 - a^2/Delta
e = sp.Rational(1, 2) * (W * Pt**2 + Delta * Pr**2 + Pth**2 + cphi * Pph**2) * sp.sin(th)
Fr = Delta * Pt * Pr * sp.sin(th)
Fth = sp.sin(th) * Pt * Pth
Fph = (cphi * Pt * Pph - 2 * m * a * r / Delta * Pt**2) * sp.sin(th)
lhs = -sp.sin(th) * Pt * T0Phi
assert sp.simplify(lhs - (-sp.diff(e, t) + sp.diff(Fr, r) + sp.diff(Fth, th) + sp.diff(Fph, ph))) == 0
print("   A2. energy identity: d_t e = d_r(Delta Phi_t Phi_r sin) + d_th(...) + d_ph(...) for a solution: OK")
# e = - sqrt(-g) T^t_mu xi^mu = sqrt(-g) (-T^t_t), with T_ab = d_a Phi d_b Phi - (1/2) g_ab (d Phi)^2
dPhi = [Pt, Pr, Pth, Pph]
grad2 = sum(ginv[i, k] * dPhi[i] * dPhi[k] for i in range(4) for k in range(4))
Ttt_up = sum(ginv[0, k] * dPhi[k] for k in range(4)) * Pt - sp.Rational(1, 2) * grad2          # T^t_t
assert sp.simplify(-sqrtg * Ttt_up - e) == 0
# coefficient of Phi_phi^2: sign of -g_tt; W = - rho^2 g^{tt} = rho^2/N^2 with the lapse of the ZAMOs
assert sp.simplify(cphi - (-g[0, 0]) * rho2 / (Delta * sp.sin(th)**2)) == 0
N2 = Delta / (r**2 + a**2 + 2 * a**2 * m * r * sp.sin(th)**2 / rho2)                         # Vol. 1, Eq. (lapse_ZAMO)
assert sp.simplify(W - rho2 / N2) == 0 and sp.simplify(ginv[0, 0] + 1 / N2) == 0
print("   A3. e = sqrt(-g) (-T^t_t); coefficient of Phi_phi^2 = -g_tt rho^2/(Delta sin^2): negative exactly in the ergoregion; W = rho^2/N^2: OK")
# flux through the horizon for a field regular in the Kerr coordinates: Phi = f(v, r, th), v = t + r_*  (axisymmetric)
v = sp.Symbol('v', real=True)
rs = sp.Function('r_s')(r)                                                                 # tortoise coordinate, d r_s/dr = (r^2+a^2)/Delta
# checked on an explicit regular function of (v, r, theta) and on a generic separable one
ftest = sp.exp(-v**2) * sp.cos(th) * (1 + r**2)
Phi_t = ftest.subs(v, t + rs)
flux_t = (Delta * sp.diff(Phi_t, t) * sp.diff(Phi_t, r)).doit().subs(sp.Derivative(rs, r), (r**2 + a**2) / Delta)
fvt = sp.diff(ftest, v).subs(v, t + rs)
frt = sp.diff(ftest, r).subs(v, t + rs)
assert sp.simplify(flux_t - ((r**2 + a**2) * fvt**2 + Delta * fvt * frt)) == 0
F1, F2 = sp.Function('F_1'), sp.Function('F_2')
Phi_g = F1(t + rs) * F2(r, th)
flux_g = (Delta * sp.diff(Phi_g, t) * sp.diff(Phi_g, r)).doit().subs(sp.Derivative(rs, r), (r**2 + a**2) / Delta)
dv = sp.diff(F1(v), v).subs(v, t + rs).doit() * F2(r, th)
dr = F1(t + rs) * sp.diff(F2(r, th), r)
assert sp.simplify(flux_g.doit() - ((r**2 + a**2) * dv**2 + Delta * dv * dr)) == 0
print("   A4. Delta Phi_t Phi_r = (r^2+a^2) (d_v Phi)^2 + Delta d_v Phi d_r Phi in Kerr coordinates: flux 2 m r_+ (d_v Phi)^2 >= 0 at the horizon: OK")

print("B. null geodesics with 0 < E/L < Omega_H")
E, L, rp = sp.symbols('E L r_p', positive=True)
P = (r**2 + a**2) * E - a * L
h = 2 * sp.diff(P, r) * Delta - P * sp.diff(Delta, r)
c = r**3 - 3 * m * r**2 + a**2 * r + m * a**2
assert sp.expand(h - (2 * E * c + 2 * a * L * (r - m))) == 0
assert sp.simplify(sp.diff(P**2 / Delta, r) - P * h / Delta**2) == 0
ct = c + 2 * m * rp * (r - m)
a2 = 2 * m * rp - rp**2
assert sp.expand(ct.subs(r, rp).subs(a, sp.sqrt(a2))) == 0
assert sp.expand(sp.diff(ct, r).subs(r, rp).subs(a, sp.sqrt(a2)) - 2 * rp * (rp - m)) == 0
assert sp.expand(sp.diff(ct, r, 2) - 6 * (r - m)) == 0
print("   B1. g' = P h/Delta^2, h = 2 E c(r) + 2 a L (r - m); c~(r_+) = 0, c~'(r_+) = 2 r_+ (r_+ - m), c~'' = 6 (r - m): OK")
mp.mp.dps = 30
random.seed(7)
ntest = 0
for itest in range(800):
    av = mp.mpf(random.uniform(0.05, 0.999))
    rpv = 1 + mp.sqrt(1 - av**2)
    OmH = av / (2 * rpv)
    Ev = mp.mpf(1) if itest < 400 else mp.mpf(-1)                            # second half: E < 0, L < 0
    Lv = Ev / (OmH * mp.mpf(random.uniform(0.02, 0.98)))                    # 0 < E/L < Omega_H
    Kv = mp.mpf(10)**random.uniform(-3, 3)                                   # Carter constant K > 0
    Pf = lambda x: (x**2 + av**2) * Ev - av * Lv
    Df = lambda x: x**2 - 2 * x + av**2
    coeffs = [Ev**2, 0, 2 * av**2 * Ev**2 - 2 * av * Lv * Ev - Kv, 2 * Kv, (av**2 * Ev - av * Lv)**2 - Kv * av**2]   # R = P^2 - Delta K
    roots = mp.polyroots(coeffs, maxsteps=200, extraprec=200)
    ext = sorted([mp.re(z) for z in roots if abs(mp.im(z)) < mp.mpf(10)**(-12) and mp.re(z) > rpv * (1 + mp.mpf(10)**(-12))])
    rP = mp.sqrt(av * Lv / Ev - av**2)
    assert len(ext) == 2 and rpv < ext[0] < rP < ext[1]                      # two simple roots, on both sides of r_P
    Rf = lambda x: Pf(x)**2 - Df(x) * Kv
    xs_in = [rpv + (ext[0] - rpv) * mp.mpf(j) / 7 for j in range(1, 7)]      # (r_+, r_1)
    xs_mid = [ext[0] + (ext[1] - ext[0]) * mp.mpf(j) / 7 for j in range(1, 7)]   # (r_1, r_2): forbidden
    xs_out = [ext[1] * (1 + mp.mpf(j) / 3) for j in range(1, 7)]             # (r_2, infinity)
    assert all(Rf(x) > 0 for x in xs_in + xs_out) and all(Rf(x) < 0 for x in xs_mid)
    if Ev > 0:                                                               # future-directed (P > 0): only r >= r_2
        assert all(Pf(x) < 0 for x in xs_in) and all(Pf(x) > 0 for x in xs_out)
    else:                                                                    # E < 0: only r_+ < r <= r_1
        assert all(Pf(x) > 0 for x in xs_in) and all(Pf(x) < 0 for x in xs_out)
        assert Ev - OmH * Lv > 0                                             # may cross the horizon
    ntest += 1
print("   B2. %d random cases (a, E/L, K), half with E > 0 and half with E < 0: exactly two roots r_1 < r_P < r_2 outside the horizon; allowed region r >= r_2 (E > 0) or r <= r_1 (E < 0): OK" % ntest)
# spherical photon orbits: L/E = -c(r_0)/(a (r_0 - m)), K = P^2/Delta, Q = K - (L - a E)^2 >= 0
worst = {}
for av in ('0.3', '0.7', '0.9', '0.99', '0.999', '0.99999'):
    am = mp.mpf(av)
    rpv = 1 + mp.sqrt(1 - am**2)
    OmH = am / (2 * rpv)
    best = None
    for i in range(1, 4000):
        r0 = rpv + (mp.mpf(4.2) - rpv) * i / 4000
        cc = r0**3 - 3 * r0**2 + am**2 * r0 + am**2
        ell = -cc / (am * (r0 - 1))                                           # L/E
        Kc = ((r0**2 + am**2) - am * ell)**2 / (r0**2 - 2 * r0 + am**2)
        Q = Kc - (ell - am)**2
        if Q >= 0 and ell > 0:
            ratio = (1 / ell) / OmH                                           # (E/L)/Omega_H
            assert ratio > 1
            best = ratio if best is None else min(best, ratio)
    worst[av] = best
    print("   a/m = %-8s smallest (E/L)/Omega_H over a grid of spherical photon orbits with L > 0: %s" % (av, mp.nstr(best, 8)))
assert worst['0.99999'] < 1.01 and worst['0.3'] > 2
# equatorial prograde circular photon orbit: r_ph = 2m[1 + cos((2/3) arccos(-a/m))], E/L = 1/(a + r^{3/2}/sqrt(m))
for av in ('0.5', '0.9', '0.999'):
    am = mp.mpf(av)
    rph = 2 * (1 + mp.cos(mp.mpf(2) / 3 * mp.acos(-am)))
    ell = -(rph**3 - 3 * rph**2 + am**2 * rph + am**2) / (am * (rph - 1))
    Q = ((rph**2 + am**2) - am * ell)**2 / (rph**2 - 2 * rph + am**2) - (ell - am)**2
    assert abs(Q) < mp.mpf(10)**(-20) and abs(1 / ell - 1 / (am + rph**mp.mpf('1.5'))) < mp.mpf(10)**(-25)
print("   B3. spherical photon orbits: E/L > Omega_H in all cases; prograde circular orbit recovered (Q = 0, E/L = 1/(a + r^{3/2}/sqrt(m))): OK")
# B4. L/E decreases along the family of spherical photon orbits; minimum of E/L at the prograde circular orbit
r0s, ms, as_ = sp.symbols('r_0 m a', positive=True)
ell_s = -(r0s**3 - 3 * ms * r0s**2 + as_**2 * r0s + ms * as_**2) / (as_ * (r0s - ms))
assert sp.simplify(sp.diff(ell_s, r0s) + 2 * ((r0s - ms)**3 + ms * (ms**2 - as_**2)) / (as_ * (r0s - ms)**2)) == 0
quoted = {'0.7': '1.377', '0.9': '1.122', '0.99': '1.024', '0.999': '1.006'}
for av, qv in quoted.items():
    am = mp.mpf(av)
    rph = 2 * (1 + mp.cos(mp.mpf(2) / 3 * mp.acos(-am)))
    ell = -(rph**3 - 3 * rph**2 + am**2 * rph + am**2) / (am * (rph - 1))
    ratio = (1 / ell) / (am / (2 * (1 + mp.sqrt(1 - am**2))))
    assert mp.nstr(ratio, 4) == qv, (av, ratio)
    assert abs(ratio - worst[av]) < mp.mpf('2e-3') if av in worst else True
# extremal limit: r_ph -> m, L/E -> 2m = 1/Omega_H
am = 1 - mp.mpf(10)**(-12)
rph = 2 * (1 + mp.cos(mp.mpf(2) / 3 * mp.acos(-am)))
ell = -(rph**3 - 3 * rph**2 + am**2 * rph + am**2) / (am * (rph - 1))
assert abs(ell - 2) < mp.mpf(10)**(-5)
print("   B4. d(L/E)/dr_0 = -2[(r_0-m)^3 + m(m^2-a^2)]/(a (r_0-m)^2) < 0; smallest E/L at the prograde circular orbit: 1.377, 1.122, 1.024, 1.006 Omega_H for a/m = 0.7, 0.9, 0.99, 0.999; -> Omega_H when a -> m: OK")
# A5. horizon flux for a general (non-axisymmetric) field regular in the Kerr coordinates
vv, tp = sp.symbols('v tph', real=True)
G = sp.Function('G')(vv, r, th, tp)
Gv, Gr, Gp = sp.diff(G, vv), sp.diff(G, r), sp.diff(G, tp)
Phi_t, Phi_r = Gv, Gr + (r**2 + a**2) / Delta * Gv + a / Delta * Gp          # chain rule, d r_*/dr = (r^2+a^2)/Delta, d(a r_sharp)/dr = a/Delta
flux = sp.expand(Delta * Phi_t * Phi_r)
assert sp.simplify(flux - ((r**2 + a**2) * Gv**2 + a * Gv * Gp + Delta * Gv * Gr)) == 0
# the same on an explicit function of the Kerr coordinates, composed with the explicit r_*(r) and r_sharp(r) of Eq. (teu:tortoise)
rpl, rmi = m + sp.sqrt(m**2 - a**2), m - sp.sqrt(m**2 - a**2)
rstar = r + 2 * m * rpl / (rpl - rmi) * sp.log((r - rpl) / (2 * m)) - 2 * m * rmi / (rpl - rmi) * sp.log((r - rmi) / (2 * m))
rsharp = sp.log((r - rpl) / (r - rmi)) / (rpl - rmi)
assert sp.simplify(sp.diff(rstar, r) - (r**2 + a**2) / Delta) == 0 and sp.simplify(sp.diff(rsharp, r) - 1 / Delta) == 0
Gex = lambda V, R_, TH, TP: sp.exp(-V**2 / 7) * (1 + R_**2) * sp.cos(TH) * sp.cos(2 * TP + V) + sp.sin(V) * R_ * sp.sin(TH)**2 * sp.sin(TP)
Phi_ex = Gex(t + rstar, r, th, ph + a * rsharp)
lhs = Delta * sp.diff(Phi_ex, t) * sp.diff(Phi_ex, r)
Gs = Gex(vv, r, th, tp)
rhs = ((r**2 + a**2) * sp.diff(Gs, vv)**2 + a * sp.diff(Gs, vv) * sp.diff(Gs, tp) + Delta * sp.diff(Gs, vv) * sp.diff(Gs, r)).subs({vv: t + rstar, tp: ph + a * rsharp})
num = {a: sp.Rational(3, 5), m: 1, r: sp.Rational(27, 10), th: sp.Rational(7, 10), ph: sp.Rational(3, 10), t: sp.Rational(-4, 10)}
assert abs(sp.N((lhs - rhs).subs(num), 30)) < 1e-25
rp_ = m + sp.sqrt(m**2 - a**2)
lim = ((r**2 + a**2) * Gv**2 + a * Gv * Gp).subs(r, rp_)
OmH_ = a / (2 * m * rp_)
assert sp.simplify(lim - 2 * m * rp_ * Gv.subs(r, rp_) * (Gv.subs(r, rp_) + OmH_ * Gp.subs(r, rp_))) == 0
print("   A5. general field: Delta Phi_t Phi_r -> 2 m r_+ d_v Phi (d_v Phi + Omega_H d_tph Phi) at the horizon: OK")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
