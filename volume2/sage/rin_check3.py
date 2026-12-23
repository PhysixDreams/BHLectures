#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Section "The eikonal limit": checks, tables and figure.

 A. symbolic checks (SymPy): geodesic potentials as leading terms of the separated equations (dictionary E = omega,
    L = m, K_Carter = lambda, Q + L^2 = A); partial derivatives of R and Theta; Mino-time equations for t and phi;
    vanishing of the s-dependent term of order ell on the spherical photon orbits; second derivative of the potential;
    constants (b, q) of the spherical photon orbits and R''(r_0); reduction of sqrt(Theta); closed forms for the
    circular photon orbits (Omega_c, Omega_theta = gamma_L = |Omega_c| sqrt(3 Delta_0)/r_0);
 B. numerical checks (mpmath, SciPy; module kerr_eikonal.py):
    B1  closed forms (elliptic integrals) against quadratures; Euler relation Omega_R = Omega_theta + mu Omega_prec;
    B2  variation formula: dE/dJ_theta = Omega_theta at fixed L, dE/dL = Omega_phi at fixed J_theta (finite differences);
    B3  direct integration of Hamilton's equations for null geodesics: Omega_theta, Omega_phi, Lyapunov exponent;
    B4  the WKB formula for the imaginary part, evaluated by finite differences, equals (n+1/2) gamma_L;
    B5  limits: a -> 0 (Omega_prec -> 2a/27), circular orbits, polar orbit, extremal limit (mu_c);
    B6  Bohr-Sommerfeld condition against the exact angular eigenvalues;
 C. comparison with the exact quasinormal frequencies (Leaver's method, module kerr_qnm.py): convergence rates,
    overtones, spin weights, slow-rotation coefficient; table and figure (written to Notes2/gen/rin_eik_*.tex).

Run:  python3 rin_check3.py        (about 1.5 min)
"""
import os
import sys
import time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_ivp
import kerr_eikonal as ke
import kerr_qnm as kq

T0 = time.time()
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, th, a, m, w, mz, lam, A, s = sp.symbols('r theta a m omega mm lambda A s')
E, L, Kc, Q = sp.symbols('E L K_c Q')
Delta = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * mz
# A1. dictionary
Rw = K**2 - lam * Delta                                          # wave side
Rg = ((r**2 + a**2) * E - a * L)**2 - Delta * Kc                 # Vol. 1, Eq. (e:gek:def_R) with mu = 0
assert sp.expand(Rw - Rg.subs({E: w, L: mz, Kc: lam})) == 0
Thw = A + a**2 * w**2 * sp.cos(th)**2 - mz**2 / sp.sin(th)**2
Thg = Kc - (L / sp.sin(th) - a * E * sp.sin(th))**2              # Vol. 1, Eq. (e:gek:def_Theta) with mu = 0
lam_A = A - 2 * a * mz * w + a**2 * w**2
assert sp.simplify(Thw - Thg.subs({E: w, L: mz, Kc: lam_A})) == 0
assert sp.simplify(Thg - (Q + sp.cos(th)**2 * (a**2 * E**2 - L**2 / sp.sin(th)**2)).subs(Q, Kc - (L - a * E)**2)) == 0
print("   A1. K^2 - lambda Delta = R(r) and A + a^2 w^2 cos^2 - m^2/sin^2 = Theta(theta) with E = omega, L = m, K_Carter = lambda (Q + L^2 = A): OK")
# A2. partial derivatives and Mino-time equations
Tr, Phr = (r**2 + a**2) * ((r**2 + a**2) * E - a * L) / Delta, a * ((r**2 + a**2) * E - a * L) / Delta
Tth, Phth = a * (L - a * E * sp.sin(th)**2), L / sp.sin(th)**2 - a * E
assert sp.simplify(sp.diff(Rg, E) - 2 * Delta * Tr) == 0 and sp.simplify(sp.diff(Rg, L) + 2 * Delta * Phr) == 0 and sp.diff(Rg, Kc) == -Delta
assert sp.simplify(sp.diff(Thg, E) - 2 * Tth) == 0 and sp.simplify(sp.diff(Thg, L) + 2 * Phth) == 0 and sp.diff(Thg, Kc) == 1
dt_Mino = ((r**2 + a**2)**2 * E - 2 * a * m * r * L) / Delta - a**2 * E * sp.sin(th)**2        # Vol. 1, Eq. (e:gek:dtdl_Mino)
dph_Mino = L / sp.sin(th)**2 + a * (2 * m * r * E - a * L) / Delta                              # Vol. 1, Eq. (e:gek:dphdl_Mino)
assert sp.simplify(dt_Mino - (Tr + Tth)) == 0 and sp.simplify(dph_Mino - (Phr + Phth)) == 0
print("   A2. dR/dE = 2 Delta T_r, dR/dL = -2 Delta Phi_r, dR/dK = -Delta; dTheta/dE = 2 T_theta, dTheta/dL = -2 Phi_theta, dTheta/dK = 1; dt/dlambda' = T_r + T_theta, dphi/dlambda' = Phi_r + Phi_theta: OK")
# A3. potential of the Schroedinger-type form: V = R/(r^2+a^2)^2 + i s X/(r^2+a^2)^2 - G^2 - dG/dr_*,  X = 4 w r Delta - 2 (r-m) K;
#     on a spherical photon orbit (R = R' = 0), X = 0
X = 4 * w * r * Delta - 2 * (r - m) * K
Vfull = (K**2 - 2 * sp.I * s * (r - m) * K + Delta * (4 * sp.I * s * w * r - lam)) / (r**2 + a**2)**2
assert sp.expand(Vfull * (r**2 + a**2)**2 - (Rw + sp.I * s * X)) == 0
# R' = 4 w r K - 2 (r-m) lambda; with lambda = K^2/Delta (R = 0): Delta R' = K X
assert sp.simplify((sp.diff(Rw, r) * Delta - K * X).subs(lam, K**2 / Delta)) == 0
print("   A3. V (r^2+a^2)^2 = R + i s X + O(1), X = 4 w r Delta - 2 (r-m) K, and Delta R' = K X when R = 0 (so X = 0 on a spherical photon orbit): OK")
# A4. d^2/dr_*^2 [F(r)/(r^2+a^2)^2] at a double zero of F is Delta^2 F''/(r^2+a^2)^4
r0_ = sp.symbols('r_0')
gF = sp.Function('g')
Fd = (r - r0_)**2 * gF(r)                                        # any function with a double zero at r_0
dst = lambda g: Delta / (r**2 + a**2) * sp.diff(g, r)
d2 = dst(dst(Fd / (r**2 + a**2)**2)).subs(r, r0_).doit()
Fpp = sp.diff(Fd, r, 2).subs(r, r0_).doit()
assert sp.simplify(d2 - (Delta**2 / (r**2 + a**2)**4).subs(r, r0_) * Fpp) == 0
print("   A4. d^2U/dr_*^2 = Delta^2 R''/(r^2+a^2)^4 at a spherical photon orbit: OK")
# A5. spherical photon orbits (Vol. 1): b(r0), q(r0); R = R' = 0; R''(r0)
r0 = sp.symbols('r_0')
bc = (r0**2 * (3 * m - r0) - a**2 * (r0 + m)) / (a * (r0 - m))
qc = r0**3 * (4 * a**2 * m - r0 * (r0 - 3 * m)**2) / (a**2 * (r0 - m)**2)
Rred = Rg.subs({E: 1, L: bc, Kc: qc + (bc - a)**2})
assert sp.simplify(Rred.subs(r, r0)) == 0 and sp.simplify(sp.diff(Rred, r).subs(r, r0)) == 0
R2 = 8 * r0 / (r0 - m)**2 * ((r0 - m)**3 + m**3 * (1 - a**2 / m**2))
assert sp.simplify(sp.diff(Rred, r, 2).subs(r, r0) - R2) == 0
bprime = -2 * ((r0 - m)**3 + m * (m**2 - a**2)) / (a * (r0 - m)**2)
assert sp.simplify(sp.diff(bc, r0) - bprime) == 0 and sp.simplify(R2 + 4 * a * r0 * bprime) == 0
# slow rotation: at first order in a, with A = lt^2, R = r^4 w^2 - 4 a m mm w r - lt^2 (r^2 - 2 m r); R = R' = 0 at r = 3m gives the frequency
lt_ = sp.symbols('ell_t', positive=True)
R_slow = sp.series(sp.expand(Rw.subs(lam, lt_**2 - 2 * a * mz * w + a**2 * w**2)), a, 0, 2).removeO()
assert sp.expand(R_slow - (r**4 * w**2 - 4 * a * m * mz * w * r - lt_**2 * (r**2 - 2 * m * r))) == 0
w_slow = lt_ / (3 * sp.sqrt(3) * m) + 2 * mz * a / (27 * m**2)
assert sp.simplify(sp.series(R_slow.subs({r: 3 * m, w: w_slow}), a, 0, 2).removeO()) == 0 and sp.simplify(sp.diff(R_slow, r).subs({r: 3 * m, w: lt_ / (3 * sp.sqrt(3) * m), a: 0})) == 0
# K on a spherical photon orbit (E = 1): K(r_0) = 2 r_0 Delta_0/(r_0-m); lambda = K(r_0)^2/Delta_0; K(r_+) > 0; dt/d(Mino) > 0
D0 = r0**2 - 2 * m * r0 + a**2
Kr = lambda rr: rr**2 + a**2 - a * bc
assert sp.simplify(Kr(r0) - 2 * r0 * D0 / (r0 - m)) == 0
assert sp.simplify(qc + (bc - a)**2 - 4 * r0**2 * D0 / (r0 - m)**2) == 0
rp_, th_ = sp.symbols('r_p theta', positive=True)
rm_ = 2 * m - rp_
Kp = sp.simplify((Kr(rp_) - (r0 - rp_) * (r0**2 - (m + rm_) * r0 + m * rp_) / (r0 - m)).subs(a, sp.sqrt(rp_ * rm_)))
assert Kp == 0
assert sp.expand((r0**2 - (m + rm_) * r0 + m * rp_).subs(r0, rp_) - rp_ * (rp_ - rm_)) == 0
Tsum = (r0**2 + a**2) * Kr(r0) / D0 + a * (bc - a * sp.sin(th_)**2)
assert sp.simplify(Tsum - (r0**3 + 3 * m * r0**2 + a**2 * (r0 - m) * sp.cos(th_)**2) / (r0 - m)) == 0
# factorization R(r) = (r - r_0)^2 (r^2 + 2 r_0 r - a^2 q/r_0^2)
assert sp.simplify(Rred - (r - r0)**2 * (r**2 + 2 * r0 * r - a**2 * qc / r0**2)) == 0
print("   A5. R(r_0) = R'(r_0) = 0 for L/E = b(r_0), Q/E^2 = q(r_0); R''(r_0)/E^2 = 8 r_0 [(r_0-m)^3 + m (m^2-a^2)]/(r_0-m)^2 = -4 a r_0 b'(r_0); first order in a: omega = lt/(3 sqrt(3) m) + 2 mm a/(27 m^2): OK")
print("        K(r_0) = 2 r_0 Delta_0 E/(r_0-m), lambda = 4 r_0^2 Delta_0 E^2/(r_0-m)^2, K(r_+) = E (r_0-r_+) [r_0^2 - (m+r_-) r_0 + m r_+]/(r_0-m), T_r + T_theta = E [r_0^3 + 3 m r_0^2 + a^2 (r_0-m) cos^2]/(r_0-m), R = E^2 (r-r_0)^2 (r^2 + 2 r_0 r - a^2 q/r_0^2): OK")
# A6. Theta (1-u^2) = P(u) = q - (q + b^2 - a^2) u^2 - a^2 u^4 and P/(1-u^2) = a^2 u^2 + q + b^2 - b^2/(1-u^2)
u, b_, q_ = sp.symbols('u b q')
Pu = q_ - (q_ + b_**2 - a**2) * u**2 - a**2 * u**4
Th_red = q_ + u**2 * (a**2 - b_**2 / (1 - u**2))
assert sp.simplify(Th_red * (1 - u**2) - Pu) == 0 and sp.simplify(Pu / (1 - u**2) - (a**2 * u**2 + q_ + b_**2 - b_**2 / (1 - u**2))) == 0
print("   A6. Theta = P(u)/(1-u^2), u = cos(theta), and Theta = a^2 u^2 + (q + b^2) - b^2/(1-u^2): OK")
# A7. circular photon orbits: with x = sqrt(r_0/m) and the orbit equation a = -+ sqrt(m) (r_0^{3/2} - 3 m r_0^{1/2})/2 (i.e. q = 0):
#     b = +-(r_0^{3/2}/sqrt(m) +- a),  Omega_c = 1/b,  Omega_theta = gamma_L = |Omega_c| sqrt(3 Delta_0)/r_0
x = sp.symbols('x', positive=True)
for sg in (1, -1):
    sub = {m: 1, r0: x**2, a: -sg * (x**3 - 3 * x) / 2}
    assert sp.simplify(qc.subs(sub)) == 0
    b_eq = sp.simplify(bc.subs(sub))
    assert sp.simplify(b_eq - sg * (x**3 + sg * a.subs(sub))) == 0
    D0 = (r0**2 - 2 * m * r0 + a**2).subs(sub)
    P0 = (r0**2 + a**2 - a * bc).subs(sub)
    Tr0 = ((r0**2 + a**2).subs(sub) * P0 / D0)
    Mino_t = Tr0 + (a * (bc - a)).subs(sub)                # dt/dlambda' on the equatorial orbit
    Mino_ph = (a.subs(sub) * P0 / D0) + b_eq - a.subs(sub)
    assert sp.simplify(Mino_ph / Mino_t - 1 / b_eq) == 0   # Omega_phi = 1/b
    Om_th2 = (bc**2 - a**2).subs(sub) / Mino_t**2          # small oscillations: Lambda_theta = 2 pi/sqrt(b^2 - a^2)
    gam2 = (R2 / 2).subs(sub) / Mino_t**2
    target = 3 * D0 / (x**4 * b_eq**2)
    assert sp.simplify(Om_th2 - target) == 0 and sp.simplify(gam2 - target) == 0
print("   A7. circular photon orbits: b = +-(r_0^{3/2}/sqrt(m) +- a), Omega_phi = 1/b, Omega_theta^2 = gamma_L^2 = 3 Delta_0 Omega_c^2/r_0^2: OK")

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical checks")
mp.mp.dps = 25
tiny = mp.mpf(10)**(-18)
# B1
worst = 0
for av in ('0.3', '0.7', '0.99'):
    r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
    for t in ('0.03', '0.2', '0.5', '0.8', '0.97'):
        rr = r1 + (r2 - r1) * mp.mpf(t)
        o1, o2 = ke.orbit(av, rr), ke.orbit(av, rr, closed_form=True)
        for key in ('Lam', 'I2', 'Im', 'J', 'Dt', 'Dph'):
            worst = max(worst, abs(o1[key] / o2[key] - 1))
        assert abs(o1['Om_th'] + o1['mu'] * o1['Om_prec'] - o1['OmR']) < tiny            # Euler relation
        # 2 pi J = oint sqrt(Theta) d theta, computed directly
        bb, qq = o1['b'], o1['qc']
        Jdir = (2 / mp.pi) * mp.quad(lambda chi: mp.sqrt(qq - (qq + bb**2 - mp.mpf(av)**2) * (o1['u0'] * mp.sin(chi))**2 - mp.mpf(av)**2 * (o1['u0'] * mp.sin(chi))**4)
                                     / (1 - (o1['u0'] * mp.sin(chi))**2) * o1['u0'] * mp.cos(chi), [0, mp.pi / 2])
        assert abs(Jdir / o1['J'] - 1) < mp.mpf(10)**(-18), (av, t, Jdir, o1['J'])
assert worst < mp.mpf(10)**(-18)
print("   B1. closed forms (K, E, Pi) = quadratures (15 orbits; max relative difference %s); J_theta = (1/2pi) oint sqrt(Theta); Omega_R = Omega_theta + mu Omega_prec to 1e-18: OK" % mp.nstr(worst, 2))

# B2. E(L, J): with E = 1 on the orbit r0, (L, J) = (b(r0), j(r0)); dE/dJ at fixed L = 1/(j - b j'/b'), dE/dL at fixed J = 1/(b - j b'/j')
worst = 0
for av, t in (('0.7', '0.3'), ('0.7', '0.8'), ('0.95', '0.15'), ('0.3', '0.6')):
    r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
    rr = r1 + (r2 - r1) * mp.mpf(t)
    h = mp.mpf(10)**(-8)
    o0, op, om = ke.orbit(av, rr, True), ke.orbit(av, rr + h, True), ke.orbit(av, rr - h, True)
    db, dj = (op['b'] - om['b']) / (2 * h), (op['J'] - om['J']) / (2 * h)
    dEdJ = 1 / (o0['J'] - o0['b'] * dj / db)
    dEdL = 1 / (o0['b'] - o0['J'] * db / dj)
    worst = max(worst, abs(dEdJ / o0['Om_th'] - 1), abs(dEdL / o0['Om_ph'] - 1))
    # integrated form 2 pi J = Delta t E - Delta phi L (E = 1), first law at fixed E: 2 pi j' = -Delta phi b', and
    # d mu/d r_0 = b' Delta t / [2 pi (j + |b|)^2] < 0
    assert abs(2 * mp.pi * o0['J'] - (o0['Dt'] - o0['Dph'] * o0['b'])) < mp.mpf(10)**(-18)
    assert abs(2 * mp.pi * dj / (-o0['Dph'] * db) - 1) < mp.mpf(10)**(-10)
    dmu = (op['mu'] - om['mu']) / (2 * h)
    assert db < 0 and abs(dmu / (db * o0['Dt'] / (2 * mp.pi * (o0['J'] + abs(o0['b']))**2)) - 1) < mp.mpf(10)**(-10)
assert worst < mp.mpf(10)**(-10), worst
print("   B2. dE/dJ_theta = Omega_theta (fixed L) and dE/dL = Omega_phi (fixed J_theta) along the family of spherical orbits (4 orbits, finite differences): max relative deviation %s; 2 pi J = Delta t E - Delta phi L; d mu/d r_0 = b' Delta t/[2 pi (J/E + |b|)^2] < 0: OK" % mp.nstr(worst, 2))
sys.stdout.flush()

# B3. Hamilton's equations for null geodesics in Boyer-Lindquist coordinates, H = g^{mu nu} p_mu p_nu / 2 (m = 1)
rs, ths, pr, pth, Es, Ls, as_ = sp.symbols('r theta p_r p_theta E L a')
rho2 = rs**2 + as_**2 * sp.cos(ths)**2
Dl = rs**2 - 2 * rs + as_**2
gtt = -((rs**2 + as_**2)**2 - Dl * as_**2 * sp.sin(ths)**2) / (rho2 * Dl)
gtp = -2 * as_ * rs / (rho2 * Dl)
gpp = (Dl - as_**2 * sp.sin(ths)**2) / (rho2 * Dl * sp.sin(ths)**2)
H = (gtt * Es**2 - 2 * gtp * Es * Ls + gpp * Ls**2 + Dl / rho2 * pr**2 + pth**2 / rho2) / 2          # p_t = -E, p_phi = L
rhs = [-gtt * Es + gtp * Ls, sp.diff(H, pr), sp.diff(H, pth), -gtp * Es + gpp * Ls, -sp.diff(H, rs), -sp.diff(H, ths)]   # t, r, theta, phi, p_r, p_theta
frhs = sp.lambdify((rs, ths, pr, pth, Es, Ls, as_), rhs, 'numpy')
fH = sp.lambdify((rs, ths, pr, pth, Es, Ls, as_), H, 'numpy')


def geodesic(av, r_init, bb, pth0, tmax_cycles=2.2, dt_guess=40.0):
    """Integrates the geodesic from (r_init, theta = pi/2, p_r = 0, p_theta = pth0 > 0... ) and returns the events theta = pi/2, d theta > 0."""
    def f(lam_, y):
        t_, r_, th_, ph_, pr_, pth_ = y
        d = frhs(r_, th_, pr_, pth_, 1.0, bb, av)
        return [d[0], d[1], d[2], d[3], d[4], d[5]]
    ev = lambda lam_, y: y[2] - np.pi / 2
    ev.direction = -1.0                                   # theta decreasing through pi/2 (p_theta < 0 initially: start direction)
    y0 = [0.0, r_init, np.pi / 2, 0.0, 0.0, -pth0]
    sol = solve_ivp(f, [0, 400.0], y0, method='DOP853', rtol=1e-13, atol=1e-15, events=ev, dense_output=False)
    return sol


worst_th = worst_ph = worst_ly = 0
for av, t in ((0.7, 0.3), (0.7, 0.75), (0.95, 0.2)):
    r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
    rr = r1 + (r2 - r1) * mp.mpf(t)
    o = ke.orbit(av, rr, True)
    bb, qq, r0f = float(o['b']), float(o['qc']), float(rr)
    sol = geodesic(av, r0f, bb, np.sqrt(qq))
    assert abs(fH(r0f, np.pi / 2, 0.0, -np.sqrt(qq), 1.0, bb, av)) < 1e-13                        # null
    te = sol.y_events[0]
    # the first event is the starting point itself or one period later; take two successive crossings
    cr = [y for y in te if y[0] > 1e-6]
    T1, phi1 = cr[0][0], cr[0][3]
    Om_th_num, Om_ph_num = 2 * np.pi / T1, phi1 / T1
    worst_th = max(worst_th, abs(Om_th_num / float(o['Om_th']) - 1))
    worst_ph = max(worst_ph, abs(Om_ph_num / float(o['Om_ph']) - 1))
    assert abs(cr[0][1] - r0f) < 1e-6
    # Lyapunov exponent: orbit started at r0 + delta with p_r = 0 (p_theta adjusted to keep H = 0): r - r0 = delta cosh(sigma lambda')
    delta = 1e-9
    pth_adj = sp.nsolve(H.subs({rs: r0f + delta, ths: sp.pi / 2, pr: 0, Es: 1, Ls: bb, as_: av}), pth, np.sqrt(qq))
    sol2 = geodesic(av, r0f + delta, bb, float(pth_adj))
    cr2 = [y for y in sol2.y_events[0] if y[0] > 1e-6]
    g_num = np.log((cr2[1][1] - r0f) / (cr2[0][1] - r0f)) / (cr2[1][0] - cr2[0][0])
    worst_ly = max(worst_ly, abs(g_num / float(o['gam']) - 1))
assert worst_th < 1e-7 and worst_ph < 1e-7 and worst_ly < 2e-3, (worst_th, worst_ph, worst_ly)
print("   B3. Hamilton's equations (DOP853), 3 spherical orbits: Omega_theta and Omega_phi from one latitudinal period (relative deviations %.1e, %.1e); growth rate of r - r_0 over the next period = gamma_L (%.1e): OK" % (worst_th, worst_ph, worst_ly))
sys.stdout.flush()


# B4. WKB formula for the damping: omega_I = (n+1/2) sqrt(2 d^2U/dr_*^2) / (dU/d omega), U = (K^2 - lambda Delta)/(r^2+a^2)^2 at r0,
#     the derivative being taken at fixed m and fixed J_theta (Bohr-Sommerfeld): A = A(omega)
def bs_A(c, mzv, Jv, A0=None):
    """Solves (1/2 pi) oint sqrt(A + c^2 cos^2 - m^2/sin^2) d theta = Jv for A > m^2 (c > 0); the left-hand side is an
    increasing function of A: bracketing (Anderson's method)."""
    def f(Av):
        Lam, I2, Im, u0sq, u1sq = ke.theta_integrals(c, mzv, Av - mzv * mzv, closed_form=True)
        return (Av * Lam + c * c * I2 - (mzv * mzv * Im if mzv != 0 else 0)) / (2 * mp.pi) - Jv
    lo = mzv * mzv + mp.mpf(10)**(-12) * (1 + mzv * mzv)
    hi = 4 * ((Jv + abs(mzv))**2 + c * c) + 1
    assert f(lo) < 0 < f(hi), "no root with A > m^2"
    return mp.findroot(f, (lo, hi), solver='anderson', tol=mp.mpf(10)**(-mp.mp.dps + 6), maxsteps=200)


worst = 0
for av, t in (('0.7', '0.3'), ('0.7', '0.75'), ('0.95', '0.2'), ('0.5', '0.5')):
    av = mp.mpf(av)
    r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
    rr = r1 + (r2 - r1) * mp.mpf(t)
    o = ke.orbit(av, rr, True)
    bb, Jv = o['b'], o['J']                                # omega = 1, m = b, J_theta = J
    A1 = o['qc'] + bb * bb
    assert abs(bs_A(av, bb, Jv, A1) / A1 - 1) < mp.mpf(10)**(-15)

    def Ufun(wv, rv):
        Av = bs_A(av * wv, bb, Jv, A1)
        lamv = Av - 2 * av * bb * wv + (av * wv)**2
        Kv = (rv * rv + av * av) * wv - av * bb
        return (Kv * Kv - lamv * (rv * rv - 2 * rv + av * av)) / (rv * rv + av * av)**2
    h = mp.mpf(10)**(-6)
    dUdw = (Ufun(1 + h, rr) - Ufun(1 - h, rr)) / (2 * h)
    # second derivative with respect to r_*: (Delta/(r^2+a^2) d/dr)^2, by finite differences in r
    fr = lambda rv: Ufun(mp.mpf(1), rv)
    hr = mp.mpf(10)**(-5)
    dstar = lambda g, rv: (rv * rv - 2 * rv + av * av) / (rv * rv + av * av) * (g(rv + hr) - g(rv - hr)) / (2 * hr)
    d2U = dstar(lambda x_: dstar(fr, x_), rr)
    assert abs(fr(rr)) < mp.mpf(10)**(-15) and abs((fr(rr + hr) - fr(rr - hr)) / (2 * hr)) < mp.mpf(10)**(-8)
    gam_wkb = mp.sqrt(2 * d2U) / dUdw
    worst = max(worst, abs(gam_wkb / o['gam'] - 1))
assert worst < mp.mpf(10)**(-6), worst
print("   B4. sqrt(2 d^2U/dr_*^2)/(dU/d omega) at fixed m and J_theta (finite differences, Bohr-Sommerfeld solved numerically) = gamma_L (4 orbits): max relative deviation %s" % mp.nstr(worst, 2))
sys.stdout.flush()

# B5. limits
for muv in ('0.9', '0.4', 0, '-0.3', '-0.8'):
    o = ke.eikonal('1e-4', muv, True)
    assert abs(o['Om_prec'] / (mp.mpf('2e-4') / 27) - 1) < 1e-3 and abs(o['Om_th'] * 3 * mp.sqrt(3) - 1) < 1e-6 and abs(o['gam'] * 3 * mp.sqrt(3) - 1) < 1e-6
    assert abs(o['alpha'] - 1) < 1e-6
for av in ('0.5', '0.9', '0.99'):
    for sg in (1, -1):
        e = ke.equatorial(av, sg)
        r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
        o = ke.orbit(av, e[0] + sg * mp.mpf(10)**(-10) * (r2 - r1), True)
        assert abs(o['OmR'] * sg / e[1] - 1) < 1e-7 and abs(o['Om_th'] / e[2] - 1) < 1e-7 and abs(o['gam'] / e[3] - 1) < 1e-7 and abs(o['Om_prec'] / e[4] - 1) < 1e-6
    op, om, o0 = ke.eikonal(av, '1e-5', True), ke.eikonal(av, '-1e-5', True), ke.eikonal(av, 0, True)
    for key in ('OmR', 'Om_th', 'Om_prec', 'gam', 'alpha'):
        assert abs(op[key] / o0[key] - 1) < 1e-4 and abs(om[key] / o0[key] - 1) < 1e-4, (av, key)
# monotonicity of mu = b/(j + |b|) as a function of r_0, tested directly on a grid of radii (no root finding)
for av in ('0.05', '0.5', '0.9', '0.99', '0.9999'):
    r1, r2 = ke.r_ph(av, 1), ke.r_ph(av, -1)
    mus = [ke.orbit(av, r1 + (r2 - r1) * mp.mpf(i) / 60, True)['mu'] for i in range(1, 60)]
    assert all(mus[i + 1] < mus[i] for i in range(len(mus) - 1)) and mus[0] < 1 and mus[-1] > -1, av
# near-extremal limit: m^2 - a^2 = e^2, r_0 = m + xi e: q -> m^2 (3 - 4/xi^2), R''/2 -> 4 m^2/xi^2, e dt/d(Mino) -> 4 m^3/xi (E = 1)
e_, xi_ = sp.symbols('e xi', positive=True)
sub_ne = {a: sp.sqrt(m**2 - e_**2), r0: m + xi_ * e_}
assert sp.simplify(sp.limit(sp.simplify(qc.subs(sub_ne)), e_, 0) - m**2 * (3 - 4 / xi_**2)) == 0
assert sp.simplify(sp.limit(sp.simplify((R2 / 2).subs(sub_ne)), e_, 0) - 4 * m**2 / xi_**2) == 0
assert sp.simplify(sp.limit(sp.simplify((e_ * Tsum).subs(sub_ne)), e_, 0) - 4 * m**3 / xi_) == 0
mpos_ = sp.symbols('m_pos', positive=True)
assert sp.simplify(sp.limit(sp.simplify(bc.subs(sub_ne)).subs(m, mpos_), e_, 0) - 2 * mpos_) == 0
# extremal black hole: orbits r_0 = m, b = 2m, 0 <= q <= 3 m^2; mu decreases from 1 (q = 0) to mu_c (q = 3 m^2)
Lam, I2, Im, u0sq, u1sq = ke.theta_integrals(1, 2, 3, closed_form=True)
Jc = (7 * Lam + I2 - 4 * Im) / (2 * mp.pi)
mu_c = 2 / (Jc + 2)
assert abs(mu_c - mp.mpf('0.743980')) < 1e-6
# for a -> m, the orbits with mu > mu_c have r_0 -> m, Omega_R -> mu/2 and gamma_L -> 0; those with mu < mu_c keep gamma_L > 0
oa, ob = ke.eikonal('0.999999', '0.8', True), ke.eikonal('0.999999', '0.7', True)
kap6 = mp.sqrt(1 - mp.mpf('0.999999')**2) / (2 * (1 + mp.sqrt(1 - mp.mpf('0.999999')**2)))
assert abs(oa['OmR'] / mp.mpf('0.4') - 1) < 2e-3 and abs(oa['gam'] / kap6 - 1) < 5e-3 and oa['r0'] < mp.mpf('1.01') and ob['gam'] > 0.01 and ob['r0'] > mp.mpf('1.05')
oc = ke.eikonal('0.999999', '0.9', True)
assert abs(oc['gam'] / kap6 - 1) < 1e-3 and abs(oc['OmR'] / mp.mpf('0.45') - 1) < 2e-3
print("        a = 0.999999 m: mu = 0.9: gamma_L/kappa = %s, Omega_R/mu = %s; mu = 0.8: %s, %s; mu = 0.7: gamma_L = %s (kappa = %s)"
      % (mp.nstr(oc['gam'] / kap6, 6), mp.nstr(oc['OmR'] / mp.mpf('0.9'), 6), mp.nstr(oa['gam'] / kap6, 6), mp.nstr(oa['OmR'] / mp.mpf('0.8'), 6), mp.nstr(ob['gam'], 5), mp.nstr(kap6, 5)))
print("   B5. a -> 0: Omega_prec = 2a/(27 m^2), Omega_theta = gamma_L = 1/(3 sqrt(3) m), alpha = 1; circular orbits: closed forms; polar orbit: continuity at mu = 0; extremal case: mu_c = %s, alpha(mu_c) = %s (A = 7 m^2/4 x mm^2... i.e. A/mm^2 = 7/4): OK"
      % (mp.nstr(mu_c, 8), mp.nstr(7 / (Jc + 2)**2, 8)))
sys.stdout.flush()

# B6. Bohr-Sommerfeld against the exact angular eigenvalues (real c = l/4), s = 0, -2; m/l = 1, 3/4, 1/2, 0, -1/2, -1; l = 16, 32, 64
def exact_A(sv, l, mzv, cv):
    nb = max(40, l - max(abs(mzv), abs(sv)) + 25)
    Aex = complex((l - sv) * (l + sv + 1))
    nst = max(40, int(8 * cv))
    for i_ in range(1, nst + 1):
        ev = kq.angular_spectrum(sv, mzv, cv * i_ / nst, nb)
        Aex = ev[np.argmin(abs(ev - Aex))]
    assert abs(Aex.imag) < 1e-8
    return Aex.real


D6 = {}
for sv in (0, -2):
    for num, den in ((1, 1), (3, 4), (1, 2), (0, 1), (-1, 2), (-1, 1)):
        for l in (16, 32, 64):
            mzv, cv = l * num // den, l / 4
            Abs = bs_A(mp.mpf(cv), mp.mpf(mzv), mp.mpf(l - abs(mzv)) + mp.mpf(1) / 2, mp.mpf(l + 0.5)**2)
            D6[(sv, num / den, l)] = exact_A(sv, l, mzv, cv) - float(Abs)
        d16, d32, d64 = (D6[(sv, num / den, l)] for l in (16, 32, 64))
        assert abs(d64 - d32) < abs(d32 - d16) + 2e-3 and abs(d64 - d32) < 0.07, (sv, num, den, d16, d32, d64)     # converges to a constant
rng = {sv: (min(D6[(sv, x, 64)] for x in (1, 0.75, 0.5, 0, -0.5, -1)), max(D6[(sv, x, 64)] for x in (1, 0.75, 0.5, 0, -0.5, -1))) for sv in (0, -2)}
print("   B6. Bohr-Sommerfeld: exact A minus A_BS at l = 64, c = l/4, for m/l = 1, 3/4, 1/2, 0, -1/2, -1: s = 0: "
      + ", ".join("%.3f" % D6[(0, x, 64)] for x in (1, 0.75, 0.5, 0, -0.5, -1)) + "; s = -2: " + ", ".join("%.3f" % D6[(-2, x, 64)] for x in (1, 0.75, 0.5, 0, -0.5, -1)) + "  [A = A_BS + O(1)]: OK")
assert -0.27 < rng[0][0] and rng[0][1] < -0.21 and -5.0 < rng[-2][0] < -4.7 and -0.75 < rng[-2][1] < -0.55
# second-order effect of the odd term near the equator: A(s) - A(0) -> -s - s^2 (m+c)/(m-c) for m = +-l
for sgn, pred in ((1, 2 - 4 * (1 + 0.25) / (1 - 0.25)), (-1, 2 - 4 * (-1 + 0.25) / (-1 - 0.25))):
    got = [D6[(-2, float(sgn), l)] - D6[(0, float(sgn), l)] for l in (16, 32, 64)]
    assert abs(got[2] - pred) < abs(got[1] - pred) < abs(got[0] - pred) and abs(got[2] - pred) < 0.08, (sgn, pred, got)
# derivative with respect to c and complex values of c: A(c_0 + i eps) = A_BS(c_0) + i eps A_BS'(c_0) - eps^2 A_BS''(c_0)/2 + O(1),
# with the same constant as on the real axis (up to O(1/l)); s = -2, m/l = 1, 1/2, -1
def exact_A_c(sv, l, mzv, c0, dc):
    """eigenvalue at the complex value c0 + dc, followed from the real value c0"""
    nb = max(40, l - max(abs(mzv), abs(sv)) + 25)
    Aex = exact_A(sv, l, mzv, c0)
    for i_ in range(1, 9):
        ev = kq.angular_spectrum(sv, mzv, c0 + dc * i_ / 8, nb)
        Aex = ev[np.argmin(abs(ev - Aex))]
    return Aex


worst_d, worst_c = [], []
for num, den in ((1, 1), (1, 2), (-1, 1)):
    dd, cc = [], []
    for l in (16, 32, 64):
        mzv, c0 = l * num // den, mp.mpf(l) / 4
        Jv, hh = mp.mpf(l - abs(mzv)) + mp.mpf(1) / 2, mp.mpf('0.01')
        A0, Ap, Am = bs_A(c0, mp.mpf(mzv), Jv), bs_A(c0 + hh, mp.mpf(mzv), Jv), bs_A(c0 - hh, mp.mpf(mzv), Jv)
        d1, d2 = (Ap - Am) / (2 * hh), (Ap - 2 * A0 + Am) / hh**2
        he = 1e-3
        dex = (exact_A(-2, l, mzv, float(c0) + he) - exact_A(-2, l, mzv, float(c0) - he)) / (2 * he)
        dd.append(dex - float(d1))
        eps = -0.2
        Ac = exact_A_c(-2, l, mzv, float(c0), 1j * eps)
        cc.append(Ac - (float(A0) + 1j * eps * float(d1) - eps**2 * float(d2) / 2) - D6[(-2, num / den, l)])
    assert abs(dd[2]) < abs(dd[1]) < abs(dd[0]) and abs(dd[2]) < 0.25, (num, den, dd)
    assert abs(cc[2]) < abs(cc[1]) < abs(cc[0]) and abs(cc[2]) < 0.06, (num, den, cc)
    worst_d.append(dd[2]); worst_c.append(abs(cc[2]))
print("        s = -2, m = +-l: A(s) - A(0) -> -s - s^2 (m+c)/(m-c); dA/dc - dA_BS/dc at l = 64 (m/l = 1, 1/2, -1): " + ", ".join("%.3f" % x for x in worst_d)
      + "; complex c = l/4 - 0.2 i: |difference with the real-axis constant| = " + ", ".join("%.3f" % x for x in worst_c) + " (decreasing with l)")
# the statement fails when c approaches |m| for the modes |m| ~ l (Q = A - m^2 small): s = 0, m = l, c = l + 1/2
dbad = []
for l in (16, 32, 64):
    Abs = bs_A(mp.mpf(l + 0.5), mp.mpf(l), mp.mpf(1) / 2, mp.mpf(l + 0.5)**2 * mp.mpf('1.1'))
    dbad.append(exact_A(0, l, l, l + 0.5) - float(Abs))
print("        outside its domain of validity (s = 0, m = l, c = l + 1/2): exact A minus A_BS = " + ", ".join("%.2f" % x for x in dbad) + " for l = 16, 32, 64 (grows)")
assert dbad[2] > dbad[1] > dbad[0] > 0.8 and dbad[2] > 2.5
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------------------------
print("C. comparison with the exact quasinormal frequencies")
mp.mp.dps = 20
EX = {}


def exact(sv, l, mzv, nv, av):
    """Exact quasinormal frequency by Leaver's method, followed from a = 0 (seed: eikonal formula of Chap. 4)."""
    key = (sv, l, mzv, nv, av)
    if key not in EX:
        lt = l + 0.5
        w0 = (lt - 1j * (nv + 0.5)) / (3 * 3**0.5)
        if av == 0:
            EX[key] = kq.leaver_qnm(sv, l, mzv, 0.0, w0, n=nv)
        else:
            tr = kq.leaver_track(sv, l, mzv, nv, w0, a_end=av, da0=min(0.01, 0.1 / lt))
            EX[key] = (tr[-1][1], tr[-1][2])
        # the seed must have converged to the overtone nv: at a = 0, -Im(omega) ~ (nv+1/2)/(3 sqrt 3)
    return EX[key]


EK = {}


def eik(av, l, mzv, nv=0):
    key = (av, l, mzv, nv)
    if key not in EK:
        lt = mp.mpf(l) + mp.mpf(1) / 2
        o = ke.eikonal(mp.mpf(str(av)), mp.mpf(mzv) / lt, True)
        EK[key] = (complex(lt * o['OmR'] - 1j * (nv + mp.mpf(1) / 2) * o['gam']), float(o['alpha'] * lt**2), o)
    return EK[key]


# C1. table: a = 0.7 m, s = -2, n = 0
a_tab = 0.7
TAB = [(l, mzv) for mzv_sign in (1, 0, -1) for l in (2, 4, 8, 16, 32) for mzv in (mzv_sign * l,)]
lines = []
for (l, mzv) in TAB:
    wex, Aex = exact(-2, l, mzv, 0, a_tab)
    wek, Aek, o = eik(a_tab, l, mzv)
    lt = l + 0.5
    lines.append((l, mzv, mzv / lt, wex, wek, (wex.real - wek.real) * lt, (wex.imag - wek.imag) * lt * lt, Aex.real - Aek))
    # the exact mode must be the fundamental one
    assert abs(wex.imag / wek.imag - 1) < 0.15, (l, mzv, wex, wek)
with open(os.path.join(GEN, 'rin_eik_table.tex'), 'w') as fh:
    for i_, (l, mzv, muv, wex, wek, dre, dim, dA) in enumerate(lines):
        fh.write("$%d$ & $%d$ & $%.4f$ & $%.5f - %.5f\\,\\mathrm{i}$ & $%.5f - %.5f\\,\\mathrm{i}$ & $%.3f$ & $%.3f$ \\\\\n"
                 % (l, mzv, muv, wex.real, -wex.imag, wek.real, -wek.imag, dre, dim))
        if i_ in (4, 9):
            fh.write("\\hline\n")
    fh.write("\\hline%\n")
print("   C1. a = 0.7 m, s = -2, n = 0:  (l, m): exact, eikonal, (Re difference) x lt, (Im difference) x lt^2, A - alpha lt^2")
for (l, mzv, muv, wex, wek, dre, dim, dA) in lines:
    print("        (%2d,%3d): %.5f%+.5fi   %.5f%+.5fi   %+.3f  %+.3f  %+.2f" % (l, mzv, wex.real, wex.imag, wek.real, wek.imag, dre, dim, dA))
# Re A - A_R at l = 64 (the value for m = l is still drifting: -4.07, -4.13, -4.16 for l = 16, 32, 64, i.e. a limit of about -4.2)
dA64 = {}
for sg in (1, 0, -1):
    wex, Aex = exact(-2, 64, sg * 64, 0, a_tab)
    wek, Aek, o = eik(a_tab, 64, sg * 64)
    assert abs(wex.imag / wek.imag - 1) < 0.01
    dA64[sg] = Aex.real - Aek
print("        Re A - A_R at l = 64: m = l: %.3f, m = 0: %.3f, m = -l: %.3f" % (dA64[1], dA64[0], dA64[-1]))
assert abs(dA64[1] + 4.164) < 0.01 and abs(dA64[0] + 2.150) < 0.01 and abs(dA64[-1] + 1.47) < 0.01
d16, d32 = [x[7] for x in lines if x[1] == x[0] and x[0] in (16, 32)]
assert 0.4 < (dA64[1] - d32) / (d32 - d16) < 0.65 and abs(d32 + (d32 - d16) + 4.2) < 0.03       # geometric extrapolation: about -4.2
# convergence: the scaled differences tend to constants
for k in (0, 5, 10):
    assert abs(lines[k + 4][5] - lines[k + 3][5]) < 0.02 and abs(lines[k + 4][6] - lines[k + 3][6]) < 0.02
    assert abs(lines[k + 4][7] - lines[k + 3][7]) < 0.1
rel2 = [abs(lines[k][4].real / lines[k][3].real - 1) for k in (0, 5, 10)]
print("        relative error of the eikonal frequency for l = 2: Re: %.0f%%, %.0f%%, %.0f%% (m = 2, 0, -2); Im (m = 2): %.0f%%"
      % (100 * rel2[0], 100 * rel2[1], 100 * rel2[2], 100 * abs(lines[0][4].imag / lines[0][3].imag - 1)))
relR = {l: abs(wek.real / wex.real - 1) for (l, mzv, muv, wex, wek, dre, dim, dA) in lines if mzv == l}
relI = {l: abs(wek.imag / wex.imag - 1) for (l, mzv, muv, wex, wek, dre, dim, dA) in lines if mzv == l}
print("        m = l: relative error (with respect to the exact value) on Re: " + ", ".join("l=%d: %.2f%%" % (l, 100 * relR[l]) for l in relR) + "; on Im: " + ", ".join("l=%d: %.2f%%" % (l, 100 * relI[l]) for l in relI))
assert abs(relR[2] - 0.224) < 2e-3 and abs(relR[8] - 0.0168) < 2e-4 and abs(relR[32] - 0.00115) < 5e-5 and abs(relI[2] - 0.080) < 2e-3 and abs(relI[8] - 0.0101) < 2e-4
# s = 0: the eikonal value is not always an overestimate
w0s, wk0s = exact(0, 16, 8, 0, a_tab)[0], eik(a_tab, 16, 8)[0]
assert w0s.real > wk0s.real and abs(w0s.real - 3.84464) < 1e-5 and abs(wk0s.real - 3.84409) < 1e-5
sys.stdout.flush()

# C2. overtones and spin weights at l = 16, m = 8, a = 0.7 m
wk0, _, o16 = eik(a_tab, 16, 8)
for nv in (0, 1, 2):
    wex, _ = exact(-2, 16, 8, nv, a_tab)
    ratio = -wex.imag / ((nv + 0.5) * float(o16['gam']))
    print("   C2. (l, m) = (16, 8), n = %d: m omega = %.5f%+.5fi, -Im/[(n+1/2) gamma_L] = %.4f, Re/(lt Omega_R) = %.5f" % (nv, wex.real, wex.imag, ratio, wex.real / (16.5 * float(o16['OmR']))))
    assert abs(ratio - 1) < 0.004 * (1 + nv)**2 and abs(wex.real / (16.5 * float(o16['OmR'])) - 1) < 0.006
ws = {sv: exact(sv, 16, 8, 0, a_tab)[0] for sv in (0, -1, -2)}
print("        spin weights s = 0, -1, -2: m omega = " + ", ".join("%.5f%+.5fi" % (ws[sv].real, ws[sv].imag) for sv in (0, -1, -2)))
assert abs(ws[0] - ws[-2]) < 0.02 and abs(ws[-1] - ws[-2]) < 0.02
# C3. slow rotation: omega^(1) = d omega/d(a m)|_{a=0} -> 2/27
w1 = []
for l in (2, 4, 8, 16, 32):
    wp = kq.leaver_qnm(-2, l, l, 1e-3, exact(-2, l, l, 0, 0)[0])[0]
    wm = kq.leaver_qnm(-2, l, -l, 1e-3, exact(-2, l, l, 0, 0)[0])[0]              # omega_{-m}(a) = omega_m(-a)
    w1.append(((wp - wm) / (2e-3 * l)).real)
print("   C3. slow-rotation coefficient Re omega^(1) for l = 2, 4, 8, 16, 32: " + ", ".join("%.5f" % x for x in w1) + "  (2/27 = %.5f)" % (2 / 27))
assert abs(w1[0] - 0.062883) < 2e-5 and abs(w1[-1] - 2 / 27) < 2e-4 and all(w1[i_ + 1] > w1[i_] for i_ in range(4))
sys.stdout.flush()

# C3b. the modes m = +-l: omega ~ l |Omega_c| + Omega_theta/2 - i (n+1/2) gamma_L (circular orbit), to be compared with (l+1/2)|Omega_c|
for sg in (1, -1):
    e = ke.equatorial('0.7', sg)
    wex, _ = exact(-2, 32, sg * 32, 0, a_tab)
    w_circ = 32 * abs(float(e[1])) + 0.5 * float(e[2])
    w_naive = 32.5 * abs(float(e[1]))
    print("   C3b. (l, m) = (32, %d): exact Re = %.5f; l |Omega_c| + Omega_theta/2 = %.5f; (l+1/2) |Omega_c| = %.5f; eikonal (mu = l/lt) = %.5f; -2 Im = %.5f, gamma_L(circular) = %.5f"
          % (sg * 32, wex.real, w_circ, w_naive, eik(a_tab, 32, sg * 32)[0].real, -2 * wex.imag, float(e[3])))
    assert abs(wex.real - w_circ) < 0.012 and (sg == -1 or abs(wex.real - w_naive) > 0.04) and abs(w_circ - eik(a_tab, 32, sg * 32)[0].real) < 1e-3
# C3c. spacings: omega_R(l+1, m) - omega_R(l, m) ~ Omega_theta, omega_R(l, m+1) - omega_R(l, m) ~ Omega_prec  (l = 16, m = 8, a = 0.7 m)
d_l = exact(-2, 17, 8, 0, a_tab)[0].real - exact(-2, 16, 8, 0, a_tab)[0].real
d_m = exact(-2, 16, 9, 0, a_tab)[0].real - exact(-2, 16, 8, 0, a_tab)[0].real
print("   C3c. (l, m) = (16, 8), a = 0.7 m: omega(l+1) - omega(l) = %.5f (Omega_theta = %.5f); omega(m+1) - omega(m) = %.5f (Omega_prec = %.5f)"
      % (d_l, float(o16['Om_th']), d_m, float(o16['Om_prec'])))
assert abs(d_l / float(o16['Om_th']) - 1) < 0.01 and abs(d_m / float(o16['Om_prec']) - 1) < 0.02

# C4. table of the frequencies of the spherical photon orbits
with open(os.path.join(GEN, 'rin_eik_orbits.tex'), 'w') as fh:
    for av in ('0.5', '0.7', '0.9', '0.99'):
        for muv in ('1', '0.5', '0', '-0.5', '-1'):
            if muv in ('1', '-1'):
                sg = int(muv)
                e = ke.equatorial(av, sg)
                vals = (e[0], sg * e[1], e[2], e[4], e[3], mp.mpf(1))
            else:
                o = ke.eikonal(av, muv, True)
                vals = (o['r0'], o['OmR'], o['Om_th'], o['Om_prec'], o['gam'], o['alpha'])
            fh.write("%s & $%s$ & $%.4f$ & $%.5f$ & $%.5f$ & $%.5f$ & $%.5f$ & $%.4f$ \\\\\n"
                     % (("$%s$" % av) if muv == '1' else "", muv, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]))
        fh.write("\\hline%s\n" % ("%" if av == '0.99' else ""))
o7 = ke.eikonal('0.7', '0.5', True)
print("   C4. table of orbits written; a = 0.7 m, mu = 0.5: r_0 = %s, Omega_R = %s, Omega_theta = %s, Omega_prec = %s, gamma_L = %s" % tuple(mp.nstr(o7[k], 6) for k in ('r0', 'OmR', 'Om_th', 'Om_prec', 'gam')))

# C5. figure: Omega_R(mu) and gamma_L(mu) for a/m = 0.5, 0.9, 0.99; exact modes l = 3 and l = 8 at a = 0.9 m
mus = [mp.mpf(k) / 40 for k in range(-39, 40)]
fR = open(os.path.join(GEN, 'rin_eik_figR.tex'), 'w')
fG = open(os.path.join(GEN, 'rin_eik_figG.tex'), 'w')
for av, col in (('0.5', 'blue'), ('0.9', 'red'), ('0.99', 'green!55!black')):
    em, ep = ke.equatorial(av, -1), ke.equatorial(av, 1)
    orb = [ke.eikonal(av, mu_, True) for mu_ in mus]
    ptsR = [(-1.0, float(-em[1]))] + [(float(mu_), float(o_['OmR'])) for mu_, o_ in zip(mus, orb)] + [(1.0, float(ep[1]))]
    ptsG = [(-1.0, float(em[3]))] + [(float(mu_), float(o_['gam'])) for mu_, o_ in zip(mus, orb)] + [(1.0, float(ep[3]))]
    fR.write("\\draw[%s, thick] plot coordinates {%s};\n" % (col, " ".join("(%.4f,%.5f)" % p for p in ptsR)))
    fG.write("\\draw[%s, thick] plot coordinates {%s};\n" % (col, " ".join("(%.4f,%.5f)" % p for p in ptsG)))
    # mu is a decreasing function of r_0, Omega_R an increasing function of mu, and omega_R > m Omega_H (Omega_R > mu Omega_H)
    r0s = [o_['r0'] for o_ in orb]
    assert all(r0s[i_ + 1] < r0s[i_] for i_ in range(len(r0s) - 1)) and all(ptsR[i_ + 1][1] > ptsR[i_][1] for i_ in range(len(ptsR) - 1))
    OmH = mp.mpf(av) / (2 * (1 + mp.sqrt(1 - mp.mpf(av)**2)))
    assert all(p[1] > p[0] * float(OmH) for p in ptsR)
for l, opt in ((3, "draw=black, fill=white"), (8, "fill=black")):
    for mzv in range(-l, l + 1):
        wex, _ = exact(-2, l, mzv, 0, 0.9)
        fR.write("\\node[circle, %s, inner sep=1.0pt] at (%.4f,%.5f) {};\n" % (opt, mzv / (l + 0.5), wex.real / (l + 0.5)))
        fG.write("\\node[circle, %s, inner sep=1.0pt] at (%.4f,%.5f) {};\n" % (opt, mzv / (l + 0.5), -2 * wex.imag))
        if l == 8 and mzv in (-8, -3, 0, 5, 8):                 # the l = 8 points are close to the curves
            wek = eik(0.9, 8, mzv)[0]
            assert abs(wex.real / wek.real - 1) < 0.025 and abs(wex.imag / wek.imag - 1) < 0.03, (mzv, wex, wek)
fR.close()
fG.close()
print("   C5. figure written")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
