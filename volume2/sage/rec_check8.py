#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.6 "From the Weyl scalars to the Hertz potential", third part
(Sec. 10.6.6, outgoing radiation gauge; Sec. 10.6.7, numerical verification on regular modes): checks.

Usage:  python3 rec_check8.py          (mpmath, NumPy/SciPy through kerr_qnm.py and teu_radial.py; one to two minutes)

Modules: kerr_series.py (truncated power series at a base point: Kerr metric, Kinnersley tetrad, operators D_n^+-, L_n^+-, reduced
forms of Chap. 10, linearized Riemann tensor in Boyer-Lindquist coordinates), kerr_qnm.py (angular eigenvalue: Galerkin guess refined
by Leaver's continued fraction), teu_radial.py (radial solutions R^in, R^up: Frobenius series, Taylor continuation, asymptotic series).
40 digits; m = 1.  "Relative difference" of X and Y means |X - Y|/(|X| + |Y|).

Part A  generic series (not solutions), a = 7/10, base point r_0 = 33/10, theta_0 = 11/10, mode (w, mz) = (2/5, 2):
        A0  the series engine: tetrad scalar products; linearized Riemann tensor in coordinates against (e:rec:P0_Kerr), (e:rec:P4_Kerr)
            for a perturbation with ten unrelated components; Teukolsky operator (e:teu:def_T) against its reduced forms for s = +-2
        A1-A3  Lemma p:rec:reflection (reflection (t, phi) -> (-t, -phi)): T_2 (Delta^-2 iota^* psi) = Delta^-2 iota^* (T_-2 psi);
            S_4^dagger (zeta^4 Delta^-2 iota^* psi) = (1/4) iota^* (S_0^dagger psi); exchange of P_0 and P_4
        A4  Property p:rec:Weyl_ORG off shell: (e:rec:Psi4_ORG), antilinear part of (e:rec:Psi0_ORG), operator identity (e:rec:linear_ORG)
        A5-A6  Lemma p:rec:TS_PDE: the two operator identities of its proof on generic series; the relation between the polynomials
            Pi_r and Pi_theta; (e:rec:TS_PDE) on a solution of T_{-2} psi = 0 that is not a product of a function of r and one of theta
Part B  regular modes, six sets (a, w, l, mz) and base points: regular spheroidal harmonic S_{+2} (Frobenius series at both poles with the
        eigenvalue of kerr_qnm.py, normalized), S_{-2}(theta) := (-1)^(l+mz) S_{+2}(pi - theta) [Eq. (e:teu:sym_S)], R^in and R^up for s = -2:
        B1  A_{-2} = A_2 + 4; the solution regular at one pole is regular at the other one; S_{+2}(pi - theta) against Leaver's series
            for s = -2 (an independent computation, for a != 0)
        B2  L^-L^-L^-L^- S_{+2} = D S_{-2} and L^+L^+L^+L^+ S_{-2} = D S_{+2} with D > 0 (e:teu:TS_angular)
        B3  ingoing radiation gauge, two-mode potential (e:rec:psi_two_modes) with P = R^in, P~ = R^up: the metric perturbation
            Re S_0^dagger psi is built in coordinates; linearized Ricci tensor = 0; Psi_0 and Psi_4 from the linearized Riemann tensor
            against (e:rec:Weyl_modes), (e:rec:R_modes)
        B4  outgoing radiation gauge, potential (e:rec:psi_two_modes_ORG) with P_star = conj(R^up), P~_star = conj(R^in): same tests
            against (e:rec:Weyl_modes) with (e:rec:R_modes_ORG)
        B5  reconstruction from a single mode of Psi_4 (radial function R^up): potential of the ingoing gauge by (e:rec:inversion_Psi4),
            of the outgoing gauge by (e:rec:inversion_ORG); in both gauges Psi_4 is the prescribed mode (no conjugate component) and
            Psi_0 has the two components predicted by (e:rec:TS_modes_1)
        B6  parity (comment of Sec. 10.6.5): for P~ = +-P, the metric perturbation at (r_0, pi - theta_0) against the one at (r_0, theta_0)
        B7  (e:rec:two_potentials): the potential of the outgoing gauge deduced from the one of the ingoing gauge gives the same Weyl
            scalars; the two forms of (e:rec:inversion_ORG)
        and a table of numbers for Sec. 10.6.7 (first set)

What is NOT tested: the sign convention of the spheroidal harmonics (continuity in a w from the spin-weighted spherical harmonics):
S_{+2} is defined up to a global sign, which drops out of every formula; the gauge vector relating the two reconstructions of B5;
the behaviour of the reconstructed perturbations at the horizon, at infinity and on the axis; sums over modes.
"""
import sys
import time
import random
import mpmath as mp
from kerr_series import (J, Ser2, setup, s_add, s_scal, s_mul, s_inv, S0dag, S4dag, P0_Kerr, P4_Kerr, tensor_l, tensor_k, curvature, contract)
from kerr_qnm import angular_eig
from teu_radial import Radial

T0 = time.time()
mp.mp.dps = 40
NCHECK = [0]
half = mp.mpf(1) / 2


def ok(label, value, tol):
    v = float(abs(value))
    assert v < tol, "FAILED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-112s %.1e" % (label, v), flush=True)


def big(label, value, floor):
    v = float(abs(value))
    assert v > floor, "NEGATIVE CONTROL NOT DETECTED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-112s %.1e (must be > %.0e)" % (label, v, floor), flush=True)


rel = lambda x, y: abs(x - y) / (abs(x) + abs(y))


def relS(X, Y, n=1):
    """relative difference of two 2D series on their coefficients of order < n in each variable"""
    xs = [X.c[i][j] for i in range(n) for j in range(n)]
    ys = [Y.c[i][j] for i in range(n) for j in range(n)]
    return max(abs(x - y) for x, y in zip(xs, ys)) / (max(abs(x) for x in xs) + max(abs(y) for y in ys))


# ==================================================================================================================
print("Part A: generic series", flush=True)
a, m = mp.mpf(7) / 10, mp.mpf(1)
K = setup(a, m, mp.mpf(33) / 10, mp.mpf(11) / 10, N=7)
N = K.N
random.seed(8)
rnd = lambda: mp.mpf(random.randint(-9, 9)) / 7 + J * mp.mpf(random.randint(-9, 9)) / 5
gen = lambda: Ser2([[rnd() for j in range(N)] for i in range(N)])
w, mz = mp.mpf(2) / 5, 2
Ep, Em = K.env(w, mz), K.env(-w, -mz)                       # amplitudes of exp(-i w t + i mz phi) and of its image under iota
l_, k_, mv_, mb_ = K.val(K.l), K.val(K.k), K.val(K.mv), K.val(K.mb)
dot = lambda u, v: mp.fsum((K.g[A][B].v if K.g[A][B] is not None else 0) * u[A] * v[B] for A in range(4) for B in range(4))
ok("A0 tetrad: l.k = -1, m.mbar = 1, l.l = k.k = m.m = l.m = k.m = 0",
   max(abs(dot(l_, k_) + 1), abs(dot(mv_, mb_) - 1), abs(dot(l_, l_)), abs(dot(k_, k_)), abs(dot(mv_, mv_)), abs(dot(l_, mv_)), abs(dot(k_, mv_))), 1e-36)
hh = [[None] * 4 for _ in range(4)]
for A in range(4):
    for B in range(A, 4):
        hh[A][B] = hh[B][A] = gen()
X, _ = curvature(K, hh, w, mz)


def comp(T, u, v):
    tot = None
    for A in range(4):
        for B in range(4):
            tot = K.addn(tot, K.muln(T[A][B], K.muln(u[A], v[B])))
    return tot


c0, c4 = contract(X, l_, mv_, l_, mv_), contract(X, k_, mb_, k_, mb_)
p0 = P0_Kerr(comp(hh, K.l, K.l), comp(hh, K.l, K.mv), comp(hh, K.mv, K.mv), Ep).v
p4 = P4_Kerr(comp(hh, K.k, K.k), comp(hh, K.k, K.mb), comp(hh, K.mb, K.mb), Ep).v
ok("A0 linearized Riemann tensor in coordinates (generic h, ten components): (l,m,l,m) against (e:rec:P0_Kerr)", rel(c0, p0), 1e-35)
ok("A0 linearized Riemann tensor in coordinates (generic h, ten components): (k,mbar,k,mbar) against (e:rec:P4_Kerr)", rel(c4, p4), 1e-35)
big("A0 negative control: the component (k,m,k,m) instead of (k,mbar,k,mbar)", rel(contract(X, k_, mv_, k_, mv_), p4), 1e-3)


def Teuk(s, f, E):
    """Teukolsky operator (e:teu:def_T) on the amplitude of exp(-i w t + i mz phi)"""
    ft, fp = -J * E.w, J * E.mz
    r, De, sn, cs, cot = K.r, K.De, K.sn, K.cs, K.cot
    isn2 = K.isn * K.isn
    r2a2 = r * r + a**2
    rad = (De * f.dr()).dr() + s * (K.Dep * f.dr())                          # Delta^{-s} d_r (Delta^{s+1} d_r f)
    ang = f.dth().dth() + cot * f.dth()                                      # (1/sin) d_th (sin d_th f)
    return ((r2a2 * r2a2 / De - a**2 * sn * sn) * f * ft**2 + 4 * m * a * (r / De) * f * (ft * fp) + (a**2 / De - isn2) * f * fp**2
            - rad - ang - 2 * s * (a * ((r - m) / De) + J * (cs * isn2)) * f * fp - 2 * s * (m * ((r * r - a**2) / De) - r - J * a * cs) * f * ft
            + (s**2 * (cot * cot) - s) * f)


Tm2 = lambda f, E: -(E.De * E.Dm(-1, E.Dp(0, f))) - E.Lm(-1, E.Lp(2, f)) - 6 * (E.zb * E.dt(f))        # (e:teu:O4_reduced)
Tp2 = lambda f, E: -E.Dp(0, E.De * E.Dm(2, f)) - E.Lp(-1, E.Lm(2, f)) + 6 * (E.zb * E.dt(f))           # (e:teu:O0_reduced)
psi = gen()
ok("A0 Teukolsky operator (e:teu:def_T) against the reduced forms (e:teu:O0_reduced), (e:teu:O4_reduced) with (e:teu:O_T)",
   max(relS(Teuk(-2, psi, Ep), Tm2(psi, Ep), 3), relS(Teuk(2, psi, Ep), Tp2(psi, Ep), 3)), 1e-34)
# ---- Lemma p:rec:reflection.  iota^* f has the same coefficients as f and the opposite (w, mz).
De2 = K.De * K.De
psip = psi / De2                                             # psi' = Delta^-2 iota^* psi, amplitude for (-w, -mz)
ok("A1 T_2 (Delta^-2 iota^* psi) = Delta^-2 iota^* (T_-2 psi)", relS(Teuk(2, psip, Em), Teuk(-2, psi, Ep) / De2, 3), 1e-34)
big("A1 negative control: Delta^-1 instead of Delta^-2", relS(Teuk(2, psi / K.De, Em), Teuk(-2, psi, Ep) / K.De, 3), 1e-3)
t_kk, t_mbmb, t_kmb = S0dag(psi, Ep)
h_ll, h_mm, h_lm = S4dag(psip, Em)
rho2 = K.Sig
ok("A2 S_4^dagger (zeta^4 Delta^-2 iota^* psi) = (1/4) iota^* (S_0^dagger psi): components (l,l), (m,m), (l,m)",
   max(relS(h_ll, rho2 * rho2 / De2 * t_kk, 3), relS(h_mm, (K.ze / K.zb)**2 * t_mbmb / 4, 3), relS(h_lm, -(rho2 * K.ze / (K.De * K.zb)) * t_kmb / 2, 3)), 1e-34)
big("A2 negative control: sign of the component (l,m)", relS(h_lm, (rho2 * K.ze / (K.De * K.zb)) * t_kmb / 2, 3), 1e-1)
# same statement on the coordinate components: iota^* changes the sign of the components with exactly one index t or phi
T_irg, T_org = tensor_l(K, (t_kk, t_mbmb, t_kmb)), tensor_k(K, (h_ll, h_mm, h_lm))
sg = (-1, 1, 1, -1)
ok("A2 the same on the ten coordinate components (iota^* reverses the sign of the components with one index t or phi)",
   max(relS(T_org[A][B], T_irg[A][B] * (mp.mpf(sg[A] * sg[B]) / 4), 2) for A in range(4) for B in range(A, 4)), 1e-34)
Ac, Bc, Cc = gen(), gen(), gen()                                                    # components (k,k), (k,mbar), (mbar,mbar) of a generic h
lhs = P0_Kerr(4 * rho2 * rho2 / De2 * Ac, -(2 * rho2 * K.ze / (K.De * K.zb)) * Bc, (K.ze / K.zb)**2 * Cc, Em)
ok("A3 P_0 (iota^* h) = (4 zeta^4/Delta^2) iota^* (P_4 h)", relS(lhs, 4 * K.ze**4 / De2 * P4_Kerr(Ac, Bc, Cc, Ep), 3), 1e-34)
lhs = P4_Kerr(De2 / (4 * rho2 * rho2) * Ac, -(K.De * K.zb / (2 * rho2 * K.ze)) * Bc, (K.zb / K.ze)**2 * Cc, Em)    # Ac, Bc, Cc: components (l,l), (l,m), (m,m)
ok("A3 P_4 (iota^* h) = (Delta^2/(4 zeta^4)) iota^* (P_0 h)", relS(lhs, De2 / (4 * K.ze**4) * P0_Kerr(Ac, Bc, Cc, Ep), 3), 1e-34)
# ---- Property p:rec:Weyl_ORG off shell: t' = S_4^dagger (zeta^4 psi'), psi' generic amplitude of exp(-i w t + i mz phi)
psip = gen()
h_ll, h_mm, h_lm = S4dag(psip, Ep)
pb = psip.conj()                                                                    # conj(psi'): amplitude for (-w, -mz)
Dm4 = lambda f, E: E.Dm(0, E.Dm(0, E.Dm(0, E.Dm(0, f))))
Lp4 = lambda f, E: E.Lp(-1, E.Lp(0, E.Lp(1, E.Lp(2, f))))
zero = Ser2.const(0, N)
ok("A4 zeta^4 P_4 (conj t') = (1/64) Delta^2 (D_0^-)^4 [Delta^2 conj(psi')]   [so that (e:rec:Psi4_ORG) holds for Re t']",
   relS(K.ze**4 * P4_Kerr(zero, zero, h_mm.conj(), Em), De2 * Dm4(De2 * pb, Em) / 64, 3), 1e-34)
ok("A4 P_0 (conj t') = (1/16) L^+L^+L^+L^+ conj(psi')", relS(P0_Kerr(h_ll.conj(), zero, zero, Em), Lp4(pb, Em) / 16, 3), 1e-34)
T2p = Teuk(2, psip, Ep)
rhs = (mp.mpf(3) / 4 * m) * Ep.dt(psip) - (Ep.Lp(-1, K.ze**2 * Ep.Lm(2, De2 * T2p / K.zb)) + K.De * Ep.Dp(-1, K.ze**2 * Ep.Dm(0, De2 * T2p / K.zb))
                                           + 2 * m * (De2 * T2p)) / (16 * K.zb * De2)
lhs = P0_Kerr(h_ll, h_lm, h_mm, Ep)
ok("A4 operator identity (e:rec:linear_ORG) for P_0 (S_4^dagger (zeta^4 psi')), generic psi'", relS(lhs, rhs, 2), 1e-33)
big("A4 negative control: - (3/4) m d_t psi' instead of + (3/4) m d_t psi'", relS(lhs, rhs - (mp.mpf(3) / 2 * m) * Ep.dt(psip), 2), 1e-4)
big("A4 negative control: the terms in T_2 psi' omitted", relS(lhs, (mp.mpf(3) / 4 * m) * Ep.dt(psip), 2), 1e-4)
# ---- Lemma p:rec:TS_PDE: the operator identities behind the Teukolsky-Starobinsky identities, on functions of (r, theta)
K10 = setup(a, m, mp.mpf(33) / 10, mp.mpf(11) / 10, N=10, NS=14)
E10 = K10.env(w, mz)
c_ = a * w
cm = c_ * (c_ - mz)
O_r = lambda f: K10.De * E10.Dm(-1, E10.Dp(0, f)) + 6 * (K10.r * E10.dt(f))                   # Delta D_{-1}^- D_0^+ + 6 r d_t
O_t = lambda f: E10.Lm(-1, E10.Lp(2, f)) + 6 * J * a * (K10.cs * E10.dt(f))                   # L_{-1}^- L_2^+ + 6 i a cos(theta) d_t


def poly_apply(O, coefs, f):
    """sum_n coefs[n] O^n f"""
    out, cur = f * coefs[0], f
    for cn in coefs[1:]:
        cur = O(cur)
        out = out + cur * cn
    return out


Pi_r = (144 * c_**2 * (c_ - mz)**2 + 144 * m**2 * w**2, 96 * c_**2 - 48 * cm, 4 - 40 * cm, mp.mpf(4), mp.mpf(1))      # Pi_r(X) of the proof (increasing powers)
Pi_t = (144 * c_**2 * (c_ - mz)**2, -(96 * c_**2 - 48 * cm), 4 - 40 * cm, mp.mpf(-4), mp.mpf(1))                      # Pi_theta(X)
random.seed(21)
N = 10
g10 = gen()
De2_ = K10.De * K10.De
D4p = lambda f: E10.Dp(0, E10.Dp(0, E10.Dp(0, E10.Dp(0, f))))
D4m = lambda f: E10.Dm(0, E10.Dm(0, E10.Dm(0, E10.Dm(0, f))))
L4p = lambda f: E10.Lp(-1, E10.Lp(0, E10.Lp(1, E10.Lp(2, f))))
L4m = lambda f: E10.Lm(-1, E10.Lm(0, E10.Lm(1, E10.Lm(2, f))))
ok("A5 Delta^2 (D_0^-)^4 Delta^2 (D_0^+)^4 = Pi_r(Delta D_{-1}^- D_0^+ + 6 r d_t) on a generic series (Property p:teu:TT, radial dictionary)",
   relS(De2_ * D4m(De2_ * D4p(g10)), poly_apply(O_r, Pi_r, g10), 2), 1e-30)
ok("A5 L^-L^-L^-L^- L^+L^+L^+L^+ = Pi_theta(L_{-1}^- L_2^+ + 6 i a cos(theta) d_t) on a generic series (angular dictionary)",
   relS(L4m(L4p(g10)), poly_apply(O_t, Pi_t, g10), 2), 1e-30)
big("A5 negative control: Pi_r without the term 144 m^2 w^2", relS(De2_ * D4m(De2_ * D4p(g10)), poly_apply(O_r, (Pi_r[0] - 144 * m**2 * w**2,) + Pi_r[1:], g10), 2), 1e-12)
ok("A5 Pi_r(X) = Pi_theta(-X) + 144 m^2 w^2 (coefficients)", max(abs(Pi_r[n] - (-1)**n * Pi_t[n] - (144 * m**2 * w**2 if n == 0 else 0)) for n in range(5)), 1e-36)
# a solution of T_{-2} psi = 0 that is not a product: sum of three separated local solutions with different complex separation constants
psi_ns = None
for lam_j, y0, y1, z0, z1 in ((mp.mpc('3.4', '0.3'), 1, mp.mpc('0.2', '-0.5'), mp.mpc('0.7', '0.1'), mp.mpf('0.3')),
                              (mp.mpc('-0.6', '1'), mp.mpc('0.3', '0.8'), -1, 1, mp.mpc('-0.4', '0.9')),
                              (mp.mpc('2.5', '-0.25'), mp.mpc('-0.9', '0.2'), mp.mpc('0.6', '0.6'), mp.mpc('0.2', '-1'), 2)):
    Pj = K10.radial(-2, w, mz, lam_j, y0, y1)
    Sj = K10.angular(-2, w, mz, lam_j + 2 * a * mz * w - c_**2, z0, z1)
    term = K10.frt(Pj, Sj)
    psi_ns = term if psi_ns is None else psi_ns + term
Tm2_10 = -(K10.De * E10.Dm(-1, E10.Dp(0, psi_ns))) - E10.Lm(-1, E10.Lp(2, psi_ns)) - 6 * (K10.zb * E10.dt(psi_ns))
ok("A6 a non-separated solution of T_{-2} psi = 0 (three local solutions with different complex separation constants)",
   max(abs(Tm2_10.c[i][j]) for i in range(3) for j in range(3)) / abs(psi_ns.v), 1e-30)
lhs = De2_ * D4m(De2_ * D4p(psi_ns))
rhs = L4m(L4p(psi_ns)) - 144 * m**2 * E10.dt(E10.dt(psi_ns))
ok("A6 (e:rec:TS_PDE) Delta^2 (D_0^-)^4 Delta^2 (D_0^+)^4 psi = L^-..L^- L^+..L^+ psi - 144 m^2 d_t^2 psi on this solution", relS(lhs, rhs, 2), 1e-28)
big("A6 negative control: the term - 144 m^2 d_t^2 psi omitted", relS(lhs, L4m(L4p(psi_ns)), 2), 1e-12)
big("A6 negative control: the identity on a generic series (not a solution)", relS(De2_ * D4m(De2_ * D4p(g10)), L4m(L4p(g10)) - 144 * m**2 * E10.dt(E10.dt(g10)), 2), 1e-3)
N = K.N
print("  (%.0f s)" % (time.time() - T0), flush=True)


# ==================================================================================================================
print("Part B: regular modes", flush=True)


def frob_F(alpha, beta, cs, c, C, u, nt=220):
    """F(u), dF/du for the solution regular at u = 0 of u (2 - u) F'' + [4 alpha + 2 - 2 (alpha + beta + 1) u] F' + [c^2 (1-u)^2 - 2 cs (1-u) + C] F = 0"""
    b0, b1, b2 = c**2 - 2 * cs + C, -2 * c**2 + 2 * cs, c**2
    a1 = 2 * (alpha + beta + 1)
    f = [mp.mpf(1)]
    for n in range(nt):
        num = (n * (n - 1) + a1 * n - b0) * f[n] - (b1 * f[n - 1] if n >= 1 else 0) - (b2 * f[n - 2] if n >= 2 else 0)
        f.append(num / ((n + 1) * (2 * n + 4 * alpha + 2)))
    return mp.fsum(fn * u**n for n, fn in enumerate(f)), mp.fsum(n * fn * u**(n - 1) for n, fn in enumerate(f) if n > 0)


def spheroidal(s, mz, c, A):
    """Normalized regular solution of the angular Teukolsky equation, x = cos(theta) -> (S, dS/dx).  With S = (1-x)^al (1+x)^be F,
    al = |mz+s|/2, be = |mz-s|/2, the equation is (1-x^2) F'' + [2(be-al) - 2(al+be+1) x] F' + [c^2 x^2 - 2 c s x + C] F = 0,
    C = s + s^2 + A - (al+be)(al+be+1); F is expanded at the nearest pole.  Also returns the mismatch of the logarithmic derivatives
    of the two expansions at x = 0, which vanishes iff A is an eigenvalue."""
    al, be = mp.mpf(abs(mz + s)) / 2, mp.mpf(abs(mz - s)) / 2
    C = s + A - (al + be) * (al + be + 1) + s**2

    def Splus(x):
        u = 1 - x
        F, dFu = frob_F(al, be, c * s, c, C, u)
        pre = u**al * (1 + x)**be
        return pre * F, pre * (-al / u + be / (1 + x)) * F - pre * dFu

    def Sminus(x):
        v = 1 + x
        F, dFv = frob_F(be, al, -c * s, c, C, v)
        pre = v**be * (1 - x)**al
        return pre * F, pre * (be / v - al / (1 - x)) * F + pre * dFv

    ratio = Splus(mp.mpf(0))[0] / Sminus(mp.mpf(0))[0]
    mism = abs(Splus(mp.mpf(0))[1] / Sminus(mp.mpf(0))[1] / ratio - 1)
    S = lambda x: Splus(x) if x >= 0 else tuple(ratio * v for v in Sminus(x))
    nrm = mp.sqrt(mp.quad(lambda x: S(x)[0]**2, [-1, 0, 1]))
    return (lambda x: tuple(v / nrm for v in S(x))), mism


def leaver_series(s, mz, c, A, x, nt=600):
    """Leaver's series (e:teu:Leaver_series) with the coefficients (e:teu:Leaver_coef): (S, dS/dx) at x for the solution of the angular
    equation that is bounded at x = -1, S = e^{c x} (1+x)^{k_-} (1-x)^{k_+} sum_n a_n (1+x)^n, unnormalized."""
    kp, km = mp.mpf(abs(mz + s)) / 2, mp.mpf(abs(mz - s)) / 2
    lmin = max(abs(mz), abs(s))
    C0 = A + s * (s + 1) + c**2 - lmin * (lmin + 1) + 2 * c * (2 * km + s + 1)
    al = lambda n: 2 * (n + 1) * (n + 2 * km + 1)
    be = lambda n: C0 + 4 * c * n - n * (n + 2 * lmin + 1)
    ga = lambda n: -2 * c * (n + lmin + s)
    an = [mp.mpf(1), -be(0) / al(0)]
    for n in range(1, nt):
        an.append(-(be(n) * an[n] + ga(n) * an[n - 1]) / al(n))
    z = 1 + x
    u = mp.fsum(v * z**n for n, v in enumerate(an))
    du = mp.fsum(n * v * z**(n - 1) for n, v in enumerate(an) if n > 0)
    pre = mp.exp(c * x) * z**km * (1 - x)**kp
    return pre * u, pre * (c + km / z - kp / (1 - x)) * u + pre * du


def radial_data(eq, r0, which):
    """(R, R') at r0 of R^in (Frobenius series at the horizon, Taylor continuation) or R^up (asymptotic series at r = 90/|w|, idem)"""
    x0 = eq.eps / 4
    if which == 'in':
        (R, dR), _ = eq.horizon_basis(x0)
        rr = eq.rp + x0
        while rr < r0:
            r1 = min(r0, rr + (rr - eq.rp) / 2)
            R, dR = eq.taylor_step(rr, R, dR, r1)
            rr = r1
        return R, dR
    rr = 90 / abs(eq.w)
    R, dR = eq.infinity_series(+1, rr)
    while rr > r0:
        r1 = max(r0, rr - (rr - eq.rp) / 2)
        R, dR = eq.taylor_step(rr, R, dR, r1)
        rr = r1
    return R, dR


cj1 = lambda x: [mp.conj(v) for v in x]


def weyl(K, terms, builder, tens):
    """terms: two pairs (amplitude, (w', mz')) of dependences exp(-i w t + i mz phi) and its conjugate.  Builds the complex tensors,
    their linearized Riemann tensors (complex-linear extension), and returns, for the REAL perturbation Re(sum), the amplitudes of
    Psi_0 and Psi_4 along exp(-i w t + i mz phi) and along its conjugate, and the linearized Ricci tensor relative to the Riemann one."""
    l_, k_, mv_, mb_ = K.val(K.l), K.val(K.k), K.val(K.mv), K.val(K.mb)
    Xs, ric = [], mp.mpf(0)
    for f, (wp, mzp) in terms:
        if f is None:
            Xs.append(None)
            continue
        Xc, dR = curvature(K, tens(K, builder(f, K.env(wp, mzp))), wp, mzp)
        sc = max(abs(Xc[A][B][C][D]) for A in range(4) for B in range(4) for C in range(4) for D in range(4))
        ric = max(ric, max(abs(dR[B][D]) for B in range(4) for D in range(4)) / sc)
        Xs.append(Xc)
    ct = lambda Xc, v1, v2: mp.mpc(0) if Xc is None else contract(Xc, v1, v2, v1, v2)
    X1, X2 = Xs
    psi4 = ((ct(X1, k_, mb_) + mp.conj(ct(X2, k_, mv_))) / 2, (ct(X2, k_, mb_) + mp.conj(ct(X1, k_, mv_))) / 2)
    psi0 = ((ct(X1, l_, mv_) + mp.conj(ct(X2, l_, mb_))) / 2, (ct(X2, l_, mv_) + mp.conj(ct(X1, l_, mb_))) / 2)
    return psi0, psi4, ric


SETS = (("7/10", "2/5", 2, 2, "33/10", "11/10"), ("9/10", "-3/10", 3, 1, "5/2", "2"), ("1/2", "4/5", 2, -1, "4", "3/5"),
        ("0", "1/2", 2, 2, "3", "6/5"), ("19/20", "9/20", 4, 3, "17/10", "7/5"), ("3/5", "1/4", 2, 0, "5", "9/10"))
TABLE = {}
qq = lambda x: mp.mpf(x.split("/")[0]) / mp.mpf(x.split("/")[1]) if "/" in x else mp.mpf(x)
for iset, (a_, w_, l, mz, r0_, th0_) in enumerate(SETS):
    a, w, r0, th0 = [qq(x) for x in (a_, w_, r0_, th0_)]
    tag = "(a, w, l, mz) = (%s, %s, %d, %d), (r_0, theta_0) = (%s, %s):" % (a_, w_, l, mz, r0_, th0_)
    print("  set %d: %s" % (iset + 1, tag), flush=True)
    K = setup(a, m, r0, th0, N=5, NS=14)
    c = a * w
    A2, Am2 = mp.re(angular_eig(2, l, mz, c)), mp.re(angular_eig(-2, l, mz, c))
    lbar = Am2 - 2 * a * mz * w + c**2                                              # (e:teu:lambda_A) for s = -2
    D2 = lbar**2 * (lbar + 2)**2 - 8 * lbar * (c * (c - mz) * (5 * lbar + 6) - 12 * c**2) + 144 * c**2 * (c - mz)**2     # (e:teu:Starobinsky_D)
    assert D2 > 0
    Dst, Cst = mp.sqrt(D2), D2 + 144 * m**2 * w**2
    S2, mism = spheroidal(2, mz, c, A2)
    x0, s0, sig = mp.cos(th0), mp.sin(th0), (-1)**(l + mz)
    Sp_s = K.angular(2, w, mz, A2, S2(x0)[0], -s0 * S2(x0)[1])
    Sm_s = K.angular(-2, w, mz, Am2, sig * S2(-x0)[0], sig * s0 * S2(-x0)[1])        # S_{-2}(theta) := (-1)^(l+mz) S_{+2}(pi - theta)
    ok("B1 A_{-2} = A_2 + 4 (two eigenvalue computations); the solution regular at theta = 0 is regular at theta = pi", max(abs(Am2 - A2 - 4), mism), 1e-30)
    # independent computation of the bounded solution for s = -2: Leaver's series (bounded at x = -1), compared with S_{+2}(pi - theta)
    # through the logarithmic derivative at x_0 and the ratio of the values at x_0 and at x_1 = -3/10 (no normalization involved)
    # the second point x_1 is taken on the other side of the equator, so that the ratio involves both poles
    x1 = mp.mpf(-3) / 10 if x0 > 0 else mp.mpf(3) / 10
    if a != 0:                                                                 # for c = 0 the series terminates: nothing independent to compare
        Lv0, Lv1 = leaver_series(-2, mz, c, Am2, x0), leaver_series(-2, mz, c, Am2, x1)
        ok("B1 S_{+2}(pi - theta) against Leaver's series for s = -2 with the eigenvalue A_{-2} (logarithmic derivative, ratio of two values)",
           max(abs((Lv0[1] / Lv0[0]) / (-S2(-x0)[1] / S2(-x0)[0]) - 1), abs((Lv0[0] / Lv1[0]) / (S2(-x0)[0] / S2(-x1)[0]) - 1)), 1e-28)
        if iset == 1:
            Lw0, Lw1 = leaver_series(-2, mz, c, Am2 + mp.mpf('0.001'), x0), leaver_series(-2, mz, c, Am2 + mp.mpf('0.001'), x1)
            big("B1 negative control: Leaver's series with A_{-2} shifted by 0.001", abs((Lw0[0] / Lw1[0]) / (S2(-x0)[0] / S2(-x1)[0]) - 1), 1e-6)
    O = K.ops1(w, mz)
    L4m = O.lm(-1, O.lm(0, O.lm(1, O.lm(2, Sp_s))))
    L4p = O.lp(-1, O.lp(0, O.lp(1, O.lp(2, Sm_s))))
    ok("B2 L^-L^-L^-L^- S_{+2} = D S_{-2} and L^+L^+L^+L^+ S_{-2} = D S_{+2} with D > 0 and S_{-2} = (-1)^(l+mz) S_{+2}(pi - theta)",
       max(rel(L4m[0], Dst * Sm_s[0]), rel(L4m[1], Dst * Sm_s[1]), rel(L4p[0], Dst * Sp_s[0]), rel(L4p[1], Dst * Sp_s[1])), 1e-30)
    if (l + mz) % 2 == 1:
        big("B2 negative control: S_{-2} = + S_{+2}(pi - theta) for l + mz odd", rel(L4m[0], -Dst * Sm_s[0]), 1e-1)
    eq = Radial(-2, m, a, w, mz, lbar)
    Rin, dRin = radial_data(eq, r0, 'in')
    Rup, dRup = radial_data(eq, r0, 'up')
    P_s, Pt_s = K.radial(-2, w, mz, lbar, Rin, dRin), K.radial(-2, w, mz, lbar, Rup, dRup)
    d4 = lambda f: O.dp(0, O.dp(0, O.dp(0, O.dp(0, f))))
    dm4 = lambda f: O.dm(0, O.dm(0, O.dm(0, O.dm(0, f))))
    iD2 = s_inv(O.De2)
    ze = K.ze.v
    modes = ((w, mz), (-w, -mz))

    def irg(P, Pt):
        """Weyl scalars of Re S_0^dagger psi, psi = e S_{-2} P + conj(e S_{+2} P~), and their predicted amplitudes"""
        terms = [(None if P is None else K.frt(P, Sm_s), modes[0]), (None if Pt is None else K.frt(cj1(Pt), Sp_s), modes[1])]
        z = [mp.mpc(0)] * K.NS
        P, Pt = (z if P is None else P), (z if Pt is None else Pt)
        psi0, psi4, ric = weyl(K, terms, S0dag, tensor_l)
        Rp, Rpp = s_scal(mp.mpf(1) / 8, d4(Pt)), s_scal(mp.mpf(1) / 8, d4(P))                                        # (e:rec:R_modes)
        Rm = s_add(s_scal(Dst / 32, Pt), s_scal(3 * J * m * w / 8, P))
        Rmp = s_add(s_scal(Dst / 32, P), s_scal(3 * J * m * w / 8, Pt))
        return psi0, psi4, ric, (Rp[0], Rpp[0], Rm[0], Rmp[0])

    def org(Pp2, Ptp2):
        """Weyl scalars of Re S_4^dagger (zeta^4 psi'), Delta^2 psi' = e S_{+2} P_star + conj(e S_{-2} P~_star), and predicted amplitudes"""
        terms = [(None if Pp2 is None else K.frt(s_mul(Pp2, iD2), Sp_s), modes[0]), (None if Ptp2 is None else K.frt(s_mul(cj1(Ptp2), iD2), Sm_s), modes[1])]
        z = [mp.mpc(0)] * K.NS
        Pp2, Ptp2 = (z if Pp2 is None else Pp2), (z if Ptp2 is None else Ptp2)
        psi0, psi4, ric = weyl(K, terms, S4dag, tensor_k)
        Rp = s_mul(iD2, s_add(s_scal(Dst / 32, Ptp2), s_scal(-3 * J * m * w / 8, Pp2)))                               # (e:rec:R_modes_ORG)
        Rpp = s_mul(iD2, s_add(s_scal(Dst / 32, Pp2), s_scal(-3 * J * m * w / 8, Ptp2)))
        Rm, Rmp = s_scal(mp.mpf(1) / 128, s_mul(O.De2, dm4(Ptp2))), s_scal(mp.mpf(1) / 128, s_mul(O.De2, dm4(Pp2)))
        return psi0, psi4, ric, (Rp[0], Rpp[0], Rm[0], Rmp[0])

    def discrepancy(psi0, psi4, R):
        Rp, Rpp, Rm, Rmp = R
        return max(rel(psi0[0], Sp_s[0] * Rp), rel(psi0[1], Sm_s[0] * mp.conj(Rpp)), rel(psi4[0], Sm_s[0] * Rm / ze**4), rel(psi4[1], Sp_s[0] * mp.conj(Rmp) / ze**4))

    psi0, psi4, ric, R = irg(P_s, Pt_s)
    ok("B3 ingoing gauge, P = R^in, P~ = R^up: linearized Ricci tensor / linearized Riemann tensor", ric, 1e-30)
    ok("B3 ingoing gauge: Psi_0, Psi_4 from the Riemann tensor in coordinates against (e:rec:Weyl_modes), (e:rec:R_modes), four amplitudes", discrepancy(psi0, psi4, R), 1e-30)
    if iset == 0:
        Rw = (R[0], R[1], Dst / 32 * Pt_s[0] - 3 * J * m * w / 8 * P_s[0], R[3])
        big("B3 negative control: - 12 m d_t psi replaced by + 12 m d_t psi in the mode R_{-2}", discrepancy(psi0, psi4, Rw), 1e-4)
    psi0, psi4, ric, R = org(cj1(Pt_s), cj1(P_s))
    ok("B4 outgoing gauge, P_star = conj(R^up), P~_star = conj(R^in): linearized Ricci tensor / linearized Riemann tensor", ric, 1e-30)
    ok("B4 outgoing gauge: Psi_0, Psi_4 from the Riemann tensor in coordinates against (e:rec:R_modes_ORG), four amplitudes", discrepancy(psi0, psi4, R), 1e-30)
    if iset == 0:
        Pp2, Ptp2 = cj1(Pt_s), cj1(P_s)
        Rw = (((Dst / 32) * Ptp2[0] + 3 * J * m * w / 8 * Pp2[0]) * iD2[0], R[1], R[2], R[3])
        big("B4 negative control: + 12 m d_t psi' replaced by - 12 m d_t psi' in the mode R_{+2}", discrepancy(psi0, psi4, Rw), 1e-4)
    # ---- B5: reconstruction from the single mode rho^{-4} Psi_4 = e S_{-2} R^up
    Rt = Pt_s                                                                       # prescribed R_{-2}; R'_{-2} = 0
    P_irg, Pt_irg = s_scal(32 / Cst * (-12 * J * m * w), Rt), s_scal(32 / Cst * Dst, Rt)                              # (e:rec:inversion_Psi4)
    Ptp2 = s_scal(128 / Cst, s_mul(O.De2, d4(Rt)))                                                                  # (e:rec:inversion_ORG); P_star = 0
    pred0 = (Sp_s[0] * (4 * Dst / Cst) * d4(Rt)[0], Sm_s[0] * mp.conj(-48 * J * m * w / Cst * d4(Rt)[0]))             # (e:rec:TS_modes_1)
    target4 = Sm_s[0] * Rt[0] / ze**4
    out = []
    for name, res in (("ingoing", irg(P_irg, Pt_irg)), ("outgoing", org(None, Ptp2))):
        psi0, psi4, ric, _ = res
        ok("B5 reconstruction from one mode of Psi_4 (R^up), %s gauge: Ricci; Psi_4 = prescribed mode, conjugate component = 0" % name,
           max(ric, rel(psi4[0], target4), abs(psi4[1]) / abs(target4)), 1e-30)
        ok("B5 %s gauge: the two components of Psi_0 against (e:rec:TS_modes_1)" % name, max(rel(psi0[0], pred0[0]), rel(psi0[1], pred0[1])), 1e-30)
        out.append((psi0, psi4))
    ok("B5 the two gauges give the same Psi_0 (both components)", max(rel(out[0][0][0], out[1][0][0]), rel(out[0][0][1], out[1][0][1])), 1e-30)
    if iset == 0:
        TABLE.update(A2=A2, lbar=lbar, D=Dst, C=Cst, Rup=Rt[0], target4=target4, psi4=out[0][1], psi4o=out[1][1], psi0=out[0][0], psi0o=out[1][0], pred0=pred0,
                     Sm=Sm_s[0], Sp=Sp_s[0])
    # ---- B7: one perturbation, two potentials (e:rec:two_potentials); first (algebraic) equalities of (e:rec:inversion_ORG)
    psi0_i, psi4_i, _, R_i = irg(P_s, Pt_s)
    Pst = s_scal(4 / Cst, s_mul(O.De2, d4(s_add(s_scal(Dst, P_s), s_scal(12 * J * m * w, Pt_s)))))                    # P_star
    Ptst = s_scal(4 / Cst, s_mul(O.De2, d4(s_add(s_scal(Dst, Pt_s), s_scal(12 * J * m * w, P_s)))))                   # P~_star
    psi0_o, psi4_o, ric, _ = org(Pst, Ptst)
    ok("B7 (e:rec:two_potentials): the outgoing-gauge potential gives the same Psi_0 and Psi_4 (four amplitudes, from the Riemann tensors) as the ingoing one",
       max(ric, rel(psi0_o[0], psi0_i[0]), rel(psi0_o[1], psi0_i[1]), rel(psi4_o[0], psi4_i[0]), rel(psi4_o[1], psi4_i[1])), 1e-28)
    Rp_f, Rpp_f = s_scal(mp.mpf(1) / 8, d4(Pt_s)), s_scal(mp.mpf(1) / 8, d4(P_s))                                     # R_{+2}, R'_{+2} as functions
    alg = s_scal(32 / Cst, s_mul(O.De2, s_add(s_scal(Dst, Rpp_f), s_scal(12 * J * m * w, Rp_f))))
    algt = s_scal(32 / Cst, s_mul(O.De2, s_add(s_scal(Dst, Rp_f), s_scal(12 * J * m * w, Rpp_f))))
    ok("B7 first (algebraic) equalities of (e:rec:inversion_ORG) against the second ones (nearly automatic: consequence of (e:rec:TS_modes_1))",
       max(rel(alg[0], Pst[0]), rel(alg[1], Pst[1]), rel(algt[0], Ptst[0]), rel(algt[1], Ptst[1])), 1e-30)
    # ---- B6: parity under theta -> pi - theta, for P~ = +- P with P = R^in
    K2 = setup(a, m, r0, mp.pi - th0, N=5, NS=14)
    Sp2 = K2.angular(2, w, mz, A2, S2(-x0)[0], -s0 * S2(-x0)[1])
    Sm2 = K2.angular(-2, w, mz, Am2, sig * S2(x0)[0], sig * s0 * S2(x0)[1])
    worst, wrong = mp.mpf(0), mp.mpf(1)
    for eps in (1, -1):
        H = []
        for KK, Sm_, Sp_ in ((K, Sm_s, Sp_s), (K2, Sm2, Sp2)):
            T1 = tensor_l(KK, S0dag(KK.frt(P_s, Sm_), KK.env(w, mz)))
            T2 = tensor_l(KK, S0dag(KK.frt(cj1(s_scal(eps, P_s)), Sp_), KK.env(-w, -mz)))
            gv = lambda F: mp.mpc(0) if F is None else F.v
            H.append([[(gv(T1[A][B]) + mp.conj(gv(T2[A][B]))) / 2 for B in range(4)] for A in range(4)])           # amplitude of h along e
        sgn = (1, 1, -1, 1)
        sc = max(abs(H[0][A][B]) for A in range(4) for B in range(4))
        worst = max(worst, max(abs(sgn[A] * sgn[B] * H[1][A][B] - eps * sig * H[0][A][B]) for A in range(4) for B in range(4)) / sc)
        wrong = min(wrong, max(abs(sgn[A] * sgn[B] * H[1][A][B] + eps * sig * H[0][A][B]) for A in range(4) for B in range(4)) / sc)
    ok("B6 parity: for P~ = +-P, the reflection theta -> pi - theta maps Re S_0^dagger psi to +-(-1)^(l+mz) times itself (ten components)", worst, 1e-30)
    big("B6 negative control: the opposite sign", wrong, 1e-2)
    print("  (%.0f s)" % (time.time() - T0), flush=True)

# ---- table of Sec. 10.6.7 (first set)
ns = lambda z, n=12: mp.nstr(z, n)
print("\nTable for Sec. 10.6.7: a = 7/10, w = 2/5, l = mz = 2, r_0 = 33/10, theta_0 = 11/10 (m = 1)")
print("  _2A = %s   lbar = %s   D = %s   C = %s" % (ns(TABLE['A2'], 14), ns(TABLE['lbar'], 14), ns(TABLE['D'], 14), ns(TABLE['C'], 14)))
print("  S_{-2}(theta_0) = %s   S_{+2}(theta_0) = %s   R^up(r_0) = %s" % (ns(TABLE['Sm']), ns(TABLE['Sp']), ns(TABLE['Rup'])))
print("  prescribed Psi_4 amplitude          %s" % ns(TABLE['target4']))
for name, k4, k0 in (("ingoing ", 'psi4', 'psi0'), ("outgoing", 'psi4o', 'psi0o')):
    print("  %s gauge: Psi_4 (e) %s   |Psi_4 (ebar)|/|Psi_4 (e)| = %s" % (name, ns(TABLE[k4][0]), mp.nstr(abs(TABLE[k4][1]) / abs(TABLE[k4][0]), 2)))
    print("  %s gauge: Psi_0 (e) %s   Psi_0 (ebar) %s" % (name, ns(TABLE[k0][0]), ns(TABLE[k0][1])))
print("  predicted:      Psi_0 (e) %s   Psi_0 (ebar) %s" % (ns(TABLE['pred0'][0]), ns(TABLE['pred0'][1])))
print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
