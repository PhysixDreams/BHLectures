#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Beyond the Kerr spectrum": checks of the statements of the text and generation of the
tables and figures of the section (plain Python: numpy, scipy, mpmath, sympy; modules ds_qnm, schw_pert, kerr_qnm and
kerr_excitation of this directory).

  A  de Sitter spacetime: the quasinormal modes of the static patch (polynomial solutions, connection coefficients),
     and the limit of small Schwarzschild-de Sitter black holes.
  B  Schwarzschild-de Sitter black holes (massless scalar field; two methods: Chebyshev collocation and matching of
     Frobenius series): photon-sphere and de Sitter families, limits Lambda -> 0 and r_+ -> r_c (Poeschl-Teller);
     table gen/rin_ds_table.tex.
  C  Reissner-Nordstrom-de Sitter black holes and strong cosmic censorship: exponents at the Cauchy horizon, the three
     families of modes, comparison with Cardoso et al. (2018), eikonal formula, values of beta (table
     gen/rin_scc_table.tex); scan of the purely damped l = 0 modes far from extremality; eikonal limit of the coupled
     perturbations of the Reissner-Nordstrom black hole; connection coefficients at the Cauchy horizon.
  D  shift of a quasinormal frequency under a perturbation of the potential: regularized-integral formula against the
     direct computation and against the coefficients of the parametrized formalism of Cardoso et al. (2019);
     excitation factor as the inverse of the norm (Regge-Wheeler equation); two Kerr examples with a non-constant
     perturbation, one of which requires the finite part.
  E  reflecting surface: transfer function, echoes in a time evolution, quasinormal modes of the cavity;
     table gen/rin_echo_table.tex and figure files gen/rin_echo_figA.tex, gen/rin_echo_figB.tex.

Run time: about 6 minutes (single process).
"""
import os
import sys
import time
import numpy as np
import mpmath as mp
import sympy as sy
from scipy.special import lambertw
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_qnm as dq
import schw_pert as spt

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
NOK = [0]
T0 = time.time()


def ok(msg):
    NOK[0] += 1
    print("  [ok] %-100s (%.0f s)" % (msg, time.time() - T0), flush=True)


def sci(x, nd=2):
    e = int(np.floor(np.log10(abs(x))))
    m_ = x / 10.0**e
    if round(m_, nd) >= 10:
        m_, e = m_ / 10, e + 1
    return ("$%." + str(nd) + "f\\times 10^{%d}$") % (m_, e)


def cfmt(z, nd=4):
    return ("%." + str(nd) + "f%+." + str(nd) + "fi") % (z.real, z.imag)


def texc(z, nd=4):
    return ("$%." + str(nd) + "f %s %." + str(nd) + "f\\,\\mathrm{i}$") % (z.real, "-" if z.imag < 0 else "+", abs(z.imag))


# =====================================================================================================================
print("A. de Sitter spacetime")
# ---------------------------------------------------------------------------------------------------------------------
# A1: for omega L = -i p with p = l + 2n or l + 2n + 3, R = r^l (1 - r^2)^(-p/2) F(a, b; l + 3/2; r^2) with
#     a = (l - p)/2, b = (l + 3 - p)/2 solves (r^2 f R')' + (omega^2 r^2/f - l(l+1)) R = 0, f = 1 - r^2 (L = 1),
#     and F is a polynomial of degree n in r^2 (so that (1 - r^2)^(p/2) R is smooth at r = 1).
r = sy.symbols('r', positive=True)
# A0: with z = r^2 and R = z^(l/2) (1 - z)^(-i w/2) W(z), the radial equation is the hypergeometric equation with
#     a = (l - i w)/2, b = (l + 3 - i w)/2, c = l + 3/2
zs, ws_, ls_ = sy.symbols('z omega ell')
Wf = sy.Function('W')
Rz = zs**(ls_ / 2) * (1 - zs)**(-sy.I * ws_ / 2) * Wf(zs)
# (r^2 f R')' + (w^2 r^2/f - l(l+1)) R with r = sqrt(z): d/dr = 2 sqrt(z) d/dz
ddr = lambda F_: 2 * sy.sqrt(zs) * sy.diff(F_, zs)
radial = ddr(zs * (1 - zs) * ddr(Rz)) + (ws_**2 * zs / (1 - zs) - ls_ * (ls_ + 1)) * Rz
a_s, b_s, c_s = (ls_ - sy.I * ws_) / 2, (ls_ + 3 - sy.I * ws_) / 2, ls_ + sy.Rational(3, 2)
hyp = zs * (1 - zs) * sy.diff(Wf(zs), zs, 2) + (c_s - (a_s + b_s + 1) * zs) * sy.diff(Wf(zs), zs) - a_s * b_s * Wf(zs)
quot = radial / (4 * zs**(ls_ / 2 + 1) * (1 - zs)**(-sy.I * ws_ / 2)) - hyp
# the identity quot = 0 holds for any function W: checked with W = cos(1.3 z) + z^3 at generic complex (l, w) and several z (30 digits)
quot = quot.subs(Wf(zs), sy.cos(sy.Rational(13, 10) * zs) + zs**3).doit()
for (lv, wv) in ((sy.Rational(2), sy.Rational(3, 10) - sy.I * sy.Rational(7, 10)), (sy.Rational(7, 3), -sy.Rational(11, 10) + sy.I * sy.Rational(2, 5)), (sy.Integer(0), sy.Rational(5, 4))):
    for zv in (sy.Rational(1, 7), sy.Rational(1, 2), sy.Rational(9, 10)):
        val = sy.N(quot.subs({ls_: lv, ws_: wv, zs: zv}), 30)
        assert abs(val) < 1e-24, (lv, wv, zv, val)
ok("A0  reduction of the radial equation of de Sitter spacetime to the hypergeometric equation (a, b, c) = ((l - i w)/2, (l + 3 - i w)/2, l + 3/2)")

cnt = 0
for l in range(0, 4):
    for n in range(0, 4):
        for fam in (0, 3):
            p = l + 2 * n + fam
            a_, b_, c_ = sy.Rational(l - p, 2), sy.Rational(l + 3 - p, 2), sy.Rational(2 * l + 3, 2)
            # terminating hypergeometric series (one of a, b is -n)
            F = sum(sy.rf(a_, k) * sy.rf(b_, k) / (sy.rf(c_, k) * sy.factorial(k)) * r**(2 * k) for k in range(n + 1))
            assert (a_ == -n) or (b_ == -n)
            f = 1 - r**2
            R = r**l * f**sy.Rational(-p, 2) * F
            w2 = -sy.Integer(p)**2                                  # omega^2 with omega = -i p
            res = sy.diff(r**2 * f * sy.diff(R, r), r) + (w2 * r**2 / f - l * (l + 1)) * R
            res = sy.simplify(res * f**sy.Rational(p, 2) / r**l)
            assert res == 0, (l, n, fam, res)
            assert sy.degree(sy.Poly(F, r)) == 2 * n if n > 0 else True
            cnt += 1
ok("A1  de Sitter modes omega L = -i(l + 2n), -i(l + 2n + 3): polynomial solutions, %d cases (l, n <= 3), symbolic" % cnt)

# A2: characterization.  g := (1-z)^(i w/2) R = z^(l/2) F(a, b; c; z), a = (l - i w)/2, b = (l + 3 - i w)/2, c = l + 3/2,
#     c - a - b = i w.  (i) generic connection formula checked numerically; (ii) the coefficient 1/(Gamma(a) Gamma(b)) of the
#     non-smooth term vanishes iff i w = l + 2n or l + 2n + 3; (iii) for i w a positive integer p outside these values,
#     the p-th derivative of F(a, b; c; z) diverges logarithmically at z = 1.
mp.mp.dps = 30
z0 = mp.mpf('0.7')
for (l, w) in ((1, mp.mpc('0.3', '-0.8')), (2, mp.mpc('-1.1', '-2.3')), (0, mp.mpc('0.4', '0.6'))):
    a_, b_, c_ = (l - 1j * w) / 2, (l + 3 - 1j * w) / 2, mp.mpf(2 * l + 3) / 2
    lhs = mp.hyp2f1(a_, b_, c_, z0)
    A_ = mp.gamma(c_) * mp.gamma(c_ - a_ - b_) / (mp.gamma(c_ - a_) * mp.gamma(c_ - b_))
    B_ = mp.gamma(c_) * mp.gamma(a_ + b_ - c_) * mp.rgamma(a_) * mp.rgamma(b_)
    rhs = A_ * mp.hyp2f1(a_, b_, a_ + b_ - c_ + 1, 1 - z0) + B_ * (1 - z0)**(c_ - a_ - b_) * mp.hyp2f1(c_ - a_, c_ - b_, c_ - a_ - b_ + 1, 1 - z0)
    assert abs(lhs - rhs) < mp.mpf(10)**(-22) * abs(lhs), (l, w)
    assert abs(B_) > 1e-6                                           # generic frequency: the non-smooth term is present
for l in range(0, 5):
    modes = set([l + 2 * n for n in range(8)] + [l + 2 * n + 3 for n in range(8)])
    for p in range(0, 14):
        a_, b_ = mp.mpf(l - p) / 2, mp.mpf(l + 3 - p) / 2
        vanish = (mp.rgamma(a_) * mp.rgamma(b_) == 0)
        assert vanish == (p in modes), (l, p)
# (iii) example: l = 1, p = 2 (not a mode): F(a, b; c; z) with c - a - b = 2; second derivative ~ log(1 - z)
l, p = 1, 2
a_, b_, c_ = mp.mpf(l - p) / 2, mp.mpf(l + 3 - p) / 2, mp.mpf(2 * l + 3) / 2
d2 = lambda z: mp.diff(lambda t: mp.hyp2f1(a_, b_, c_, t), z, 2)
slope = (d2(1 - mp.mpf('1e-6')) - d2(1 - mp.mpf('1e-4'))) / (mp.log(mp.mpf('1e-6')) - mp.log(mp.mpf('1e-4')))
pred = -mp.gamma(c_) * mp.rgamma(a_) * mp.rgamma(b_)               # DLMF 15.8.10: -(z-1)^p log(1-z) Gamma(c)/(Gamma(a)Gamma(b) p!) => d^p/dz^p ~ -Gamma(c)/(Gamma(a)Gamma(b)) log(1-z)
assert abs(slope / pred - 1) < 2e-3, (slope, pred)
mp.mp.dps = 15
ok("A2  connection formula (3 generic frequencies, 1e-22); 1/(Gamma(a)Gamma(b)) = 0 iff i omega L in {l+2n} U {l+2n+3} (l <= 4, p <= 13); log term for (l, p) = (1, 2)")

# A3: small Schwarzschild-de Sitter black hole: the de Sitter family tends to the modes of de Sitter spacetime
Lam, Mb = 1e-3, 1.0
kdS = np.sqrt(Lam / 3)
found = {}
for (l, p_) in ((1, 1), (1, 3), (2, 2)):
    w = dq.mode(Mb, 0.0, Lam, l, -1j * p_ * kdS * 1.001, Ns=(60, 80), tol=1e-3)
    assert abs(w.real) < 1e-6 * kdS
    found[(l, p_)] = -w.imag / kdS
print("     Lambda m^2 = 1e-3: purely damped modes, -Im(omega)/sqrt(Lambda/3) = " + ", ".join("%.5f (l = %d, p = %d)" % (v, k[0], k[1]) for k, v in found.items()))
assert abs(found[(1, 1)] - 1) < 2e-4 and abs(found[(2, 2)] - 2) < 2e-4 and abs(found[(1, 3)] - 3) < 6e-3
ok("A3  Schwarzschild-de Sitter, Lambda m^2 = 1e-3: de Sitter family at -i sqrt(Lambda/3) x %.5f, %.4f [l = 1], %.5f [l = 2]"
   % (found[(1, 1)], found[(1, 3)], found[(2, 2)]))

# =====================================================================================================================
print("B. Schwarzschild-de Sitter black holes")
# ---------------------------------------------------------------------------------------------------------------------
SCHW = {1: 0.2929361 - 0.0976600j, 2: 0.4836439 - 0.0967588j}     # m omega, massless scalar field, Schwarzschild (Leaver)


def families(Mb, Q, Lam, l, N1, N2, tol=1e-5):
    """Global solver: least damped oscillating mode (Re > 0) and least damped purely damped mode (other than omega = 0)."""
    w = dq.qnms(Mb, Q, Lam, l, N1=N1, N2=N2, tol=tol)
    scale = np.max(np.abs(w)) if len(w) else 1.0
    osc = [x for x in w if x.real > 1e-6 * scale]
    dmp = [x for x in w if abs(x.real) <= 1e-6 * scale and x.imag < -1e-8 * scale]
    osc = sorted(osc, key=lambda x: -x.imag)
    dmp = sorted(dmp, key=lambda x: -x.imag)
    return (osc[0] if osc else None), (dmp[0] if dmp else None), osc, dmp


def eikonal(Q, Lam):
    """Angular velocity and Lyapunov exponent of the photon sphere of a Reissner-Nordstrom-de Sitter black hole."""
    rph = (3 + np.sqrt(9 - 8 * Q * Q)) / 2
    f = dq.f_of(1.0, Q, Lam, rph)
    d2f = -4.0 / rph**3 + 6 * Q * Q / rph**4 - 2 * Lam / 3
    return rph, np.sqrt(f) / rph, np.sqrt(f * (2 * f - rph**2 * d2f) / (2 * rph**2))


lines = []
tabB = {}
frob_diff = []
LAMS = (0.001, 0.01, 0.04, 0.08, 0.10, 0.11)
prev = {('ps', 1): SCHW[1], ('ps', 2): SCHW[2], 'kp': 0.25}
for Lam in (0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.105, 0.11):   # continuation in Lambda
    rn, rm, rp, rc = dq.horizons(1.0, 0.0, Lam)
    km, kp, kc = dq.surface_gravities(1.0, 0.0, Lam)
    row = [Lam, rp, rc, kp, kc]
    for l in (1, 2):
        # continuation from the Schwarzschild mode; the guess is rescaled by kappa_+ (omega ~ kappa_+ near the Nariai limit)
        o = dq.mode(1.0, 0.0, Lam, l, prev[('ps', l)] * kp / prev['kp'], Ns=(60, 80), tol=2e-5, window=0.3)
        prev[('ps', l)] = o
        try:                                                                           # close to the value of de Sitter spacetime
            d = dq.mode(1.0, 0.0, Lam, l, -1j * l * np.sqrt(Lam / 3), Ns=(60, 80), tol=3e-4)
            assert abs(d.real) < 1e-5 * abs(d)
        except RuntimeError:
            d = None                                                                   # not resolved in double precision
        assert o.real > 0
        if Lam >= 0.04 and Lam in LAMS:                                                # global check: these are the least damped ones
            og, dg, _, dall = families(1.0, 0.0, Lam, l, 60, 80)
            assert abs(og - o) < 1e-5 * abs(o), (Lam, l, og, o)
            if d is not None:
                assert all(-x.imag > -d.imag * (1 - 1e-3) for x in dall), (Lam, l, dall, d)   # no purely damped mode above d
        if Lam in LAMS:
            # second method (matching of Frobenius series, 30 digits): cross-check of the collocation, and de Sitter modes
            # that the collocation does not resolve in double precision
            o2 = dq.mode_frob(1.0, 0.0, Lam, l, o)
            kd_ = np.sqrt(Lam / 3)
            d2 = dq.mode_frob(1.0, 0.0, Lam, l, None, bracket=(0.985 * l * kd_, 1.0005 * l * kd_), nscan=12)
            assert abs(o2 - o) < 5e-5 * abs(o), (Lam, l, o, o2)
            if d is not None:
                assert abs(d2 - d) < 5e-4 * abs(d), (Lam, l, d, d2)
            frob_diff.append(abs(o2 - o) / abs(o))
            o, d = o2, d2
        row += [o, d]
    prev['kp'] = kp
    if Lam not in LAMS:
        continue
    tabB[Lam] = row
    kd_ = np.sqrt(Lam / 3)
    dsv = [(-row[i_].imag / kd_ if row[i_] is not None else None) for i_ in (6, 8)]
    print("     Lambda m^2 = %.3f: r_+ = %.4f, r_c = %.4f, kappa_+ = %.5f, kappa_c = %.5f; PS: %s (l=1), %s (l=2); dS, -Im(omega)/sqrt(Lambda/3): %s (l=1), %s (l=2)"
          % (Lam, rp, rc, kp, kc, cfmt(row[5], 5), cfmt(row[7], 5), *[("%.4f" % v if v is not None else "-") for v in dsv]))
    lines.append("$%.3f$ & $%.3f$ & $%.2f$ & $%.4f$ & $%.4f$ & %s & %s & %s & %s \\\\" % (
        Lam, rp, rc, kp, kc, texc(row[5]), texc(row[7]), *[("$%.3f$" % v if v is not None else "--") for v in dsv]))
with open(os.path.join(GEN, 'rin_ds_table.tex'), 'w') as fo:
    fo.write("\n".join(lines) + "\n\\hline%\n")
# limit Lambda -> 0 of the photon-sphere modes
for l in (1, 2):
    d1 = abs(tabB[0.001][5 + 2 * (l - 1)] - SCHW[l])
    d2 = abs(tabB[0.01][5 + 2 * (l - 1)] - SCHW[l])
    assert d1 < 3e-3 and d1 < d2 / 5, (l, d1, d2)
# eikonal formula for Schwarzschild-de Sitter: omega ~ sqrt(1 - 9 Lambda m^2)/(3 sqrt(3) m) [(l + 1/2) - i (n + 1/2)]
eik_err = []
for Lam in LAMS:
    pref = np.sqrt(1 - 9 * Lam) / (3 * np.sqrt(3))
    assert abs(eikonal(0.0, Lam)[1] - pref) < 1e-14 and abs(eikonal(0.0, Lam)[2] - pref) < 1e-14
    eik_err.append(abs(tabB[Lam][7] - pref * (2.5 - 0.5j)) / abs(tabB[Lam][7]))
assert max(eik_err) < 0.045, eik_err
print("     l = 2 photon-sphere mode against the eikonal formula: relative differences " + " ".join("%.3f" % e for e in eik_err))
# de Sitter family: -Im(omega)/sqrt(Lambda/3) close to l for small Lambda m^2
for Lam in (0.001, 0.01):
    for l in (1, 2):
        v = -tabB[Lam][6 + 2 * (l - 1)].imag / np.sqrt(Lam / 3)
        assert abs(v - l) < (3e-4 if Lam == 0.001 else 3e-3) * l, (Lam, l, v)
dom = {Lam: ("dS" if (tabB[Lam][6] is not None and -tabB[Lam][6].imag < -tabB[Lam][5].imag) else "PS") for Lam in tabB}
print("     least damped mode among (l = 1 PS, l = 1 dS): " + ", ".join("%.3f: %s" % (k, v) for k, v in dom.items()))
dsmax = max(abs(-tabB[Lam][6 + 2 * (l - 1)].imag / np.sqrt(Lam / 3) / l - 1) for Lam in LAMS for l in (1, 2))
assert dsmax < 5e-3, dsmax                                                            # de Sitter modes within 0.5 % of l sqrt(Lambda/3)
ok("B1  table gen/rin_ds_table.tex (collocation and Frobenius matching agree within %.0e); Lambda -> 0: |m omega_PS - m omega_Schw| = %.1e (l = 1), %.1e (l = 2) at Lambda m^2 = 1e-3; de Sitter modes within %.1e of l sqrt(Lambda/3)"
   % (max(frob_diff), abs(tabB[0.001][5] - SCHW[1]), abs(tabB[0.001][7] - SCHW[2]), dsmax))

# near-extremal (Nariai) limit: omega/kappa_+ -> sqrt(l(l+1) - 1/4) - i(n + 1/2)  (Poeschl-Teller, Cardoso & Lemos 2003)
errs = []
for eps in (1e-2, 1e-3, 1e-4):
    Lam = (1 - eps) / 9
    km, kp, kc = dq.surface_gravities(1.0, 0.0, Lam)
    for l in (1, 2):
        _, _, osc, _ = families(1.0, 0.0, Lam, l, 40, 60, tol=1e-7)
        w0_, w1_ = osc[0] / kp, osc[1] / kp
        pt = np.sqrt(l * (l + 1) - 0.25)
        errs.append((eps, l, abs(w0_ - (pt - 0.5j)), abs(w1_ - (pt - 1.5j))))
print("     Nariai limit: |omega/kappa_+ - PT| = " + "; ".join("eps=%g, l=%d: %.1e (n=0), %.1e (n=1)" % e for e in errs))
assert all(e[2] < 0.012 for e in errs if e[0] == 1e-4) and all(e[2] < 0.1 for e in errs)
for i_ in (0, 1):                                  # the error decreases as sqrt(eps), i.e. as (r_c - r_+)/r_+
    assert 2.5 < errs[i_][2] / errs[i_ + 2][2] < 3.6 and 2.5 < errs[i_ + 2][2] / errs[i_ + 4][2] < 3.6
ok("B2  limit r_+ -> r_c: omega/kappa_+ -> sqrt(l(l+1) - 1/4) - i(n + 1/2) (errors %.1e, %.1e for 1 - 9 Lambda m^2 = 1e-4, decreasing as its square root)" % (errs[4][2], errs[5][2]))

# =====================================================================================================================
print("C. Reissner-Nordstrom-de Sitter black holes and the Cauchy horizon")
# ---------------------------------------------------------------------------------------------------------------------
# C1: exponents at a simple zero r_- of f with f'(r_-) = -2 kappa_-: R ~ z^(+- i omega/(2 kappa_-))
z, kap, om, sig, r0 = sy.symbols('z kappa omega sigma r_0', positive=True)
g1, g2 = sy.symbols('g_1 g_2')
fser = -2 * kap * z * (1 + g1 * z + g2 * z**2)                      # f near r_-, z = r - r_-
rr = r0 + z
# with R = z^sigma:  (r^2 f R')' = z^(sigma-1) * d1,  (omega^2 r^2/f) R = z^(sigma-1) * d2, where
d1 = sy.cancel(sy.diff(rr**2 * fser * sig * z**(sig - 1), z) / z**(sig - 1))      # terms of the radial equation divided by z^(sigma-1)
d1 = sy.simplify(sy.powsimp(sy.expand(d1)))
d2 = sy.cancel(om**2 * rr**2 * z / fser)
lead = sy.simplify((d1 + d2).subs(z, 0))
assert sy.simplify(lead + 2 * kap * r0**2 * (sig**2 + om**2 / (4 * kap**2))) == 0, lead
ok("C1  indicial equation at the inner horizon: sigma^2 + omega^2/(4 kappa_-^2) = 0")


def rnds(Lam, x):
    Qm = dq.q_max(1.0, Lam)
    Q = x * Qm
    rts = dq.polish_roots(1.0, Q, Lam, dq.horizons(1.0, Q, Lam))
    ks_ = [abs(dq.df_of(1.0, Q, Lam, r_)) / 2 for r_ in rts[1:]]
    return Q, rts, ks_


# C2: comparison with Cardoso, Costa, Destounis, Hintz & Jansen (2018)
Q, rts, (km, kp, kc) = rnds(0.06, 0.996)
_, d0, _, _ = families(1.0, Q, 0.06, 0, 60, 80)
_, d1, _, _ = families(1.0, Q, 0.06, 1, 60, 80)
o10, _, _, _ = families(1.0, Q, 0.06, 10, 60, 80)
print("     Lambda M^2 = 0.06, Q/Q_max = 0.996: kappa_- = %.6f, kappa_+ = %.6f, kappa_c = %.6f; omega/kappa_-: NE (l=0) %.4f i, dS (l=1) %.4f i, PS (l=10) %s"
      % (km, kp, kc, d0.imag / km, d1.imag / km, cfmt(o10 / km)))
assert abs(d0.imag / km + 0.8539) < 1.5e-4 and abs(d1.imag / km + 1.5004) < 1.5e-4
d0f, d1f = dq.mode_frob(1.0, Q, 0.06, 0, d0), dq.mode_frob(1.0, Q, 0.06, 1, d1)                 # second method
assert abs(d0f - d0) < 2e-5 * abs(d0) and abs(d1f - d1) < 2e-5 * abs(d1) and abs(d0f.real) < 1e-15 and abs(d1f.real) < 1e-15
assert abs(d0f.imag / km + 0.8539013779) < 2e-9 and abs(d1f.imag / km + 1.5003853731) < 2e-9   # all the digits of the published values
p1f = dq.mode_frob(1.0, Q, 0.06, 1, (3.2426 - 0.7958j) * km)                                   # photon-sphere modes l = 1 and l = 10
p10f = dq.mode_frob(1.0, Q, 0.06, 10, o10)
assert abs(p1f / km - (3.2426164126 - 0.7958326323j)) < 3e-9 and abs(p10f / km - (23.1897597770 - 0.7649242108j)) < 3e-9
assert abs(p10f - o10) < 1e-6 * abs(o10)
print("     Frobenius matching: omega/kappa_- = %.10f i (NE), %.10f i (dS), %.10f %+.10f i (PS, l = 1), %.10f %+.10f i (PS, l = 10)"
      % (d0f.imag / km, d1f.imag / km, (p1f / km).real, (p1f / km).imag, (p10f / km).real, (p10f / km).imag))
Q2, rts2, (km2, kp2, kc2) = rnds(0.02, 0.9966)
_, e0, _, _ = families(1.0, Q2, 0.02, 0, 60, 80)
assert abs(e0.imag / km2 + 0.87005) < 3e-4
ok("C2  Cardoso et al. (2018), Table I: the four frequencies reproduced to the ten digits published by the Frobenius matching (omega_NE/kappa_- = %.10f i, omega_dS/kappa_- = %.10f i), to 1e-4 by the collocation; second point %.5f i (published -0.87005 i for Q/Q_max ~ 0.9966)"
   % (d0f.imag / km, d1f.imag / km, e0.imag / km2))

# C3: eikonal formula for the photon-sphere modes: omega ~ (l + 1/2) Omega_c - i (n + 1/2) lambda_L
rph, Om, lyap = eikonal(Q, 0.06)
o20, _, _, _ = families(1.0, Q, 0.06, 20, 60, 80)
e10, e20 = abs(o10 - (10.5 * Om - 0.5j * lyap)), abs(o20 - (20.5 * Om - 0.5j * lyap))
print("     photon sphere: r = %.5f, Omega_c = %.6f, lambda_L = %.6f; |omega - eikonal| = %.2e (l = 10), %.2e (l = 20)" % (rph, Om, lyap, e10, e20))
assert e20 < e10 / 1.7 and e10 < 2e-3 and abs(-o20.imag / (0.5 * lyap) - 1) < 1e-3
ok("C3  eikonal limit: -Im(omega)/(lambda_L/2) = %.5f (l = 10), %.5f (l = 20); lambda_L/(2 kappa_-) = %.4f" % (-o10.imag / (0.5 * lyap), -o20.imag / (0.5 * lyap), lyap / (2 * km)))

# C4: table of beta
lines = []
betas = {}
for Lam in (0.06,):
    for x in (0.90, 0.95, 0.99, 0.992, 0.996, 0.999):
        Qx, rtsx, (kmx, kpx, kcx) = rnds(Lam, x)
        _, dne, _, dl0 = families(1.0, Qx, Lam, 0, 60, 80)
        _, dds, _, _ = families(1.0, Qx, Lam, 1, 60, 80)
        ops, _, _, _ = families(1.0, Qx, Lam, 10, 60, 80)
        _, _, ly = eikonal(Qx, Lam)
        bps, bds, bne = ly / (2 * kmx), -dds.imag / kmx, (-dne.imag / kmx if dne is not None else np.nan)
        assert abs(-ops.imag / kmx / bps - 1) < 2e-3
        assert abs(-dds.imag / np.sqrt(Lam / 3) - 1) < 2e-2                   # the l = 1 purely damped mode is the de Sitter mode
        beta = np.nanmin([bps, bds, bne])
        betas[x] = (bps, bds, bne, beta)
        print("     Lambda M^2 = %.2f, Q/Q_max = %.3f: r_- = %.4f, r_+ = %.4f, kappa_- = %.5f; -Im(omega)/kappa_-: PS (eikonal) %.4f, dS (l=1) %.4f, NE (l=0) %s; beta = %.4f"
              % (Lam, x, rtsx[1], rtsx[2], kmx, bps, bds, ("%.4f" % bne) if np.isfinite(bne) else "-", beta))
        lines.append("$%.3f$ & $%.4f$ & $%.4f$ & $%.4f$ & $%.3f$ & $%.3f$ & %s & $%.3f$ \\\\" % (
            x, rtsx[1], rtsx[2], kmx, bps, bds, ("$%.3f$" % bne) if np.isfinite(bne) else "--", beta))
with open(os.path.join(GEN, 'rin_scc_table.tex'), 'w') as fo:
    fo.write("\n".join(lines) + "\n\\hline%\n")
assert betas[0.90][3] < 0.5 < betas[0.996][3] < 1 and betas[0.999][3] < 1


def beta_ps(x):
    Qx, rtsx, (kmx, kpx, kcx) = rnds(0.06, x)
    return eikonal(Qx, 0.06)[2] / (2 * kmx) - 0.5


xc = brentq(beta_ps, 0.9, 0.996)
ok("C4  table gen/rin_scc_table.tex (Lambda M^2 = 0.06); beta = %.3f, %.3f, %.3f for Q/Q_max = 0.99, 0.996, 0.999; beta_PS = 1/2 at Q/Q_max = %.4f"
   % (betas[0.99][3], betas[0.996][3], betas[0.999][3], xc))

# C5: Reissner-Nordstrom black hole (Lambda = 0): photon sphere, angular velocity and Lyapunov exponent
qs, rs_, ms_ = sy.symbols('q r m', positive=True)
fRN = 1 - 2 * ms_ / rs_ + qs**2 / rs_**2
rphs = (3 * ms_ + sy.sqrt(9 * ms_**2 - 8 * qs**2)) / 2
assert sy.simplify(sy.diff(fRN / rs_**2, rs_).subs(rs_, rphs)) == 0
Oms = sy.sqrt(fRN) / rs_
lams = sy.sqrt(fRN * (2 * fRN - rs_**2 * sy.diff(fRN, rs_, 2)) / (2 * rs_**2))
serO = sy.series((Oms.subs(rs_, rphs) * 3 * sy.sqrt(3)).subs(ms_, 1), qs, 0, 4).removeO()
serL = sy.series((lams.subs(rs_, rphs) * 3 * sy.sqrt(3)).subs(ms_, 1), qs, 0, 4).removeO()
assert sy.simplify(serO - (1 + qs**2 / 6)) == 0 and sy.simplify(serL - (1 + qs**2 / 18)) == 0
assert sy.simplify(Oms.subs(rs_, rphs).subs(qs, ms_) - 1 / (4 * ms_)) == 0 and sy.simplify(lams.subs(rs_, rphs).subs(qs, ms_) - sy.sqrt(2) / (8 * ms_)) == 0
# consistency with the numerical function used above
assert abs(eikonal(0.5, 0.0)[1] - float(Oms.subs(rs_, rphs).subs({qs: 0.5, ms_: 1}))) < 1e-14
ok("C5  Reissner-Nordstrom: 3 sqrt(3) m Omega_c = 1 + q^2/6 + O(q^4), 3 sqrt(3) m lambda_L = 1 + q^2/18 + O(q^4) (q = charge/m); extremal: Omega_c = 1/(4m), lambda_L = sqrt(2)/(8m)")

# C4b: purely damped modes l = 0 far from extremality (second method): scan of the imaginary axis.  The Wronskian of the two
# Frobenius solutions changes sign at its zeros (quasinormal modes) and at its poles alpha = k kappa_+ or k kappa_c (k integer).
mp.mp.dps = 30
scan_res = {}
for x, amax in ((0.90, 0.30), (0.95, 0.55)):
    Qx, rtsx, (kmx, kpx, kcx) = rnds(0.06, x)
    st = dq.mp_setup(1.0, Qx, 0.06)
    kmm, kpp, kcc = -st[2][1] / 2, st[2][2] / 2, -st[2][3] / 2
    fW = lambda al: mp.re(dq.wronskian_frob(1.0, Qx, 0.06, 0, mp.mpc(0, -al * kmm), st))
    grid = [mp.mpf('0.02') + mp.mpf('0.005') * k for k in range(int(round((amax - 0.02) / 0.005)) + 1)]
    vals = [fW(al) for al in grid]
    zeros, npoles = [], 0
    for k in range(len(grid) - 1):
        if vals[k] * vals[k + 1] < 0:
            al = mp.findroot(fW, (grid[k], grid[k + 1]), solver='anderson', verify=False, tol=mp.mpf(10)**(-20), maxsteps=80)
            if abs(fW(al)) < mp.mpf(10)**(-12):
                zeros.append(float(al))
            else:                                                             # a pole: alpha/kappa_+ or alpha/kappa_c is an integer
                qp, qc = al * kmm / kpp, al * kmm / kcc
                assert min(abs(qp - mp.nint(qp)), abs(qc - mp.nint(qc))) < mp.mpf(10)**(-6), (x, al, qp, qc)
                npoles += 1
    scan_res[x] = (zeros, npoles)
    bps_, bds_ = betas[x][0], betas[x][1]
    assert len(zeros) >= 1 and zeros[0] > 1.5 * max(bps_, bds_), (x, zeros)      # beta is not changed by the l = 0 modes
    print("     Q/Q_max = %.2f: purely damped l = 0 modes with 0.02 < -Im(omega)/kappa_- < %.2f: %s (and %d poles); in units of sqrt(Lambda/3): %s"
          % (x, amax, ", ".join("%.4f" % z_ for z_ in zeros), npoles, ", ".join("%.3f" % (z_ * float(kmm) / np.sqrt(0.02)) for z_ in zeros)))
assert abs(scan_res[0.90][0][0] - 0.2426) < 2e-4 and abs(scan_res[0.95][0][0] - 0.5065) < 2e-4
ok("C4b far from extremality, the least damped purely damped l = 0 modes are at -Im(omega)/kappa_- = %.3f (Q/Q_max = 0.90) and %.3f (0.95), above the photon-sphere and l = 1 de Sitter values"
   % (scan_res[0.90][0][0], scan_res[0.95][0][0]))

# C6: coupled gravitational-electromagnetic perturbations of the Reissner-Nordstrom black hole (axial potentials of
# Chandrasekhar's book): V_i = f [l(l+1)/r^2 - q_j/r^3 + 4 Q^2/r^4] (i != j), q_{1,2} = 3m +- sqrt(9 m^2 + 4 Q^2 (l-1)(l+2)).
# Lowest-order WKB (Schutz-Will) at the maximum:  Re(omega) - (l + 1/2) Omega_c -> -+ Q Omega_c/r_ph,  -Im(omega) -> lambda_c/2.
mp.mp.dps = 30


def rn_wkb(Qv, l, fam):
    Qv = mp.mpf(Qv)
    mu2 = (l - 1) * (l + 2)
    qj = 3 + (1 if fam == 'grav' else -1) * mp.sqrt(9 + 4 * Qv**2 * mu2)     # gravitational-led: q_1; electromagnetic-led: q_2
    fr = lambda r_: 1 - 2 / r_ + Qv**2 / r_**2
    V = lambda r_: fr(r_) * (l * (l + 1) / r_**2 - qj / r_**3 + 4 * Qv**2 / r_**4)
    rph_ = (3 + mp.sqrt(9 - 8 * Qv**2)) / 2
    r0_ = mp.findroot(lambda r_: mp.diff(V, r_), rph_)
    d2V = fr(r0_) * mp.diff(lambda r_: fr(r_) * mp.diff(V, r_), r0_)         # d^2 V/dx^2, dx = dr/f
    assert d2V < 0
    return mp.sqrt(V(r0_) - 0.5j * mp.sqrt(-2 * d2V))


shift_err = []
for Qv in ('0.5', '1'):
    rph_ = (3 + mp.sqrt(9 - 8 * mp.mpf(Qv)**2)) / 2
    fph = 1 - 2 / rph_ + mp.mpf(Qv)**2 / rph_**2
    Om_ = mp.sqrt(fph) / rph_
    lam_ = mp.sqrt(fph * (2 * fph - rph_**2 * (-4 / rph_**3 + 6 * mp.mpf(Qv)**2 / rph_**4)) / (2 * rph_**2))
    pred_ = mp.mpf(Qv) * Om_ / rph_
    for fam, sg in (('grav', -1), ('em', 1)):
        e50, e400 = [mp.re(rn_wkb(Qv, l, fam)) - (l + mp.mpf(1) / 2) * Om_ - sg * pred_ for l in (50, 400)]
        g400 = -mp.im(rn_wkb(Qv, 400, fam)) / (lam_ / 2) - 1
        assert abs(e400) < abs(e50) / 5 and abs(e400) < 3e-4 and abs(g400) < 1e-3, (Qv, fam, e50, e400, g400)
        shift_err.append(float(abs(e400)))
    if Qv == '1':                                 # extremal: Q Omega_c/r_ph = Omega_c/2
        assert abs(pred_ - Om_ / 2) < mp.mpf(10)**(-25)
# Q -> 0: q_1 = 6m (Regge-Wheeler potential, s = 2) and q_2 = 0 (electromagnetic potential): the lowest-order WKB values are
# then those of the Schwarzschild black hole for l = 2 (0.3737 - 0.0890 i and 0.4576 - 0.0950 i within the WKB accuracy)
assert abs(rn_wkb(0, 2, 'grav') - (0.3737 - 0.0890j)) < 0.04 and abs(rn_wkb(0, 2, 'em') - (0.4576 - 0.0950j)) < 0.04
mp.mp.dps = 15
ok("C6  Reissner-Nordstrom, coupled perturbations (WKB at lowest order): Re(omega) = (l + 1/2) Omega_c -+ Q Omega_c/r_ph + o(1) for the gravitational-led/electromagnetic-led modes (residual %.0e at l = 400), -Im(omega) -> lambda_c/2"
   % max(shift_err))

# C7: a quasinormal mode at the Cauchy horizon: coefficients (c1, c2) of the regular and non-smooth solutions of Lemma "modes at an
# inner horizon" in the mode that is regular on the event horizon (normalization: Frobenius solutions with leading coefficient 1)
Q, rts, (km, kp, kc) = rnds(0.06, 0.996)
c2s = []
for (x, l, g) in ((0.99, 0, None), (0.996, 0, d0f), (0.996, 1, d1f), (0.996, 2, (5.4796 - 0.7754j) * km)):
    Qx, rtsx, (kmx, kpx, kcx) = rnds(0.06, x)
    if g is None:
        g = families(1.0, Qx, 0.06, 0, 60, 80)[1]
    wx = dq.mode_frob(1.0, Qx, 0.06, l, g)
    c1_, c2_ = dq.cauchy_coeffs(1.0, Qx, 0.06, l, wx)
    c2s.append(c2_)
    print("     Q/Q_max = %.3f, l = %d, omega/kappa_- = %s: c1 = %s, c2 = %s" % (x, l, cfmt(wx / kmx, 5), cfmt(c1_, 4), cfmt(c2_, 4)))
    assert abs(c2_) > 0.1
ok("C7  the coefficient of the non-smooth solution at the Cauchy horizon does not vanish for the %d modes examined (|c2| between %.2f and %.2f)"
   % (len(c2s), min(abs(c_) for c_ in c2s), max(abs(c_) for c_ in c2s)))

# =====================================================================================================================
print("D. shift of a quasinormal frequency under a perturbation of the potential")
# ---------------------------------------------------------------------------------------------------------------------
REF_ODD = {0: 0.24725 + 0.092643j, 1: 0.15985 + 0.018208j, 2: 0.096632 - 0.0024155j, 3: 0.058491 - 0.0037179j,
           4: 0.036679 - 0.00043870j, 10: 0.0036853 + 0.0065244j}            # r_H e_j^-, l = 2 (Cardoso et al. 2019, Table I)
REF_SC = {0: 0.15782 + 0.054078j, 1: 0.11307 + 0.015119j, 2: 0.076570 + 0.00016782j, 3: 0.051121 - 0.0032973j,
          4: 0.034527 - 0.0024724j, 10: 0.0050350 + 0.0037363j}              # r_H d_j^0, l = 2
NSER = 160
JS = (0, 1, 2, 3, 4, 10)


def shifts(eq, w0, js=JS, fd=True, delta=1e-5):
    """(B_n, {j: (integral formula, finite difference)}) for delta Vr = alpha rH^(j-2) r^(-j)."""
    rH = eq.rH
    ser_r = np.zeros(NSER + 1, dtype=complex)
    ser_r[0], ser_r[1] = rH, 1.0
    wser = [(1, ser_r)] + [(0, rH**(j - 2) * spt.series_power(j, rH, NSER)) for j in js]
    wfun = [lambda r_: 1 / (1 - rH / r_)] + [(lambda r_, j=j: rH**(j - 2) * r_**(-j)) for j in js]
    Aout, I = eq.reg_integrals(w0, wser, wfun)
    IN = I[0]
    B = 1j / (2 * w0 * IN)
    out = {}
    for j, Ij in zip(js, I[1:]):
        e_int = Ij / (2 * w0 * IN)
        e_fd = None
        if fd:
            e_fd = (eq.with_pert(j, delta).qnm(w0) - eq.with_pert(j, -delta).qnm(w0)) / (2 * delta)
        out[j] = (e_int, e_fd)
    return B, out


eqg = spt.regge_wheeler(2, 2)
w220 = eqg.qnm(0.7473 - 0.1779j)
assert abs(w220 - (0.74734337 - 0.17792463j)) < 2e-8
assert abs(eqg.qnm(0.7473 - 0.1779j, theta=1.0, L=80.0) - w220) < 1e-11            # independence of the half-line
Bg, sh = shifts(eqg, w220)
dmax_int = max(abs(sh[j][0] - REF_ODD[j]) / abs(REF_ODD[j]) for j in JS)
dmax_fd = max(abs(sh[j][1] - REF_ODD[j]) / abs(REF_ODD[j]) for j in JS)
dmax = max(abs(sh[j][0] - sh[j][1]) for j in JS)
for j in JS:
    print("     l = 2, s = 2, n = 0, j = %2d: r_H e_j = %s (regularized integrals), %s (direct); Cardoso et al.: %s" % (j, cfmt(sh[j][0], 6), cfmt(sh[j][1], 6), cfmt(REF_ODD[j], 6)))
assert dmax_int < 5e-5 and dmax_fd < 5e-5 and dmax < 2e-8
assert abs(Bg - (0.12690 + 0.02032j)) < 1e-5
ok("D1  Regge-Wheeler l = 2: delta omega = -i B_n reg int deltaV R_up^2 dr against the direct computation (%.0e) and Cardoso et al. (relative %.0e); B_0 = i/(2 omega reg int R_up^2 dx) = %s"
   % (dmax, dmax_int, cfmt(Bg, 5)))

# first overtone (both integrals need the finite part at the horizon for every j)
w221 = eqg.qnm(0.6934 - 0.5478j)
assert abs(w221 - (0.69342199 - 0.54782975j)) < 5e-8
B1, sh1 = shifts(eqg, w221, js=(2, 3, 4))
d1 = max(abs(sh1[j][0] - sh1[j][1]) / abs(sh1[j][1]) for j in (2, 3, 4))
print("     n = 1: r_H omega = %s, B_1 = %s; r_H e_j = %s" % (cfmt(w221, 6), cfmt(B1, 5), ", ".join("%s (j = %d)" % (cfmt(sh1[j][0], 5), j) for j in (2, 3, 4))))
assert d1 < 1e-6
# scalar field
eqs = spt.regge_wheeler(2, 0)
ws0 = eqs.qnm(0.9673 - 0.1935j)
assert abs(ws0 - 2 * (0.4836439 - 0.0967588j)) < 1e-6
Bs, shs = shifts(eqs, ws0)
ds_int = max(abs(shs[j][0] - REF_SC[j]) / abs(REF_SC[j]) for j in JS)
ds_fd = max(abs(shs[j][0] - shs[j][1]) for j in JS)
assert ds_int < 5e-5 and ds_fd < 2e-8


with open(os.path.join(GEN, 'rin_shift_table.tex'), 'w') as fo:
    for j in JS:
        fo.write("$%d$ & %s & %s \\\\\n" % (j, texc(sh[j][0], 6), texc(shs[j][0], 6)))
    fo.write("\\hline%\n")
ok("D2  first overtone (relative difference %.0e between the two computations); scalar field l = 2: coefficients d_j of Cardoso et al. reproduced (relative %.0e); table gen/rin_shift_table.tex" % (d1, ds_int))

# D3: Property "shift of a quasinormal frequency" on the Kerr black hole, with delta Pi = 1/(r - r_-) = (r - r_+)/Delta
# (rational, bounded at infinity, pole at r_- < r_+).  The radial equation keeps polynomial coefficients: Delta Pi -> Delta Pi + eps (r - r_+).
import kerr_qnm as kq
import kerr_excitation as ke

mp.mp.dps = 30
J = mp.mpc(0, 1)


def make_pert(eps_):
    class RadialPert(kq.RadialC):
        def polys(self, r0):
            p2, p1, p0 = kq.RadialC.polys(self, r0)
            p0 = list(p0) + [0] * (2 - len(p0))
            p0[0] = p0[0] + eps_ * (r0 - self.rp)
            p0[1] = p0[1] + eps_
            return p2, p1, p0
    return RadialPert


class ModePert(ke.Mode):
    def dPi(self, r_):                                   # (N, Q) with delta Pi = N/Delta + Q
        return r_ - self.eq.rp, mp.mpc(0)


def kerr_shift(sK, lK, mK, nK, aK, w0K):
    aK = mp.mpf(aK)
    wK, AK = kq.leaver_qnm(sK, lK, mK, aK, w0K, n=nK)
    wK, AK = kq.qnm(sK, lK, mK, aK, wK)
    md = ke.Mode(sK, lK, mK, aK, wK, AK)
    mdp = ModePert(sK, lK, mK, aK, wK, AK)
    I_eps = mdp.horizon_part(0) + mdp.middle_part(0) + mdp.outer_part(0)   # reg int Delta^s deltaPi R_in R_up dr (finite part at r_+)
    dW = md.dW_cauchy()                                                    # d W_j/d omega by Cauchy's formula
    pred = -I_eps / dW                                                     # implicit function theorem
    predB = J * md.B(dW) * I_eps / md.Bref                                 # i B_n reg int Delta^s deltaPi R_up^2 dr
    predN = -I_eps / md.dW_norm()                                          # - reg int Delta^s deltaPi R_up^2 dr / <<psi_n, psi_n>>, the norm
                                                                           # <<psi_n, psi_n>> = (regularized integral dW_norm)/B^ref

    def wr(w_, eps_):
        A_ = kq.angular_eig(sK, lK, mK, aK * w_, guess=AK)
        lam_ = A_ - 2 * aK * mK * w_ + aK**2 * w_**2
        return make_pert(eps_)(sK, 1, aK, w_, mK, lam_).wronskian()
    de = mp.mpf('1e-4')
    wp_ = mp.findroot(lambda w_: wr(w_, de), (wK, wK * (1 + mp.mpf('1e-6'))), solver='secant', tol=mp.mpf(10)**(-20))
    wm_ = mp.findroot(lambda w_: wr(w_, -de), (wK, wK * (1 + mp.mpf('1e-6'))), solver='secant', tol=mp.mpf(10)**(-20))
    fd = (wp_ - wm_) / (2 * de)
    reb = mp.re(-sK - 1 - 2 * J * md.eq.q) + 1                             # the integrand is z^(beta_H + 1) x analytic at the horizon
    return wK, pred, predB, predN, fd, reb


resK = []
for (sK, lK, mK, nK, aK, w0K) in ((-2, 2, 2, 0, '0.7', 0.5326 - 0.0808j), (0, 1, 1, 1, '0.7', 0.36398 - 0.27111j)):
    wK, pred, predB, predN, fdK, reb = kerr_shift(sK, lK, mK, nK, aK, w0K)
    print("     Kerr a = %s m, (s, l, m, n) = (%d, %d, %d, %d), m omega = %s, Re(beta_H) + 1 = %.2f: d omega/d epsilon = %s (formula), %s (direct)"
          % (aK, sK, lK, mK, nK, cfmt(complex(wK), 6), float(reb), cfmt(complex(pred), 8), cfmt(complex(fdK), 8)))
    assert abs(pred - fdK) < 5e-7 * abs(fdK) and abs(pred - predB) < 1e-12 * abs(pred) and abs(predN - pred) < 1e-5 * abs(pred), (pred, predB, predN, fdK)
    resK.append((pred, abs(pred - fdK) / abs(fdK), reb))
assert resK[0][2] > 0 and resK[1][2] < -1                                  # the second case requires the finite part
mp.mp.dps = 15
ok("D3  Kerr, a = 0.7 m, deltaPi = 1/(r - r_-): d omega/d epsilon = %s for (s,l,m,n) = (-2,2,2,0) and %s for (0,1,1,1) [finite part needed]; relative differences %.0e, %.0e with the direct computation"
   % (cfmt(complex(resK[0][0]), 6), cfmt(complex(resK[1][0]), 6), float(resK[0][1]), float(resK[1][1])))

# =====================================================================================================================
print("E. reflecting surface: transfer function, echoes, modes of the cavity")
# ---------------------------------------------------------------------------------------------------------------------
MB, RH = 1.0, 2.0
X0, XOBS, XH = -40.0, 20.0, -30.0
eqE = spt.regge_wheeler(2, 2, rH=RH)


def r_of_x(x):
    x = np.asarray(x, dtype=float)
    W = np.real(lambertw(np.exp(x / (2 * MB) - 1)))
    return 2 * MB * (1 + W), W / (1 + W)


def x_of_r(r_):
    return r_ + 2 * MB * np.log(r_ / (2 * MB) - 1)


R_OBS = float(r_of_x(XOBS)[0])
RM = 3.0
XM = x_of_r(RM)


def wr_x(a, da, b, db, r_):
    return (1 - RH / r_) * (a * db - da * b)


def barrier(w, L=None):
    """B_out, B_in (R_up ~ B_out e^{i w x} + B_in e^{-i w x} at the horizon) and R_up(x_obs), for complex w (Re w > 0)."""
    if L is None:
        L = max(60.0, 30.0 / abs(w))
    Ri, dRi = eqE.R_in(w, RM)                         # ~ e^{-i w x}
    Ro, dRo = eqE.R_in(-w, RM)                        # ~ e^{+i w x}
    Ru, dRu, _ = eqE.R_up(w, RM, L=L)
    Bout = wr_x(Ri, dRi, Ru, dRu, RM) / (2j * w)
    Bin = -wr_x(Ro, dRo, Ru, dRu, RM) / (2j * w)
    return Bout, Bin, (Ri, dRi, Ro, dRo, Ru, dRu)


# E1: exact solution with the Dirichlet condition at x0 against the transfer function
errK, errU = [], []
for w in (0.2, 0.37, 0.5, 0.8, 1.3):
    Bout, Bin, (Ri, dRi, Ro, dRo, Ru, dRu) = barrier(w)
    tb, rb = 1 / Bout, Bin / Bout
    errU.append(abs(abs(tb)**2 + abs(rb)**2 - 1))
    # R_in(x0), R_up(x0): for x0 = -40, V(x0) ~ e^{-21}: the asymptotic forms are exact to 1e-9
    Rin0, Rup0 = np.exp(-1j * w * X0), Bout * np.exp(1j * w * X0) + Bin * np.exp(-1j * w * X0)
    K_exact = -Rin0 / Rup0                                             # R_in + K R_up vanishes at x0
    K_formula = tb * (-1) * np.exp(-2j * w * X0) / (1 - rb * (-1) * np.exp(-2j * w * X0))
    errK.append(abs(K_exact - K_formula) / abs(K_exact))
    # independent: integrate the equation from the wall (psi = 0, psi' = 1) to r = 3 and compare with R_in + K R_up
    def rhs(x, y, w=w):
        r_, f_ = r_of_x(x)
        V = f_ * (6.0 / r_**2 - 6.0 * MB / r_**3)
        return [y[1], (V - w * w) * y[0]]
    sol = solve_ivp(rhs, [X0, XM], [0.0 + 0j, 1.0 + 0j], method='DOP853', rtol=1e-11, atol=1e-13)
    psi, dpsi = sol.y[0, -1], sol.y[1, -1]
    fm = 1 - RH / RM
    comb_, dcomb_ = Ri + K_formula * Ru, fm * (dRi + K_formula * dRu)
    errK.append(abs(psi * dcomb_ - dpsi * comb_) / (abs(psi * dcomb_) + abs(dpsi * comb_)))
assert max(errK) < 1e-7 and max(errU) < 1e-9, (errK, errU)
ok("E1  transfer function K = t_b r_s e^{-2 i w x0}/(1 - r_b r_s e^{-2 i w x0}) for the Dirichlet condition: exact solution reproduced (%.0e); |t_b|^2 + |r_b|^2 = 1 (%.0e)" % (max(errK), max(errU)))


# E2: time evolution with and without the reflecting surface
def evolve(T, h, x_left, wall, x_c=10.0, width=1.5, x_rec=(XOBS, XH)):
    """Scheme of Gundlach, Price & Pullin (as in qnm_time.py): psi(0) = 0, psi_t(0) = Gaussian; Dirichlet condition at x_left."""
    j_right = int(round((T + 2.0) / h))
    n_left = int(round((XOBS - x_left) / h))
    x = XOBS + np.arange(-n_left, j_right + 1) * h
    r_, f_ = r_of_x(x)
    V = f_ * (6.0 / r_**2 - 6.0 * MB / r_**3)
    psi1 = np.exp(-(x - x_c)**2 / (2 * width**2))
    old = np.zeros(len(x))
    cur = h * psi1 + h**3 / 6 * (np.gradient(np.gradient(psi1, h), h) - V * psi1)
    cur[0] = 0.0
    jr = [int(round((xr - x[0]) / h)) for xr in x_rec]
    n_t = int(round(T / h))
    out = np.zeros((len(x_rec), n_t + 1))
    out[:, 1] = cur[jr]
    cV = 1 - 0.5 * h * h * V[1:-1]
    for n in range(2, n_t + 1):
        new = np.empty_like(cur)
        new[1:-1] = (cur[2:] + cur[:-2]) * cV - old[1:-1]
        new[0] = new[-1] = 0.0
        old, cur = cur, new
        out[:, n] = cur[jr]
    return np.arange(n_t + 1) * h, out


TEV = 420.0
res = {}
for h in (0.1, 0.05):
    ts, bh = evolve(TEV, h, XOBS - (TEV + 2.0) - 62.0, wall=False)
    _, ec = evolve(TEV, h, X0, wall=True, x_rec=(XOBS,))
    res[h] = (ts, bh[0], bh[1], ec[0])
ts, pBH, hBH, pE = res[0.05]
dif = pE - pBH
i_first = np.argmax(np.abs(dif) > 1e-6 * np.abs(dif).max())
t_first = ts[i_first]
# causality: pulse centred at x = 10 (width 1.5), wall at -40, observer at 20: first reflected signal after ~ (10 + 40) + (40 + 20) = 110 minus a few widths
assert 95 < t_first < 110, t_first
peaks = []
for (a, b) in ((100, 190), (190, 280), (280, 370)):
    s_ = (ts >= a) & (ts < b)
    peaks.append((ts[s_][np.argmax(np.abs(dif[s_]))], np.abs(dif[s_]).max()))
print("     ECO - BH: first difference at t = %.1f m; largest |difference| in three successive windows: %s; max |psi_BH| = %.3f"
      % (t_first, ", ".join("%.4f at t = %.1f m" % (v, t_) for t_, v in peaks), np.abs(pBH).max()))

# frequency-domain prediction of the successive echoes from the signal that falls into the black hole
WMIN, WMAX, NW = 0.06, 3.0, 150
wg = WMIN + (WMAX - WMIN) * np.linspace(0, 1, NW)**1.6           # denser at low frequency
tbg, rbg, rog = np.zeros(NW, complex), np.zeros(NW, complex), np.zeros(NW, complex)
for i, w in enumerate(wg):
    Bout, Bin, _ = barrier(w)
    tbg[i], rbg[i] = 1 / Bout, Bin / Bout
    rog[i] = eqE.R_up(w, R_OBS, L=max(60.0, 30.0 / w))[0] * np.exp(-1j * w * XOBS)
spl = [CubicSpline(wg, v) for v in (tbg, rbg, rog)]
# interpolation error at intermediate frequencies
ie = 0.0
for w in (0.0913, 0.333, 1.111, 2.345):
    Bout, Bin, _ = barrier(w)
    ie = max(ie, abs(spl[0](w) - 1 / Bout), abs(spl[1](w) - Bin / Bout))
assert ie < 3e-5, ie
print("     |t_b|^2 = %.1e at omega = %.2f/m (lower cut of the frequency integral); interpolation error %.0e" % (abs(tbg[0])**2, WMIN, ie))


def echo_terms(ts, hBH, nterms=4, rs_=-1.0):
    dt = ts[1] - ts[0]
    N = len(ts)
    Np = 2 * N
    hp = np.zeros(Np)
    hp[:N] = hBH
    Hk = dt * np.conj(np.fft.rfft(hp))                 # int h(t) e^{+i w t} dt
    wk = 2 * np.pi * np.fft.rfftfreq(Np, dt)
    sel = (wk >= WMIN) & (wk <= WMAX)
    tb, rb, ro = [np.where(sel, s_(np.clip(wk, WMIN, WMAX)), 0.0) for s_ in spl]
    terms = []
    for n in range(nterms):
        E = tb * rs_**(n + 1) * rb**n * np.exp(-2j * (n + 1) * wk * X0) * np.exp(1j * wk * XH) * Hk * ro * np.exp(1j * wk * XOBS)
        terms.append(np.fft.irfft(np.conj(E) / dt, Np)[:N])
    return terms


resid = {}
for h in (0.1, 0.05):
    ts_, pBH_, hBH_, pE_ = res[h]
    terms = echo_terms(ts_, hBH_)
    d_ = pE_ - pBH_
    rr = []
    for nmax, (a, b) in ((1, (100, 150)), (2, (100, 190)), (3, (190, 280)), (4, (280, 370))):
        s_ = (ts_ >= a) & (ts_ < b)
        rr.append(np.abs(d_[s_] - sum(terms[:nmax])[s_]).max() / np.abs(d_[s_]).max())
    resid[h] = rr
    if h == 0.05:
        terms05 = terms
print("     relative residual (ECO - BH - sum of the echo terms), h = 0.1: %s; h = 0.05: %s  [1 term on 100-150, 2 on 100-190, 3 on 190-280, 4 on 280-370]"
      % (" ".join("%.1e" % v for v in resid[0.1]), " ".join("%.1e" % v for v in resid[0.05])))
assert resid[0.05][1] < 2e-3 and resid[0.05][2] < 2e-3 and resid[0.05][3] < 2e-3
# the first term alone is not enough after t ~ 150: the echoes overlap
s_ = (ts >= 100) & (ts < 190)
r1 = np.abs(dif[s_] - terms05[0][s_]).max() / np.abs(dif[s_]).max()
ok("E2  echoes: ECO - BH = sum of the terms of the geometric series within %.0e (h = 0.05 m; %.0e for h = 0.1 m); first term alone on 100 < t/m < 190: %.0e"
   % (max(resid[0.05][1:]), max(resid[0.1][1:]), r1))

# E3: quasinormal modes of the cavity (Dirichlet condition at x0)


def g_wall(w):
    Bout, Bin, _ = barrier(w)
    return Bout * np.exp(1j * w * X0) + Bin * np.exp(-1j * w * X0), Bout, Bin


def secant(fun, w0, tol=1e-12, itmax=40):
    wa, wb = w0, w0 * (1 + 1e-4) + 1e-6j
    Fa, Fb = fun(wa), fun(wb)
    for _ in range(itmax):
        wc = wb - Fb * (wb - wa) / (Fb - Fa)
        if abs(wc - wb) < tol * abs(wc):
            return wc
        wa, Fa = wb, Fb
        wb, Fb = wc, fun(wc)
    raise RuntimeError("no convergence")


def g_shoot(w):
    """Wronskian at r = 3 of the solution that vanishes at x0 with R_up (independent of the asymptotic forms at the wall)."""
    def rhs(x, y):
        r_, f_ = r_of_x(x)
        V = f_ * (6.0 / r_**2 - 6.0 * MB / r_**3)
        return [y[1], (V - w * w) * y[0]]
    sol = solve_ivp(rhs, [X0, XM], [0.0 + 0j, 1.0 + 0j], method='DOP853', rtol=1e-11, atol=1e-13)
    Ru, dRu, _ = eqE.R_up(w, RM, L=max(60.0, 30.0 / abs(w)))
    return sol.y[0, -1] * (1 - RH / RM) * dRu - sol.y[1, -1] * Ru


# initial guesses: minima of |g| on the real axis
wscan = np.linspace(0.08, 0.80, 361)
gs = np.array([abs(g_wall(w)[0]) / abs(g_wall(w)[1]) for w in wscan])
guesses = [wscan[i] for i in range(1, len(wscan) - 1) if gs[i] < gs[i - 1] and gs[i] < gs[i + 1]]
modes = []
for wg_ in guesses:
    try:
        wm = secant(lambda w: g_wall(w)[0], wg_ - 1e-4j)
    except RuntimeError:
        continue
    if wm.real > 0 and wm.imag < 0 and all(abs(wm - m_) > 1e-6 for m_ in modes):
        modes.append(wm)
modes = sorted(modes, key=lambda w: w.real)
assert len(modes) >= 8, len(modes)
# independent shooting for three of them
esh, eshi = [], []
for wm in (modes[0], modes[3], modes[-1]):
    ws_ = secant(g_shoot, wm * (1 + 1e-5))
    esh.append(abs(ws_ - wm) / abs(wm))
    if -wm.imag > 1e-6:
        eshi.append(abs(ws_.imag - wm.imag) / abs(wm.imag))
assert max(esh) < 1e-9 and max(eshi) < 1e-5, (esh, eshi)
# bounce formula: omega_I ~ ln|r_b| / (2 |x0| + phi'), phi = arg(-r_b)
lines = []
ratios = []
for k_, wm in enumerate(modes):
    wR = wm.real
    dw_ = 1e-4

    def rbf(w):
        Bout, Bin, _ = barrier(w)
        return Bin / Bout
    r0_, rp_, rm_ = rbf(wR), rbf(wR + dw_), rbf(wR - dw_)
    dphi = np.imag((rp_ - rm_) / (2 * dw_) / r0_)                    # d arg(r_b)/d omega
    wi_simple = np.log(abs(r0_)) / (2 * abs(X0))
    wi_corr = np.log(abs(r0_)) / (2 * abs(X0) + dphi)
    ratios.append((wm.imag / wi_simple, wm.imag / wi_corr))
    T_ = 1 - abs(r0_)**2
    lines.append("$%d$ & $%.5f$ & %s & %s & $%.3f$ & $%.4f$ \\\\" % (k_ + 1, wm.real, sci(-wm.imag, 2), sci(T_, 1) if T_ < 0.0995 else "$%.3f$" % T_,
                                                                         wm.imag / wi_simple, wm.imag / wi_corr))
with open(os.path.join(GEN, 'rin_echo_table.tex'), 'w') as fo:
    fo.write("\n".join(lines) + "\n\\hline%\n")
sp_ = np.diff([w.real for w in modes])
print("     modes of the cavity (x0 = -40 m): " + "; ".join("%.5f%+.2ei" % (w.real, w.imag) for w in modes))
print("     spacing of Re(omega): %.4f to %.4f (pi/|x0| = %.4f); Im(omega)/bounce formula: %s; with the delay of the barrier: %s"
      % (sp_.min(), sp_.max(), np.pi / abs(X0), " ".join("%.3f" % r_[0] for r_ in ratios), " ".join("%.4f" % r_[1] for r_ in ratios)))
weak = [r_[1] for r_, w in zip(ratios, modes) if -w.imag < 2e-3]
assert max(abs(np.array(weak) - 1)) < 2e-3, weak
ok("E3  %d modes of the cavity with %.2f < Re(omega) m < %.2f; shooting from the wall agrees (relative %.0e); corrected bounce formula within %.0e for the modes with |Im omega| m < 2e-3"
   % (len(modes), modes[0].real, modes[-1].real, max(esh), max(abs(np.array(weak) - 1))))

# E4: figures
st = int(round(0.5 / (ts[1] - ts[0])))
with open(os.path.join(GEN, 'rin_echo_figA.tex'), 'w') as fo:
    for col, y in (("black", pBH), ("red", pE)):
        pts = []
        for i in range(int(round(20 / (ts[1] - ts[0]))), len(ts), 2 * st):
            v = np.max(np.abs(y[i:i + 2 * st]))                         # envelope over 1 m
            pts.append("(%.1f,%.3f)" % (ts[i], max(np.log10(max(v, 1e-30)), -9.0)))
        fo.write("\\draw[%s%s] %s;\n" % (col, ", thick" if col == "black" else "", " -- ".join(pts)))
with open(os.path.join(GEN, 'rin_echo_figB.tex'), 'w') as fo:
    sel = (ts >= 95) & (ts <= 345)
    idx = np.where(sel)[0][::st]
    fo.write("\\draw[gray!60, line width=1.6pt] %s;\n" % " -- ".join("(%.1f,%.4f)" % (ts[i], dif[i]) for i in idx))
    tot = sum(terms05)
    fo.write("\\draw[red, thin] %s;\n" % " -- ".join("(%.1f,%.4f)" % (ts[i], tot[i]) for i in idx))
    for n, col in ((0, "blue"),):
        fo.write("\\draw[%s, thin, dashed] %s;\n" % (col, " -- ".join("(%.1f,%.4f)" % (ts[i], terms05[n][i]) for i in idx)))
ok("E4  figure files gen/rin_echo_figA.tex, gen/rin_echo_figB.tex")

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NOK[0], time.time() - T0))
