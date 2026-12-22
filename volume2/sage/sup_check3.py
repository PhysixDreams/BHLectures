#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Amplification factors at low frequency": checks and data.

 A. symbolic checks (SymPy): radial equation in the variable x; solution of the near equation; solution of the far
    equation (integral representation), its behaviour at small and large r; algebra leading to Starobinsky's formula;
 B. numerical checks (mpmath): |B_s^inc| and Z_s (s = 0, 2) against the low-frequency formulas when m omega -> 0;
 C. slow rotation: maximum of Z for the scalar field; data for the table (file Notes2/gen/sup_low_table.tex).

Run:  python3 sup_check3.py        (about 1.5 min)
"""
import os
import time
import random
import sympy as sp
import mpmath as mp
from teu_radial import Radial, lambda_true, in_amplitudes

T0 = time.time()
mp.mp.dps = 60
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
random.seed(8)

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
x, q, om, rp, a, mz, lam = sp.symbols('x q omega r_p a m_z lambda')
I = sp.I

# A1. radial Teukolsky equation in the variable x = (r - r_+)/(r_+ - r_-)
rm = a**2 / rp
mm = (rp + rm) / 2
L = rp - rm
r = sp.Symbol('r')
for s in (0, 1, 2, -2):
    f = sp.Function('f')
    Delta = (r - rp) * (r - rm)
    K = (r**2 + a**2) * om - a * mz
    Rr = f((r - rp) / L)
    lhs = Delta * sp.diff(Rr, r, 2) + (s + 1) * sp.diff(Delta, r) * sp.diff(Rr, r) \
        + ((K**2 - 2 * I * s * (r - mm) * K) / Delta + 4 * I * s * om * r - lam) * Rr
    lhs = lhs.doit().subs(r, rp + L * x)
    qq = (2 * mm * rp * om - a * mz) / L
    eps = om * L
    sig = 2 * rp / L
    Kc = qq + eps * x * (x + sig)
    F0, F1, F2 = sp.symbols('F0 F1 F2')
    rhs = x * (x + 1) * F2 + (s + 1) * (2 * x + 1) * F1 \
        + ((Kc**2 - I * s * (2 * x + 1) * Kc) / (x * (x + 1)) + 4 * I * s * eps * (x + sig / 2) - lam) * F0
    lhs = lhs.subs({sp.Derivative(f(x), (x, 2)): F2, sp.Derivative(f(x), x): F1, f(x): F0})
    # the derivatives appear as Subs objects: replace them
    lhs = lhs.replace(lambda e: isinstance(e, sp.Subs), lambda e: F2 if e.expr.is_Derivative and e.expr.derivative_count == 2 else F1)
    d = sp.cancel(sp.together(lhs - rhs))
    assert d == 0, (s, d)
print("   A1. radial equation in the variable x (s = 0, 1, 2, -2): OK")


def poch(c, n):
    return sp.prod([c + j for j in range(n)])


# A2. solution of the near equation
for s in (0, 1, 2, -1, -2):
    for l_ in range(abs(s), abs(s) + 4):
        n, b, c = l_ + s, l_ - s + 1, 1 - s - 2 * I * q
        P = sum(poch(-n, j) * poch(b, j) / (poch(c, j) * sp.factorial(j)) * (-x)**j for j in range(n + 1))
        Lg = (-s - I * q) / x + (-s + I * q) / (1 + x)            # logarithmic derivative of the prefactor
        lam0 = (l_ - s) * (l_ + s + 1)
        P1, P2 = sp.diff(P, x), sp.diff(P, x, 2)
        res = x * (x + 1) * (P2 + 2 * Lg * P1 + (sp.diff(Lg, x) + Lg**2) * P) + (s + 1) * (2 * x + 1) * (P1 + Lg * P) \
            + ((q**2 - I * s * q * (2 * x + 1)) / (x * (x + 1)) - lam0) * P
        assert sp.cancel(sp.together(res)) == 0, (s, l_)
        # leading coefficient: n_frak = (2l)!/((l-s)! (1-s-2iq)_(l+s))
        lead = sp.Poly(sp.cancel(P * poch(c, n)), x).LC() / poch(c, n)
        assert sp.cancel(lead - sp.factorial(2 * l_) / (sp.factorial(l_ - s) * poch(c, n))) == 0
print("   A2. near solution x^(-s-iq) (1+x)^(-s+iq) F(-l-s, l-s+1; 1-s-2iq; -x) and its growth: OK")

# A3. far solution r^(l-s) int_{-1}^{1} e^{i omega r tau} (1+tau)^(l-s) (1-tau)^(l+s) dtau   (y = omega r)
y, tau = sp.symbols('y tau', positive=True)
for s in (0, 1, 2, -2):
    for l_ in range(abs(s), abs(s) + 3):
        w = (1 + tau)**(l_ - s) * (1 - tau)**(l_ + s)
        # exact evaluation by repeated integrations by parts
        Iy = sum((-1)**n_ * (I * y)**(-n_ - 1) * (sp.exp(I * y) * sp.diff(w, tau, n_).subs(tau, 1)
                                                 - sp.exp(-I * y) * sp.diff(w, tau, n_).subs(tau, -1)) for n_ in range(2 * l_ + 1))
        R = y**(l_ - s) * Iy
        res = y**2 * sp.diff(R, y, 2) + 2 * (s + 1) * y * sp.diff(R, y) + (y**2 + 2 * I * s * y - (l_ - s) * (l_ + s + 1)) * R
        E = sp.Symbol('E')
        res = sp.expand(res).subs(sp.exp(-I * y), 1 / E).subs(sp.exp(I * y), E)
        assert sp.cancel(sp.together(res)) == 0, (s, l_)
        # comparison with a numerical quadrature
        for yv in (mp.mpf('0.37'), mp.mpf('2.9'), mp.mpf('11.3')):
            num = mp.quad(lambda t: mp.e**(1j * yv * t) * (1 + t)**(l_ - s) * (1 - t)**(l_ + s), mp.linspace(-1, 1, 9))
            ex = sp.N(Iy.subs(y, sp.Float(str(yv), 60)), 50)
            assert abs(num - mp.mpc(str(sp.re(ex)), str(sp.im(ex)))) < mp.mpf(10)**(-25 if yv > 1 else -15), (s, l_, yv)   # cancellations at small y
        # value at y = 0 and leading terms at infinity
        b_frak = sp.integrate(sp.expand(w), (tau, -1, 1))
        assert b_frak == sp.Rational(2**(2 * l_ + 1)) * sp.factorial(l_ - s) * sp.factorial(l_ + s) / sp.factorial(2 * l_ + 1)
        c_in = sp.limit(sp.expand(R * y * sp.exp(I * y)).subs(sp.exp(2 * I * y), 0), y, sp.oo)      # coefficient of e^{-iy}/y
        assert sp.simplify(sp.Abs(c_in) - sp.factorial(l_ - s) * 2**(l_ + s)) == 0, (s, l_, c_in)
        c_out = sp.limit(sp.expand(R * y**(2 * s + 1) * sp.exp(-I * y)).subs(sp.exp(-2 * I * y), 0), y, sp.oo)
        assert sp.simplify(sp.Abs(c_out) - sp.factorial(l_ + s) * 2**(l_ - s)) == 0, (s, l_, c_out)
print("   A3. far solution: equation, closed form, value at 0, incoming and outgoing coefficients: OK")


def dfact(n):
    return sp.prod(range(n, 0, -2)) if n > 0 else 1


def beta_sl(s, l_):
    return (sp.factorial(l_ - s) * sp.factorial(l_ + s) / (sp.factorial(2 * l_) * dfact(2 * l_ + 1)))**2


# A4. algebra: Z_s from |B_s^inc|, s = 0 and 2
qr, Ls, w_ = sp.symbols('q L omega', positive=True)         # sign of q irrelevant here (odd function): q > 0 for simplicity
for s in (0, 2):
    for l_ in range(s, s + 5):
        c = 1 - s - 2 * I * qr
        pc = poch(c, l_ + s)
        n2 = (sp.factorial(2 * l_) / sp.factorial(l_ - s))**2 / sp.expand(pc * sp.conjugate(pc))
        B2 = n2 * (sp.factorial(2 * l_ + 1) / (sp.factorial(l_ + s) * 2**(l_ + 1 - s)))**2 * Ls**(-2 * l_ - 2 * s) * w_**(-2 * l_ - 2 + 2 * s)
        if s == 0:
            Z = -qr * Ls / (w_ * B2)
        else:
            Z = -4 * w_**3 / (Ls**3 * qr * (1 + 4 * qr**2) * B2)
        Zs = -4 * qr * beta_sl(s, l_) * sp.prod([1 + 4 * qr**2 / j**2 for j in range(1, l_ + 1)]) * (w_ * Ls)**(2 * l_ + 1)
        assert sp.cancel(sp.together(Z - Zs)) == 0, (s, l_)
# the two forms of the prefactors of Z_0 and Z_2
m_, k_ = sp.symbols('m k', positive=True)
rp_, rm_ = sp.symbols('r_p r_m', positive=True)
kap = (rp_ - rm_) / (4 * m_ * rp_)
qk = k_ / (2 * kap)
assert sp.simplify(2 * m_ * rp_ * k_ - (rp_ - rm_) * qk) == 0
assert sp.simplify((2 * m_ * rp_)**3 * k_ * (k_**2 + kap**2) - (rp_ - rm_)**3 * qk * (1 + 4 * qk**2) / 4) == 0
# dependence on a of the formula at omega -> 0: (r_+ - r_-)^(2l) prod (1 + 4 q_0^2/j^2) = 4^l prod [m^2 + a^2 (m_az^2/j^2 - 1)]
a_, mzs = sp.symbols('a m_z', positive=True)
dd = 2 * sp.sqrt(m_**2 - a_**2)
q0 = -a_ * mzs / dd
for l_ in range(0, 5):
    lhs_ = dd**(2 * l_) * sp.prod([1 + 4 * q0**2 / j**2 for j in range(1, l_ + 1)])
    rhs_ = 4**l_ * sp.prod([m_**2 + a_**2 * (mzs**2 / j**2 - 1) for j in range(1, l_ + 1)])
    assert sp.simplify(lhs_ - rhs_) == 0
assert sp.simplify((-4 * q0 * beta_sl(0, 1) * (1 + 4 * q0**2) * (w_ * dd)**3).subs(mzs, 1) - sp.Rational(4, 9) * a_ * m_**2 * w_**3) == 0
print("   A4. Starobinsky's formula from |B_s^inc| (s = 0: l = 0..4; s = 2: l = 2..6); dependence on a: OK")
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical checks at low frequency (m = 1)")


def horizon(av):
    av = mp.mpf(av)
    d = mp.sqrt(1 - av**2)
    return av, 1 + d, 1 - d


def Z_star(s, l_, mzv, av, wv):
    av, rpv, rmv = horizon(av)
    wv = mp.mpf(wv)
    qv = (2 * rpv * wv - av * mzv) / (rpv - rmv)
    pr = mp.mpf(1)
    for j in range(1, l_ + 1):
        pr *= 1 + 4 * qv**2 / j**2
    return -4 * qv * mp.mpf(str(beta_sl(s, l_).evalf(50))) * pr * (wv * (rpv - rmv))**(2 * l_ + 1)


def B_low(s, l_, mzv, av, wv):
    """Low-frequency formula for |B_s^inc|."""
    av, rpv, rmv = horizon(av)
    wv = mp.mpf(wv)
    qv = (2 * rpv * wv - av * mzv) / (rpv - rmv)
    pc = mp.mpf(1)
    for j in range(l_ + s):
        pc *= (1 - s - 2j * qv + j)
    nf = mp.factorial(2 * l_) / (mp.factorial(l_ - s) * abs(pc))
    return nf * mp.factorial(2 * l_ + 1) / (mp.factorial(l_ + s) * 2**(l_ + 1 - s)) * (rpv - rmv)**(-l_ - s) * wv**(-l_ - 1 + s)


def exact(s, l_, mzv, av, wv):
    """Returns (|B_s^inc|, Z_s) from the numerical integration of the radial equation (s = 0 or 2)."""
    av, rpv, rmv = horizon(av)
    wv = mp.mpf(wv)
    lamv = lambda_true(s, l_, mzv, float(av), float(wv))
    eq = Radial(s, 1, av, wv, mzv, repr(lamv))
    Bi, _ = in_amplitudes(eq)
    kv = eq.k
    if s == 0:
        return abs(Bi), -(kv / wv) * 2 * rpv / abs(Bi)**2
    kapv = (rpv - rmv) / (4 * rpv)
    return abs(Bi), -wv**3 / ((2 * rpv)**3 * kv * (kv**2 + kapv**2) * abs(Bi)**2)


FREQ = ('0.1', '0.03', '0.01', '0.003', '0.001')
MODES = ((0, 1, 1, '0.9'), (0, 0, 0, '0'), (0, 0, 0, '0.5'), (0, 1, 1, '0'), (0, 2, 1, '0.7'), (0, 1, -1, '0.99'),
         (2, 2, 2, '0.9'), (2, 2, 0, '0'), (2, 2, 0, '0.9'), (2, 3, -1, '0.6'), (2, 2, 2, '0.5'))
ratios = {}
for md in MODES:
    s, l_, mzv, av = md
    errs = []
    for wv in FREQ:
        Bex, Zex = exact(s, l_, mzv, av, wv)
        rB = Bex / B_low(s, l_, mzv, av, wv)
        rZ = Zex / Z_star(s, l_, mzv, av, wv)
        assert abs(rZ * rB**2 - 1) < mp.mpf(10)**(-20)        # the two comparisons are equivalent (algebra of A4)
        ratios[(md, wv)] = rZ
        errs.append(abs(rZ - 1))
    # convergence: the relative error decreases with omega and is O(m omega) (bounded by 15 m omega for m omega <= 0.01)
    assert all(errs[i + 1] < errs[i] for i in range(len(errs) - 1)), (md, errs)
    assert all(errs[i] < 15 * mp.mpf(FREQ[i]) for i in range(2, len(FREQ))), (md, errs)
    print("   s = %d, l = %d, m_az = %2d, a/m = %-4s:  Z/Z_low - 1 = " % md + ", ".join(mp.nstr(ratios[(md, wv)] - 1, 3) for wv in FREQ)
          + "   [error/(m omega) at 0.001: %s]" % mp.nstr((ratios[(md, FREQ[-1])] - 1) / mp.mpf(FREQ[-1]), 3))
# scalar field, l = 0, Schwarzschild: -Z ~ 16 m^2 omega^2 (cross-section = area of the horizon)
assert abs(Z_star(0, 0, 0, '0', '0.001') + 16 * mp.mpf('0.001')**2) < mp.mpf(10)**(-40)
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("C. slow rotation, scalar field l = m_az = 1: maximum of Z")
GOLD = (mp.sqrt(5) - 1) / 2
for av in ('0.1', '0.2'):
    am, rpv, rmv = horizon(av)
    OmH = am / (2 * rpv)

    def Zx(xv):
        return exact(0, 1, 1, av, xv * OmH)[1]
    lo, hi = mp.mpf('0.6'), mp.mpf('0.9')
    x1, x2 = hi - GOLD * (hi - lo), lo + GOLD * (hi - lo)
    z1, z2 = Zx(x1), Zx(x2)
    while hi - lo > mp.mpf('2e-4'):
        if z1 < z2:
            lo, x1, z1 = x1, x2, z2
            x2 = lo + GOLD * (hi - lo)
            z2 = Zx(x2)
        else:
            hi, x2, z2 = x2, x1, z1
            x1 = hi - GOLD * (hi - lo)
            z1 = Zx(x1)
    xm = (lo + hi) / 2
    zm = Zx(xm)
    zest = mp.mpf(3) / 16 * OmH**4
    print("   a/m = %s: max Z = %s at omega = %s Omega_H;  (3/16)(m Omega_H)^4 = %s, ratio = %s" % (av, mp.nstr(zm, 5), mp.nstr(xm, 4), mp.nstr(zest, 5), mp.nstr(zm / zest, 4)))
    assert abs(xm - mp.mpf('0.75')) < mp.mpf('0.03') and abs(zm / zest - 1) < 6 * OmH * 3     # corrections O(m Omega_H)

# table
TAB = ((0, 0, 0, '0'), (0, 1, 1, '0.9'), (2, 2, 0, '0'), (2, 2, 2, '0.9'))
with open(os.path.join(GEN, 'sup_low_table.tex'), 'w') as fh:
    for md in TAB:
        s, l_, mzv, av = md
        fh.write("$%d$ & $%d$ & $%d$ & $%s$ & " % (s, l_, mzv, av)
                 + " & ".join("$%s$" % mp.nstr(ratios[(md, wv)], 4, strip_zeros=False) for wv in FREQ) + " \\\\\n")
    fh.write("\\hline\n")
print("   file written")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
