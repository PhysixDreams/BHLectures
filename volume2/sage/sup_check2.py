#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Superradiant scattering of the scalar field": checks and data.

 A. amplification factor Z = |B_ref/B_inc|^2 - 1 of the scalar field: relation with the transmission factor, sign, symmetry
    (omega, m_az) -> (-omega, -m_az), behaviour at the threshold frequency;
 B. Parseval-type formula used for the wave packets;
 C. data for the figure and the table (files Notes2/gen/sup_Z_scalar*.tex).

Run:  python3 sup_check2.py        (about 3 min)
"""
import os
import time
import numpy as np
import mpmath as mp
from teu_radial import Radial, lambda_true, in_amplitudes

T0 = time.time()
mp.mp.dps = 60
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')


def scalar_Z(av, l_, mz, wv):
    """Returns (Z, B_inc, B_ref, k, r_+) for the scalar field (m = 1), with the true separation constant."""
    lam = lambda_true(0, l_, mz, float(av), float(wv))
    eq = Radial(0, 1, av, wv, mz, repr(lam))
    Bi, Br = in_amplitudes(eq)
    return abs(Br / Bi)**2 - 1, Bi, Br, eq.k, eq.rp


print("A. amplification factor of the scalar field")
worst = mp.mpf(0)
for (av, l_, mz, x_) in (('0.9', 1, 1, '0.5'), ('0.9', 1, 1, '1.4'), ('0.99', 2, 2, '0.8'), ('0.7', 2, 1, '0.6'), ('0.5', 1, -1, '0.9'), ('0.99', 1, 0, '0.3'), ('0.8', 3, 2, '0.7')):
    am = mp.mpf(av)
    OmH = am / (2 * (1 + mp.sqrt(1 - am**2)))
    wv = mp.mpf(x_) * (abs(mz) * OmH if mz != 0 else mp.mpf('0.5'))
    Z, Bi, Br, k_, rp = scalar_Z(am, l_, mz, wv)
    # conservation relation and expression of Z
    e1 = abs(abs(Bi)**2 - abs(Br)**2 - 2 * rp * k_ / wv) / abs(Bi)**2
    e2 = abs(Z + (k_ / wv) * 2 * rp / abs(Bi)**2)
    assert Z > -1 and (Z > 0) == (wv * k_ < 0)
    # symmetry (omega, m_az) -> (-omega, -m_az): amplitudes are complex conjugated
    Z2, Bi2, Br2, k2, _ = scalar_Z(am, l_, -mz, -wv)
    e3 = max(abs(Bi2 - mp.conj(Bi)) / abs(Bi), abs(Br2 - mp.conj(Br)) / abs(Br), abs(Z2 - Z))
    worst = max(worst, e1, e2, e3)
    assert max(e1, e2) < mp.mpf(10)**(-25) and e3 < mp.mpf(10)**(-9)       # consistency check (same eigenvalue routine for both cases)
    print("   a/m = %s, l = %d, m_az = %2d, omega/(|m_az| Omega_H) = %s:  Z = %s" % (av, l_, mz, x_, mp.nstr(Z, 10)))
# threshold: Z vanishes linearly, Z ~ -(k/omega) 2 m r_+ / |B_inc(threshold)|^2
for (av, l_, mz) in (('0.9', 1, 1), ('0.99', 2, 2)):
    am = mp.mpf(av)
    rp = 1 + mp.sqrt(1 - am**2)
    wth = mz * am / (2 * rp)
    lam = lambda_true(0, l_, mz, float(am), float(wth))
    eq = Radial(0, 1, am, wth, mz, repr(lam))
    # threshold solution: Frobenius solution of exponent 0, normalized to 1 at r_+
    x0 = eq.eps / 4
    R, dR = eq.frobenius(0, x0)
    r0 = eq.rp + x0
    rmax = 90 / abs(eq.w)
    while r0 < rmax:
        r1 = min(rmax, r0 + (r0 - eq.rp) / 2)
        R, dR = eq.taylor_step(r0, R, dR, r1)
        r0 = r1
    (Ro, dRo), (Ri, dRi) = eq.infinity_series(+1, rmax), eq.infinity_series(-1, rmax)
    Bth = (R * dRo - Ro * dR) / (Ri * dRo - Ro * dRi)
    slope = -2 * rp / (wth * abs(Bth)**2)                    # dZ/dk at k = 0
    for d in ('1e-6', '-1e-6'):
        wv = wth * (1 + mp.mpf(d))
        Z, Bi, Br, k_, _ = scalar_Z(am, l_, mz, wv)
        assert abs(Z / (slope * k_) - 1) < 2e-3 and abs(abs(Bi) / abs(Bth) - 1) < 2e-3
    print("   a/m = %s, l = m_az = %d: Z ~ %s k near the threshold (|B_inc| continuous): OK" % (av, mz, mp.nstr(slope, 8)))
print("   largest discrepancies: %s  (%d s)" % (mp.nstr(worst, 3), time.time() - T0))

print("B. Parseval-type formula:  int Re F Re G dt = pi Re int |a|^2 g conj(h) domega")
trapz = getattr(np, 'trapezoid', None) or np.trapz
om = np.linspace(0.2, 1.8, 401)
a_ = np.exp(-((om - 1.0) / 0.2)**2) * np.exp(0.7j * om)       # smooth amplitude, negligible at the ends
g_ = (1 + 0.3j * om) / (1 + om**2)
h_ = np.exp(1j * om**2) * (0.5 - 0.2j * om)
tt = np.linspace(-100, 100, 20001)
E = np.exp(-1j * np.outer(tt, om))
F = trapz(E * (a_ * g_), om, axis=1)
G = trapz(E * (a_ * h_), om, axis=1)
lhs = trapz(F.real * G.real, tt)
rhs = np.pi * trapz(np.abs(a_)**2 * g_ * np.conj(h_), om).real
assert abs(lhs - rhs) < 1e-6 * abs(rhs)
print("   OK (relative difference %.1e)" % abs(lhs / rhs - 1))

print("C. data for the figure and the table")
curves, rows = [], []
for av in ('0.9', '0.99', '0.999'):
    am = mp.mpf(av)
    OmH = am / (2 * (1 + mp.sqrt(1 - am**2)))
    for (l_, mz) in ((1, 1), (2, 2)):
        f = lambda x_: scalar_Z(am, l_, mz, mp.mpf(x_) * mz * OmH)[0]
        if (l_, mz) == (1, 1):
            xs = [0.04 * i for i in range(1, 21)] + [0.82 + 0.02 * i for i in range(0, 8)] + [0.97, 0.98, 0.985, 0.99, 0.995, 1.0 - 1e-9, 1.005, 1.01, 1.02, 1.04, 1.06, 1.08, 1.1]
            xs = sorted(xs)
            curves.append((av, [(x_, float(f(x_))) for x_ in xs]))
        # maximum of Z on (0, 1): golden-section search
        lo, hi = mp.mpf('0.5'), mp.mpf('0.9999')
        gr = (mp.sqrt(5) - 1) / 2
        c_, d_ = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc, fd = f(c_), f(d_)
        for _ in range(28):
            if fc > fd:
                hi, d_, fd = d_, c_, fc
                c_ = hi - gr * (hi - lo)
                fc = f(c_)
            else:
                lo, c_, fc = c_, d_, fd
                d_ = lo + gr * (hi - lo)
                fd = f(d_)
        xm = (lo + hi) / 2
        rows.append((av, l_, mz, float(xm), float(xm * mz * OmH), float(f(xm))))
        print("   a/m = %s, l = m_az = %d: max Z = %.4e at omega = %.4f m_az Omega_H  (%d s)" % (av, mz, rows[-1][5], rows[-1][3], time.time() - T0))
with open(os.path.join(GEN, 'sup_Z_scalar.tex'), 'w') as fh:
    for av, pts in curves:
        # plot 100 Z (per cent) clipped to [-0.45, 0.45]
        seg = " -- ".join("(%.4f,%.5f)" % (x_, max(-0.45, min(0.45, 100 * z_))) for x_, z_ in pts if 100 * z_ > -0.45)
        fh.write("\\draw[thick] %s;\n%% a/m = %s\n" % (seg, av))
with open(os.path.join(GEN, 'sup_Z_scalar_table.tex'), 'w') as fh:
    for (av, l_, mz, xm, wm, zm) in rows:
        mant, expo = ("%.3e" % zm).split('e')
        fh.write("$%s$ & $%d$ & $%.4f$ & $%.4f$ & $%s\\times 10^{%d}$ \\\\\n" % (av, mz, xm, wm, mant, int(expo)))
    fh.write("\\hline%\n")
print("   files written")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
