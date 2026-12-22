#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Numerical values of the amplification factors": checks and data.

 A. electromagnetic perturbations (s = +1, -1): conservation relation (e:teu:cons_in), reality of the ratio rho,
    relations between the amplitudes for s = 1 and s = -1, three expressions of the reflection coefficient;
    Starobinsky's formula for s = 1 at low frequency;
 B. maxima of the amplification factors (table), for s = 1 and s = 2;
 C. data for the figure (files Notes2/gen/sup_Z_spins*.tex).

Run:  python3 sup_check4.py        (about 10 min)
"""
import os
import time
import mpmath as mp
from teu_radial import Radial, lambda_true, in_amplitudes

T0 = time.time()
mp.mp.dps = 60
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')


def horizon(av):
    av = mp.mpf(av)
    d = mp.sqrt(1 - av**2)
    return av, 1 + d, 1 - d


def amplification(s, l_, mzv, av, wv):
    """Z_{s l m} for s = 0, 1, 2, from |B_s^inc| (m = 1)."""
    av, rpv, rmv = horizon(av)
    wv = mp.mpf(wv)
    eq = Radial(s, 1, av, wv, mzv, repr(lambda_true(s, l_, mzv, float(av), float(wv))))
    Bi, _ = in_amplitudes(eq)
    kv, kapv = eq.k, (rpv - rmv) / (4 * rpv)
    if s == 0:
        return -(kv / wv) * 2 * rpv / abs(Bi)**2
    if s == 1:
        return -wv / (2 * rpv * kv * abs(Bi)**2)
    return -wv**3 / ((2 * rpv)**3 * kv * (kv**2 + kapv**2) * abs(Bi)**2)


def dfact(n):
    r = mp.mpf(1)
    while n > 1:
        r *= n
        n -= 2
    return r


def Z_star(s, l_, mzv, av, wv):
    av, rpv, rmv = horizon(av)
    wv = mp.mpf(wv)
    qv = (2 * rpv * wv - av * mzv) / (rpv - rmv)
    pr = mp.mpf(1)
    for j in range(1, l_ + 1):
        pr *= 1 + 4 * qv**2 / j**2
    beta = (mp.factorial(l_ - s) * mp.factorial(l_ + s) / (mp.factorial(2 * l_) * dfact(2 * l_ + 1)))**2
    return -4 * qv * beta * pr * (wv * (rpv - rmv))**(2 * l_ + 1)


# ---------------------------------------------------------------------------------------------------------------------
print("A. electromagnetic perturbations")
worst = [mp.mpf(0)] * 4
for (l_, mzv, av, x_) in ((1, 1, '0.9', '0.8'), (2, 1, '0.7', '1.3'), (1, -1, '0.5', '0.6'), (2, 2, '0.99', '0.9'), (1, 0, '0.6', None), (3, 2, '0.8', '0.5')):
    am, rpv, rmv = horizon(av)
    OmH, kapv = am / (2 * rpv), (rpv - rmv) / (4 * rpv)
    wv = mp.mpf(x_) * abs(mzv) * OmH if x_ else mp.mpf('0.3')
    lam1 = mp.mpf(repr(lambda_true(1, l_, mzv, float(am), float(wv))))
    lamm1 = lam1 + 2                                     # lambda_{-s} = lambda_s + 2s
    assert abs(lamm1 - lambda_true(-1, l_, mzv, float(am), float(wv))) < 1e-9
    e1, em1 = Radial(1, 1, am, wv, mzv, mp.nstr(lam1, 55)), Radial(-1, 1, am, wv, mzv, mp.nstr(lamm1, 55))
    (Bi, Br), (Ci, Cr) = in_amplitudes(e1), in_amplitudes(em1)
    kv = e1.k
    # conservation relation (e:teu:cons_in) for s = 1
    c1 = abs(wv * (Bi * mp.conj(Ci) - Br * mp.conj(Cr)) - 2 * rpv * (kv - 1j * kapv)) / abs(2 * rpv * (kv - 1j * kapv))
    rho = Br * mp.conj(Cr) / (Bi * mp.conj(Ci))
    # rho is real; B_{-1}^inc = (2 m r_+)^2 k (k + i kappa) B_1^inc / omega^2
    c2 = abs(mp.im(rho)) / abs(rho)
    c3 = abs(Ci * wv**2 / ((2 * rpv)**2 * kv * (kv + 1j * kapv) * Bi) - 1)
    # three expressions of the reflection coefficient
    BB = lamm1**2 + 4 * am * mzv * wv - 4 * am**2 * wv**2
    R_a = 16 * wv**4 / BB * abs(Br / Bi)**2
    R_b = BB / (16 * wv**4) * abs(Cr / Ci)**2
    R_c = 1 - wv / (2 * rpv * kv * abs(Bi)**2)
    c4 = max(abs(R_a - mp.re(rho)), abs(R_b - mp.re(rho)), abs(R_c - mp.re(rho))) / abs(rho)
    worst = [max(u, v) for u, v in zip(worst, (c1, c2, c3, c4))]
    assert BB > 0 and (mp.re(rho) > 1) == (wv * kv < 0)
    print("   l = %d, m_az = %2d, a/m = %s: R_1 = %s" % (l_, mzv, av, mp.nstr(mp.re(rho), 12)))
assert max(worst) < mp.mpf(10)**(-25), worst
print("   largest discrepancies (conservation, Im rho, B_{-1}^inc, reflection coefficient): " + ", ".join(mp.nstr(u, 3) for u in worst))
# Starobinsky's formula for s = 1
for (l_, mzv, av) in ((1, 1, '0.9'), (1, 0, '0'), (2, -1, '0.6')):
    errs = [abs(amplification(1, l_, mzv, av, wv) / Z_star(1, l_, mzv, av, wv) - 1) for wv in ('0.03', '0.01', '0.003', '0.001')]
    assert all(errs[i + 1] < errs[i] for i in range(3)) and errs[-1] < mp.mpf('0.015'), errs
    print("   s = 1, l = %d, m_az = %2d, a/m = %-3s: |Z/Z_low - 1| = " % (l_, mzv, av) + ", ".join(mp.nstr(e, 3) for e in errs))
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("B. maxima of the amplification factors")
GOLD = (mp.sqrt(5) - 1) / 2
XS = [mp.mpf(v) for v in ('0.5', '0.6', '0.7', '0.8', '0.85', '0.9', '0.93', '0.95', '0.97', '0.98', '0.99', '0.995', '0.999', '0.9999')]
rows = []
for (s, l_) in ((1, 1), (1, 2), (2, 2), (2, 3)):
    for av in ('0.9', '0.99', '0.999', '0.9999') + (('0.99999',) if (s, l_) == (2, 2) else ()):
        am, rpv, rmv = horizon(av)
        OmH = am / (2 * rpv)

        def f(xv):
            return amplification(s, l_, l_, av, xv * l_ * OmH)
        zs = [f(xv) for xv in XS]
        assert all(z > 0 for z in zs)
        if (s, l_, av) == (2, 2, '0.9999'):
            print("   s = 2, l = m_az = 2, a/m = 0.9999: Z = %s at omega = 0.995 m_az Omega_H" % mp.nstr(zs[XS.index(mp.mpf('0.995'))], 5))
            assert zs[XS.index(mp.mpf('0.995'))] > mp.mpf('1.2')
        # single maximum on the grid
        im = max(range(len(XS)), key=lambda i: zs[i])
        assert 0 < im < len(XS) - 1
        assert all(zs[i] < zs[i + 1] for i in range(im)) and all(zs[i] > zs[i + 1] for i in range(im, len(XS) - 1)), (s, l_, av)
        lo, hi = XS[im - 1], XS[im + 1]
        x1, x2 = hi - GOLD * (hi - lo), lo + GOLD * (hi - lo)
        z1, z2 = f(x1), f(x2)
        while hi - lo > mp.mpf('2e-4'):
            if z1 < z2:
                lo, x1, z1 = x1, x2, z2
                x2 = lo + GOLD * (hi - lo)
                z2 = f(x2)
            else:
                hi, x2, z2 = x2, x1, z1
                x1 = hi - GOLD * (hi - lo)
                z1 = f(x1)
        xm = (lo + hi) / 2
        zm = f(xm)
        if av != '0.99999':
            rows.append((s, l_, av, xm, xm * l_ * OmH, zm))
        else:
            assert abs(zm - mp.mpf('1.332')) < mp.mpf('0.002')
        print("   s = %d, l = m_az = %d, a/m = %-6s: max Z = %s at omega = %s m_az Omega_H  (%d s)" % (s, l_, av, mp.nstr(zm, 5), mp.nstr(xm, 4), time.time() - T0))
with open(os.path.join(GEN, 'sup_Z_spins_table.tex'), 'w') as fh:
    for (s, l_, av, xm, wm, zm) in rows:
        zp = float(100 * zm)
        nd = max(0, 2 - int(mp.floor(mp.log10(zp))))
        fh.write("$%d$ & $%d$ & $%s$ & $%.3f$ & $%.3f$ & $%.*f$ \\\\\n" % (s, l_, av, float(xm), float(wm), nd, zp))
        if av == '0.9999':
            fh.write("\\hline\n")

# modes with l > m_az (a/m = 0.99): largest value on a grid
for (s, l_, mzv) in ((2, 3, 2), (2, 2, 1)):
    am, rpv, rmv = horizon('0.99')
    zb = max(amplification(s, l_, mzv, '0.99', mp.mpf(xv) * mzv * am / (2 * rpv)) for xv in ('0.7', '0.8', '0.85', '0.9', '0.93', '0.95', '0.97', '0.98', '0.99'))
    print("   s = %d, l = %d, m_az = %d, a/m = 0.99: largest Z on the grid = %s" % (s, l_, mzv, mp.nstr(zb, 3)))
    assert zb < mp.mpf('2e-5')
# extremal case: delta^2 = m_az^2 - lambda - (s + 1/2)^2 at a = m, omega = m_az/(2m)
for (s, l_, mzv, ref) in ((2, 2, 2, 4.21), (1, 1, 1, 0.147), (0, 1, 1, -0.450), (2, 2, 1, -3.68)):
    d2 = mzv**2 - lambda_true(s, l_, mzv, 1.0, mzv / 2.0) - (s + 0.5)**2
    print("   s = %d, l = %d, m_az = %d: delta^2 = %.4f" % (s, l_, mzv, d2))
    assert abs(d2 - ref) < 0.006

# ---------------------------------------------------------------------------------------------------------------------
print("C. data for the figure (a/m = 0.99)")
av = '0.99'
am, rpv, rmv = horizon(av)
OmH = am / (2 * rpv)
XF = [mp.mpf(i) / 40 for i in range(2, 38)] + [mp.mpf(v) for v in ('0.94', '0.95', '0.96', '0.97', '0.98', '0.985', '0.99', '0.995', '0.998', '0.999')]
with open(os.path.join(GEN, 'sup_Z_spins.tex'), 'w') as fh:
    for (s, l_) in ((0, 1), (1, 1), (2, 2)):
        ex = [(xv, mp.log10(amplification(s, l_, l_, av, xv * l_ * OmH))) for xv in XF]
        st = [(xv, mp.log10(Z_star(s, l_, l_, av, xv * l_ * OmH))) for xv in XF]
        fh.write("\\draw[thick] " + " -- ".join("(%.4f,%.4f)" % (float(xv), float(max(yv, -8))) for xv, yv in ex if yv > -8) + ";\n")
        fh.write("\\draw[dashed] " + " -- ".join("(%.4f,%.4f)" % (float(xv), float(yv)) for xv, yv in st if yv > -8) + ";\n")
        fh.write("%% s = %d, l = m_az = %d\n" % (s, l_))
        rat = {float(xv): 10**(ye - ys) for (xv, ye), (_, ys) in zip(ex, st)}
        print("   s = %d: log10 Z from %s to %s; exact/Starobinsky at omega/(m_az Omega_H) = 0.05, 0.1, 0.9: %s, %s, %s"
              % (s, mp.nstr(ex[0][1], 4), mp.nstr(max(yv for _, yv in ex), 4), mp.nstr(rat[0.05], 3), mp.nstr(rat[0.1], 3), mp.nstr(rat[0.9], 3)))
print("   files written")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
