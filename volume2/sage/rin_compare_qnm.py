#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin): comparison of the tabulated quasinormal frequencies (Notes2/gen/rin_table_*.tex, written by
rin_check2.py) with the public package qnm of L.C. Stein, J. Open Source Softw. 4, 1683 (2019)   [pip install qnm].

This script is optional (it is not needed to reproduce the book) and requires the external package qnm, used here without
its precomputed tables: the frequencies are then computed on the fly by the package, by continuation in a.

Result (qnm 0.4.x, December 2026): 175 entries compared; 173 agree to the last printed digit. The two others are the
overtones n = 1 and n = 2 of l = m = 2 at a = 0.999 m, for which the package returns the frequencies that we find for
n = 2 and n = 3: its on-the-fly continuation jumps to the next overtone between a = 0.995 m and a = 0.999 m, where the
overtones are separated by the surface gravity kappa = 0.021/m only. A continuation by steps of 1e-5 in a (function
fine_continuation below) confirms the values of the tables: -Im(omega)/kappa = 1.48 and 2.46 for n = 1 and 2 at 0.999 m.

Run:  python3 rin_compare_qnm.py
"""
import os
import re
import sys
import kerr_qnm as kq

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
NUM = re.compile(r'\$(-?\d+\.\d+) ([+-]) (\d+\.\d+)\\,\\mathrm\{i\}\$')
TABLES = {'rin_table_22n.tex': [(-2, 2, 2, 0), (-2, 2, 2, 1), (-2, 2, 2, 2)],
          'rin_table_l2.tex': [(-2, 2, 1, 0), (-2, 2, 0, 0), (-2, 2, -1, 0), (-2, 2, -2, 0)],
          'rin_table_l34.tex': [(-2, 3, 3, 0), (-2, 3, 2, 0), (-2, 4, 4, 0)],
          'rin_table_s01.tex': [(0, 0, 0, 0), (0, 1, 1, 0), (0, 2, 2, 0), (-1, 1, 1, 0)]}


def rows(fname):
    out = []
    for line in open(os.path.join(GEN, fname)):
        if '&' in line:
            av = float(line.split('&')[0].strip().strip('$'))
            dec = len(NUM.search(line).group(1).split('.')[1])
            out.append((av, dec, [complex(float(x), (1 if sg == '+' else -1) * float(y)) for (x, sg, y) in NUM.findall(line)]))
    return out


def fine_continuation(n, w, a0=0.995, a1=0.999, da=1e-5):
    """Continuation of the overtone n of s = -2, l = m = 2 from a0 (where it is close to w) to a1 by steps da."""
    w, A = kq.leaver_qnm(-2, 2, 2, a0, w, n=n)
    prev = []
    for k in range(1, int(round((a1 - a0) / da)) + 1):
        g = w if len(prev) < 2 else 2 * prev[-1] - prev[-2]
        w, A = kq.leaver_qnm(-2, 2, 2, a0 + k * da, g, n=n, A0=A)
        prev.append(w)
    return w


if __name__ == '__main__':
    try:
        import qnm
    except ImportError:
        sys.exit("the package qnm is not installed (pip install qnm)")
    total, bad = 0, []
    for fname, modes in TABLES.items():
        tab = rows(fname)
        for k, (s, l, mz, n) in enumerate(modes):
            seq = qnm.modes_cache(s=s, l=l, m=mz, n=n)
            for (av, dec, vals) in tab:
                om = seq(a=av)[0]
                total += 1
                if abs(om.real - vals[k].real) > 0.51 * 10**(-dec) or abs(om.imag - vals[k].imag) > 0.51 * 10**(-dec):
                    bad.append((fname, (s, l, mz, n), av, vals[k], om))
    print("entries compared: %d; agreement to the last printed digit: %d" % (total, total - len(bad)))
    for b in bad:
        print("   differs: %s %s a = %s: table %s, qnm %s" % b)
    w1 = fine_continuation(1, 0.905568 - 0.065738j)
    w2 = fine_continuation(2, 0.905368 - 0.109572j)
    kap = (1 - 0.999**2)**0.5 / (2 * (1 + (1 - 0.999**2)**0.5))
    print("fine continuation from a = 0.995 to 0.999: n = 1: %.6f%+.6fi, n = 2: %.6f%+.6fi  (-Im/kappa = %.2f, %.2f)"
          % (w1.real, w1.imag, w2.real, w2.imag, -w1.imag / kap, -w2.imag / kap))
    assert abs(w1 - (0.955847 - 0.031592j)) < 2e-6 and abs(w2 - (0.955833 - 0.052656j)) < 2e-6
    assert len(bad) <= 2 and all(b[1] in ((-2, 2, 2, 1), (-2, 2, 2, 2)) and b[2] == 0.999 for b in bad)
    print("OK")
