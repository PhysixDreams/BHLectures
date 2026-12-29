#!/usr/bin/env python3
"""
Chapter 10 (rec), Sec. 10.8.5: numerical results for a particle on a circular equatorial orbit (tables and figures).

    python3 rec_check17.py            (about 10 minutes)

The data of the section are in data/rec_fluxes.jsonl (produced by particle_fluxes.py: about one hour and a half on two
cores); the table and the figures are generated from them by rec_figures.py.  This script checks

  1  the formulas used for the ISCO, the photon orbit and the Newtonian normalization;
  2  the integrity of the data file (sums, truncation, estimated remainders);
  3  an independent recomputation of selected orbits with a stricter truncation (tol 1e-8, estimate of the remainder
     compared with the stored one);
  4  the comparison with the literature: Berndtson (arXiv:0904.0033; a = 0), Finn & Thorne (arXiv:gr-qc/0007074,
     tables of the relativistic correction and of the horizon fraction, at the ISCO and at 2 r_isco);
  5  the numbers quoted in the text, the rows of the table (which must appear verbatim in rec.tex) and the figures.
"""
import sys, os, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mpmath as mp
from particle_circ import orbit
import particle_fluxes as pf
import rec_figures as rf

NCHK = 0; NNEG = 0; T0 = time.time()


def check(name, cond, info=''):
    global NCHK
    NCHK += 1
    print(('ok   ' if cond else 'FAIL ') + name + ('   [' + info + ']' if info else ''), flush=True)
    if not cond:
        print('ABORT'); sys.exit(1)


def negative(name, cond, info=''):
    global NNEG
    NNEG += 1
    print(('ok   (negative control) ' if cond else 'FAIL (negative control) ') + name + ('   [' + info + ']' if info else ''), flush=True)
    if not cond:
        print('ABORT'); sys.exit(1)


recs = rf.load()
mp.mp.dps = 20

print('=' * 100); print('1. ISCO, photon orbit, Newtonian normalization'); print('=' * 100)
for (a, sg) in rf.FAMILIES:
    ri = pf.r_isco(a, sg); rph = pf.r_photon(a, sg)
    # the ISCO is the minimum of the energy of the circular orbits: dE/dr0 = 0
    h = mp.mpf('1e-6')
    dE = (orbit(mp.mpf(a), ri + h, sg)['eps'] - orbit(mp.mpf(a), ri - h, sg)['eps']) / (2 * h)
    d2 = (orbit(mp.mpf(a), ri + h, sg)['eps'] - 2 * orbit(mp.mpf(a), ri, sg)['eps'] + orbit(mp.mpf(a), ri - h, sg)['eps']) / h**2
    s = mp.mpf(sg)
    den = rph**2 - 3 * rph + 2 * s * mp.mpf(a) * mp.sqrt(rph)
    check('1 a=%s %s: r_isco = %s (dE/dr0 = 0, minimum), r_ph = %s (u^t infinite)' % (a, 'pro' if sg > 0 else 'retro', mp.nstr(ri, 8), mp.nstr(rph, 8)),
          abs(dE) < mp.mpf('1e-9') and d2 > 0 and abs(den) < mp.mpf('1e-15') and rph < ri)
o = orbit(mp.mpf(0), mp.mpf(10))
check('1 a = 0: (32/5) Omega^(10/3) = (32/5) r0^4 Omega^6 (Kepler)', abs(mp.mpf(32) / 5 * o['Om']**(mp.mpf(10) / 3) - mp.mpf(32) / 5 * 10**4 * o['Om']**6) < mp.mpf('1e-18'))

print('=' * 100); print('2. integrity of the data file'); print('=' * 100)
check('2 number of orbits: %d (six families)' % len(recs), len(recs) == len(pf.grid()) and all(rf.family(recs, a, sg) for (a, sg) in rf.FAMILIES))
worst_tail = 0; worst = None; bad = []
for k, r in recs.items():
    si = sum(m[2] for m in r['modes']); sh = sum(m[3] for m in r['modes'])
    if abs(si / r['Einf'] - 1) > 1e-12 or abs(sh / r['EH'] - 1) > 1e-9:
        bad.append(k)
    o = orbit(mp.mpf(r['a']), mp.mpf(r['r0']), r['sign'])
    if abs(float(o['Om']) / r['Omega'] - 1) > 1e-12:
        bad.append(k)
    t = r['tail_inf'] / r['Einf'] if r['tail_inf'] == r['tail_inf'] else 1.0
    if t > worst_tail:
        worst_tail, worst = t, k
check('2 totals = sums of the modes; angular velocities', not bad, str(bad[:3]))
check('2 largest estimated remainder of E_infty: %.2e of the total, for (a, sign, r0) = %s' % (worst_tail, worst), worst_tail < 2e-2 and worst[0] == '0.99')
nrem = sum(1 for r in recs.values() if r['tail_inf'] == r['tail_inf'] and r['tail_inf'] / r['Einf'] > 1e-4)
print('     orbits whose estimated remainder exceeds 1e-4 of the total: %d' % nrem)
for (a, sg) in rf.FAMILIES:
    pts = rf.family(recs, a, sg)
    mono = all(pts[i][1]['Einf'] > pts[i + 1][1]['Einf'] for i in range(len(pts) - 1))
    check('2 a=%s %s: %d orbits from r0 = %.4f (ISCO) to 20; E_infty decreases with r0' % (a, 'pro' if sg > 0 else 'retro', len(pts), pts[0][0]),
          mono and pts[0][1].get('tag') == 'isco' and abs(pts[0][0] - float(pf.r_isco(a, sg))) < 1e-9 and pts[-1][0] == 20.0)

print('=' * 100); print('3. independent recomputation with a stricter truncation'); print('=' * 100)
for (a, r0, sg) in (('0.5', '10', -1), ('0.9', '6', 1), ('0', '8', 1), ('0.5', '5', 1)):
    r = recs[(a, sg, r0)]
    new = pf.orbit_fluxes(a, r0, sg, tol=1e-8, lmax=24)
    ei, eh = rf.totals(r)
    d1 = abs(ei / (new['Einf'] + new['tail_inf']) - 1); d2 = abs(eh / (new['EH'] + new['tail_H']) - 1)
    check('3 a=%s r0=%s %s: stored totals (with estimated remainder) vs recomputation with tol 1e-8 (l <= %d): %.1e, %.1e' % (a, r0, 'pro' if sg > 0 else 'retro', new['lmax'], d1, d2),
          d1 < 3e-6 and d2 < 3e-6)
    d0 = abs(r['Einf'] / (new['Einf'] + new['tail_inf']) - 1)
    print('     (without the estimated remainder the stored E_infty would be off by %.1e)' % d0)
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

print('=' * 100); print('4. literature'); print('=' * 100)
# Berndtson, arXiv:0904.0033, chapter 8 (Regge-Wheeler-Zerilli formalism), a = 0
bern = {'6': ('9.37270411e-4', '3.06894559e-6'), '7': ('3.99633989e-4', '5.29300869e-7'), '8': ('1.95979479e-4', '1.25069497e-7'),
        '10': ('6.15037255e-5', '1.25912942e-8'), '12': ('2.42896246e-5', '2.07631371e-9'), '20': ('1.87145474e-6', '1.61665964e-11')}
wi = wh = 0
for r0, (vi, vh) in bern.items():
    ei, eh = rf.totals(recs[('0', 1, r0)])
    wi = max(wi, abs(ei / float(vi) - 1)); wh = max(wh, abs(eh / float(vh) - 1))
check('4 Berndtson, a = 0, r0 = 6, 7, 8, 10, 12, 20: largest relative differences %.1e (E_infty), %.1e (E_H)' % (wi, wh), wi < 5e-6 and wh < 5e-6)
# Finn & Thorne, arXiv:gr-qc/0007074: Edot_GW = (32/5) eta^2 (M Omega)^(10/3) Ecal (total: infinity + horizon), "accurate to four
# significant digits"; E_H/E_GW "accurate to three significant digits".  Values at the ISCO (r/r_isco = 1).
ft_E = {('0.9', -1): 1.233, ('0.5', -1): 1.197, ('0', 1): 1.143, ('0.5', 1): 1.053, ('0.9', 1): 0.7895, ('0.99', 1): 0.4148}
ft_H = {('0.9', -1): 0.0118, ('0.5', -1): 0.00757, ('0', 1): 0.00319, ('0.5', 1): -0.00222, ('0.9', 1): -0.0341, ('0.99', 1): -0.0942}
FT = {}
for (a, sg), v in ft_E.items():
    r = rf.family(recs, a, sg)[0][1]
    ei, eh = rf.totals(r)
    ours = (ei + eh) / rf.newton(r); frac = eh / (ei + eh)
    FT[(a, sg)] = (ours, frac)
    check('4 Finn-Thorne, ISCO, a=%s %s: total correction %.4f (theirs %.4g); E_H/E_GW = %.5f (theirs %.3g)' % (a, 'pro' if sg > 0 else 'retro', ours, v, frac, ft_H[(a, sg)]),
          abs(ours / v - 1) < 1.5e-3 and abs(frac / ft_H[(a, sg)] - 1) < 3e-2)
r12 = recs[('0', 1, '12')]; ei, eh = rf.totals(r12)
check('4 Finn-Thorne, a = 0, r = 2 r_isco: %.4f (theirs 0.9448); E_H/E_GW = %.3e (theirs 8.52e-5)' % ((ei + eh) / rf.newton(r12), eh / (ei + eh)),
      abs((ei + eh) / rf.newton(r12) / 0.9448 - 1) < 6e-4 and abs(eh / (ei + eh) / 8.52e-5 - 1) < 1e-2)
print('     note: for a = 0 at the ISCO, E_H/E_GW = %.5f here and with the fluxes of Berndtson (3.06894559e-6/9.40339356e-4 = %.5f), against 0.00319 in the table of Finn and Thorne'
      % (FT[('0', 1)][1], 3.06894559e-6 / 9.40339356e-4))
negative('4 the correction without the horizon flux differs from the table of Finn-Thorne for a = 0.99 (the table gives the total)',
         abs((rf.totals(rf.family(recs, '0.99', 1)[0][1])[0] / rf.newton(rf.family(recs, '0.99', 1)[0][1])) / 0.4148 - 1) > 5e-2)

print('=' * 100); print('5. numbers of the text, table, figures'); print('=' * 100)
tex = open(os.path.join(HERE, '..', 'Notes2', 'rec.tex')).read()
rows = [l for l in rf.table(recs).split('\n') if l.strip() != '\\hline']
missing = [l for l in rows if l not in tex]
check('5 the %d rows of Table t:rec:fluxes generated from the data appear verbatim in rec.tex' % len(rows), not missing, missing[0][:80] if missing else '')
# slopes of |E_H/E_infty| between r0 = 15 and 20
for (a, sg) in rf.FAMILIES:
    p15 = rf.totals(recs[(a, sg, '15')]); p20 = rf.totals(recs[(a, sg, '20')])
    slope = math.log(abs(p20[1] / p20[0]) / abs(p15[1] / p15[0])) / math.log(20 / 15)
    quoted = -4.4 if a == '0' else (-2.4 if sg > 0 else -3.2)        # values quoted in the text
    check('5 a=%s %s: slope of ln|E_H/E_infty| versus ln r0 between 15 m and 20 m: %.2f (text: %.1f; asymptotic value %s)' % (a, 'pro' if sg > 0 else 'retro', slope, quoted, '-4' if a == '0' else '-5/2'),
          abs(slope - quoted) < 0.06)
QUOTED = {}
for (a, sg) in rf.FAMILIES:
    r = rf.family(recs, a, sg)[0][1]; ei, eh = rf.totals(r)
    QUOTED[(a, sg)] = (ei / rf.newton(r), eh / ei, r['lmax'], r['tail_inf'] / r['Einf'])
    print('     ISCO a=%s %s: r0 = %.4f, m Omega = %.5f, E_inf/E_N = %.4f, E_H/E_inf = %+.4e, l_max = %d, remainder %.1e' % (a, 'pro' if sg > 0 else 'retro', float(r['r0']), abs(r['Omega']), ei / rf.newton(r), eh / ei, r['lmax'], r['tail_inf'] / r['Einf']))
exp = {('0.99', 1): (0.454, -0.087), ('0.9', 1): (0.8165, -0.033), ('0.5', 1): (1.0554, -0.0022), ('0', 1): (1.139, 0.0033), ('0.5', -1): (1.1879, 0.0077), ('0.9', -1): (1.218, 0.012)}
check('5 values at the ISCO quoted in the text (E_infty/E_N and E_H/E_infty)', all(abs(QUOTED[k][0] / v[0] - 1) < 1e-3 and abs(QUOTED[k][1] / v[1] - 1) < 3e-2 for k, v in exp.items()))
our = {('0.9', -1): (1.2323, 0.01192), ('0.5', -1): (1.1970, 0.00759), ('0', 1): (1.1425, 0.00326), ('0.5', 1): (1.0531, -0.00222), ('0.9', 1): (0.7892, -0.0346), ('0.99', 1): (0.4147, -0.0950)}
check('5 our values of the two quantities tabulated by Finn and Thorne, as quoted in the text', all(abs(FT[k][0] - v[0]) < 6e-5 and abs(FT[k][1] / v[1] - 1) < 3e-3 for k, v in our.items()))
ra = rf.family(recs, '0', 1)
x = [(p[0], rf.totals(p[1])[0] / rf.newton(p[1])) for p in ra]
check('5 a = 0: E_infty/E_N within 7%% of 1 for r0 >= 7, crosses 1 between 8.0 and 8.4 (text: 8.1), 0.936 at 20', all(abs(v - 1) < 0.07 for r, v in x if r >= 7)
      and dict(x)[8.0] > 1 > [v for r, v in x if abs(r - 8.4) < 1e-9][0] and abs(dict(x)[20.0] - 0.936) < 5e-4)
r99 = rf.family(recs, '0.99', 1)[0][1]
sh = {m_: sum(xx[2] for xx in r99['modes'] if xx[1] == m_) / r99['Einf'] for m_ in range(1, 8)}
check('5 a = 0.99, ISCO: shares of the harmonics m = 2..6: 36, 24, 14, 9, 6 %%; r0 Omega = 0.53, u^t = 6.08; E_infty = 0.100',
      all(abs(sh[m_] - v) < 0.006 for m_, v in ((2, 0.36), (3, 0.24), (4, 0.14), (5, 0.09), (6, 0.06))) and abs(float(r99['r0']) * r99['Omega'] - 0.53) < 5e-3 and abs(r99['ut'] - 6.08) < 5e-3
      and abs(rf.totals(r99)[0] - 0.100) < 1e-3)
ratios = {}
for (a, sg, lab) in (('0', 1, 0.29), ('0.9', 1, 0.55), ('0.99', 1, 0.68), ('0.9', -1, 0.22)):
    r = rf.family(recs, a, sg)[0][1]; ls = sorted(int(k) for k in r['shell'])
    ratios[(a, sg)] = (r['shell'][str(ls[-1])][0] / r['shell'][str(ls[-2])][0], lab, r['shell']['2'][0] / rf.totals(r)[0])
check('5 ratios of successive multipole orders at the ISCO (0.29, 0.55, 0.68, 0.22) and share of l = 2 (79 %%, 36 %%)',
      all(abs(v[0] - v[1]) < 0.012 for v in ratios.values()) and abs(ratios[('0', 1)][2] - 0.79) < 0.006 and abs(ratios[('0.99', 1)][2] - 0.36) < 0.006)
check('5 number of orbits and of pairs of modes (79, 2332)', len(recs) == 79 and sum(len(r['modes']) for r in recs.values()) == 2332)
# ordering with the spin at a given radius; radii at which the ratio crosses 1 on the retrograde orbits; a = 0.5 prograde
for r0 in ('10', '20'):
    vals = [rf.totals(recs[(a, sg, r0)])[0] / rf.newton(recs[(a, sg, r0)]) for (a, sg) in rf.FAMILIES]
    check('5 at r0 = %s m the ratio E_infty/E_N increases from a = 0.99 prograde to a = 0.9 retrograde' % r0, all(vals[i] < vals[i + 1] for i in range(5)))
def ratio(a, sg, r0):
    return rf.totals(recs[(a, sg, r0)])[0] / rf.newton(recs[(a, sg, r0)])
check('5 retrograde orbits: the ratio falls below 1 near 12 m (a = 0.5) and 15 m (a = 0.9); a = 0: 0.936 at 15 m and 20 m',
      ratio('0.5', -1, '12') < 1 < ratio('0.5', -1, '10') and abs(ratio('0.5', -1, '12') - 1) < 3e-3 and ratio('0.9', -1, '20') < 1 < ratio('0.9', -1, '15') and abs(ratio('0.9', -1, '15') - 1) < 5e-3
      and abs(ratio('0', 1, '15') - 0.936) < 5e-4 and abs(ratio('0', 1, '20') - 0.936) < 5e-4)
p9 = [rf.totals(p[1])[0] / rf.newton(p[1]) for p in rf.family(recs, '0.9', 1)]
check('5 a = 0.9 prograde: ratio between 0.81 and 0.91 from the ISCO to 20 m; a = 0.5 prograde: 1.055 at the ISCO', 0.81 < min(p9) and max(p9) < 0.91 and abs(QUOTED[('0.5', 1)][0] - 1.055) < 1e-3)
# corotation radii and exceptions of the truncation
for a, v in (('0.5', 3.647), ('0.9', 1.738), ('0.99', 1.200)):
    a_ = mp.mpf(a); rp = 1 + mp.sqrt(1 - a_ * a_); rco = (rp**4 / a_**2)**(mp.mpf(1) / 3)
    check('5 corotation radius a=%s: %s (text %.3f) < r_isco' % (a, mp.nstr(rco, 6), v), abs(rco - v) < 6e-4 and rco < pf.r_isco(a, 1))
exc = sorted((k[0], round(float(k[2]), 3)) for k, r in recs.items() if r['tail_inf'] == r['tail_inf'] and r['tail_inf'] / r['Einf'] > 1e-5)
check('5 orbits whose estimated remainder exceeds 1e-5: a = 0.9 with r0 <= 2.4, a = 0.99 with r0 <= 2 (%d orbits), all prograde, all stopped at l = 18' % len(exc),
      all((a == '0.9' and r <= 2.4) or (a == '0.99' and r <= 2.0) for a, r in exc) and len(exc) == 8
      and all(r['lmax'] == 18 and r['sign'] == 1 for r in recs.values() if r['tail_inf'] == r['tail_inf'] and r['tail_inf'] / r['Einf'] > 1e-5))
# velocities with respect to the zero-angular-momentum observers (ZAMO): v = (Omega - omega) A / (r^2 sqrt(Delta)), A = (r^2+a^2)^2 - a^2 Delta, omega = 2 a r / A
def v_zamo(a, r0, Om):
    a = mp.mpf(a); r0 = mp.mpf(r0)
    D = r0 * r0 - 2 * r0 + a * a; A = (r0 * r0 + a * a)**2 - a * a * D
    return (Om - 2 * a * r0 / A) * A / (r0 * r0 * mp.sqrt(D))
v99 = v_zamo('0.99', r99['r0'], mp.mpf(r99['Omega'])); v0 = v_zamo('0', '6', mp.mpf(6)**(-1.5))
check('5 ZAMO velocities at the ISCO: %s (a = 0.99; Lorentz factor %s), %s (a = 0)' % (mp.nstr(v99, 4), mp.nstr(1 / mp.sqrt(1 - v99**2), 4), mp.nstr(v0, 4)),
      abs(v99 - mp.mpf('0.60')) < 5e-3 and abs(v0 - mp.mpf('0.5')) < mp.mpf('1e-12') and abs(1 / mp.sqrt(1 - v99**2) - mp.mpf('1.25')) < 5e-3)
# the 4-velocity is normalized: -1 = g(u,u) (independent of the module): u^t of the data
a_ = mp.mpf('0.99'); r_ = mp.mpf(r99['r0']); Om_ = mp.mpf(r99['Omega'])
gtt = -(1 - 2 / r_); gtp = -2 * a_ / r_; gpp = r_ * r_ + a_ * a_ + 2 * a_ * a_ / r_
check('5 u^t = 6.08 from the normalization of the 4-velocity', abs(1 / mp.sqrt(-(gtt + 2 * gtp * Om_ + gpp * Om_**2)) - mp.mpf(r99['ut'])) < mp.mpf('1e-9'))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

print('=' * 100); print('6. waveforms (numbers quoted in the text)'); print('=' * 100)
from particle_circ import swsh
mp.mp.dps = 15
def wave_data(r, angles):
    """For each mode of the record: (l, m, 2 Z/(m Omega)^2 as a complex number, {theta: (S(theta), S(pi - theta))})."""
    out = []
    for (l, mz, ei, eh, zr, zi_, hr, hi) in r['modes']:
        if ei < 1e-7 * r['Einf']:
            continue
        _, S = swsh(-2, l, mz, mp.mpf(r['a']) * mz * r['Omega'])
        out.append((l, mz, 2 * complex(zr, zi_) / (mz * r['Omega'])**2, {th: (float(S(mp.mpf(th), deriv=False)), float(S(mp.pi - mp.mpf(th), deriv=False))) for th in angles}))
    return out
def hplus(wd, th, psi):
    import cmath
    return sum(((c * cmath.exp(1j * mz * psi)).real) * (sv[th][0] + sv[th][1]) for (l, mz, c, sv) in wd)
PI2, PI4 = math.pi / 2, math.pi / 4
wd0 = wave_data(recs[('0', 1, '10')], (PI2,))
ys = [hplus(wd0, PI2, -2 * math.pi * i / 2000) for i in range(2000)]
mx = sorted(ys[i] for i in range(2000) if ys[i] > ys[i - 1] and ys[i] >= ys[(i + 1) % 2000])
check('6 a = 0, r0 = 10, equatorial plane: two maxima of h_+ per orbital period, %.3f and %.3f (text 0.170 and 0.219)' % (mx[0], mx[-1]), len(mx) == 2 and abs(mx[0] - 0.170) < 1e-3 and abs(mx[1] - 0.219) < 1e-3)
wd9 = wave_data(r99, (PI2, PI4))
ys = [hplus(wd9, PI2, -2 * math.pi * i / 4000) for i in range(4000)]
imx = max(range(4000), key=lambda i: ys[i]); imn = min(range(4000), key=lambda i: ys[i])
check('6 a = 0.99, ISCO, equatorial plane: minimum %.2f followed by maximum %.2f (text -0.74, 0.99), %.2f period later' % (ys[imn], ys[imx], ((imx - imn) % 4000) / 4000.0),
      abs(ys[imn] + 0.74) < 0.01 and abs(ys[imx] - 0.99) < 0.01 and 0 < ((imx - imn) % 4000) / 4000.0 < 0.2)
amps = {}
for m_ in range(2, 7):
    amps[m_] = abs(sum(c * (sv[PI2][0] + sv[PI2][1]) for (l, mz, c, sv) in wd9 if mz == m_))
check('6 a = 0.99, ISCO: amplitudes of the harmonics m = 2..6 of h_+ in the equatorial plane: %s (text 0.30, 0.24, 0.17, 0.13, 0.09)' % ', '.join('%.3f' % amps[m_] for m_ in range(2, 7)),
      all(abs(amps[m_] - v) < 0.006 for m_, v in ((2, 0.30), (3, 0.24), (4, 0.17), (5, 0.13), (6, 0.09))))
def avg_power(wd, th, Om):
    """(e:rec:dE_dOmega_avg): (1/4 pi) sum over m != 0 of |sum_l Z S/(m Omega)|^2; the terms m and -m are S(theta) and S(pi - theta)."""
    tot = 0.0
    for m_ in sorted({w[1] for w in wd}):
        for which in (0, 1):
            tot += abs(sum(c * (m_ * Om) / 2 * sv[th][which] for (l, mz, c, sv) in wd if mz == m_))**2
    return tot / (4 * math.pi)
P2 = avg_power(wd9, PI2, r99['Omega']); P4 = avg_power(wd9, PI4, r99['Omega'])
check('6 a = 0.99, ISCO: averaged power per unit solid angle smaller in the equatorial plane than at pi/4 (%.4f < %.4f; isotropic value %.4f)' % (P2, P4, r99['Einf'] / (4 * math.pi)), P2 < 0.6 * P4)
mp.mp.dps = 20
for name in ('rec_flux_inf.pdf', 'rec_flux_hor.pdf', 'rec_flux_modes.pdf', 'rec_waveform.pdf'):
    p = os.path.join(HERE, '..', 'Notes2', name)
    check('5 figure %s exists and is referenced in rec.tex' % name, os.path.exists(p) and os.path.getsize(p) > 5000 and name in tex)

print('=' * 100)
print('%d checks passed, %d negative controls passed, %.0f s' % (NCHK, NNEG, time.time() - T0))
print('ALL CHECKS PASSED')
