#!/usr/bin/env python3
"""
Chapter 10 (rec), Secs. 10.8.3-10.8.4: a particle on a circular equatorial orbit of the Kerr black hole --
radiation at infinity and absorption by the black hole.

  python3 rec_check16.py            (about 15 minutes; mpmath, 28 digits)

Units: m = 1, m_0 = 1.  Conventions and labels are those of rec.tex.

Part 1 (Sec. 10.8.3)  waveform: grouping of the modes m and -m, polarizations, behaviour on the axis, quadrupole mode and
                      Newtonian limit, angular distribution of the power, numerical example (a = 0, r_0 = 10) and comparison
                      with the table of Berndtson (arXiv:0904.0033, Table of Chap. 8), obtained from the Regge-Wheeler-Zerilli
                      formalism.
Part 2 (Sec. 10.8.4)  modes of Psi_0: algebra of the proof of Property rec:Psi0_particle; DIRECT computation of the amplitudes
                      of Psi_0 from the Teukolsky equation of spin weight +2 with the source (e:rec:source_p2), independent
                      of the Teukolsky-Starobinsky relation, and comparison with (e:rec:Z_plus2); flux through the horizon,
                      sign, area, corotation; numerical examples and comparison with Berndtson (a = 0) and with
                      Harms, Bernuzzi, Nagar and Zenginoglu (arXiv:1406.5983, Table 1; a = 0 and a = 0.9).
Negative controls are included in each part.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmath as mp
import sympy as sp
from particle_circ import orbit, amplitudes, swsh, radial
from teu_radial import starobinsky

mp.mp.dps = 28
j = mp.mpc(0, 1)
NCHK = 0
NNEG = 0
T0 = time.time()


def check(name, cond, info=''):
    global NCHK
    NCHK += 1
    print(('ok   ' if cond else 'FAIL ') + name + ('   [' + info + ']' if info else ''), flush=True)
    if not cond:
        print('ABORT'); sys.exit(1)


def negative(name, cond, info=''):
    """A negative control: the (wrong) statement must be detected as false."""
    global NNEG
    NNEG += 1
    print(('ok   (negative control) ' if cond else 'FAIL (negative control) ') + name + ('   [' + info + ']' if info else ''), flush=True)
    if not cond:
        print('ABORT'); sys.exit(1)


def rel(x, y):
    return abs(x - y) / abs(y)


def agrees(x, ref, units=0.5):
    """True iff x agrees with the decimal number ref (a string such as '1.25912942e-8') within `units` units of its last digit."""
    mant, ex = ref.lower().split('e')
    ndec = len(mant.split('.')[1]) if '.' in mant else 0
    ulp = mp.mpf(10)**(int(ex) - ndec)
    return abs(mp.mpf(x) - mp.mpf(ref)) <= units * ulp * mp.mpf('1.001')


def hole(a):
    a = mp.mpf(a)
    rp = 1 + mp.sqrt(1 - a * a)
    return a, rp, mp.sqrt(1 - a * a) / (2 * rp), a / (2 * rp)          # a, r_+, kappa, Omega_H


CACHE = {}
# Optional disk cache of the modes (to resume an interrupted run): set the environment variable REC16_CACHE to a file name.
CACHE_FILE = os.environ.get('REC16_CACHE')
if CACHE_FILE and os.path.exists(CACHE_FILE):
    import pickle
    with open(CACHE_FILE, 'rb') as fh:
        CACHE = pickle.load(fh)
    print('(%d modes read from %s)' % (len(CACHE), CACHE_FILE))


def save_cache():
    if CACHE_FILE:
        import pickle
        with open(CACHE_FILE + '.tmp', 'wb') as fh:
            pickle.dump(CACHE, fh)
        os.replace(CACHE_FILE + '.tmp', CACHE_FILE)


def mode(a, r0, l, mz, sign=1):
    """All the quantities of the mode (l, mz) for the orbit (a, r0, sign)."""
    key = (str(a), str(r0), l, mz, sign, mp.mp.dps)
    if key not in CACHE:
        av, rp, kap, OmH = hole(a)
        d = amplitudes(av, mp.mpf(r0), l, mz, sign, full=True)
        w = d['w']
        k = w - mz * OmH
        C = starobinsky(d['lam'], d['orb']['a'], w, mz, 1)
        d.update(k=k, C=C, Dang=mp.sqrt(C - 144 * w * w), rp=rp, kap=kap, OmH=OmH,
                 Einf=abs(d['Zinf'])**2 / (2 * w * w),
                 EH=128 * (2 * rp)**5 * w * k * (k * k + kap * kap) * (k * k + 4 * kap * kap) * abs(d['ZH'])**2 / C)
        CACHE[key] = d
        if len(CACHE) % 20 == 0:
            save_cache()
    return CACHE[key]


def fluxes(a, r0, lmax, sign=1, mz_only=None):
    """(E_infty, E_H) summed over 2 <= l <= lmax and m = +-1, ..., +-l (the modes m and -m contribute equally)."""
    Ei = mp.mpf(0); Eh = mp.mpf(0)
    for l in range(2, lmax + 1):
        for mz in range(1, l + 1):
            if mz_only is not None and mz != mz_only:
                continue
            d = mode(a, r0, l, mz, sign)
            Ei += 2 * d['Einf']; Eh += 2 * d['EH']
    return Ei, Eh


print('=' * 100)
print('Part 1: radiation at infinity (Sec. 10.8.3)')
print('=' * 100)

# 1.1 harmonics of the modes (l, -m): S_{l,-m}^{-c}(theta) = (-1)^l S_{lm}^{c}(pi - theta), and symmetry of the amplitudes
for (l, mz, c) in ((2, 2, 0.37), (3, 2, 0.37), (4, 1, -0.25), (5, 3, 0.6)):
    c = mp.mpf(c)
    _, S = swsh(-2, l, mz, c)
    _, Sm = swsh(-2, l, -mz, -c)
    err = max(abs(Sm(th, deriv=False) - (-1)**l * S(mp.pi - th, deriv=False)) for th in (mp.mpf('0.3'), mp.mpf('1.1'), mp.mpf('2.5')))
    check('1.1 S_{l,-m}^{-c}(theta) = (-1)^l S_{lm}^{c}(pi-theta), l=%d m=%d c=%s' % (l, mz, mp.nstr(c, 3)), err < mp.mpf(10)**(-20), 'err %s' % mp.nstr(err, 3))
for (a, r0, l, mz, sg) in (('0.9', '6', 3, 2, 1), ('0.5', '8', 4, 1, -1)):
    d1 = mode(a, r0, l, mz, sg); d2 = mode(a, r0, l, -mz, sg)
    check('1.1 Z_{l,-m} = (-1)^l conj Z_{lm}  (a=%s r0=%s l=%d m=%d)' % (a, r0, l, mz),
          rel(d2['Zinf'], (-1)**l * mp.conj(d1['Zinf'])) < mp.mpf(10)**(-22) and rel(d2['ZH'], (-1)**l * mp.conj(d1['ZH'])) < mp.mpf(10)**(-22))

# 1.2 waveform: (e:rec:waveform) summed over +-m equals (e:rec:h_plus_cross); h_+ and h_x real
a_, r0_ = '0.9', '6'
orb = orbit(mp.mpf(a_), mp.mpf(r0_)); Om = orb['Om']
modes12 = [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 2), (4, 4)]
harm = {}
for (l, mz) in modes12:
    harm[(l, mz)] = swsh(-2, l, mz, orb['a'] * mz * Om)[1]
    harm[(l, -mz)] = swsh(-2, l, -mz, -orb['a'] * mz * Om)[1]
worst = 0
for (th, phi) in ((mp.mpf('0.4'), mp.mpf('0.3')), (mp.mpf('1.3'), mp.mpf('2.1')), (mp.mpf('2.6'), mp.mpf('-1.7'))):
    lhs = 0; hp = 0; hx = 0
    for (l, mz) in modes12:
        for s_ in (1, -1):
            d = mode(a_, r0_, l, s_ * mz)
            lhs += 2 * d['Zinf'] / (mz * Om)**2 * harm[(l, s_ * mz)](th, deriv=False) * mp.exp(j * s_ * mz * phi)
        d = mode(a_, r0_, l, mz)
        S1 = harm[(l, mz)](th, deriv=False); S2 = harm[(l, mz)](mp.pi - th, deriv=False)
        vt = mp.arg(d['Zinf'])
        hp += 2 * abs(d['Zinf']) / (mz * Om)**2 * (S1 + S2) * mp.cos(mz * phi + vt)
        hx += -2 * abs(d['Zinf']) / (mz * Om)**2 * (S1 - S2) * mp.sin(mz * phi + vt)
    worst = max(worst, abs(lhs - (hp - j * hx)) / abs(lhs))
check('1.2 waveform (e:rec:waveform) = h_+ - i h_x of (e:rec:h_plus_cross), 7 pairs of modes, 3 directions', worst < mp.mpf(10)**(-20), 'err %s' % mp.nstr(worst, 3))
# equatorial plane: h_x = 0 ; negative control: the sign (-1)^l of the harmonics omitted
th = mp.pi / 2
hx = sum(abs(mode(a_, r0_, l, mz)['Zinf']) * (harm[(l, mz)](th, deriv=False) - harm[(l, mz)](mp.pi - th, deriv=False)) for (l, mz) in modes12)
check('1.2 h_x = 0 in the equatorial plane', abs(hx) < mp.mpf(10)**(-22))
th, phi = mp.mpf('1.3'), mp.mpf('2.1')
wrong = 0; right = 0
for (l, mz) in modes12:
    d = mode(a_, r0_, l, mz); dm = mode(a_, r0_, l, -mz)
    right += dm['Zinf'] * harm[(l, -mz)](th, deriv=False) - mp.conj(d['Zinf']) * harm[(l, mz)](mp.pi - th, deriv=False)
    wrong += abs(dm['Zinf'] * harm[(l, -mz)](th, deriv=False) - mp.conj(d['Zinf']) * harm[(l, mz)](th, deriv=False))
negative('1.2 term (l,-m) = conj(Z) S(theta) [instead of S(pi-theta)] is wrong', abs(right) < mp.mpf(10)**(-22) and wrong > mp.mpf(10)**(-6))

# 1.3 behaviour at the poles: S_{lm} ~ theta^{|m-2|} at 0 and (pi-theta)^{|m+2|} at pi (s = -2)
for (l, mz) in ((2, 2), (3, 2), (2, 1), (3, 3), (4, 4), (2, -2), (3, -1)):
    _, S = swsh(-2, l, mz, mp.mpf('0.3') * (1 if mz > 0 else -1))
    e0 = mp.log(abs(S(mp.mpf('1e-4'), deriv=False) / S(mp.mpf('1e-5'), deriv=False))) / mp.log(10)
    e1 = mp.log(abs(S(mp.pi - mp.mpf('1e-4'), deriv=False) / S(mp.pi - mp.mpf('1e-5'), deriv=False))) / mp.log(10)
    check('1.3 exponents at the poles, l=%d m=%d: %s, %s' % (l, mz, mp.nstr(e0, 6), mp.nstr(e1, 6)),
          abs(e0 - abs(mz - 2)) < mp.mpf('1e-6') and abs(e1 - abs(mz + 2)) < mp.mpf('1e-6'))
_, S22k = swsh(-2, 2, 2, mp.mpf('0.3'))
check('1.3 S_{l2}(0) != 0 (value %s) ' % mp.nstr(S22k(mp.mpf('1e-12'), deriv=False), 8), abs(S22k(mp.mpf('1e-12'), deriv=False)) > 1)

# 1.4 a = 0: S_22 = sqrt(5/32) (1 + cos theta)^2 and the two combinations
_, S22 = swsh(-2, 2, 2, mp.mpf(0))
for th in (mp.mpf('0.2'), mp.mpf('1.0'), mp.mpf('2.9')):
    s1 = S22(th, deriv=False); s2 = S22(mp.pi - th, deriv=False)
    check('1.4 S_22 (a=0) and its symmetric / antisymmetric parts at theta=%s' % mp.nstr(th, 2),
          abs(s1 - mp.sqrt(mp.mpf(5) / 32) * (1 + mp.cos(th))**2) < mp.mpf(10)**(-22)
          and abs(s1 + s2 - mp.sqrt(mp.mpf(5) / 8) * (1 + mp.cos(th)**2)) < mp.mpf(10)**(-22)
          and abs(s1 - s2 - mp.sqrt(mp.mpf(5) / 2) * mp.cos(th)) < mp.mpf(10)**(-22))

# 1.5 Newtonian limit of the quadrupole amplitude (Table t:rec:Z22_Newton)
table = {10: ('0.9159', '2.8752'), 100: ('0.9806', '3.1189'), 1000: ('0.9976', '3.1404'), 10000: ('0.9998', '3.1415')}
prev = 0
for r0, (tr_, tp_) in table.items():
    zi, _ = amplitudes(mp.mpf(0), mp.mpf(r0), 2, 2)
    Om_ = mp.mpf(r0)**(-1.5)
    ratio = abs(zi) / (8 * mp.sqrt(mp.mpf(2) / 5) * r0**2 * Om_**4)
    check('1.5 r0=%d: |Z22|/(8 sqrt(2/5) r0^2 Omega^4) = %s, arg = %s' % (r0, mp.nstr(ratio, 8), mp.nstr(mp.arg(zi), 8)),
          abs(ratio - mp.mpf(tr_)) < mp.mpf('6e-5') and abs(mp.arg(zi) - mp.mpf(tp_)) < mp.mpf('6e-5') and ratio > prev)
    prev = ratio
check('1.5 ratio -> 1 and phase -> pi (r0 = 10^4)', abs(prev - 1) < mp.mpf('3e-4') and abs(mp.arg(zi) - mp.pi) < mp.mpf('1e-4'))
# coefficient of the first correction: 1 - ratio ~ (107/42) v^2 - 2 pi v^3 + ... (known post-Newtonian expansion; indication only)
v2 = mp.mpf(1) / 10000
print('     (1 - ratio)/v^2 at r0 = 10^4: %s   [107/42 = %s]' % (mp.nstr((1 - prev) / v2, 6), mp.nstr(mp.mpf(107) / 42, 6)))
negative('1.5 the Newtonian amplitude with the factor 8 sqrt(2/5) replaced by 8 sqrt(1/5) is wrong', abs(prev * mp.sqrt(2) - 1) > mp.mpf('0.4'))

# 1.6 angular distribution (e:rec:dE_dOmega): integral over the sphere = sum of |Z|^2/(m^2 Omega^2); independence of u
def dE(th, phi):
    tot = 0
    for (l, mz) in modes12:
        for s_ in (1, -1):
            d = mode(a_, r0_, l, s_ * mz)
            tot += d['Zinf'] / (s_ * mz * Om) * harm[(l, s_ * mz)](th, deriv=False) * mp.exp(j * s_ * mz * phi)
    return abs(tot)**2 / (4 * mp.pi)
mp.mp.dps = 15
nphi = 16
def ring(th, shift):
    return sum(dE(th, 2 * mp.pi * i / nphi + shift) for i in range(nphi)) * 2 * mp.pi / nphi
tot1 = mp.quad(lambda th: ring(th, 0) * mp.sin(th), [0, mp.pi / 2, mp.pi], maxdegree=5)
mp.mp.dps = 28
exact = sum(2 * mode(a_, r0_, l, mz)['Einf'] for (l, mz) in modes12)
check('1.6 integral of (e:rec:dE_dOmega) over the sphere = sum over the modes (7 pairs, a=0.9, r0=6)', rel(tot1, exact) < mp.mpf('1e-10'), 'rel. err %s' % mp.nstr(rel(tot1, exact), 3))
r1 = ring(mp.mpf('1.1'), 0); r2 = ring(mp.mpf('1.1'), mp.mpf('0.777'))
check('1.6 the integral over phi does not depend on u (shift of phi - Omega u)', rel(r1, r2) < mp.mpf('1e-12'))
negative('1.6 the power per unit solid angle itself depends on phi - Omega u', rel(dE(mp.mpf('1.1'), 0), dE(mp.mpf('1.1'), mp.mpf('0.777'))) > mp.mpf('1e-2'))
# average over phi - Omega u: (e:rec:dE_dOmega_avg)
th = mp.mpf('1.1')
avg = 0
for mzz in sorted({mz for (_, mz) in modes12}):
    for s_ in (1, -1):
        avg += abs(sum(mode(a_, r0_, l, s_ * mz)['Zinf'] / (s_ * mz * Om) * harm[(l, s_ * mz)](th, deriv=False) for (l, mz) in modes12 if mz == mzz))**2 / (4 * mp.pi)
check('1.6 (e:rec:dE_dOmega_avg) = mean of (e:rec:dE_dOmega) over phi', rel(avg, r1 / (2 * mp.pi)) < mp.mpf('1e-12'))

# 1.7 Example x:rec:Edot_Schw (a = 0, r0 = 10)
ex = {(2, 1): '1.932e-7', (2, 2): '5.369e-5', (3, 1): '5.715e-10', (3, 2): '4.796e-8', (3, 3): '6.426e-6', (4, 1): '1.458e-13',
      (4, 2): '5.262e-10', (4, 3): '8.779e-9', (4, 4): '9.540e-7', (5, 1): '2.368e-16', (5, 2): '3.819e-13', (5, 3): '1.829e-10',
      (5, 4): '1.492e-9', (5, 5): '1.524e-7'}
ok = all(rel(2 * mode('0', '10', l, mz)['Einf'], mp.mpf(v)) < mp.mpf('5.1e-4') for (l, mz), v in ex.items())      # four significant digits
check('1.7 table of the contributions of the modes l <= 5 (a=0, r0=10)', ok)
d22 = mode('0', '10', 2, 2)
check('1.7 contribution (2,+-2) = |Z22|^2/(4 Omega^2) = 5.368795e-5', rel(2 * d22['Einf'], mp.mpf('5.368795e-5')) < mp.mpf('2e-7')
      and rel(2 * d22['Einf'], abs(d22['Zinf'])**2 / (4 * d22['orb']['Om']**2)) < mp.mpf(10)**(-24))
sums = {2: '5.388112', 3: '6.035573', 4: '6.131899', 6: '6.149856', 8: '6.150358', 13: '6.150373'}
part = {L: fluxes('0', '10', L) for L in sums}
check('1.7 partial sums l <= 2, 3, 4, 6, 8, 13', all(abs(part[L][0] * 10**5 - mp.mpf(v)) < mp.mpf('6e-7') for L, v in sums.items()))
Einf10, EH10 = part[13]
check('1.7 E_infty(a=0, r0=10) = %s  vs Berndtson 6.15037255e-5' % mp.nstr(Einf10, 12), agrees(Einf10, '6.15037255e-5'), 'rel. diff. %s' % mp.nstr(rel(Einf10, mp.mpf('6.15037255e-5')), 3))
check('1.7 shares of (2,2), (3,3), (4,4): 87%, 10%, 1.6%', abs(2 * d22['Einf'] / Einf10 - mp.mpf('0.873')) < mp.mpf('0.001')
      and abs(2 * mode('0', '10', 3, 3)['Einf'] / Einf10 - mp.mpf('0.104')) < mp.mpf('0.001') and abs(2 * mode('0', '10', 4, 4)['Einf'] / Einf10 - mp.mpf('0.0155')) < mp.mpf('0.0005'))
check('1.7 ratio of the contributions of (2,1) and (2,2): 3.6e-3 = 0.036 v^2 ; (3,2) stronger than (3,1)',
      abs(mode('0', '10', 2, 1)['Einf'] / d22['Einf'] - mp.mpf('3.6e-3')) < mp.mpf('5e-5') and mode('0', '10', 3, 2)['Einf'] > 50 * mode('0', '10', 3, 1)['Einf'])
quad = mp.mpf(32) / 5 * 10**4 * mp.mpf(10)**(-9)
check('1.7 quadrupole formula 6.4e-5; E_infty is 3.9% smaller', abs(quad - mp.mpf('6.4e-5')) < mp.mpf(10)**(-20) and abs(1 - Einf10 / quad - mp.mpf('0.039')) < mp.mpf('0.0005'))
byl = [fluxes('0', '10', L)[0] for L in range(1, 10)]          # partial sums l <= 1 (empty), 2, ..., 9
incr = [(byl[i + 1] - byl[i]) / (byl[i] - byl[i - 1]) for i in range(1, 8)]
check('1.7 ratios of the contributions of successive multipole orders l = 3/2, ..., 9/8: %s (between 0.12 and 0.17)' % ', '.join(mp.nstr(x, 3) for x in incr),
      abs(incr[0] - mp.mpf('0.120')) < mp.mpf('0.001') and all(mp.mpf('0.119') < x < mp.mpf('0.175') for x in incr) and all(incr[i + 1] > incr[i] for i in range(6)))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

print('=' * 100)
print('Part 2: absorption by the black hole (Sec. 10.8.4)')
print('=' * 100)

# 2.1 linear system of the proof of Property rec:Psi0_particle
X, Xt, D_, mw, N_, Z_, R_ = sp.symbols('X Xt D mw N Z R')
for sg in (1, -1):
    sol = sp.solve([D_ / 4 * X + 3 * sp.I * mw * Xt - N_ * Z_ * R_, D_ / 4 * Xt + 3 * sp.I * mw * X - sg * N_ * Z_ * R_], [X, Xt], dict=True)[0]
    check('2.1 solution of the system (e:rec:system_X_1)-(e:rec:system_X_2), varsigma = %+d' % sg,
          sp.simplify(sol[X] - 4 * N_ * Z_ * R_ / (D_ + 12 * sp.I * mw * sg)) == 0 and sp.simplify(sol[Xt] - sg * sol[X]) == 0)
kk, kp, rp_, w_ = sp.symbols('k kappa r_p omega', positive=True)
Nsym = 16 * (2 * rp_)**4 * kk * (kk + 2 * sp.I * kp) * (kk**2 + kp**2)
check('2.1 |N|^2 = 256 (2 m r_+)^8 k^2 (k^2 + 4 kappa^2)(k^2 + kappa^2)^2',
      sp.simplify(sp.expand(Nsym * sp.conjugate(Nsym)) - 256 * (2 * rp_)**8 * kk**2 * (kk**2 + 4 * kp**2) * (kk**2 + kp**2)**2) == 0)
Cs = sp.symbols('C', positive=True)
lhs = w_ * 16 * 256 * (2 * rp_)**8 * kk**2 * (kk**2 + 4 * kp**2) * (kk**2 + kp**2)**2 / (32 * (2 * rp_)**3 * kk * (kk**2 + kp**2) * Cs)
rhs = 128 * (2 * rp_)**5 * w_ * kk * (kk**2 + kp**2) * (kk**2 + 4 * kp**2) / Cs
check('2.1 coefficient of |Z^H|^2 in (e:rec:Edot_H)', sp.simplify(lhs - rhs) == 0)
eps_ = kp / 2
alpha = 256 * (2 * rp_)**5 * kk * (kk**2 + 4 * eps_**2) * (kk**2 + 16 * eps_**2) * w_**3 / Cs
check('2.1 dictionary with the literature: alpha/(2 omega^2) = coefficient of (e:rec:Edot_H), epsilon = kappa/2', sp.simplify(alpha / (2 * w_**2) - rhs) == 0)
negative('2.1 with epsilon = kappa the coefficients differ', sp.simplify(alpha.subs(kp, 2 * kp) / (2 * w_**2) - rhs) != 0)

# 2.2 Starobinsky constants: D^2 from (e:teu:Starobinsky_D), |C_lm|^2 = frak C, invariance under (omega, m) -> (-omega, -m)
for (a, r0, l, mz, sg) in (('0.9', '6', 2, 2, 1), ('0.9', '6', 3, 2, 1), ('0.5', '8', 4, 1, -1)):
    d = mode(a, r0, l, mz, sg); dm = mode(a, r0, l, -mz, sg)
    aw = d['orb']['a'] * d['w']; lb = d['lam']
    D2 = lb**2 * (lb + 2)**2 - 8 * lb * (aw * (aw - mz) * (5 * lb + 6) - 12 * aw**2) + 144 * aw**2 * (aw - mz)**2
    Clm = d['Dang'] + (-1)**(l + mz) * 12 * j * d['w']
    check('2.2 D^2 > 0, |C_lm|^2 = frak C, invariance under m -> -m  (a=%s r0=%s l=%d m=%d)' % (a, r0, l, mz),
          D2 > 0 and rel(D2, d['Dang']**2) < mp.mpf(10)**(-22) and rel(abs(Clm)**2, d['C']) < mp.mpf(10)**(-24)
          and rel(dm['C'], d['C']) < mp.mpf(10)**(-22) and rel(dm['lam'], d['lam']) < mp.mpf(10)**(-22))

# 2.3 DIRECT computation of the amplitudes of Psi_0 (spin weight +2), without the Teukolsky-Starobinsky relation.
# I_2[R] := < Delta^2 T_2 , R > = -4 pi < rho^2 That^[2] , Delta^2 R S_2 sin(theta) >, with the source (e:rec:source_p2);
# transposition (Lemma rec:adjoint_DL): two operators in each term, hence no change of sign,
#   L_{-1}^+ L_0^+ -> L_1^- L_2^- ,  D_0^+ g L_{-1}^+ -> L_2^- g D_0^- ,  L_{-1}^+ g D_0^+ -> D_0^- g L_2^- ,  D_0^+ D_0^+ -> D_0^- D_0^- .
r, th, a, w, mz_ = sp.symbols('r theta a omega m')
Rf = sp.Function('R')(r); Sf = sp.Function('S')(th)
Dl = r**2 - 2 * r + a**2; K = (r**2 + a**2) * w - a * mz_; Q = a * w * sp.sin(th) - mz_ / sp.sin(th)
z = r - sp.I * a * sp.cos(th); zb = r + sp.I * a * sp.cos(th)
def Dop(n, f, sg): return sp.diff(f, r) - sg * sp.I * K / Dl * f + n * sp.diff(Dl, r) / Dl * f          # D_n^{sg}
def Lop(n, f, sg): return sp.diff(f, th) + sg * Q * f + n * sp.cos(th) / sp.sin(th) * f                # L_n^{sg}
F = Dl**2 * Rf * Sf / z**3
g = z**4 / zb**2
A_ll = -(1 / zb) * Lop(1, z**4 * Lop(2, F, -1), -1)
A_lm = sp.sqrt(2) * zb**2 * (Lop(2, g * Dop(0, F, -1), -1) + Dop(0, g * Lop(2, F, -1), -1))
A_mm = -2 * zb * Dop(0, z**4 * Dop(0, F, -1), -1)
R0, R1, R2, S0, S1, S2 = sp.symbols('R0 R1 R2 S0 S1 S2')
def red(e):
    e = e.subs(sp.Derivative(Rf, (r, 2)), R2).subs(sp.Derivative(Rf, r), R1).subs(Rf, R0)
    e = e.subs(sp.Derivative(Sf, (th, 2)), S2).subs(sp.Derivative(Sf, th), S1).subs(Sf, S0)
    return e.subs(th, sp.pi / 2)
fA = [sp.lambdify((r, a, w, mz_, R0, R1, R2, S0, S1, S2), red(e), 'mpmath') for e in (A_ll, A_lm, A_mm)]


def amp_plus2(av, r0, l, m_, sign=1):
    """Amplitudes (2Z^infty, 2Z^H) of the mode (l, m_) of Psi_0, from the radial equation of spin weight +2 with its source."""
    orb_ = orbit(mp.mpf(av), mp.mpf(r0), sign); av = orb_['a']; r0 = orb_['r0']; ut = orb_['ut']; sig = orb_['sig']; vp = orb_['vp']
    ww = m_ * orb_['Om']; c = av * ww
    A, Sfun = swsh(2, l, m_, c); lam2 = A - 2 * av * m_ * ww + c * c
    s0, s1 = Sfun(mp.pi / 2); s2 = mp.diff(lambda t: Sfun(t)[1], mp.pi / 2)
    (Rin, dRin), (Rup, dRup), W = radial(av, ww, m_, lam2, r0, s=2)
    D0 = r0 * r0 - 2 * r0 + av * av; Kv = (r0 * r0 + av * av) * ww - av * m_
    def d2(Rv, dRv):          # R'' from the homogeneous equation of spin weight +2
        return -(3 * (2 * r0 - 2) * D0 * dRv + (Kv**2 - 4 * j * (r0 - 1) * Kv + D0 * (8 * j * ww * r0 - lam2)) * Rv) / D0**2
    ul = -sig * ut; um = j * vp * ut / (mp.sqrt(2) * r0)                  # u_l and u_m = conj(u_mbar) (Lemma rec:u_tetrad)
    pref = 1 / (2 * mp.pi * ut * r0**2)
    Cll, Clm, Cmm = pref * ul * ul, pref * ul * um, pref * um * um
    def I2(Rv, dRv):
        args = (r0, av, ww, m_, Rv, dRv, d2(Rv, dRv), s0, s1, s2)
        return -4 * mp.pi * (Cll * fA[0](*args) + Clm * fA[1](*args) + Cmm * fA[2](*args))
    return I2(Rin, dRin) / W, I2(Rup, dRup) / W, lam2


# (the orbits a = 0.9, r0 = 1.65 lie inside the corotation radius r_co = 1.738: Omega > Omega_H)
cases = (('0', '10', 2, 2, 1), ('0.9', '6', 2, 2, 1), ('0.9', '6', 3, 2, 1), ('0.9', '6', 3, -2, 1), ('0.5', '8', 4, 1, -1),
         ('0.9', '2', 2, 1, 1), ('0.7', '5', 5, 4, 1), ('0.99', '1.6', 3, 3, 1), ('0.9', '1.65', 2, 2, 1), ('0.9', '1.65', 3, 2, 1))
store = {}
for (av, r0, l, m_, sg) in cases:
    d = mode(av, r0, l, m_, sg)
    Zi2, Zh2, lam2 = amp_plus2(av, r0, l, m_, sg)
    store[(av, r0, l, m_, sg)] = (Zi2, Zh2)
    Clm = d['Dang'] + (-1)**(l + m_) * 12 * j * d['w']
    Nc = 16 * (2 * d['rp'])**4 * d['k'] * (d['k'] + 2 * j * d['kap']) * (d['k']**2 + d['kap']**2)
    eH = rel(Zh2, 4 * Nc * d['ZH'] / Clm); eI = rel(Zi2, mp.conj(Clm) * d['Zinf'] / (4 * d['w']**4))
    WORST23 = max(globals().get('WORST23', 0), eH, eI)
    check('2.3 direct amplitudes of Psi_0 vs (e:rec:Z_plus2): a=%s r0=%s l=%d m=%d %s' % (av, r0, l, m_, 'retrograde' if sg < 0 else 'prograde'),
          eH < mp.mpf(10)**(-22) and eI < mp.mpf(10)**(-22) and abs(lam2 + 4 - d['lam']) < mp.mpf(10)**(-20), 'rel. err %s (horizon), %s (infinity)' % (mp.nstr(eH, 3), mp.nstr(eI, 3)))
    if (l + m_) % 2 == 1 or l == 2 and m_ == 2 and av == '0.9':
        Cw = d['Dang'] - (-1)**(l + m_) * 12 * j * d['w']
        negative('2.3 the other complex Starobinsky constant (sign -(-1)^(l+m)) is excluded', rel(Zh2, 4 * Nc * d['ZH'] / Cw) > mp.mpf('1e-3'),
                 'rel. diff. %s' % mp.nstr(rel(Zh2, 4 * Nc * d['ZH'] / Cw), 3))
print('     largest relative difference in 2.3: %s' % mp.nstr(WORST23, 3))
d = mode('0.9', '6', 2, 2)
Zi2, Zh2 = store[('0.9', '6', 2, 2, 1)]
Nc = 16 * (2 * d['rp'])**4 * d['k'] * (d['k'] + 2 * j * d['kap']) * (d['k']**2 + d['kap']**2)
negative('2.3 with N replaced by its complex conjugate the relation fails', rel(Zh2, 4 * mp.conj(Nc) * d['ZH'] / (d['Dang'] + 12 * j * d['w'])) > mp.mpf('1e-2'))
negative('2.3 with the real Starobinsky constant sqrt(frak C) the relation fails', rel(Zh2, 4 * Nc * d['ZH'] / mp.sqrt(d['C'])) > mp.mpf('1e-3'))
# 2.4 symmetry of the amplitudes of Psi_0
a1 = store[('0.9', '6', 3, 2, 1)]; a2 = store[('0.9', '6', 3, -2, 1)]
check('2.4 2Z_{l,-m} = (-1)^l conj(2Z_{lm}) for both amplitudes (direct computation, l=3, m=2)',
      rel(a2[0], -mp.conj(a1[0])) < mp.mpf(10)**(-22) and rel(a2[1], -mp.conj(a1[1])) < mp.mpf(10)**(-22))
# flux through the horizon from the direct amplitudes of Psi_0 and (e:rec:P_hole_A)
for key in (('0.9', '6', 2, 2, 1), ('0.5', '8', 4, 1, -1), ('0.99', '1.6', 3, 3, 1), ('0.9', '1.65', 2, 2, 1)):
    d = mode(*key)
    P = d['w'] * abs(store[key][1])**2 / (32 * (2 * d['rp'])**3 * d['k'] * (d['k']**2 + d['kap']**2))
    check('2.4 (e:rec:P_hole_A) with the direct amplitude = term of (e:rec:Edot_H)  %s' % (key,), rel(P, d['EH']) < mp.mpf(10)**(-21))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

# 2.5 sign of the absorbed energy; area; corotation
av, rp, kap, OmH = hole('0.9')
rco = (rp**4 / av**2)**(mp.mpf(1) / 3)
check('2.5 a = 0.9: r_+ = 1.4359, Omega_H = 0.3134, r_co = 1.738', abs(rp - mp.mpf('1.4359')) < mp.mpf('5e-5') and abs(OmH - mp.mpf('0.3134')) < mp.mpf('5e-5') and abs(rco - mp.mpf('1.738')) < mp.mpf('5e-4'))
check('2.5 Omega(r_co) = Omega_H', rel(orbit(av, rco)['Om'], OmH) < mp.mpf(10)**(-24))
for (a_s, r0_s, sg, expect) in (('0.9', '6', 1, -1), ('0.9', '10', -1, 1), ('0.9', '1.65', 1, 1), ('0', '8', 1, 1), ('0.5', '3', 1, 1), ('0.5', '5', 1, -1)):
    o = orbit(mp.mpf(a_s), mp.mpf(r0_s), sg)
    _, _, _, OmH_s = hole(a_s)
    terms = [mode(a_s, r0_s, l, mz, sg)['EH'] for l in range(2, 5) for mz in range(1, l + 1)]
    sgn = mp.sign(o['Om'] * (o['Om'] - OmH_s))
    area = (1 - OmH_s / o['Om']) * 2 * sum(terms)
    check('2.5 sign of E_H = sign of Omega (Omega - Omega_H) for each mode: a=%s r0=%s %s -> %+d ; area rate >= 0' % (a_s, r0_s, 'retro' if sg < 0 else 'pro', expect),
          sgn == expect and all(mp.sign(t) == expect for t in terms) and area > 0)
# corotation: E_H/(Omega - Omega_H) is continuous across r_co (the sum over the modes stays bounded), so that E_H -> 0 linearly.
# The function varies rapidly there (r_co is close to the photon orbit): the continuity is tested by the linear decrease of the
# difference between the values at r_co (1 - delta) and r_co (1 + delta) with delta (sum over l <= 4).
def F_co(fac):
    r0c = rco * fac
    o_ = orbit(av, r0c)
    tot = 0
    for l in range(2, 5):
        for mz in range(1, l + 1):
            dd = amplitudes(av, r0c, l, mz, 1, full=True)
            ww = dd['w']; k = ww - mz * OmH
            tot += 2 * 128 * (2 * rp)**5 * ww * k * (k * k + kap * kap) * (k * k + 4 * kap * kap) * abs(dd['ZH'])**2 / starobinsky(dd['lam'], av, ww, mz, 1)
    return tot, tot / (o_['Om'] - OmH)
vals = {dl: (F_co(1 - mp.mpf(dl)), F_co(1 + mp.mpf(dl))) for dl in ('1e-3', '1e-4')}
gap3 = rel(vals['1e-3'][0][1], vals['1e-3'][1][1]); gap4 = rel(vals['1e-4'][0][1], vals['1e-4'][1][1])
check('2.5 corotation (a=0.9): E_H > 0 inside and < 0 outside r_co; E_H/(Omega-Omega_H) = %s, %s at r_co (1 -+ 1e-4); gaps %s (delta=1e-3), %s (delta=1e-4)'
      % (mp.nstr(vals['1e-4'][0][1], 8), mp.nstr(vals['1e-4'][1][1], 8), mp.nstr(gap3, 3), mp.nstr(gap4, 3)),
      vals['1e-3'][0][0] > 0 > vals['1e-3'][1][0] and vals['1e-4'][0][0] > 0 > vals['1e-4'][1][0] and mp.mpf('8') < gap3 / gap4 < mp.mpf('12') and gap4 < mp.mpf('5e-3'))
# the Wronskian has a finite non-zero limit at the corotation radius (Property teu:threshold, point 3)
for (l, mz) in ((2, 2), (3, 3), (2, 1)):
    W1 = amplitudes(av, rco * (1 - mp.mpf('1e-4')), l, mz, 1, full=True)['W']; W2 = amplitudes(av, rco * (1 + mp.mpf('1e-4')), l, mz, 1, full=True)['W']
    check('2.5 corotation: Wronskian continuous and non-zero across r_co, l=%d m=%d: |W| = %s, %s' % (l, mz, mp.nstr(abs(W1), 6), mp.nstr(abs(W2), 6)),
          abs(W1) > mp.mpf('0.5') and rel(W1, W2) < mp.mpf('1e-2'))
check('2.5 corotation: E_H -> 0 linearly (E_H at delta = 1e-4 is ~ 1/10 of E_H at delta = 1e-3 on each side)',
      mp.mpf('0.09') < vals['1e-4'][0][0] / vals['1e-3'][0][0] < mp.mpf('0.11') and mp.mpf('0.09') < vals['1e-4'][1][0] / vals['1e-3'][1][0] < mp.mpf('0.11'))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

# 2.6 Example x:rec:Edot_H, Schwarzschild
d22 = mode('0', '10', 2, 2)
check('2.6 a=0, r0=10, l=m=2: frak C = 576.576, |Z^H|^2 = 3.681271e-7, E_H^(22) = 1.130828e-8',
      rel(d22['C'], mp.mpf('576.576')) < mp.mpf(10)**(-20) and rel(abs(d22['ZH'])**2, mp.mpf('3.681271e-7')) < mp.mpf('5e-7') and rel(2 * d22['EH'], mp.mpf('1.130828e-8')) < mp.mpf('5e-7'))      # seven significant digits
wS = d22['w']
check('2.6 explicit Schwarzschild formula of the example', rel(2 * 128 * 4**5 * wS**2 * (wS**2 + mp.mpf(1) / 16) * (wS**2 + mp.mpf(1) / 4) / d22['C'] * abs(d22['ZH'])**2, 2 * d22['EH']) < mp.mpf(10)**(-24))
check('2.6 other modes: (2,1) 1.2269e-9, (3,3) 4.690e-11, (3,2) 5.76e-12',
      rel(2 * mode('0', '10', 2, 1)['EH'], mp.mpf('1.2269e-9')) < mp.mpf('1e-4') and rel(2 * mode('0', '10', 3, 3)['EH'], mp.mpf('4.690e-11')) < mp.mpf('2e-4')
      and rel(2 * mode('0', '10', 3, 2)['EH'], mp.mpf('5.76e-12')) < mp.mpf('1e-3'))
check('2.6 E_H(a=0, r0=10) = %s vs Berndtson 1.25912942e-8 ; E_H/E_infty = 2.05e-4' % mp.nstr(EH10, 12),
      agrees(EH10, '1.25912942e-8') and abs(EH10 / Einf10 - mp.mpf('2.05e-4')) < mp.mpf('5e-7'))
# Berndtson's table (Regge-Wheeler-Zerilli formalism): E_H for several radii, E_infty for r0 = 6 and 20
bern_H = {'6': '3.06894559e-6', '8': '1.25069497e-7', '20': '1.61665964e-11'}
for r0s, v in bern_H.items():
    eh = fluxes('0', r0s, 8)[1]
    check('2.6 E_H(a=0, r0=%s) = %s vs Berndtson %s (all digits)' % (r0s, mp.nstr(eh, 12), v), agrees(eh, v))
ei20 = fluxes('0', '20', 10)[0]
check('2.6 E_infty(a=0, r0=20) = %s vs Berndtson 1.87145474e-6 (all digits)' % mp.nstr(ei20, 12), agrees(ei20, '1.87145474e-6'))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)
ei6, eh6 = fluxes('0', '6', 17)
check('2.6 E_infty(a=0, r0=6; l <= 17) = %s vs Berndtson 9.37270411e-4 (rel. diff. %s: truncation) ; E_H/E_infty = 3.3e-3' % (mp.nstr(ei6, 12), mp.nstr(rel(ei6, mp.mpf('9.37270411e-4')), 3)),
      agrees(ei6, '9.37270411e-4', units=2.5) and not agrees(ei6, '9.37270411e-4', units=1) and ei6 < mp.mpf('9.37270411e-4') and abs(eh6 / ei6 - mp.mpf('3.3e-3')) < mp.mpf('5e-5'))
print('     elapsed %.0f s' % (time.time() - T0), flush=True)

# 2.7 Example x:rec:Edot_H, Kerr a = 0.9, r0 = 6
o = orbit(mp.mpf('0.9'), mp.mpf(6))
check('2.7 a=0.9, r0=6: Omega = 0.06412 < Omega_H', abs(o['Om'] - mp.mpf('0.06412')) < mp.mpf('5e-6') and o['Om'] < OmH)
eiK, ehK = fluxes('0.9', '6', 15)
check('2.7 E_infty = %s (5.65866e-4), E_H = %s (-4.177363e-6), ratio -7.4e-3' % (mp.nstr(eiK, 10), mp.nstr(ehK, 10)),
      rel(eiK, mp.mpf('5.65866e-4')) < mp.mpf('2e-6') and rel(ehK, mp.mpf('-4.177363e-6')) < mp.mpf('2e-7') and abs(ehK / eiK + mp.mpf('7.4e-3')) < mp.mpf('5e-5'))
check('2.7 convergence in l: E_infty(l<=15) - E_infty(l<=12) relative %s' % mp.nstr(1 - fluxes('0.9', '6', 12)[0] / eiK, 3), abs(1 - fluxes('0.9', '6', 12)[0] / eiK) < mp.mpf('5e-7'))
check('2.7 modes (2,+-2) provide 95% of E_H', abs(2 * mode('0.9', '6', 2, 2)['EH'] / ehK - mp.mpf('0.953')) < mp.mpf('0.002'))
m2 = fluxes('0.9', '6', 15, mz_only=2); m3 = fluxes('0.9', '6', 15, mz_only=3)
check('2.7 harmonics |m| = 2, 3: E_H = %s, %s (text: -3.984624e-6, -1.171066e-7)' % (mp.nstr(m2[1], 8), mp.nstr(m3[1], 8)),
      rel(m2[1], mp.mpf('-3.984624e-6')) < mp.mpf('2e-7') and rel(m3[1], mp.mpf('-1.171066e-7')) < mp.mpf('2e-7'))
# Harms et al., Table 1: E_H per harmonic m (time-domain values) and their quoted relative differences (in %) to the frequency-domain values
harms = {('0.9', '4', 2): ('-5.28423e-05', '4.72e-03'), ('0.9', '6', 2): ('-3.98467e-06', '1.30e-03'), ('0.9', '10', 2): ('-1.19689e-07', '1.36e-03'),
         ('0.9', '6', 3): ('-1.17094e-07', '1.11e-02'), ('0', '6', 2): ('2.62484e-06', '3.91e-03'), ('0', '10', 3): ('4.69154e-11', '1.28e-02')}
for (a_s, r0_s, mz), (v, pc) in harms.items():
    eh = fluxes(a_s, r0_s, mz + 8, mz_only=mz)[1]
    diff = rel(eh, mp.mpf(v)); quoted = mp.mpf(pc) / 100
    check('2.7 Harms et al.: a=%s r0=%s m=%d: E_H = %s vs %s; rel. diff. %s (quoted by the authors: %s)' % (a_s, r0_s, mz, mp.nstr(eh, 8), v, mp.nstr(diff, 3), mp.nstr(quoted, 3)),
          diff < 1.6 * quoted + mp.mpf('5e-6'))
ehw = 2 * sum(mode('0.9', '6', l, 2)['EH'] * (-1) for l in range(2, 11))
negative('2.7 with the opposite sign of the flux the comparison with Harms et al. fails', rel(ehw, mp.mpf('-3.98467e-06')) > 1)

print('=' * 100)
save_cache()
print('%d checks passed, %d negative controls passed, %.0f s' % (NCHK, NNEG, time.time() - T0))
print('ALL CHECKS PASSED')
