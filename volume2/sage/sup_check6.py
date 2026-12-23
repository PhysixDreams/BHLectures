#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "Confinement and instability": checks and data.

 A. symbolic checks (SymPy): the function Xi(r) (called D in the code), the imaginary parts entering the identities of the
    unstable modes, the expansion of the radial equation at infinity, hydrogenic radial functions (equation, normalization,
    behaviour at the origin), algebra of the growth rate (simplification of the matched expression), spin-down formula;
 B. quasi-bound states of the massive scalar field (mpmath, module kg_radial.py): frequencies, sign of the imaginary part,
    comparison with the low-mass formula; growth rate as a function of the mass (figure), most unstable mode for a = 0.99 m;
 C. black-hole bomb: modes of the massless scalar field with a mirror, comparison with ln(1+Z)/(4 r_0*); critical radii and
    derivative of the frequency with respect to the radius of the mirror at the threshold;
 D. numerical verification of the two integral identities (wave-action balance and energy balance) on two computed modes.

Run:  python3 sup_check6.py        (about 30 min)
"""
import os
import time
import sympy as sp
import mpmath as mp
from kg_radial import KG, eigA, eigA_vec, profile, wronskian, bound_state, sweep, refine
from teu_radial import Radial, lambda_true, in_amplitudes

T0 = time.time()


def sci(x, nd=3):
    """LaTeX form of x in scientific notation, with nd decimals."""
    x = mp.mpf(x)
    e = int(mp.floor(mp.log10(abs(x))))
    mant = x / mp.mpf(10)**e
    return "%.*f\\times 10^{%d}" % (nd, float(mant), e)


GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, a, m, rp, mz = sp.symbols('r a m r_p m_z', positive=True)
Delta = r**2 - 2 * m * r + a**2
D = (r**2 + a**2)**2 - a**2 * Delta
assert sp.expand(D - (r**4 + a**2 * r**2 + 2 * m * a**2 * r)) == 0
a2 = 2 * m * rp - rp**2                               # a^2 in terms of r_+
assert sp.expand(D.subs(r, rp).subs(a, sp.sqrt(a2)) - (2 * m * rp)**2) == 0
assert sp.simplify(sp.diff(2 * m * r / D, r) + 2 * m * (3 * r**4 + a**2 * r**2) / D**2) == 0     # d/dr (2mr/D) = -2m(3r^4 + a^2 r^2)/D^2 < 0
w1, w2, s2 = sp.symbols('omega_1 omega_2 sigma_2', real=True)          # omega = omega_1 + i omega_2, sigma_2 = <sin^2(theta)>
om = w1 + sp.I * w2
K = (r**2 + a**2) * om - a * mz
imK2 = sp.im(sp.expand(K**2))
assert sp.expand(imK2 - 2 * ((r**2 + a**2) * w1 - a * mz) * (r**2 + a**2) * w2) == 0
imA = -2 * a**2 * w1 * w2 * (1 - s2)                                    # Im A = -Im(c^2) <cos^2>
imlam = imA + sp.im(sp.expand(a**2 * om**2 - 2 * a * mz * om))
integrand = imK2 / Delta - imlam                                          # Im(K^2/Delta - lambda - mu^2 r^2)
target = 2 * w2 * (w1 * ((r**2 + a**2)**2 / Delta - a**2 * s2) - a * mz * 2 * m * r / Delta)
assert sp.cancel(sp.together(integrand - target)) == 0
print("   A1. D(r) = r^4 + a^2 r^2 + 2 m a^2 r, D(r_+) = (2 m r_+)^2, 2mr/D decreasing; identity for the imaginary parts: OK")

# hydrogenic functions: R'' + (2/r) R' + [-1/(n a0)^2 + 2/(a0 r) - l(l+1)/r^2] R = 0
a0 = sp.Symbol('a_0', positive=True)
for (n, l) in ((1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (4, 2)):
    rho = 2 * r / (n * a0)
    Rnl = 2 / (n**2 * a0**sp.Rational(3, 2)) * sp.sqrt(sp.factorial(n - l - 1) / sp.factorial(n + l)) * rho**l * sp.exp(-rho / 2) * sp.assoc_laguerre(n - l - 1, 2 * l + 1, rho)
    res = sp.diff(Rnl, r, 2) + 2 / r * sp.diff(Rnl, r) + (-1 / (n * a0)**2 + 2 / (a0 * r) - l * (l + 1) / r**2) * Rnl
    assert sp.simplify(res / Rnl) == 0
    assert sp.simplify(sp.integrate(Rnl**2 * r**2, (r, 0, sp.oo)) - 1) == 0
    N2 = sp.limit(Rnl / r**l, r, 0)**2
    N2f = 4 / (n**4 * a0**3) * (2 / (n * a0))**(2 * l) * sp.factorial(n + l) / (sp.factorial(n - l - 1) * sp.factorial(2 * l + 1)**2)
    assert sp.simplify(N2 - N2f) == 0
print("   A2. hydrogenic radial functions: equation, normalization, coefficient of r^l at the origin: OK")

# growth rate: omega_I = -(q/2) d^(2l+1) N^2 (l!)^2 prod (j^2 + 4 q^2) / (mu [(2l)!]^2) = -q mu C_nl (m mu)^(2l+3) (d mu)^(2l+1) prod
q, d, mu = sp.symbols('q d mu', positive=True)
for (n, l) in ((2, 1), (3, 1), (3, 2), (4, 3), (1, 0)):
    N2 = 4 / (n**4 * a0**3) * (2 / (n * a0))**(2 * l) * sp.factorial(n + l) / (sp.factorial(n - l - 1) * sp.factorial(2 * l + 1)**2)
    N2 = N2.subs(a0, 1 / (m * mu**2))
    pr = sp.prod([j**2 + 4 * q**2 for j in range(1, l + 1)])
    wI = -(q / 2) * d**(2 * l + 1) * N2 * sp.factorial(l)**2 * pr / (mu * sp.factorial(2 * l)**2)
    Cnl = sp.Integer(2)**(2 * l + 1) * sp.factorial(n + l) / (n**(2 * l + 4) * sp.factorial(n - l - 1)) * (sp.factorial(l) / (sp.factorial(2 * l) * sp.factorial(2 * l + 1)))**2
    assert sp.simplify(wI + q * mu * Cnl * (m * mu)**(2 * l + 3) * (d * mu)**(2 * l + 1) * pr) == 0
    if (n, l) == (2, 1):
        assert Cnl == sp.Rational(1, 192)
        # limit d^2 (1 + 4 q^2) -> 4 m^2 and -q d = a m_az - 2 m r_+ mu (m_az = 1):  mu (m mu)^8 (a/m - 2 mu r_+)/48
        aa = sp.Symbol('a')
        lim = (wI / (q * d**3 * (1 + 4 * q**2))) * (-(aa - 2 * m * rp * mu)) * 4 * m**2
        assert sp.simplify(lim - mu * (m * mu)**8 * (aa / m - 2 * mu * rp) / 48) == 0
# expansion at infinity of the coefficient of R in R'' + (Delta'/Delta) R' + qq R = 0
u, lamb, mus, omg, mzs = sp.symbols('u lambda mu_s omega m_az')
rr = 1 / u
Dl = rr**2 - 2 * m * rr + a**2
Ks = (rr**2 + a**2) * omg - a * mzs
qq = Ks**2 / Dl**2 - (lamb + mus**2 * rr**2) / Dl
ser = sp.series(sp.simplify(qq), u, 0, 3).removeO()
Asym = lamb + 2 * a * mzs * omg - a**2 * omg**2                 # A = lambda + 2 a m_az omega - a^2 omega^2
kap2 = mus**2 - omg**2
target = -kap2 + 2 * m * (2 * omg**2 - mus**2) * u - (Asym - 4 * m**2 * (3 * omg**2 - mus**2) - a**2 * kap2) * u**2
assert sp.expand(ser - target) == 0
pser = sp.series((2 * rr - 2 * m) / Dl, u, 0, 3).removeO()              # Delta'/Delta
assert sp.expand(pser - (2 * u + 2 * m * u**2)) == 0
print("   A3. expansion of the radial equation at infinity: -kappa^2 + 2 m (2 omega^2 - mu^2)/r - [A - 4 m^2 (3 omega^2 - mu^2) - a^2 kappa^2]/r^2: OK")
print("   A4. growth rate: constant C_nl, C_21 = 1/192, small-mass limit mu (m mu)^8 (a/m - 2 mu r_+)/48: OK")
# spin-down: delta(Omega_H)/Omega_H = [delta J/J - (2 + s) delta M/M]/s, s = sqrt(1 - J^2/M^4); M/(Omega_H J) = 2 (1 + s) M^2/a^2
Js, Ms, dJs, dMs = sp.symbols('J M dJ dM', positive=True)
ss = sp.sqrt(1 - Js**2 / Ms**4)
OmHs = Js / (2 * Ms**3 * (1 + ss))
assert sp.simplify((Js / Ms) / (2 * Ms * (Ms + sp.sqrt(Ms**2 - (Js / Ms)**2))) - OmHs) == 0                  # = a/(2 m r_+)
assert sp.simplify((sp.diff(OmHs, Js) * dJs + sp.diff(OmHs, Ms) * dMs) / OmHs - (dJs / Js - (2 + ss) * dMs / Ms) / ss) == 0
assert sp.simplify(Ms / (OmHs * Js) - 2 * (1 + ss) * Ms**2 / (Js / Ms)**2) == 0
print("   A5. variation of Omega_H along the Kerr family (spin-down formula): OK")
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("B. quasi-bound states of the massive scalar field (m = 1)")
mp.mp.dps = 40
j = mp.mpc(0, 1)


def low_mass_formula(av, l, mzv, n, muv, wR):
    av, muv = mp.mpf(av), mp.mpf(muv)
    rpv, rmv = 1 + mp.sqrt(1 - av**2), 1 - mp.sqrt(1 - av**2)
    dv = rpv - rmv
    qv = (2 * rpv * wR - av * mzv) / dv
    Cnl = mp.mpf(2)**(2 * l + 1) * mp.factorial(n + l) / (mp.mpf(n)**(2 * l + 4) * mp.factorial(n - l - 1)) * (mp.factorial(l) / (mp.factorial(2 * l) * mp.factorial(2 * l + 1)))**2
    pr = mp.mpf(1)
    for jj in range(1, l + 1):
        pr *= jj**2 + 4 * qv**2
    return -qv * muv * Cnl * muv**(2 * l + 3) * (dv * muv)**(2 * l + 1) * pr


# asymptotic exponent at infinity: sigma = -1 + m (2 omega^2 - mu^2)/kappa
eq = KG('0.8', 1, mp.mpc('0.19', '0.001'), mp.mpc('2.01', '0.002'), '0.2')
_, _, kap, sig = eq.at_infinity(mp.mpf(3000))
assert abs(sig - (-1 + (2 * eq.w**2 - eq.mu**2) / kap)) < mp.mpf(10)**(-30) and mp.re(kap) > 0

CASES = (('0.9', 1, 1, 2, '0.2'), ('0.9', 1, 1, 2, '0.1'), ('0.9', 1, 1, 2, '0.05'), ('0.9', 1, 1, 2, '0.025'), ('0.9', 1, 1, 2, '0.0125'),
         ('0.9', 1, -1, 2, '0.1'), ('0.9', 1, -1, 2, '0.05'), ('0', 1, 1, 2, '0.05'), ('0.9', 1, 1, 3, '0.1'), ('0.9', 2, 2, 3, '0.2'))
rows, ratio = [], {}
for (av, l, mzv, n, muv) in CASES:
    wq = bound_state(av, l, mzv, muv, n)
    am = mp.mpf(av)
    OmH = am / (2 * (1 + mp.sqrt(1 - am**2)))
    # unstable iff the real part lies in the superradiant band
    assert (mp.im(wq) > 0) == (0 < mp.re(wq) / mzv < OmH if am > 0 else False)
    rt = mp.im(wq) / low_mass_formula(av, l, mzv, n, muv, mp.re(wq))
    ratio[(av, l, mzv, n, muv)] = rt
    hyd = (mp.re(wq) / mp.mpf(muv) - 1) / (-mp.mpf(muv)**2 / (2 * n**2))
    rows.append((av, l, mzv, n, muv, wq, rt))
    print("   a/m = %-3s, l = %d, m_az = %2d, n = %d, m mu = %-5s: omega = %s + %s i,  Im/formula = %s,  (Re/mu - 1)/(-alpha^2/2n^2) = %s  (%d s)"
          % (av, l, mzv, n, muv, mp.nstr(mp.re(wq), 12), mp.nstr(mp.im(wq), 6), mp.nstr(rt, 5), mp.nstr(hyd, 5), time.time() - T0))
    assert abs(hyd - 1) < 6 * mp.mpf(muv)
assert abs(ratio[('0.9', 1, 1, 2, '0.1')] - 1) < 0.1 and abs(ratio[('0.9', 1, 1, 2, '0.05')] - 1) < 0.1 and abs(ratio[('0.9', 1, 1, 2, '0.025')] - 1) < 0.08
assert abs(ratio[('0.9', 1, 1, 2, '0.0125')] - 1) < 0.05          # the ratio tends to 1 (a coefficient twice as large would give 1/2)
assert abs(ratio[('0.9', 1, -1, 2, '0.05')] - 1) < abs(ratio[('0.9', 1, -1, 2, '0.1')] - 1) < 1.1 and abs(ratio[('0.9', 1, -1, 2, '0.05')] - 1) < 0.4
assert abs(ratio[('0', 1, 1, 2, '0.05')] - 1) < 0.12
with open(os.path.join(GEN, 'sup_bound_table.tex'), 'w') as fh:
    for (av, l, mzv, n, muv, wq, rt) in rows:
        fh.write("$%s$ & $%d$ & $%d$ & $%d$ & $%s$ & $%.8f$ & $%s$ & $%.3f$ \\\\\n" % (av, l, mzv, n, muv, float(mp.re(wq)), sci(mp.im(wq)), float(rt)))
    fh.write("\\hline\n")

# growth rate as a function of the mass, l = m_az = 1, n = 2 (figure), and most unstable mode for a = 0.99 m
mp.mp.dps = 28
SWEEPS = (('0.99', ['0.10', '0.14', '0.18', '0.22', '0.26', '0.30', '0.33', '0.36', '0.38', '0.40', '0.41', '0.42', '0.43', '0.435', '0.44', '0.445', '0.45']),
          ('0.9', ['0.10', '0.13', '0.16', '0.19', '0.22', '0.24', '0.26', '0.28', '0.29', '0.30', '0.31', '0.315', '0.32']),
          ('0.7', ['0.08', '0.10', '0.12', '0.14', '0.16', '0.17', '0.18', '0.19', '0.20', '0.204', '0.21']))
curves = {}
for av, mus in SWEEPS:
    res = sweep(av, 1, 1, 2, mus)
    curves[av] = res
    am = mp.mpf(av)
    OmH = am / (2 * (1 + mp.sqrt(1 - am**2)))
    for mu_, wq in res:
        assert (mp.im(wq) > 0) == (mp.re(wq) < OmH)          # unstable iff superradiant
    imax = max(range(len(res)), key=lambda i: mp.im(res[i][1]))
    print("   a/m = %-4s: %d values of m mu, largest growth rate on the grid: m omega_I = %s at m mu = %s (omega_R/Omega_H = %s); first damped value: m mu = %s  (%d s)"
          % (av, len(res), mp.nstr(mp.im(res[imax][1]), 5), mp.nstr(res[imax][0], 4), mp.nstr(mp.re(res[imax][1]) / OmH, 4),
             mp.nstr([mu_ for mu_, wq in res if mp.im(wq) < 0][0], 4), time.time() - T0))
# ratio of the exact growth rate to the low-mass formula (q evaluated with the numerical omega_R) at the maximum of each curve
for av, lo, hi in (('0.7', 1.7, 2.0), ('0.9', 3.3, 3.5), ('0.99', 13.0, 13.8)):
    mu_, wq = max(curves[av], key=lambda t: mp.im(t[1]))
    rt = mp.im(wq) / low_mass_formula(av, 1, 1, 2, mu_, mp.re(wq))
    print("   a/m = %-4s: exact rate / low-mass formula at the maximum (m mu = %s): %s" % (av, mp.nstr(mu_, 4), mp.nstr(rt, 4)))
    assert lo < rt < hi
# a level of larger m_az is still unstable beyond the threshold of the level (2,1,1): a = 0.7 m, m mu = 0.21
w211 = dict((mp.nstr(mu_, 5), wq) for mu_, wq in curves['0.7'])['0.21']
mp.mp.dps = 40
w322 = bound_state('0.7', 2, 2, '0.21', 3)
mp.mp.dps = 28
print("   a/m = 0.7, m mu = 0.21: level (2,1,1): omega_I = %s; level (3,2,2): omega = %s + %s i" % (mp.nstr(mp.im(w211), 4), mp.nstr(mp.re(w322), 10), mp.nstr(mp.im(w322), 4)))
assert abs(mp.im(w211) + mp.mpf('2.87e-10')) < mp.mpf('1e-12') and abs(mp.im(w322) - mp.mpf('1.47e-14')) < mp.mpf('2e-16') and mp.re(w322) < 2 * mp.mpf('0.7') / (2 * (1 + mp.sqrt(mp.mpf('0.51'))))
r99 = dict((mp.nstr(mu_, 5), wq) for mu_, wq in curves['0.99'])
assert abs(mp.im(r99['0.42']) - mp.mpf('1.504e-7')) < mp.mpf('2e-10')            # maximum on the grid, cf. Dolan (2007)
assert mp.im(r99['0.42']) > mp.im(r99['0.41']) and mp.im(r99['0.42']) > mp.im(r99['0.43'])
r90 = dict((mp.nstr(mu_, 5), wq) for mu_, wq in curves['0.9'])
assert abs(r90['0.1'] - rows[1][5]) < mp.mpf(10)**(-20)                          # sweep versus bound_state (same set-up)
# independent set-up (matching radius 89 m instead of 12 m, different starting radius and steps) for m mu = 0.3
w30 = refine('0.9', 1, 1, mp.mpf('0.3'), r90['0.3'] * (1 + mp.mpf(10)**(-4)), 8 / mp.mpf('0.09'), 100 / mp.sqrt(mp.mpf('0.09') - mp.re(r90['0.3'])**2), mp.mpf(8))
print("   a/m = 0.9, m mu = 0.3: two integration set-ups differ by %s" % mp.nstr(abs(w30 - r90['0.3']), 3))
assert abs(w30 - r90['0.3']) < mp.mpf(10)**(-17)
# figure: log10(m omega_I) versus m mu, with the low-mass formula
X0, X1, Y0, Y1, W, H = 0.05, 0.47, -12.0, -6.0, 11.0, 6.5
fx = lambda x: W * (float(x) - X0) / (X1 - X0)
fy = lambda y: H * (float(y) - Y0) / (Y1 - Y0)
with open(os.path.join(GEN, 'sup_bound_fig.tex'), 'w') as fh:
    for av, style in (('0.99', 'thick'), ('0.9', 'thick, blue'), ('0.7', 'thick, red')):
        pts = [(mu_, mp.log10(mp.im(wq))) for mu_, wq in curves[av] if mp.im(wq) > 0 and mp.log10(mp.im(wq)) > Y0]
        fh.write("\\draw[%s] plot[mark=*, mark size=1.2pt] coordinates {%s};\n" % (style, " ".join("(%.3f,%.3f)" % (fx(x), fy(y)) for x, y in pts)))
        # low-mass formula, evaluated with omega = mu (1 - mu^2/8)
        fpts = []
        for i in range(0, 200):
            mu_ = mp.mpf(X0) + (mp.mpf(X1) - X0) * i / 199
            v = low_mass_formula(av, 1, 1, 2, mu_, mu_ * (1 - mu_**2 / 8))
            if v > 0 and Y0 < mp.log10(v) < Y1:
                fpts.append((mu_, mp.log10(v)))
        fh.write("\\draw[%s, thin, dashed] plot coordinates {%s};\n" % (style.replace('thick, ', '').replace('thick', 'black'), " ".join("(%.3f,%.3f)" % (fx(x), fy(y)) for x, y in fpts)))
    fh.write("%% frame: x from %g to %g on %g cm, y = log10 from %g to %g on %g cm\n" % (X0, X1, W, Y0, Y1, H))
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("C. black-hole bomb: massless scalar field, a/m = 0.99, l = m_az = 1, Dirichlet mirror at r_0")
mp.mp.dps = 30
OmH99 = mp.mpf('0.99') / (2 * (1 + mp.sqrt(1 - mp.mpf('0.99')**2)))


def R_at(av, l, mzv, w_, r0):
    av = mp.mpf(av)
    A = eigA(l, mzv, av**2 * w_**2)
    e_ = KG(av, mzv, w_, A + av**2 * w_**2 - 2 * av * mzv * w_, 0)
    return e_.from_horizon(mp.mpf(r0), mp.mpf('1.5'))[0]


def Z_real(av, l, mzv, w_):
    mp.mp.dps = 60
    am = mp.mpf(av)
    rpv = 1 + mp.sqrt(1 - am**2)
    e_ = Radial(0, 1, am, w_, mzv, repr(lambda_true(0, l, mzv, float(am), float(w_))))
    Bi, _ = in_amplitudes(e_)
    z = -(e_.k / w_) * 2 * rpv / abs(Bi)**2
    mp.mp.dps = 30
    return +z


def rstar(av, rr):
    av = mp.mpf(av)
    rpv, rmv = 1 + mp.sqrt(1 - av**2), 1 - mp.sqrt(1 - av**2)
    return rr + 2 * rpv / (rpv - rmv) * mp.log((rr - rpv) / 2) - 2 * rmv / (rpv - rmv) * mp.log((rr - rmv) / 2)


def mirror_mode(r0, w0):
    """Complex zero of omega -> R^{H,in}(r0; omega) by the secant method, from the guess w0."""
    f = lambda w_: R_at('0.99', 1, 1, w_, r0)
    wa, wb = mp.mpc(w0), mp.mpc(w0) + mp.mpc('1e-4', '1e-4')
    fa, fb = f(wa), f(wb)
    for _ in range(40):
        wc = wb - fb * (wb - wa) / (fb - fa)
        if abs(wc - wb) < mp.mpf(10)**(-20):
            return wc
        wa, fa, wb = wb, fb, wc
        fb = f(wb)
    raise RuntimeError("no convergence")


best, nun, ndamp = {}, 0, 0
with open(os.path.join(GEN, 'sup_bomb_table.tex'), 'w') as fh:
    for r0 in (20, 40, 80):
        ws = [mp.mpf('0.05') + mp.mpf(i) * mp.mpf('0.004') for i in range(0, 110)]          # 0.05 <= omega <= 0.486
        vals = [abs(R_at('0.99', 1, 1, w_, r0)) * w_ for w_ in ws]
        mins = [ws[i] for i in range(1, len(ws) - 1) if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]]
        for w0 in mins:
            wc = mirror_mode(r0, w0)
            wR = mp.re(wc)
            Z = Z_real('0.99', 1, 1, wR)
            pred = mp.log(1 + Z) / (4 * rstar('0.99', r0))
            rt = mp.im(wc) / pred
            assert (mp.im(wc) > 0) == (wR < OmH99) and rt > 0          # unstable iff superradiant
            print("   r_0 = %d: omega = %s + %s i, omega_R/(m_az Omega_H) = %s, Z = %s, omega_I/[ln(1+Z)/(4 r_0*)] = %s  (%d s)"
                  % (r0, mp.nstr(wR, 10), mp.nstr(mp.im(wc), 5), mp.nstr(wR / OmH99, 4), mp.nstr(Z, 4), mp.nstr(rt, 4), time.time() - T0))
            if wR < OmH99:
                nun += 1
                best.setdefault(r0, []).append((wR, rt))
                if r0 < 80:
                    fh.write("$%d$ & $%.5f$ & $%.3f$ & $%s$ & $%.3f$ \\\\\n" % (r0, float(wR), float(100 * Z), sci(mp.im(wc)), float(rt)))
            else:
                ndamp += 1
        if r0 < 80:
            fh.write("\\hline\n")
print("   %d unstable modes (all with omega_R < Omega_H), %d damped modes (all with omega_R > Omega_H)" % (nun, ndamp))
# accuracy of the formula: 25 % for r_0 = 20 m, 17 % for r_0 = 40 m, 9 % for r_0 = 80 m
for r0, tol in ((20, 0.25), (40, 0.17), (80, 0.09)):
    print("   r_0 = %d: %d unstable modes, ratios between %s and %s" % (r0, len(best[r0]), mp.nstr(min(rt for wR, rt in best[r0]), 4), mp.nstr(max(rt for wR, rt in best[r0]), 4)))
    assert all(abs(rt - 1) < tol for wR, rt in best[r0])
# balance-law estimate Z/(2 (2 + Z) r_0) against ln(1 + Z)/(4 r_0): same expansion up to the order Z^2
Zs = sp.Symbol('Z')
assert sp.series(Zs / (2 * (2 + Zs)) - sp.log(1 + Zs) / 4, Zs, 0, 3).removeO() == 0

# critical radii: zeros of the solution regular on the horizon at the threshold frequency omega = m_az Omega_H
def threshold_zeros(av, l, mzv, nz):
    am = mp.mpf(av)
    rpv = 1 + mp.sqrt(1 - am**2)
    w_ = mzv * am / (2 * rpv)
    e_ = KG(am, mzv, w_, eigA(l, mzv, am**2 * w_**2) + am**2 * w_**2 - 2 * am * mzv * w_, 0)
    assert abs(e_.from_horizon(mp.mpf(8), mp.mpf(1))[0].imag) < mp.mpf(10)**(-25)          # the threshold solution is real
    f = lambda r_: mp.re(e_.from_horizon(mp.mpf(r_), mp.mpf(1))[0])
    zs, r_ = [], rpv + mp.mpf('0.3')
    fp = f(r_)
    while len(zs) < nz:
        r2 = r_ + mp.mpf('0.4')
        f2 = f(r2)
        if fp * f2 < 0:
            zs.append(mp.findroot(f, (r_, r2), solver='anderson', tol=1e-15))
        r_, fp = r2, f2
    return zs


zc = threshold_zeros('0.99', 1, 1, 3)
print("   critical radii, a/m = 0.99, l = m_az = 1:", ", ".join(mp.nstr(z, 5) for z in zc))
assert [mp.nstr(z, 4) for z in zc] == ['6.561', '12.63', '19.1']
for av, l, mzv, ref in (('0.999', 1, 1, '5.257'), ('0.9', 1, 1, '10.98'), ('0.7', 1, 1, '18.89'), ('0.99', 2, 2, '3.325')):
    z1 = threshold_zeros(av, l, mzv, 1)[0]
    print("   first critical radius, a/m = %s, l = m_az = %d: %s" % (av, l, mp.nstr(z1, 5)))
    assert mp.nstr(z1, 4) == ref
# derivative of the mode frequency with respect to r_0 at the critical radii: - Delta R'^2/(J + 2 i m r_+), J = 2 int e_th R^2 dr
am = mp.mpf('0.99')
rpv, rmv = 1 + mp.sqrt(1 - am**2), 1 - mp.sqrt(1 - am**2)
Ath, cos2 = eigA_vec(1, 1, am**2 * OmH99**2)
eth = KG(am, 1, OmH99, Ath + am**2 * OmH99**2 - 2 * am * OmH99, 0)
eth_dens = lambda r_: OmH99 * ((r_ + rpv) * (r_**2 + am**2) / (r_ - rmv) + 2 * rpv - am**2 * (1 - cos2))
# the two expressions of e(r) at the threshold agree
for r_ in (mp.mpf('1.3'), mp.mpf(5), mp.mpf(30)):
    assert abs(eth_dens(r_) - (OmH99 * ((r_**2 + am**2)**2 / (r_**2 - 2 * r_ + am**2) - am**2 * (1 - cos2)) - 2 * am * r_ / (r_**2 - 2 * r_ + am**2))) < mp.mpf(10)**(-22) * eth_dens(r_)
import numpy as _np
gx, gw = _np.polynomial.legendre.leggauss(16)
y1 = (rpv - rmv) / 2
J_hor = sum(mp.mpf(float(w_)) * y1 / 2 * eth_dens(rpv + y1 / 2 * (1 + mp.mpf(float(x_)))) * mp.re(eth.frobenius(y1 / 2 * (1 + mp.mpf(float(x_))))[0])**2 for x_, w_ in zip(gx, gw))
for rc in zc:
    pts, first, (Rc, dRc) = profile(eth, rpv + y1, rc, mp.mpf(1))
    Jc = 2 * (J_hor + sum(w_ * eth_dens(r_) * mp.re(R_)**2 for r_, w_, R_, dR_ in pts))
    formula = -(rc**2 - 2 * rc + am**2) * mp.re(dRc)**2 / (Jc + 2 * j * rpv)
    hh = mp.mpf(10)**(-4)
    fd = (mirror_mode(rc + hh, OmH99) - mirror_mode(rc - hh, OmH99)) / (2 * hh)
    print("   r_c = %s: J = %s, d omega/d r_0 = %s (formula), %s (finite difference)  (%d s)" % (mp.nstr(rc, 6), mp.nstr(Jc, 6), mp.nstr(formula, 8), mp.nstr(fd, 8), time.time() - T0))
    assert Jc > 0 and mp.im(formula) > 0 and mp.re(formula) < 0 and abs(fd - formula) < mp.mpf(10)**(-8) * abs(formula)
# number of zeros of the threshold solution below r_0 = 20, 40, 80: equal to the number of unstable modes found
pts, first, last = profile(eth, rpv + y1, mp.mpf(80), mp.mpf(1))
vals = [(r_, mp.re(R_)) for r_, w_, R_, dR_ in pts]
zeros = [vals[i][0] for i in range(1, len(vals)) if vals[i - 1][1] * vals[i][1] < 0]
assert mp.re(eth.frobenius(y1)[0]) > 0 and all(mp.re(eth.frobenius(y1 * t / 10)[0]) > 0 for t in range(1, 10))          # no zero close to the horizon
nz = dict((r0, len([z for z in zeros if z < r0])) for r0 in (20, 40, 80))
print("   zeros of the threshold solution below r_0 = 20, 40, 80:", nz[20], nz[40], nz[80], "; unstable modes found:", len(best[20]), len(best[40]), len(best[80]))
assert all(nz[r0] == len(best[r0]) for r0 in (20, 40, 80))
# the fundamental mode crosses the threshold when r_0 crosses the first critical radius
wlo, whi = mirror_mode(mp.mpf('6.2'), OmH99), mirror_mode(mp.mpf('6.9'), OmH99)
print("   r_0 = 6.2: omega = %s + %s i;  r_0 = 6.9: omega = %s + %s i   (Omega_H = %s)"
      % (mp.nstr(mp.re(wlo), 8), mp.nstr(mp.im(wlo), 4), mp.nstr(mp.re(whi), 8), mp.nstr(mp.im(whi), 4), mp.nstr(OmH99, 8)))
assert mp.re(wlo) > OmH99 and mp.im(wlo) < 0 and mp.re(whi) < OmH99 and mp.im(whi) > 0
assert abs(mirror_mode(zc[0], OmH99) - OmH99) < mp.mpf(10)**(-12)                         # real mode at the critical radius
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("D. the two identities of the confined modes, localized on (r_1, r_max), on two computed modes")


def check_identities(name, av, mzv, muv, wq, cos2, A, r1, r2, hmax, closed):
    am, muv = mp.mpf(av), mp.mpf(muv)
    e_ = KG(am, mzv, wq, A + am**2 * wq**2 - 2 * am * mzv * wq, muv)
    pts, (R1, dR1), (R2, dR2) = profile(e_, r1, r2, hmax)
    wR, wI = mp.re(wq), mp.im(wq)
    Dl = lambda r_: r_**2 - 2 * r_ + am**2
    Xi = lambda r_: (r_**2 + am**2)**2 - am**2 * Dl(r_)
    en = lambda r_: wR * ((r_**2 + am**2)**2 / Dl(r_) - am**2 * (1 - cos2)) - 2 * am * mzv * r_ / Dl(r_)
    I_e = sum(w_ * en(r_) * abs(R_)**2 for r_, w_, R_, dR_ in pts)
    I_1 = sum(w_ * (Dl(r_) * abs(dR_)**2 + ((Xi(r_) * abs(wq)**2 - am**2 * mzv**2) / Dl(r_) + muv**2 * r_**2) * abs(R_)**2) for r_, w_, R_, dR_ in pts)
    I_0 = sum(w_ * abs(R_)**2 for r_, w_, R_, dR_ in pts)
    cur1 = Dl(r1) * mp.im(mp.conj(R1) * dR1)
    cur2 = Dl(r2) * mp.im(mp.conj(R2) * dR2)
    # balance law (second identity): 2 omega_I int e |R|^2 = [Delta Im(Rbar R')](r_1)   (outer boundary term: cur2)
    d2 = abs(2 * wI * I_e - (cur1 - cur2)) / abs(cur1)
    # first identity: omega_I int {...} - Im(A wbar) int |R|^2 = Im(wbar Delta Rbar R')(r_1) - (same at r_2)
    b1 = Dl(r1) * mp.im(mp.conj(wq) * mp.conj(R1) * dR1) - Dl(r2) * mp.im(mp.conj(wq) * mp.conj(R2) * dR2)
    d1 = abs(wI * I_1 - mp.im(A * mp.conj(wq)) * I_0 - b1) / abs(b1)
    # limit of the current at the horizon: - 2 m r_+ k |c_H|^2 with c_H = 1
    rpv = 1 + mp.sqrt(1 - am**2)
    rc = cur1 / (-2 * rpv * (wR - mzv * am / (2 * rpv)))
    print("   %s: balance law: relative residual %s; first identity: %s; current at r_1 / (-2 m r_+ k) = 1 + %s; outer boundary term / current: %s  (%d s)"
          % (name, mp.nstr(d2, 3), mp.nstr(d1, 3), mp.nstr(rc - 1, 3), mp.nstr(abs(cur2 / cur1), 3), time.time() - T0))
    assert d2 < mp.mpf(10)**(-9) and d1 < mp.mpf(10)**(-9)
    assert abs(cur2 / cur1) < (mp.mpf(10)**(-12) if closed else mp.mpf(10)**(-15))
    return rc, wI * I_e


mp.mp.dps = 40
# quasi-bound state a = 0.9 m, m mu = 0.2, n = 2, l = m_az = 1; the integrals are truncated at r = 1200 m (relative weight e^{-49})
wq = rows[0][5]
A, cos2 = eigA_vec(1, 1, mp.mpf('0.81') * (wq**2 - mp.mpf('0.04')))
assert abs(mp.im(A) + 2 * mp.mpf('0.81') * mp.re(wq) * mp.im(wq) * cos2) < mp.mpf(10)**(-30)
rc, en_ = check_identities("quasi-bound state (a = 0.9, m mu = 0.2)", '0.9', 1, '0.2', wq, cos2, A, 1 + mp.sqrt(mp.mpf('0.19')) + 1, mp.mpf(1200), mp.mpf(6), False)
assert abs(rc - 1) < mp.mpf(10)**(-6) and en_ * mp.re(wq) > 0
# mirror mode a = 0.99 m, r_0 = 20 m, second mode
wm = mirror_mode(20, mp.mpc('0.3155', '3e-5'))
A, cos2 = eigA_vec(1, 1, mp.mpf('0.99')**2 * wm**2)
rc, en_ = check_identities("mirror mode (a = 0.99, r_0 = 20)", '0.99', 1, 0, wm, cos2, A, mp.mpf('1.6'), mp.mpf(20), mp.mpf(1), True)
assert abs(rc - 1) < mp.mpf(3) * mp.mpf(10)**(-3) and en_ * mp.re(wm) > 0
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
