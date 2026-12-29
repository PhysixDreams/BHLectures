#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rec_check15.py -- Volume 2, Chapter 10 (rec), Sec. 10.8 (s:rec:particle), first part: Secs. 10.8.1 (energy-momentum tensor of
a point particle; circular equatorial orbits) and 10.8.2 (the amplitudes).

  1  the orbit and the tetrad (exact, Kerr, Boyer-Lindquist coordinates): scalar products of the Kinnersley tetrad;
     components u_l, u_k, u_mbar of u = u^t (d_t + Omega d_phi) on the equator in terms of sigma_0 = 1 - a Omega and
     varpi_0 = (r_0^2 + a^2) Omega - a; normalization (u^t)^(-2) = (Delta sigma_0^2 - varpi_0^2)/r_0^2; relations with E and L;
     the orbit is a geodesic iff d(chi.chi)/dr = 0, chi = d_t + Omega d_phi: the formulas of Volume 1 (Omega, u^t, energy,
     angular momentum) for prograde and retrograde orbits; closed forms of sigma_0 and varpi_0; corotation radius, r_co > r_ph^+;
  2  reduction of the formula (e:rec:Z_integral) (exact, arbitrary functions R(r), S(theta), any a, omega, m):
     the three functions Y_kk, Y_kmbar, Y_mbarmbar at any point (e:rec:Y_closed); values on the equator; S_2 = 2 Q S_1 - lambda S_0
     from the angular equation; the coefficients (c_0, c_1, c_2) of the module particle_circ.py against the direct evaluation
     of the integrand; the same amplitude as -8 m_0 h(u,u)/u^t with the components (e:rec:ORG_Kerr) (reciprocity);
     limit of smooth sources (Gaussians of width s; the source is computed from (e:rec:source_m2) by differentiation and the
     amplitude by quadrature, without integration by parts: the error decreases as s^2);
     dictionary with the coefficients A of Sasaki & Tagoshi (2003), their Eqs. (25), (29)-(31), globally and coefficient by coefficient;
  3  the radial function as a distribution (numerical, a = 0.7, r_0 = 5, (l, m) = (2, 2) and (3, 2)): Wronskian of R^in, R^up
     at r_0 against 2 i omega B^inc read off R^in at large r; jumps of R and R' (e:rec:jumps); amplitudes from R and D R only; weak form of the radial equation, including the Dirac
     term Delta_0 c_2 delta(r - r_0), tested against a smooth function of compact support; model for the dependence of a "Dirac
     part" on the way a non-integrable singularity is excised;
  4  harmonics and amplitudes (numerical, 40 digits): the spheroidal harmonics of the module (angular equation, norm, sign at
     a omega = 0 against Table A.1, symmetries (e:teu:sym_S)); S_0, S_1, S_2 for a = 0 (e:rec:S_Schw); Z_{l,-m} = (-1)^l conj(Z_{l m}) (e:rec:Z_sym);
     Schwarzschild, r_0 = 10: the 27 modes l <= 7 against the two columns of Table 8.3 of Berndtson's thesis (his values and
     those of Fujita & Tagoshi, 15 digits);
     Kerr, a = 0.9, r_0 = 6 and 10: sums over l <= 7 for m = 2, 3 against Table 1 of Harms, Bernuzzi, Nagar & Zenginoglu (2014);
     numbers quoted in the text (Example x:rec:Z_Schw).
Negative controls are marked as such.

Usage: python3 rec_check15.py        (three to four minutes)
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import mpmath as mp
import teu_radial as tr
import particle_circ as pc

mp.mp.dps = 40
T0 = time.time()
NCHK = [0, 0]
FAIL = []
j = mp.mpc(0, 1)


def ok(name, cond, neg=False):
    NCHK[0] += 1
    if neg:
        NCHK[1] += 1
    if not cond:
        FAIL.append(name)
    print(('  [ok]   ' if cond else '  [FAIL] ') + name + ('   (negative control)' if neg else '') + '   [%d s]' % (time.time() - T0), flush=True)


def zero(e):
    return sp.simplify(sp.expand(e)) == 0


def zero_pts(e, npts=3):
    """Exact evaluation at random rational points (theta through t = tan(theta/2)), the functions R, S and their derivatives
    being replaced by independent rational numbers: polynomial identity testing for the rational expressions of part 2."""
    import random
    rnd = random.Random(20261229)
    e = e.doit()
    R_, S_ = sp.Function('R')(r), sp.Function('S')(th)
    fs = {sp.Derivative(R_, (r, 2)): sp.Symbol('R2'), sp.Derivative(R_, r): sp.Symbol('R1'), sp.Derivative(S_, (th, 2)): sp.Symbol('S2_'), sp.Derivative(S_, th): sp.Symbol('S1_')}
    e = e.subs(fs).subs({R_: sp.Symbol('R0'), S_: sp.Symbol('S0_')})
    tt = sp.Symbol('tt')
    e = e.subs({sp.sin(th): 2 * tt / (1 + tt**2), sp.cos(th): (1 - tt**2) / (1 + tt**2)})
    assert not e.has(th)
    for _ in range(npts):
        vals = {sy: sp.Rational(rnd.randint(1, 40), rnd.randint(1, 40)) for sy in e.free_symbols}
        vals[r] = sp.Rational(rnd.randint(80, 200), 17)
        if sp.simplify(e.subs(vals)) != 0:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------------
print('1  The orbit and the tetrad')
r, th, a, m, Om, ut, w, mz, lam = sp.symbols('r theta a m Omega u^t omega m_z lambda', real=True)
I = sp.I
D = r**2 - 2 * m * r + a**2
rho2 = r**2 + a**2 * sp.cos(th)**2
zeta = r - I * a * sp.cos(th)
zb = r + I * a * sp.cos(th)
g = sp.zeros(4, 4)
g[0, 0] = -(1 - 2 * m * r / rho2)
g[0, 3] = g[3, 0] = -2 * m * r * a * sp.sin(th)**2 / rho2
g[1, 1] = rho2 / D
g[2, 2] = rho2
g[3, 3] = (r**2 + a**2 + 2 * m * r * a**2 * sp.sin(th)**2 / rho2) * sp.sin(th)**2
lv = sp.Matrix([(r**2 + a**2) / D, 1, 0, a / D])
kv = sp.Matrix([r**2 + a**2, -D, 0, a]) / (2 * rho2)
mv = sp.Matrix([I * a * sp.sin(th), 0, 1, I / sp.sin(th)]) / (sp.sqrt(2) * zb)
mb = sp.Matrix([-I * a * sp.sin(th), 0, 1, -I / sp.sin(th)]) / (sp.sqrt(2) * zeta)
dot = lambda x, y: sp.simplify((x.T * g * y)[0])
ok('1  l.k = -1, m.mbar = 1, the other products vanish',
   dot(lv, kv) == -1 and dot(mv, mb) == 1 and all(dot(x, y) == 0 for x, y in ((lv, lv), (kv, kv), (mv, mv), (mb, mb), (lv, mv), (kv, mv), (lv, mb), (kv, mb))))
uvec = ut * sp.Matrix([1, 0, 0, Om])
EQ = {th: sp.pi / 2}
sig = 1 - a * Om
vp = (r**2 + a**2) * Om - a
u_k = sp.simplify(dot(uvec, kv).subs(EQ))
u_mb = sp.simplify(dot(uvec, mb).subs(EQ))
u_l = sp.simplify(dot(uvec, lv).subs(EQ))
ok('1  u_l = - sigma_0 u^t, u_k = - Delta sigma_0 u^t/(2 r^2), u_mbar = - i varpi_0 u^t/(sqrt(2) r)   (e:rec:u_tetrad)',
   zero(u_l + sig * ut) and zero(u_k + D * sig * ut / (2 * r**2)) and zero(u_mb + I * vp * ut / (sp.sqrt(2) * r)))
ok('1  with the opposite sign of u_mbar', not zero(u_mb - I * vp * ut / (sp.sqrt(2) * r)), neg=True)
ok('1  u.u = - (u^t)^2 (Delta sigma_0^2 - varpi_0^2)/r^2   (e:rec:ut_norm)', zero(dot(uvec, uvec).subs(EQ) + ut**2 * (D * sig**2 - vp**2) / r**2))
eps_s = -sp.simplify((g * uvec)[0].subs(EQ))
ell_s = sp.simplify((g * uvec)[3].subs(EQ))
ok('1  (r^2+a^2) E - a L = m_0 Delta u^t sigma_0  and  L - a E = m_0 u^t varpi_0   (e:rec:ut_norm)',
   zero((r**2 + a**2) * eps_s - a * ell_s - D * ut * sig) and zero(ell_s - a * eps_s - ut * vp))
chi2 = sp.simplify((dot(uvec, uvec) / ut**2).subs(EQ))
q, x = sp.symbols('q x', positive=True)          # q = sqrt(m), x = sqrt(r_0)
for sgn in (1, -1):
    Omv = sgn * q / (x**3 + sgn * a * q)
    den = sp.sqrt(x**4 - 3 * q**2 * x**2 + sgn * 2 * a * q * x)
    utv = (x**2 + sgn * a * q / x) / den
    epsv = (x**4 - 2 * q**2 * x**2 + sgn * a * q * x) / (x**2 * den)
    ellv = sgn * q / x * (x**4 + a**2 - sgn * 2 * a * q * x) / den
    sub = lambda e: e.subs({Om: Omv, ut: utv}).subs({m: q**2, r: x**2})
    nm = 'prograde' if sgn > 0 else 'retrograde'
    ok('1  %s: d(chi.chi)/dr = 0 for the angular velocity of Volume 1 (geodesic)' % nm, zero(sub(sp.diff(chi2, r))))
    ok('1  %s: u.u = -1 with u^t of Volume 1; energy and angular momentum of Volume 1' % nm,
       zero(sub(chi2) * utv**2 + 1) and zero(sub(eps_s) - epsv) and zero(sub(ell_s) - ellv))
    ok('1  %s: sigma_0 = +- r_0^(3/2) Omega/sqrt(m), varpi_0 = Omega r_0^(3/2) (sqrt(m r_0) -+ a)/sqrt(m)   (e:rec:sigma_varpi_geod)' % nm,
       zero(sub(sig) - sgn * x**3 * Omv / q) and zero(sub(vp) - Omv * x**3 * (q * x - sgn * a) / q))
ok('1  the Keplerian value Omega = sqrt(m/r^3) is not a geodesic for a != 0',
   not zero(sp.diff(chi2, r).subs(Om, q / x**3).subs({m: q**2, r: x**2})), neg=True)
Kf = (r**2 + a**2) * w - a * mz
Qf = a * w * sp.sin(th) - mz / sp.sin(th)
ok('1  for omega = m Omega: K(r_0) = m varpi_0 and Q(pi/2) = - m sigma_0   (e:rec:KQ_orbit)',
   zero(Kf.subs(w, mz * Om) - mz * vp) and zero(Qf.subs(EQ).subs(w, mz * Om) + mz * sig))

rp_s = q**2 + sp.sqrt(q**4 - a**2)
xco = (q**2 * rp_s**4 / a**2)**sp.Rational(1, 6)             # sqrt of the corotation radius
ok('1  corotation radius: Omega_+ = Omega_H = a/(2 m r_+) at r_0 = (m r_+^4/a^2)^(1/3)   (e:rec:r_co)',
   abs(sp.N((q / (x**3 + a * q) - a / (2 * q**2 * rp_s)).subs(x, xco).subs({q: sp.Rational(11, 10), a: sp.Rational(7, 10)}), 30)) < 1e-25)
y = sp.symbols('y', positive=True)                     # proof of r_co > r_ph^+ (m = 1, y = r_ph^+ in (1, 3))
a_y = sp.sqrt(y) * (3 - y) / 2                         # from y^2 - 3 y + 2 a sqrt(y) = 0
ok('1  r_co > r_ph^+: with a = sqrt(y)(3-y)/2, 1 - a^2 = (y-1)^2 (4-y)/4; 2 r_+ - a (y^(3/2) + a) = (y-1)[4 sqrt(4-y) - (8-y-y^2)]/4 with r_+ = 1 + (y-1) sqrt(4-y)/2; 16 (4-y) - (8-y-y^2)^2 = y^2 (3-y)(y+5)',
   zero(1 - a_y**2 - (y - 1)**2 * (4 - y) / 4)
   and zero(2 * (1 + (y - 1) * sp.sqrt(4 - y) / 2) - a_y * (y**sp.Rational(3, 2) + a_y) - (y - 1) * (4 * sp.sqrt(4 - y) - (8 - y - y**2)) / 4)
   and zero(16 * (4 - y) - (8 - y - y**2)**2 - y**2 * (3 - y) * (y + 5)))
mp.mp.dps = 20
r_ph = lambda a_: 4 * mp.cos(mp.acos(-a_) / 3)**2                       # Volume 1, Eq. (e:gek:def_r_min_pm) (prograde), m = 1


def r_isco(a_):                                                          # Volume 1, Eq. (e:gek:r_ISCO) (prograde), m = 1
    Z1 = 1 + mp.cbrt(1 - a_**2) * (mp.cbrt(1 + a_) + mp.cbrt(1 - a_))
    Z2 = mp.sqrt(3 * a_**2 + Z1**2)
    return 3 + Z2 - mp.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))


r_co = lambda a_: mp.cbrt((1 + mp.sqrt(1 - a_**2))**4 / a_**2)
dmin = min(r_co(mp.mpf(k_) / 1000) - r_ph(mp.mpf(k_) / 1000) for k_ in range(1, 1000))
a_cr = mp.findroot(lambda a_: r_co(a_) - r_isco(a_), 0.36)
ok('1  r_co > r_ph^+ for a/m = 0.001, ..., 0.999 (minimum of the difference: %s m); r_co = r_ISCO^+ for a/m = %s (r_co = %s m), and r_co < r_ISCO^+ beyond' % (mp.nstr(dmin, 3), mp.nstr(a_cr, 6), mp.nstr(r_co(a_cr), 5)),
   dmin > 0 and abs(a_cr - mp.mpf('0.3594')) < mp.mpf('0.0001') and r_co(mp.mpf('0.5')) < r_isco(mp.mpf('0.5')) and r_co(mp.mpf('0.2')) > r_isco(mp.mpf('0.2'))
   and abs(r_isco(mp.mpf(0)) - 6) < mp.mpf(10)**(-15) and abs(r_ph(mp.mpf(0)) - 3) < mp.mpf(10)**(-15))
mp.mp.dps = 40
T_hat = [u_k**2 / (2 * sp.pi * ut * r**2), u_k * u_mb / (2 * sp.pi * ut * r**2), u_mb**2 / (2 * sp.pi * ut * r**2)]
ok('1  coefficients of the Dirac distributions in the components T_kk, T_kmbar, T_mbarmbar   (e:rec:T_hat)',
   zero(T_hat[0] - ut * D**2 * sig**2 / (8 * sp.pi * r**6)) and zero(T_hat[1] - I * ut * D * sig * vp / (4 * sp.sqrt(2) * sp.pi * r**5)) and zero(T_hat[2] + ut * vp**2 / (4 * sp.pi * r**4)))

# ---------------------------------------------------------------------------------------------------------------------------
print('2  Reduction of the formula (e:rec:Z_integral)')
Dop = lambda n, sg, F: sp.diff(F, r) + sg * (-I * Kf / D) * F + n * sp.diff(D, r) / D * F
Lop = lambda n, sg, F: sp.diff(F, th) + sg * Qf * F + n * sp.cos(th) / sp.sin(th) * F
R = sp.Function('R')(r)
S = sp.Function('S')(th)
f = R * S / (zeta**3 * D**2)
Ykk = zeta**2 * zb * Lop(1, 1, zeta**4 * Lop(2, 1, f))
Ykm = zeta**2 * zb**2 / sp.sqrt(2) * (Lop(2, 1, zeta**4 / zb**2 * Dop(1, 1, D * f)) + Dop(1, 1, zeta**4 / zb**2 * Lop(2, 1, D * f)))
Ymm = zeta**2 / (2 * zb) * Dop(0, 1, zeta**4 * Dop(0, 1, D**2 * f))
L2S = Lop(2, 1, S)
L1L2S = Lop(1, 1, L2S)
D0R = Dop(0, 1, R)
DDR = Dop(0, 1, D0R)
Ykk_c = zeta**2 * zb * R / D**2 * (zeta * L1L2S - 2 * I * a * sp.sin(th) * L2S)
Ykm_c = sp.sqrt(2) * zeta**2 / D * ((zeta * L2S + 2 * a**2 * sp.sin(th) * sp.cos(th) / zb * S) * D0R - 2 * r / zb * R * L2S)
Ymm_c = zeta**2 / (2 * zb) * S * (zeta * DDR - 2 * D0R)
ok('2  Y_kk in closed form, at any point (exact evaluation at three random rational points)   (e:rec:Y_closed)', zero_pts(Ykk - Ykk_c))
ok('2  Y_kmbar in closed form, at any point', zero_pts(Ykm - Ykm_c))
ok('2  Y_mbarmbar in closed form, at any point', zero_pts(Ymm - Ymm_c))
ok('2  Y_kmbar without the term in a^2 sin cos', not zero_pts(Ykm - sp.sqrt(2) * zeta**2 / D * (zeta * L2S * D0R - 2 * r / zb * R * L2S)), neg=True)
ok('2  Y_kk with 3 i a sin(theta) instead of 2 i a sin(theta)', not zero_pts(Ykk - zeta**2 * zb * R / D**2 * (zeta * L1L2S - 3 * I * a * sp.sin(th) * L2S)), neg=True)
s0, s1, s2 = sp.symbols('s0 s1 s2')              # S, S', S'' at pi/2


def at_eq(e):
    e = e.doit()
    return e.subs({sp.Derivative(S, (th, 2)): s2, sp.Derivative(S, th): s1}).subs(S, s0).subs(EQ)


Qe = a * w - mz
S1e = s1 + Qe * s0
S2e = s2 + 2 * Qe * s1 + (Qe**2 - 2) * s0
ok('2  on the equator: L_2^+ S = S\' + Q S, L_1^+ L_2^+ S = S\'\' + 2 Q S\' + (Q^2 - 2) S',
   zero(at_eq(L2S) - S1e) and zero(at_eq(L1L2S) - S2e))
Aang = lam + 2 * a * mz * w - a**2 * w**2          # A = lambda + 2 a m omega - a^2 omega^2
ang_eq = sp.diff(sp.sin(th) * sp.diff(S, th), th) / sp.sin(th) + (a**2 * w**2 * sp.cos(th)**2 + 4 * a * w * sp.cos(th)
                                                                  - (mz - 2 * sp.cos(th))**2 / sp.sin(th)**2 - 2 + Aang) * S
s2_sol = sp.solve(at_eq(ang_eq), s2)[0]
ok('2  angular equation on the equator: S\'\' = (Q^2 + 2 - lambda) S, hence S_2 = 2 Q S_1 - lambda S_0   (e:rec:S_012)',
   zero(s2_sol - (Qe**2 + 2 - lam) * s0) and zero(S2e.subs(s2, s2_sol) - (2 * Qe * S1e - lam * s0)))
ok('2  on the equator: Y_kk = r^3 R (r S_2 - 2 i a S_1)/Delta^2, Y_kmbar = sqrt(2) r^2 S_1 (r D R - 2 R)/Delta, Y_mbarmbar = r S_0 (r D D R - 2 D R)/2',
   zero(at_eq(Ykk) - r**3 * R / D**2 * (r * S2e - 2 * I * a * S1e)) and zero(at_eq(Ykm) - (sp.sqrt(2) * r**2 * S1e / D * (r * D0R - 2 * R)).doit())
   and zero(at_eq(Ymm) - (r * s0 / 2 * (r * DDR - 2 * D0R)).doit()))

# numerical comparison of the module with the direct evaluation of the integrand, with explicit test functions
av, r0v, sgnv, mzv = mp.mpf('0.7'), mp.mpf('5'), 1, 2
orb = pc.orbit(av, r0v, sgnv)
wv = mzv * orb['Om']
Rt = (r**3 + 2) * sp.exp(I * r / 3) / (1 + r)                       # arbitrary test functions
St = sp.sin(th)**2 * (1 + sp.cos(th) / 2) * sp.exp(sp.cos(th) / 3) + sp.Rational(1, 5)
num = {a: sp.Float(str(av), 40), m: 1, w: sp.Float(mp.nstr(wv, 40), 40), mz: mzv}
pt = {r: sp.Float(str(r0v), 40), th: sp.pi / 2}


def nval(e, extra=None):
    e = e.subs({R: Rt, S: St}).doit().subs(num)
    if extra:
        e = e.subs(extra)
    return mp.mpmathify(sp.N(e.subs(pt), 40))


uk_n = -orb['D0'] * orb['sig'] * orb['ut'] / (2 * r0v**2)
umb_n = -j * orb['vp'] * orb['ut'] / (mp.sqrt(2) * r0v)
direct = 2 / (orb['ut'] * r0v**2) * (uk_n**2 * nval(Ykk) + uk_n * umb_n * nval(Ykm) + umb_n**2 * nval(Ymm))
S0n, dS0n, d2S0n = (mp.mpmathify(sp.N(sp.diff(St, th, n_).subs(th, sp.pi / 2), 40)) for n_ in range(3))
Q0 = av * wv - mzv
lam_t = Q0**2 + 2 - d2S0n / S0n                                    # so that the test function obeys the angular equation at pi/2
c0, c1, c2 = pc.source_coefficients(orb, mzv, lam_t, S0n, dS0n)
Rn = [mp.mpmathify(sp.N(sp.diff(Rt, r, n_).subs(r, sp.Float(str(r0v), 40)), 40)) for n_ in range(3)]
mod = c0 * Rn[0] + c1 * Rn[1] + c2 * Rn[2]
ok('2  module particle_circ.source_coefficients against the direct evaluation of the integrand (e:rec:Z_particle)  (rel. diff. %s)' % mp.nstr(abs(mod / direct - 1), 2),
   abs(mod / direct - 1) < mp.mpf(10)**(-33))
c0b, c1b, c2b = pc.source_coefficients(orb, mzv, lam_t + mp.mpf('0.001'), S0n, dS0n)
ok('2  with lambda shifted by 0.001', abs((c0b * Rn[0] + c1b * Rn[1] + c2b * Rn[2]) / direct - 1) > mp.mpf(10)**(-8), neg=True)

# reciprocity: components (e:rec:ORG_Kerr) with psi-check = e^{i omega t - i m phi} f (D^-, L^- of (e:teu:def_DL) act as D^+, L^+ on the amplitude)
h_ll = -zeta / 4 * Lop(1, 1, zeta**4 * Lop(2, 1, f))
h_mm = -D**2 * zeta / (8 * zb**2) * Dop(2, 1, zeta**4 * Dop(2, 1, f))
h_lm = D * zeta * zb / (8 * sp.sqrt(2)) * (Dop(2, 1, zeta**4 / zb**2 * Lop(2, 1, f)) + Lop(2, 1, zeta**4 / zb**2 * Dop(2, 1, f)))
huu = uk_n**2 * nval(h_ll) + umb_n**2 * nval(h_mm) - 2 * uk_n * umb_n * nval(h_lm)
ok('2  I[R] = - 8 m_0 h(u,u)/u^t with the components (e:rec:ORG_Kerr)   (e:rec:Z_huu)  (rel. diff. %s)' % mp.nstr(abs(-8 * huu / orb['ut'] / direct - 1), 2),
   abs(-8 * huu / orb['ut'] / direct - 1) < mp.mpf(10)**(-33))
ok('2  with h_lm counted once', abs(-8 * (huu + uk_n * umb_n * nval(h_lm)) / orb['ut'] / direct - 1) > mp.mpf(10)**(-6), neg=True)

# limit of smooth sources, from the definition of the source: T_ab = u_a u_b G_s(r, theta)/(2 pi u^t rho^2 sin theta), G_s a normalized
# Gaussian of width s centred on the particle; the source rho^2 T^[-2] is computed from (e:rec:source_m2) by differentiating T_ab
# (no integration by parts), and I_s = - 4 pi int int rho^2 T^[-2] Delta^-2 R S sin(theta) dtheta dr by Gauss-Hermite quadrature
sw = sp.Symbol('s_w', positive=True)
Gs = sp.exp(-((r - sp.Float(str(r0v), 40))**2 + (th - sp.pi / 2)**2) / (2 * sw**2)) / (2 * sp.pi * sw**2)
cf = [sp.Float(mp.nstr(z_.real, 40), 40) + I * sp.Float(mp.nstr(z_.imag, 40), 40) for z_ in (uk_n**2, uk_n * umb_n, umb_n**2)]
pref_T = Gs / (2 * sp.pi * sp.Float(mp.nstr(orb['ut'], 40), 40) * rho2 * sp.sin(th))
Tkk_s, Tkm_s, Tmm_s = (c_ * pref_T for c_ in cf)
src = -(Lop(-1, -1, zeta**4 * Lop(0, -1, zeta**2 * zb * Tkk_s))
        + D / sp.sqrt(2) * (Dop(-1, -1, zeta**4 / zb**2 * Lop(-1, -1, zeta**2 * zb**2 * Tkm_s)) + Lop(-1, -1, zeta**4 / zb**2 * Dop(-1, -1, zeta**2 * zb**2 * Tkm_s)))
        + D**2 / 2 * Dop(0, -1, zeta**4 * Dop(0, -1, zeta**2 / zb * Tmm_s))) / zeta**3
integrand = (-4 * sp.pi * src * Rt * St * sp.sin(th) / D**2).subs(num)
int_f = sp.lambdify((r, th, sw), integrand, 'mpmath')
NGH = 26                                               # Gauss-Hermite rule by the Golub-Welsch algorithm
Jm = mp.zeros(NGH, NGH)
for i_ in range(NGH - 1):
    Jm[i_, i_ + 1] = Jm[i_ + 1, i_] = mp.sqrt(mp.mpf(i_ + 1) / 2)
Eg, Qg = mp.eigsy(Jm)
xs = [Eg[i_] for i_ in range(NGH)]
ws = [mp.sqrt(mp.pi) * Qg[0, i_]**2 for i_ in range(NGH)]


def smeared(sv):
    tot = mp.mpc(0)
    for xi, wi in zip(xs, ws):
        for yi, wj in zip(xs, ws):
            tot += wi * wj * mp.exp(xi**2 + yi**2) * int_f(r0v + mp.sqrt(2) * sv * xi, mp.pi / 2 + mp.sqrt(2) * sv * yi, sv)
    return 2 * sv**2 * tot


e1, e2 = abs(smeared(mp.mpf('0.04')) - direct), abs(smeared(mp.mpf('0.02')) - direct)
ok('2  smooth sources of width s (Gaussians), amplitude computed from the source (e:rec:source_m2) without integration by parts: they tend to the amplitude of the particle, with an error in s^2  (relative errors %s, %s for s = 0.04, 0.02; ratio %s)' % (mp.nstr(e1 / abs(direct), 3), mp.nstr(e2 / abs(direct), 3), mp.nstr(e1 / e2, 4)),
   e1 < mp.mpf('0.02') * abs(direct) and abs(e1 / e2 - 4) < mp.mpf('0.1'))

# Sasaki & Tagoshi (2003), Eqs. (25), (29)-(31) of arXiv:gr-qc/0306120 (compared with the TeX source of the article), on the equator
# (their rho = 1/zeta, their Sigma = rho^2 of the book, C_ab without the factor mu)
rhoS = 1 / r0v
SigS = r0v**2
Eb, Lb = orb['eps'], orb['ell']
PP = Eb * (r0v**2 + av**2) - av * Lb
BB = j * (av * Eb - Lb)
Cnn = PP**2 / (4 * SigS**3 * orb['ut'])
Cmn = -rhoS * PP * BB / (2 * mp.sqrt(2) * SigS**2 * orb['ut'])
Cmm = rhoS**2 * BB**2 / (2 * SigS * orb['ut'])
Kn = (r0v**2 + av**2) * wv - av * mzv
D0n = orb['D0']
kap, dkap = Kn / D0n, (2 * r0v * wv * D0n - Kn * 2 * (r0v - 1)) / D0n**2
S1n = dS0n + Q0 * S0n
S2n = d2S0n + 2 * Q0 * dS0n + (Q0**2 - 2) * S0n
A_nn0 = -2 / (mp.sqrt(2 * mp.pi) * D0n**2) * Cnn * rhoS**(-3) * (r0v * S2n - 2 * j * av * S1n)      # L_1^+ {rho^-4 L_2^+ (rho^3 S)} on the equator
A_mn0 = 2 / (mp.sqrt(mp.pi) * D0n) * Cmn * rhoS**(-3) * S1n * (j * kap + 2 * rhoS)
A_mm0 = -1 / mp.sqrt(2 * mp.pi) * rhoS**(-2) * Cmm * S0n * (-j * dkap - kap**2 + 2 * j * rhoS * kap)
A_mn1 = 2 / (mp.sqrt(mp.pi) * D0n) * rhoS**(-3) * Cmn * S1n
A_mm1 = -2 / mp.sqrt(2 * mp.pi) * rhoS**(-2) * Cmm * S0n * (j * kap + rhoS)
A_mm2 = -1 / mp.sqrt(2 * mp.pi) * rhoS**(-2) * Cmm * S0n
W_ST = Rn[0] * (A_nn0 + A_mn0 + A_mm0) - Rn[1] * (A_mn1 + A_mm1) + Rn[2] * A_mm2
s2p = mp.sqrt(2 * mp.pi)
ok('2  dictionary with Sasaki & Tagoshi, coefficient by coefficient: A_nn0 + A_mn0 + A_mm0 = - A_0/sqrt(2 pi), A_mn1 + A_mm1 = A_1/sqrt(2 pi), A_mm2 = - A_2/sqrt(2 pi)',
   abs(-s2p * (A_nn0 + A_mn0 + A_mm0) / c0 - 1) < mp.mpf(10)**(-33) and abs(s2p * (A_mn1 + A_mm1) / c1 - 1) < mp.mpf(10)**(-33) and abs(-s2p * A_mm2 / c2 - 1) < mp.mpf(10)**(-33))
ok('2  same with A_mn1 + A_mm1 = - A_1/sqrt(2 pi)', abs(-s2p * (A_mn1 + A_mm1) / c1 - 1) > mp.mpf('0.1'), neg=True)
ok('2  dictionary with Sasaki & Tagoshi: W_ST = - I[R]/sqrt(2 pi), i.e. Z_ST = - sqrt(2 pi) Z   (rel. diff. %s)' % mp.nstr(abs(-mp.sqrt(2 * mp.pi) * W_ST / direct - 1), 2),
   abs(-mp.sqrt(2 * mp.pi) * W_ST / direct - 1) < mp.mpf(10)**(-33))

# ---------------------------------------------------------------------------------------------------------------------------
print('3  The radial function as a distribution (a = 0.7, r_0 = 5)')
for l_ in (2, 3):
    md = pc.amplitudes(av, r0v, l_, mzv, full=True)
    Rin, dRin, d2Rin = md['Rin']
    Rup, dRup, d2Rup = md['Rup']
    c0, c1, c2 = md['c']
    Zi, Zh, Wr = md['Zinf'], md['ZH'], md['W']
    out_ = pc.radial(av, md['w'], mzv, md['lam'], r0v, binc_inf=True)
    out2_ = pc.radial(av, md['w'], mzv, md['lam'], r0v * mp.mpf('1.3'))
    ok('3  l = %d: the Wronskian (R^in R^up\' - R^up R^in\')/Delta at r_0 equals 2 i omega B^inc, B^inc being read off R^in at large r (rel. diff. %s), and its value at 1.3 r_0 (%s)' % (l_, mp.nstr(abs(out_[3] / Wr - 1), 2), mp.nstr(abs(out2_[2] / Wr - 1), 2)),
       abs(out_[3] / Wr - 1) < mp.mpf(10)**(-33) and abs(out2_[2] / Wr - 1) < mp.mpf(10)**(-33))
    Pi0 = (Kn**2 + 4 * j * (r0v - 1) * Kn) / D0n - 8 * j * md['w'] * r0v - md['lam']
    jR, jdR = Zi * Rup - Zh * Rin, Zi * dRup - Zh * dRin
    dD0 = 2 * (r0v - 1)
    ok('3  l = %d: jumps [R] = - Delta_0 c_1 - Delta_0\' c_2 and [R\'] = Delta_0 c_0 - Pi_0 c_2   (e:rec:jumps)' % l_,
       abs(jR / (-D0n * c1 - dD0 * c2) - 1) < mp.mpf(10)**(-33) and abs(jdR / (D0n * c0 - Pi0 * c2) - 1) < mp.mpf(10)**(-33))
    K0 = mzv * orb['vp']
    S0_, dS0_ = md['S0'], md['dS0']
    S1_ = dS0_ - mzv * orb['sig'] * S0_
    S2_ = -2 * mzv * orb['sig'] * S1_ - md['lam'] * S0_
    pre_ = orb['ut'] / (2 * r0v**3)
    a1_ = pre_ * (2 * j * r0v * orb['sig'] * orb['vp'] * S1_ + orb['vp']**2 * S0_ * (r0v * (2 * j * K0 - dD0) / D0n + 2))
    a0_ = pre_ * (orb['sig']**2 * (r0v * S2_ - 2 * j * av * S1_) - 4 * j * orb['sig'] * orb['vp'] * S1_
                  - orb['vp']**2 * S0_ * r0v * (6 * j * md['w'] * r0v + md['lam']) / D0n)
    red_in = (a0_ * Rin + a1_ * (dRin - j * K0 / D0n * Rin)) / Wr
    red_up = (a0_ * Rup + a1_ * (dRup - j * K0 / D0n * Rup)) / Wr
    ok('3  l = %d: amplitudes from R and D R only, I = a_0 R + a_1 D R   (e:rec:Z_reduced)' % l_,
       abs(red_in / Zi - 1) < mp.mpf(10)**(-33) and abs(red_up / Zh - 1) < mp.mpf(10)**(-33))
    ok('3  l = %d: [R] with the opposite sign of the term in c_2' % l_, abs(jR / (-D0n * c1 + dD0 * c2) - 1) > mp.mpf(10)**(-3), neg=True)
    # weak form: <R, adjoint operator applied to phi> = c_0 (Delta^2 phi)(r_0) + c_1 (Delta^2 phi)'(r_0) + c_2 (Delta^2 phi)''(r_0)
    dd = sp.Rational(1, 2)
    xx = (r - 5) / dd
    phi = sp.exp(-1 / (1 - xx**2)) * (1 + sp.Rational(7, 10) * xx + sp.Rational(2, 5) * I * xx**2)
    numl = {a: sp.Rational(7, 10), m: 1, w: sp.Float(mp.nstr(md['w'], 40), 40), mz: mzv, lam: sp.Float(mp.nstr(md['lam'], 40), 40)}
    Dn = D.subs(numl)
    Pis = ((Kf**2 + 4 * I * (r - m) * Kf) / D - 8 * I * w * r - lam).subs(numl)
    adj = sp.diff(sp.diff(Dn**2 * phi, r) / Dn, r) + Pis * phi
    adj_f = sp.lambdify(r, adj, 'mpmath')
    eqr = tr.Radial(-2, 1, av, md['w'], mzv, md['lam'])
    mp.mp.dps = 25
    f_in = lambda rr: eqr.taylor_step(r0v, Rin, dRin, rr, nt=90)[0] * adj_f(rr)
    f_up = lambda rr: eqr.taylor_step(r0v, Rup, dRup, rr, nt=90)[0] * adj_f(rr)
    lhs_reg = Zh * mp.quad(f_in, [r0v - mp.mpf(1) / 2, r0v - mp.mpf(1) / 4, r0v]) + Zi * mp.quad(f_up, [r0v, r0v + mp.mpf(1) / 4, r0v + mp.mpf(1) / 2])
    mp.mp.dps = 40
    lhs = lhs_reg + D0n * c2 * adj_f(r0v)
    d2phi = [mp.mpmathify(sp.N(sp.diff(Dn**2 * phi, r, n_).subs(r, 5), 40)) for n_ in range(3)]
    rhs = c0 * d2phi[0] + c1 * d2phi[1] + c2 * d2phi[2]
    ok('3  l = %d: weak form of the radial equation with the Dirac term Delta_0 c_2 delta(r - r_0)   (e:rec:R_distribution)  (rel. diff. %s)' % (l_, mp.nstr(abs(lhs / rhs - 1), 2)),
       abs(lhs / rhs - 1) < mp.mpf(10)**(-26))
    ok('3  l = %d: without the Dirac term  (rel. diff. %s)' % (l_, mp.nstr(abs(lhs_reg / rhs - 1), 2)), abs(lhs_reg / rhs - 1) > mp.mpf('0.4'), neg=True)

# model for the remark on the Dirac part of the sum over l: the distribution d^2/dX^2 ln sqrt(X^2+Y^2), tested on g = exp(-X^2-Y^2)
mp.mp.dps = 15
tot_ = mp.quad(lambda rho_: 2 * mp.pi * rho_ * mp.log(rho_) * (2 * rho_**2 - 2) * mp.exp(-rho_**2), [0, 1, mp.inf])     # <ln rho, d_X^2 g>, angular average done


def strip_part(eps_):
    inner = lambda X_: mp.exp(-X_**2) * 2 * mp.quad(lambda Y_: (Y_**2 - X_**2) / (X_**2 + Y_**2)**2 * mp.exp(-Y_**2), [0, abs(X_), 1, mp.inf])
    return 2 * mp.quad(inner, [eps_, 10 * eps_, 0.3, 1, 6])


c_s = [(tot_ - strip_part(mp.mpf(e_))) / mp.pi for e_ in ('0.02', '0.005')]
mp.mp.dps = 40
ok('3  model d_X^2 ln sqrt(X^2+Y^2): total action on a Gaussian = pi (= Dirac coefficient when discs are excised, the function part having a vanishing angular average); with strips |X| < eps the Dirac coefficient is %s pi, %s pi for eps = 0.02, 0.005 (limit 2 pi)' % (mp.nstr(c_s[0], 5), mp.nstr(c_s[1], 5)),
   abs(tot_ / mp.pi - 1) < mp.mpf(10)**(-10) and abs(c_s[0] - 2) < mp.mpf('0.05') and abs(c_s[1] - 2) < mp.mpf('0.012') and abs(c_s[1] - 2) < abs(c_s[0] - 2) / 3)

# ---------------------------------------------------------------------------------------------------------------------------
print('4  Harmonics and amplitudes')
cv = mp.mpf('0.63')
for (l_, mz_) in ((2, 2), (3, -1), (4, 2)):
    A_, Sf = pc.swsh(-2, l_, mz_, cv)
    hh = mp.mpf(10)**(-10)
    res = 0
    for t0 in (mp.mpf('0.7'), mp.mpf('2.1')):
        S_, dS_ = Sf(t0)
        d2S_ = (Sf(t0 + hh)[1] - Sf(t0 - hh)[1]) / (2 * hh)
        res = max(res, abs(d2S_ + mp.cot(t0) * dS_ + (cv**2 * mp.cos(t0)**2 + 4 * cv * mp.cos(t0) - (mz_ - 2 * mp.cos(t0))**2 / mp.sin(t0)**2 - 2 + A_) * S_))
    nrm = mp.quad(lambda t_: Sf(t_, deriv=False)**2 * mp.sin(t_), [0, mp.pi / 2, mp.pi])
    ok('4  spheroidal harmonic (l, m) = (%d, %d), c = 0.63: angular equation (residual %s) and norm (1 + %s)' % (l_, mz_, mp.nstr(res, 2), mp.nstr(nrm - 1, 2)),
       res < mp.mpf(10)**(-15) and abs(nrm - 1) < mp.mpf(10)**(-25))
    # symmetries (e:teu:sym_S): _{-s}S_{l m}^c(th) = (-1)^{l+m} _sS_{l m}^c(pi - th), _sS_{l,-m}^{-c}(th) = (-1)^{l+s} _sS_{l m}^c(pi - th)
    _, Sp = pc.swsh(2, l_, mz_, cv)
    _, Sm = pc.swsh(-2, l_, -mz_, -cv)
    t0 = mp.mpf('0.9')
    ok('4  (l, m) = (%d, %d): symmetries (e:teu:sym_S) of the harmonics of the module (signs fixed by continuity from c = 0)' % (l_, mz_),
       abs(Sf(t0)[0] - (-1)**(l_ + mz_) * Sp(mp.pi - t0)[0]) < mp.mpf(10)**(-25) and abs(Sm(t0)[0] - (-1)**l_ * Sf(mp.pi - t0)[0]) < mp.mpf(10)**(-25))
_, S22 = pc.swsh(-2, 2, 2, 0)
_, S21 = pc.swsh(-2, 2, 1, 0)
ok('4  c = 0: S_22 = sqrt(5/32) (1 + cos)^2 and S_21 = sqrt(5/8) sin (1 + cos)  (Table A.1)',
   abs(S22(mp.mpf(1))[0] - mp.sqrt(mp.mpf(5) / 32) * (1 + mp.cos(1))**2) < mp.mpf(10)**(-30) and abs(S21(mp.mpf(1))[0] - mp.sqrt(mp.mpf(5) / 8) * mp.sin(1) * (1 + mp.cos(1))) < mp.mpf(10)**(-30))

for (l_, mz_) in ((2, 2), (2, 1), (3, 2), (3, -3), (4, 1)):
    _, Sf = pc.swsh(-2, l_, mz_, 0)
    S0_, dS0_ = Sf(mp.pi / 2)
    S1_ = dS0_ - mz_ * S0_
    S2_ = -2 * mz_ * S1_ - (l_ - 1) * (l_ + 2) * S0_
    g1 = -mp.sqrt((l_ - 1) * (l_ + 2)) * pc.goldberg(-1, l_, mz_, mp.pi / 2)
    g2 = mp.sqrt((l_ - 1) * l_ * (l_ + 1) * (l_ + 2)) * pc.goldberg(0, l_, mz_, mp.pi / 2)
    ok('4  a = 0, (l, m) = (%d, %d): S_0, S_1, S_2 in terms of the harmonics of spin weights -2, -1, 0 on the equator   (e:rec:S_Schw)%s' % (l_, mz_, '; S_2 = 0' if (l_ + mz_) % 2 else ''),
       abs(S0_ - pc.goldberg(-2, l_, mz_, mp.pi / 2)) < mp.mpf(10)**(-30) and abs(S1_ - g1) < mp.mpf(10)**(-30) and abs(S2_ - g2) < mp.mpf(10)**(-30)
       and ((l_ + mz_) % 2 == 0 or abs(S2_) < mp.mpf(10)**(-30)))
for (l_, mz_) in ((2, 1), (3, 2)):
    md = pc.amplitudes(0, 8, l_, mz_, full=True)
    Rr, dRr, d2Rr = md['Rin']
    ob = md['orb']
    v_ = 8 * ob['Om']
    kp = md['w'] * 64 / 48
    dkp = (2 * 8 * md['w'] * 48 - 64 * md['w'] * 14) / 48**2
    DR_ = dRr - j * kp * Rr
    DDR_ = d2Rr - 2 * j * kp * dRr - (j * dkp + kp**2) * Rr
    S0_, dS0_ = md['S0'], md['dS0']
    S1_ = dS0_ - mz_ * S0_
    S2_ = -2 * mz_ * S1_ - md['lam'] * S0_
    Iex = ob['ut'] / (2 * 64) * (S2_ * Rr + 2 * j * v_ * S1_ * (8 * DR_ - 2 * Rr) - v_**2 * S0_ * (64 * DDR_ - 16 * DR_))
    ok('4  Schwarzschild, r_0 = 8, (l, m) = (%d, %d): I = (u^t/(2 r_0^2)) [S_2 R + 2 i v S_1 (r_0 D R - 2 R) - v^2 S_0 (r_0^2 D D R - 2 r_0 D R)]   (e:rec:Z_Schw)' % (l_, mz_),
       abs(Iex / md['W'] / md['Zinf'] - 1) < mp.mpf(10)**(-33))

# symmetry m -> -m of the amplitudes, prograde and retrograde orbits
for (a_, r_, sg_, l_, mz_) in ((mp.mpf('0.7'), mp.mpf(5), 1, 2, 2), (mp.mpf('0.7'), mp.mpf(5), 1, 3, 2), (mp.mpf('0.6'), mp.mpf(9), -1, 2, 1)):
    Zp = pc.amplitudes(a_, r_, l_, mz_, sign=sg_)
    Zm = pc.amplitudes(a_, r_, l_, -mz_, sign=sg_)
    d_ = max(abs(Zm[0] - (-1)**l_ * mp.conj(Zp[0])) / abs(Zp[0]), abs(Zm[1] - (-1)**l_ * mp.conj(Zp[1])) / abs(Zp[1]))
    ok('4  a = %s, r_0 = %s, %s, (l, m) = (%d, %d): Z_{l,-m} = (-1)^l conj(Z_{l m}) at infinity and at the horizon, from two separate runs of the module   (e:rec:Z_sym)  (%s)' % (mp.nstr(a_, 2), mp.nstr(r_, 2), 'prograde' if sg_ > 0 else 'retrograde', l_, mz_, mp.nstr(d_, 2)),
       d_ < mp.mpf(10)**(-25))
    if l_ == 3:
        ok('4  same with (-1)^(l+1)', abs(Zm[0] + (-1)**l_ * mp.conj(Zp[0])) / abs(Zp[0]) > mp.mpf('0.1'), neg=True)

# Schwarzschild, r_0 = 10
md = pc.amplitudes(0, 10, 2, 1, full=True)
P21 = 2 * abs(md['Zinf'])**2 / (2 * md['w']**2)
ok('4  Schwarzschild, r_0 = 10: 2 |Z_21|^2/(2 omega^2) = %s; Fujita & Tagoshi (quoted by Berndtson, Table 8.3): 1.93160935115669e-7' % mp.nstr(P21, 16),
   abs(P21 / mp.mpf('1.93160935115669e-7') - 1) < mp.mpf(10)**(-14))
# Table 8.3 of Berndtson's thesis (TeX source of arXiv:0904.0033, file ch8.tex): (l, m, thesis, Fujita & Tagoshi 2004, Table VIII)
FT = '''2 1 1.93160935115669e-7 1.93160935115669e-7; 2 2 5.36879547910210e-5 5.36879547910214e-5; 3 1 5.71489891261480e-10 5.71489891261478e-10;
3 2 4.79591646159026e-8 4.79591646159025e-8; 3 3 6.42608275624719e-6 6.42608275624724e-6; 4 1 1.45758564229714e-13 1.45758564229713e-13;
4 2 5.26224530895924e-10 5.26224530895930e-10; 4 3 8.77875752521502e-9 8.77875752521507e-9; 4 4 9.53960039485201e-7 9.53960039485188e-7;
5 1 2.36763718744954e-16 2.36763718744955e-16; 5 2 3.81935323719895e-13 3.81935323719893e-13; 5 3 1.82910132522830e-10 1.82910132522831e-10;
5 4 1.49211627485282e-9 1.49211627485280e-9; 5 5 1.52415476457987e-7 1.52415476457990e-7; 6 1 3.59779535991180e-20 3.59779535991173e-20;
6 2 1.97636895352003e-15 1.97636895352005e-15; 6 3 2.12388274763689e-13 2.12388274763686e-13; 6 4 4.66333988474111e-11 4.66333988474121e-11;
6 5 2.47463869472717e-10 2.47463869472724e-10; 6 6 2.51821315681017e-8 2.51821315681016e-8; 7 1 3.29136294915892e-23 3.29136294915887e-23;
7 2 9.08415089084877e-19 9.08415089084875e-19; 7 3 2.03736275096858e-15 2.03736275096860e-15; 7 4 6.99409365020717e-14 6.99409365020741e-14;
7 5 1.03409891279350e-11 1.03409891279349e-11; 7 6 4.06799480917117e-11 4.06799480917109e-11; 7 7 4.23452267128467e-9 4.23452267128478e-9'''
mp.mp.dps = 30
dB = dF = dBF = mp.mpf(0)
for row in FT.replace('\n', ' ').split(';'):
    l_, mz_, vB, vF = row.split()
    Zi, _ = pc.amplitudes(0, 10, int(l_), int(mz_))
    P_ = abs(Zi)**2 / (int(mz_) * pc.orbit(0, 10)['Om'])**2
    dB, dF, dBF = max(dB, abs(P_ / mp.mpf(vB) - 1)), max(dF, abs(P_ / mp.mpf(vF) - 1)), max(dBF, abs(mp.mpf(vB) / mp.mpf(vF) - 1))
mp.mp.dps = 40
ok('4  Schwarzschild, r_0 = 10, the 27 modes with l <= 7, m >= 1: largest relative difference with Berndtson %s, with Fujita & Tagoshi %s (between these two columns: %s)' % (mp.nstr(dB, 2), mp.nstr(dF, 2), mp.nstr(dBF, 2)),
   dB < mp.mpf(10)**(-14) and dF < 4 * mp.mpf(10)**(-14))
md = pc.amplitudes(0, 10, 2, 2, full=True)
print('     numbers quoted in Example x:rec:Z_Schw (a = 0, r_0 = 10, l = m = 2):')
print('       Omega = %s, u^t = %s, omega = %s' % (mp.nstr(md['orb']['Om'], 12), mp.nstr(md['orb']['ut'], 12), mp.nstr(md['w'], 12)))
print('       R^in = %s, R^in\' = %s' % (mp.nstr(md['Rin'][0], 10), mp.nstr(md['Rin'][1], 10)))
print('       R^up = %s, R^up\' = %s' % (mp.nstr(md['Rup'][0], 10), mp.nstr(md['Rup'][1], 10)))
print('       B^inc = %s' % mp.nstr(md['Binc'], 10))
print('       Z^infty = %s, Z^H = %s' % (mp.nstr(md['Zinf'], 10), mp.nstr(md['ZH'], 10)))
print('       2 |Z^infty|^2/(2 omega^2) = %s' % mp.nstr(2 * abs(md['Zinf'])**2 / (2 * md['w']**2), 15))
S0_, v_ = mp.sqrt(mp.mpf(5) / 32), mp.sqrt(mp.mpf(1) / 10)
Rr, dRr, d2Rr = md['Rin']
kp = md['w'] * 100 / 80
DR = dRr - j * kp * Rr
DDR_ = d2Rr - 2 * j * kp * dRr - (j * (2 * 10 * md['w'] * 80 - 100 * md['w'] * 18) / 80**2 + kp**2) * Rr
Iex = md['orb']['ut'] * S0_ / 200 * (12 * Rr - 8 * j * v_ * (10 * DR - 2 * Rr) - v_**2 * (100 * DDR_ - 20 * DR))
ok('4  Schwarzschild, l = m = 2: I = (u^t S_0/(2 r_0^2)) [12 R - 8 i v (r_0 D R - 2 R) - v^2 (r_0^2 D D R - 2 r_0 D R)]   (e:rec:Z_Schw_22)',
   abs(Iex / md['W'] / md['Zinf'] - 1) < mp.mpf(10)**(-30))

# Kerr, a = 0.9: Table 1 of Harms et al. (2014), time-domain values and their relative differences with the frequency-domain ones
mp.mp.dps = 30
for (r_, mz_, td, dif) in ((6, 2, '4.621241e-04', '2.81e-5'), (6, 3, '8.042190e-05', '1.34e-4'), (10, 2, '4.455909e-05', '3.49e-5'), (10, 3, '5.043443e-06', '1.34e-4')):
    tot = mp.mpf(0)
    ob = pc.orbit('0.9', r_)
    for l_ in range(max(2, mz_), 8):
        Zi, _ = pc.amplitudes('0.9', r_, l_, mz_)
        tot += 2 * abs(Zi)**2 / (2 * (mz_ * ob['Om'])**2)
    rel = abs(tot / mp.mpf(td) - 1)
    ok('4  Kerr a = 0.9, r_0 = %d, m = %d: sum over l <= 7 = %s; Harms et al.: %s (stated difference with the frequency domain: %s; here %s)' % (r_, mz_, mp.nstr(tot, 9), td, dif, mp.nstr(rel, 3)),
       abs(rel - mp.mpf(dif)) < mp.mpf(10)**(-6))
mp.mp.dps = 40

print()
if FAIL:
    print('%d CHECK(S) FAILED:' % len(FAIL))
    for nme in FAIL:
        print('   ', nme)
    sys.exit(1)
print('ALL CHECKS PASSED (%d checks, of which %d negative controls, %d s)' % (NCHK[0], NCHK[1], time.time() - T0))
