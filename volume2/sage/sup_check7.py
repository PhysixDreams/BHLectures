#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup), Section "The ergoregion instability": checks and data.

Model: massless scalar field on the part r > r_i of the Kerr exterior, with the Dirichlet condition on the surface r = r_i
and the outgoing condition at infinity (m = 1 in the numerical parts).

 A. symbolic checks (SymPy): Xi - (2mr)^2 = Delta r (r + 2m), Delta - a^2 = r (r - 2m), equatorial angular velocity of the
    ZAMOs = 2 m a r/Xi (maximum over theta at fixed r); transformation of the hypergeometric equation under z -> 1/z;
 B. zero-frequency modes: the static solution that decays at infinity (hypergeometric function; radial equation and reality
    checked numerically), its zeros, geometric accumulation at the horizon, bound Delta(r_s) < a^2 m_az^2/(l(l+1));
 C. unstable modes for a = 0.99 m, l = m_az = 1 and several positions of the surface: number of unstable modes = number of
    zeros of the static solution beyond r_i, bounds on the frequencies, comparison with ln(1+Z)/(4 |r_i*|) and with the
    formula corrected by the time delay of the reflection, passage of a mode through omega = 0.

Run:  python3 sup_check7.py        (about 20 min)
"""
import os
import time
import sympy as sp
import mpmath as mp
from kg_radial import KG, eigA
from teu_radial import Radial, lambda_true, in_amplitudes

T0 = time.time()
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
j = mp.mpc(0, 1)


def sci(x, nd=3):
    x = mp.mpf(x)
    e = int(mp.floor(mp.log10(abs(x))))
    return "%.*f\\times 10^{%d}" % (nd, float(x / mp.mpf(10)**e), e)


# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, a, m, th = sp.symbols('r a m theta', positive=True)
Delta = r**2 - 2 * m * r + a**2
Xi = (r**2 + a**2)**2 - a**2 * Delta
assert sp.expand(Xi - (2 * m * r)**2 - Delta * r * (r + 2 * m)) == 0
assert sp.expand(Delta - a**2 - r * (r - 2 * m)) == 0
rho2 = r**2 + a**2 * sp.cos(th)**2
om_zamo = 2 * a * m * r / (rho2 * (r**2 + a**2) + 2 * a**2 * m * r * sp.sin(th)**2)          # Vol. 1, Eq. (omega_ZAMO)
assert sp.simplify(om_zamo.subs(th, sp.pi / 2) - 2 * m * a * r / Xi) == 0
# the ZAMO angular velocity is maximal on the equator, at fixed r: its denominator is minimal there
den = rho2 * (r**2 + a**2) + 2 * a**2 * m * r * sp.sin(th)**2
assert sp.simplify(den - den.subs(th, sp.pi / 2) - a**2 * sp.cos(th)**2 * Delta) == 0
# identity used in the first point: (Xi |w|^2 - a^2 mz^2)/Delta + mz^2 = [Xi |w|^2 + mz^2 r (r - 2m)]/Delta
w2, mz2 = sp.symbols('w2 mz2', positive=True)
assert sp.simplify((Xi * w2 - a**2 * mz2) / Delta + mz2 - (Xi * w2 + mz2 * r * (r - 2 * m)) / Delta) == 0
print("   A1. Xi = (2mr)^2 + Delta r (r+2m); Delta - a^2 = r (r-2m); equatorial ZAMO angular velocity = 2mar/Xi: OK")
# solution of the hypergeometric equation at infinity: u(z) = (-z)^(-b) v(1/z) obeys the equation of parameters (a, b, c)
# iff v obeys the hypergeometric equation of parameters (b, b - c + 1, b - a + 1)
z, t, ha, hb, hc = sp.symbols('z t a_h b_h c_h')
v = sp.Function('v')
u = (-z)**(-hb) * v(1 / z)
Lu = z * (1 - z) * sp.diff(u, z, 2) + (hc - (ha + hb + 1) * z) * sp.diff(u, z) - ha * hb * u
Lu = Lu.doit().subs(z, 1 / t)
a2, b2, c2 = hb, hb - hc + 1, hb - ha + 1
Lv = t * (1 - t) * sp.diff(v(t), t, 2) + (c2 - (a2 + b2 + 1) * t) * sp.diff(v(t), t) - a2 * b2 * v(t)
ratio = sp.simplify(Lu / ((-1 / t)**(-hb)))
# replace the derivatives of v at the point 1/z = t
ratio = ratio.replace(lambda e: isinstance(e, sp.Subs), lambda e: e.doit())
assert sp.simplify(sp.expand(ratio + t * Lv)) == 0
print("   A2. (-z)^(-b) F(b, b-c+1; b-a+1; 1/z) solves the hypergeometric equation (substitution checked symbolically): OK")
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("B. zero-frequency modes: zeros of the static decaying solution")
mp.mp.dps = 30


def static_solution(av, l, mzv):
    am = mp.mpf(av)
    rp = 1 + mp.sqrt(1 - am**2)
    d = 2 * mp.sqrt(1 - am**2)
    q0 = -am * mzv / d
    f = lambda x: x**(-j * q0) * (1 + x)**(j * q0) * x**(-l - 1) * mp.hyp2f1(l + 1, l + 1 + 2 * j * q0, 2 * l + 2, -1 / x)
    return f, q0, rp, d


def static_zeros(av, l, mzv, nmax, tmin=-16):
    f, q0, rp, d = static_solution(av, l, mzv)
    # numerical check of the equation and of the reality of the solution
    for x0 in (mp.mpf('0.3'), mp.mpf(2)):
        R0, R1, R2 = f(x0), mp.diff(f, x0), mp.diff(f, x0, 2)
        assert abs(x0 * (x0 + 1) * R2 + (2 * x0 + 1) * R1 + (q0**2 / (x0 * (x0 + 1)) - l * (l + 1)) * R0) < mp.mpf(10)**(-22) * abs(R0)
        assert abs(mp.im(R0)) < mp.mpf(10)**(-25) * abs(R0)
    zs, prev, t = [], None, mp.mpf(3)
    while t > tmin and len(zs) < nmax:
        v = mp.re(f(mp.e**t))
        if prev is not None and prev[1] * v < 0:
            zs.append(mp.e**mp.findroot(lambda tt: mp.re(f(mp.e**tt)), (t, prev[0]), solver='anderson', tol=1e-18))
        prev = (t, v)
        t -= mp.mpf('0.04')
    return zs, q0, rp, d


ZEROS = {}
with open(os.path.join(GEN, 'sup_ergo_zeros.tex'), 'w') as fh:
    for av, l, mzv, nmax in (('0.5', 1, 1, 2), ('0.7', 1, 1, 2), ('0.9', 1, 1, 3), ('0.99', 1, 1, 16), ('0.999', 1, 1, 3), ('0.99', 2, 2, 3)):
        zs, q0, rp, d = static_zeros(av, l, mzv, nmax)
        ZEROS[(av, l, mzv)] = (zs, q0, rp, d)
        am = mp.mpf(av)
        for x in zs:
            rs = rp + d * x
            assert rs < 2 and d**2 * x * (x + 1) < am**2 * mzv**2 / mp.mpf(l * (l + 1))          # Delta(r_s) < a^2 mz^2/(l(l+1)), hence r_s < 2m
        rat = [zs[i + 1] / zs[i] for i in range(len(zs) - 1)]
        print("   a/m = %-5s l = m_az = %d: q_0 = %s, r_+ = %s, first zeros: (r_s - r_+)/m = %s; ratios %s; exp(-pi/|q_0|) = %s"
              % (av, l, mp.nstr(q0, 6), mp.nstr(rp, 8), ", ".join(mp.nstr(d * x, 4) for x in zs[:4]), ", ".join(mp.nstr(x_, 5) for x_ in rat[:3] + rat[-1:]), mp.nstr(mp.exp(-mp.pi / abs(q0)), 5)))
        fh.write("$%s$ & $%d$ & $%.5f$ & $%.5f$ & $%s$ & $%s$ \\\\\n" % (av, l, float(rp), float(rp + d * zs[0]), sci(d * zs[0]), sci(mp.exp(-mp.pi / abs(q0)))))
    fh.write("\\hline\n")
zs99, q099, rp99, d99 = ZEROS[('0.99', 1, 1)]
assert abs(zs99[-1] / zs99[-2] - mp.exp(-mp.pi / abs(q099))) < mp.mpf(10)**(-5)          # geometric accumulation at the horizon
assert [mp.nstr(rp99 + d99 * x, 5) for x in zs99[:3]] == ['1.2509', '1.1767', '1.1545']
print("   (%.0f s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------------------
print("C. unstable modes, a/m = 0.99, l = m_az = 1, Dirichlet condition at r_i, outgoing condition at infinity")
mp.mp.dps = 28
am = mp.mpf('0.99')
OmH = am / (2 * rp99)


def F(w, ri):
    """Outgoing solution at infinity, continued down to r_i (function of omega whose zeros are the mode frequencies)."""
    w = mp.mpc(w)
    e_ = KG(am, 1, w, eigA(1, 1, am**2 * w**2) + am**2 * w**2 - 2 * am * w, 0)
    return e_.from_infinity(mp.mpf(ri), max(mp.mpf(60), 36 / abs(w)), min(mp.mpf(8), 2 / abs(w)), outgoing=True)[0]


def mode(ri, w0):
    wa, wb = mp.mpc(w0), mp.mpc(w0) * (1 + mp.mpf(10)**(-3)) + j * mp.mpf(10)**(-6) * abs(w0)
    fa, fb = F(wa, ri), F(wb, ri)
    for _ in range(50):
        wc = wb - fb * (wb - wa) / (fb - fa)
        if abs(wc - wb) < mp.mpf(10)**(-18) * abs(wc):
            return wc
        wa, fa, wb = wb, fb, wc
        fb = F(wb, ri)
    raise RuntimeError("no convergence")


def modes_on(ri, grid):
    """Modes found from the local minima of |F| on a grid of real frequencies."""
    vals = [abs(F(w_, ri)) for w_ in grid]
    out = []
    for i in range(1, len(grid) - 1):
        if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]:
            wq = mode(ri, grid[i])
            if all(abs(wq - w_) > mp.mpf(10)**(-10) for w_ in out):
                out.append(wq)
    return out


def Z_real(w_):
    """Amplification factor Z and derivative phi' of the phase of -C^ref/C^up = conj(B^ref)/B^inc at the real frequency w_."""
    mp.mp.dps = 60
    def amp(w__):
        e_ = Radial(0, 1, am, w__, 1, repr(lambda_true(0, 1, 1, float(am), float(w__))))
        Bi, Br = in_amplitudes(e_)
        return Bi, Br, e_.k
    Bi, Br, kk = amp(w_)
    z = -(kk / w_) * 2 * rp99 / abs(Bi)**2
    assert abs(abs(Br / Bi)**2 - 1 - z) < mp.mpf(10)**(-20)                      # |B^ref/B^inc|^2 = 1 + Z
    hh = mp.mpf(10)**(-4)
    (Bip, Brp, _), (Bim, Brm, _) = amp(w_ + hh), amp(w_ - hh)
    f0, fp, fm = mp.conj(Br) / Bi, mp.conj(Brp) / Bip, mp.conj(Brm) / Bim
    dphi = mp.im((fp - fm) / (2 * hh) / f0)
    mp.mp.dps = 28
    return +z, +dphi


def rstar(rr):
    rm = 2 - rp99
    return rr + 2 * rp99 / d99 * mp.log((rr - rp99) / 2) - 2 * rm / d99 * mp.log((rr - rm) / 2)


lin = lambda w1, w2, n: [mp.mpf(w1) + (mp.mpf(w2) - mp.mpf(w1)) * i / (n - 1) for i in range(n)]
CASES = (('1.30', mp.mpf('1.30'), lin('0.006', '0.45', 75)),
         ('1.245', mp.mpf('1.245'), lin('0.004', '0.45', 90)),
         ('1.22', mp.mpf('1.22'), lin('0.006', '0.45', 75)),
         ('1.16', mp.mpf('1.16'), lin('0.006', '0.45', 75)),
         ('r_+ + 10^{-4}', rp99 + mp.mpf(10)**(-4), lin('0.004', '0.03', 14) + lin('0.032', '0.4338', 135)),
         ('r_+ + 10^{-6}', rp99 + mp.mpf(10)**(-6), lin('0.004', '0.03', 14) + lin('0.032', '0.4338', 202)))
rows, corr = [], []
for name, ri, grid in CASES:
    Xi_i = (ri**2 + am**2)**2 - am**2 * (ri**2 - 2 * ri + am**2)
    OmZ, wmax = 2 * am * ri / Xi_i, am / mp.sqrt(Xi_i)
    found = modes_on(ri, grid)
    unst = sorted([w_ for w_ in found if mp.im(w_) > 0], key=lambda w_: mp.re(w_))
    nz = len([x for x in zs99 if rp99 + d99 * x > ri])
    print("   r_i = %s: Omega_Z(r_i) = %s, %d unstable modes, %d zeros of the static solution beyond r_i  (%d s)" % (name, mp.nstr(OmZ, 6), len(unst), nz, time.time() - T0))
    assert len(unst) == nz
    assert all(0 < mp.re(w_) < OmZ and abs(w_) < wmax and OmZ < OmH for w_ in unst)          # bounds of the Property
    rs_i = rstar(ri)
    for w_ in unst:
        if ri - rp99 < mp.mpf('0.001'):
            Z, dphi = Z_real(mp.re(w_))
            rt = mp.im(w_) / (mp.log(1 + Z) / (4 * abs(rs_i)))
            rtc = mp.im(w_) / (mp.log(1 + Z) / (4 * (abs(rs_i) + dphi / 2)))
            rows.append((name, ri, w_, Z, rt))
            corr.append((name, mp.re(w_), dphi, rtc))
            print("      omega = %s + %s i, Z = %s, omega_I/[ln(1+Z)/(4|r_i*|)] = %s; phi'/2 = %s, ratio to the corrected formula = %s"
                  % (mp.nstr(mp.re(w_), 9), mp.nstr(mp.im(w_), 5), mp.nstr(Z, 4), mp.nstr(rt, 4), mp.nstr(dphi / 2, 5), mp.nstr(rtc, 7)))
        else:
            print("      omega = %s + %s i" % (mp.nstr(mp.re(w_), 9), mp.nstr(mp.im(w_), 5)))
            rows.append((name, ri, w_, None, None))
    print("      r_i* = %s" % mp.nstr(rs_i, 6))
# accuracy of the formula for the surfaces close to the horizon (modes with omega_R |r_i*| > 5)
for name in ('r_+ + 10^{-4}', 'r_+ + 10^{-6}'):
    rts = [rt for nm, ri, w_, Z, rt in rows if nm == name and mp.re(w_) * abs(rstar(ri)) > 5]
    print("   %s: ratios between %s and %s (%d modes)" % (name, mp.nstr(min(rts), 4), mp.nstr(max(rts), 4), len(rts)))
    assert 0.95 < min(rts) and max(rts) < 1.3          # the formula underestimates the rate by 1 to 25 %
# corrected formula (time delay of the reflection on the barrier): exact to 10^-3 for the modes with omega_R > 0.05
dev = max(abs(rtc - 1) for nm, wR, dphi, rtc in corr if wR > mp.mpf('0.05'))
print("   corrected formula: largest deviation of the ratio from 1 (modes with omega_R > 0.05): %s; phi' < 0 for all modes: %s" % (mp.nstr(dev, 3), all(dphi < 0 for nm, wR, dphi, rtc in corr)))
assert dev < mp.mpf(10)**(-3) and all(dphi < 0 for nm, wR, dphi, rtc in corr)
with open(os.path.join(GEN, 'sup_ergo_table.tex'), 'w') as fh:
    for name in ('1.245', '1.22', '1.16', 'r_+ + 10^{-4}'):
        for nm, ri, w_, Z, rt in rows:
            if nm == name:
                fh.write("$%s$ & $%.6f$ & $%s$ & $%s$ \\\\\n" % (name, float(mp.re(w_)), sci(mp.im(w_)), ("%.3f" % float(rt)) if rt is not None else "\\mbox{--}"))
        fh.write("\\hline\n")
# passage through omega = 0 at the first zero of the static solution (r_s = 1.2509 m): damped counter-rotating mode above, unstable mode below
rs1 = rp99 + d99 * zs99[0]
res = []
for ri, w0 in (('1.2575', mp.mpc('-0.0115', '-1e-8')), ('1.2545', mp.mpc('-0.006', '-1e-9')), ('1.2475', mp.mpc('0.006', '1e-9')), ('1.245', mp.mpc('0.0105', '1e-8'))):
    wq = mode(mp.mpf(ri), w0)
    res.append((mp.mpf(ri), wq))
    print("   r_i = %s: omega = %s + %s i;  omega_R/(r_s - r_i) = %s" % (ri, mp.nstr(mp.re(wq), 8), mp.nstr(mp.im(wq), 5), mp.nstr(mp.re(wq) / (rs1 - mp.mpf(ri)), 5)))
assert all((mp.re(wq) > 0) == (ri < rs1) and (mp.im(wq) > 0) == (ri < rs1) for ri, wq in res)
sl = [mp.re(wq) / (rs1 - ri) for ri, wq in res]
assert max(sl) / min(sl) < 1.15                                   # omega_R vanishes linearly at r_s
ex = mp.log(mp.im(res[0][1]) / mp.im(res[1][1])) / mp.log(mp.re(res[0][1]) / mp.re(res[1][1]))
print("   local exponent of |omega_I| versus |omega_R|: %s (2l + 1 = 3 expected at low frequency)" % mp.nstr(ex, 4))
assert 2.7 < ex < 3.4
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
