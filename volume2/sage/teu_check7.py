#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 7 (teu), Section "Stationary solutions and the threshold frequency": checks.

A. symbolic (SymPy): the radial equation at omega = 0 as a Riemann equation; explicit regular solutions (polynomial cases of the
   hypergeometric function), their behaviour at infinity; degenerate case a m_az = 0: recurrence and obstruction to a
   logarithm-free second solution; stationary Teukolsky operator in terms of eth' eth;
B. numerical (mpmath, module teu_radial.py): the threshold frequency omega = m_az Omega_H: vanishing of the conserved form,
   total reflection (reflection coefficient equal to one).

Run:  python3 teu_check7.py        (about 15 s)
"""
import time
import sympy as sp
import mpmath as mp
from teu_radial import Radial, starobinsky, lbar_true

T0 = time.time()
I = sp.I

print("A. symbolic checks")
r, z = sp.symbols('r z')
m, a = sp.symbols('m a', positive=True)
q, lam = sp.symbols('q lambda')
mz = sp.Symbol('m_az')
eps = sp.Symbol('varepsilon', positive=True)            # r_+ - r_-
rp_ = sp.Symbol('r_p', positive=True)
rm_ = rp_ - eps

# 1. radial equation at omega = 0 in the variable z = (r_+ - r)/(r_+ - r_-);  a m_az = - q (r_+ - r_-)
for s in (-2, -1, 0, 1, 2):
    Rf = sp.Function('R')
    Dl = (r - rp_) * (r - rm_)
    Kk = -a * mz
    expr = Dl * sp.diff(Rf(r), r, 2) + (s + 1) * sp.diff(Dl, r) * sp.diff(Rf(r), r) + ((Kk**2 - 2 * I * s * (r - (rp_ + rm_) / 2) * Kk) / Dl - lam) * Rf(r)
    # change of variable r = r_+ - eps z
    W = sp.Function('W')
    e2 = expr.subs(Rf(r), W((rp_ - r) / eps)).doit().subs(r, rp_ - eps * z).subs(a, -q * eps / mz)
    e2 = sp.simplify(e2 / (z * (z - 1)))
    al1, al2, be1, be2 = -s - I * q, I * q, -s + I * q, -I * q
    l_ = sp.Symbol('ell')
    g1, g2 = s - l_, l_ + s + 1
    pR = (1 - al1 - al2) / z + (1 - be1 - be2) / (z - 1)
    qR = al1 * al2 / z**2 + be1 * be2 / (z - 1)**2 + (g1 * g2 - al1 * al2 - be1 * be2) / (z * (z - 1))
    riem = sp.diff(W(z), z, 2) + pR * sp.diff(W(z), z) + qR * W(z)
    assert sp.simplify((e2 - riem).subs(lam, (l_ - s) * (l_ + s + 1))) == 0
    assert sp.simplify(al1 + al2 + be1 + be2 + g1 + g2 - 1) == 0
print("   omega = 0: Riemann equation with exponents (-s-iq, iq) at r_+, (-s+iq, -iq) at r_-, (s-l, l+s+1) at infinity: OK")


def hyp_poly(a_, b_, c_, zz, n):
    """Terminating hypergeometric series F(-n, b; c; z) (a_ = -n)."""
    return sum(sp.rf(a_, k) * sp.rf(b_, k) / (sp.rf(c_, k) * sp.factorial(k)) * zz**k for k in range(n + 1))


def radial0(P, s, l, al=0, be=0):
    """Radial equation at omega = 0 in the variable z, applied to R = (-z)^al (1-z)^be P(z), divided by (-z)^al (1-z)^be.
    [(d/dz) of the prefactor = (al/z + be/(z-1)) times the prefactor.]"""
    u = al / z + be / (z - 1)
    d1 = sp.diff(P, z) + u * P
    d2 = sp.diff(P, z, 2) + 2 * u * sp.diff(P, z) + (sp.diff(u, z) + u**2) * P
    return z * (z - 1) * d2 + (s + 1) * (2 * z - 1) * d1 + ((q**2 - I * s * q * (1 - 2 * z)) / (z * (z - 1)) - (l - s) * (l + s + 1)) * P


def rzero(e):
    return sp.cancel(sp.together(e)) == 0


# the logarithmic derivative of the prefactor
zeta_ = sp.Symbol('zeta', positive=True)
al_, be_ = sp.symbols('alpha beta')
pref = zeta_**al_ * (1 + zeta_)**be_                    # (-z)^al (1-z)^be with z = -zeta
assert sp.simplify(-sp.diff(pref, zeta_) / pref - (al_ / (-zeta_) + be_ / (-zeta_ - 1))) == 0


# 2. regular solution for q != 0 and its leading coefficient; 3. degenerate cases q = 0
for s in (-2, -1, 0, 1, 2):
    for l in range(abs(s), abs(s) + 3):
        n = l + s
        c_ = 1 - s - 2 * I * q
        P = hyp_poly(-n, l - s + 1, c_, z, n)
        assert rzero(radial0(P, s, l, -s - I * q, -s + I * q))
        lead = sp.Poly(sp.expand(P), z).coeff_monomial(z**n) if n > 0 else sp.Integer(1)
        assert sp.simplify(lead - (-1)**n * sp.factorial(2 * l) / (sp.factorial(l - s) * sp.rf(c_, n))) == 0
        # degenerate case q = 0
        if s <= 0:
            P0 = hyp_poly(-n, l - s + 1, 1 - s, z, n)
            assert rzero(radial0(P0, s, l, -s, -s).subs(q, 0))
        else:
            n0 = l - s
            R0 = hyp_poly(-n0, l + s + 1, s + 1, z, n0)
            lead0 = sp.Poly(R0, z).coeff_monomial(z**n0) if n0 > 0 else sp.Integer(1)
            assert lead0 != 0 and sp.simplify(lead0 - (-1)**n0 * sp.factorial(2 * l) * sp.factorial(s) / (sp.factorial(l + s) * sp.factorial(l))) == 0
            assert rzero(radial0(R0, s, l).subs(q, 0))
print("   regular solutions (polynomial hypergeometric functions), leading coefficients; cases q = 0: OK  (%d s)" % (time.time() - T0))

# 4. degenerate case a m_az = 0, omega = 0: action of L = Delta d^2/dr^2 + (s+1) Delta' d/dr - lambda on x^beta, x = r - r_+
x, be, s_ = sp.symbols('x beta s')
Dx = x * (x + eps)
Lx = Dx * sp.diff(x**be, x, 2) + (s_ + 1) * sp.diff(Dx, x) * sp.diff(x**be, x) - lam * x**be
assert sp.simplify(sp.expand(Lx / x**be) - ((be * (be + 2 * s_ + 1) - lam) + eps * be * (be + s_) / x)) == 0
# obstruction for the exponent -s (s > 0): c_n for n < s, and the coefficient at n = s
for s in (1, 2, 3):
    for l in range(s, s + 3):
        lamv = (l - s) * (l + s + 1)
        c = [sp.Integer(1)]
        for n in range(1, s):
            c.append(-((n - 1 - s) * (n + s) - lamv) * c[n - 1] / (eps * n * (n - s)))
        # apply the operator L to the truncated series x^(-s) (c_0 + ... + c_{s-1} x^(s-1)): only the term in 1/x survives
        trunc = sum(c[n] * x**(n - s) for n in range(s))
        Ltr = Dx * sp.diff(trunc, x, 2) + (s + 1) * sp.diff(Dx, x) * sp.diff(trunc, x) - lamv * trunc
        assert sp.simplify(Ltr + (2 * s + lamv) * c[s - 1] / x) == 0 and sp.simplify(c[s - 1]) != 0 and 2 * s + lamv > 0
print("   q = 0: recurrence at r_+; the solution of exponent -s (s > 0) necessarily contains a logarithm: OK")

# 5. stationary Teukolsky operator: T_s^(theta) at d/dt = 0 is - eth' eth
th, ph = sp.symbols('theta varphi', real=True)
ssym = sp.Symbol('s')
eta = sp.Function('eta')(th, ph)
Qop = lambda f: I / sp.sin(th) * sp.diff(f, ph)                       # calQ at d/dt = 0
Tth = Qop(Qop(eta)) - 2 * ssym * sp.cot(th) * Qop(eta) - sp.diff(sp.sin(th) * sp.diff(eta, th), th) / sp.sin(th) + (ssym**2 * sp.cot(th)**2 - ssym) * eta
ethp_eth = (sp.diff(sp.sin(th) * sp.diff(eta, th), th) / sp.sin(th) + sp.diff(eta, ph, 2) / sp.sin(th)**2
            + 2 * I * ssym * sp.cos(th) / sp.sin(th)**2 * sp.diff(eta, ph) - ssym**2 * sp.cot(th)**2 * eta + ssym * eta)
assert sp.simplify(Tth + ethp_eth) == 0


def eth(f, sw):
    return -(sp.diff(f, th) + I / sp.sin(th) * sp.diff(f, ph) - sw * sp.cot(th) * f)


def ethp(f, sw):
    return -(sp.diff(f, th) - I / sp.sin(th) * sp.diff(f, ph) + sw * sp.cot(th) * f)


assert sp.simplify(ethp(eth(eta, ssym), ssym + 1) - ethp_eth) == 0
print("   T_s^(theta) restricted to stationary functions = - eth' eth: OK  (%d s)" % (time.time() - T0))

# 5b. asymptotic law (static_growth), numerically (m = 1)
mp.mp.dps = 40
for (sv, lv, mzv, av) in ((2, 2, 2, '0.7'), (-2, 3, 1, '0.9'), (0, 1, -1, '0.5'), (1, 2, 2, '0.3'), (-1, 1, 1, '0.8'), (2, 3, 0, '0.6'), (-2, 2, 0, '0.6'), (1, 3, 1, 0)):
    am = mp.mpf(av)
    rp_n, rm_n = 1 + mp.sqrt(1 - am**2), 1 - mp.sqrt(1 - am**2)
    ee = rp_n - rm_n
    qn = -am * mzv / ee
    rbig = mp.mpf(10)**14
    zb = (rp_n - rbig) / ee
    if qn == 0 and sv > 0:
        Rv = mp.hyp2f1(sv - lv, lv + sv + 1, sv + 1, zb)
        nn = mp.factorial(2 * lv) * mp.factorial(sv) / (mp.factorial(lv + sv) * mp.factorial(lv))
    else:
        cc = 1 - sv - 2j * qn
        Rv = (-zb)**(-sv - 1j * qn) * (1 - zb)**(-sv + 1j * qn) * mp.hyp2f1(-lv - sv, lv - sv + 1, cc, zb)
        nn = mp.factorial(2 * lv) / (mp.factorial(lv - sv) * mp.rf(cc, lv + sv))
    assert abs(Rv / (rbig / ee)**(lv - sv) / nn - 1) < mp.mpf(10)**(-11)
print("   R^reg ~ n (r/(r_+ - r_-))^(l-s) at large r, for eight sets (s, l, m_az, a): OK")

# 6. threshold frequency: K = omega (r - r_+)(r + r_+) when a m_az = 2 m r_+ omega
w = sp.Symbol('omega')
rpe = m + sp.sqrt(m**2 - a**2)
Kthr = (r**2 + a**2) * w - 2 * m * rpe * w
assert sp.simplify(Kthr - w * (r - rpe) * (r + rpe)) == 0
print("   omega = m_az Omega_H: K = omega (r - r_+)(r + r_+): OK")

# ---------------------------------------------------------------------------------------------------------
print("B. threshold frequency: numerics")
mp.mp.dps = 60
j = mp.mpc(0, 1)


def series_mul(u, v, N):
    return [sum(u[i] * v[n - i] for i in range(n + 1)) for n in range(N)]


def m_from_definition(eq, N=12):
    """Value at r_+ of (D_0^+)^4 R_{-2}^th, D_0^+ = d/dr - i K/Delta, K/Delta = omega (x + 2 r_+)/(x + r_+ - r_-), by power series in x."""
    p2, p1, p0 = eq.polys(eq.rp)
    f = [mp.mpc(1)]                                         # Frobenius coefficients for the exponent alpha = 2 (same recurrence as in teu_radial)
    alpha = 2
    for n in range(1, N):
        acc = mp.mpc(0)
        for jj, pj in enumerate(p2):
            i_ = n - jj + 2
            if 0 <= i_ < n:
                acc += pj * (alpha + i_) * (alpha + i_ - 1) * f[i_]
        for jj, pj in enumerate(p1):
            i_ = n - jj + 1
            if 0 <= i_ < n:
                acc += pj * (alpha + i_) * f[i_]
        for jj, pj in enumerate(p0):
            i_ = n - jj
            if 0 <= i_ < n:
                acc += pj * f[i_]
        f.append(-acc / (p2[2] * (alpha + n) * (alpha + n - 1) + p1[1] * (alpha + n) + p0[0]))
    ser = [mp.mpc(0), mp.mpc(0)] + f[:N - 2]               # R = x^2 (1 + f_1 x + ...)
    e_ = eq.eps
    geo = [(-1)**n / e_**(n + 1) for n in range(N)]         # 1/(x + eps)
    KD = series_mul([eq.w * 2 * eq.rp, eq.w] + [mp.mpf(0)] * (N - 2), geo, N)
    for _ in range(4):
        der = [(n + 1) * ser[n + 1] for n in range(N - 1)] + [mp.mpc(0)]
        prod = series_mul(KD, ser, N)
        ser = [der[n] - j * prod[n] for n in range(N)]
    return ser[0]


def B_amplitudes(eq, alpha):
    """Components (B_inc, B_ref) on (R^{infty,in}, R^{infty,out}) of the Frobenius solution of exponent alpha at the horizon."""
    rmax = 90 / abs(eq.w)
    x0 = eq.eps / 4
    R, dR = eq.frobenius(alpha, x0)
    r0 = eq.rp + x0
    while r0 < rmax:
        r1 = min(rmax, r0 + (r0 - eq.rp) / 2)
        R, dR = eq.taylor_step(r0, R, dR, r1)
        r0 = r1
    (Ro, dRo), (Ri, dRi) = eq.infinity_series(+1, rmax), eq.infinity_series(-1, rmax)
    det = Ri * dRo - Ro * dRi
    return (R * dRo - Ro * dR) / det, (Ri * dR - R * dRi) / det


worst = mp.mpf(0)
for (av, mzv, lcase) in (('0.6', 2, None), ('0.9', 1, None), ('0.8', 3, 3), ('0.95', 2, 2), ('0.5', -1, None)):
    am = mp.mpf(av)
    rp = 1 + mp.sqrt(1 - am**2)
    wv = mzv * am / (2 * rp)                               # omega = m_az Omega_H  (m = 1)
    lbar = mp.mpf(repr(lbar_true(lcase, mzv, float(am), float(wv)))) if lcase else mp.mpf('3.7')
    Cst = starobinsky(lbar, am, wv, mzv, mp.mpf(1))
    eq0 = Radial(0, 1, am, wv, mzv, lbar)
    assert abs(eq0.k) < mp.mpf(10)**(-55)
    Bi0, Br0 = B_amplitudes(eq0, 0)
    e0 = abs(abs(Bi0)**2 - abs(Br0)**2) / abs(Bi0)**2
    eqp, eqm = Radial(2, 1, am, wv, mzv, lbar - 4), Radial(-2, 1, am, wv, mzv, lbar)
    Bip, Brp = B_amplitudes(eqp, 0)                        # s = +2: exponent 0
    Bim, Brm = B_amplitudes(eqm, 2)                        # s = -2: exponent 2
    e1 = abs(Bip * mp.conj(Bim) - Brp * mp.conj(Brm)) / abs(Bip * mp.conj(Bim))
    Rp = 256 * wv**8 * abs(Brp)**2 / (Cst * abs(Bip)**2)
    Rm = Cst * abs(Brm)**2 / (256 * wv**8 * abs(Bim)**2)
    # proportionality constant n:  n B_2^inc = 16 w^4 B_-2^inc,  n B_2^ref = C B_-2^ref/(16 w^4)
    n1, n2 = 16 * wv**4 * Bim / Bip, Cst * Brm / (16 * wv**4 * Brp)
    e2 = abs(n1 - n2) / abs(n1)
    # relations (B_threshold_rel) for s = 0 and s = +-2, and |m|^2 = C/(r_+ - r_-)^4
    ee = eqp.eps
    mdef = m_from_definition(eqm)
    e4 = max(abs(mdef - n1) / abs(n1), abs(mdef - n2) / abs(n1))
    assert e4 < mp.mpf(10)**(-25)
    worst = max(worst, e4)
    e3 = max(abs(mp.conj(Br0) - Bi0) / abs(Bi0), abs(mp.conj(Brm) - ee**(-2) * Bip) / abs(Brm), abs(mp.conj(Bim) - ee**(-2) * Brp) / abs(Bim),
             abs(mp.conj(Brp) - ee**2 * Bim) / abs(Brp), abs(abs(n1)**2 - Cst / ee**4) / abs(n1)**2)
    worst = max(worst, e0, e1, abs(Rp - 1), abs(Rm - 1), e2, e3)
    assert max(e0, e1, abs(Rp - 1), abs(Rm - 1), e2, e3) < mp.mpf(10)**(-25)
    print("   a/m = %s, m_az = %2d, m omega = %s: |B_ref/B_inc| = 1 (s = 0), conserved form = 0, reflection coefficient = 1 (s = +-2): OK" % (av, mzv, mp.nstr(wv, 8)))
print("   largest discrepancy: %s  (%d s)" % (mp.nstr(worst, 3), time.time() - T0))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
