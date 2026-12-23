#!/usr/bin/env python3
"""
Checks of Sec. 9.5 of Vol. 2 (near-extremal Kerr black hole: zero-damped quasinormal modes), with the modules kerr_nearext.py
and kerr_qnm.py; produces the table gen/rin_ext_table.tex and the figure files gen/rin_ext_figA.tex, gen/rin_ext_figB.tex.

Usage:  python3 rin_check4.py          (about four minutes)

A. symbolic checks (SymPy): radial equation in the near-horizon variable y, near equation and its exponents, hypergeometric
   form, far equation (a = m, omega = mz/2m), reduction to Kummer's equation, normal form, Kummer's transformation,
   Laplace integral.
B. numerical checks (mpmath): Tricomi's function (connection formula, Laplace integral, asymptotics), connection coefficients
   of the near and far solutions, comparison of the exact solutions R^in and R^up with the near and far solutions,
   constants of the matching condition, argument principle, values of delta^2.
C. comparison with the exact quasinormal frequencies (Leaver's method): table, figure, eikonal limit of delta.
"""
import os
import sys
import time
import numpy as np
import mpmath as mp
import sympy as sp
import kerr_qnm as kq
import kerr_nearext as ne
import kerr_eikonal as ke

T0 = time.time()
mp.mp.dps = 30
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
HALF = mp.mpf(1) / 2

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, y, z, zeta, t = sp.symbols('r y z zeta t')
m, d = sp.symbols('m d', positive=True)
a, w, lam, q, dl = sp.symbols('a omega lambda q delta')
s, mz = sp.symbols('s m_z')
Rf = sp.Function('R')


def teukolsky(Rexpr, var, Delta, K, rr, mm=m, ww=w):
    """Left-hand side of the radial Teukolsky equation (e:teu:radial), multiplied by Delta, for R(var) with r = rr(var):
    Delta^(1-s) d/dr (Delta^(s+1) dR/dr) + [K^2 - 2 i s (r-m) K + Delta (4 i s omega r - lambda)] R."""
    dr = sp.diff(rr, var)
    D1 = sp.diff(Rexpr, var) / dr
    D2 = sp.diff(D1, var) / dr
    dDelta = sp.diff(Delta, var) / dr
    return Delta * (Delta * D2 + (s + 1) * dDelta * D1) + (K**2 - 2 * sp.I * s * (rr - mm) * K + Delta * (4 * sp.I * s * ww * rr - lam)) * Rexpr


# A1. variable y = (r - r_+)/d, d = r_+ - r_-: Delta = d^2 y (y+1), K = d [q + 2 r_+ omega y + d omega y^2], r - m = d (y + 1/2)
rp = m + d / 2
rm_ = m - d / 2
a2 = rp * rm_                                                   # a^2 = r_+ r_-
rr = rp + d * y
Delta_y = sp.expand(rr**2 - 2 * m * rr + a2)
assert sp.expand(Delta_y - d**2 * y * (y + 1)) == 0
Kq = d * q + w * (rr**2 - rp**2)                                # K = K_+ + omega (r^2 - r_+^2), K_+ = d q
calK = sp.expand(Kq / d)
assert sp.expand(calK - (q + 2 * rp * w * y + d * w * y**2)) == 0
E_exact = teukolsky(Rf(y), y, Delta_y, Kq, rr) / d**2
E_y = y * (y + 1) * (y * (y + 1) * sp.diff(Rf(y), y, 2) + (s + 1) * (2 * y + 1) * sp.diff(Rf(y), y)) \
    + (calK**2 - sp.I * s * (2 * y + 1) * calK + y * (y + 1) * (4 * sp.I * s * w * rr - lam)) * Rf(y)
assert sp.expand(E_exact - E_y) == 0
# near equation: calK -> q + m_z y, 4 i s omega r -> 2 i s m_z
E_near = lambda R_: y * (y + 1) * (y * (y + 1) * sp.diff(R_, y, 2) + (s + 1) * (2 * y + 1) * sp.diff(R_, y)) \
    + ((q + mz * y)**2 - sp.I * s * (2 * y + 1) * (q + mz * y) + y * (y + 1) * (2 * sp.I * s * mz - lam)) * R_
# with 2 r_+ omega = m_z a/m + d q/m (omega = m_z Omega_H + 2 kappa q), the difference is O(d) at fixed y, q:
aa = sp.sqrt(a2)
w_q = mz * aa / (2 * m * rp) + 2 * q * d / (4 * m * rp)         # Omega_H = a/(2 m r_+), kappa = d/(4 m r_+)
assert sp.simplify(2 * rp * w_q - (mz * aa / m + d * q / m)) == 0
diff_near = sp.expand((E_y - E_near(Rf(y))).subs(w, w_q))
lead = sp.simplify(sp.limit(diff_near.subs(Rf(y), 1), d, 0))
assert lead == 0
print("   A1. radial equation in y = (r-r_+)/d: Delta = d^2 y(y+1), K/d = q + 2 r_+ omega y + d omega y^2; it reduces to the near equation when d -> 0 at fixed y, q (2 r_+ omega = m_z a/m + d q/m): OK")

# A2. exponents of the near equation; lambda = m_z^2 - delta^2 - (s+1/2)^2
lam_d = mz**2 - dl**2 - (s + sp.Rational(1, 2))**2
rho = sp.symbols('rho')
ind0 = sp.expand(sp.limit(sp.expand(E_near(y**rho) / y**rho), y, 0))
assert sp.expand(ind0 - (rho - sp.I * q) * (rho + sp.I * q + s)) == 0
tt = sp.symbols('tt')
ind1 = sp.expand(sp.limit(sp.expand(E_near((y + 1)**rho) / (y + 1)**rho).subs(y, tt - 1), tt, 0))
assert sp.expand(ind1 - (rho - sp.I * (mz - q)) * (rho + sp.I * (mz - q) + s)) == 0
indinf = sp.expand(sp.limit(sp.expand(E_near(y**rho) / y**rho) / y**2, y, sp.oo)).subs(lam, lam_d)
assert sp.expand(indinf - (rho + s + sp.Rational(1, 2) - sp.I * dl) * (rho + s + sp.Rational(1, 2) + sp.I * dl)) == 0
print("   A2. exponents of the near equation: (i q, -s - i q) at y = 0, (i(m_z-q), -s - i(m_z-q)) at y = -1, -s - 1/2 +- i delta at infinity: OK")

# A3. R = y^(-s-iq) (1+y)^(i(m_z-q)) u(-y): u obeys the hypergeometric equation with
an = sp.Rational(1, 2) + sp.I * mz - 2 * sp.I * q - sp.I * dl
bn = sp.Rational(1, 2) + sp.I * mz - 2 * sp.I * q + sp.I * dl
cn = 1 - s - 2 * sp.I * q
uf = sp.Function('u')
Rn = y**(-s - sp.I * q) * (1 + y)**(sp.I * (mz - q)) * uf(y)        # u as a function of y; in x = -y the equation is the standard one
hyp_y = -(y * (1 + y) * sp.diff(uf(y), y, 2) + (cn + (an + bn + 1) * y) * sp.diff(uf(y), y) + an * bn * uf(y))   # x(1-x)u_xx + [c-(a+b+1)x]u_x - ab u, x = -y
res = sp.simplify(sp.expand(sp.simplify(E_near(Rn).subs(lam, lam_d) / (y**(-s - sp.I * q) * (1 + y)**(sp.I * (mz - q)))) + y * (1 + y) * hyp_y))
assert res == 0, res
print("   A3. near equation = hypergeometric equation in x = -y for u = y^(s+iq) (1+y)^(-i(m_z-q)) R, with (a, b, c) = (1/2 + i m_z - 2 i q -+ i delta, 1 - s - 2 i q): OK")

# A4. far equation: a = m, omega = m_z/(2m), z = r - m
K_ext = (((m + z)**2 + m**2) * mz / (2 * m) - m * mz)
assert sp.expand(K_ext - mz * z * (z + 2 * m) / (2 * m)) == 0
E_ext = sp.expand(teukolsky(Rf(z), z, z**2, K_ext, m + z, ww=mz / (2 * m)) / z**2)
E_far = lambda R_: z**2 * sp.diff(R_, z, 2) + 2 * (s + 1) * z * sp.diff(R_, z) + (mz**2 * z**2 / (4 * m**2) + (mz**2 + sp.I * s * mz) * z / m + mz**2 - lam) * R_
assert sp.expand(E_ext - E_far(Rf(z))) == 0
# A5. R = z^(-s-1/2+i delta) e^(-zeta/2) w(zeta), zeta = -i m_z z/m: Kummer's equation with a_f = 1/2 + s - i m_z + i delta, b_f = 1 + 2 i delta
af = sp.Rational(1, 2) + s - sp.I * mz + sp.I * dl
bf = 1 + 2 * sp.I * dl
wf = sp.Function('w')
zz = sp.symbols('Z')                                             # Z = zeta
z_of = sp.I * m * zz / mz
Rz = z_of**(-s - sp.Rational(1, 2) + sp.I * dl) * sp.exp(-zz / 2) * wf(zz)
dZ = lambda f: sp.diff(f, zz) / sp.diff(z_of, zz)
E_far_Z = z_of**2 * dZ(dZ(Rz)) + 2 * (s + 1) * z_of * dZ(Rz) + (mz**2 * z_of**2 / (4 * m**2) + (mz**2 + sp.I * s * mz) * z_of / m + mz**2 - lam_d) * Rz
kummer = zz * sp.diff(wf(zz), zz, 2) + (bf - zz) * sp.diff(wf(zz), zz) - af * wf(zz)
res = sp.simplify(sp.expand(sp.simplify(E_far_Z / (z_of**(-s - sp.Rational(1, 2) + sp.I * dl) * sp.exp(-zz / 2)))) - zz * kummer)
assert res == 0, res
print("   A4-A5. far equation z^2 R'' + 2(s+1) z R' + [m_z^2 z^2/4m^2 + (m_z^2 + i s m_z) z/m + m_z^2 - lambda] R = 0; Kummer's equation for w, (a_f, b_f) = (1/2 + s - i m_z + i delta, 1 + 2 i delta): OK")

# A6. Kummer's equation: normal form, Kummer's transformation, Laplace integral
A_, B_ = sp.symbols('A B')
zz = sp.symbols('Z', positive=True)
Qk = -sp.Rational(1, 4) + (B_ / 2 - A_) / zz + (B_ / 2) * (1 - B_ / 2) / zz**2
kum = lambda f, aa_, bb_: zz * sp.diff(f, zz, 2) + (bb_ - zz) * sp.diff(f, zz) - aa_ * f
# the two identities are identities between linear differential operators of order two: it suffices to check them on 1, Z, Z^2
for Wt in (sp.Integer(1), zz, zz**2):
    wexpr = zz**(-B_ / 2) * sp.exp(zz / 2) * Wt
    res = sp.simplify(sp.expand(sp.simplify(kum(wexpr, A_, B_) / (zz**(-B_ / 2) * sp.exp(zz / 2)))) - zz * (sp.diff(Wt, zz, 2) + Qk * Wt))
    assert res == 0, res
    wexpr = zz**(1 - B_) * Wt
    res = sp.simplify(sp.expand(sp.simplify(kum(wexpr, A_, B_) / zz**(-B_))) - zz * kum(Wt, A_ - B_ + 1, 2 - B_))
    assert res == 0, res
# Laplace integral: with f = t^(a-1) (1+t)^(b-a-1) and G = e^(-zeta t) t^a (1+t)^(b-a) = e^(-zeta t) t (1+t) f, the integrand of
# zeta I'' + (b - zeta) I' - a I is e^(-zeta t) [zeta t^2 - (b - zeta) t - a] f = -dG/dt
tp = sp.symbols('t', positive=True)
G_ = sp.exp(-zz * tp) * tp**A_ * (1 + tp)**(B_ - A_)
logder = sp.simplify(sp.diff(G_, tp) / G_ * tp * (1 + tp))           # t (1+t) G'/G
assert sp.expand(logder + (zz * tp**2 - (B_ - zz) * tp - A_)) == 0
print("   A6. Kummer's equation: normal form W'' + [-1/4 + (b/2-a)/zeta + (b/2)(1-b/2)/zeta^2] W = 0 for W = zeta^(b/2) e^(-zeta/2) w; zeta^(1-b) v with v solution for (a-b+1, 2-b); Laplace integrand = -d/dt[e^(-zeta t) t^a (1+t)^(b-a)]: OK")
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical checks")
tiny = mp.mpf(10)**(-20)
# B1. Tricomi's function. Independent computation (no connection formula): asymptotic series at zeta = 80, summed to its
# smallest term, then continuation of the solution of Kummer's equation by Taylor series (inwards along the real axis, then
# along the circle |zeta| = 3 to the negative imaginary axis, then inwards).
def taylor_step(A, B, C0, xc, w0, w1, h, J=90):
    """One step of the Taylor-series method for A(x) w'' + B(x) w' + C0 w = 0, A = (A0, A1, A2), B = (B0, B1) being the
    coefficients of the polynomials A and B in powers of x - xc; returns (w, w') at xc + h."""
    A0, A1, A2 = A
    B0, B1 = B
    c = [w0, w1]
    for j in range(J):
        c.append(-((A1 * j + B0) * (j + 1) * c[j + 1] + (A2 * j * (j - 1) + B1 * j + C0) * c[j]) / (A0 * (j + 2) * (j + 1)))
    w = mp.fsum(c[j] * h**j for j in range(J + 2))
    dw = mp.fsum(j * c[j] * h**(j - 1) for j in range(1, J + 2))
    return w, dw


def U_independent(av, bv, targets):
    """U(a, b, zeta) at the points of `targets` (list of ('real', x) with 0 < x < 80, or ('imag', x) for zeta = -i x, x <= 3)."""
    z0 = mp.mpf(80)
    term, ssum, dsum, k = mp.mpf(1), mp.mpf(0), mp.mpf(0), 0
    while True:                                                    # z^(-a) sum_k (a)_k (a-b+1)_k / k! (-1/z)^k
        ssum += term
        dsum += -(av + k) * term / z0
        nxt = term * (av + k) * (av - bv + 1 + k) / ((k + 1) * (-z0))
        if abs(nxt) > abs(term) and k > abs(av) + abs(bv) + 5:
            break
        term, k = nxt, k + 1
    w, dw = z0**(-av) * ssum, z0**(-av) * dsum
    kum_step = lambda zc, w_, dw_, h: taylor_step((zc, 1, 0), (bv - zc, -1), -av, zc, w_, dw_, h)
    out = {}
    zc = z0

    def go(zc_, w_, dw_, zt):
        while abs(zt - zc_) > mp.mpf(10)**(-25):
            h = zt - zc_
            if abs(h) > 0.35 * abs(zc_):
                h = h / abs(h) * 0.35 * abs(zc_)
            w_, dw_ = kum_step(zc_, w_, dw_, h)
            zc_ = zc_ + h
        return zt, w_, dw_
    for kind, x in sorted([t_ for t_ in targets if t_[0] == 'real'], key=lambda t_: -float(t_[1])):
        zc, w, dw = go(zc, w, dw, mp.mpf(x))
        out[(kind, x)] = w
    zc, w, dw = go(zc, w, dw, mp.mpf(3))
    for i_ in range(1, 9):                                         # quarter of the circle |zeta| = 3, clockwise
        zc, w, dw = go(zc, w, dw, 3 * mp.exp(-1j * mp.pi * i_ / 16))
    for kind, x in sorted([t_ for t_ in targets if t_[0] == 'imag'], key=lambda t_: -float(t_[1])):
        zc, w, dw = go(zc, w, dw, -1j * mp.mpf(x))
        out[(kind, x)] = w
    return out


U_formula = lambda av, bv, zv: mp.gamma(1 - bv) / mp.gamma(av - bv + 1) * mp.hyp1f1(av, bv, zv) + mp.gamma(bv - 1) / mp.gamma(av) * zv**(1 - bv) * mp.hyp1f1(av - bv + 1, 2 - bv, zv)
worst = 0
TG = [('real', '2.5'), ('real', '0.3'), ('imag', '3'), ('imag', '0.8'), ('imag', '0.05')]
for (av, bv) in ((mp.mpc('0.7', '0.4'), mp.mpc('0.3', '1.1')), (mp.mpc('-1.5', '-1.6'), mp.mpc('1', '4.1')), (mp.mpc('2.5', '0.3'), mp.mpc('1', '0.77')),
                 (mp.mpc('-0.17', '-1'), mp.mpc('-0.34', '0')), (mp.mpc('1.17', '-1'), mp.mpc('2.34', '0'))):
    ind = U_independent(av, bv, TG)
    for (kind, x) in TG:
        zv = mp.mpf(x) if kind == 'real' else mp.mpc(0, -mp.mpf(x))
        worst = max(worst, abs(ind[(kind, x)] / U_formula(av, bv, zv) - 1))
        assert abs(U_formula(av, bv, zv) / (zv**(1 - bv) * U_formula(av - bv + 1, 2 - bv, zv)) - 1) < tiny          # Kummer's transformation
        assert abs(mp.hyperu(av, bv, zv) / U_formula(av, bv, zv) - 1) < tiny                                           # library function (same formula)
    if av.real > 0:
        zv = mp.mpf('1.3')
        lap = mp.quad(lambda tt_: mp.exp(-zv * tt_) * tt_**(av - 1) * (1 + tt_)**(bv - av - 1), [0, 1, 10, mp.inf]) / mp.gamma(av)
        assert abs(lap / U_formula(av, bv, zv) - 1) < mp.mpf(10)**(-15)
assert worst < mp.mpf(10)**(-20), worst
print("   B1. U(a,b,zeta) = Gamma(1-b)/Gamma(a-b+1) M(a,b,zeta) + Gamma(b-1)/Gamma(a) zeta^(1-b) M(a-b+1,2-b,zeta) against an independent computation (asymptotic series at zeta = 80 + Taylor continuation; 5 pairs (a,b), 5 points incl. arg zeta = -pi/2): %s; Kummer's transformation; Laplace integral: OK" % mp.nstr(worst, 2))


def setup(sv, l, mzv):
    d2 = ne.delta2(sv, l, mzv)
    return d2, ne.delta_root(d2), ne.A_extremal(sv, l, mzv)


def near_coeffs(sv, mzv, qv, dv):
    """N_+, N_-: R^near ~ N_+ y^(-s-1/2+i delta) + N_- y^(-s-1/2-i delta) for y -> infinity"""
    g = mp.gamma
    a_, b_, c_ = HALF + 1j * mzv - 2j * qv - 1j * dv, HALF + 1j * mzv - 2j * qv + 1j * dv, 1 - sv - 2j * qv
    return g(c_) * g(2j * dv) / (g(b_) * g(c_ - a_)), g(c_) * g(-2j * dv) / (g(a_) * g(c_ - b_))


def far_coeffs(sv, mzv, dv):
    """F_+, F_-: R^far ~ F_+ z^(-s-1/2+i delta) + F_- z^(-s-1/2-i delta) for z -> 0 (m = 1)"""
    g = mp.gamma
    return g(-2j * dv) / g(HALF + sv - 1j * mzv - 1j * dv), g(2j * dv) * mp.exp(-2j * dv * (mp.log(mzv) - 1j * mp.pi / 2)) / g(HALF + sv - 1j * mzv + 1j * dv)


def R_near(sv, mzv, qv, dv, yv):
    a_, b_, c_ = HALF + 1j * mzv - 2j * qv - 1j * dv, HALF + 1j * mzv - 2j * qv + 1j * dv, 1 - sv - 2j * qv
    return yv**(-sv - 1j * qv) * (1 + yv)**(1j * (mzv - qv)) * mp.hyp2f1(a_, b_, c_, -yv)


def R_near_independent(sv, mzv, qv, dv, yv):
    """Same function, the hypergeometric function being computed by its series at y = 0.4 and continued to y by Taylor series
    of the equation y(1+y) u'' + [c + (a+b+1) y] u' + a b u = 0 (no connection formula)."""
    a_, b_, c_ = HALF + 1j * mzv - 2j * qv - 1j * dv, HALF + 1j * mzv - 2j * qv + 1j * dv, 1 - sv - 2j * qv
    yc = mp.mpf('0.4')
    u = mp.hypsum(2, 1, (), [a_, b_, c_], -yc) if False else mp.fsum(mp.rf(a_, j) * mp.rf(b_, j) / (mp.rf(c_, j) * mp.factorial(j)) * (-yc)**j for j in range(200))
    du = mp.fsum(-j * mp.rf(a_, j) * mp.rf(b_, j) / (mp.rf(c_, j) * mp.factorial(j)) * (-yc)**(j - 1) for j in range(1, 200))
    while abs(yv - yc) > mp.mpf(10)**(-25):
        h = min(yv - yc, mp.mpf('0.35') * yc)
        u, du = taylor_step((yc * (1 + yc), 1 + 2 * yc, 1), (c_ + (a_ + b_ + 1) * yc, a_ + b_ + 1), a_ * b_, yc, u, du, h)
        yc = yc + h
    return yv**(-sv - 1j * qv) * (1 + yv)**(1j * (mzv - qv)) * u


def R_far(sv, mzv, dv, zv):
    return zv**(-sv - HALF + 1j * dv) * mp.exp(1j * mzv * zv / 2) * U_formula(HALF + sv - 1j * mzv + 1j * dv, 1 + 2j * dv, -1j * mzv * zv)


# B2-B3. connection coefficients (two modes: delta real and imaginary)
for (sv, l, mzv) in ((-2, 2, 2), (0, 1, 1), (-1, 1, 1)):
    d2, dv, Aex = setup(sv, l, mzv)
    qv = mp.mpc('0.31', '-0.27')
    Np, Nm = near_coeffs(sv, mzv, qv, dv)
    errs = []
    for yv in (mp.mpf(200), mp.mpf(2000)):
        approx = Np * yv**(-sv - HALF + 1j * dv) + Nm * yv**(-sv - HALF - 1j * dv)
        errs.append(abs(R_near_independent(sv, mzv, qv, dv, yv) / approx - 1))
        assert abs(R_near_independent(sv, mzv, qv, dv, yv) / R_near(sv, mzv, qv, dv, yv) - 1) < mp.mpf(10)**(-15)
    assert errs[1] < errs[0] / 5 and errs[1] < 0.02, (sv, l, mzv, errs)
    Fp, Fm = far_coeffs(sv, mzv, dv)
    errs = []
    for zv in (mp.mpf('1e-2'), mp.mpf('1e-3')):
        approx = Fp * zv**(-sv - HALF + 1j * dv) + Fm * zv**(-sv - HALF - 1j * dv)
        errs.append(abs(R_far(sv, mzv, dv, zv) / approx - 1))
    assert errs[1] < errs[0] / 5 and errs[1] < 0.02, (sv, l, mzv, errs)
    # the matching condition N_+/N_- = (F_+/F_-) sigma^(2 i delta) is calG(q) = calC sigma^(2 i delta)
    sig = mp.mpf('1e-3')
    lhs = (Np / Nm) / ((Fp / Fm) * mp.exp(2j * dv * mp.log(sig)))
    rhs = ne.calG(qv, mzv, dv) / (ne.calC(sv, mzv, dv) * mp.exp(2j * dv * mp.log(sig)))
    assert abs(lhs / rhs - 1) < tiny
print("   B2-B3. large-y behaviour of the near solution (N_+-; the solution is continued from y = 0.4 by Taylor series) and small-z behaviour of the far solution (F_+-), errors O(1/y), O(z); N_+/N_- = (F_+/F_-) sigma^(2 i delta) <=> calG(q) = calC sigma^(2 i delta): OK")
sys.stdout.flush()

# B4. the exact solutions R^in and R^up (RadialC) against the near and far solutions: logarithmic derivatives
for (sv, l, mzv) in ((-2, 2, 2), (0, 1, 1)):
    d2, dv, Aex = setup(sv, l, mzv)
    qv = mp.mpc('0.3', '-0.2')
    E_n, E_f = [], []
    for eps in ('1e-6', '1e-10'):
        av = 1 - mp.mpf(eps)
        rpv, rmv, OmH, kap = ne.horizon(av)
        dd = rpv - rmv
        wv_ = mzv * OmH + 2 * kap * qv
        A_true = kq.angular_eig(sv, l, mzv, av * wv_, guess=Aex)          # separation constant of the near-extremal black hole
        assert abs(A_true - Aex) < 30 * dd
        rad = kq.RadialC(sv, 1, av, wv_, mzv, A_true - 2 * av * mzv * wv_ + (av * wv_)**2)
        en, ef = [], []
        for yv in (mp.mpf('0.5'), mp.mpf(2), mp.mpf(8)):
            R_, dR_ = rad.in_at(rpv + dd * yv)
            en.append(abs(dR_ / R_ * dd / (mp.diff(lambda x: R_near(sv, mzv, qv, dv, x), yv) / R_near(sv, mzv, qv, dv, yv)) - 1))
        for zv in (mp.mpf('0.05'), mp.mpf('0.3'), mp.mpf(2)):
            R_, dR_ = rad.up_at(1 + zv)
            ef.append(abs(dR_ / R_ / (mp.diff(lambda x: R_far(sv, mzv, dv, x), zv) / R_far(sv, mzv, dv, zv)) - 1))
        E_n.append(en); E_f.append(ef)
    for i in range(3):
        # errors proportional to d: a factor 100 between eps = 1e-6 and 1e-10
        assert 60 < E_n[0][i] / E_n[1][i] < 140 and 60 < E_f[0][i] / E_f[1][i] < 140 and E_n[1][i] < 1e-3 and E_f[1][i] < 1e-3, (sv, i, E_n, E_f)
    if sv == -2:
        print("   B4. s = -2, l = m = 2, q = 0.3 - 0.2 i: |(R^in)'/R^in / (R^near)'/R^near - 1| at y = 0.5, 2, 8: %s (1-a = 1e-6), %s (1e-10);" % (", ".join(mp.nstr(x, 2) for x in E_n[0]), ", ".join(mp.nstr(x, 2) for x in E_n[1])))
        print("       |(R^up)'/R^up / (R^far)'/R^far - 1| at z = 0.05, 0.3, 2: %s (1e-6), %s (1e-10): errors proportional to d: OK" % (", ".join(mp.nstr(x, 2) for x in E_f[0]), ", ".join(mp.nstr(x, 2) for x in E_f[1])))
sys.stdout.flush()

# B5. constants: |calC| = e^(pi delta) cosh(pi (m+delta))/cosh(pi (m-delta)) for real delta; first correction; argument principle
MODES = [(-2, 2, 2), (-2, 3, 3), (-2, 2, 1), (-2, 3, 2), (-1, 1, 1), (-1, 2, 2), (0, 1, 1), (0, 2, 2), (0, 2, 1)]
DATA = {}
for (sv, l, mzv) in MODES:
    d2, dv, Aex = setup(sv, l, mzv)
    DATA[(sv, l, mzv)] = (d2, dv, Aex)
    C = ne.calC(sv, mzv, dv)
    if d2 > 0:
        assert abs(abs(C) / (mp.exp(mp.pi * dv) * mp.cosh(mp.pi * (mzv + dv)) / mp.cosh(mp.pi * (mzv - dv))) - 1) < tiny
        r0 = mp.sqrt(2 * dv * mp.sinh(2 * mp.pi * dv) / mp.pi) / (2 * abs(C))
        for sig in (mp.mpf('1e-2'), mp.mpf('1e-5')):
            fc = ne.first_correction(sv, mzv, dv, 0, sig)
            assert abs(abs(fc) / r0 - 1) < tiny
            qm = ne.q_matching(sv, mzv, dv, 0, sig)
            assert abs(1 / ne.calG(qm, mzv, dv) - mp.exp(-2j * dv * mp.log(sig)) / C) < mp.mpf(10)**(-18)
            assert abs(qm - ne.q_pole(mzv, dv, 0) - fc) < 12 * abs(fc)**2 + tiny, (sv, l, mzv, qm, fc)
    else:
        # delta = i |delta|: the correction is proportional to sigma^(2|delta|)
        f1, f2 = ne.first_correction(sv, mzv, dv, 0, mp.mpf('1e-3')), ne.first_correction(sv, mzv, dv, 0, mp.mpf('1e-5'))
        assert abs(f1 / f2 / mp.mpf(100)**(2 * abs(dv)) - 1) < tiny
        qm = ne.q_matching(sv, mzv, dv, 0, mp.mpf('1e-5'))
        assert abs(qm - ne.q_pole(mzv, dv, 0) - f2) < 30 * abs(f2)**2 + tiny
d2s = {k: float(v[0]) for k, v in DATA.items()}
assert abs(d2s[(-2, 2, 2)] - 4.2063) < 1e-4 and abs(d2s[(-1, 1, 1)] - 0.14739) < 1e-5 and abs(d2s[(0, 1, 1)] + 0.44971) < 1e-5 and abs(d2s[(-2, 2, 1)] + 3.6828) < 1e-4
# s <-> -s: same delta^2
for (l, mzv) in ((2, 2), (2, 1)):
    assert abs(ne.delta2(2, l, mzv) - DATA[(-2, l, mzv)][0]) < mp.mpf(10)**(-10)
assert abs(ne.delta2(1, 1, 1) - DATA[(-1, 1, 1)][0]) < mp.mpf(10)**(-10)
# sign of delta^2 for the modes l = m: positive for s = -2 (l >= 2), s = -1 (l >= 1), s = 0 (l >= 2), up to l = 8
for sv in (-2, -1, 0):
    for l in range(max(abs(sv), 1), 9):
        d2_ = ne.delta2(sv, l, l)
        assert (d2_ > 0) == (not (sv == 0 and l == 1)), (sv, l, d2_)


def count_zeros(sv, mzv, dv, sigma, x0, x1, y0, y1, N=3000):
    """(number of zeros) - (number of poles) of 1/calG(q) - sigma^(-2 i delta)/calC in the rectangle, by the argument principle"""
    rhs = mp.exp(-2j * dv * mp.log(sigma)) / ne.calC(sv, mzv, dv)
    h = lambda qq: complex(1 / ne.calG(qq, mzv, dv) - rhs)
    pts = [complex(x0 + (x1 - x0) * i / N, y0) for i in range(N)] + [complex(x1, y0 + (y1 - y0) * i / N) for i in range(N)] \
        + [complex(x1 - (x1 - x0) * i / N, y1) for i in range(N)] + [complex(x0, y1 - (y1 - y0) * i / N) for i in range(N)]
    v = np.array([h(mp.mpc(p)) for p in pts])
    v = np.append(v, v[0])
    return np.sum(np.angle(v[1:] / v[:-1])) / (2 * np.pi)


# delta^2 > 0: |calC| > e^(2 pi delta), so that the matching condition has no solution with |q| >> 1 (Stirling: calG ~ (-2iq)^(-2 i delta)
# would require arg(-2iq) = ln|calC|/(2 delta) > pi); limit of |r_n| for n -> infinity: sinh(2 pi delta)/(2 pi |calC|)
for key, (d2, dv, Aex) in DATA.items():
    if d2 > 0:
        C = ne.calC(key[0], key[2], dv)
        assert abs(C) > mp.exp(2 * mp.pi * dv)
        rn = [abs(ne.first_correction(key[0], key[2], dv, n_, mp.mpf(1))) for n_ in (0, 1, 2, 400)]
        lim = mp.sinh(2 * mp.pi * dv) / (2 * mp.pi * abs(C))
        assert rn[0] < rn[1] < rn[2] < rn[3] < lim and abs(rn[3] / lim - 1) < 0.02 * (1 + dv**2)
r222 = [float(abs(ne.first_correction(-2, 2, DATA[(-2, 2, 2)][1], n_, mp.mpf(1)))) for n_ in (0, 1, 2)]
assert abs(r222[0] - 2.4e-6) < 1e-7 and abs(r222[1] - 1.0e-5) < 1e-6 and abs(r222[2] - 2.3e-5) < 1e-6
# delta^2 < 0: the matching condition also has solutions with |q| of order 1/sigma, outside the domain of validity of the
# matching (q bounded): e.g. s = 0, l = m = 1: q sigma -> constant
dv = DATA[(0, 1, 1)][1]
qs = []
for sig, q0 in ((mp.mpf('1e-2'), mp.mpc('0.27', '7.67')), (mp.mpf('1e-5'), mp.mpc('-231', '7671'))):
    rhs = mp.exp(-2j * dv * mp.log(sig)) / ne.calC(0, 1, dv)
    qq = mp.findroot(lambda x: 1 / ne.calG(x, 1, dv) - rhs, q0, tol=mp.mpf(10)**(-18), maxsteps=100)
    assert abs(qq - q0) < 0.01 * abs(q0)
    qs.append(qq * sig)
assert abs(qs[0] / qs[1] - 1) < 0.1 and qs[0].imag > 0
print("       delta^2 < 0 (s = 0, l = m = 1): spurious solutions of the matching condition with q sigma = %s (sigma = 1e-2), %s (1e-5), i.e. |q| ~ 1/sigma" % (mp.nstr(qs[0], 4), mp.nstr(qs[1], 4)))
mp.mp.dps = 20
for (sv, l, mzv) in ((-1, 1, 1), (-2, 2, 2), (0, 2, 2)):
    c = count_zeros(sv, mzv, DATA[(sv, l, mzv)][1], mp.mpf('1e-5'), -300.3, 300.3, -5.1, 30.0, N=6000)
    assert abs(c) < 1e-6, (sv, l, mzv, c)
for (sv, l, mzv, expected) in ((-1, 1, 1, 0), (-2, 2, 2, 0), (0, 1, 1, -1)):
    dv = DATA[(sv, l, mzv)][1]
    for sig in (mp.mpf('1e-2'), mp.mpf('1e-5')):
        c = count_zeros(sv, mzv, dv, sig, -30.3, 30.3, -5.1, 3.0)
        assert abs(c - expected) < 1e-6, (sv, l, mzv, sig, c)
mp.mp.dps = 30
print("   B5. |calC| = e^(pi delta) cosh(pi(m+delta))/cosh(pi(m-delta)); first correction (radius sqrt(2 delta sinh(2 pi delta)/pi)/(2|calC|) for n = 0); delta^2 (s and -s agree);")
print("       argument principle in |Re q| < 30.3, -5.1 < Im q < 3: no solution of the matching condition other than the ten solutions close to q_0, ..., q_9;")
print("       for delta^2 > 0 [(-1,1,1), (-2,2,2), (0,2,2)], none either in |Re q| < 300.3, -5.1 < Im q < 30 (sigma = 1e-5); |calC| > e^(2 pi delta); |r_n| increases to sinh(2 pi delta)/(2 pi |calC|): OK")
print("       delta^2: " + ", ".join("(%d,%d,%d): %.4f" % (k[0], k[1], k[2], v) for k, v in d2s.items()))
sys.stdout.flush()

# ---------------------------------------------------------------------------------------------------------------------
print("C. comparison with the exact quasinormal frequencies")
sig_of = lambda e: 2 * mp.sqrt(mp.mpf(e) * (2 - mp.mpf(e)))          # sigma = d/m = 2 sqrt(1 - a^2/m^2)
EPS = [1e-5, 1e-6, 1e-7, 1e-8]
rows = []
for (sv, l, mzv) in MODES:
    d2, dv, Aex = DATA[(sv, l, mzv)]
    for n in ((0, 1, 2) if (sv, l, mzv) in ((-2, 2, 2), (-2, 2, 1), (-1, 1, 1)) else (0,)):
        res = ne.exact_near_extremal(sv, l, mzv, n, EPS, ne.q_matching(sv, mzv, dv, n, sig_of(EPS[0])), Aex)
        cs = []
        for (eps, wv, Av, qv) in res:
            qm = ne.q_matching(sv, mzv, dv, n, sig_of(eps))
            cs.append(abs(qv - complex(qm)) / float(sig_of(eps)))
        # the difference between the exact value and the solution of the matching condition is proportional to sigma
        assert max(cs) / min(cs) < 1.08 and cs[-1] * float(sig_of(EPS[-1])) < 2e-3, (sv, l, mzv, n, cs)
        eps, wv, Av, qv = res[-1]
        rows.append((sv, l, mzv, n, d2, ne.q_pole(mzv, dv, n), ne.q_matching(sv, mzv, dv, n, sig_of(eps)), qv, cs[-1], res))
cq = lambda x: "%.5f - %.5f\\,\\mathrm{i}" % (complex(x).real, -complex(x).imag) if complex(x).real >= 0 else "-%.5f - %.5f\\,\\mathrm{i}" % (-complex(x).real, -complex(x).imag)
with open(os.path.join(GEN, 'rin_ext_table.tex'), 'w') as fh:
    prev = None
    for (sv, l, mzv, n, d2, qp, qm, qe, c, res) in rows:
        if prev is not None and prev != (sv, l, mzv) and n == 0 and prev[0] != sv:
            fh.write("\\hline\n")
        first = (prev != (sv, l, mzv))
        fh.write("%s & %s & %s & %s & $%d$ & $%s$ & $%s$ & $%s$ & $%.2f$ \\\\\n"
                 % ("$%d$" % sv if first else "", "$%d$" % l if first else "", "$%d$" % mzv if first else "", "$%.4f$" % float(d2) if first else "", n, cq(qp), cq(qm), cq(qe), c))
        prev = (sv, l, mzv)
    fh.write("\\hline%\n")
print("   C1. (s,l,m,n): q_n, solution of the matching condition and exact q for 1-a/m = 1e-8, |difference|/sigma")
for (sv, l, mzv, n, d2, qp, qm, qe, c, res) in rows:
    print("        (%2d,%d,%d,%d): %s   %s   %.6f%+.6fi   %.3f" % (sv, l, mzv, n, mp.nstr(qp, 7), mp.nstr(qm, 7), qe.real, qe.imag, c))
# statements of the text
row = {(x[0], x[1], x[2], x[3]): x for x in rows}
# gravitational l = m = 2: -Im omega/kappa = -2 Im q -> n + 1/2; Re q < 0 (Re omega < m Omega_H)
for n in (0, 1, 2):
    assert abs(-2 * row[(-2, 2, 2, n)][7].imag - (n + 0.5)) < 2e-4 * (n + 1) and row[(-2, 2, 2, n)][7].real < 0
# scalar l = m = 1: damping (1/2 + |delta|) kappa = 1.1706 kappa
assert abs(-2 * row[(0, 1, 1, 0)][7].imag - 1.1706) < 2e-4 and abs(0.5 + float(abs(DATA[(0, 1, 1)][1])) - 1.17061) < 1e-5
# gravitational (2,1): the zero-damped modes n' = 0, 1, 2 are the overtones n = 2, 3, 4 of Sec. 9.3: at a = 0.9999 m
d2, dv, Aex = DATA[(-2, 2, 1)]
for n_, wref in ((0, 0.5003 - 0.0171j), (1, 0.5005 - 0.0242j), (2, 0.5006 - 0.0313j)):
    res = ne.exact_near_extremal(-2, 2, 1, n_, [1e-6, 3e-6, 1e-5, 3e-5, 1e-4], row[(-2, 2, 1, n_)][9][1][3], row[(-2, 2, 1, n_)][9][1][2])
    assert abs(res[-1][1] - wref) < 1.5e-4, (n_, res[-1][1])
print("        s = -2, (l,m) = (2,1): the zero-damped modes n = 0, 1, 2, continued to a = 0.9999 m, are the frequencies 0.5003-0.0171i, 0.5005-0.0242i, 0.5006-0.0313i of Sec. 9.3: OK")
sys.stdout.flush()

# C2. figure: (A) trajectory of q for the electromagnetic mode l = m = 1, n = 0; (B) -Im omega/kappa = -2 Im q for three modes
FIG = {}
eps_fig = [10**(-3 - j / 4) for j in range(0, 21)] + [10**(-8.5), 1e-9]
for (sv, l, mzv) in ((-1, 1, 1), (0, 1, 1), (-2, 2, 2)):
    d2, dv, Aex = DATA[(sv, l, mzv)]
    res = ne.exact_near_extremal(sv, l, mzv, 0, EPS[:2], ne.q_matching(sv, mzv, dv, 0, sig_of(EPS[0])), Aex)       # start at 1e-5, then go back to 1e-3
    back = ne.exact_near_extremal(sv, l, mzv, 0, [e for e in reversed(eps_fig) if e > 1.01e-5], res[0][3], res[0][2])
    forw = ne.exact_near_extremal(sv, l, mzv, 0, [e for e in eps_fig if e < 1.01e-5], res[0][3], res[0][2])
    FIG[(sv, l, mzv)] = sorted(back + forw, key=lambda x: -x[0])
dv = DATA[(-1, 1, 1)][1]
with open(os.path.join(GEN, 'rin_ext_figA.tex'), 'w') as fh:
    # closed curve described by the solution of the matching condition when sigma^(-2 i delta) describes the unit circle
    period = mp.exp(mp.pi / dv)
    pts = [ne.q_matching(-1, 1, dv, 0, mp.mpf('1e-4') * period**(-mp.mpf(i) / 120)) for i in range(121)]
    fh.write("\\draw[blue, thick] " + " -- ".join("(%.5f,%.5f)" % (float(p.real), float(p.imag)) for p in pts) + ";\n")
    fh.write("\\draw[blue, dashed] " + " -- ".join("(%.5f,%.5f)" % (float(p.real), float(p.imag)) for p in
             [ne.q_first(-1, 1, dv, 0, mp.mpf('1e-4') * period**(-mp.mpf(i) / 60)) for i in range(61)]) + ";\n")
    for (eps, wv, Av, qv) in FIG[(-1, 1, 1)]:
        fh.write("\\node[circle, fill, inner sep=0.9pt] at (%.5f,%.5f) {};\n" % (qv.real, qv.imag))
    qp = ne.q_pole(1, dv, 0)
    fh.write("\\draw (%.5f,%.5f) node {$\\times$};\n" % (float(qp.real), float(qp.imag)))
with open(os.path.join(GEN, 'rin_ext_figB.tex'), 'w') as fh:
    for key, col in (((-1, 1, 1), 'blue'), ((0, 1, 1), 'red'), ((-2, 2, 2), 'black')):
        dv_ = DATA[key][1]
        xs = [3 + i * 6 / 150 for i in range(151)]
        fh.write("\\draw[%s] " % col + " -- ".join("(%.4f,%.5f)" % (x, -2 * float(ne.q_matching(key[0], key[2], dv_, 0, sig_of(10**(-x))).imag)) for x in xs) + ";\n")
        for (eps, wv, Av, qv) in FIG[key]:
            fh.write("\\node[circle, fill=%s, inner sep=0.9pt] at (%.4f,%.5f) {};\n" % (col, -np.log10(eps), -2 * qv.imag))
# the exact points approach the curve of the matching condition; amplitude of the oscillation of -Im(omega)/kappa for s = -1
dq = [abs(qv - complex(ne.q_matching(-1, 1, dv, 0, sig_of(eps)))) / float(sig_of(eps)) for (eps, wv, Av, qv) in FIG[(-1, 1, 1)]]
assert max(dq[8:]) / min(dq[8:]) < 1.15
r0 = float(mp.sqrt(2 * dv * mp.sinh(2 * mp.pi * dv) / mp.pi) / (2 * abs(ne.calC(-1, 1, dv))))
ims = [-2 * float(ne.q_matching(-1, 1, dv, 0, mp.mpf('1e-4') * mp.exp(mp.pi / dv)**(-mp.mpf(i) / 120)).imag) for i in range(121)]
print("   C2. figure files written; electromagnetic l = m = 1: delta = %.5f, radius of the circle %.5f, -Im(omega)/kappa oscillates between %.4f and %.4f with the period %.3e in sigma (%.3e in 1-a/m)"
      % (float(dv), r0, min(ims), max(ims), float(mp.exp(mp.pi / dv)), float(mp.exp(2 * mp.pi / dv))))
assert abs(r0 - 0.0159) < 2e-4 and abs(min(ims) - 0.468) < 2e-3 and abs(max(ims) - 0.534) < 3e-3
# values quoted in Sec. 9.3 for this mode: -Im omega/kappa = 0.55, 0.53, 0.50 for 1-a/m = 1e-4, 1e-5, 1e-6
for eps, val in ((1e-4, 0.55), (1e-5, 0.53), (1e-6, 0.50)):
    qv = [x for x in FIG[(-1, 1, 1)] if abs(np.log10(x[0] / eps)) < 1e-6][0][3]
    assert abs(-2 * qv.imag - val) < 0.006
sys.stdout.flush()

# C3. eikonal limit: delta^2/m^2 -> (3 m^2 - q)/(4 m^2), q being the Carter constant of the orbit r_0 = m, b = 2m of the extremal
#     black hole with m/(l+1/2) = mu = 2/(j + 2)
def q_of_mu(mu):
    f = lambda qq: 2 / ((lambda L: ((qq + 4) * L[0] + L[1] - 4 * L[2]) / (2 * mp.pi))(ke.theta_integrals(1, 2, qq, closed_form=True)) + 2) - mu
    return mp.findroot(f, (mp.mpf('0.05'), mp.mpf('6')), solver='anderson')


out = []
for (l, mzv) in ((10, 10), (20, 20), (40, 40), (20, 18), (40, 36), (20, 14), (40, 28)):
    d2 = ne.delta2(-2, l, mzv)
    mu = mp.mpf(mzv) / (l + HALF)
    eik = (3 - q_of_mu(mu)) / 4
    out.append((l, mzv, float(d2 / mzv**2), float(eik)))
for i, j in ((0, 1), (1, 2), (3, 4), (5, 6)):
    e1, e2 = abs(out[i][2] - out[i][3]), abs(out[j][2] - out[j][3])
    assert e2 < 0.32 * e1 and e2 < 0.03, (out[i], out[j])
assert out[5][2] < 0 and out[6][2] < 0 and out[4][2] > 0           # mu = 0.68 < mu_c: delta^2 < 0; mu = 0.89 > mu_c: delta^2 > 0
print("   C3. eikonal limit, s = -2: (l, m): delta^2/m^2, (3 - q/m^2)/4: " + "; ".join("(%d,%d): %.4f, %.4f" % x for x in out) + ": OK")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
