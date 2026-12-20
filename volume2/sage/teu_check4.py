#!/usr/bin/env python3
"""
Chapter 7 (teu): the Teukolsky equation -- part 4 (Sasaki-Nakamura transformation, s = -2).

  A. general first-order transformation chi = alpha R + (beta/Delta) R' of the radial equation Delta^2 (R'/Delta)' = V R
  B. Sasaki-Nakamura choice chi = r^2 Delta D D (R/r^2), D = d/dr - iK/Delta : alpha, beta, eta = c0 + c1/r + ... + c4/r^4
  C. equation for X = (r^2+a^2)^(1/2) chi/Delta in terms of r_*; limits of F and U; Schwarzschild limit (Regge-Wheeler)
  D. numerical checks: X built from R^in obeys the Sasaki-Nakamura equation; amplitudes at the horizon and at infinity
"""
import time
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import roots_jacobi, eval_jacobi

T0 = time.time()
I = sp.I
r = sp.Symbol('r', positive=True)

# ----------------------------------------------------------------------------------------------------------------------
print("A. general transformation")
al, be, V, Dl = [sp.Function(n)(r) for n in ('alpha', 'beta', 'V', 'Delta')]
R = sp.Function('R')(r)
R0, R1 = sp.symbols('R0 R1')


def reduce_R(e, Vf, Dlf):
    """eliminate R'' (and R''') with Delta^2 (R'/Delta)' = V R, i.e. R'' = Delta' R'/Delta + V R/Delta"""
    R2 = sp.diff(Dlf, r) / Dlf * sp.Derivative(R, r) + Vf / Dlf * R
    R3 = sp.diff(R2, r).subs(sp.Derivative(R, (r, 2)), R2)
    e = e.subs(sp.Derivative(R, (r, 3)), R3).subs(sp.Derivative(R, (r, 2)), R2)
    return e.subs(sp.Derivative(R, r), R1).subs(R, R0)


chi = al * R + be / Dl * sp.diff(R, r)
p_ = al + sp.diff(be, r) / Dl
a1 = sp.diff(al, r) + be * V / Dl**2
eta = al * p_ - be / Dl * a1
chi_r = reduce_R(chi, V, Dl)
dchi_r = reduce_R(sp.diff(chi, r), V, Dl)
assert sp.simplify(dchi_r - (a1 * R0 + p_ * R1)) == 0
# inversion
assert sp.simplify((p_ * chi_r - be / Dl * dchi_r) / eta - R0) == 0
assert sp.simplify((al * dchi_r - a1 * chi_r) / eta - R1) == 0
# equation for chi:  Delta^2 (chi'/Delta)' - Delta (eta'/eta) chi' - U1 chi = 0
U1_det = Dl / eta * ((sp.diff(a1, r) + p_ * V / Dl) * p_ - (a1 + sp.diff(p_, r) + p_ * sp.diff(Dl, r) / Dl) * a1)
U1_SN = V + Dl**2 / be * (sp.diff(2 * al + sp.diff(be, r) / Dl, r) - sp.diff(eta, r) / eta * (al + sp.diff(be, r) / Dl))
lhs = Dl**2 * sp.diff(sp.diff(chi, r) / Dl, r) - Dl * sp.diff(eta, r) / eta * sp.diff(chi, r)
lhs_r = reduce_R(lhs.doit(), V, Dl)
for U1 in (U1_det, U1_SN):
    d_ = sp.together((lhs_r - U1 * chi_r).doit())
    num = sp.expand(sp.fraction(d_)[0])
    assert num == 0
# Wronskian: chi_1 chi_2' - chi_2 chi_1' = eta (R_1 R_2' - R_2 R_1')
Ra, Rb, dRa, dRb = sp.symbols('Ra Rb dRa dRb')
chi_a, chi_b = al * Ra + be / Dl * dRa, al * Rb + be / Dl * dRb
dchi_a, dchi_b = a1 * Ra + p_ * dRa, a1 * Rb + p_ * dRb
assert sp.simplify(chi_a * dchi_b - chi_b * dchi_a - eta * (Ra * dRb - Rb * dRa)) == 0
# removal of the first-derivative term:  X = eta^(1/2) Z  =>  Z'' - (U + F^2/4 - F'/2) Z = 0  when  X'' - F X' - U X = 0, F = eta'/eta  (x generic variable)
xg = sp.Symbol('x')
etaf, Zf, Uf = sp.Function('eta')(xg), sp.Function('Z')(xg), sp.Function('U')(xg)
Ff = sp.diff(etaf, xg) / etaf
Xf = sp.sqrt(etaf) * Zf
e_ = sp.diff(Xf, xg, 2) - Ff * sp.diff(Xf, xg) - Uf * Xf - sp.sqrt(etaf) * (sp.diff(Zf, xg, 2) - (Uf + Ff**2 / 4 - sp.diff(Ff, xg) / 2) * Zf)
assert sp.simplify(e_) == 0
print("   chi' , inversion, equation for chi with U1 (two equivalent expressions), Wronskian, Z-form: OK  (%d s)" % (time.time() - T0))

# ----------------------------------------------------------------------------------------------------------------------
print("B. Sasaki-Nakamura transformation")
m, a, w, lb = sp.symbols('m a omega lambdabar')
kk = sp.Symbol('k_az')
Dk = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * kk
Vt = -(K**2 + 4 * I * (r - m) * K) / Dk + 8 * I * w * r + lb
# the s = -2 radial operator is Delta^2 (R'/Delta)' - Vt R
Rf = sp.Function('R')(r)
rad_m2 = Dk**2 * sp.diff(sp.diff(Rf, r) / Dk, r) + ((K**2 + 4 * I * (r - m) * K) / Dk - 8 * I * w * r - lb) * Rf
assert sp.simplify((rad_m2 - (Dk**2 * sp.diff(sp.diff(Rf, r) / Dk, r) - Vt * Rf)).doit()) == 0
Dp = lambda F: sp.diff(F, r) - I * K / Dk * F
chi_def = reduce_R((r**2 * Dk * Dp(Dp(R / r**2))).doit(), Vt, Dk)
beta_t = 2 * Dk * (-I * K + r - m - 2 * Dk / r)
alpha_t = -I * K * beta_t / Dk**2 + 3 * I * sp.diff(K, r) + lb + 6 * Dk / r**2
assert sp.simplify(chi_def - (alpha_t * R0 + beta_t / Dk * R1)) == 0
assert sp.simplify(alpha_t - (-2 * K**2 / Dk - 2 * I * (r - m) * K / Dk + 4 * I * K / r + 6 * I * w * r + lb + 6 * Dk / r**2)) == 0
p_t = alpha_t + sp.diff(beta_t, r) / Dk
a1_t = sp.diff(alpha_t, r) + beta_t * Vt / Dk**2
eta_t = sp.simplify(alpha_t * p_t - beta_t / Dk * a1_t)
c0 = lb * (lb + 2) - 12 * I * m * w - 12 * a * w * (a * w - kk)
c1 = 8 * I * a * (3 * a * w - lb * (a * w - kk))
c2 = -24 * I * a * m * (a * w - kk) + 12 * a**2 * (1 - 2 * (a * w - kk)**2)
c3 = 24 * I * a**3 * (a * w - kk) - 24 * m * a**2
c4 = 12 * a**4
eta_text = c0 + c1 / r + c2 / r**2 + c3 / r**3 + c4 / r**4
assert sp.simplify(eta_t - eta_text) == 0
print("   alpha, beta, eta = c0 + c1/r + c2/r^2 + c3/r^3 + c4/r^4: OK  (%d s)" % (time.time() - T0))

# ----------------------------------------------------------------------------------------------------------------------
print("C. equation for X")
eta_ = eta_text
U1_t = Vt + Dk**2 / beta_t * (sp.diff(2 * alpha_t + sp.diff(beta_t, r) / Dk, r) - sp.diff(eta_, r) / eta_ * (alpha_t + sp.diff(beta_t, r) / Dk))
G = -2 * (r - m) / (r**2 + a**2) + r * Dk / (r**2 + a**2)**2
F = Dk / (r**2 + a**2) * sp.diff(eta_, r) / eta_
U = Dk * U1_t / (r**2 + a**2)**2 + G**2 + Dk * sp.diff(G, r) / (r**2 + a**2) - F * G
# generic proof of the passage from the chi equation to the X equation:  for arbitrary functions eta, U1, chi,
#   X'' - F X' - U X = Upsilon (Delta/(r^2+a^2)^2) [ Delta^2 (chi'/Delta)' - Delta (eta'/eta) chi' - U1 chi ] ,  X = Upsilon chi  (' on the left: d/dr_*)
etg, U1g, chg = sp.Function('eta')(r), sp.Function('U1')(r), sp.Function('chi')(r)
Ups = sp.sqrt(r**2 + a**2) / Dk
Fg = Dk / (r**2 + a**2) * sp.diff(etg, r) / etg
Ug = Dk * U1g / (r**2 + a**2)**2 + G**2 + Dk * sp.diff(G, r) / (r**2 + a**2) - Fg * G
dstg = lambda E_: Dk / (r**2 + a**2) * sp.diff(E_, r)
lhs_g = dstg(dstg(Ups * chg)) - Fg * dstg(Ups * chg) - Ug * Ups * chg
rhs_g = Ups * Dk / (r**2 + a**2)**2 * (Dk**2 * sp.diff(sp.diff(chg, r) / Dk, r) - Dk * sp.diff(etg, r) / etg * sp.diff(chg, r) - U1g * chg)
assert sp.simplify((lhs_g - rhs_g).doit()) == 0
# redundant check of the X equation on X = (r^2+a^2)^(1/2)/Delta (alpha R + beta R'/Delta), at exact rational points
Xexpr = sp.sqrt(r**2 + a**2) / Dk * (alpha_t * R + beta_t / Dk * sp.diff(R, r))
dst = lambda E_: Dk / (r**2 + a**2) * sp.diff(E_, r)
eqX = dst(dst(Xexpr)) - F * dst(Xexpr) - U * Xexpr
eqX_r = reduce_R(eqX.doit(), Vt, Dk)
for pt in ({r: sp.Rational(7, 2), m: 1, a: sp.Rational(3, 5), w: sp.Rational(2, 3), kk: 2, lb: sp.Rational(5, 3), R0: sp.Rational(2, 7), R1: sp.Rational(-3, 4)},
           {r: sp.Rational(11, 4), m: 1, a: sp.Rational(4, 5), w: sp.Rational(-1, 3), kk: -1, lb: sp.Rational(9, 2), R0: 1 + I, R1: sp.Rational(1, 5) - 2 * I}):
    assert sp.simplify(eqX_r.subs(pt)) == 0
print("   X'' - F X' - U X = 0 (derivatives w.r.t. r_*): OK  (%d s)" % (time.time() - T0))
# limits
t_ = sp.Symbol('t', positive=True)
# exact rational parameters; (m, a, r_+, r_-) = (1, 3/5, 9/5, 1/5), (1, 4/5, 8/5, 2/5), (5/2, 12/5, 16/5, 9/5)
for (mn, an, rpn, w_n, k_n, lb_n) in ((1, sp.Rational(3, 5), sp.Rational(9, 5), sp.Rational(2, 3), 2, sp.Rational(5, 3)),
                                      (1, sp.Rational(3, 5), sp.Rational(9, 5), sp.Rational(1, 2) + sp.Rational(1, 3) * I, 3, sp.Rational(9, 2) - I),
                                      (1, sp.Rational(4, 5), sp.Rational(8, 5), sp.Rational(-1, 4), -1, sp.Rational(7, 2)),
                                      (sp.Rational(5, 2), sp.Rational(12, 5), sp.Rational(16, 5), sp.Rational(1, 7), 1, sp.Rational(11, 3)),
                                      (1, sp.Rational(4, 5), sp.Rational(8, 5), sp.Rational(3, 4), 0, 4)):
    num = {m: mn, a: an, w: w_n, kk: k_n, lb: lb_n}
    assert rpn**2 - 2 * mn * rpn + an**2 == 0
    OmH = an / (rpn**2 + an**2)
    Un = sp.cancel(sp.together(U.subs(num)))
    Fn = sp.cancel(sp.together(F.subs(num)))
    wn, kn = num[w], num[kk]
    assert sp.simplify(Un.subs(r, rpn) + (wn - kn * OmH)**2) == 0 and Fn.subs(r, rpn) == 0
    Ut = sp.cancel(Un.subs(r, 1 / t_))
    Ft = sp.cancel(Fn.subs(r, 1 / t_))
    assert sp.simplify(Ut.subs(t_, 0) + wn**2) == 0 and sp.simplify(sp.diff(Ut, t_).subs(t_, 0)) == 0
    assert Ft.subs(t_, 0) == 0 and sp.simplify(sp.diff(Ft, t_).subs(t_, 0)) == 0
    assert sp.simplify(sp.diff(Ft, t_, 2).subs(t_, 0) / 2 + (c1 / c0).subs(num)) == 0
print("   U -> -k^2, F -> 0 at the horizon; U = -omega^2 + O(1/r^2), F = -c1/(c0 r^2) + O(1/r^3) at infinity: OK")
# Schwarzschild limit: F = 0, U = (1 - 2m/r)(l(l+1)/r^2 - 6m/r^3) - omega^2 with lambdabar = (l-1)(l+2)
ell = sp.Symbol('ell')
U0 = sp.simplify(U.subs(a, 0).subs(lb, (ell - 1) * (ell + 2)))
assert sp.simplify(F.subs(a, 0)) == 0
assert sp.simplify(U0 - ((1 - 2 * m / r) * (ell * (ell + 1) / r**2 - 6 * m / r**3) - w**2)) == 0
assert sp.simplify(eta_text.subs(a, 0) - (lb * (lb + 2) - 12 * I * m * w)) == 0
# a = 0: relation with the master functions of Chap. 3.  R_{-2} := r^4 x (coefficient of e^{-i w t} _{-2}Y in delta Psi_4), Eq. (psc:dPsi4);
# then X = (i N_2 c_0/8) Psi_odd  and  X = -(3 m N_2/2) C_- Psi_even ,  C_- = -d/dr_* + W_l   (N_2 omitted below)
uu, pp = sp.symbols('u p')
lamS, mv = sp.symbols('lambda_l m_S', positive=True)          # lambda_l = (l-1)(l+2) and m kept symbolic
fS = 1 - 2 * mv / r
Vrw = fS * ((lamS + 2) / r**2 - 6 * mv / r**3)
Vz = fS * (lamS**2 * (lamS + 2) * r**3 + 6 * lamS**2 * mv * r**2 + 36 * lamS * mv**2 * r + 72 * mv**3) / (r**3 * (lamS * r + 6 * mv)**2)
BS = (lamS * r**2 - 3 * lamS * mv * r - 6 * mv**2) / ((r - 2 * mv) * (lamS * r + 6 * mv))
betaS = lamS * (lamS + 2) / (12 * mv)
WS = betaS + 6 * mv * fS / (r * (lamS * r + 6 * mv))
assert sp.simplify(Vz - (WS**2 + fS * sp.diff(WS, r) - betaS**2)) == 0 and sp.simplify(Vrw - (WS**2 - fS * sp.diff(WS, r) - betaS**2)) == 0
for name, Vp, cc in (('odd', Vrw, 2 * (r - 3 * mv) / r**2), ('even', Vz, 2 * fS * BS / r)):
    dst_ = lambda e, Vp=Vp: fS * sp.diff(e, r) + sp.diff(e, uu) * pp + sp.diff(e, pp) * (Vp - w**2) * uu      # d/dr_* on A(r) u + B(r) p
    Dm = lambda e: -I * w * e - dst_(e)                                                                     # D_- = d/dt - d/dr_*
    pref = -I if name == 'odd' else 1
    Rm2 = r**4 * (-sp.Rational(1, 8) / r * pref * (Dm(Dm(uu)) - cc * Dm(uu)))
    Dpl = lambda e: dst_(e) / fS - I * (r**2 * w) / (r**2 - 2 * mv * r) * e                                   # D_0^+ at a = 0
    Xs = r**3 * Dpl(Dpl(Rm2 / r**2))
    c0S = lamS * (lamS + 2) - 12 * I * mv * w
    target = I * c0S / 8 * uu if name == 'odd' else -sp.Rational(3, 2) * mv * (-pp + WS * uu)
    assert sp.cancel(sp.together(Xs - target)) == 0
# d: two expressions and the form of the literature
rp_s, rm_s, m_s = sp.symbols('r_p r_m m', positive=True)
subs_d = {m_s: (rp_s + rm_s) / 2}
a_s = sp.sqrt(rp_s * rm_s)
Kp_s = (rp_s**2 + rp_s * rm_s) * w - a_s * kk
q_s = Kp_s / (rp_s - rm_s)
kap_s = (rp_s - rm_s) / (2 * (rp_s**2 + rp_s * rm_s))
kH_s = w - kk * a_s / (rp_s**2 + rp_s * rm_s)
Mm = (rp_s + rm_s) / 2
d1 = sp.sqrt(2 * Mm * rp_s) * (rp_s - rm_s)**2 * (2 - 2 * I * q_s) * (1 - 2 * I * q_s)
d2 = 4 * (2 * Mm * rp_s)**sp.Rational(5, 2) * (kap_s - I * kH_s) * (2 * kap_s - I * kH_s)
d3 = sp.sqrt(2 * Mm * rp_s) * ((8 - 24 * I * Mm * w - 16 * Mm**2 * w**2) * rp_s**2 + (12 * I * a_s * kk - 16 * Mm + 16 * a_s * kk * Mm * w + 24 * I * Mm**2 * w) * rp_s
                               - 4 * a_s**2 * kk**2 - 12 * I * a_s * kk * Mm + 8 * Mm**2)
assert sp.simplify(d1 - d2) == 0 and sp.simplify(sp.expand(d1 / sp.sqrt(2 * Mm * rp_s)) - sp.expand(d3 / sp.sqrt(2 * Mm * rp_s))) == 0
print("   a = 0: eta = lambdabar(lambdabar+2) - 12 i m omega, F = 0, U = V_RW - omega^2; X = (i N_2 c_0/8) Psi_odd, X = -(3 m N_2/2) C_- Psi_even (lambda_l, m symbolic);")
print("   d: three expressions: OK  (%d s)" % (time.time() - T0))

# ----------------------------------------------------------------------------------------------------------------------
print("D. numerical checks")


def eigen_m2(mz, cv, idx, nb=40):
    kp_, km_ = abs(mz - 2) / 2, abs(mz + 2) / 2
    xg, wg = roots_jacobi(nb + 6, 2 * kp_, 2 * km_)
    Pv = np.array([eval_jacobi(k, 2 * kp_, 2 * km_, xg) for k in range(nb)])
    Pv /= np.sqrt(np.sum(wg * Pv**2, axis=1))[:, None]
    lmin = max(abs(mz), 2)
    A0 = np.array([(lmin + k + 2) * (lmin + k - 1) for k in range(nb)], dtype=float)
    M = np.diag(A0) - cv**2 * (Pv * wg * xg**2) @ Pv.T - 4 * cv * (Pv * wg * xg) @ Pv.T
    return np.sort(np.linalg.eigvalsh(M))[idx]


f_alpha = sp.lambdify((r, m, a, w, kk, lb), alpha_t, 'numpy')
f_beta = sp.lambdify((r, m, a, w, kk, lb), beta_t, 'numpy')
f_F = sp.lambdify((r, m, a, w, kk, lb), F, 'numpy')
f_U = sp.lambdify((r, m, a, w, kk, lb), U, 'numpy')
f_c0 = sp.lambdify((m, a, w, kk, lb), c0, 'numpy')
f_a1 = sp.lambdify((r, m, a, w, kk, lb), a1_t, 'numpy')
f_p = sp.lambdify((r, m, a, w, kk, lb), p_t, 'numpy')
for (l_, mz, av, wv) in ((2, 2, 0.7, 0.5), (2, 1, 0.5, 0.8), (3, -1, 0.9, 0.6), (2, 0, 0.3, 0.4), (2, 2, 0.9, 0.3)):
    mv = 1.0
    cv = av * wv
    lbar = eigen_m2(mz, cv, l_ - max(abs(mz), 2)) - 2 * cv * mz + cv**2
    rp_ = mv + np.sqrt(mv**2 - av**2)
    rm_ = mv - np.sqrt(mv**2 - av**2)
    Kf = lambda rr: (rr**2 + av**2) * wv - av * mz
    Df = lambda rr: (rr - rp_) * (rr - rm_)
    qv = Kf(rp_) / (rp_ - rm_)
    kH = wv - mz * av / (2 * mv * rp_)
    rst = lambda rr: rr + 2 * mv * rp_ / (rp_ - rm_) * np.log((rr - rp_) / (2 * mv)) - 2 * mv * rm_ / (rp_ - rm_) * np.log((rr - rm_) / (2 * mv))

    def rhs(rr, yv):
        return [yv[1], 2 * (rr - mv) / Df(rr) * yv[1] + (-(Kf(rr)**2 + 4j * (rr - mv) * Kf(rr)) / Df(rr) + 8j * wv * rr + lbar) / Df(rr) * yv[0]]
    # Frobenius start for R^{H,in} = (r - r_+)^{2 - iq}(1 + a1 u + a2 u^2): coefficients from the residual (affine in a1, a2)
    alpha0 = 2 - 1j * qv

    def resid(a1_, a2_, uu):
        Rv = uu**alpha0 * (1 + a1_ * uu + a2_ * uu**2)
        dR = alpha0 * uu**(alpha0 - 1) * (1 + a1_ * uu + a2_ * uu**2) + uu**alpha0 * (a1_ + 2 * a2_ * uu)
        d2R = (alpha0 * (alpha0 - 1) * uu**(alpha0 - 2) * (1 + a1_ * uu + a2_ * uu**2) + 2 * alpha0 * uu**(alpha0 - 1) * (a1_ + 2 * a2_ * uu) + 2 * a2_ * uu**alpha0)
        return (d2R - rhs(rp_ + uu, [Rv, dR])[1]) / uu**(alpha0 - 2)
    u1, u2 = 1e-3, 2e-3
    base = np.array([resid(0, 0, u1), resid(0, 0, u2)])
    Mx = np.array([[resid(1, 0, u1) - base[0], resid(0, 1, u1) - base[0]], [resid(1, 0, u2) - base[1], resid(0, 1, u2) - base[1]]])
    a1_, a2_ = np.linalg.solve(Mx, -base)
    ust = 1e-4
    y0 = [ust**alpha0 * (1 + a1_ * ust + a2_ * ust**2), alpha0 * ust**(alpha0 - 1) * (1 + a1_ * ust + a2_ * ust**2) + ust**alpha0 * (a1_ + 2 * a2_ * ust)]
    sol = solve_ivp(rhs, [rp_ + ust, 600.0], np.array(y0, dtype=complex), method='DOP853', rtol=1e-12, atol=1e-18, dense_output=True)

    def Xof(rr):
        Rv, dR = sol.sol(rr)
        return np.sqrt(rr**2 + av**2) / Df(rr) * (f_alpha(rr, mv, av, wv, mz, lbar) * Rv + f_beta(rr, mv, av, wv, mz, lbar) / Df(rr) * dR)
    # (i) X obeys the SN equation: finite differences in r_* on a fine grid in r
    for rc in (rp_ + 0.3, 4.0, 9.0, 25.0):
        h = 1e-3
        dXdr = (Xof(rc + h) - Xof(rc - h)) / (2 * h)
        d2Xdr = (Xof(rc + h) - 2 * Xof(rc) + Xof(rc - h)) / h**2
        fac = Df(rc) / (rc**2 + av**2)
        dfac = ((2 * rc - 2 * mv) * (rc**2 + av**2) - Df(rc) * 2 * rc) / (rc**2 + av**2)**2
        Xs = fac * dXdr
        Xss = fac * (fac * d2Xdr + dfac * dXdr)
        res = Xss - f_F(rc, mv, av, wv, mz, lbar) * Xs - f_U(rc, mv, av, wv, mz, lbar) * Xof(rc)
        assert abs(res) < 2e-5 * (abs(Xss) + abs(f_U(rc, mv, av, wv, mz, lbar) * Xof(rc))), (l_, mz, rc, res)
    # (ii) horizon: R^in = Delta^2 e^{-ik r*}(1+o(1))  <=>  R^{H,in} (r_+ - r_-)^2 eps0 ;  X -> d e^{-ik r*} with d = sqrt(2 m r_+)(r_+-r_-)^2 (2-2iq)(1-2iq)
    rr = rp_ + 2e-4
    Rin_norm = sol.sol(rr)[0] / (Df(rr)**2 * np.exp(-1j * kH * rst(rr)))          # = 1/((r_+-r_-)^2 eps0) up to O(u)
    d_th = np.sqrt(2 * mv * rp_) * (rp_ - rm_)**2 * (2 - 2j * qv) * (1 - 2j * qv)
    d_num = Xof(rr) / np.exp(-1j * kH * rst(rr)) / Rin_norm
    assert abs(d_num - d_th) < 2e-3 * abs(d_th), (l_, mz, d_num, d_th)
    # literature form of d
    d_lit = np.sqrt(2 * mv * rp_) * ((8 - 24j * mv * wv - 16 * mv**2 * wv**2) * rp_**2 + (12j * av * mz - 16 * mv + 16 * av * mz * mv * wv + 24j * mv**2 * wv) * rp_
                                    - 4 * av**2 * mz**2 - 12j * av * mz * mv + 8 * mv**2)
    assert abs(d_lit - d_th) < 1e-12 * abs(d_th)
    # (iii) infinity: R ~ B_ref r^3 e^{+i w r*} (dominant), X ~ A_inc e^{-i w r*} + A_ref e^{+i w r*};  B_ref = -4 w^2 A_ref / c0
    rg = np.linspace(250.0, 600.0, 500)
    xs = rst(rg)
    Rv = np.array([sol.sol(v)[0] for v in rg])
    # X at large r: obtained by integrating the Sasaki-Nakamura equation itself, from data (X, dX/dr) computed from R^in at r = r_+ + 0.5
    # (the direct formula X = ... (alpha R + beta R'/Delta) suffers from cancellations at large r)
    r0 = rp_ + 0.5
    R0v, dR0v = sol.sol(r0)
    par = (mv, av, wv, mz, lbar)
    chi0 = f_alpha(r0, *par) * R0v + f_beta(r0, *par) / Df(r0) * dR0v
    dchi0 = f_a1(r0, *par) * R0v + f_p(r0, *par) * dR0v
    ups = lambda rr: np.sqrt(rr**2 + av**2) / Df(rr)
    dups = lambda rr: rr / (np.sqrt(rr**2 + av**2) * Df(rr)) - np.sqrt(rr**2 + av**2) * (2 * rr - 2 * mv) / Df(rr)**2
    X0, dX0 = ups(r0) * chi0, dups(r0) * chi0 + ups(r0) * dchi0
    assert abs(X0 - Xof(r0)) < 1e-9 * abs(X0)

    def rhsX(rr, yv):
        fac = Df(rr) / (rr**2 + av**2)
        dfac = ((2 * rr - 2 * mv) * (rr**2 + av**2) - Df(rr) * 2 * rr) / (rr**2 + av**2)**2
        return [yv[1], (f_F(rr, *par) * fac * yv[1] + f_U(rr, *par) * yv[0] - fac * dfac * yv[1]) / fac**2]
    solX = solve_ivp(rhsX, [r0, 600.0], np.array([X0, dX0], dtype=complex), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
    assert abs(solX.sol(9.0)[0] - Xof(9.0)) < 1e-7 * abs(Xof(9.0))
    Xv = np.array([solX.sol(v)[0] for v in rg])
    colsR = np.array([np.exp(1j * wv * xs) * rg**(3 - p_) for p_ in range(4)]).T
    cR, *_ = np.linalg.lstsq(colsR / np.abs(colsR).max(axis=0), Rv, rcond=None)
    Bref = cR[0] / np.abs(colsR).max(axis=0)[0]
    colsX = np.array([np.exp(-1j * wv * xs) / rg**p_ for p_ in range(4)] + [np.exp(1j * wv * xs) / rg**p_ for p_ in range(4)]).T
    cX, *_ = np.linalg.lstsq(colsX, Xv, rcond=None)
    Ainc, Aref = cX[0], cX[4]
    assert np.linalg.norm(colsX @ cX - Xv) < 1e-6 * np.linalg.norm(Xv)
    c0v = f_c0(mv, av, wv, mz, lbar)
    assert abs(Bref + 4 * wv**2 * Aref / c0v) < 2e-4 * abs(Bref), (l_, mz, Bref, -4 * wv**2 * Aref / c0v)
print("   X from R^in obeys the Sasaki-Nakamura equation; A_trans = d B_trans; B_ref = -4 omega^2 A_ref/c0: OK")
# a zero of eta outside the horizon for a real frequency:  a = 0.9 m, l = m_az = 2
from scipy.optimize import fsolve
f_eta = sp.lambdify((r, m, a, w, kk, lb), eta_text, 'numpy')


def eta_fun(v):
    lbv = eigen_m2(2, 0.9 * v[1], 0) - 2 * 0.9 * v[1] * 2 + (0.9 * v[1])**2
    e_ = f_eta(v[0] + 0j, 1.0, 0.9, v[1], 2, lbv)
    return [e_.real, e_.imag]


r0_, w0_ = fsolve(eta_fun, [1.70, 0.826], xtol=1e-13)
lb0_ = eigen_m2(2, 0.9 * w0_, 0) - 2 * 0.9 * w0_ * 2 + (0.9 * w0_)**2
assert abs(f_eta(r0_ + 0j, 1.0, 0.9, w0_, 2, lb0_)) < 1e-11 and r0_ > 1 + np.sqrt(1 - 0.81)
assert abs(r0_ - 1.70241) < 1e-5 and abs(w0_ - 0.826141) < 1e-6 and abs(lb0_ + 0.833447) < 1e-6
print("   eta vanishes at r = %.6f m (r_+ = %.6f m) for a = 0.9 m, l = m = 2, m omega = %.7f, lambdabar = %.7f: OK" % (r0_, 1 + np.sqrt(0.19), w0_, lb0_))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
