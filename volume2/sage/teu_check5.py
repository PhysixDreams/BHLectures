#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 7 (teu), Section "Conservation relations and energy fluxes": checks.

A. symbolic: the conserved sesquilinear form, the Wronskian constant at the horizon (leading terms), the algebra leading
   to the conservation relations for s = +2 and s = -2, the scalar energy current, the Weyl scalars of plane waves;
B. high-precision numerics (mpmath, Taylor/Frobenius/asymptotic series): amplitudes B^inc, B^ref, C^up, C^ref
   of the solutions R^in and R^up for s in {0, +-1, +-2}; test of all the relations of the section.

Run:  python3 teu_check5.py        (about 40 s)
"""
import time
import sympy as sp
import mpmath as mp
from teu_radial import Radial, starobinsky, lbar_true

T0 = time.time()
I = sp.I

# ---------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, m, a, w, lam = sp.symbols('r m a omega lambda', real=True)
kk = sp.Symbol('m_az', real=True)                      # azimuthal number
s = sp.Symbol('s', integer=True)
Dl = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * kk


def radial_op(R, s_, w_, k_, lam_):
    K_ = (r**2 + a**2) * w_ - a * k_
    return Dl**(-s_) * sp.diff(Dl**(s_ + 1) * sp.diff(R, r), r) + ((K_**2 - 2 * I * s_ * (r - m) * K_) / Dl + 4 * I * s_ * w_ * r - lam_) * R


def sec_der(R, s_, w_, k_, lam_):
    """R'' from the radial equation."""
    K_ = (r**2 + a**2) * w_ - a * k_
    return -((s_ + 1) * sp.diff(Dl, r) * sp.diff(R, r) + ((K_**2 - 2 * I * s_ * (r - m) * K_) / Dl + 4 * I * s_ * w_ * r - lam_) * R) / Dl


# 1. conserved form.  R1: solution for (s, lambda);  R2: solution for (-s, lambda + 2s);  Q := conj(R2) obeys the
#    conjugate equation, i.e. (for real omega, lambda) the equation with (-s, -omega, -m_az, lambda + 2s)  [Property radial_sym]
R1, Q = sp.Function('R1')(r), sp.Function('Q')(r)
for sv in (0, 1, 2, -1, -2, 3):
    Wform = Dl * (R1 * sp.diff(Q, r) - Q * sp.diff(R1, r)) - sv * sp.diff(Dl, r) * R1 * Q
    # equality with the Wronskian of R1 and Delta^(-s) Q
    assert sp.simplify(Wform - Dl**(sv + 1) * (R1 * sp.diff(Dl**(-sv) * Q, r) - Dl**(-sv) * Q * sp.diff(R1, r))) == 0
    # derivative, using the two equations
    e1 = sec_der(R1, sv, w, kk, lam)
    e2 = sec_der(Q, -sv, -w, -kk, lam + 2 * sv)
    assert sp.simplify(radial_op(R1, sv, w, kk, lam).subs(sp.diff(R1, r, 2), e1)) == 0
    dW = sp.diff(Wform, r).subs({sp.diff(R1, r, 2): e1, sp.diff(Q, r, 2): e2})
    assert sp.simplify(dW) == 0
print("   d/dr [ Delta (R_s conj(R_-s)' - conj(R_-s) R_s') - s Delta' R_s conj(R_-s) ] = 0  (s = 0, +-1, +-2, 3): OK")

# 2. algebra of the constants
k, kap, mrp = sp.symbols('k kappa mu', positive=True)          # mu stands for 2 m r_+ ;  r_+ - r_- = 2 mu kappa
Gam = I * k * (2 * kap - I * k) * (k**2 + kap**2) / kap**4
q_ = k / (2 * kap)
assert sp.simplify(Gam - (2 - 2 * I * q_) * (1 - 2 * I * q_) * (-2 * I * q_) * (-1 - 2 * I * q_)) == 0
N = (2 * mrp * kap)**4 * Gam
assert sp.simplify(N - 16 * mrp**4 * k * (k + 2 * I * kap) * (k**2 + kap**2)) == 0
C = sp.Symbol('C', positive=True)                                # Starobinsky constant
# (b) for s = 2:  omega [ B_2^inc conj(B_-2^inc) - B_2^ref conj(B_-2^ref) ] = mu (k - 2 i kappa),
#     with conj(B_-2^inc) = conj(N) conj(B_2^inc)/(16 w^4),  conj(B_-2^ref) = 16 w^4 conj(N) conj(B_2^ref)/C
bracket = mrp * (k - 2 * I * kap) / (w * sp.conjugate(N))        # = |B_2^inc|^2/(16 w^4) - 16 w^4 |B_2^ref|^2/C
assert sp.simplify(bracket - 1 / (16 * mrp**3 * w * k * (k**2 + kap**2))) == 0
# same relation in terms of the s = -2 amplitudes: |B_2^inc|^2 = 256 w^8 |B_-2^inc|^2/|N|^2, |B_2^ref|^2 = C^2 |B_-2^ref|^2/(256 w^8 |N|^2)
bi, br = sp.symbols('beta_i beta_r', positive=True)
N2 = sp.simplify(N * sp.conjugate(N))
rel = (256 * w**8 * bi / N2) / (16 * w**4) - 16 * w**4 * (C**2 * br / (256 * w**8 * N2)) / C - 1 / (16 * mrp**3 * w * k * (k**2 + kap**2))
rel2 = 16 * w**4 * bi - C * br / (16 * w**4) - 16 * mrp**5 * k * (k**2 + kap**2) * (k**2 + 4 * kap**2) / w
assert sp.simplify(rel * N2 - rel2) == 0
# |d|^2 for the Sasaki-Nakamura amplitude  d = 4 mu^(5/2) (kappa - i k)(2 kappa - i k)
dd = 4 * mrp**sp.Rational(5, 2) * (kap - I * k) * (2 * kap - I * k)
assert sp.simplify(dd * sp.conjugate(dd) - 16 * mrp**5 * (k**2 + kap**2) * (k**2 + 4 * kap**2)) == 0
# Starobinsky constant: expression of the text versus the expression |C|^2 of Teukolsky-Press / Brito-Cardoso-Pani (Q = lambdabar + 2)
lb_ = sp.Symbol('lambdabar', real=True)
aw_ = a * w
C_text = lb_**2 * (lb_ + 2)**2 - 8 * lb_ * (aw_ * (aw_ - kk) * (5 * lb_ + 6) - 12 * aw_**2) + 144 * aw_**2 * (aw_ - kk)**2 + 144 * m**2 * w**2
Q_ = lb_ + 2
B2_ = Q_**2 + 4 * kk * a * w - 4 * a**2 * w**2
C_lit = B2_ * ((Q_ - 2)**2 + 36 * a * w * kk - 36 * a**2 * w**2) + (2 * Q_ - 1) * (96 * a**2 * w**2 - 48 * a * w * kk) + 144 * w**2 * (m**2 - a**2)
assert sp.expand(C_text - C_lit) == 0
print("   N = (r_+ - r_-)^4 Gamma = 16 (2 m r_+)^4 k (k + 2 i kappa)(k^2 + kappa^2); conservation relations for s = +-2; |d|^2: OK")

# 3. horizon value of the Wronskian constant:  Delta^(s+1) W[ Delta^(-s) e^(-i k r_*), e^(i k r_*) ] -> 2 i (r_+^2 + a^2)(k - i s kappa)
rs = sp.Function('rstar')(r)
kH = sp.Symbol('k', real=True)
for sv in (0, 1, 2, -1, -2):
    f1, f2 = Dl**(-sv) * sp.exp(-I * kH * rs), sp.exp(I * kH * rs)
    Wr = Dl**(sv + 1) * (f1 * sp.diff(f2, r) - f2 * sp.diff(f1, r))
    Wr = sp.simplify(Wr.subs(sp.Derivative(rs, r), (r**2 + a**2) / Dl))
    rp = m + sp.sqrt(m**2 - a**2)
    val = sp.simplify(Wr.subs(r, rp))
    kappa_ = sp.sqrt(m**2 - a**2) / (2 * m * rp)
    assert sp.simplify(val - 2 * I * 2 * m * rp * (kH - I * sv * kappa_)) == 0
print("   Wronskian constant at the horizon = 4 i m r_+ (k - i s kappa): OK")

# 4. scalar field: radial component of the energy current in Boyer-Lindquist coordinates
th, t, ph = sp.symbols('theta t varphi', real=True)
rho2 = r**2 + a**2 * sp.cos(th)**2
gdd = sp.zeros(4, 4)                                     # Kerr metric, coordinates (t, r, theta, phi)
gdd[0, 0] = -(1 - 2 * m * r / rho2)
gdd[0, 3] = gdd[3, 0] = -2 * a * m * r * sp.sin(th)**2 / rho2
gdd[1, 1] = rho2 / Dl
gdd[2, 2] = rho2
gdd[3, 3] = (r**2 + a**2 + 2 * a**2 * m * r * sp.sin(th)**2 / rho2) * sp.sin(th)**2
guu = sp.simplify(gdd.inv())
assert sp.simplify(guu[1, 1] - Dl / rho2) == 0 and guu[1, 0] == 0 and guu[1, 2] == 0 and guu[1, 3] == 0
assert sp.simplify(gdd.det() + rho2**2 * sp.sin(th)**2) == 0
print("   g^{rr} = Delta/rho^2, g^{r mu} = 0 (mu != r), det g = - rho^4 sin^2(theta): OK  (%d s)" % (time.time() - T0))

# 5. plane gravitational waves on Minkowski spacetime: linearized Riemann tensor and Weyl scalars
X = sp.symbols('t x y z', real=True)
hp, hx = sp.Function('h_plus'), sp.Function('h_cross')
for sgn in (+1, -1):                                   # direction of propagation: sgn * d/dz
    u_ = X[0] - sgn * X[3]
    h = sp.zeros(4, 4)
    h[1, 1], h[2, 2], h[1, 2], h[2, 1] = hp(u_), -hp(u_), hx(u_), hx(u_)
    def riem(a_, b_, c_, d_):
        return sp.Rational(1, 2) * (sp.diff(h[a_, d_], X[b_], X[c_]) + sp.diff(h[b_, c_], X[a_], X[d_]) - sp.diff(h[a_, c_], X[b_], X[d_]) - sp.diff(h[b_, d_], X[a_], X[c_]))
    lv = [1 / sp.sqrt(2), 0, 0, 1 / sp.sqrt(2)]
    kv = [1 / sp.sqrt(2), 0, 0, -1 / sp.sqrt(2)]
    mv_ = [0, 1 / sp.sqrt(2), I / sp.sqrt(2), 0]
    mb_ = [sp.conjugate(c) for c in mv_]
    def comp(v1, v2, v3, v4):
        return sp.simplify(sum(riem(a_, b_, c_, d_) * v1[a_] * v2[b_] * v3[c_] * v4[d_] for a_ in range(4) for b_ in range(4) for c_ in range(4) for d_ in range(4)))
    psi4, psi0 = comp(kv, mb_, kv, mb_), comp(lv, mv_, lv, mv_)
    ddp, ddx = sp.diff(hp(u_), X[0], 2), sp.diff(hx(u_), X[0], 2)
    if sgn > 0:
        assert sp.simplify(psi4 + (ddp - I * ddx)) == 0 and psi0 == 0
    else:
        assert sp.simplify(psi0 + (ddp + I * ddx)) == 0 and psi4 == 0
print("   plane waves: delta Psi_4 = -(h_+'' - i h_x'') (direction +z), delta Psi_0 = -(h_+'' + i h_x'') (direction -z): OK  (%d s)" % (time.time() - T0))

# ---------------------------------------------------------------------------------------------------------
print("B. high-precision numerics")


mp.mp.dps = 60
j = mp.mpc(0, 1)


tol = mp.mpf(10)**(-25)
worst = mp.mpf(0)


def close(x_, y_):
    global worst
    err = abs(x_ - y_) / max(abs(x_), abs(y_), mp.mpf(10)**(-40))
    worst = max(worst, err)
    return err < tol


# parameter sets: (m, a, m_az, omega, lambda for the spin weight -|s|)
cases = [(1, '0.6', 2, '0.5', '3.2'), (1, '0.9', 2, '0.35', '2.1'), (1, '0.8', -1, '0.7', '5.5'), ('1.3', '0.5', 0, '0.4', '4.0'),
         (1, '0.95', 3, '0.6', '6.3'), (1, 0, 1, '0.45', '4.0'),
         # true separation constants of the spheroidal harmonics for s = -2 (l, m_az) = (2,2), (3,2), (2,2), (2,-2); the last one has omega < 0
         (1, '0.7', 2, '0.3', repr(lbar_true(2, 2, 0.7, 0.3))), (1, '0.95', 2, '0.5', repr(lbar_true(3, 2, 0.95, 0.5))), (1, '0.95', 2, '0.5', repr(lbar_true(2, 2, 0.95, 0.5))),
         (1, '0.7', -2, '-0.3', repr(lbar_true(2, -2, 0.7, -0.3)))]
assert abs(lbar_true(2, 2, 0.9, 0.826141) + 0.833447) < 2e-6            # value quoted in Sec. 7.8
assert abs(lbar_true(2, -2, 0.7, -0.3) - lbar_true(2, 2, 0.7, 0.3)) < 1e-10   # symmetry (m_az, omega) -> (-m_az, -omega)
# normalization of the horizon basis: R^in / (Delta^(-s) e^(-i k r_*)) -> 1 and R^{H,out} hat / e^(i k r_*) -> 1 when r -> r_+
for sv in (0, 2, -2, 1):
    eq = Radial(sv, 1, '0.8', '0.7', 1, '3.3')
    xs = mp.mpf(10)**(-12)
    (Rin_, _), (Rout_, _) = eq.horizon_basis(xs)
    rr_ = eq.rp + xs
    rstar = rr_ + 2 * eq.m * eq.rp / eq.eps * mp.log(xs / (2 * eq.m)) - 2 * eq.m * eq.rm / eq.eps * mp.log((rr_ - eq.rm) / (2 * eq.m))
    Dl_ = xs * (rr_ - eq.rm)
    assert abs(Rin_ / (Dl_**(-sv) * mp.exp(-j * eq.k * rstar)) - 1) < mp.mpf(10)**(-10)
    assert abs(Rout_ / mp.exp(j * eq.k * rstar) - 1) < mp.mpf(10)**(-10)
print("   normalization of the solutions at the horizon (constant e_0): OK")
for sv in (0, 1, 2):
    for (mv, av, mz, wv, lamv) in cases:
        lam_minus = mp.mpf(lamv)                     # separation constant for the spin weight -s
        lam_plus = lam_minus - 2 * sv               # and for the spin weight +s
        eqp = Radial(sv, mv, av, wv, mz, lam_plus)
        eqm = Radial(-sv, mv, av, wv, mz, lam_minus)
        Bip, Brp, Cup_p, Cr_p = eqp.amplitudes()
        Bim, Brm, Cup_m, Cr_m = (Bip, Brp, Cup_p, Cr_p) if sv == 0 else eqm.amplitudes()
        mu_ = 2 * eqp.m * eqp.rp
        k_, kp_, w_ = eqp.k, eqp.kap, eqp.w
        # Wronskian constants (W_basis) on the actual solutions, at r_+ + eps/4 and at r = 90/|omega|
        x0_ = eqp.eps / 4
        (Ra, dRa), (Rb, dRb) = eqp.horizon_basis(x0_)
        assert close((x0_ * (x0_ + eqp.eps))**(sv + 1) * (Ra * dRb - Rb * dRa), 2 * j * mu_ * (k_ - j * sv * kp_))
        rbig = 90 / abs(w_)
        (Ro_, dRo_), (Ri_, dRi_) = eqp.infinity_series(+1, rbig), eqp.infinity_series(-1, rbig)
        assert close((rbig**2 - 2 * eqp.m * rbig + eqp.a**2)**(sv + 1) * (Ri_ * dRo_ - Ro_ * dRi_), 2 * j * w_)
        for (S_, Bi_, Br_, Cu_, Cr_, Bi2, Br2, Cu2, Cr2) in ((sv, Bip, Brp, Cup_p, Cr_p, Bim, Brm, Cup_m, Cr_m), (-sv, Bim, Brm, Cup_m, Cr_m, Bip, Brp, Cup_p, Cr_p)):
            h_ = mu_ * (k_ - j * S_ * kp_)
            assert close(w_ * Bi_, h_ * Cu_)                                                    # (in, up)
            assert close(w_ * (Bi_ * mp.conj(Bi2) - Br_ * mp.conj(Br2)), h_)                    # (in, in)
            assert close(h_ * (Cu_ * mp.conj(Cu2) - Cr_ * mp.conj(Cr2)), w_)                    # (up, up)
            assert close(w_ * Br_, -h_ * mp.conj(Cr2))                                          # (in, up) of opposite spin weights
        if sv == 0:
            assert close(abs(Bip)**2 - abs(Brp)**2, mu_ * k_ / w_)
        if sv == 2:
            Cst = starobinsky(lam_minus, eqp.a, w_, mz, eqp.m)
            Nn = 16 * mu_**4 * k_ * (k_ + 2 * j * kp_) * (k_**2 + kp_**2)
            # Teukolsky-Starobinsky relations between the amplitudes of the two spin weights
            assert close(Bip, 16 * w_**4 * Bim / Nn) and close(Brp, Cst * Brm / (16 * w_**4 * Nn))
            assert close(Cup_m, mp.conj(Nn) * Cup_p / (16 * w_**4)) and close(Cr_m, Cst * Cr_p / (16 * w_**4 * Nn))
            # conservation relations
            assert close(abs(Bip)**2 / (16 * w_**4) - 16 * w_**4 * abs(Brp)**2 / Cst, 1 / (16 * mu_**3 * w_ * k_ * (k_**2 + kp_**2)))
            assert close(16 * w_**4 * abs(Bim)**2 - Cst * abs(Brm)**2 / (16 * w_**4), 16 * mu_**5 * k_ * (k_**2 + kp_**2) * (k_**2 + 4 * kp_**2) / w_)
            assert close(mu_**5 * k_ * (k_**2 + kp_**2) * (k_**2 + 4 * kp_**2) * abs(Cup_p)**2 - Cst * abs(Cr_p)**2 / (256 * mu_**3 * k_ * (k_**2 + kp_**2)), w_**5)
            Rfl = 256 * w_**8 * abs(Brp)**2 / (Cst * abs(Bip)**2)
            assert close(Rfl, Cst * abs(Brm)**2 / (256 * w_**8 * abs(Bim)**2))
            assert close(1 - Rfl, w_**3 / (mu_**3 * k_ * (k_**2 + kp_**2) * abs(Bip)**2))
            print("   s = +-2, a/m = %s, m_az = %2d, m omega = %s, k = %+.4f: reflectivity = %s" % (mp.nstr(eqp.a / eqp.m, 4), mz, mp.nstr(w_ * eqp.m, 4), float(k_), mp.nstr(Rfl, 15)))
        if sv == 0:
            print("   s = 0,   a/m = %s, m_az = %2d, m omega = %s, k = %+.4f: |B_ref/B_inc|^2 = %s" % (mp.nstr(eqp.a / eqp.m, 4), mz, mp.nstr(w_ * eqp.m, 4), float(k_), mp.nstr(abs(Brp / Bip)**2, 15)))
    print("   s = +-%d: relations (in,up), (in,in), (up,up), (in,up)' for %d parameter sets: OK  (%d s)" % (sv, len(cases), time.time() - T0))
print("   largest relative discrepancy: %s" % mp.nstr(worst, 3))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
