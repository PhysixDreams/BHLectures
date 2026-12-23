#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Section "The eikonal limit": spherical photon orbits of the Kerr black hole and the eikonal
approximation of the quasinormal frequencies (module used by rin_check3.py).

A spherical photon orbit r = r_0 (r_ph^+ <= r_0 <= r_ph^-) has, per unit energy (E = 1), the constants of motion
    b  = L/E   = [r_0^2 (3m - r_0) - a^2 (r_0 + m)] / [a (r_0 - m)]            (Vol. 1, Eq. (e:gik:spher_ell_r0)),
    qc = Q/E^2 = r_0^3 [4 a^2 m - r_0 (r_0 - 3m)^2] / [a^2 (r_0 - m)^2]        (Vol. 1, Eq. (e:gik:spher_q_r0)).
With u = cos(theta):  Theta = P(u)/(1-u^2),  P(u) = qc - (qc + b^2 - a^2) u^2 - a^2 u^4 = a^2 (u0^2 - u^2)(u^2 + u1^2).
Integrals over a complete oscillation of theta (Mino parameter lambda', d theta/d lambda' = +- sqrt(Theta)):
    Lambda_theta = oint d theta/sqrt(Theta),   I2 = oint cos^2 theta d theta/sqrt(Theta),   Im = oint d theta/(sin^2 theta sqrt(Theta)),
    2 pi J_theta = oint sqrt(Theta) d theta = (qc + b^2) Lambda_theta + a^2 I2 - b^2 Im,
    Delta t   = Lambda_theta [ (r_0^2+a^2) P_0/Delta_0 + a b - a^2 ] + a^2 I2,          P_0 = r_0^2 + a^2 - a b,
    Delta phi = Lambda_theta [ a P_0/Delta_0 - a ] + b Im.
Frequencies:  Omega_theta = 2 pi/Delta t,  Omega_phi = Delta phi/Delta t,  Omega_prec = Omega_phi - sgn(b) Omega_theta,
Lyapunov exponent  gamma_L = sqrt(R''(r_0)/2) Lambda_theta/Delta t.
Eikonal correspondence:  omega_R = E,  m = L,  ell + 1/2 = J_theta + |L|,  A = Q + L^2:
    mu = m/(ell+1/2) = b/(J + |b|),   Omega_R = omega_R/(ell+1/2) = 1/(J + |b|) = Omega_theta + mu Omega_prec,
    alpha = A/(ell+1/2)^2 = (qc + b^2) Omega_R^2,     omega ~ (ell+1/2) Omega_R - i (n+1/2) gamma_L.

Units: m = 1. All functions use mpmath.
"""
import mpmath as mp


def r_ph(a, sign):
    """Radius of the circular photon orbit in the equatorial plane: prograde (sign = +1) or retrograde (sign = -1)."""
    return 4 * mp.cos(mp.acos(-sign * mp.mpf(a)) / 3)**2


def r_pol(a):
    """Radius of the polar spherical photon orbit (L = 0)."""
    a = mp.mpf(a)
    return 1 + 2 * mp.sqrt(1 - a * a / 3) * mp.cos(mp.acos((1 - a * a) / (1 - a * a / 3)**1.5) / 3)


def constants(a, r0):
    """(b, qc) of the spherical photon orbit of radius r0."""
    a, r0 = mp.mpf(a), mp.mpf(r0)
    b = (r0**2 * (3 - r0) - a**2 * (r0 + 1)) / (a * (r0 - 1))
    qc = r0**3 * (4 * a**2 - r0 * (r0 - 3)**2) / (a**2 * (r0 - 1)**2)
    return b, qc


def theta_integrals(a, b, qc, closed_form=False):
    """(Lambda_theta, I2, Im, u0^2, u1^2) for the latitudinal motion with constants (b, qc), E = 1, qc >= 0.
    closed_form = False: Gauss-Legendre quadrature after the substitution u = u0 sin(chi);
    closed_form = True: complete elliptic integrals of modulus k, k^2 = u0^2/(u0^2 + u1^2):
        Lambda_theta = 4 K(k) / (a sqrt(u0^2+u1^2)),   I2 = (4/a) [ sqrt(u0^2+u1^2) E(k) - u1^2 K(k)/sqrt(u0^2+u1^2) ],
        Im = 4 Pi(-u0^2/(1-u0^2), k) / (a sqrt(u0^2+u1^2) (1-u0^2)),
    with Pi(n, k) = int_0^{pi/2} d chi / [(1 - n sin^2 chi) sqrt(1 - k^2 sin^2 chi)].
    For b = 0 (polar orbit, u0 = 1), Im is infinite (b Im -> 2 pi sgn b) and mp.inf is returned."""
    a, b, qc = mp.mpf(a), mp.mpf(b), mp.mpf(qc)
    B = qc + b * b - a * a
    disc = mp.sqrt(B * B + 4 * a * a * qc)
    u0sq = 2 * qc / (B + disc)                     # positive root of P (in u^2)
    u1sq = (B + disc) / (2 * a * a)                # opposite of the negative root
    if closed_form:
        k2 = u0sq / (u0sq + u1sq)
        sq = mp.sqrt(u0sq + u1sq)
        K, Ee = mp.ellipk(k2), mp.ellipe(k2)
        Im = 4 * mp.ellippi(-u0sq / (1 - u0sq), k2) / (a * sq * (1 - u0sq)) if b != 0 else mp.inf
        return 4 * K / (a * sq), 4 * (sq * Ee - u1sq * K / sq) / a, Im, u0sq, u1sq
    w = lambda chi: 1 / (a * mp.sqrt(u0sq * mp.sin(chi)**2 + u1sq))
    Lam = 4 * mp.quad(w, [0, mp.pi / 2])
    I2 = 4 * mp.quad(lambda chi: u0sq * mp.sin(chi)**2 * w(chi), [0, mp.pi / 2])
    Im = 4 * mp.quad(lambda chi: w(chi) / (mp.cos(chi)**2 + (1 - u0sq) * mp.sin(chi)**2), [0, mp.pi / 2]) if b != 0 else mp.inf
    return Lam, I2, Im, u0sq, u1sq


def orbit(a, r0, closed_form=False, polar=False):
    """Frequencies of the spherical photon orbit of radius r0 and corresponding eikonal quantities (dictionary).
    polar = True: r0 is the radius of the polar orbit and b is set to zero exactly; Delta phi is then the advance of phi
    in excess of the 2 pi sgn(b) due to the passage over the poles, so that Omega_prec = Delta phi/Delta t."""
    a, r0 = mp.mpf(a), mp.mpf(r0)
    b, qc = constants(a, r0)
    if polar:
        b = mp.mpf(0)
    Lam, I2, Im, u0sq, u1sq = theta_integrals(a, b, qc, closed_form)
    D0 = r0 * r0 - 2 * r0 + a * a
    P0 = r0 * r0 + a * a - a * b
    bIm = b * Im if b != 0 else mp.mpf(0)          # b Im -> 2 pi sgn(b) when b -> 0 (not used at b = 0 exactly)
    J = ((qc + b * b) * Lam + a * a * I2 - b * bIm) / (2 * mp.pi)
    Dt = Lam * ((r0 * r0 + a * a) * P0 / D0 + a * b - a * a) + a * a * I2
    Dph = Lam * (a * P0 / D0 - a) + bIm
    R2 = 8 * r0 / (r0 - 1)**2 * ((r0 - 1)**3 + 1 - a * a)                 # R''(r0)  (Vol. 1, Eq. (e:gik:R_second_der))
    sg = 1 if b > 0 else (-1 if b < 0 else 0)
    lt = J + abs(b)                                # (ell + 1/2)/omega_R
    Om_th, Om_ph = 2 * mp.pi / Dt, Dph / Dt
    return dict(a=a, r0=r0, b=b, qc=qc, J=J, Lam=Lam, I2=I2, Im=Im, Dt=Dt, Dph=Dph, u0=mp.sqrt(u0sq), R2=R2,
                mu=b / lt, OmR=1 / lt, Om_th=Om_th, Om_ph=Om_ph, Om_prec=Om_ph - sg * Om_th,
                gam=mp.sqrt(R2 / 2) * Lam / Dt, alpha=(qc + b * b) / lt**2)


def equatorial(a, sign):
    """Closed forms for the circular photon orbits (mu = +-1): (r0, Omega_c, Omega_theta, gamma_L, Omega_prec)."""
    a = mp.mpf(a)
    r0 = r_ph(a, sign)
    Om_c = sign / (r0**1.5 + sign * a)
    Om_th = abs(Om_c) * mp.sqrt(3 * (r0 * r0 - 2 * r0 + a * a)) / r0
    return r0, Om_c, Om_th, Om_th, Om_c - sign * Om_th


def eikonal(a, mu, closed_form=False):
    """Spherical photon orbit corresponding to mu = m/(ell+1/2), -1 < mu < 1 (bisection on r0); dictionary of orbit()."""
    a, mu = mp.mpf(a), mp.mpf(mu)
    r1, r2 = r_ph(a, +1), r_ph(a, -1)
    if mu == 0:
        return orbit(a, r_pol(a), closed_form, polar=True)
    lo, hi = mp.mpf(10)**(-10), 1 - mp.mpf(10)**(-10)
    f = lambda t: orbit(a, r1 + (r2 - r1) * t, closed_form)['mu'] - mu
    for _ in range(int(3.4 * mp.mp.dps) + 10):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return orbit(a, r1 + (r2 - r1) * (lo + hi) / 2, closed_form)


def eikonal_frequency(a, l, mz, n=0):
    """Eikonal approximation of the quasinormal frequency: (ell+1/2) Omega_R(mu) - i (n+1/2) gamma_L(mu), and A ~ alpha (ell+1/2)^2."""
    lt = mp.mpf(l) + mp.mpf(1) / 2
    o = eikonal(a, mp.mpf(mz) / lt)
    return lt * o['OmR'] - mp.mpc(0, 1) * (n + mp.mpf(1) / 2) * o['gam'], o['alpha'] * lt**2, o
