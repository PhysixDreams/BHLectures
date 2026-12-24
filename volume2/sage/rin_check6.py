#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Nonlinear effects": checks of the statements of the text and generation of the tables
and of the figure of the section (plain Python: numpy, scipy, mpmath, sympy; modules kerr_qnm, kerr_excitation,
kerr_scalar_bl, kerr_quadratic and rin_check5 of this directory).

  A  analytic checks: T_0 = - rho^2 Box and reduction of the second-order equation to the system solved numerically;
     coupling coefficients; retarded Green function of a multipole in flat spacetime, kernels of the source-driven
     tails, Neumann's formula; static scalar solutions of the Schwarzschild spacetime.
  B  quadratic quasinormal modes in the frequency domain (regularized Green integral): independence of the contour,
     symmetry on the cut, logarithmic behaviour at infinity.
  C  numerical experiment at second order (a = 0 and a = 0.9 m): convergence, comparison of the quadratic modes fitted
     on the time-domain signals with the frequency-domain predictions, nonlinear tail (exponent and amplitude).
  D  energy absorbed by the black hole from a quasinormal mode: balance law, limits of the flux, table.
  E  tables gen/rin_quad_table.tex, gen/rin_tail_table.tex, gen/rin_abs_table.tex and figure files
     gen/rin_quad_figA.tex, gen/rin_quad_figB.tex.

Optional cache of the long computations: set the environment variable RIN6_CACHE to a file name.
Run time without cache: about 20 minutes on two cores.
"""
import os
import sys
import time
import pickle
import multiprocessing as mproc
import numpy as np
import mpmath as mp
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kerr_qnm as kq
import kerr_excitation as ke
import kerr_scalar_bl as ks
import kerr_quadratic as kqd
import rin_check5 as c5

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
NOK = [0]
T0 = time.time()


def ok(msg):
    NOK[0] += 1
    print("  [ok] %-100s (%.0f s)" % (msg, time.time() - T0), flush=True)


# =====================================================================================================================
def part_A():
    print("A  analytic checks", flush=True)
    t, r, th, ph, a, m = sp.symbols('t r theta phi a m', positive=True)
    mz = sp.Symbol('mm', integer=True)
    Delta = r**2 - 2 * m * r + a**2
    rho2 = r**2 + a**2 * sp.cos(th)**2
    w2 = r**2 + a**2
    # --- A1: T_0 = - rho^2 Box on the Kerr spacetime (inverse metric of Volume 1, Boyer-Lindquist coordinates)
    psi = sp.Function('psi')(t, r, th, ph)
    gtt = -(w2**2 - a**2 * Delta * sp.sin(th)**2) / (rho2 * Delta)
    gtp = -2 * m * a * r / (rho2 * Delta)
    gpp = (Delta - a**2 * sp.sin(th)**2) / (rho2 * Delta * sp.sin(th)**2)
    grr, gthth = Delta / rho2, 1 / rho2
    sq = rho2 * sp.sin(th)
    box = (sp.diff(sq * (gtt * sp.diff(psi, t) + gtp * sp.diff(psi, ph)), t) + sp.diff(sq * grr * sp.diff(psi, r), r)
           + sp.diff(sq * gthth * sp.diff(psi, th), th) + sp.diff(sq * (gtp * sp.diff(psi, t) + gpp * sp.diff(psi, ph)), ph)) / sq
    T0psi = ((w2**2 / Delta - a**2 * sp.sin(th)**2) * sp.diff(psi, t, 2) + 4 * m * a * r / Delta * sp.diff(psi, t, ph)
             + (a**2 / Delta - 1 / sp.sin(th)**2) * sp.diff(psi, ph, 2) - sp.diff(Delta * sp.diff(psi, r), r)
             - sp.diff(sp.sin(th) * sp.diff(psi, th), th) / sp.sin(th))
    assert sp.simplify(T0psi + rho2 * box) == 0
    ok("A1  T_0 psi = - rho^2 Box psi for the Kerr metric (s = 0)")
    # --- A2: reduction to the system solved numerically, with a source (identity checked on test functions, 30 digits)
    w_ = sp.Rational(3, 5) - sp.Rational(1, 7) * sp.I
    g = a**2 * Delta / w2**2
    G = r * Delta / w2**2
    dx = lambda F: Delta / w2 * sp.diff(F, r)                         # d/dr_*
    for mzv, chi, f in ((2, sp.exp(-sp.I * w_ * t) * (r**3 + sp.log(r) + t * r), sp.sin(th)**2 * (1 + sp.cos(th) / 3)),
                        (4, sp.cos(t / 3) * sp.exp(-r / 5) / r + t**2, sp.sin(th)**4 * sp.cos(th)**2),
                        (1, sp.sin(t + r / 2) * r, sp.sin(th) * sp.cos(th))):
        psi_ = chi / sp.sqrt(w2) * f * sp.exp(sp.I * mzv * ph)
        lhs = (T0psi.subs(psi, psi_).doit()) * sp.exp(-sp.I * mzv * ph) * Delta / w2**sp.Rational(3, 2)
        ang = -sp.diff(sp.sin(th) * sp.diff(f, th), th) / sp.sin(th) + mzv**2 * f / sp.sin(th)**2      # = l(l+1) f on S^0_l
        rhs = f * ((1 - g * sp.sin(th)**2) * sp.diff(chi, t, 2) + 4 * sp.I * mzv * m * a * r / w2**2 * sp.diff(chi, t)
                   - dx(dx(chi)) + (G**2 + dx(G) - a**2 * mzv**2 / w2**2) * chi) + Delta / w2**2 * chi * ang
        for pt in ({t: sp.Rational(7, 5), r: sp.Rational(31, 10), th: sp.Rational(4, 5), a: sp.Rational(9, 10), m: 1, ph: 0},
                   {t: sp.Rational(-3, 2), r: sp.Rational(17, 3), th: sp.Rational(21, 10), a: sp.Rational(1, 2), m: sp.Rational(6, 5), ph: 0},
                   {t: sp.Rational(1, 9), r: sp.Rational(5, 2), th: sp.Rational(1, 3), a: 0, m: 1, ph: 0}):
            vl, vr = sp.N(lhs.subs(pt), 30), sp.N(rhs.subs(pt), 30)
            assert abs(vl - vr) < 1e-24 * (1 + abs(vl)), (vl, vr)
    ok("A2  (Delta/varpi^3) T_0 [chi f e^{i m phi}/varpi] = system (exp_system); source -(Delta/varpi^5) rho^2 (chi_1 f_1)^2")
    # --- A3: coupling coefficients
    x = sp.Symbol('x')
    S2 = sp.sqrt(sp.Rational(15, 16)) * (1 - x**2)               # S^0_2 for m = 2 (up to the sign)
    S4 = sp.sqrt(sp.Rational(315, 256)) * (1 - x**2)**2          # S^0_4 for m = 4
    assert sp.integrate(S2**2, (x, -1, 1)) == 1 and sp.integrate(S4**2, (x, -1, 1)) == 1
    g0 = sp.integrate(S4 * S2**2, (x, -1, 1))
    assert sp.simplify(g0 - sp.sqrt(sp.Rational(5, 7))) == 0
    G0, G2 = kqd.coupling_tensors(2, [2, 4, 6], [4, 6, 8])
    assert abs(G0[0, 0, 0] - np.sqrt(5 / 7)) < 1e-13 and abs(G0[1, 0, 0]) < 1e-13 and abs(G0[2, 0, 0]) < 1e-13
    assert np.allclose(G0, np.transpose(G0, (0, 2, 1)))
    g2 = float(sp.integrate(x**2 * S4 * S2**2, (x, -1, 1)))
    assert abs(G2[0, 0, 0] - g2) < 1e-13
    ok("A3  <S^0_4(m=4), S^0_2(m=2)^2> = sqrt(5/7) (no component on l' >= 6); coupling tensors of kerr_quadratic")
    # --- A4: retarded Green function of the l-th multipole in flat spacetime: static test
    #         int_{|r-r'|}^{r+r'} (1/2) P_l(xi) dtau = r_<^{l+1} r_>^{-l} / (2l+1),  xi = (r^2 + r'^2 - tau^2)/(2 r r')
    tau = sp.Symbol('tau')
    for l in range(0, 6):
        for (ra, rb) in ((sp.Rational(3, 2), sp.Rational(7, 3)), (sp.Rational(5), sp.Rational(2, 3))):
            xi = (ra**2 + rb**2 - tau**2) / (2 * ra * rb)
            val = sp.integrate(sp.legendre(l, xi) / 2, (tau, abs(ra - rb), ra + rb))
            rl, rg = min(ra, rb), max(ra, rb)
            assert sp.simplify(val - rl**(l + 1) / rg**l / (2 * l + 1)) == 0
    ok("A4  static limit of the multipolar retarded Green function (1/2) P_l(xi), l = 0..5")
    # --- A5: kernels K_beta(T, r) = (1/2) int_{(T-r)/2}^{(T+r)/2} P_l(xi) r'^{-beta} dr',  xi = (r^2 - T^2 + 2 T r')/(2 r r')
    mp.mp.dps = 30

    def K_num(l, beta, T, r):
        return mp.quad(lambda rp: mp.legendre(l, (r * r - T * T + 2 * T * rp) / (2 * r * rp)) * rp**(-beta) / 2, [(T - r) / 2, T / 2, (T + r) / 2])

    def K_formula(l, beta, T, r):
        return r / 2 * ((T * T - r * r) / 2)**(1 - beta) * mp.quad(lambda xi: mp.legendre(l, xi) * (T - r * xi)**(beta - 2), [-1, 0, 1])
    T, r_ = mp.mpf(7), mp.mpf(2)
    for l in range(0, 5):
        for beta in (1, mp.mpf(1) / 2, mp.mpf(5) / 2, l + 2, l + 3):
            assert abs(K_num(l, beta, T, r_) / K_formula(l, beta, T, r_) - 1) < 1e-20
        assert abs(K_num(l, 1, T, r_) / mp.legenq(l, 0, T / r_, type=3).real - 1) < 1e-20          # Neumann's formula
        for beta in range(2, l + 2):
            assert abs(K_num(l, beta, T, r_)) < 1e-25                                              # no tail in flat spacetime
        # asymptotic form K ~ kappa r^{l+1} T^{-l-beta}
        for beta in (1, mp.mpf(1) / 2, l + 2):
            kap = 2**(beta - 1) * (-1)**l * mp.binomial(beta - 2, l) * 2**l * mp.factorial(l)**2 / mp.factorial(2 * l + 1)
            Tb = mp.mpf(4000)
            assert abs(K_formula(l, beta, Tb, r_) / (kap * r_**(l + 1) * Tb**(-l - beta)) - 1) < 2e-3
        assert abs(mp.legenq(l, 0, mp.mpf(500), type=3).real * mp.mpf(500)**(l + 1) / (2**l * mp.factorial(l)**2 / mp.factorial(2 * l + 1)) - 1) < 1e-4
    ok("A5  kernels of the source-driven tails: change of variable, K_1 = Q_l(T/r), K_beta = 0 for 2 <= beta <= l+1, asymptotics")
    # Legendre equation for Q_l(t/r): homogeneous wave equation inside the light cone
    z = sp.Symbol('z')
    tt, rr = sp.symbols('tt rr', positive=True)
    for l in range(0, 5):
        Ql = sp.legendre(l, z) * sp.log((z + 1) / (z - 1)) / 2 - sum(sp.Rational(1, k) * sp.legendre(k - 1, z) * sp.legendre(l - k, z) for k in range(1, l + 1))
        assert sp.simplify(((1 - z**2) * sp.diff(Ql, z, 2) - 2 * z * sp.diff(Ql, z) + l * (l + 1) * Ql)) == 0
        chi_ = Ql.subs(z, tt / rr)
        assert sp.simplify(sp.diff(chi_, tt, 2) - sp.diff(chi_, rr, 2) + l * (l + 1) * chi_ / rr**2) == 0
        assert abs(sp.N(Ql.subs(z, sp.Rational(7, 2)), 25) - mp.legenq(l, 0, mp.mpf(7) / 2, type=3).real) < 1e-20
    ok("A6  Q_l(t/r) solves the flat wave equation of the l-th multipole for t > r (l = 0..4)")
    # --- A7: static solutions of the scalar equation on the Schwarzschild spacetime
    for l in range(0, 6):
        Phi = sp.legendre(l, r / m - 1)
        assert sp.simplify(sp.diff(r * (r - 2 * m) * sp.diff(Phi, r), r) - l * (l + 1) * Phi) == 0
        lead = sp.limit(Phi * m**l / r**l, r, sp.oo)
        assert sp.simplify(lead - sp.factorial(2 * l) / (2**l * sp.factorial(l)**2)) == 0
    ok("A7  P_l(r/m - 1) is the static solution regular on the horizon; leading coefficient (2l)!/(2^l l!^2)")
    mp.mp.dps = 15


# =====================================================================================================================
# long computations (cached)
SEED4 = {(4, 0): 0.8674 - 0.0964j, (4, 1): 0.8558 - 0.2909j, (4, 2): 0.8337 - 0.4895j, (6, 0): 1.2519 - 0.0963j, (6, 1): 1.2433 - 0.2896j}
XOBS0 = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 120.0)
XOBSK = (0.0, 5.0, 10.0, 20.0, 40.0)
XFD = np.array([0.0, 5.0, 10.0])
AK = 0.9


def freqs_first(a):
    """Quasinormal pairs of the first-order field (m = 2): dict name -> (omega, A); mirror modes carry a prime."""
    out = {}
    for (l, n) in c5.EXP_MODES:
        w, A = c5.pair(0, l, 2, n, a)
        out[(l, 2, n)] = (complex(w), complex(A))
        w, A = c5.pair(0, l, -2, n, a)
        out[(l, -2, n, "'")] = (-np.conj(complex(w)), np.conj(complex(A)))
    return out


def freqs_second(a):
    """Quasinormal frequencies of the m = 4 sector (linear modes excited at second order), prograde and mirror."""
    out = []
    for (l, n), w0 in SEED4.items():
        for mz in (4, -4):
            if a == 0:
                w = complex(kq.leaver_qnm(0, l, mz, 0.0, w0, n=n)[0])
            else:
                w = complex(kq.leaver_track(0, l, mz, n, w0, a_end=a)[-1][1])
            out.append(w if mz > 0 else -np.conj(w))
    return out


def job_td(a, h, T, nl, xobs, xmin, xmax, every):
    S1 = ks.ScalarBL(a, 2, nl=nl, x_min=xmin, x_max=xmax, h=h)
    S2 = ks.ScalarBL(a, 4, nl=nl, x_min=xmin, x_max=xmax, h=h)
    G0, G2 = kqd.coupling_tensors(2, S1.ls, S2.ls)
    p0 = np.zeros((len(S1.x), nl))
    p0[:, 0] = ks.bump(S1.x, 10.0, 6.0)
    return kqd.evolve2(S1, S2, G0, G2, p0, T, x_obs=xobs, every=every)


def job_fd(a, wa, Aa, wb, Ab, ljs, theta, dps, radii):
    mp.mp.dps = dps
    Ma, Mb = ke.Mode(0, 2, 2, a, wa, Aa), ke.Mode(0, 2, 2, a, wb, Ab)
    out = kqd.forced_solution(Ma, Mb, list(radii), ljs=ljs, theta=theta)
    out['Rup_a'] = [complex(v) for v in Ma.R_up_real(list(radii))]
    out['Rup_b'] = [complex(v) for v in Mb.R_up_real(list(radii))]
    out['ba'], out['bb'] = Ma.b, Mb.b
    mp.mp.dps = 15
    return out


def job_ray(a, wa, Aa, lj, r1, length, hpan):
    mp.mp.dps = 20
    M = ke.Mode(0, 2, 2, a, wa, Aa)
    out = kqd.forced_solution_on_ray(M, M, lj, r1, length=length, hpan=hpan)
    mp.mp.dps = 15
    return out


def work(job):
    key, kind, args = job
    t0 = time.time()
    res = {'td': job_td, 'fd': job_fd, 'ray': job_ray}[kind](*args)
    print("     job %-10s done in %.0f s" % (key, time.time() - t0), flush=True)
    return key, res


def run_jobs():
    cache = os.environ.get('RIN6_CACHE')
    res = {}
    if cache and os.path.exists(cache):
        res = pickle.load(open(cache, 'rb'))
    f0 = freqs_first(0.0)
    fk = freqs_first(AK)
    w0, A0 = f0[(2, 2, 0)]
    w0m, A0m = f0[(2, -2, 0, "'")]
    wp, Ap = fk[(2, 2, 0)]
    wm, Am = fk[(2, -2, 0, "'")]
    r0, _ = ks.r_of_x(XFD, 0.0)
    rk, _ = ks.r_of_x(XFD, AK)
    jobs = [('td0', 'td', (0.0, 0.05, 560.0, 1, XOBS0, -290.0, 340.0, 4)),
            ('tdk', 'td', (AK, 0.05, 250.0, 6, XOBSK, -130.0, 170.0, 4)),
            ('td0c', 'td', (0.0, 0.1, 300.0, 1, XOBS0, -290.0, 340.0, 2)),
            ('fd0_pp', 'fd', (0.0, w0, A0, w0, A0, (4,), None, 20, r0)),
            ('fd0_pp2', 'fd', (0.0, w0, A0, w0, A0, (4,), 1.05, 20, r0[:2])),
            ('fd0_cut+', 'fd', (0.0, w0, A0, w0m, A0m, (4,), 2.6, 20, r0)),
            ('fd0_cut-', 'fd', (0.0, w0, A0, w0m, A0m, (4,), -2.6, 20, r0)),
            ('fdk_pp', 'fd', (AK, wp, Ap, wp, Ap, (4, 6, 8), None, 20, rk)),
            ('fdk_pm', 'fd', (AK, wp, Ap, wm, Am, (4, 6, 8), None, 20, rk)),
            ('fdk_mm', 'fd', (AK, wm, Am, wm, Am, (4, 6, 8), None, 20, rk)),
            ('real0', 'fd', (0.0, w0, A0, w0, A0, (4,), None, 30, np.array([15.0, 30.0]))),
            ('ray0', 'ray', (0.0, w0, A0, 4, 10.0, 400.0, 2.0))]
    todo = [j for j in jobs if j[0] not in res]
    if todo:
        print("   %d long computations to run (2 processes)" % len(todo), flush=True)
        with mproc.get_context('fork').Pool(2) as pool:
            for key, val in pool.imap_unordered(work, todo):
                res[key] = val
                if cache:
                    pickle.dump(res, open(cache, 'wb'))
    res['f0'], res['fk'] = f0, fk
    res['r0'], res['rk'] = r0, rk
    return res


# =====================================================================================================================
def part_B(res):
    print("B  quadratic quasinormal modes in the frequency domain", flush=True)
    Z = res['fd0_pp']['parts'][0]['Z']
    Z2 = res['fd0_pp2']['parts'][0]['Z']
    th1, th2 = res['fd0_pp']['parts'][0]['theta'], res['fd0_pp2']['parts'][0]['theta']
    assert abs(th1 - th2) > 0.1
    assert max(abs(Z[i] / Z2[i] - 1) for i in range(2)) < 1e-9
    ok("B1  a = 0, (2,2,0)x(2,2,0): Z independent of the direction of the half-line (theta = %.3f and %.3f): %.1e"
       % (th1, th2, max(abs(Z[i] / Z2[i] - 1) for i in range(2))))
    assert abs(res['fd0_pp']['parts'][0]['g0'] - np.sqrt(5 / 7)) < 1e-12
    assert abs(res['fd0_pp']['Omega'] - 2 * res['f0'][(2, 2, 0)][0]) < 1e-14
    Zc, Zd = res['fd0_cut+']['parts'][0]['Z'], res['fd0_cut-']['parts'][0]['Z']
    assert abs(res['fd0_cut+']['Omega'].real) < 1e-15
    assert abs(Zc[0] - np.conj(Zd[0])) < 1e-10 * abs(Zc[0]) and abs(Zc[0].imag) > 1e-6 * abs(Zc[0])
    ok("B2  a = 0, mode x mirror mode (omega_ab on the cut): the two determinations of Z are complex conjugate; Im Z/Re Z = %.1e, %.1e, %.1e"
       % tuple(abs(z.imag / z.real) for z in Zc))
    for key in ('fdk_pp', 'fdk_pm', 'fdk_mm'):
        ps = res[key]['parts']
        s4 = [abs(p['b'][0] * p['Z'][0]) for p in ps]
        assert s4[0] > 30 * s4[1] and s4[1] > 30 * s4[2]
    ok("B3  a = 0.9 m: contributions of the angular eigenfunctions j (l_j = 4, 6, 8) to the harmonic l' = 4 decrease rapidly: %.1e, %.1e, %.1e"
       % tuple(abs(p['b'][0] * p['Z'][0]) for p in res['fdk_pp']['parts']))
    # logarithmic behaviour at infinity, on a ray of direction theta_0 in I(omega_ab)
    o = res['ray0']
    pts, Zr, Om, g0 = np.array(o['pts']), np.array(o['Z']), o['Omega'], o['g0']
    rst = lambda r: r + 2 * np.log(r / 2 - 1)
    f = Zr * pts * np.exp(-1j * Om * rst(pts))
    aa = g0 / (2j * Om)
    L = np.log(pts)
    one = np.ones(len(pts), dtype=complex)

    def lsq(cols, y, msk):
        A = np.array([c_[msk] for c_ in cols]).T
        c_, _, _, _ = np.linalg.lstsq(A, y[msk], rcond=None)
        return c_, np.max(abs(A @ c_ - y[msk]))
    m20, m40 = abs(pts) > 20, abs(pts) > 40
    c5_, r5 = lsq([one, L / pts, 1 / pts, L / pts**2, 1 / pts**2], f - aa * L, m20)
    _, r5n = lsq([one, L / pts, 1 / pts, L / pts**2, 1 / pts**2], f, m20)
    c6_, r6 = lsq([L, one, L / pts, 1 / pts, L / pts**2, 1 / pts**2], f, m40)
    assert r5 < 1e-4 and r5n > 100 * r5 and abs(c6_[0] / aa - 1) < 3e-3, (r5, r5n, c6_[0], aa)
    res['asym'] = (aa, c5_[0])
    ok("B4  a = 0, ray of direction %.3f, 20 m < |r| < %.0f m: r e^{-i w r_*} Z = a ln r + z + ..., a = g0/(2 i w) = %.4f%+.4fi: residual %.1e (%.1e without the logarithm); fitted a: %.4f%+.4fi; z = %.3f%+.3fi"
       % (o['theta'], abs(pts[-1]), aa.real, aa.imag, r5, r5n, c6_[0].real, c6_[0].imag, c5_[0].real, c5_[0].imag))
    # the same expansion on the real axis
    o = res['real0']
    for r_, z_ in zip(o['r'], o['parts'][0]['Z']):
        fr = z_ * r_ * np.exp(-1j * Om * rst(r_))
        Lr = np.log(r_)
        pr = aa * Lr + c5_[0] + (c5_[1] * Lr + c5_[2]) / r_ + (c5_[3] * Lr + c5_[4]) / r_**2
        if r_ == 30.0:
            assert abs(fr - pr) < 2e-3 * abs(fr), (fr, pr)
            res['real30'] = abs(fr - pr) / abs(fr)
    ok("B5  the expansion fitted on the ray reproduces Z on the real axis at r = 30 m: relative difference %.1e" % res['real30'])
    # gravitational frequencies quoted in the text (Schwarzschild)
    w220 = complex(kq.leaver_qnm(-2, 2, 2, 0.0, 0.3737 - 0.0890j)[0])
    w440 = complex(kq.leaver_qnm(-2, 4, 4, 0.0, 0.8092 - 0.0942j)[0])
    assert abs(2 * w220 - (0.7473 - 0.1779j)) < 1e-4 and abs(w440 - (0.8092 - 0.0942j)) < 1e-4
    ok("B6  gravitational modes of the Schwarzschild black hole: 2 m omega_220 = %.4f%+.4fi, m omega_440 = %.4f%+.4fi"
       % ((2 * w220).real, (2 * w220).imag, w440.real, w440.imag))


def rfit(t, y, freqs, damped=(), powers=()):
    """Least-squares fit of a real signal by sum_k 2 Re(a_k e^{-i w_k t}) + sum c_k e^{-g_k t} + sum d_k t^{-p_k}."""
    cols = []
    for w in freqs:
        e = np.exp(-1j * w * t)
        cols += [e.real, e.imag]
    cols += [np.exp(-g * t) for g in damped] + [t**(-float(p)) for p in powers]
    M = np.array(cols).T
    sc = np.max(abs(M), axis=0)
    c, _, _, _ = np.linalg.lstsq(M / sc, y, rcond=None)
    c = c / sc
    amps = [(c[2 * i] - 1j * c[2 * i + 1]) / 2 for i in range(len(freqs))]
    return amps, c[2 * len(freqs):], np.max(abs(M @ c - y)) / np.max(abs(y))


def cfit(t, y, freqs, powers=()):
    """Least-squares fit of a complex signal by sum_k a_k e^{-i w_k t} + sum d_k t^{-p_k}."""
    cols = [np.exp(-1j * w * (t - t[0])) for w in freqs] + [(t / t[0])**(-float(p)) + 0j for p in powers]
    M = np.array(cols).T
    c, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
    amps = [c[i] * np.exp(1j * freqs[i] * t[0]) for i in range(len(freqs))]
    return amps, np.max(abs(M @ c - y)) / np.max(abs(y))


def part_C(res):
    print("C  numerical experiment at second order", flush=True)
    out = {}
    # ---------------------------------------------------------------- a = 0
    ts, r1, r2 = res['td0']
    tc, r1c, r2c = res['td0c']
    assert abs((ts[1] - ts[0]) - 0.1) < 1e-12 and abs((tc[1] - tc[0]) - 0.1) < 1e-12
    n = len(tc)
    from scipy.ndimage import maximum_filter1d
    errs = []
    for io in (0, 1, 3, 4):
        env = maximum_filter1d(abs(r2[:n, io, 0]), size=101)          # local maximum of |chi^(2)| over 10 m
        msk = (tc >= 20 + XOBS0[io]) & (tc <= 200)
        errs.append(np.max(abs(r2[:n, io, 0][msk] - r2c[:, io, 0][msk]) / env[msk]))
    assert max(errs) < 1e-5
    out['conv'] = errs
    ok("C1  a = 0: grid steps 0.1 m and 0.05 m: change of chi^(2)_4 for t <= 200 m, relative to its local maximum: %.1e, %.1e, %.1e, %.1e (r_* = 0, 5 m, 20 m, 40 m)" % tuple(errs))
    assert np.max(abs(r1.imag)) == 0 and np.max(abs(r2.imag)) == 0
    f0 = res['f0']
    w20, w21, w22 = f0[(2, 2, 0)][0], f0[(2, 2, 1)][0], f0[(2, 2, 2)][0]
    lin2 = freqs_second(0.0)
    w40, w41, w42 = lin2[0], lin2[2], lin2[4]
    assert abs(w40 - (0.867416 - 0.096392j)) < 1e-5
    r0 = res['r0']
    Zpp = res['fd0_pp']['parts'][0]['Z']
    Zcut = res['fd0_cut+']['parts'][0]['Z']
    Rup = res['fd0_pp']['Rup_a']
    rows0 = []
    for io in range(3):
        x = XOBS0[io]
        rat, ratc = [], []
        for (u1, u2) in ((30, 80), (40, 90)):
            msk = (ts >= u1 + x) & (ts <= u2 + x)
            t = ts[msk]
            a1, _, res1 = rfit(t, r1[msk, io, 0].real, [w20, w21, w22])
            a2, cr, res2 = rfit(t, r2[msk, io, 0].real, [2 * w20, w20 + w21, w40, w41, w42],
                                damped=(-2 * w20.imag, -(w20 + w21).imag), powers=(5, 6))
            pred = a1[0]**2 * Zpp[io] / (r0[io] * Rup[io]**2)
            predc = 2 * abs(a1[0])**2 * Zcut[io].real / (r0[io] * abs(Rup[io])**2)
            rat.append(a2[0] / pred)
            ratc.append(cr[0] / predc)
        N = Zpp[io] / (r0[io] * Rup[io]**2)
        Nc = 2 * Zcut[io].real / (r0[io] * abs(Rup[io])**2)
        rows0.append((x, N, rat, Nc, ratc))
    for io, tol in ((0, 2e-3), (1, 3e-3), (2, 1.5e-2)):
        assert max(abs(q - 1) for q in rows0[io][2]) < tol, rows0[io][2]
    for io, tol in ((0, 3e-3), (1, 1e-2)):
        assert max(abs(q - 1) for q in rows0[io][4]) < tol, rows0[io][4]
    out['rows0'] = rows0
    # dependence on the interval of the fit (a = 0): intervals u1 <= t - r_* <= u1 + 50 m, u1 = 30, 35, ..., 50 m
    slide = []
    for io in range(3):
        x = XOBS0[io]
        dq, dc = [], []
        for u1 in (30, 35, 40, 45, 50):
            msk = (ts >= u1 + x) & (ts <= u1 + 50 + x)
            t = ts[msk]
            a1, _, _ = rfit(t, r1[msk, io, 0].real, [w20, w21, w22])
            a2, cr, _ = rfit(t, r2[msk, io, 0].real, [2 * w20, w20 + w21, w40, w41, w42],
                             damped=(-2 * w20.imag, -(w20 + w21).imag), powers=(5, 6))
            dq.append(abs(a2[0] / (a1[0]**2 * Zpp[io] / (r0[io] * Rup[io]**2)) - 1))
            dc.append(abs(cr[0] / (2 * abs(a1[0])**2 * Zcut[io].real / (r0[io] * abs(Rup[io])**2)) - 1))
        slide.append((max(dq), max(dc)))
    assert slide[0][0] < 5e-4 and slide[1][0] < 3e-3 and slide[2][0] < 3e-2 and slide[0][1] < 5e-3 and slide[1][1] < 2e-2
    out['slide'] = slide
    ok("C2  a = 0, quadratic mode 2 omega_220: fitted/predicted amplitude at r_* = 0, 5 m, 10 m: %s" %
       ", ".join("%.4f%+.4fi" % (q[2][1].real, q[2][1].imag) for q in rows0))
    ok("C3  a = 0, purely damped quadratic mode (omega_ab = 2i Im omega_220, on the cut): fitted/Re(predicted) at r_* = 0, 5 m: %.4f, %.4f"
       % (rows0[0][4][1], rows0[1][4][1]))
    ok("C3b a = 0, five intervals of fit: largest deviations of the ratios from 1 at r_* = 0, 5 m, 10 m: 2 omega_220: %.1e, %.1e, %.1e; damped mode: %.1e, %.1e, %.1e"
       % (slide[0][0], slide[1][0], slide[2][0], slide[0][1], slide[1][1], slide[2][1]))
    # ---------------------------------------------------------------- nonlinear tail (a = 0)
    dt = ts[1] - ts[0]
    rr, _ = ks.r_of_x(np.array(XOBS0), 0.0)
    I = {}
    for io in (4, 5, 6):
        I[io] = np.sum(r1[ts <= 540, io, 0].real**2) * dt
    # extrapolation to infinity: I(r) = I_inf + c/r^2 (for an outgoing wave the term in 1/r vanishes)
    ex2 = lambda i_, j_: (I[j_] * rr[j_]**2 - I[i_] * rr[i_]**2) / (rr[j_]**2 - rr[i_]**2)
    ex1 = lambda i_, j_: (I[j_] * rr[j_] - I[i_] * rr[i_]) / (rr[j_] - rr[i_])
    Iinf = ex2(5, 6)
    assert max(abs(ex2(4, 5) / Iinf - 1), abs(ex2(4, 6) / Iinf - 1)) < 3e-4          # consistent pairs with 1/r^2 ...
    assert abs(ex1(4, 5) / ex1(5, 6) - 1) > 5e-3                                      # ... not with 1/r
    out['Iext'] = (I[4], I[5], I[6], ex2(4, 5), ex2(5, 6), ex2(4, 6), ex1(4, 5), ex1(5, 6))
    l = 4
    coef = 2.0**(2 * l) * float(mp.factorial(l))**4 / float(mp.factorial(2 * l) * mp.factorial(2 * l + 1))
    P4 = lambda x: (35 * x**4 - 30 * x**2 + 3) / 8
    tail = []
    Tg = np.array([350.0, 400.0, 450.0, 500.0, 520.0, 540.0])
    for io in (2, 3, 4):
        pred0 = -np.sqrt(5 / 7) * Iinf * coef * rr[io] * P4(rr[io] - 1)
        vals = np.array([r2[np.argmin(abs(ts - t)), io, 0].real * t**5 / pred0 for t in Tg])
        A2 = np.array([np.ones(len(Tg)), 1 / Tg]).T
        c = np.linalg.lstsq(A2, vals, rcond=None)[0]
        i1, i2 = np.argmin(abs(ts - 500.0)), np.argmin(abs(ts - 540.0))
        p = -np.log(abs(r2[i2, io, 0] / r2[i1, io, 0])) / np.log(ts[i2] / ts[i1])
        # other forms of the correction: c0 + c1/t + c2/t^2 and c0 + c1 ln(t)/t + c2/t
        cb = np.linalg.lstsq(np.array([np.ones(len(Tg)), 1 / Tg, 1 / Tg**2]).T, vals, rcond=None)[0]
        cc = np.linalg.lstsq(np.array([np.ones(len(Tg)), np.log(Tg) / Tg, 1 / Tg]).T, vals, rcond=None)[0]
        tail.append((XOBS0[io], rr[io], vals, c, p, cb[0], cc[0]))
        assert 5.0 < p < 5.2 and abs(c[0] - 1) < 0.03 and 0.97 < min(cb[0], cc[0]) and max(cb[0], cc[0]) < 1.06, (p, c, cb, cc)
    out['tail'] = (Iinf, tail, Tg)
    ok("C4  a = 0, nonlinear tail of chi^(2)_4: local exponent between t = 500 m and 540 m: %s (prediction 5)"
       % ", ".join("%.3f" % q[4] for q in tail))
    ok("C5  amplitude of the tail / prediction (static profile, int chi_1^2 du = %.4f), extrapolated to t = infinity: %s; at t = 540 m: %s"
       % (Iinf, ", ".join("%.3f" % q[3][0] for q in tail), ", ".join("%.3f" % q[2][-1] for q in tail)))
    ok("C5b other forms of the correction: c0 = %s (with a term in 1/t^2), %s (with a term in ln(t)/t)"
       % (", ".join("%.3f" % q[5] for q in tail), ", ".join("%.3f" % q[6] for q in tail)))
    # last changes of sign of the second-order and first-order signals (end of the oscillatory regime)
    def last_zero(y, t1):
        idx = np.where((y[:-1] * y[1:] < 0) & (ts[:-1] > t1))[0]
        return ts[idx[-1]], np.max(abs(y[max(idx[-1] - 40, 0):idx[-1] + 1]))
    z5 = last_zero(r2[:, 1, 0].real, 50.0)
    z40 = last_zero(r2[:, 4, 0].real, 60.0)
    z40_1 = last_zero(r1[:, 4, 0].real, 60.0)
    assert 225 < z5[0] < 240 and 98 < z40[0] < 110 and 180 < z40_1[0] < 300
    assert 1e3 < z40[1] / z40_1[1] < 1e7
    out['zeros'] = (z5, z40, z40_1)
    ok("C5c last change of sign of chi^(2)_4: t = %.1f m at r_* = 5 m, t = %.1f m at r_* = 40 m (level %.1e); of chi^(1)_2 at r_* = 40 m: t = %.1f m (level %.1e)"
       % (z5[0], z40[0], z40[1], z40_1[0], z40_1[1]))
    # ---------------------------------------------------------------- a = 0.9 m
    ts, r1, r2 = res['tdk']
    fk = res['fk']
    lin1 = [fk[k][0] for k in fk]
    names1 = list(fk.keys())
    wp, wm = fk[(2, 2, 0)][0], fk[(2, -2, 0, "'")][0]
    wq, wm1 = fk[(2, 2, 1)][0], fk[(2, -2, 1, "'")][0]
    lin2 = freqs_second(AK)
    quad = [2 * wp, wp + wm, 2 * wm, wp + wq, wm + wq, wp + wm1, wm + wm1]
    assert abs(wp - (0.78164 - 0.06929j)) < 1e-5 and abs(wm - (-0.38780 - 0.09379j)) < 1e-5
    rk = res['rk']
    rowsk = []
    for combo, iq, mult in (('pp', 0, 1), ('pm', 1, 2), ('mm', 2, 1)):
        o = res['fdk_' + combo]
        row = []
        for io in range(3):
            x = XOBSK[io]
            w2 = np.sqrt(rk[io]**2 + AK**2)
            Zs = sum(p['b'][0] * p['Z'][io] for p in o['parts'])
            N = mult * Zs / (w2 * o['Rup_a'][io] * o['Rup_b'][io] * o['ba'][0] * o['bb'][0])
            rat = []
            for (u1, u2) in ((45, 110), (50, 120)):
                msk = (ts >= u1 + x) & (ts <= u2 + x)
                t = ts[msk]
                a1, res1 = cfit(t, r1[msk, io, 0], lin1)
                amp = {'p': a1[names1.index((2, 2, 0))], 'm': a1[names1.index((2, -2, 0, "'"))]}
                a2, res2 = cfit(t, r2[msk, io, 0], quad + lin2, powers=(5, 6))
                rat.append(a2[iq] / (N * amp[combo[0]] * amp[combo[1]]))
            row.append((x, N, rat))
        rowsk.append((combo, o['Omega'], row))
        for io, tol in ((0, 1e-2), (1, 1.5e-2)):
            assert max(abs(q - 1) for q in row[io][2]) < tol, (combo, row[io][2])
    out['rowsk'] = rowsk
    ok("C6  a = 0.9 m, quadratic modes in chi^(2)_4, fitted/predicted amplitudes at r_* = 0: (2,2,0)^2: %.4f%+.4fi; (2,2,0)x(2,-2,0)': %.4f%+.4fi; (2,-2,0)'^2: %.4f%+.4fi"
       % tuple(v for combo, Om, row in rowsk for v in (row[0][2][0].real, row[0][2][0].imag)))
    return out


# =====================================================================================================================
def part_D(res):
    print("D  energy absorbed from a quasinormal mode", flush=True)
    mp.mp.dps = 20
    out = {}
    rows = []
    for a in (0.0, 0.5, 0.7, 0.9, 0.99):
        for mz in (2, -2):
            w, A = c5.pair(0, 2, mz, 0, a)
            if mz < 0:
                w, A = -np.conj(complex(w)), np.conj(complex(A))
            M = ke.Mode(0, 2, 2, a, w, A)
            rp = float(M.eq.rp)
            OmH = a / (2 * rp)
            w = complex(w)
            k = w - 2 * OmH
            eta = 2 * rp * (k * np.conj(w)).real / (abs(w)**2 * abs(complex(M.Bref))**2)
            # equatorial circular photon orbit (prograde for the mode (2,2,0), retrograde for the mirror mode), its tortoise
            # coordinate, and the estimate E_H/E_inf = eta exp(-4 |Im omega| r_*^ph)
            rph = 2 * (1 + np.cos(2 / 3 * np.arccos(-a if mz > 0 else a)))
            rm_ = 1 - np.sqrt(1 - a * a)
            if a == 0:
                rsph = rph + 2 * np.log(rph / 2 - 1)
            else:
                rsph = rph + 2 * rp / (rp - rm_) * np.log((rph - rp) / 2) - 2 * rm_ / (rp - rm_) * np.log((rph - rm_) / 2)
            est = eta * np.exp(4 * w.imag * rsph)
            rows.append((a, mz, w, complex(M.Bref), (k * np.conj(w)).real / abs(w)**2, eta, rsph, est))
            if a in (0.0, 0.9) and mz == 2:
                # flux F(r) = pi Delta Im(conj(omega) conj(R) R') N0 (t = 0), R = R^up, and energy between two spheres
                eq = M.eq
                b = np.array(M.b, dtype=complex)
                key = (0, 2, M.nb)
                sg = np.ones(M.nb)
                sg[:len(ke._SGN[key])] = ke._SGN[key]
                X2 = kq._GAL[key][2] * sg[:, None] * sg[None, :]
                ls = 2 + np.arange(M.nb)
                N0 = float(np.sum(abs(b)**2))
                N2 = float((np.conj(b) @ X2 @ b).real)
                Nang = float(np.sum(abs(b)**2 * ls * (ls + 1)))

                def RdR(r):
                    R, dR = eq.in_at(mp.mpf(r))
                    return complex(R / M.Bref), complex(dR / M.Bref)

                def flux(r):
                    R, dR = RdR(r)
                    D = r * r - 2 * r + a * a
                    return np.pi * D * (np.conj(w) * np.conj(R) * dR).imag * N0

                def dens(r):
                    R, dR = RdR(r)
                    D = r * r - 2 * r + a * a
                    return 0.5 * np.pi * (((r * r + a * a)**2 / D * N0 - a * a * (N0 - N2)) * abs(w)**2 * abs(R)**2
                                          + (Nang - a * a * 4 / D * N0) * abs(R)**2 + D * abs(dR)**2 * N0)
                r1_, r2_ = rp + 1.0, rp + 6.0
                xg, wg = np.polynomial.legendre.leggauss(40)
                E = sum(wg_ * dens(r1_ + (r2_ - r1_) * (x_ + 1) / 2) for x_, wg_ in zip(xg, wg)) * (r2_ - r1_) / 2
                lhs, rhs = 2 * w.imag * E, flux(r1_) - flux(r2_)
                assert abs(lhs / rhs - 1) < 1e-9, (lhs, rhs)
                out[('balance', a)] = abs(lhs / rhs - 1)
                # limits: horizon and infinity
                z = 1e-5
                R, dR = RdR(rp + z)
                fh = flux(rp + z) / (-2 * np.pi * rp * (k * np.conj(w)).real * abs(R)**2 * N0)
                R, dR = RdR(150.0)
                fi = flux(150.0) / (np.pi * abs(w)**2 * abs(R)**2 * 150.0**2 * N0)
                assert abs(fh - 1) < 1e-3 and abs(fi - 1) < 0.03, (fh, fi)
                # |R^up| at the horizon: |R^in| = e^{Im(omega) r_*}
                rst = (rp + z) + 2 * rp / (2 * np.sqrt(1 - a * a)) * np.log(z / 2) - (2 * (1 - np.sqrt(1 - a * a)) / (2 * np.sqrt(1 - a * a))) * np.log((z + 2 * np.sqrt(1 - a * a)) / 2)
                Rh = RdR(rp + z)[0]
                assert abs(abs(Rh) * abs(complex(M.Bref)) / np.exp(w.imag * rst) - 1) < 1e-3
                ok("D%d  a = %.1f m, (2,2,0): balance 2 Im(omega) E = F(r_1) - F(r_2): %.1e; flux/limit at the horizon %.5f, at r = 150 m %.4f"
                   % (1 if a == 0 else 2, a, out[('balance', a)], fh, fi))
    out['rows'] = rows
    assert abs(rows[0][6] - (3 - 2 * np.log(2))) < 1e-12 and abs(rows[0][7] - 0.443) < 2e-3
    assert rows[6][7] > 1.0 and rows[7][7] < 0.35          # a = 0.9 m: prograde above, mirror below the value for a = 0
    e0 = rows[0][5]
    assert abs(e0 - 4 / abs(rows[0][3])**2) < 1e-12 and abs(rows[0][5] - rows[1][5]) < 1e-9
    ok("D3  eta = (r_+^2+a^2) Re(k conj(omega)) / (|omega|^2 |B^ref|^2): a = 0: %.4f; a = 0.9 m: %.4f (prograde), %.4f (mirror); estimates of E_H/E_inf: %.2f, %.2f, %.2f"
       % (rows[0][5], rows[6][5], rows[7][5], rows[0][7], rows[6][7], rows[7][7]))
    mp.mp.dps = 15
    return out


# =====================================================================================================================
def cnum(z, nd=4):
    return "$%.*f%s%.*f\\,\\mathrm{i}$" % (nd, z.real, '+' if z.imag >= 0 else '-', nd, abs(z.imag))


def part_E(res, C, D):
    print("E  tables and figures", flush=True)
    f0 = res['f0']
    w0 = f0[(2, 2, 0)][0]
    lines = []
    r0 = C['rows0']
    lines.append("$0$ & $(2,2,0)\\times(2,2,0)$ & %s & %s & %s & %s & %s \\\\" %
                 (cnum(2 * w0), cnum(r0[0][1]), cnum(r0[0][2][1]), cnum(r0[1][1]), cnum(r0[1][2][1])))
    lines.append("$0$ & $(2,2,0)\\times(2,-2,0)'$ & %s & $%.4f$ & $%.4f$ & $%.4f$ & $%.4f$ \\\\" %
                 ("$%.4f\\,\\mathrm{i}$" % (2 * w0.imag), r0[0][3], r0[0][4][1], r0[1][3], r0[1][4][1]))
    lines.append("\\hline")
    lab = {'pp': "$(2,2,0)\\times(2,2,0)$", 'pm': "$(2,2,0)\\times(2,-2,0)'$", 'mm': "$(2,-2,0)'\\times(2,-2,0)'$"}
    for combo, Om, row in C['rowsk']:
        lines.append("$0.9$ & %s & %s & %s & %s & %s & %s \\\\" %
                     (lab[combo], cnum(Om), cnum(row[0][1]), cnum(row[0][2][0]), cnum(row[1][1]), cnum(row[1][2][0])))
    open(os.path.join(GEN, 'rin_quad_table.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    # tail table
    Iinf, tail, Tg = C['tail']
    lines = []
    for x, r, vals, c, p, cb0, cc0 in tail:
        lines.append("$%d$ & $%.2f$ & $%.3f$ & " % (x, r, p) + " & ".join("$%.3f$" % v for v in vals[[0, 1, 3, 5]]) + " & $%.3f$ \\\\" % c[0])
    open(os.path.join(GEN, 'rin_tail_table.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    # absorption table
    lines = []
    for a, mz, w, B, kk, eta, rsph, est in D['rows']:
        lines.append("$%s$ & $%s$ & %s & $%.4f$ & $%.4f$ & $%.4f$ & $%.2f$ & $%.2f$ \\\\" %
                     (("%g" % a), "(2,2,0)" if mz > 0 else "(2,-2,0)'", cnum(w), abs(B), kk, eta, rsph, est))
        if mz < 0 and a < 0.99:
            lines.append("\\hline")
    open(os.path.join(GEN, 'rin_abs_table.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    ok("E1  tables gen/rin_quad_table.tex, gen/rin_tail_table.tex, gen/rin_abs_table.tex")
    # figures (a = 0): A: r_* = 5 m, linear time axis; B: r_* = 40 m, logarithmic time axis
    ts, r1, r2 = res['td0']
    w20, w21, w22 = f0[(2, 2, 0)][0], f0[(2, 2, 1)][0], f0[(2, 2, 2)][0]
    io = 1
    x = XOBS0[io]
    msk = (ts >= 30 + x) & (ts <= 80 + x)
    a1, _, _ = rfit(ts[msk], r1[msk, io, 0].real, [w20, w21, w22])
    rr0 = res['r0']
    Zpp, Zcut, Rup = res['fd0_pp']['parts'][0]['Z'], res['fd0_cut+']['parts'][0]['Z'], res['fd0_pp']['Rup_a']
    apred = a1[0]**2 * Zpp[io] / (rr0[io] * Rup[io]**2)
    cpred = 2 * abs(a1[0])**2 * Zcut[io].real / (rr0[io] * abs(Rup[io])**2)
    quadsig = 2 * (apred * np.exp(-2j * w20 * ts)).real + cpred * np.exp(2 * w20.imag * ts)

    def curve(tt, y, color, style='', lo=-99.0, logt=False):
        pts = []
        for t_, v in zip(tt, y):
            lv = np.log10(max(abs(v), 1e-300))
            if lv > lo:
                pts.append("(%.3f,%.3f)" % (np.log10(t_) if logt else t_, lv))
        return "\\draw[%s%s] %s;\n" % (color, style, " -- ".join(pts))
    # second-order signal minus the fitted linear modes and tail terms (interval of the fit of the table)
    lin2 = freqs_second(0.0)
    w40, w41, w42 = lin2[0], lin2[2], lin2[4]
    mskf = (ts >= 40 + x) & (ts <= 90 + x)
    tf = ts[mskf]
    fr = [2 * w20, w20 + w21, w40, w41, w42]
    dm = (-2 * w20.imag, -(w20 + w21).imag)
    a2, cr, res2 = rfit(tf, r2[mskf, io, 0].real, fr, damped=dm, powers=(5, 6))
    other = sum(2 * (a2[k_] * np.exp(-1j * fr[k_] * tf)).real for k_ in range(1, 5)) + cr[1] * np.exp(-dm[1] * tf) + cr[2] * tf**-5.0 + cr[3] * tf**-6.0
    extracted = r2[mskf, io, 0].real - other
    dev = np.max(abs(extracted - quadsig[mskf])) / np.max(abs(quadsig[mskf]))
    assert dev < 6e-3, dev
    from scipy.ndimage import maximum_filter1d
    envq = maximum_filter1d(abs(quadsig), size=101)                  # local maxima over 10 m
    envt = maximum_filter1d(abs(r2[:, io, 0].real), size=101)
    frac = {t_: envq[np.argmin(abs(ts - t_))] / envt[np.argmin(abs(ts - t_))] for t_ in (40.0, 60.0)}
    assert 1e-3 < frac[60.0] < 1e-2 and 1e-2 < frac[40.0] < 0.1
    pw = abs(extracted - quadsig[mskf]) / envq[mskf]
    pw1, pw2 = np.max(pw[tf <= 85.0]), np.max(pw[tf > 85.0])
    assert pw1 < 0.03 and pw2 < 0.3
    sel = np.arange(len(ts))[(ts >= 20) & (ts <= 200)][::10]
    with open(os.path.join(GEN, 'rin_quad_figA.tex'), 'w') as fo:
        fo.write(curve(ts[sel], r1[sel, io, 0].real, 'gray', ''))
        fo.write(curve(ts[sel], r2[sel, io, 0].real, 'black', ', thick'))
        fo.write(curve(tf[::10], extracted[::10], 'red', ', thick'))
        sel2 = np.arange(len(ts))[(ts >= 30) & (ts <= 110)][::10]
        fo.write(curve(ts[sel2], quadsig[sel2], 'blue', ', dashed'))
    io = 4
    rr, _ = ks.r_of_x(np.array(XOBS0), 0.0)
    coef = 2.0**8 * 24.0**4 / (40320.0 * 362880.0)
    pred0 = np.sqrt(5 / 7) * Iinf * coef * rr[io] * (35 * (rr[io] - 1)**4 - 30 * (rr[io] - 1)**2 + 3) / 8
    tl = np.exp(np.linspace(np.log(50.0), np.log(555.0), 240))
    idx = [np.argmin(abs(ts - t_)) for t_ in tl]
    with open(os.path.join(GEN, 'rin_quad_figB.tex'), 'w') as fo:
        fo.write(curve(ts[idx], r2[idx, io, 0].real, 'black', ', thick', logt=True))
        tl2 = np.array([110.0, 555.0])
        fo.write(curve(tl2, pred0 * tl2**-5.0, 'red', ', dashed', logt=True))
        fo.write(curve(ts[idx], r1[idx, io, 0].real, 'gray', '', lo=-11.5, logt=True))
    ok("E2  figure files gen/rin_quad_figA.tex, gen/rin_quad_figB.tex")
    # numbers quoted in the text
    print("   numbers quoted in the text:")
    print("     a = 0: omega_220 = %s, 2 omega = %s, omega_440 = %s" % (w20, 2 * w20, freqs_second(0.0)[0]))
    print("     a = 0, r_* = 5 m: |a_1| = %.4f, |quadratic amplitude| = %.4f, damped coefficient = %.4f" % (abs(a1[0]), abs(apred), cpred))
    print("     a = 0, r_* = 5 m: fitted amplitudes in chi2: 2w0: %.4e, w440: %.4e, w441: %.4e; fit residual %.1e; extracted vs predicted quadratic signal: %.1e of the maximum; relative to the local maximum: %.3f (t <= 85 m), %.3f (t > 85 m); ratio of the envelopes quadratic/total at t = 40, 60: %.2e, %.2e"
          % (abs(a2[0]), abs(a2[2]), abs(a2[3]), res2, dev, pw1, pw2, frac[40.0], frac[60.0]))
    print("     integral of chi_1^2: I(40), I(80), I(120) = %.4f, %.4f, %.4f; extrapolations in 1/r^2: %.4f, %.4f, %.4f; in 1/r: %.4f, %.4f" % C['Iext'])
    print("     sliding intervals (a = 0):", C['slide'])
    print("     zeros:", C['zeros'])
    for x, N, rat, Nc, ratc in C['rows0']:
        print("     a = 0, r_* = %g: N = %s, ratios %s; cut: N = %.5f, ratios %s" % (x, N, rat, Nc, ratc))
    for combo, Om, row in C['rowsk']:
        for x, N, rat in row:
            print("     a = 0.9, %s, omega_ab = %s, r_* = %g: N = %s, ratios %s" % (combo, Om, x, N, rat))
    print("     asymptotics (a = 0): a = %s, z = %s; real axis r = 30: %.3f" % (res['asym'][0], res['asym'][1], res['real30']))
    print("     tail: Iinf = %.4f; rows (r_*, r, ratios at t = %s, [intercept, slope], exponent):" % (Iinf, Tg))
    for q in tail:
        print("       ", q)
    print("     convergence:", C['conv'])
    for row in D['rows']:
        print("     absorption: a = %g, mz = %d, omega = %s, B^ref = %s, Re(k conj w)/|w|^2 = %.4f, eta = %.4f, r_*^ph = %.3f, E_H/E_inf ~ %.3f" % row)


if __name__ == '__main__':
    part_A()
    res = run_jobs()
    part_B(res)
    C = part_C(res)
    D = part_D(res)
    part_E(res, C, D)
    print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NOK[0], time.time() - T0))
