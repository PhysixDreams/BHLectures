#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Excitation and content of a ringdown": checks and numerical results.
Uses kerr_qnm.py, kerr_nearext.py, kerr_excitation.py and kerr_scalar_bl.py; produces the tables gen/rin_exc_table.tex,
gen/rin_exp_table.tex, gen/rin_fit_table.tex and the figure files gen/rin_exp_figA.tex, gen/rin_exp_figB.tex.

 A. symbolic checks (SymPy): Laplace transform of the Teukolsky equation, derivative of the potentials, reduced form of the
    scalar wave equation used by the time-domain code, finite part of the integrals z^beta z^n;
 B. angular functions for complex c: bilinear orthogonality, Hellmann-Feynman formula, matrix element of cos(theta),
    first-order mixing coefficients;
 C. derivative of the Wronskian at a quasinormal frequency: Cauchy's formula against the regularized norm integral
    (three variants of the regularization at the horizon); mirror symmetry of the excitation factors;
 D. excitation factors: comparison with published values (Berti & Cardoso 2006, Lo, Sabani & Cardoso 2025, Oshita 2021),
    table for the gravitational modes, overtones, near-extremal behaviour;
 E. numerical experiment: evolution of a scalar field with azimuthal number 2 on the Kerr spacetime with a = 0.9 m and
    comparison with the sum over the quasinormal modes, the amplitudes being computed from the initial data; fits.

The computations of parts C to E are distributed over two processes.  Run time: about 35 minutes (two cores).
Optional cache of the mode computations: set the environment variable RIN5_CACHE to a file name.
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
import kerr_nearext as ne
import kerr_excitation as ke
import kerr_scalar_bl as ks

T0 = time.time()
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
j = mp.mpc(0, 1)


def ok(msg):
    print("%-108s OK  [%5.0f s]" % (msg, time.time() - T0), flush=True)


# =====================================================================================================================
# A. symbolic checks
# =====================================================================================================================
def part_A():
    t, r, th, a, m, om, lam = sp.symbols('t r theta a m omega lambda')
    mz = sp.Symbol('mm')
    Delta = r**2 - 2 * m * r + a**2
    # test functions (the identities are linear in the functions and their derivatives, which take generic values at the test points)
    Rt = r**3 + 2 * r + 1 / (r + 1) + sp.I * r**2
    St = sp.sin(th)**2 * sp.cos(th) + sp.Rational(3, 10) * sp.sin(th) + sp.I * sp.cos(2 * th)
    pts = [{r: sp.Rational(37, 10), th: sp.Rational(7, 10), a: sp.Rational(3, 5), m: 1, om: sp.Rational(4, 7) - sp.I / 9, lam: sp.Rational(21, 8) + sp.I / 5, mz: 2},
           {r: sp.Rational(23, 4), th: sp.Rational(19, 10), a: sp.Rational(9, 10), m: sp.Rational(6, 5), om: -sp.Rational(1, 3) - sp.I / 4, lam: sp.Rational(1, 8) - sp.I, mz: -1},
           {r: sp.Rational(5, 2), th: sp.Rational(1, 4), a: sp.Rational(1, 5), m: 1, om: sp.Rational(9, 7) + sp.I / 3, lam: 7 + sp.I / 2, mz: 3}]

    def num(e, p):
        return abs(complex(sp.N(e.subs(p), 30)))
    frA = (r**2 + a**2)**2 / Delta - a**2 * sp.sin(th)**2
    for s in (-2, -1, 0, 1, 2):
        frB = 4 * sp.I * mz * m * a * r / Delta - 2 * s * (m * (r**2 - a**2) / Delta - r - sp.I * a * sp.cos(th))

        # Teukolsky operator on functions e^{i mz phi} f(t, r, theta): T = T^(r) + T^(theta) [Lemma "splitting of the Teukolsky operator"]
        def Kop(g):      # K = (r^2 + a^2) d_t + a d_phi
            return (r**2 + a**2) * sp.diff(g, t) + a * sp.I * mz * g

        def Qop(g):      # Q = i (a sin(theta) d_t + d_phi / sin(theta))
            return sp.I * (a * sp.sin(th) * sp.diff(g, t) + sp.I * mz * g / sp.sin(th))

        def Top(f):
            Tr = Kop(Kop(f)) / Delta - s * sp.diff(Delta, r) / Delta * Kop(f) + 4 * s * r * sp.diff(f, t) \
                - Delta**(-s) * sp.diff(Delta**(s + 1) * sp.diff(f, r), r)
            Tth = Qop(Qop(f)) - 2 * s * sp.cos(th) / sp.sin(th) * Qop(f) + 4 * sp.I * s * a * sp.cos(th) * sp.diff(f, t) \
                - sp.diff(sp.sin(th) * sp.diff(f, th), th) / sp.sin(th) + (s**2 * sp.cos(th)**2 / sp.sin(th)**2 - s) * f
            return Tr + Tth
        # (a) T = frak{A} d_t^2 + frak{B} d_t + C, C without time derivative: test on f = (1, t, t^2/2) x R S
        g = Rt * St
        C0 = Top(g)
        e1 = Top(t * g) - (frB * g + t * C0)
        e2 = Top(t**2 / 2 * g) - (frA * g + t * frB * g + t**2 / 2 * C0)
        # (b) on e^{-i omega t} R S: (-omega^2 A - i omega B + C)(R S) = -(S calR R + R calS S)
        K = (r**2 + a**2) * om - a * mz
        A_ = lam + 2 * a * mz * om - a**2 * om**2
        Pi = (K**2 - 2 * sp.I * s * (r - m) * K) / Delta + 4 * sp.I * s * om * r - lam
        calR = Delta**(-s) * sp.diff(Delta**(s + 1) * sp.diff(Rt, r), r) + Pi * Rt
        qang = a**2 * om**2 * sp.cos(th)**2 - 2 * a * om * s * sp.cos(th) - (mz + s * sp.cos(th))**2 / sp.sin(th)**2 + s + A_
        calS = sp.diff(sp.sin(th) * sp.diff(St, th), th) / sp.sin(th) + qang * St
        e3 = (-om**2 * frA - sp.I * om * frB) * g + C0 + St * calR + Rt * calS
        # (c) derivative with respect to omega of the sum of the two potentials (lambda fixed, A = lambda + 2 a m omega - a^2 omega^2)
        e4 = sp.diff(Pi + qang, om) - (2 * om * frA + sp.I * frB)
        for p in pts:
            for e in (e1, e2, e3, e4):
                assert num(e.subs(t, sp.Rational(3, 7)), p) < 1e-18 * (1 + num(C0, p)), (s, num(e.subs(t, sp.Rational(3, 7)), p))
    ok("A1  Teukolsky operator = A d_t^2 + B d_t + C with the stated A and B (s = -2, ..., 2; 3 points)")
    ok("A2  separated form of the transformed operator; d(Pi + q)/d omega = 2 omega A + i B")
    s = sp.Symbol('s')
    R, S = sp.Function('R')(r), sp.Function('S')(th)

    # reduced scalar equation: (Delta/varpi^3) d_r(Delta d_r(u/varpi)) = u_xx - (G^2 + G_x) u, d/dx = (Delta/varpi^2) d/dr
    u = sp.Function('u')(r)
    vp = sp.sqrt(r**2 + a**2)
    dx = lambda g: Delta / vp**2 * sp.diff(g, r)
    G = r * Delta / vp**4
    lhs = Delta / vp**3 * sp.diff(Delta * sp.diff(u / vp, r), r)
    assert sp.simplify(lhs - (dx(dx(u)) - (G**2 + dx(G)) * u)) == 0
    dG = (Delta / vp**2) * ((Delta + r * (2 * r - 2 * m)) / vp**4 - 4 * r**2 * Delta / vp**6)
    assert sp.simplify(dx(G) - dG) == 0
    ok("A3  reduced form of the scalar wave equation used by kerr_scalar_bl.py")

    # finite part: the loop integral of z^beta z^n around 0 is (e^{2 pi i beta} - 1) rho^{beta+n+1} / (beta + n + 1)
    mp.mp.dps = 30
    beta, rho = mp.mpc('-2.3', '0.7'), mp.mpf('0.4')
    for n in range(4):
        loop = mp.quad(lambda ph: rho**beta * mp.exp(j * beta * ph) * (rho * mp.exp(j * ph))**n * j * rho * mp.exp(j * ph), mp.linspace(0, 2 * mp.pi, 9))
        assert abs(loop - (mp.exp(2 * mp.pi * j * beta) - 1) * rho**(beta + n + 1) / (beta + n + 1)) < mp.mpf(10)**(-22)
    mp.mp.dps = 15
    ok("A4  loop integral of z^(beta+n) around the origin (finite part)")

    # bound on the coordinate speed |dr_*/dt| of signals: c_a = sup [1 - a^2 Delta/(r^2+a^2)^2]^(-1/2)
    rr = np.linspace(1.0, 60.0, 590001)

    def gmax(a_):
        sel = rr > 1 + np.sqrt(1 - a_ * a_)
        return np.max(a_**2 * (rr[sel]**2 - 2 * rr[sel] + a_**2) / (rr[sel]**2 + a_**2)**2)
    gs = [gmax(a_) for a_ in np.linspace(0.0, 1.0, 101)]
    assert all(g2 > g1 for g1, g2 in zip(gs, gs[1:])) and abs(gs[-1] - 2 / (4 + 2 * np.sqrt(2))**2) < 1e-9
    assert 1 / np.sqrt(1 - gs[-1]) < 1.023 and 0.0330 < gmax(0.9) < 0.0340
    ok("A5  sup of a^2 Delta/(r^2+a^2)^2 increases with a; = 0.0429 for a = m (c_a <= 1.0222); = %.4f for a = 0.9 m" % gmax(0.9))


# =====================================================================================================================
# B. angular functions
# =====================================================================================================================
def part_B():
    from scipy.special import roots_legendre
    xg, wg = roots_legendre(200)
    # B1 bilinear orthogonality and normalization for a complex c (quadrature of the functions themselves)
    for (s, mz, c) in ((-2, 2, 0.4 - 0.06j), (0, 2, 0.7 - 0.2j), (-1, 1, 0.3 - 0.3j), (-2, -1, 0.5 - 0.5j)):
        ev = kq.angular_spectrum(s, mz, c)
        ev = sorted(ev, key=lambda z: z.real)[:4]
        vecs = [ke.angular_vector(s, mz, c, A)[0] for A in ev]
        vals = [ke.angular_values(s, mz, b, xg) for b in vecs]
        for i_ in range(4):
            for k_ in range(4):
                q = np.sum(wg * vals[i_] * vals[k_])
                assert abs(q - (1.0 if i_ == k_ else 0.0)) < 1e-9, (s, mz, c, i_, k_, q)
        # the Hermitian products do not vanish
        herm = max(abs(np.sum(wg * vals[i_] * np.conj(vals[k_]))) for i_ in range(4) for k_ in range(i_))
        assert herm > 2e-3, (s, mz, c, herm)
        # the eigenfunction solves the angular equation (residual by finite differences)
        b, A = vecs[0], ev[0]
        xx = np.linspace(-0.6, 0.6, 7)
        hh = 1e-3
        S0, Sp, Sm = [ke.angular_values(s, mz, b, xx + d) for d in (0, hh, -hh)]
        d1, d2 = (Sp - Sm) / (2 * hh), (Sp - 2 * S0 + Sm) / hh**2
        resid = (1 - xx**2) * d2 - 2 * xx * d1 + (c**2 * xx**2 - 2 * c * s * xx - (mz + s * xx)**2 / (1 - xx**2) + s + A) * S0
        assert np.max(abs(resid)) < 2e-5 * np.max(abs(A * S0)), np.max(abs(resid))
        # Hellmann-Feynman formula against a centred difference of the eigenvalue
        l = max(abs(mz), abs(s))
        dc = 1e-4
        Ap = complex(kq.angular_eig(s, l, mz, c + dc, guess=ev[0]))
        Am = complex(kq.angular_eig(s, l, mz, c - dc, guess=ev[0]))
        assert abs((Ap - Am) / (2 * dc) - ke.dA_dc(s, mz, c, ev[0])) < 2e-7
    ok("B1  angular functions for complex c: bilinear orthonormality, equation, dA/dc (4 cases)")

    # B2 matrix element of x = cos(theta) between S^0_l and S^0_{l+1}, and first-order mixing
    for (s, mz) in ((-2, 2), (-2, 1), (-2, 0), (-1, 1), (0, 2), (-2, -2), (2, 2)):
        key = (s, mz, 40)
        ke.angular_vector(s, mz, 0.0, 0.0)
        A0, X1, X2 = kq._GAL[key]
        sg = np.ones(40)
        sg[:14] = ke._SGN[key]
        X1s = X1 * sg[:, None] * sg[None, :]
        lmin = max(abs(mz), abs(s))
        for k_ in range(6):
            l = lmin + k_
            el = np.sqrt(((l + 1)**2 - mz**2) * ((l + 1)**2 - s**2) / ((2 * l + 1) * (2 * l + 3))) / (l + 1)
            assert abs(X1s[k_ + 1, k_] - el) < 1e-12, (s, mz, l, X1s[k_ + 1, k_], el)
            if l >= 1:
                assert abs(X1s[k_, k_] + s * mz / (l * (l + 1))) < 1e-12
        # first-order mixing: S_l = S^0_l - (c s/(l+1)) x_{l+1} S^0_{l+1} + (c s/l) x_l S^0_{l-1} + O(c^2)
        c = 1e-4 * (1 - 0.5j)
        for k_ in (0, 1, 2):
            l = lmin + k_
            if l == 0:
                continue
            b, _ = ke.angular_vector(s, mz, c, A0[k_])
            up = -c * s / (l + 1) * np.sqrt(((l + 1)**2 - mz**2) * ((l + 1)**2 - s**2) / ((2 * l + 1) * (2 * l + 3))) / (l + 1)
            assert abs(b[k_ + 1] - up) < 5 * abs(c)**2, (s, mz, l, b[k_ + 1], up)
            if k_ >= 1:
                dn = c * s / l * np.sqrt((l**2 - mz**2) * (l**2 - s**2) / ((2 * l - 1) * (2 * l + 1))) / l
                assert abs(b[k_ - 1] - dn) < 5 * abs(c)**2
    ok("B2  matrix elements of cos(theta) in the basis S^0_l (signs of Appendix A) and first-order mixing coefficients")


# =====================================================================================================================
# mode computations (worker)
# =====================================================================================================================
def work(job):
    """job = (key, s, l, mz, a, w, A, opts); returns (key, dict).
    The Wronskian is a difference of two products that can be very large for the strongly damped modes; the relative error of
    its derivative computed by Cauchy's formula is estimated by  defect * |Delta^{s+1} R^in dR^up/dr| / (|dW/domega| rho),
    where `defect` measures the proportionality of R^in and R^up at the quasinormal frequency. When this estimate exceeds 1e-7,
    the frequency is refined and the computation is redone with 30 digits."""
    key, s, l, mz, a, w, A, opts = job
    t0 = time.time()
    a = mp.mpf(a)
    out = _work(key, s, l, mz, a, w, A, opts)
    out['digits'] = 15
    if out['errest'] > 1e-7:
        mp.mp.dps = 30
        try:
            f = lambda w_: kq.wronskian(s, l, mz, a, w_, Aguess=A)[0]
            w0 = mp.mpc(w)
            w2 = mp.findroot(f, (w0, w0 * (1 + mp.mpf('1e-9')), w0 * (1 - mp.mpf('1e-9') * j)), solver='muller', tol=mp.mpf(10)**(-24), maxsteps=40, verify=False)
            A2 = kq.angular_eig(s, l, mz, a * w2, guess=A)
            assert abs(w2 - w0) < 1e-8 * abs(w0), (key, w2, w0)
            first = out['errest']
            out = _work(key, s, l, mz, a, w2, A2, opts)
            out['digits'], out['errest15'] = 30, first
        finally:
            mp.mp.dps = 15
    out['time'] = time.time() - t0
    return key, out


def _work(key, s, l, mz, a, w, A, opts):
    M = ke.Mode(s, l, mz, a, w, A)
    out = dict(s=s, l=l, mz=mz, a=float(M.a), w=complex(M.w), A=complex(M.A), Bref=complex(M.Bref), defect=float(M.defect),
               rm=float(M.eq.rm), kappa=float(M.eq.kap), q=complex(M.eq.q))
    # radius of the circle of Cauchy's formula: R^in (hence the Wronskian) has poles at the exceptional frequencies of the horizon,
    # m Omega_H - i kappa (N - s), N >= 1; the circle is kept well inside the disc of holomorphy
    kap, OmH = float(M.eq.kap), float(M.a / (2 * M.m * M.eq.rp))
    dexc = min(abs(complex(M.w) - (mz * OmH - 1j * kap * (N_ - s))) for N_ in range(1, 400))
    rho = min(opts.get('rho', 0.02), 0.12 * dexc)
    if opts.get('nearext'):
        rho = min(rho, 0.2 * kap)
    out['dexc'], out['rho'] = dexc, rho
    dW = M.dW_cauchy(rho=rho, N=8)
    out['dW'] = complex(dW)
    scale = abs(M.eq.Delta(M.rc)**(s + 1) * M.Rc[0] * M.Rc[3])
    out['errest'] = float(M.defect * scale / (abs(dW) * rho))
    out['B'] = complex(M.B(dW))
    if s == -2:
        out['BSN'] = complex(M.B_SN(dW))
    if opts.get('norm'):
        dl = M.dlam()
        mid, outer = M.middle_part(dl), M.outer_part(dl)
        hs = M.horizon_part(dl, method='series')
        out['dWn'] = complex(hs + mid + outer)
        out['hor_series'] = complex(hs)
        out['beta'] = complex(-s - 1 - 2 * j * M.eq.q)
        if opts.get('loop'):
            out['hor_loop'] = complex(M.horizon_part(dl, method='loop'))
        if opts.get('direct'):
            out['hor_direct'] = complex(M.horizon_part(dl, method='direct'))
        if opts.get('theta2'):                  # another admissible direction for the half-line
            lo, hi = M.eq.admissible()
            out['outer'] = complex(outer)
            out['outer2'] = complex(M.outer_part(dl, theta=lo + 0.3 * (hi - lo)))
    if 'rs' in opts:
        out['Rgrid'] = np.array([complex(v) for v in M.R_up_real(opts['rs'])])
    out['b'] = M.b
    return out


# published values ----------------------------------------------------------------------------------------------------
# Berti & Cardoso, Phys. Rev. D 74, 104020 (2006), Tables III and V (units 2M = 1; j = a/M; columns m = -2, ..., 2)
BC_SN = {0.2: [0.13384 + 0.00380j, 0.13066 + 0.01398j, 0.12644 + 0.02431j, 0.12114 + 0.03460j, 0.11481 + 0.04465j],
         0.5: [0.14255 - 0.00798j, 0.13574 + 0.01864j, 0.12088 + 0.04702j, 0.096848 + 0.073395j, 0.066032 + 0.094125j],
         0.8: [0.15473 - 0.00179j, 0.13753 + 0.04581j, 0.08743 + 0.09424j, 0.00070 + 0.10841j, -0.091113 + 0.061347j],
         0.98: [0.16652 + 0.02731j, 0.12487 + 0.08994j, 0.01200 + 0.11809j, -0.056299 - 0.016701j, -0.042248 + 0.067331j]}
BC_T = {0.2: [0.015858 - 0.015534j, 0.020659 - 0.016165j, 0.026663 - 0.016183j, 0.034089 - 0.015199j, 0.043137 - 0.012654j],
        0.5: [0.008973 - 0.011907j, 0.017585 - 0.013461j, 0.032435 - 0.011025j, 0.055380 + 0.003377j, 0.081892 + 0.046677j],
        0.8: [0.006570 - 0.008740j, 0.017957 - 0.008866j, 0.040011 + 0.008791j, 0.034721 + 0.091829j, -0.24081 + 0.15010j]}
BC_S0 = {(0.4, 0): [0.12079 - 0.01047j, 0.12090 + 0.00828j, 0.11714 + 0.03012j, 0.10769 + 0.05442j, 0.09045 + 0.07951j],
         (0.9, 0): [0.13027 + 0.01075j, 0.11456 + 0.05709j, 0.05691 + 0.10467j, -0.05609 + 0.08585j, -0.05739 - 0.07009j],
         (0.4, 1): [-0.01305 - 0.22194j, 0.02373 - 0.25063j, 0.07830 - 0.27535j, 0.15482 - 0.28823j, 0.25502 - 0.27656j],
         (0.9, 1): [0.02430 - 0.23258j, 0.14156 - 0.26409j, 0.33334 - 0.16103j, 0.33715 + 0.26654j, -0.50193 + 0.31383j]}
BC_J0 = {'SN': 0.12690 + 0.02032j, 'T': 0.025587 - 0.016876j, 'S0': 0.11936 + 0.01343j, 'S1': 0.03552 - 0.26427j}
# Lo, Sabani & Cardoso, Phys. Rev. D 111, 124002 (2025), Table I: s = -2, l = m = 2, n = 0, Teukolsky normalization, M = 1
LSC = {0.0: 0.001599 - 0.001055j, 0.7: 0.002967 + 0.010638j, 0.9999: 0.000124 + 0.005321j}
# Oshita, Phys. Rev. D 104, 124032 (2021), Table IV: |E_22n| for a/M = 0.6921, n = 0, ..., 7 (E = B^T / (i omega^2), 2M = 1)
OSH = [0.135, 0.546, 1.26, 2.21, 3.13, 3.31, 2.69, 1.98]

SEED = {(-2, 2, 0): 0.3737 - 0.0890j, (-2, 2, 1): 0.3467 - 0.2739j, (-2, 2, 2): 0.3011 - 0.4783j, (-2, 2, 3): 0.2515 - 0.7051j,
        (-2, 2, 4): 0.2075 - 0.9468j, (-2, 2, 5): 0.1693 - 1.1956j, (-2, 2, 6): 0.1333 - 1.4479j, (-2, 2, 7): 0.0928 - 1.7038j,
        (-2, 3, 0): 0.5994 - 0.0927j, (-2, 4, 0): 0.8092 - 0.0942j, (-1, 1, 0): 0.2483 - 0.0925j,
        (0, 0, 0): 0.1105 - 0.1049j, (0, 2, 0): 0.4836 - 0.0968j, (0, 2, 1): 0.4639 - 0.2956j, (0, 2, 2): 0.4305 - 0.5086j,
        (0, 2, 3): 0.3939 - 0.7381j, (0, 4, 0): 0.8674 - 0.0964j, (0, 4, 1): 0.8558 - 0.2909j, (0, 6, 0): 1.2519 - 0.0963j}

_TR = {}


def pair(s, l, mz, n, a):
    """Quasinormal pair (omega, A) followed from a = 0."""
    key = (s, l, mz, n)
    if a == 0:
        w, A = kq.leaver_qnm(s, l, mz, 0.0, SEED[(s, l, n)], n=n)
        return w, A
    if key not in _TR:
        _TR[key] = {}
    if a not in _TR[key]:
        tg = sorted(set([a] + list(_TR[key].keys())))
        tr = kq.leaver_track(s, l, mz, n, SEED[(s, l, n)], a_end=max(tg), targets=tg)
        for (aa, w, A) in tr:
            for t_ in tg:
                if abs(aa - t_) < 1e-12:
                    _TR[key][t_] = (w, A)
    return _TR[key][a]


TAB_ROWS = [(2, 2, 0), (2, 2, 1), (2, 2, 2), (2, 1, 0), (2, 0, 0), (2, -2, 0), (3, 3, 0), (3, 2, 0), (4, 4, 0)]
TAB_A = [0.0, 0.5, 0.7, 0.9, 0.99]
EXP = dict(a=0.9, mz=2, xc=10.0, wd=6.0, xobs=40.0, T=250.0)
EXP_MODES = [(2, 0), (2, 1), (2, 2), (2, 3), (4, 0), (4, 1), (6, 0)]


def build_jobs():
    jobs = []

    def add(key, s, l, mz, n, a, **opts):
        w, A = pair(s, l, mz, n, a)
        jobs.append((key, s, l, mz, a, w, A, opts))
    # C: norm checks
    for (s, l, mz, n, a, o) in ((-2, 2, 2, 0, 0.7, dict(loop=1, direct=1, theta2=1)), (-2, 2, 2, 1, 0.7, dict(loop=1)), (-2, 2, 2, 3, 0.7, dict(loop=1)),
                                (-2, 2, -2, 0, 0.7, {}), (-2, 3, 2, 0, 0.5, {}), (-1, 1, 1, 0, 0.6, {}), (0, 2, 2, 0, 0.9, dict(loop=1, theta2=1)),
                                (0, 0, 0, 0, 0.5, {}), (0, 2, 2, 1, 0.9, {}), (-2, 2, 2, 0, 0.0, dict(direct=1))):
        add(('norm', s, l, mz, n, a), s, l, mz, n, a, norm=1, N=8, **o)
    # mirror modes (computed directly at -conj(omega) for the opposite azimuthal number)
    for (s, l, mz, n, a) in ((-2, 2, 2, 0, 0.7), (0, 2, -2, 1, 0.9)):
        w, A = pair(s, l, mz, n, a)
        jobs.append((('mirror', s, l, mz, n, a), s, l, -mz, a, -np.conj(complex(w)), np.conj(complex(A)), dict(norm=1, N=8)))
    # D: published values
    for jv in BC_SN:
        for mz in (-2, -1, 0, 1, 2):
            add(('g', 2, mz, 0, jv), -2, 2, mz, 0, jv)
    for (jv, n) in BC_S0:
        for mz in (-2, -1, 0, 1, 2):
            add(('s', 2, mz, n, jv), 0, 2, mz, n, jv)
    add(('s', 2, 0, 1, 0.0), 0, 2, 0, 1, 0.0)
    for n in range(8):
        add(('g', 2, 2, n, 0.6921), -2, 2, 2, n, 0.6921, rho=0.01)
    for n in range(3, 8):
        add(('g', 2, 2, n, 0.7), -2, 2, 2, n, 0.7, rho=0.01)
    for n in range(3, 6):
        add(('g', 2, 2, n, 0.0), -2, 2, 2, n, 0.0, rho=0.01)
    # table
    for (l, mz, n) in TAB_ROWS:
        for a in TAB_A:
            if a == 0.0 and (l, 2 if l == 2 else l, n) != (l, mz, n) and l == 2:
                continue                              # for a = 0 the factors do not depend on m
            add(('g', l, mz, n, a), -2, l, mz, n, a)
    # near-extremal modes (zero-damped modes l = m = 2)
    Aex = ne.A_extremal(-2, 2, 2)
    dv = ne.delta_root(ne.delta2(-2, 2, 2))
    for n in (0, 1):
        res = ne.exact_near_extremal(-2, 2, 2, n, [1e-3, 1e-4, 1e-5, 1e-6], ne.q_matching(-2, 2, dv, n, mp.sqrt(mp.mpf('2e-3'))), Aex)
        for (eps, w, A, q) in res:
            jobs.append((('zdm', n, eps), -2, 2, 2, mp.mpf(1) - mp.mpf(eps), w, A, dict(nearext=1)))
    # E: modes of the experiment (scalar field, a = 0.9, azimuthal number 2: prograde family and mirror family)
    xg, wg = np.polynomial.legendre.leggauss(80)
    xs = EXP['xc'] + EXP['wd'] * xg
    rs = list(ks.r_of_x(xs, EXP['a'])[0]) + [float(ks.r_of_x(np.array([EXP['xobs']]), EXP['a'])[0][0])]
    for (l, n) in EXP_MODES:
        add(('exp', l, 2, n), 0, l, 2, n, EXP['a'], rs=rs, N=8)
        w, A = pair(0, l, -2, n, EXP['a'])
        jobs.append((('exp', l, -2, n), 0, l, 2, EXP['a'], -np.conj(complex(w)), np.conj(complex(A)), dict(rs=rs, N=8)))
    # remove duplicates
    seen, out = set(), []
    for jb in jobs:
        if jb[0] not in seen:
            seen.add(jb[0])
            out.append(jb)
    return out


def run_jobs(jobs):
    cache = os.environ.get('RIN5_CACHE')
    res = {}
    if cache and os.path.exists(cache):
        res = pickle.load(open(cache, 'rb'))
    todo = [jb for jb in jobs if jb[0] not in res]
    # longest jobs first (strongly damped modes)
    todo.sort(key=lambda jb: -abs(complex(jb[5]).imag) / max(abs(complex(jb[5]).real), 0.05))
    if todo:
        with mproc.get_context('fork').Pool(2) as pool:
            for i_, (key, out) in enumerate(pool.imap_unordered(work, todo)):
                res[key] = out
                if cache and (i_ % 10 == 9 or i_ == len(todo) - 1):
                    pickle.dump(res, open(cache, 'wb'))
    return res


# =====================================================================================================================
# C. derivative of the Wronskian
# =====================================================================================================================
def part_C(res):
    print("     mode (s, l, m, n, a/m)          Re beta     |dW_norm/dW_Cauchy - 1|")
    worst = 0
    for key, d in sorted(res.items(), key=lambda kv: str(kv[0])):
        if key[0] not in ('norm', 'mirror'):
            continue
        assert d['defect'] < 1e-9, (key, d['defect'])
        rel = abs(d['dWn'] / d['dW'] - 1)
        worst = max(worst, rel)
        print("     %-8s %-24s  %8.3f      %.1e" % (key[0], str(key[1:]), d['beta'].real, rel))
        assert rel < 5e-7, (key, rel)
        if 'hor_loop' in d:
            assert abs(d['hor_loop'] / d['hor_series'] - 1) < 1e-9, (key, d['hor_loop'], d['hor_series'])
        if 'hor_direct' in d:
            assert d['beta'].real > -1 and abs(d['hor_direct'] / d['hor_series'] - 1) < 1e-9
        if 'outer2' in d:
            assert abs(d['outer2'] / d['outer'] - 1) < 1e-8, (key, d['outer2'], d['outer'])
    assert res[('norm', -2, 2, 2, 3, 0.7)]['beta'].real < -1 and res[('norm', 0, 2, 2, 0, 0.9)]['beta'].real < -1
    ok("C1  dW/domega: Cauchy's formula = regularized norm integral (11 modes and one mirror image, worst relative difference %.1e)" % worst)
    ok("C2  finite part at the horizon: series = loop integral (4 modes) = ordinary integral when Re beta > -1 (2 modes)")
    ok("C3  integral along the half-line independent of its direction (2 modes)")
    for key, okey in ((('mirror', -2, 2, 2, 0, 0.7), ('norm', -2, 2, 2, 0, 0.7)), (('mirror', 0, 2, -2, 1, 0.9), ('s', 2, -2, 1, 0.9))):
        d, o = res[key], res[okey]
        assert d['mz'] == -o['mz'] and abs(d['w'] + np.conj(o['w'])) < 1e-13
        assert abs(d['B'] - np.conj(o['B'])) < 1e-7 * abs(o['B']) and abs(d['Bref'] - np.conj(o['Bref'])) < 1e-8 * abs(o['Bref']), (key, d['B'], o['B'])
    ok("C4  mirror symmetry: B(-conj(omega), -m) = conj(B(omega, m))")
    # C5: the bilinear form on pairs of modes (two-dimensional form of the norm; orthogonality)
    out = {}
    for (k1, k2) in ((('norm', -2, 2, 2, 0, 0.7), ('norm', -2, 2, 2, 1, 0.7)), (('exp', 2, 2, 0), ('exp', 4, 2, 0))):
        d1, d2 = res[k1], res[k2]
        M1 = ke.Mode(d1['s'], d1['l'], d1['mz'], d1['a'], d1['w'], d1['A'])
        M2 = ke.Mode(d2['s'], d2['l'], d2['mz'], d2['a'], d2['w'], d2['A'])
        n11, n22, n12 = ke.bilinear_modes(M1, M1), ke.bilinear_modes(M2, M2), ke.bilinear_modes(M1, M2)
        e1, e2 = abs(n11 * M1.Bref / d1['dW'] - 1), abs(n22 * M2.Bref / d2['dW'] - 1)
        o12 = abs(n12) / mp.sqrt(abs(n11 * n22))
        print("     pair %s, %s: |<<1,1>> B^ref/dW - 1| = %.1e, %.1e;  |<<1,2>>| / sqrt(|<<1,1>> <<2,2>>|) = %.1e" % (k1[1:], k2[1:], e1, e2, o12))
        assert e1 < 2e-6 and e2 < 2e-6 and o12 < 2e-6, (e1, e2, o12)
        out[(k1, k2)] = float(o12)
    ok("C5  bilinear form (two-dimensional integral): norm = dW/domega / B^ref; orthogonality of two pairs of modes within %.0e" % max(out.values()))


# =====================================================================================================================
# D. excitation factors
# =====================================================================================================================
def cfmt(z, nd=4):
    z = complex(z)
    return "$%s%.*f%s%.*f\\,\\mathrm{i}$" % ('-' if z.real < 0 else '', nd, abs(z.real), '-' if z.imag < 0 else '+', nd, abs(z.imag))


def part_D(res):
    # D1 Schwarzschild values
    g0 = res[('g', 2, 2, 0, 0.0)]
    assert abs(g0['BSN'] - BC_J0['SN']) < 6e-6 and abs(16 * g0['B'] - BC_J0['T']) < 1.2e-6
    assert abs(res[('s', 2, 0, 1, 0.0)]['B'] - BC_J0['S1']) < 6e-6
    w, A = pair(0, 2, 0, 0, 0.0)
    assert abs(g0['B'] - LSC[0.0]) < 1.2e-6
    ok("D1  a = 0: B^SN = 0.12690 + 0.02032 i (Regge-Wheeler value of Chap. 4), 16 m^4 B^T, scalar n = 1: published values")
    # D2 Berti & Cardoso: B_published = B_ours * exp(2 i omega r_-)
    worst, worst0, nv = 0, 0, 0
    for jv, row in BC_SN.items():
        for i_, mz in enumerate((-2, -1, 0, 1, 2)):
            d = res[('g', 2, mz, 0, jv)]
            ph = np.exp(2j * d['w'] * d['rm'])
            e1 = abs(d['BSN'] * ph - row[i_])
            worst, worst0, nv = max(worst, e1), max(worst0, abs(d['BSN'] - row[i_])), nv + 1
            assert e1 < 1.5e-5, (jv, mz, d['BSN'] * ph, row[i_])
            if jv in BC_T:
                e2 = abs(16 * d['B'] * ph - BC_T[jv][i_])
                nv += 1
                assert e2 < 1.5e-5 + 3e-5 * abs(BC_T[jv][i_]), (jv, mz, 16 * d['B'] * ph, BC_T[jv][i_])
    for (jv, n), row in BC_S0.items():
        for i_, mz in enumerate((-2, -1, 0, 1, 2)):
            d = res[('s', 2, mz, n, jv)]
            ph = np.exp(2j * d['w'] * d['rm'])
            e1 = abs(d['B'] * ph - row[i_])
            worst, worst0, nv = max(worst, e1), max(worst0, abs(d['B'] - row[i_])), nv + 1
            assert e1 < 1.5e-5, (jv, n, mz, d['B'] * ph, row[i_])
    assert worst0 > 0.05                             # without the factor, the values disagree
    ok("D2  Berti & Cardoso (2006): %d published values reproduced by B exp(2 i omega r_-) within %.1e (difference without the factor: up to %.2f)" % (nv, worst, worst0))
    # D3 Lo, Sabani & Cardoso
    assert abs(res[('g', 2, 2, 0, 0.7)]['B'] - LSC[0.7]) < 1.2e-6
    z = res[('zdm', 0, 1e-4)]
    assert abs(z['B'] - LSC[0.9999]) < 1.2e-6, z['B']
    ok("D3  Lo, Sabani & Cardoso (2025): B^T for a/m = 0, 0.7 and 0.9999 (l = m = 2, n = 0) reproduced within 1e-6")
    # D4 Oshita: |E| = 4 m^4 |B^T| / |m omega|^2 in the units 2M = 1; ratio to the published values
    print("     Oshita (2021), a/m = 0.6921:  n   |E| (ours)   |E| (published)   ln(ratio)/|Im(m omega)|")
    sl = []
    for n in range(8):
        d = res[('g', 2, 2, n, 0.6921)]
        assert d['errest'] < 1e-6, (n, d['errest'])
        E = 4 * abs(d['B']) / abs(d['w'])**2
        sl.append(np.log(E / OSH[n]) / abs(d['w'].imag))
        print("                                   %d   %8.4f     %6.3f            %.3f" % (n, E, OSH[n], sl[-1]))
    assert all(abs(x - 1.311) < 0.004 for x in sl[1:]) and abs(sl[0] - 1.311) < 0.06, sl
    two_delta = lambda a_: 4 * np.log(1 / np.sqrt(1 - a_ * a_))          # 2 delta/m for delta = 2 m ln[2m/(r_+ - r_-)]
    assert abs(two_delta(0.6921) - 1.304) < 5e-4 and all(abs(x / two_delta(0.6921) - 1) < 0.008 for x in sl[1:])
    assert abs(two_delta(0.7) / 2 - 0.673) < 5e-4
    ok("D4  Oshita (2021), a = 0.6921 m: published |E_22n| = ours x exp(-1.311 m |Im omega_n|), n <= 7 (one fitted constant; 2 delta = 1.304 m from delta = 2m ln[2m/(r_+ - r_-)])")
    # D5 overtones at a = 0.7 and a = 0 (SN normalization)
    print("     overtones l = m = 2:  n    |B^SN| (a = 0)    |B^SN| (a = 0.7 m)   4 m^4 |B^T|/|m omega|^2 (a = 0.7 m)")
    ab7, E7 = [], []
    for n in range(8):
        d7 = res[('g', 2, 2, n, 0.7)]
        assert d7['errest'] < 1e-6
        ab7.append(abs(d7['BSN']))
        E7.append(4 * abs(d7['B']) / abs(d7['w'])**2)
        s0 = ("%.4f" % abs(res[('g', 2, 2, n, 0.0)]['BSN'])) if n <= 5 else "  -   "
        print("                           %d      %s           %.4f              %.3f" % (n, s0, ab7[-1], E7[-1]))
    assert np.argmax(ab7) == 7 and all(ab7[n] > 20 * ab7[0] for n in (5, 6, 7)) and np.argmax(E7) == 6 and sorted(np.argsort(E7)[-3:]) == [5, 6, 7]
    # with the shift of r_* by 0.656 m found in D4, the maximum moves to n = 5
    sh = [E7[n] * np.exp(-two_delta(0.7) * abs(res[('g', 2, 2, n, 0.7)]['w'].imag)) for n in range(8)]
    assert np.argmax(sh) == 5 and list(np.argsort(sh)[-3:]) == [6, 4, 5], sh
    print("     a = 0.7 m, after the shift delta = 0.673 m: %s" % " ".join("%.3f" % x for x in sh))
    a0 = [abs(res[('g', 2, 2, n, 0.0)]['BSN']) for n in range(6)]
    assert np.argmax(a0) == 1
    ok("D5  overtones l = m = 2, a = 0.7 m: |B^SN| largest for n = 7 (n <= 7), |B^T/omega^2| for n = 6 (n = 5, then 4 and 6, after the shift of D4); a = 0: n = 1")
    # D6 table
    lines = []
    for (l, mz, n) in TAB_ROWS:
        cells = []
        for a in TAB_A:
            d = res[('g', l, 2 if (a == 0.0 and l == 2) else mz, n, a)]
            assert d['defect'] < 1e-9
            cells.append(cfmt(d['BSN']))
        lines.append("$(%d,%d,%d)$ & " % (l, mz, n) + " & ".join(cells) + " \\\\")
    open(os.path.join(GEN, 'rin_exc_table.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    d = res[('g', 2, 2, 0, 0.7)]
    print("     a = 0.7 m, (2,2,0): B^SN = %s, m^4 B^T = %s, B^ref = %s" % (d['BSN'], d['B'], d['Bref']))
    print("     a = 0.7 m, (2,-2,0): B^SN = %s;  (3,2,0): %s" % (res[('g', 2, -2, 0, 0.7)]['BSN'], res[('g', 3, 2, 0, 0.7)]['BSN']))
    ok("D6  table gen/rin_exc_table.tex (9 modes, 5 spins)")
    # D7 near-extremal: B^T / kappa
    print("     zero-damped modes l = m = 2:   n   1 - a/m    q                      m^4 |B^T| / (m kappa)   |B^SN| / (m kappa)")
    rat = {}
    for n in (0, 1):
        for eps in (1e-3, 1e-4, 1e-5, 1e-6):
            d = res[('zdm', n, eps)]
            assert d['defect'] < 1e-8
            rat[(n, eps)] = abs(d['B']) / d['kappa']
            print("                                    %d   %.0e     %-22s  %.4f                  %.4f" % (n, eps, "%.4f%+.4fi" % (d['q'].real, d['q'].imag), rat[(n, eps)], abs(d['BSN']) / d['kappa']))
    assert abs(rat[(0, 1e-5)] - rat[(0, 1e-6)]) < 0.01 and 0.7 < rat[(0, 1e-6)] < 0.8
    assert rat[(1, 1e-6)] > 3 * rat[(0, 1e-6)]
    ok("D7  near-extremal limit: B_n / kappa tends to a finite limit for n = 0 (0.76 m^-4 x m); larger values for n = 1")
    # D8 mixing coefficients of the modes (2,2,0) and (3,2,0) at a = 0.7 m
    d2, d3 = res[('g', 2, 2, 0, 0.7)], res[('g', 3, 2, 0, 0.7)]
    c = 0.7 * d2['w']
    first = -c * (-2) / 3 * np.sqrt((9 - 4) * (9 - 4) / (5 * 7)) / 3
    print("     mixing, a = 0.7 m: (2,2,0): b_3 = %s (first order: %s), b_4 = %s;  (3,2,0): b_2 = %s" % (d2['b'][1], first, d2['b'][2], d3['b'][0]))
    assert abs(d2['b'][1] - first) < 0.1 * abs(first)
    ok("D8  spherical-spheroidal mixing coefficients at a = 0.7 m")
    return dict(E7=E7, ab7=ab7)


# =====================================================================================================================
# E. numerical experiment
# =====================================================================================================================
def part_E(res):
    a, mz, xc, wd, xobs, T = EXP['a'], EXP['mz'], EXP['xc'], EXP['wd'], EXP['xobs'], EXP['T']
    nl = 6
    runs = {}
    for (h, nl_) in ((0.1, 6), (0.1, 5), (0.05, 6)):
        S = ks.ScalarBL(a, mz, nl=nl_, h=h)
        u0 = np.zeros((len(S.x), nl_))
        p0 = np.zeros((len(S.x), nl_))
        p0[:, 0] = ks.bump(S.x, xc, wd)
        ts, rec = S.evolve(u0, p0, T, x_obs=(xobs,), every=int(round(0.5 / (0.5 * h))))
        runs[(h, nl_)] = rec[:, 0, :]
        ok("E0  evolution h = %g m, %d harmonics (%d grid points)" % (h, nl_, len(S.x)))
    u = runs[(0.05, 6)]
    sel = (ts >= 40) & (ts <= 240)
    cv = np.max(abs(runs[(0.1, 6)][sel, :2] - u[sel, :2]) / abs(u[sel, :2]))
    ca = np.max(abs(runs[(0.1, 5)][sel, :2] - runs[(0.1, 6)][sel, :2]) / abs(u[sel, :2]))
    assert cv < 3e-5 and ca < 1e-7, (cv, ca)
    ok("E1  convergence: h = 0.1 against 0.05 (relative difference %.0e, order 6: error of the finer run ~ %.0e); 5 against 6 harmonics (%.0e)" % (cv, cv / 63, ca))

    # prediction from the Green function
    xg, wg = np.polynomial.legendre.leggauss(80)
    xs, ws = xc + wd * xg, wd * wg
    rs, Ds = ks.r_of_x(xs, a)
    robs = ks.r_of_x(np.array([xobs]), a)[0][0]
    vp_obs = np.sqrt(robs**2 + a * a)
    C = S.C
    modes = {}
    for (l, n) in EXP_MODES:
        for sg in (2, -2):
            d = res[('exp', l, sg, n)]
            assert d['defect'] < 1e-8
            b = d['b'][0:2 * nl:2]                    # components on l = 2, 4, ..., 12
            g = a * a * Ds / (rs**2 + a * a)**2
            Mb = b[0] - g * (b[0] - (C @ b)[0])       # (b^T M(x))_{l=2}
            Cn = d['B'] * np.sum(ws * np.sqrt(rs**2 + a * a) * d['Rgrid'][:-1] * ks.bump(xs, xc, wd) * Mb)
            modes[(l, sg, n)] = dict(w=d['w'], B=d['B'], C=Cn, b=b, Robs=d['Rgrid'][-1])

    def pred(keys, il):
        out = np.zeros(len(ts), dtype=complex)
        for k in keys:
            d = modes[k]
            out += vp_obs * d['C'] * d['b'][il] * d['Robs'] * np.exp(-1j * d['w'] * ts)
        return out
    allk = list(modes.keys())
    # E2: l = 4 channel
    p4 = pred(allk, 1)
    s4 = (ts >= 100) & (ts <= 240)
    e4 = np.max(abs(u[s4, 1] - p4[s4]) / abs(u[s4, 1]))
    p4_2 = pred([k for k in allk if k[0] == 2], 1)
    p4_4 = pred([k for k in allk if k[0] == 4], 1)
    e4_2 = np.min(abs(u[s4, 1] - p4_2[s4]) / abs(u[s4, 1]))
    assert e4 < 2e-4 and e4_2 > 0.02, (e4, e4_2)
    rel4 = abs(u[s4, 1] - p4[s4]) / abs(u[s4, 1])
    med2, med4 = np.median(abs(u[s4, 1] - p4_2[s4]) / abs(u[s4, 1])), np.median(abs(u[s4, 1] - p4_4[s4]) / abs(u[s4, 1]))
    dec = np.log10(abs(u[np.argmin(abs(ts - 100)), 1]) / abs(u[np.argmin(abs(ts - 240)), 1]))
    print("     l = 4: relative error of the sum of the 14 modes on [100, 240]: median %.2e, maximum %.2e (at t = %.1f m); modes l = 2 alone: median %.2f; modes l = 4 alone: median %.2f; decrease of the signal: %.2f decades"
          % (np.median(rel4), e4, ts[s4][np.argmax(rel4)], med2, med4, dec))
    assert np.median(rel4) < 4e-5 and 0.15 < med2 < 0.6 and 0.6 < med4 < 1.5 and dec > 4
    ok("E2  l = 4 projection, 100 <= t/m <= 240: sum of the quasinormal modes = numerical solution within %.1e (relative; median %.0e)" % (e4, np.median(rel4)))
    # E3: l = 2 channel: the remainder is a power-law tail
    p2 = pred(allk, 0)
    r2 = u[:, 0] - p2
    i1, i2 = np.argmin(abs(ts - 200)), np.argmin(abs(ts - 240))
    slope = np.log(abs(r2[i2]) / abs(r2[i1])) / np.log(ts[i2] / ts[i1])
    assert -7.5 < slope < -7.0 and abs(r2[i2].imag) < 0.02 * abs(r2[i2].real), slope
    i70 = np.argmin(abs(ts - 66))
    e2 = abs(r2[i70]) / abs(u[i70, 0])
    print("     l = 2: relative remainder |chi_2 - sum| / |chi_2| at t/m = 58, 60, 62, 66, 70, 80, 100, 150, 200, 240, for the modes n <= N of the two families (and all the 14 modes):")
    for N_ in (0, 1, 2, 3):
        pN = pred([(2, 2, n) for n in range(N_ + 1)] + [(2, -2, n) for n in range(N_ + 1)], 0)
        print("       N = %d: %s" % (N_, " ".join("%.1e" % (abs(u[np.argmin(abs(ts - tt)), 0] - pN[np.argmin(abs(ts - tt))]) / abs(u[np.argmin(abs(ts - tt)), 0])) for tt in (58, 60, 62, 66, 70, 80, 100, 150, 200, 240))))
    print("       all:   %s" % " ".join("%.1e" % (abs(r2[np.argmin(abs(ts - tt))]) / abs(u[np.argmin(abs(ts - tt)), 0])) for tt in (58, 60, 62, 66, 70, 80, 100, 150, 200, 240)))
    print("       |chi_2| at t/m = 56, 66, 100, 200, 250: %s;  |remainder| at t = 240 m times 240^7: %.3e" % (" ".join("%.3e" % abs(u[np.argmin(abs(ts - tt)), 0]) for tt in (56, 66, 100, 200, 250)), abs(r2[i2]) * 240.0**7))
    assert e2 < 1e-2
    ok("E3  l = 2 projection: remainder = tail, local exponent %.2f on [200, 240]; relative remainder at t = 66 m: %.0e" % (slope, e2))
    # E4: fits with free amplitudes
    tref = xobs + xc + wd                             # = 56 m: latest arrival of the initial pulse scattered at x ~ 0

    def amp(k, il=0):
        d = modes[k]
        return vp_obs * d['C'] * d['b'][il] * d['Robs'] * np.exp(-1j * d['w'] * tref)

    def fit(K, t0, t1=130.0):
        keys = [(2, 2, n) for n in range(K)] + [(2, -2, n) for n in range(K)]
        sl = (ts >= t0) & (ts <= t1)
        cols = [np.exp(-1j * modes[k]['w'] * (ts[sl] - tref)) for k in keys] + [(ts[sl] / 100.0)**(-7.0) + 0j]
        Am = np.array(cols).T
        sol = np.linalg.lstsq(Am, u[sl, 0], rcond=None)[0]
        mis = np.linalg.norm(Am @ sol - u[sl, 0]) / np.linalg.norm(u[sl, 0])
        return keys, sol, mis
    lines = []
    for K in (2, 4):
        for t0 in (58, 62, 66, 70):
            keys, sol, mis = fit(K, t0)
            err = {k: abs(sol[i_] / amp(k) - 1) for i_, k in enumerate(keys)}
            cells = []
            for k in ((2, 2, 0), (2, 2, 1), (2, 2, 2), (2, 2, 3), (2, -2, 0), (2, -2, 1)):
                cells.append(sci(err[k]) if k in err else "--")
            lines.append("$%d$ & $%d$ & %s & %s \\\\" % (K, t0, sci(mis), " & ".join(cells)))
            if K == 4 and t0 == 62:
                assert err[(2, 2, 0)] < 2e-3 and err[(2, -2, 0)] < 2e-3 and err[(2, 2, 1)] < 0.05 and mis < 5e-4
                assert err[(2, 2, 3)] > 0.2 and err[(2, -2, 1)] > 0.05
        lines.append("\\hline")
    open(os.path.join(GEN, 'rin_fit_table.tex'), 'w').write("\n".join(lines[:-1]) + "\n\\hline%\n")
    ok("E4  fits with free amplitudes: fundamental modes recovered within 2e-3, overtones n >= 2 not recovered; table gen/rin_fit_table.tex")
    # E5: table of the modes
    lines = []
    for k in ((2, 2, 0), (2, 2, 1), (2, 2, 2), (2, 2, 3), (2, -2, 0), (2, -2, 1), (2, -2, 2), (2, -2, 3), (4, 2, 0), (4, -2, 0), (6, 2, 0), (6, -2, 0)):
        d = modes[k]
        lab = "$(%d,2,%d)$" % (k[0], k[2]) if k[1] > 0 else "$(%d,-2,%d)'$" % (k[0], k[2])
        lines.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (lab, cfmt(d['w']), cfmt(d['B']), sci(abs(d['b'][0]) if k[0] != 2 else abs(d['b'][0] - 1)),
                                                               sci(abs(d['b'][1]) if k[0] != 4 else abs(d['b'][1] - 1)), sci(abs(amp(k, 0))), sci(abs(amp(k, 1)))))
        if k == (2, -2, 3):
            lines.append("\\hline")
    open(os.path.join(GEN, 'rin_exp_table.tex'), 'w').write("\n".join(lines) + "\n\\hline%\n")
    print("     amplitudes at t = %g m (l = 2): prograde n = 0..3: %s; mirror: %s" % (tref, ["%.4f" % abs(amp((2, 2, n))) for n in range(4)], ["%.4f" % abs(amp((2, -2, n))) for n in range(4)]))
    print("     |C_n| prograde: %s, mirror: %s" % (["%.3g" % abs(modes[(2, 2, n)]['C']) for n in range(4)], ["%.3g" % abs(modes[(2, -2, n)]['C']) for n in range(4)]))
    d0, dm = modes[(2, 2, 0)], modes[(2, -2, 0)]
    tcross = tref + np.log(abs(amp((2, -2, 0))) / abs(amp((2, 2, 0)))) / (abs(dm['w'].imag) - abs(d0['w'].imag))
    print("     ratio mirror/prograde fundamental at t = 56 m: %.3f; equal amplitudes at t = %.1f m" % (abs(amp((2, -2, 0))) / abs(amp((2, 2, 0))), tcross))
    print("     l = 4 channel at t = 56 m: (2,2,0): %.3e, (4,2,0): %.3e, (2,-2,0)': %.3e, (4,-2,0)': %.3e" % tuple(abs(amp(k, 1)) for k in ((2, 2, 0), (4, 2, 0), (2, -2, 0), (4, -2, 0))))
    ok("E5  table gen/rin_exp_table.tex")
    # E6: figures (log10 of the moduli against t)
    step = 2                                          # one point every m

    def curve(y, color, style='', t1=40.0, t2=250.0, lo=-99.0):
        pts = ["(%.1f,%.3f)" % (ts[i_], max(np.log10(abs(y[i_])), lo)) for i_ in range(0, len(ts), step) if t1 <= ts[i_] <= t2 and abs(y[i_]) > 0]
        return "\\draw[%s%s] %s;\n" % (color, (', ' + style) if style else '', " -- ".join(pts))
    with open(os.path.join(GEN, 'rin_exp_figA.tex'), 'w') as fo:
        fo.write(curve(u[:, 0], 'black', 'thick'))
        fo.write(curve(pred([(2, 2, 0), (2, -2, 0)], 0), 'blue', 'dashed', t1=50.0))
        fo.write(curve(r2, 'red', '', t1=60.0))
        i_ = np.argmin(abs(ts - 240))
        c7 = abs(r2[i_]) * 240.0**7
        fo.write("\\draw[dotted] (100,%.3f) -- (250,%.3f);\n" % (np.log10(c7 / 100.0**7), np.log10(c7 / 250.0**7)))
    with open(os.path.join(GEN, 'rin_exp_figB.tex'), 'w') as fo:
        fo.write(curve(u[:, 1], 'black', 'thick'))
        fo.write(curve(p4_2, 'blue', 'dashed', t1=60.0))
        fo.write(curve(p4_4, 'green!50!black', 'dashed', t1=60.0))
        fo.write(curve(u[:, 1] - p4, 'red', '', t1=60.0, lo=-11.9))
    ok("E6  figure files gen/rin_exp_figA.tex, gen/rin_exp_figB.tex")


def sci(x):
    e = int(np.floor(np.log10(x)))
    mnt = x / 10.0**e
    if round(mnt, 1) >= 10:
        mnt, e = mnt / 10, e + 1
    return "$%.1f\\times 10^{%d}$" % (mnt, e)


if __name__ == '__main__':
    part_A()
    part_B()
    jobs = build_jobs()
    ok("     quasinormal pairs of the %d modes (Leaver's method, continuation in a)" % len(jobs))
    res = run_jobs(jobs)
    ok("     mode computations (R^in, R^up, Wronskian on a circle of the omega-plane)")
    part_C(res)
    part_D(res)
    part_E(res)
    print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
