#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Nonlinear effects": second-order perturbations in the model of a real scalar field with a
cubic self-interaction on the Kerr spacetime,  Box Phi = Phi^2  (module used by rin_check6.py).

With  Phi = eps Phi_1 + eps^2 Phi_2 + O(eps^3):   Box Phi_1 = 0,   Box Phi_2 = Phi_1^2,  i.e.  T_0 Phi_2 = - rho^2 Phi_1^2,
T_0 = - rho^2 Box being the Teukolsky operator of spin weight 0 and rho^2 = r^2 + a^2 cos^2(theta).
If Phi_1 = psi_1 e^{i m1 phi} + c.c., the component of Phi_2 of azimuthal number 2 m1 is psi_2 e^{2 i m1 phi} with
T_0 (psi_2 e^{2 i m1 phi}) = - rho^2 psi_1^2 e^{2 i m1 phi}.

Time domain (notations of kerr_scalar_bl.py; chi = column of the components of varpi psi on the functions S^0_l):
    M chi2_tt + d chi2_t = chi2_xx - V chi2 + src ,
    src_L = - (Delta / varpi^5) sum_{l1, l2} chi1_{l1} chi1_{l2} [ r^2 G0_{L l1 l2} + a^2 G2_{L l1 l2} ] ,
    G0_{L l1 l2} = int S^0_L(2 m1) S^0_{l1}(m1) S^0_{l2}(m1) dx ,   G2: the same with the weight x^2 .

Frequency domain: for two quasinormal modes a, b of the first-order field (mode functions R^up_a S_a, R^up_b S_b,
frequencies w_a, w_b), the forced solution at the frequency Omega = w_a + w_b is  e^{-i Omega t} Z(r, theta),
    Z = sum_j S_j(theta; a Omega) Z_j(r) ,    (calR + calS)_Omega Z = rho^2 R^up_a R^up_b S_a S_b ,
    Z_j(r) = [ R^up_Omega(r) f.p. int_{r_+}^{r} R^in_Omega sigma_j dr' + R^in_Omega(r) int_r^{infinity e^{i theta}} R^up_Omega sigma_j dr' ] / W_j(Omega) ,
    sigma_j = ( r^2 g0_j + a^2 g2_j ) R^up_a R^up_b ,   g0_j = int S_j S_a S_b dx ,   g2_j = int x^2 S_j S_a S_b dx .
"""
import numpy as np
import mpmath as mp
from scipy.special import roots_legendre
import kerr_qnm as kq
import kerr_excitation as ke
import kerr_scalar_bl as ks

j = mp.mpc(0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# angular couplings
def basis_values(mz, ls, x, nb=40):
    """Values S^0_l(x) (spin weight 0, azimuthal number mz) for l in ls; array [len(ls), len(x)]."""
    lmin = abs(mz)
    out = []
    for l in ls:
        b = np.zeros(nb, dtype=complex)
        b[l - lmin] = 1.0
        ke.angular_vector(0, mz, 0.0, 0.0, nb)          # initializes the tables
        out.append(ke.angular_values(0, mz, b, x).real)
    return np.array(out)


def coupling_tensors(m1, ls1, ls2, nq=240):
    """G0[L, l1, l2] and G2[L, l1, l2] for the product of two harmonics of azimuthal number m1 projected on 2 m1."""
    xg, wg = roots_legendre(nq)
    S1 = basis_values(m1, ls1, xg)
    S2 = basis_values(2 * m1, ls2, xg)
    G0 = np.einsum('Lq,iq,jq,q->Lij', S2, S1, S1, wg)
    G2 = np.einsum('Lq,iq,jq,q->Lij', S2, S1, S1, wg * xg**2)
    return G0, G2


# ---------------------------------------------------------------------------------------------------------------------
# time domain
def evolve2(S1, S2, G0, G2, p0, T, x_obs=(40.0,), cfl=0.5, every=20, lam=1.0):
    """Joint RK4 evolution of the first-order field (system S1, data chi1 = 0, d chi1/dt = p0) and of the second-order
    field of azimuthal number 2 m1 (system S2, zero data, source quadratic in chi1). Returns ts, rec1, rec2."""
    assert np.allclose(S1.x, S2.x)
    a, r, D = S1.a, S1.r, S1.Delta
    w2 = r * r + a * a
    f0 = (-lam * D * r * r / w2**2.5)[:, None]
    f2 = (-lam * D * a * a / w2**2.5)[:, None]
    n1 = len(S1.ls)
    iu = np.triu_indices(n1)
    mult = np.where(iu[0] == iu[1], 1.0, 2.0)
    G0p = (G0[:, iu[0], iu[1]] * mult).T                  # [pairs, L]
    G2p = (G2[:, iu[0], iu[1]] * mult).T

    def src(u1):
        prod = u1[:, iu[0]] * u1[:, iu[1]]              # [x, pairs]
        return f0 * (prod @ G0p) + f2 * (prod @ G2p)

    def rhs(u1, p1, u2, p2):
        du1, dp1 = S1.rhs(u1, p1)
        f = S2.uxx(u2) - S2.V * u2 - S2.d * p2 + src(u1)
        return du1, dp1, p2, ((f @ S2.Q) * S2.Minv_diag) @ S2.Q.T
    dt = cfl * S1.h
    nsteps = int(round(T / dt))
    u1 = np.zeros((len(S1.x), n1), dtype=complex)
    p1 = p0.astype(complex).copy()
    u2 = np.zeros((len(S2.x), len(S2.ls)), dtype=complex)
    p2 = np.zeros_like(u2)
    iobs = [int(round((xo - S1.x[0]) / S1.h)) for xo in x_obs]
    ts, rec1, rec2 = [0.0], [u1[iobs].copy()], [u2[iobs].copy()]
    y = (u1, p1, u2, p2)
    for n in range(nsteps):
        k1 = rhs(*y)
        k2 = rhs(*[yy + dt / 2 * kk for yy, kk in zip(y, k1)])
        k3 = rhs(*[yy + dt / 2 * kk for yy, kk in zip(y, k2)])
        k4 = rhs(*[yy + dt * kk for yy, kk in zip(y, k3)])
        y = tuple(yy + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4) for yy, a1, a2, a3, a4 in zip(y, k1, k2, k3, k4))
        if (n + 1) % every == 0:
            ts.append((n + 1) * dt)
            rec1.append(y[0][iobs].copy())
            rec2.append(y[2][iobs].copy())
    return np.array(ts), np.array(rec1), np.array(rec2)


# ---------------------------------------------------------------------------------------------------------------------
# frequency domain: forced solution at Omega = w_a + w_b
def _nin(eq):
    s = eq.s
    return eq.eps**(-s) * (2 * eq.m)**(j * eq.q) * mp.exp(-j * eq.k * (eq.rp - 2 * eq.m * eq.rm / eq.eps * mp.log(eq.eps / (2 * eq.m))))


def forced_solution(Ma, Mb, r_obs, ljs=(4, 6, 8), theta=None, nq=240, verbose=False):
    """Forced solution of (calR + calS)_Omega Z = rho^2 R^up_a R^up_b S_a S_b for two quasinormal modes Ma, Mb
    (kerr_excitation.Mode, s = 0, same azimuthal number m1), at the real radii r_obs (a number or an increasing list).
    Returns a dict: Omega, r (list), parts = list over j of dicts with l, A, b [coefficients of S_j on the S^0_L of
    azimuthal number 2 m1], g0, g2, W, theta, Z [list of the values Z_j(r_obs)]."""
    assert Ma.s == 0 and Mb.s == 0 and Ma.mz == Mb.mz and Ma.a == Mb.a
    a, m, m1 = Ma.a, Ma.m, Ma.mz
    mz = 2 * m1
    Om = Ma.w + Mb.w
    c = complex(a * Om)
    xg, wg = roots_legendre(nq)
    Sa = ke.angular_values(0, m1, Ma.b, xg)
    Sb = ke.angular_values(0, m1, Mb.b, xg)
    robs = [mp.mpf(x) for x in (r_obs if isinstance(r_obs, (list, tuple, np.ndarray)) else [r_obs])]
    out = dict(Omega=complex(Om), r=[float(x) for x in robs], parts=[])
    eqa, eqb = Ma.eq, Mb.eq
    for lj in ljs:
        A = kq.angular_eig(0, lj, mz, a * Om)
        bj, _ = ke.angular_vector(0, mz, c, complex(A))
        Sj = ke.angular_values(0, mz, bj, xg)
        g0 = mp.mpc(complex(np.sum(wg * Sj * Sa * Sb)))
        g2 = mp.mpc(complex(np.sum(wg * xg**2 * Sj * Sa * Sb)))
        lam = A - 2 * a * mz * Om + a**2 * Om**2
        eq = kq.RadialC(0, m, a, Om, mz, lam)
        coef = lambda r: r**2 * g0 + a**2 * g2
        # --- finite part of the integral of R^in_Omega sigma_j from r_+ to r_+ + rho (Frobenius series)
        rho, N = eq.eps / 4, 64
        fO, fa, fb = ke.frob_coeffs(eq, -j * eq.q), ke.frob_coeffs(eqa, -j * eqa.q), ke.frob_coeffs(eqb, -j * eqb.q)
        pref = _nin(eq) * _nin(eqa) * _nin(eqb) / (Ma.Bref * Mb.Bref)
        beta = -j * (eq.q + eqa.q + eqb.q)
        F = lambda z: coef(eq.rp + z) * pref * mp.polyval(fO[::-1], z) * mp.polyval(fa[::-1], z) * mp.polyval(fb[::-1], z)
        vals = [F(rho * mp.exp(2 * mp.pi * j * k_ / N)) for k_ in range(N)]
        I1 = mp.mpc(0)
        for n in range(N // 2):
            I1 += sum(v * mp.exp(-2 * mp.pi * j * k_ * n / N) for k_, v in enumerate(vals)) / N / (beta + n + 1)
        I1 *= rho**(beta + 1)
        # --- outwards along the real axis: R^in_Omega, R^up_a, R^up_b and the cumulative integral, up to each r_obs
        r0 = eq.rp + rho
        RO, dRO = eq.in_at(r0)
        Ra, dRa = eqa.in_at(r0)
        Rb, dRb = eqb.in_at(r0)
        rr = r0
        I1s, ins, ups, segs = [], [], [], []
        for ro in robs:
            xs, wts = ke.gauss_panels(rr, ro, max(4, int(mp.ceil((ro - rr) * max(abs(Om), 1) / 1.5))))
            seg = []
            for x, wt in zip(xs, wts):
                RO, dRO = eq.path(rr, RO, dRO, x)
                Ra, dRa = eqa.path(rr, Ra, dRa, x)
                Rb, dRb = eqb.path(rr, Rb, dRb, x)
                rr = x
                sg = coef(x) * Ra * Rb / (Ma.Bref * Mb.Bref)
                I1 += wt * RO * sg
                seg.append((x, wt, sg))
            RO, dRO = eq.path(rr, RO, dRO, ro)
            Ra, dRa = eqa.path(rr, Ra, dRa, ro)
            Rb, dRb = eqb.path(rr, Rb, dRb, ro)
            rr = ro
            I1s.append(I1)
            ins.append((RO, dRO))
            segs.append(seg)
        rmax = robs[-1]
        Ua, dUa = Ra / Ma.Bref, dRa / Ma.Bref                # R^up_a, R^up_b at the largest radius
        Ub, dUb = Rb / Mb.Bref, dRb / Mb.Bref
        # --- from the largest radius to infinity along a half-line on which R^up_Omega is recessive
        if theta is None:
            lo, hi = eq.admissible()
            th = (lo + hi) / 2
        else:
            th = theta
        e = mp.exp(j * th)
        dec = mp.im(Om * e)
        assert dec > 0
        far = max(mp.mpf(80), 45 / dec)
        xs, wts = ke.gauss_panels(mp.mpf(0), far, int(mp.ceil(far * max(abs(Om), 1) / 2)))
        pts = [rmax + sg * e for sg in xs]
        rfar = rmax + far * e
        vO = []
        R_, dR_ = eq.infinity_series(+1, rfar)
        rr = rfar
        for x in pts[::-1]:
            R_, dR_ = eq.path(rr, R_, dR_, x)
            rr = x
            vO.append(R_)
        vO = vO[::-1]
        R_, dR_ = eq.path(rr, R_, dR_, rmax)

        def along(eqm, U0, dU0, w):
            """R^up of a first-order mode along the half-line: inwards from the asymptotic series if it is recessive there,
            outwards from the real axis otherwise (stable direction in both cases)."""
            vv = []
            if mp.im(w * e) > 0:
                Rm, dRm = eqm.infinity_series(+1, rfar)
                rr = rfar
                for x in pts[::-1]:
                    Rm, dRm = eqm.path(rr, Rm, dRm, x)
                    rr = x
                    vv.append(Rm)
                return vv[::-1]
            Rm, dRm = U0, dU0
            rr = rmax
            for x in pts:
                Rm, dRm = eqm.path(rr, Rm, dRm, x)
                rr = x
                vv.append(Rm)
            return vv
        va, vb = along(eqa, Ua, dUa, Ma.w), along(eqb, Ub, dUb, Mb.w)
        I2 = mp.mpc(0)
        for x, wt, a1, a2, a3 in zip(pts, wts, vO, va, vb):
            I2 += wt * e * coef(x) * a1 * a2 * a3
        # --- inwards along the real axis: R^up_Omega and the integral from each r_obs to infinity
        Zs = [None] * len(robs)
        rr = rmax
        W = None
        for i_ in range(len(robs) - 1, -1, -1):
            ro = robs[i_]
            R_, dR_ = eq.path(rr, R_, dR_, ro)
            rr = ro
            RO, dRO = ins[i_]
            Wi = eq.Delta(ro) * (RO * dR_ - R_ * dRO)
            W = Wi if W is None else W
            assert abs(Wi / W - 1) < 1e-8, (Wi, W)
            Zs[i_] = complex((R_ * I1s[i_] + RO * I2) / W)
            for x, wt, sg in segs[i_][::-1]:
                R_, dR_ = eq.path(rr, R_, dR_, x)
                rr = x
                I2 += wt * R_ * sg
        if verbose:
            print("   l_j = %d: A = %s, g0 = %s, g2 = %s, W = %s, Z = %s" % (lj, complex(A), complex(g0), complex(g2), complex(W), Zs))
        out['parts'].append(dict(l=lj, A=complex(A), b=bj, Z=Zs, g0=complex(g0), g2=complex(g2), W=complex(W), theta=float(th)))
    return out


def forced_solution_on_ray(Ma, Mb, lj, r1, theta=None, length=300.0, hpan=2.0, nq=240):
    """The function Z_j of forced_solution on the ray r = r1 + sigma e^{i theta}, 0 < sigma <= length (theta admissible for
    Omega = w_a + w_b; default: middle of the admissible interval). On such a ray R^up_Omega and the source decay, R^in_Omega
    grows, and no cancellation occurs: this is where the behaviour of Z_j at infinity can be computed accurately.
    Returns dict(Omega, g0, theta, pts [complex], Z [complex], W)."""
    a, m, m1 = Ma.a, Ma.m, Ma.mz
    mz = 2 * m1
    Om = Ma.w + Mb.w
    c = complex(a * Om)
    xg, wg = roots_legendre(nq)
    Sa = ke.angular_values(0, m1, Ma.b, xg)
    Sb = ke.angular_values(0, m1, Mb.b, xg)
    A = kq.angular_eig(0, lj, mz, a * Om)
    bj, _ = ke.angular_vector(0, mz, c, complex(A))
    Sj = ke.angular_values(0, mz, bj, xg)
    g0 = mp.mpc(complex(np.sum(wg * Sj * Sa * Sb)))
    g2 = mp.mpc(complex(np.sum(wg * xg**2 * Sj * Sa * Sb)))
    lam = A - 2 * a * mz * Om + a**2 * Om**2
    eq = kq.RadialC(0, m, a, Om, mz, lam)
    eqa, eqb = Ma.eq, Mb.eq
    coef = lambda r: r**2 * g0 + a**2 * g2
    r1 = mp.mpf(r1)
    # finite part at the horizon and real axis up to r1 (as in forced_solution)
    rho, N = eq.eps / 4, 64
    fO, fa, fb = ke.frob_coeffs(eq, -j * eq.q), ke.frob_coeffs(eqa, -j * eqa.q), ke.frob_coeffs(eqb, -j * eqb.q)
    pref = _nin(eq) * _nin(eqa) * _nin(eqb) / (Ma.Bref * Mb.Bref)
    beta = -j * (eq.q + eqa.q + eqb.q)
    F = lambda z: coef(eq.rp + z) * pref * mp.polyval(fO[::-1], z) * mp.polyval(fa[::-1], z) * mp.polyval(fb[::-1], z)
    vals = [F(rho * mp.exp(2 * mp.pi * j * k_ / N)) for k_ in range(N)]
    I1 = mp.mpc(0)
    for n in range(N // 2):
        I1 += sum(v * mp.exp(-2 * mp.pi * j * k_ * n / N) for k_, v in enumerate(vals)) / N / (beta + n + 1)
    I1 *= rho**(beta + 1)
    r0 = eq.rp + rho
    RO, dRO = eq.in_at(r0)
    Ra, dRa = eqa.in_at(r0)
    Rb, dRb = eqb.in_at(r0)
    rr = r0
    xs, wts = ke.gauss_panels(rr, r1, max(4, int(mp.ceil((r1 - rr) * max(abs(Om), 1) / 1.5))))
    for x, wt in zip(xs, wts):
        RO, dRO = eq.path(rr, RO, dRO, x)
        Ra, dRa = eqa.path(rr, Ra, dRa, x)
        Rb, dRb = eqb.path(rr, Rb, dRb, x)
        rr = x
        I1 += wt * RO * coef(x) * Ra * Rb / (Ma.Bref * Mb.Bref)
    RO, dRO = eq.path(rr, RO, dRO, r1)
    Ra, dRa = eqa.path(rr, Ra, dRa, r1)
    Rb, dRb = eqb.path(rr, Rb, dRb, r1)
    Ua, dUa, Ub, dUb = Ra / Ma.Bref, dRa / Ma.Bref, Rb / Mb.Bref, dRb / Mb.Bref
    if theta is None:
        lo, hi = eq.admissible()
        theta = (lo + hi) / 2
    e = mp.exp(j * theta)
    assert mp.im(Om * e) > 0
    npan = int(round(length / hpan))
    xg10, wg10 = np.polynomial.legendre.leggauss(10)
    nodes = [[r1 + e * hpan * (p + (mp.mpf(float(xx)) + 1) / 2) for xx in xg10] for p in range(npan)]
    wts10 = [hpan * mp.mpf(float(ww)) / 2 for ww in wg10]
    ends = [r1 + e * hpan * (p + 1) for p in range(npan)]
    rfar = ends[-1]

    def inward(eqm):
        """A recessive solution (normalized as R^up) at the nodes and at the ends of the panels."""
        R_, dR_ = eqm.infinity_series(+1, rfar)
        rr_ = rfar
        vn, ve = [None] * npan, [None] * npan
        for p in range(npan - 1, -1, -1):
            ve[p] = (R_, dR_) if p == npan - 1 else None
            if p < npan - 1:
                R_, dR_ = eqm.path(rr_, R_, dR_, ends[p])
                rr_ = ends[p]
                ve[p] = (R_, dR_)
            row = [None] * 10
            for i_ in range(9, -1, -1):
                R_, dR_ = eqm.path(rr_, R_, dR_, nodes[p][i_])
                rr_ = nodes[p][i_]
                row[i_] = R_
            vn[p] = row
        return vn, ve

    def outward(eqm, R_, dR_):
        """A solution given at r1, at the nodes and at the ends of the panels (stable when it is dominant on the ray)."""
        rr_ = r1
        vn, ve = [], []
        for p in range(npan):
            row = []
            for i_ in range(10):
                R_, dR_ = eqm.path(rr_, R_, dR_, nodes[p][i_])
                rr_ = nodes[p][i_]
                row.append(R_)
            R_, dR_ = eqm.path(rr_, R_, dR_, ends[p])
            rr_ = ends[p]
            vn.append(row)
            ve.append((R_, dR_))
        return vn, ve
    upn, upe = inward(eq)
    inn, ine = outward(eq, RO, dRO)
    an = inward(eqa)[0] if mp.im(Ma.w * e) > 0 else outward(eqa, Ua, dUa)[0]
    bn = inward(eqb)[0] if mp.im(Mb.w * e) > 0 else outward(eqb, Ub, dUb)[0]
    pin = [sum(wts10[i_] * e * inn[p][i_] * coef(nodes[p][i_]) * an[p][i_] * bn[p][i_] for i_ in range(10)) for p in range(npan)]
    pup = [sum(wts10[i_] * e * upn[p][i_] * coef(nodes[p][i_]) * an[p][i_] * bn[p][i_] for i_ in range(10)) for p in range(npan)]
    W = eq.Delta(ends[0]) * (ine[0][0] * upe[0][1] - upe[0][0] * ine[0][1])
    Zs = []
    acc_in = I1
    tails = [mp.mpc(0)] * (npan + 1)
    for p in range(npan - 1, -1, -1):
        tails[p] = tails[p + 1] + pup[p]
    for p in range(npan - 1):
        acc_in += pin[p]
        Wp = eq.Delta(ends[p]) * (ine[p][0] * upe[p][1] - upe[p][0] * ine[p][1])
        assert abs(Wp / W - 1) < 1e-7, (p, Wp, W)
        Zs.append(complex((upe[p][0] * acc_in + ine[p][0] * tails[p + 1]) / W))
    return dict(Omega=complex(Om), g0=complex(g0), theta=float(theta), pts=[complex(x) for x in ends[:-1]], Z=Zs, W=complex(W))
