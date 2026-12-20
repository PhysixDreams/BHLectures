#!/usr/bin/env python3
"""
Chapter 5 (stb), third part of the checks: quantitative decay (m = 1).

  A. symbolic: fluxes of the energy and Morawetz currents through null lines; g'' and the algebra behind |g''| <= 3V;
     (rV)' + V/2 = r^(-1/2) (r^(3/2) V)'; derivative of the non-degenerate horizon energy N
  B. numerical evolution on a (t, x) grid with dt = dx (data that do not vanish at the bifurcation sphere): energies E_T, N, F_p on the
     hypersurfaces Sigma_tau; monotonicity of E_T, integrated red-shift inequality, r^p inequalities (p = 3/2 and p = 1), decay
"""
import time
import numpy as np
import sympy as sp
from scipy.special import lambertw

T0 = time.time()
print("A. symbolic identities")
t, x = sp.symbols('t x')
psi = sp.Function('psi')(t, x)
g, V = sp.Function('g')(x), sp.Function('V')(x)
pt, px = sp.diff(psi, t), sp.diff(psi, x)
pv, pu = (pt + px) / 2, (pt - px) / 2
e = (pt**2 + px**2 + V * psi**2) / 2
PM = g * pt * px + sp.diff(g, x) * psi * pt / 2
Fg = g * (pt**2 + px**2) / 2 - g * V * psi**2 / 2 + sp.diff(g, x) * psi * px / 2 - sp.diff(g, x, 2) * psi**2 / 4
assert sp.expand(e + pt * px - (2 * pv**2 + V * psi**2 / 2)) == 0 and sp.expand(e - pt * px - (2 * pu**2 + V * psi**2 / 2)) == 0
assert sp.expand(PM + Fg - (2 * g * pv**2 + sp.diff(g, x) * psi * pv - g * V * psi**2 / 2 - sp.diff(g, x, 2) * psi**2 / 4)) == 0
assert sp.expand(PM - Fg - (-2 * g * pu**2 + sp.diff(g, x) * psi * pu + g * V * psi**2 / 2 + sp.diff(g, x, 2) * psi**2 / 4)) == 0
r, m, L, s = sp.symbols('r m L s', positive=True)
f = 1 - 2 * m / r
dxr = lambda q: f * sp.diff(q, r)
gr = 1 - 3 * m / r
g2 = sp.simplify(dxr(dxr(gr)))
assert sp.simplify(g2 - 3 * m * f * (6 * m - 2 * r) / r**4) == 0            # |g''| <= 6 m f / r^3 for r >= 2m (|6m - 2r| <= 2r)
# 6 m f / r^3 <= 3 V  <=>  V/f >= 2m/r^3: s = 0: L/r^2 + 2m/r^3; s = 1: L/r^2 >= 2/r^2 >= 2m/r^3 ... (r >= 2m)
for (ss, Lmin) in ((0, 0), (1, 2), (2, 6)):
    q = sp.simplify((L / r**2 + 2 * m * (1 - ss**2) / r**3 - 2 * m / r**3) * r**3)   # = L r - 2 m ss^2
    assert sp.expand(q - (L * r - 2 * m * ss**2)) == 0 and (Lmin * 2 - 2 * ss**2) >= 0
# derivative of N(v) = int_{2m}^{r1} Lambda^2 dr along v, using d_v|_r = d_v|_u - (f/2) d_r and the red-shift identity
v_ = sp.symbols('v')
Lam = sp.Function('Lambda')(v_, r)
psir = sp.Function('psi')(v_, r)
Vr = sp.Function('V')(r)
dv_Lam_r = -(m / r**2) * Lam + Vr * psir / (2 * f) - (f / 2) * sp.diff(Lam, r)     # d_v|_r Lambda
integrand = 2 * Lam * dv_Lam_r
target = -(m / r**2) * Lam**2 + (Vr / f) * psir * Lam - sp.diff(f * Lam**2 / 2, r)   # integrates to -int (m/r^2) L^2 + int (V/f) psi L - f L^2/2 |_{r1}
assert sp.simplify(integrand - target) == 0
print("   OK")

Vs = f * (L / r**2 + 2 * m * (1 - s**2) / r**3)
assert sp.simplify(sp.diff(r * Vs, r) + Vs / 2 - sp.diff(r**sp.Rational(3, 2) * Vs, r) / sp.sqrt(r)) == 0

# ---------------------------------------------------------------------------------------------- numerics
M = 1.0


def r_of_x(xg):
    xg = np.asarray(xg, dtype=float)
    W = np.real(lambertw(np.exp(np.clip(xg, -600, 600.0) / (2 * M) - 1)))
    rr = 2 * M * (1 + W)
    fg = W / (1 + W)
    lo = xg < -60.0
    if np.any(lo):
        ee = np.exp(xg[lo] / (2 * M) - 1)
        rr[lo], fg[lo] = 2 * M * (1 + ee), ee / (1 + ee)
    return rr, fg


def run(ell, spin, h=0.05, tau_max=300.0):
    """Evolution on the grid (t, x) with dt = dx = h, on x in [-Xl, Xr]; data of compact support (Gaussians)."""
    r1, r2 = 3.0, 20.0
    x1 = r1 + 2 * M * np.log(r1 / (2 * M) - 1)
    x2 = r2 + 2 * M * np.log(r2 / (2 * M) - 1)
    # make x1, x2 grid points
    Xl = h * np.ceil((tau_max + 80.0) / h)
    n_r = int(np.ceil((2 * tau_max + 2 * x2 + 200.0) / h))
    xg = -Xl + h * np.arange(int(round(Xl / h)) + n_r)
    j1, j2 = np.argmin(np.abs(xg - x1)), np.argmin(np.abs(xg - x2))
    x1, x2 = xg[j1], xg[j2]
    rr, fg = r_of_x(xg)
    Lv = ell * (ell + 1)
    Vg = fg * (Lv / rr**2 + 2 * M * (1 - spin**2) / rr**3)
    psi0 = 1 / (1 + np.exp((xg - 4.0) / (2 * M))) + 0.5 * np.exp(-(xg - 8.0)**2 / 4.5)      # tends to 1 at the bifurcation sphere
    psi1 = np.exp(-(xg - 6.0)**2 / 4.5)
    n_x = len(xg)
    d2 = np.zeros(n_x)
    d2[1:-1] = (psi0[2:] - 2 * psi0[1:-1] + psi0[:-2]) / h**2
    old = psi0.copy()
    cur = psi0 + h * psi1 + 0.5 * h**2 * (d2 - Vg * psi0)
    n_t = int(round((2 * tau_max + x2 - x1 + 60.0) / h))
    hist = np.zeros((n_t + 1, n_x), dtype=np.float32)   # float32 to save memory; the derived quantities are insensitive to it
    hist[0] = psi0
    hist[1] = cur
    for n in range(1, n_t):
        new = np.empty(n_x)
        new[1:-1] = (cur[2:] + cur[:-2]) * (1 - 0.5 * h**2 * Vg[1:-1]) - old[1:-1]
        new[0], new[-1] = cur[0], 0.0
        hist[n + 1] = new
        old, cur = cur, new
    return dict(h=h, xg=xg, rr=rr, fg=fg, Vg=Vg, hist=hist, j1=j1, j2=j2, x1=x1, x2=x2, r1=rr[j1])


def energies(d, tau, Hlen=60.0, Clen=None):
    """E_T, N, F_p on Sigma_tau (the ingoing piece is truncated at x = x1 - Hlen, the outgoing one where the grid ends)."""
    h, xg, rr, fg, Vg, H = d['h'], d['xg'], d['rr'], d['fg'], d['Vg'], d['hist']
    j1, j2 = d['j1'], d['j2']
    n0 = int(round(tau / h))
    # middle piece t = tau
    sl = slice(j1, j2 + 1)
    p = H[n0, sl].astype(float)
    p_t = (H[n0 + 1, sl].astype(float) - H[n0 - 1, sl]) / (2 * h) if n0 > 0 else None
    p_x = np.gradient(p, h)
    Emid = 0.5 * h * np.sum((p_t**2 + p_x**2 + Vg[sl] * p**2)[:-1])
    # ingoing piece v = tau + x1: points (n0 + k, j1 - k), k >= 0
    kk = np.arange(0, int(Hlen / h))
    ok = (j1 - kk >= 1)
    kk = kk[ok]
    nn, jj = n0 + kk, j1 - kk
    pH = H[nn, jj].astype(float)
    # psi_u = d psi / du at fixed v: along the piece, u increases by 2h per step
    psi_u = np.gradient(pH, 2 * h)
    ET_H = np.sum((psi_u**2 + 0.25 * Vg[jj] * pH**2)) * 2 * h
    Lam = -2 * psi_u / fg[jj]
    N = np.sum(Lam**2 * fg[jj]) * h                     # dr = f dx, dx = h per step
    S = np.sum(pH**2 * fg[jj]) * h
    # outgoing piece u = tau - x2: points (n0 + k, j2 + k)
    kmax = min(H.shape[0] - 1 - n0, H.shape[1] - 2 - j2)
    kk = np.arange(0, kmax)
    nn, jj = n0 + kk, j2 + kk
    pC = H[nn, jj].astype(float)
    psi_v = np.gradient(pC, 2 * h)
    ET_C = np.sum(psi_v**2 + 0.25 * Vg[jj] * pC**2) * 2 * h
    F = {q: np.sum(rr[jj]**q * psi_v**2) * 2 * h for q in (0.5, 1.0, 1.25, 1.5)}
    return dict(ET=ET_H + Emid + ET_C, N=N, S=S, F=F, psi2=H[n0, j2].astype(float)**2,
                locint=h * np.sum((p**2 + p_x**2 + p_t**2)[:-1]), sup_mid=np.max(np.abs(p)), sup_H=np.max(np.abs(pH)), sup_C=np.max(np.abs(pC)),
                cone=ET_C)


print("B. numerical evolution")
for (ell, spin) in ((2, 2), (1, 0), (0, 0)):
    d = run(ell, spin)
    taus = np.arange(1.0, 300.0, 1.0)
    en = [energies(d, tt) for tt in taus]
    ET = np.array([q['ET'] for q in en])
    N = np.array([q['N'] for q in en])
    S = np.array([q['S'] for q in en])
    F = {p: np.array([q['F'][p] for q in en]) for p in (0.5, 1.0, 1.25, 1.5)}
    cone = np.array([q['cone'] for q in en])
    psi2 = np.array([q['psi2'] for q in en])
    # (E1) monotonicity of the T-energy
    assert np.all(np.diff(ET) <= 2e-3 * ET[0]), np.max(np.diff(ET)) / ET[0]
    # (E4) N' + kappa_1 N <= int (V/f) psi Lambda  =>  N(tau2) + (kappa_1/2) int N <= N(tau1) + C int S, C = sup (V/f)^2 / (2 kappa_1)
    r1 = d['r1']
    kap1 = M / r1**2
    near = d['xg'] <= d['x1']
    Cs = np.max((d['Vg'] / d['fg'])[near & (d['xg'] > -60)])**2 / (2 * kap1)
    for (a, b) in ((0, 50), (20, 120), (60, 298)):
        lhs = N[b] + 0.5 * kap1 * np.trapezoid(N[a:b + 1], taus[a:b + 1])
        rhs = N[a] + Cs * np.trapezoid(S[a:b + 1], taus[a:b + 1])
        assert lhs <= rhs * 1.02, (ell, spin, a, b, lhs, rhs)
    # (E6) r^p estimates between the cones C_tau1 and C_tau2: F_p(tau2) + (p/2)(9/10) int F_{p-1} <= F_p(tau1) + int Q_p(t, x2) dt
    r2 = d['rr'][d['j2']]
    V2 = d['Vg'][d['j2']]
    for (a, b) in ((0, 60), (30, 150), (100, 298)):
        for p in (1.5,):
            lhs = F[p][b] + 0.5 * p * 0.9 * np.trapezoid(F[p - 1][a:b + 1], taus[a:b + 1])
            rhs = F[p][a] + 0.25 * r2**p * V2 * np.trapezoid(psi2[a:b + 1], taus[a:b + 1])
            assert lhs <= rhs * 1.03, (ell, spin, p, a, b, lhs, rhs)
        # p = 1: int (flux of energy through the cones) d tau <= (40/9) [F_1(tau1) + int Q_1]
        lhs = np.trapezoid(cone[a:b + 1], taus[a:b + 1])
        rhs = (40.0 / 9) * (F[1.0][a] + 0.25 * r2 * V2 * np.trapezoid(psi2[a:b + 1], taus[a:b + 1]))
        assert lhs <= rhs * 1.03, (ell, spin, 'p=1', a, b, lhs, rhs)
    # interpolation F_1^2 <= F_{1/2} F_{3/2}, F_{5/4}^2 <= F_1 F_{3/2}
    assert np.all(F[1.0]**2 <= F[0.5] * F[1.5] * (1 + 1e-9)) and np.all(F[1.25]**2 <= F[1.0] * F[1.5] * (1 + 1e-9))
    # decay: E(tau) (1 + tau)^(3/2) bounded and eventually decreasing
    Etot = ET + N
    w = Etot * (1 + taus)**1.5
    k0 = np.argmax(w)
    assert taus[k0] <= 25 and w[-1] < 1e-3 * w.max()
    # observed decay exponents (fit on tau in [150, 290])
    sel = (taus > 150) & (taus < 290)
    slope = np.polyfit(np.log(taus[sel]), np.log(Etot[sel]), 1)[0]
    sup_mid = np.array([q['sup_mid'] for q in en])
    slope_psi = np.polyfit(np.log(taus[sel]), np.log(sup_mid[sel]), 1)[0]
    print("   (l, s) = (%d, %d): E_T non-increasing; max E (1+tau)^1.5 at tau = %.0f; fitted exponents on [150, 290]: E ~ tau^(%.1f), sup|psi| (r <= 20m) ~ tau^(%.1f)"
          % (ell, spin, taus[k0], slope, slope_psi))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
