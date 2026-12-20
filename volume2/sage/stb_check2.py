#!/usr/bin/env python3
"""
Chapter 5 (stb), second part of the checks (m = 1 in the numerics).

  A. s = l = 0: completed-square form of the Morawetz bulk term; identity checked on a numerical evolution
  B. bound N^2 <= int psi_0^2 + int psi_1^2 / V
  C. Zerilli: representation psi = A exp(-beta t) + y_p through the Chandrasekhar transformation; inequalities
  D. r^p identity, monotonicity of r^(3/2) V for r >= 20 m, numerical check of the r^p inequality
  E. data that do not vanish at the bifurcation sphere: bounds near the horizon (bootstrap) and far away
  F. Sobolev inequality on the sphere
"""
import time
import numpy as np
import sympy as sp
from scipy.special import lambertw, sph_harm_y
from scipy.linalg import solve_banded

T0 = time.time()
M = 1.0
# ---------------------------------------------------------------------------------------------- A (symbolic)
print("A. s = l = 0")
r, m = sp.symbols('r m', positive=True)
f = 1 - 2 * m / r
dx = lambda e: f * sp.diff(e, r)
g = 1 - 3 * m / r
V0 = 2 * m * f / r**3
w0 = sp.simplify(-(g * dx(V0) / 2 + dx(dx(dx(g))) / 4))
assert sp.simplify(w0 - m * f * (-sp.Rational(3, 2) * r**2 + 13 * m * r - 21 * m**2) / r**6) == 0
sig = (r - 3 * m) / (3 * r**2)
assert sp.simplify(dx(g) * sig - m * f * (r - 3 * m) / r**4) == 0
what = sp.simplify(w0 - dx(dx(g) * sig) - dx(g) * sig**2)
assert sp.simplify(what - m * f * (7 * r**2 - 30 * m * r + 36 * m**2) / (6 * r**6)) == 0
assert sp.discriminant(7 * r**2 - 30 * m * r + 36 * m**2, r) == -108 * m**2
# generic identity g' psi_x^2 + w psi^2 = g'(psi_x - sigma psi)^2 + (g' sigma psi^2)_x + (w - (g' sigma)' - g' sigma^2) psi^2
x = sp.symbols('x')
G, S, Wf, P = [sp.Function(n)(x) for n in ('G', 'S', 'W', 'P')]
lhs = sp.diff(G, x) * sp.diff(P, x)**2 + Wf * P**2
rhs = sp.diff(G, x) * (sp.diff(P, x) - S * P)**2 + sp.diff(sp.diff(G, x) * S * P**2, x) + (Wf - sp.diff(sp.diff(G, x) * S, x) - sp.diff(G, x) * S**2) * P**2
assert sp.expand(lhs - rhs) == 0
# g'^2 <= (9/16) V for s = l = 0
z = sp.symbols('z', positive=True)
assert sp.simplify(dx(g)**2 / V0 - sp.Rational(9, 2) * (m / r) * (1 - 2 * m / r)) == 0
assert sp.solve(sp.diff(z * (1 - 2 * z), z), z) == [sp.Rational(1, 4)]
print("   hat w = m f (7 r^2 - 30 m r + 36 m^2) / (6 r^6) > 0: OK")

# ---------------------------------------------------------------------------------------------- D (symbolic)
print("D. r^p identity")
u_, v_, p_ = sp.symbols('u v p')
rf = sp.Function('r')(u_, v_)
psi = sp.Function('psi')(u_, v_)
Vf = sp.Function('V')(rf)
ff = 1 - 2 * m / rf
subs_r = {sp.Derivative(rf, u_): -ff / 2, sp.Derivative(rf, v_): ff / 2}
Pp = rf**p_ * sp.diff(psi, v_)**2
Qp = rf**p_ * Vf * psi**2 / 4
expr = sp.diff(Pp, u_) + sp.diff(Qp, v_)
expr = expr.subs(sp.Derivative(psi, u_, v_), -Vf * psi / 4).subs(subs_r)
# K = (p/2) f r^(p-1) psi_v^2 - (f/8) (r^p V)_{,r} psi^2, with (f/2) (r^p V)_{,r} = d_v (r^p V) at fixed u
K = p_ / 2 * ff * rf**(p_ - 1) * sp.diff(psi, v_)**2 - sp.diff(rf**p_ * Vf, v_).subs(subs_r) / 4 * psi**2
assert sp.simplify(sp.powsimp(sp.expand(expr + K), force=True)) == 0
L, s = sp.symbols('L s', nonnegative=True)
Vs = f * (L / r**2 + 2 * m * (1 - s**2) / r**3)
num = sp.expand(sp.simplify(sp.diff(r**sp.Rational(3, 2) * Vs, r) * r**sp.Rational(7, 2)))
assert sp.expand(num - (-L * r**2 / 2 + 3 * m * (L - 1 + s**2) * r + 10 * m**2 * (1 - s**2))) == 0
for (ss, Lmin) in ((0, 0), (1, 2), (2, 6)):
    n20 = num.subs({s: ss, r: 20 * m})
    assert sp.diff(n20, L) < 0 and n20.subs(L, Lmin) < 0                       # negative at r = 20 m for all L >= Lmin
    d = sp.diff(num, r).subs({s: ss})
    assert sp.diff(d.subs(r, 20 * m), L) < 0 and d.subs({r: 20 * m, L: Lmin}) < 0 and sp.diff(d, r) <= 0   # decreasing for r >= 20 m
print("   d_u(r^p psi_v^2) + d_v(r^p V psi^2/4) + K = 0;  (r^(3/2) V)' < 0 for r >= 20 m: OK")

# ---------------------------------------------------------------------------------------------- numerics
def r_of_x(xg):
    W = np.real(lambertw(np.exp(np.minimum(xg, 600.0) / (2 * M) - 1)))
    rr = 2 * M * (1 + W)
    fg = W / (1 + W)
    hi = xg >= 600.0
    if np.any(hi):
        rh = xg[hi] - 2 * M * np.log(xg[hi] / (2 * M))
        for _ in range(40):
            rh = rh - (rh + 2 * M * np.log(rh / (2 * M) - 1) - xg[hi]) * (1 - 2 * M / rh)
        rr[hi], fg[hi] = rh, 1 - 2 * M / rh
    lo = xg < -60.0                                                             # r - 2M = 2M exp(x/2M - 1) (1 + O(exp))
    if np.any(lo):
        e = np.exp(xg[lo] / (2 * M) - 1)
        rr[lo], fg[lo] = 2 * M * (1 + e), e / (1 + e)
    return rr, fg


def potential(rr, fg, ell, spin, kind='RW'):
    Lv = ell * (ell + 1)
    if kind == 'RW':
        return fg * (Lv / rr**2 + 2 * M * (1 - spin**2) / rr**3)
    lam = (ell - 1) * (ell + 2)
    return fg * (lam**2 * (lam + 2) * rr**3 + 6 * lam**2 * M * rr**2 + 36 * lam * M**2 * rr + 72 * M**3) / (rr**3 * (lam * rr + 6 * M)**2)


def evolve(Vg, psi0, psi1, h, n_t, every=1, left_const=False):
    """Returns the list of (t, psi(t), psi_t(t)) every 'every' steps (centred time derivative)."""
    n_x = len(Vg)
    d2 = np.zeros(n_x)
    d2[1:-1] = (psi0[2:] - 2 * psi0[1:-1] + psi0[:-2]) / h**2
    old = psi0.copy()
    cur = psi0 + h * psi1 + 0.5 * h**2 * (d2 - Vg * psi0)
    out = []
    for n in range(1, n_t):
        new = np.empty(n_x)
        new[1:-1] = (cur[2:] + cur[:-2]) * (1 - 0.5 * h**2 * Vg[1:-1]) - old[1:-1]
        new[0] = cur[0] if left_const else 0.0
        new[-1] = 0.0
        if n % every == 0:
            out.append((n * h, cur.copy(), (new - old) / (2 * h)))
        old, cur = cur, new
    return out


def static_chi(Vg, src, h, right_neumann=False):
    n_x = len(Vg)
    ab = np.zeros((3, n_x))
    ab[0, 1:] = 1.0 / h**2
    ab[2, :-1] = 1.0 / h**2
    ab[1, :] = -2.0 / h**2 - Vg
    ab[1, 0] = -1.0 / h**2 - Vg[0]
    if right_neumann:                       # l = 0: chi tends to a non-zero constant at infinity
        ab[1, -1] = -1.0 / h**2 - Vg[-1]
    return solve_banded((1, 1), ab, src)


# ---------------------------------------------------------------------------------------------- A, B (numerical)
h = 0.05
T = 300.0
X = T + 40.0
xg = -X + h * np.arange(int(round(2 * X / h)) + 1)
rr, fg = r_of_x(xg)
psi1_0 = np.exp(-(xg - 6.0)**2 / 4.5)
psi0_0 = 0.5 * np.exp(-(xg - 8.0)**2 / 4.5)
print("B. bound on N^2")
for (ell, spin, kind) in ((0, 0, 'RW'), (1, 0, 'RW'), (2, 2, 'RW'), (2, 2, 'Z'), (5, 0, 'RW')):
    Vg = potential(rr, fg, ell, spin, kind)
    chi = static_chi(Vg, psi1_0, h, right_neumann=(ell == 0))
    quad = -h * np.sum(chi * psi1_0)
    bound = h * np.sum(psi1_0**2 / Vg)
    assert 0 < quad <= bound, (ell, spin, kind)
    print("   (l, s, %s) = (%d, %d): -int chi psi_1 = %.4f <= int psi_1^2 / V = %.4f" % (kind, ell, spin, quad, bound))

print("A. s = l = 0, numerical evolution")
Vg = potential(rr, fg, 0, 0)
gg, gx = 1 - 3 * M / rr, 3 * M * fg / rr**2
sg = (rr - 3 * M) / (3 * rr**2)
wh = M * fg * (7 * rr**2 - 30 * M * rr + 36 * M**2) / (6 * rr**6)
rec = evolve(Vg, psi0_0, psi1_0, h, int(round(T / h)), every=10)
tt = np.array([q[0] for q in rec])
bulk = np.array([h * np.sum(gx * (np.gradient(q[1], h) - sg * q[1])**2 + wh * q[1]**2) for q in rec])
B = np.array([h * np.sum(gg * q[2] * np.gradient(q[1], h) + 0.5 * gx * q[1] * q[2]) for q in rec])
E = np.array([0.5 * h * np.sum(q[2]**2 + np.gradient(q[1], h)**2 + Vg * q[1]**2) for q in rec])
bulk_int = np.sum(0.5 * (bulk[1:] + bulk[:-1]) * np.diff(tt))
assert np.max(np.abs(E / E[0] - 1)) < 1e-3
assert abs(bulk_int - (B[0] - B[-1])) < 0.02 * bulk_int and np.max(np.abs(B)) <= 1.5 * E[0] and bulk_int <= 3 * E[0]
comp = np.abs(xg) < 20
Eloc = np.array([0.5 * h * np.sum((q[2]**2 + np.gradient(q[1], h)**2 + q[1]**2)[comp]) for q in rec])
print("   bulk integral = %.4f, B(0) - B(T) = %.4f, 3E = %.4f; E_loc(T)/max E_loc = %.1e" % (bulk_int, B[0] - B[-1], 3 * E[0], Eloc[-1] / Eloc.max()))
assert Eloc[-1] < 1e-3 * Eloc.max()

# ---------------------------------------------------------------------------------------------- C
print("C. Zerilli function through the Chandrasekhar transformation (l = 2)")
ell = 2
lam = (ell - 1) * (ell + 2)
beta = lam * (lam + 2) / (12 * M)
Wsup = beta + 6 * M * fg / (rr * (lam * rr + 6 * M))
VZ = potential(rr, fg, 2, 2, 'Z')
VRW = potential(rr, fg, 2, 2)
assert np.max(np.abs((Wsup**2 + np.gradient(Wsup, h) - beta**2 - VZ)[5:-5])) < 2e-4 and np.max(np.abs((Wsup**2 - np.gradient(Wsup, h) - beta**2 - VRW)[5:-5])) < 2e-4
hz = 0.025
Tz = 120.0
Xz = Tz + 40.0
xz = -Xz + hz * np.arange(int(round(2 * Xz / hz)) + 1)
rz, fz = r_of_x(xz)
Wz = beta + 6 * M * fz / (rz * (lam * rz + 6 * M))
recz = evolve(potential(rz, fz, 2, 2, 'Z'), 0.5 * np.exp(-(xz - 8.0)**2 / 4.5), np.exp(-(xz - 6.0)**2 / 4.5), hz, int(round(Tz / hz)), every=2)
tz = np.array([q[0] for q in recz])
dtz = tz[1] - tz[0]
for xp in (0.0, 5.0, 12.0):
    j = np.argmin(np.abs(xz - xp))
    sl = slice(j - 4, j + 5)
    yv = np.array([q[1][j] for q in recz])
    # F = C_+ C_- psi = (d_x + W)(-psi_x + W psi), computed with centred differences
    Fv = np.empty(len(recz))
    for k, q in enumerate(recz):
        phi = -np.gradient(q[1][sl], hz) + Wz[sl] * q[1][sl]
        Fv[k] = (np.gradient(phi, hz) + Wz[sl] * phi)[4]
    ydd = (yv[2:] - 2 * yv[1:-1] + yv[:-2]) / dtz**2
    assert np.max(np.abs(ydd - beta**2 * yv[1:-1] + Fv[1:-1])) < 3e-3 * np.max(np.abs(Fv)), xp
    # y_p(t) = (1/2 beta) int_0^infty exp(-beta |t - s|) F(s) ds  (F is negligible beyond the final time)
    yp = np.array([np.sum(np.exp(-beta * np.abs(tk - tz)) * Fv) * dtz / (2 * beta) for tk in tz])
    A = yv[0] - yp[0]
    err = np.max(np.abs(yv - A * np.exp(-beta * (tz - tz[0])) - yp)[: int(0.8 * len(tz))])
    assert err < 2e-3 * np.max(np.abs(yv)), (xp, err)
    nF = np.sum(Fv**2) * dtz
    assert np.sum(yp**2) * dtz <= nF / beta**4 and yp[0]**2 <= nF / (8 * beta**3)
    print("   x = %4.1f: max |psi - A exp(-beta t) - y_p| / max|psi| = %.1e" % (xp, err / np.max(np.abs(yv))))

# ---------------------------------------------------------------------------------------------- D (numerical), E
print("D-E. data that do not vanish at the bifurcation sphere: psi_0 = 1/(1 + exp((x - 4)/2M)) + Gaussian, psi_1 = Gaussian")
kap = 1 / (4 * M)
p = 1.5
for (ell, spin) in ((2, 2), (1, 0), (0, 0)):
    h = 0.05
    T = 400.0
    X = T + 60.0
    xg = -X + h * np.arange(int(round(2 * X / h)) + 1)
    rr, fg = r_of_x(xg)
    Vg = potential(rr, fg, ell, spin)
    psi0 = 1 / (1 + np.exp((xg - 4.0) * 2 * kap)) + 0.5 * np.exp(-(xg - 8.0)**2 / 4.5)
    psi1 = np.exp(-(xg - 6.0)**2 / 4.5)
    every = 4
    rec = evolve(Vg, psi0, psi1, h, int(round(T / h)), every=every, left_const=True)
    tt = np.array([q[0] for q in rec])
    PS = np.array([q[1] for q in rec])
    PT = np.array([q[2] for q in rec])
    PX = np.gradient(PS, h, axis=1)
    E = 0.5 * h * np.sum(PT**2 + PX**2 + Vg * PS**2, axis=1)
    assert np.max(np.abs(E / E[0] - 1)) < 2e-3
    supall = np.max(np.abs(PS))
    # (i) bound on compact sets from the energy alone, on J = [x_1, R] with I_0 = [0, 5]
    Lmax = ell * (ell + 1) + 1
    r1 = 2 * M * (1 + 1 / (4.0 * Lmax))
    x1 = r1 + 2 * M * np.log(r1 / (2 * M) - 1)
    R = 20 * M + 2 * M * np.log(9.0)
    I0 = (xg >= 0) & (xg <= 5)
    J = (xg >= x1) & (xg <= R)
    CK = np.sqrt(2 * E[0] / (5.0 * Vg[I0].min())) + np.sqrt((R - x1) * 2 * E[0])
    assert np.max(np.abs(PS[:, J])) <= CK
    # (ii) near the horizon: region v >= v_1 := x_1, r <= r_1
    near = xg <= x1
    q_ = (r1 - 2 * M) * np.max((Vg / (2 * fg))[near & (xg > -60)]) * r1**2 / M
    assert q_ < 1
    LAM = (PX - PT) / fg
    vv = tt[:, None] + xg[None, :]
    reg = near[None, :] & (vv >= x1) & (xg[None, :] > -X + T + 5)             # points of the region (away from the numerical boundary)
    start = near[None, :] & (np.abs(vv - x1) <= every * h)                    # segment v = v_1 (the slice t = 0 meets the region at one point)
    lam_b = np.max(np.abs(LAM[start]))
    j1 = np.argmin(np.abs(xg - x1))
    CK1 = np.max(np.abs(PS[:, j1]))
    Mstar = np.max(np.abs(PS[reg]))
    bound_h = (CK1 + (r1 - 2 * M) * lam_b) / (1 - q_)
    assert Mstar <= bound_h and np.max(np.abs(LAM[reg])) <= lam_b + (np.max((Vg / (2 * fg))[near & (xg > -60)]) * r1**2 / M) * Mstar * 1.001
    # (iii) far region: r^p inequality on the cones u = u_1, x >= R
    jR = np.argmin(np.abs(xg - R))
    far = xg >= xg[jR]
    psiv0 = 0.5 * (psi1 + np.gradient(psi0, h))
    data_term = h * np.sum((rr**p * psiv0**2 + 0.25 * rr**p * Vg * psi0**2)[far])
    Qline = 0.25 * rr[jR]**p * Vg[jR] * PS[:, jR]**2
    worst = 0.0
    for u1 in (-10.0, 20.0, 80.0, 200.0):
        k_idx = np.arange(len(tt))
        jx = np.rint((tt - u1 - xg[0]) / h).astype(int)                        # x = t - u_1
        ok = (jx >= jR) & (jx < len(xg) - 2)
        psiv = 0.5 * (PT[k_idx[ok], jx[ok]] + PX[k_idx[ok], jx[ok]])
        lhs = np.sum(rr[jx[ok]]**p * psiv**2) * 2 * (tt[1] - tt[0])            # dv = 2 dt along u = const
        tmax = u1 + xg[jR]
        rhs = data_term + (np.sum(Qline[tt <= tmax]) * (tt[1] - tt[0]) if tmax > 0 else 0.0)
        assert lhs <= rhs * 1.01, (ell, spin, u1, lhs, rhs)
        worst = max(worst, lhs / rhs)
    print("   (l, s) = (%d, %d): sup|psi| = %.3f; compact bound %.2f; near horizon: q = %.3f, sup|psi| = %.3f <= %.3f; r^p: max lhs/rhs = %.3f"
          % (ell, spin, supall, CK, q_, Mstar, bound_h, worst))

# ---------------------------------------------------------------------------------------------- F
print("F. Sobolev inequality on the sphere")
S_ = sum((2 * l + 1) / (1 + l * (l + 1))**2 for l in range(0, 200000))
assert S_ < 2 and all(abs((2 * l + 1) / (l * (l + 1))**2 - (1 / l**2 - 1 / (l + 1)**2)) < 1e-15 for l in range(1, 50))
rng = np.random.default_rng(1)
lmax = 12
worst = 0.0
for trial in range(20):
    c = {(l, mm): (rng.normal() + 1j * rng.normal()) / (1 + l)**1.5 for l in range(lmax + 1) for mm in range(-l, l + 1)}
    th, ph = np.arccos(rng.uniform(-1, 1, 400)), rng.uniform(0, 2 * np.pi, 400)
    F = sum(cv * sph_harm_y(l, mm, th, ph) for (l, mm), cv in c.items())
    norm = sum((1 + l * (l + 1))**2 * abs(cv)**2 for (l, mm), cv in c.items())
    worst = max(worst, np.max(np.abs(F)**2) / (norm / (2 * np.pi)))
assert worst <= 1
print("   sum (2l+1)/(1+l(l+1))^2 = %.4f < 2;  max |F|^2 / [(1/2pi) sum (1+L)^2 |c|^2] = %.3f" % (S_, worst))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
