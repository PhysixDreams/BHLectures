#!/usr/bin/env python3
"""
Appendix B (ode): linear ordinary differential equations -- symbolic and numerical checks.

  1. Volterra kernel and Jost solutions (Regge-Wheeler potential, m = 1): integral equation solved by
     quadrature, compared with the Frobenius solution at the horizon, including Im(omega) < 0
  2. point at infinity; indicial exponents of the Regge-Wheeler equation at r = 0, 2m, infinity;
     Frobenius recurrence
  3. irregular singular point: characteristic exponents and recurrence of the expansion of R^up
  4. scattering coefficients: R + T = 1 and A_in = 1 + O(1/omega)
  5. hypergeometric equation: Riemann form, Euler integral, Gauss theorem, Euler and Pfaff
     transformations, connection formulas
  6. three-term recurrences: Pincherle theorem on examples
  7. Liouville-Green approximation: Liouville transformation and error bounds
"""
import time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_ivp, quad
from scipy.special import lambertw, jv

T0 = time.time()
mp.mp.dps = 30
M = 1.0          # black hole mass in the numerical checks

# ----------------------------------------------------------------------------------------------
print("1. Jost solutions")
om, s_ = sp.symbols('omega s')
K = (sp.exp(2 * sp.I * om * s_) - 1) / (2 * sp.I * om)
assert sp.simplify((sp.exp(sp.I * om * s_) * sp.sin(om * s_) / om - K).rewrite(sp.exp)) == 0
assert sp.simplify(sp.diff(K, s_) - sp.exp(2 * sp.I * om * s_)) == 0 and K.subs(s_, 0) == 0
assert sp.limit(K, om, 0) == s_
assert sp.simplify(K.subs(om, sp.I) - (1 - sp.exp(-2 * s_)) / 2) == 0


def r_of_x(x):
    """r as a function of the tortoise coordinate x = r + 2M ln(r/2M - 1)."""
    return 2 * M * (1 + np.real(lambertw(np.exp(x / (2 * M) - 1))))


def V_RW(r, ell, s):
    return (1 - 2 * M / r) * (ell * (ell + 1) / r**2 + 2 * M * (1 - s**2) / r**3)


def tortoise(r):
    return r + 2 * M * np.log(r / (2 * M) - 1)


def jost_volterra(omega, ell, s, x_end, x_min=-90.0, n=9001):
    """phi = e^{i omega x} R^in at x_end from phi(x) = 1 + int K_omega(x - x') V(x') phi(x') dx' (trapezoidal rule)."""
    x = np.linspace(x_min, x_end, n)
    h = x[1] - x[0]
    Wl = np.real(lambertw(np.exp(x / (2 * M) - 1)))       # r = 2M (1 + W), f = W/(1 + W): no cancellation near the horizon
    rv = 2 * M * (1 + Wl)
    V = Wl / (1 + Wl) * (ell * (ell + 1) / rv**2 + 2 * M * (1 - s**2) / rv**3)
    phi = np.ones(n, dtype=complex)
    for i in range(1, n):
        ker = (np.exp(2j * omega * (x[i] - x[:i])) - 1) / (2j * omega) * V[:i]
        w = np.full(i, h)
        w[0] = h / 2
        phi[i] = 1 + np.sum(w * ker * phi[:i])       # the term j = i vanishes since K(0) = 0
    return x, V, phi


def frobenius(pc, qc, alpha, N):
    """Coefficients a_n of z^alpha sum a_n z^n from p = sum p_n z^(n-1), q = sum q_n z^(n-2)."""
    a = [mp.mpc(1)]
    for n in range(1, N + 1):
        ind = (alpha + n) * (alpha + n - 1) + pc[0] * (alpha + n) + qc[0]
        a.append(-sum(((alpha + k) * pc[n - k] + qc[n - k]) * a[k] for k in range(n)) / ind)
    return a


def horizon_series(omega, ell, s, N=60):
    """Frobenius solution of exponent -2 i M omega at r = 2M of the Regge-Wheeler equation in r."""
    w = mp.mpc(omega)
    tp = lambda t: 2 * M / (t + 2 * M)                                     # t p(t), t = r - 2M
    tq = lambda t: w**2 * (t + 2 * M)**2 - t * (ell * (ell + 1) / (t + 2 * M) + 2 * M * (1 - s**2) / (t + 2 * M)**2)
    pc, qc = mp.taylor(tp, 0, N), mp.taylor(tq, 0, N)
    alpha = -2j * M * w
    assert abs(pc[0] - 1) < 1e-20 and abs(qc[0] - 4 * M**2 * w**2) < 1e-20
    a = frobenius(pc, qc, alpha, N)
    # I(alpha_1 + n) = n (n + alpha_1 - alpha_2)
    for n in range(1, 5):
        assert abs((alpha + n) * (alpha + n - 1) + pc[0] * (alpha + n) + qc[0] - n * (n + 2 * alpha)) < 1e-20
    # first coefficient, Eq. (e:ode:RW_a1)
    assert abs(a[1] - (ell * (ell + 1) + 1 - s**2 - 2j * M * w - 8 * M**2 * w**2) / (2 * M * (1 - 4j * M * w))) < 1e-20
    return a


def R_in(omega, ell, s, r, N=60):
    """R^in and dR^in/dr at r (|r - 2M| < 2M) from R^in = e^{-i omega x} e^{i omega (r - 2M)} sum a_n (r - 2M)^n."""
    a = horizon_series(omega, ell, s, N)
    t = mp.mpf(r) - 2 * M
    w = mp.mpc(omega)
    g = sum(a[n] * t**n for n in range(N + 1))
    dg = sum(n * a[n] * t**(n - 1) for n in range(1, N + 1))
    x = mp.mpf(r) + 2 * M * mp.log(mp.mpf(r) / (2 * M) - 1)
    f = 1 - 2 * M / mp.mpf(r)
    pref = mp.exp(-1j * w * x) * mp.exp(1j * w * t)
    R = pref * g
    dR = pref * (dg + (1j * w - 1j * w / f) * g)
    return complex(R), complex(dR), complex(g * mp.exp(1j * w * t))


for (omega, ell, s) in ((0.5, 2, 2), (0.3 + 0.2j, 2, 2), (0.4 - 0.15j, 2, 2), (0.6 - 0.12j, 3, 1), (0.05 - 0.1j, 2, 0)):
    r1 = 2.5
    x, V, phi = jost_volterra(omega, ell, s, tortoise(r1))
    phi_frob = R_in(omega, ell, s, r1)[2]          # e^{i omega x} R^in from the Frobenius series
    err = abs(phi[-1] - phi_frob)
    assert err < 2e-5, (omega, err)
    if np.imag(omega) >= 0:                        # the two bounds (e:ode:Jost_bound)
        hh = x[1] - x[0]
        nu = np.cumsum(np.abs(V)) * hh
        assert np.all(np.abs(phi - 1) <= np.exp(nu / abs(omega)) - 1 + 1e-9)
        for i in (len(x) // 2, 3 * len(x) // 4, len(x) - 1):
            dphi = hh * np.sum(np.exp(2j * omega * (x[i] - x[:i + 1])) * V[:i + 1] * phi[:i + 1])     # (e:ode:Jost_dphi)
            assert abs(dphi) <= nu[i] * np.exp(nu[i] / abs(omega)) + 1e-9
    print("   omega = %s, l = %d, s = %d: Volterra vs Frobenius at r = 2.5 m: |diff| = %.1e" % (omega, ell, s, err))
# closer to the boundary Im(omega) = -1/(4m) of the half-plane (longer integration range needed)
omega = 0.3 - 0.2j
x, V, phi = jost_volterra(omega, 2, 2, tortoise(2.5), x_min=-230.0, n=23001)
err = abs(phi[-1] - R_in(omega, 2, 2, 2.5)[2])
assert err < 2e-5, err
print("   omega = %s, l = 2, s = 2: |diff| = %.1e" % (omega, err))
# bounds on the potentials: f <= e^{-1} e^{x/2m}
rr = np.linspace(2.0001, 60, 4000)
assert np.all(1 - 2 * M / rr <= np.exp(-1) * np.exp(tortoise(rr) / (2 * M)) * (1 + 1e-12))
assert np.all(tortoise(rr[rr > 4.6]) <= 2 * rr[rr > 4.6])
print("   kernel identities, bound |phi - 1| <= exp(int|V|/|omega|) - 1, analytic continuation to -1/(4m) < Im(omega) < 0: OK")

# ----------------------------------------------------------------------------------------------
print("2. singular points and Frobenius method")
z, ze, al = sp.symbols('z zeta alpha')
P, Q, Wf = sp.Function('p'), sp.Function('q'), sp.Function('w')
# point at infinity: w(z) = W(zeta), zeta = 1/z
kk, cc_ = sp.symbols('k c')
Wtest = lambda t: t**kk * sp.exp(cc_ * t)            # generic test function W(zeta)
lhs_z = sp.diff(Wtest(1 / z), z, 2) + P(z) * sp.diff(Wtest(1 / z), z) + Q(z) * Wtest(1 / z)
rhs_ze = (sp.diff(Wtest(ze), ze, 2) + (2 / ze - P(z) / ze**2) * sp.diff(Wtest(ze), ze) + Q(z) / ze**4 * Wtest(ze)) * ze**4
assert sp.simplify((lhs_z - rhs_ze.subs(ze, 1 / z)) / Wtest(1 / z)) == 0
# Regge-Wheeler equation in r
r, m, w_, l, s = sp.symbols('r m omega ell s')
f = 1 - 2 * m / r
Vs = f * (l * (l + 1) / r**2 + 2 * m * (1 - s**2) / r**3)
p_r = sp.diff(f, r) / f
q_r = (w_**2 - Vs) / f**2
Rf = sp.Function('R')
assert sp.simplify(f * sp.diff(f * sp.diff(Rf(r), r), r) + (w_**2 - Vs) * Rf(r) - f**2 * (sp.diff(Rf(r), r, 2) + p_r * sp.diff(Rf(r), r) + q_r * Rf(r))) == 0
ind = lambda p0, q0: sp.factor(al * (al - 1) + p0 * al + q0)
p0, q0 = sp.limit((r - 2 * m) * p_r, r, 2 * m), sp.limit((r - 2 * m)**2 * q_r, r, 2 * m)
assert p0 == 1 and sp.simplify(q0 - 4 * m**2 * w_**2) == 0
p0, q0 = sp.limit(r * p_r, r, 0), sp.limit(r**2 * q_r, r, 0)
assert sp.simplify(ind(p0, q0) - (al - 1 - s) * (al - 1 + s)) == 0
# infinity: z p -> 0, z^2 q ~ omega^2 r^2 (irregular), regular for omega = 0 with exponents l, -(l+1)
assert sp.limit(r * p_r, r, sp.oo) == 0 and sp.limit(q_r, r, sp.oo) == w_**2
p0i, q0i = 2 - sp.limit(r * p_r, r, sp.oo), sp.limit(r**2 * q_r.subs(w_, 0), r, sp.oo)
assert sp.simplify(ind(p0i, q0i) - (al - l) * (al + l + 1)) == 0
# the Frobenius series at the horizon solves the equation: residual of (e:ode:RW_r) at r = 2.7, 30 digits
for omega in (0.5, 0.3 + 0.2j, 0.4 - 0.15j, -0.7j, 0.2 - 0.6j):
    for (ell_, s_) in ((2, 2), (3, 1), (1, 0)):
        an = horizon_series(omega, ell_, s_, 80)
        w = mp.mpc(omega)
        al_ = -2j * M * w
        t = mp.mpf('0.7')
        rv = t + 2 * M
        W0 = sum(an[n] * t**(n + al_) for n in range(81))
        W1 = sum((n + al_) * an[n] * t**(n + al_ - 1) for n in range(81))
        W2 = sum((n + al_) * (n + al_ - 1) * an[n] * t**(n + al_ - 2) for n in range(81))
        pr = 2 * M / (rv * t)
        qr = w**2 * rv**2 / t**2 - ell_ * (ell_ + 1) / (rv * t) - 2 * M * (1 - s_**2) / (rv**2 * t)
        assert abs(W2 + pr * W1 + qr * W0) < mp.mpf(10)**(-18) * abs(W0)
print("   change zeta = 1/z; exponents +-2 i m omega (r = 2m), 1 +- s (r = 0), l and -(l+1) (infinity, omega = 0); Frobenius series: OK")

# ----------------------------------------------------------------------------------------------
print("3. irregular singular point at infinity")
lam, mu, P0, P1, Q0, Q1, a1 = sp.symbols('lambda mu p0 p1 q0 q1 a1')
gz = 1 + a1 / z                                   # w = e^{lambda z} z^mu g(z);  L = (e^{lambda z} z^mu)'/(e^{lambda z} z^mu)
L = lam + mu / z
tt = sp.symbols('t')
res = sp.diff(gz, z, 2) + 2 * L * sp.diff(gz, z) + (sp.diff(L, z) + L**2) * gz + (P0 + P1 / z) * (L * gz + sp.diff(gz, z)) + (Q0 + Q1 / z) * gz
res = sp.expand(sp.expand(res).subs(z, 1 / tt))
c0 = sp.simplify(res.coeff(tt, 0))
c1 = sp.simplify(res.coeff(tt, 1))
assert sp.simplify(c0 - (lam**2 + P0 * lam + Q0)) == 0
assert sp.simplify((c1 - ((2 * lam + P0) * mu + P1 * lam + Q1) - a1 * (lam**2 + P0 * lam + Q0))) == 0
# Regge-Wheeler: p = 2m/r^2 + ..., q = omega^2 + 4 m omega^2 / r + ...
assert sp.limit(r**2 * p_r, r, sp.oo) == 2 * m
assert sp.simplify(sp.limit(r * (q_r - w_**2), r, sp.oo) - 4 * m * w_**2) == 0
# equation for g, R = e^{i omega r_*} g(r), and recurrence for g = sum a_n r^{-n}
gf = sp.Function('g')
rs = r + 2 * m * sp.log(r / (2 * m) - 1)
Rg = sp.exp(sp.I * w_ * rs) * gf(r)
lhs = sp.simplify((f * sp.diff(f * sp.diff(Rg, r), r) + (w_**2 - Vs) * Rg) / (f * sp.exp(sp.I * w_ * rs)))
geq = lambda g: f * sp.diff(g, r, 2) + (2 * m / r**2 + 2 * sp.I * w_) * sp.diff(g, r) - (l * (l + 1) / r**2 + 2 * m * (1 - s**2) / r**3) * g
assert sp.simplify(lhs - geq(gf(r))) == 0
NN = 6
a = [sp.Integer(0), sp.Integer(1)]                # a[n+1] = a_n ; a_{-1} = 0
for n in range(0, NN):
    a.append(sp.simplify(((n * (n + 1) - l * (l + 1)) * a[n + 1] - 2 * m * (n**2 - s**2) * a[n]) / (2 * sp.I * w_ * (n + 1))))
gser = sum(a[n + 1] * r**(-n) for n in range(NN + 1))
resid = sp.expand(sp.simplify(geq(gser) * r**(NN + 3)))
assert sp.degree(resid, r) <= 1                   # i.e. residual = O(r^{-N-2})
assert sp.simplify(a[2] - sp.I * l * (l + 1) / (2 * w_)) == 0
# flat case: the series terminates at n = l
af = [sp.Integer(0), sp.Integer(1)]
for n in range(0, 6):
    af.append(sp.simplify(((n * (n + 1) - 6) * af[n + 1]) / (2 * sp.I * w_ * (n + 1))))
assert af[4] == 0 and af[5] == 0 and af[3] != 0
print("   lambda^2 + p0 lambda + q0 = 0, (2 lambda + p0) mu = -(p1 lambda + q1); R^up = e^{i omega r_*} sum a_n r^{-n},")
print("   2 i omega (n+1) a_{n+1} = [n(n+1) - l(l+1)] a_n - 2m (n^2 - s^2) a_{n-1}: OK")

# ----------------------------------------------------------------------------------------------
print("4. scattering coefficients")


def up_series(omega, ell, s, rv, N=12):
    a_ = [0.0, 1.0 + 0j]
    for n in range(0, N):
        a_.append(((n * (n + 1) - ell * (ell + 1)) * a_[n + 1] - 2 * M * (n**2 - s**2) * a_[n]) / (2j * omega * (n + 1)))
    g = sum(a_[n + 1] * rv**(-n) for n in range(N + 1))
    dg = sum(-n * a_[n + 1] * rv**(-n - 1) for n in range(N + 1))
    e = np.exp(1j * omega * tortoise(rv))
    return e * g, e * (dg + 1j * omega * g / (1 - 2 * M / rv))


def scatter(omega, ell, s, rmax=400.0):
    r0 = 2.3
    R0, dR0, _ = R_in(omega, ell, s, r0)
    def rhs(rv, y):
        ff = 1 - 2 * M / rv
        return [y[1], -(2 * M / rv**2 / ff) * y[1] - (omega**2 - V_RW(rv, ell, s)) / ff**2 * y[0]]
    sol = solve_ivp(rhs, (r0, rmax), [R0, dR0], method='DOP853', rtol=1e-12, atol=1e-14)
    Ri, dRi = sol.y[0, -1], sol.y[1, -1]
    Ru, dRu = up_series(omega, ell, s, rmax)
    ff = 1 - 2 * M / rmax
    A_in = ff * (Ri * dRu - Ru * dRi) / (2j * omega)
    A_out = -ff * (Ri * np.conj(dRu) - np.conj(Ru) * dRi) / (2j * omega)
    return A_in, A_out


for omega in (0.2, 0.4, 0.8):
    A_in, A_out = scatter(omega, 2, 2)
    assert abs(abs(A_in)**2 - abs(A_out)**2 - 1) < 1e-7 * abs(A_in)**2
vals = []
for omega in (4.0, 8.0, 16.0):
    A_in, A_out = scatter(omega, 2, 2, rmax=200.0)
    vals.append(abs(A_in - 1) * omega)
    assert abs(abs(A_in)**2 - abs(A_out)**2 - 1) < 1e-6
intV = (2 * 2 * 3 + 1 - 2**2) / (4 * M)           # int V dr_* = [2 l(l+1) + 1 - s^2]/(4m)
assert abs(quad(lambda rv: V_RW(rv, 2, 2) / (1 - 2 * M / rv), 2 * M, np.inf)[0] - intV) < 1e-9
assert abs(vals[2] - intV / 2) < 1e-3 and abs(vals[1] - intV / 2) < 2e-3
# sign and factor i of (e:ode:A_in_Schw) for s = 0, 1, 2; inequalities (e:ode:A_high_freq), (e:ode:A_out_bound)
for (ll, ss) in ((2, 2), (1, 1), (2, 1), (0, 0), (3, 0)):
    iV = (2 * ll * (ll + 1) + 1 - ss**2) / (4 * M)          # = ||V||_1 since V >= 0 for these (l, s)
    assert V_RW(np.linspace(2.0001, 80, 2000), ll, ss).min() >= 0
    for omega in (2.0, 6.0, 16.0):
        A_in, A_out = scatter(omega, ll, ss, rmax=200.0)
        assert abs(A_in - 1 - 1j * iV / (2 * omega)) <= iV / (2 * omega) * (np.exp(iV / omega) - 1)
        assert abs(A_out) <= iV / (2 * omega) * np.exp(iV / omega)
    assert abs(omega * (A_in - 1) - 1j * iV / 2) < 0.05 * iV
# exact formulas A_in = 1 - (1/2i omega) int V phi, A_out = (1/2i omega) int e^{-2 i omega x} V phi
omega = 0.5
X = 300.0
x, V, phi = jost_volterra(omega, 2, 2, X, x_min=-80.0, n=19001)
h = x[1] - x[0]
trap = lambda y: h * (np.sum(y) - 0.5 * (y[0] + y[-1]))
rX = r_of_x(X)
tail = 6 / rX + 2 * M * (1 - 4) / (2 * rX**2)       # int_X^infinity V dx = int_{r(X)}^infinity V/f dr
I1, I2 = trap(V * phi), trap(np.exp(-2j * omega * x) * V * phi)
A_in_v = (1 - I1 / (2j * omega)) / (1 + tail / (2j * omega))     # tail of the integral: phi ~ A_in + oscillating term
A_in, A_out = scatter(omega, 2, 2)
A_out_v = I2 / (2j * omega) / (1 - tail / (2j * omega))
assert abs(A_in_v - A_in) < 5e-4 * abs(A_in) and abs(A_out_v - A_out) < 2e-3 * abs(A_out), (A_in_v, A_in, A_out_v, A_out)
print("   |A_in|^2 - |A_out|^2 = 1;  omega |A_in - 1| = %.4f, %.4f, %.4f for omega = 4, 8, 16 -> (1/2) int V dr_* = %.4f;" % (tuple(vals) + (intV / 2,)))
print("   integral formulas for A_in and A_out: OK")

# ----------------------------------------------------------------------------------------------
print("5. hypergeometric equation")
a_, b_, c_ = sp.symbols('a b c')
A1, A2, B1, B2, G1, G2 = sp.symbols('alpha1 alpha2 beta1 beta2 gamma1 gamma2')
pR = (1 - A1 - A2) / z + (1 - B1 - B2) / (z - 1)
qR = A1 * A2 / z**2 + B1 * B2 / (z - 1)**2 + (G1 * G2 - A1 * A2 - B1 * B2) / (z * (z - 1))
fuchs = {G2: 1 - A1 - A2 - B1 - B2 - G1}
assert sp.simplify(ind(sp.limit(z * pR, z, 0), sp.limit(z**2 * qR, z, 0)) - (al - A1) * (al - A2)) == 0
assert sp.simplify(ind(sp.limit((z - 1) * pR, z, 1), sp.limit((z - 1)**2 * qR, z, 1)) - (al - B1) * (al - B2)) == 0
assert sp.simplify((ind(2 - sp.limit(z * pR, z, sp.oo), sp.limit(z**2 * qR, z, sp.oo)) - (al - G1) * (al - G2)).subs(fuchs)) == 0
# hypergeometric equation = Riemann equation with exponents (0, 1-c), (0, c-a-b), (a, b)
hyp = {A1: 0, A2: 1 - c_, B1: 0, B2: c_ - a_ - b_, G1: a_, G2: b_}
uf = sp.Function('u')
riem = lambda wexpr, sub: sp.diff(wexpr, z, 2) + pR.subs(sub) * sp.diff(wexpr, z) + qR.subs(sub) * wexpr
hyper = lambda uexpr, aa, bb, cc: z * (1 - z) * sp.diff(uexpr, z, 2) + (cc - (aa + bb + 1) * z) * sp.diff(uexpr, z) - aa * bb * uexpr
assert sp.simplify(z * (1 - z) * riem(uf(z), hyp) - hyper(uf(z), a_, b_, c_)) == 0
# w = z^alpha1 (1-z)^beta1 u, with u solution of the hypergeometric equation (a, b, c) = (alpha1+beta1+gamma1, alpha1+beta1+gamma2, 1+alpha1-alpha2)
sub = dict(fuchs)
aa, bb, cc = A1 + B1 + G1, (A1 + B1 + G2).subs(fuchs), 1 + A1 - A2
wexpr = z**A1 * (1 - z)**B1 * uf(z)
lhs = sp.simplify(riem(wexpr, {}).subs(fuchs) * z * (1 - z) / (z**A1 * (1 - z)**B1))
assert sp.simplify(sp.expand(lhs - hyper(uf(z), aa, bb, cc))) == 0
# numerical identities (generic complex parameters, several random sets)
F = mp.hyp2f1
G = mp.gamma
close = lambda u, v, d=18: abs(u - v) < mp.mpf(10)**(-d) * (1 + abs(u))
rng = np.random.default_rng(12345)
rc = lambda: mp.mpc(*[float(v) for v in rng.uniform(-1.3, 1.3, 2)])
hres = lambda wf, aa, bb, cc, zz: zz * (1 - zz) * mp.diff(wf, zz, 2) + (cc - (aa + bb + 1) * zz) * mp.diff(wf, zz) - aa * bb * wf(zz)
for trial in range(8):
    A, B, C = rc(), rc(), rc()
    for zz in (mp.mpf('0.3'), mp.mpf('0.7'), mp.mpc('0.2', '0.4')):
        # bases (e:ode:hyp_basis_0) and (e:ode:hyp_basis_1): residuals of the hypergeometric equation
        for wf in (lambda t: t**(1 - C) * F(A - C + 1, B - C + 1, 2 - C, t),
                   lambda t: F(A, B, A + B - C + 1, 1 - t),
                   lambda t: (1 - t)**(C - A - B) * F(C - A, C - B, C - A - B + 1, 1 - t)):
            assert abs(hres(wf, A, B, C, zz)) < mp.mpf(10)**(-14) * (1 + abs(wf(zz)))
        assert close(F(A, B, C, zz), (1 - zz)**(C - A - B) * F(C - A, C - B, C, zz))            # Euler transformation
        assert close(F(A, B, C, zz), (1 - zz)**(-A) * F(A, C - B, C, zz / (zz - 1)))            # Pfaff transformation
        rhs = G(C) * G(C - A - B) / (G(C - A) * G(C - B)) * F(A, B, A + B - C + 1, 1 - zz) \
            + (1 - zz)**(C - A - B) * G(C) * G(A + B - C) / (G(A) * G(B)) * F(C - A, C - B, C - A - B + 1, 1 - zz)
        assert close(F(A, B, C, zz), rhs)                                                       # (e:ode:connection_1)
    for zz in (mp.mpf('-3'), mp.mpc('0.2', '2.0'), mp.mpc('-1.5', '-4')):                       # Pfaff for |z| >= 1, Re z < 1/2
        assert close(F(A, B, C, zz), (1 - zz)**(-A) * F(A, C - B, C, zz / (zz - 1)), 15)
    for zz in (mp.mpf('-0.4'), mp.mpf('-3'), mp.mpf('-50')):
        rhs = G(C) * G(B - A) / (G(B) * G(C - A)) * (1 - zz)**(-A) * F(A, C - B, A - B + 1, 1 / (1 - zz)) \
            + G(C) * G(A - B) / (G(A) * G(C - B)) * (1 - zz)**(-B) * F(B, C - A, B - A + 1, 1 / (1 - zz))
        assert close(F(A, B, C, zz), rhs, 15)                                                   # (e:ode:connection_inf)
    # Euler integral (Re c > Re b > 0), also outside the unit disc, and Gauss theorem (Re(c - a - b) > 0)
    B2 = mp.mpc(abs(B.real) + 0.8, B.imag / 3)
    C2 = B2 + mp.mpc(abs(C.real) + 0.8, C.imag / 3)
    for zz in (mp.mpf('0.6'), mp.mpc('-2', '1'), mp.mpc('0.3', '-1.7')):
        eul = G(C2) / (G(B2) * G(C2 - B2)) * mp.quad(lambda t: t**(B2 - 1) * (1 - t)**(C2 - B2 - 1) * (1 - zz * t)**(-A), [0, 0.5, 1])
        assert abs(eul - F(A, B2, C2, zz)) < mp.mpf(10)**(-9) * (1 + abs(eul)), abs(eul - F(A, B2, C2, zz))
    C3 = C + mp.mpc(max(0, float((A + B - C).real)) + 0.4, 0)
    assert close(F(A, B, C3, 1), G(C3) * G(C3 - A - B) / (G(C3 - A) * G(C3 - B)), 12)
# polynomial case, 1/Gamma(a) = 0: only the first term of (e:ode:connection_1) survives
assert close(F(-2, mp.mpf('0.7'), mp.mpf('0.4'), mp.mpf('0.3')), G(mp.mpf('0.4')) * G(mp.mpf('1.7')) / (G(mp.mpf('2.4')) * G(mp.mpf('-0.3'))) * F(-2, mp.mpf('0.7'), mp.mpf('-0.7'), mp.mpf('0.7')))
# static Regge-Wheeler solutions R = z^{s+1} F(s-l, s+l+1; 2s+1; z), z = r/2m (polynomials)
for (ll, ss) in ((2, 2), (3, 2), (4, 2), (1, 1), (3, 1), (0, 0), (1, 0), (3, 0)):
    Rst = (r / (2 * m))**(ss + 1) * sp.hyper([ss - ll, ss + ll + 1], [2 * ss + 1], r / (2 * m))
    Rst = sp.expand(sp.hyperexpand(Rst))
    assert sp.Poly(Rst, r).degree() == ll + 1
    Vst = Vs.subs({l: ll, s: ss})
    assert sp.simplify(f * sp.diff(f * sp.diff(Rst, r), r) - Vst * Rst) == 0
assert sp.simplify(sp.hyperexpand((r / (2 * m))**3 * sp.hyper([0, 5], [5], r / (2 * m))) - (r / (2 * m))**3) == 0
print("   Riemann form of p and q, reduction to the hypergeometric equation, Euler integral, Gauss theorem,")
print("   Euler and Pfaff transformations, connection formulas z -> 1 - z and z -> 1/(1 - z): OK")

# ----------------------------------------------------------------------------------------------
print("6. three-term recurrences and continued fractions")


def cfrac(afun, bfun, N, n0=1):
    """-b_n0 / (a_n0 - b_{n0+1} / (a_{n0+1} - ... - b_N / a_N))"""
    v = mp.mpf(0)
    for n in range(N, n0 - 1, -1):
        v = -bfun(n) / (afun(n) + v)
    return v


# y_{n+1} - (5/2) y_n + y_{n-1} = 0: minimal solution 2^{-n}
assert abs(cfrac(lambda n: mp.mpf(-5) / 2, lambda n: mp.mpf(1), 60) - mp.mpf(1) / 2) < mp.mpf(10)**(-25)
# approximants C_N = -p_{N+1}/q_{N+1}
p_, q_ = [mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1)]
for n in range(1, 12):
    p_.append(mp.mpf(5) / 2 * p_[n] - p_[n - 1])
    q_.append(mp.mpf(5) / 2 * q_[n] - q_[n - 1])
for N in range(1, 11):
    assert abs(cfrac(lambda n: mp.mpf(-5) / 2, lambda n: mp.mpf(1), N) + p_[N + 1] / q_[N + 1]) < mp.mpf(10)**(-20)
for n in range(0, 12):
    assert abs(p_[n] - (4 * mp.mpf(2)**(-n) - mp.mpf(2)**n) / 3) < mp.mpf(10)**(-20) and abs(q_[n] - 2 * (mp.mpf(2)**n - mp.mpf(2)**(-n)) / 3) < mp.mpf(10)**(-20)
for N in range(1, 11):
    assert abs(-p_[N + 1] / q_[N + 1] - (1 - mp.mpf(4)**(-N)) / (2 * (1 - mp.mpf(4)**(-N - 1)))) < mp.mpf(10)**(-20)
# Bessel functions: J_{n+1} - (2n/x) J_n + J_{n-1} = 0, J_n minimal
xb = mp.mpf('1.7')
assert abs(cfrac(lambda n: -2 * n / xb, lambda n: mp.mpf(1), 60) - mp.besselj(1, xb) / mp.besselj(0, xb)) < mp.mpf(10)**(-25)
assert abs(cfrac(lambda n: -2 * n / xb, lambda n: mp.mpf(1), 60, n0=4) - mp.besselj(4, xb) / mp.besselj(3, xb)) < mp.mpf(10)**(-25)
# form alpha_n a_{n+1} + beta_n a_n + gamma_n a_{n-1} = 0 with arbitrary normalization of each equation
aln = lambda n: mp.mpf(n + 2)
ben = lambda n: -2 * n / xb * (n + 2)
gan = lambda n: mp.mpf(n + 2)
v = mp.mpf(0)
for n in range(60, 0, -1):          # -gamma_1/(beta_1 - alpha_1 gamma_2/(beta_2 - ...))
    v = -gan(n) / (ben(n) + aln(n) * v) if n > 1 else -gan(1) / (ben(1) + aln(1) * v)
assert abs(v - mp.besselj(1, xb) / mp.besselj(0, xb)) < mp.mpf(10)**(-25)
# forward recurrence is unstable for the minimal solution
y0, y1 = mp.besselj(0, xb), mp.besselj(1, xb)
mp.mp.dps = 15
u0, u1 = mp.mpf(y0), mp.mpf(y1)
for n in range(1, 30):
    u0, u1 = u1, 2 * n / xb * u1 - u0
mp.mp.dps = 30
assert abs(u1 - mp.besselj(30, xb)) > 1e3 * abs(mp.besselj(30, xb))
print("   Pincherle theorem on y_{n+1} - (5/2) y_n + y_{n-1} = 0 and on the Bessel recurrence; Leaver-type form: OK")

# ----------------------------------------------------------------------------------------------
print("7. Liouville-Green approximation")
x_ = sp.symbols('x')
Qx = sp.Function('Q', positive=True)(x_)
W0, D1, D2 = sp.symbols('W0 D1 D2')              # W, dW/dxi, d2W/dxi2 at xi(x), with dxi/dx = sqrt(Q)
q14s = Qx**sp.Rational(-1, 4)
R2 = sp.diff(q14s, x_, 2) * W0 + sp.diff(q14s, x_) * sp.sqrt(Qx) * D1 + sp.diff(q14s * sp.sqrt(Qx), x_) * D1 + q14s * Qx * D2   # d2/dx2 [Q^{-1/4} W(xi(x))]
psi = Qx**sp.Rational(-3, 4) * sp.diff(q14s, x_, 2)
assert sp.simplify(R2 + Qx * q14s * W0 - Qx**sp.Rational(3, 4) * (D2 + (1 + psi) * W0)) == 0     # R'' + Q R
assert sp.simplify(R2 - Qx * q14s * W0 - Qx**sp.Rational(3, 4) * (D2 - (1 - psi) * W0)) == 0     # R'' - Q R


def lg_test(Qnum, sign, xs, x_start, phi_from):
    """Compare the exact solution having the LG behaviour at -infinity with the LG function; returns eps and Phi."""
    xsym = sp.symbols('x', real=True)
    Qe = Qnum(xsym)
    Qa = -Qe if sign < 0 else Qe
    ctrl = sp.lambdify(xsym, sp.Abs(Qa**sp.Rational(-1, 4) * sp.diff(Qa**sp.Rational(-1, 4), xsym, 2)), 'numpy')
    Ql = sp.lambdify(xsym, Qe, 'numpy')
    q14 = lambda t: abs(Ql(t))**(-0.25)
    dq14 = sp.lambdify(xsym, sp.diff(Qa**sp.Rational(-1, 4), xsym), 'numpy')
    phase = lambda t: quad(lambda u: np.sqrt(abs(Ql(u))), x_start, t, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    if sign > 0:      # Q > 0: Q^{-1/4} exp(-i int sqrt(Q))
        LG = lambda t: q14(t) * np.exp(-1j * phase(t))
        dLG = lambda t: (dq14(t) - 1j * np.sqrt(Ql(t)) * q14(t)) * np.exp(-1j * phase(t))
    else:             # Q < 0: |Q|^{-1/4} exp(+int sqrt|Q|)
        LG = lambda t: q14(t) * np.exp(phase(t))
        dLG = lambda t: (dq14(t) + np.sqrt(abs(Ql(t))) * q14(t)) * np.exp(phase(t))
    sol = solve_ivp(lambda t, y: [y[1], -Ql(t) * y[0]], (x_start, xs[-1]), [LG(x_start) + 0j, dLG(x_start) + 0j],
                    method='DOP853', rtol=1e-12, atol=1e-30, t_eval=xs)
    out = []
    for i, t in enumerate(xs):
        eps = sol.y[0, i] / LG(t) - 1
        Phi = quad(ctrl, phi_from, t, epsabs=1e-12, limit=400)[0]
        out.append((abs(eps), Phi))
    return out


for (eps, Phi) in lg_test(lambda t: 9 - 1 / sp.cosh(t)**2, +1, [-1.0, 0.0, 1.0, 4.0], -30.0, -30.0):
    assert 1e-6 < eps <= np.exp(Phi) - 1, (eps, Phi)
for (eps, Phi) in lg_test(lambda t: -(1 + t**2), -1, [-2.0, 0.0, 2.0], -35.0, -np.inf):
    assert 1e-6 < eps <= np.exp(Phi / 2) - 1 + 2e-4, (eps, Phi)     # 2e-4: the integration starts at x = -35, where Phi/2 = 1.5e-4
# connection formula (e:ode:connection_WKB) for Q = x: exact solution 2 sqrt(pi) Ai(-x)
exact = lambda t: 2 * mp.sqrt(mp.pi) * mp.airyai(-t)
tl, tr = mp.mpf(-9), mp.mpf(40)
assert abs(exact(tl) / (abs(tl)**(-0.25) * mp.exp(-mp.mpf(2) / 3 * abs(tl)**1.5)) - 1) < 5e-3
assert abs(exact(tr) - 2 * tr**(-0.25) * mp.cos(mp.mpf(2) / 3 * tr**1.5 - mp.pi / 4)) < 5e-3 * tr**(-0.25)
# integrand of the error-control function for Q = omega^2 - V: |V''|/(4 omega^3) + O(omega^-5)
Vf = sp.Function('V')(x_)
eps_ = sp.symbols('epsilon', positive=True)          # epsilon = 1/omega
ctrl = (1 / eps_**2 - Vf)**sp.Rational(-1, 4) * sp.diff((1 / eps_**2 - Vf)**sp.Rational(-1, 4), x_, 2)
ser = sp.series(sp.simplify(ctrl), eps_, 0, 5).removeO()
assert sp.simplify(ser - eps_**3 * sp.diff(Vf, x_, 2) / 4) == 0
print("   Liouville transformation; error bounds exp(Phi) - 1 (Q > 0) and exp(Phi/2) - 1 (Q < 0) on examples;")
print("   connection formula at a turning point (Airy function); expansion of the control integrand: OK")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
