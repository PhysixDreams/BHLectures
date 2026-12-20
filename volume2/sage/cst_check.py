#!/usr/bin/env python3
"""
Chapter 6 (cst): canonical energy on Schwarzschild; Schwarzschild-anti-de Sitter black hole.

  A. symplectic current of linearized gravity on Schwarzschild for perturbations in the Regge-Wheeler gauge:
     pointwise factorization, odd-odd, even-even and odd-even cases; reduction to the master functions
  B. Schwarzschild-AdS: Einstein equation, surface gravity, master equation of the scalar field, potential
  C. Schwarzschild-AdS: numerical evolution with a reflecting boundary; slow decay due to stable trapping
"""
import time
import numpy as np
import sympy as sp
from sympy.calculus.euler import euler_equations

T0 = time.time()
t, r, th, ph, m, lam = sp.symbols('t r theta phi m lambda', positive=True)
f = 1 - 2 * m / r
X = [t, r, th, ph]
half_ = sp.Rational(1, 2)


def christoffel(g):
    gi = g.inv()
    return gi, [[[sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4)) / 2
                  for c in range(4)] for b in range(4)] for a in range(4)]


print("A. symplectic current on Schwarzschild")
g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
gi, Gam = christoffel(g)


def nabla(h):
    return [[[sp.diff(h[mu, nu], X[d]) - sum(Gam[l][d][mu] * h[l, nu] + Gam[l][d][nu] * h[mu, l] for l in range(4)) for nu in range(4)]
             for mu in range(4)] for d in range(4)]


def P_term(h1, h2, al):
    """P^{al b c d mu nu} h2_{bc} nabla_d h1_{mu nu} (five terms of the definition of P; the metric is diagonal)."""
    D = nabla(h1)
    up = lambda i: gi[i, i]
    tr2 = sum(up(i) * h2[i, i] for i in range(4))
    dtr1 = [sum(up(i) * D[d][i][i] for i in range(4)) for d in range(4)]
    e = sum(up(mu) * up(s_) * h2[mu, s_] * up(al) * D[mu][al][s_] for mu in range(4) for s_ in range(4))
    e -= half_ * sum(up(mu) * up(nu) * h2[mu, nu] * up(al) * D[al][mu][nu] for mu in range(4) for nu in range(4))
    e -= half_ * sum(up(al) * up(l) * h2[al, l] * dtr1[l] for l in range(4))
    e -= half_ * tr2 * sum(up(al) * up(mu) * D[mu][al][mu] for mu in range(4))
    e += half_ * tr2 * up(al) * dtr1[al]
    return e


def w16(h1, h2, al=0):          # 16 pi w^alpha(h1, h2)
    return sp.simplify(P_term(h1, h2, al) - P_term(h2, h1, al))


pt_, pr_, qt_, qr_ = [sp.Function(n)(t, r) for n in ('p_t', 'p_r', 'q_t', 'q_r')]
X1 = [sp.Function('X1t')(th, ph), sp.Function('X1p')(th, ph)]
X2 = [sp.Function('X2t')(th, ph), sp.Function('X2p')(th, ph)]


def h_odd(a, b, Xv):
    h = sp.zeros(4, 4)
    for i, c in ((0, a), (1, b)):
        for A in (0, 1):
            h[i, 2 + A] = h[2 + A, i] = c * Xv[A]
    return h


def h_even(H0, H1, H2, K, Y):
    h = sp.zeros(4, 4)
    h[0, 0] = f * H0 * Y
    h[0, 1] = h[1, 0] = H1 * Y
    h[1, 1] = H2 * Y / f
    h[2, 2] = r**2 * K * Y
    h[3, 3] = r**2 * sp.sin(th)**2 * K * Y
    return h


# odd-odd
wo = w16(h_odd(pt_, pr_, X1), h_odd(qt_, qr_, X2))
dotX = X1[0] * X2[0] + X1[1] * X2[1] / sp.sin(th)**2
cpm = lambda a, b: sp.diff(a, r) - sp.diff(b, t) - 2 * a / r            # = lambda Psi_odd / (2r)
assert sp.simplify(wo - dotX * (pr_ * cpm(qt_, qr_) - qr_ * cpm(pt_, pr_)) / r**2) == 0
print("   odd-odd: 16 pi w^t = (X1.X2) [p_r (d_r q_t - d_t q_r - 2 q_t/r) - (p <-> q)] / r^2: OK")
# even-even
Fn = lambda n: sp.Function(n)(t, r)
ev_a = [Fn(n) for n in ('H0a', 'H1a', 'H2a', 'Ka')]
ev_b = [Fn(n) for n in ('H0b', 'H1b', 'H2b', 'Kb')]
Y1, Y2 = sp.Function('Y1')(th, ph), sp.Function('Y2')(th, ph)
we = w16(h_even(*ev_a, Y1), h_even(*ev_b, Y2))
weven = sp.simplify(we / (Y1 * Y2))
assert not weven.has(th) and not weven.has(ph)
print("   even-even: 16 pi w^t = Y1 Y2 x (function of t, r): OK")
# odd-even: 16 pi w^t = (function of t, r) x X^A d_A Y
wx = w16(h_odd(pt_, pr_, X1), h_even(*ev_b, Y2))
XdY = X1[0] * sp.diff(Y2, th) + X1[1] * sp.diff(Y2, ph) / sp.sin(th)**2                      # X^A d_A Y
divX = sp.diff(sp.sin(th) * X1[0], th) / sp.sin(th) + sp.diff(X1[1], ph) / sp.sin(th)**2      # D_A X^A (vanishes for the harmonics X_A)
wx = sp.expand(wx)
c1 = sp.simplify(wx.coeff(sp.Derivative(Y2, th)) / X1[0])
c2 = sp.simplify(wx.coeff(sp.Derivative(X1[0], th)) / Y2)
assert not c1.has(th) and not c1.has(ph) and not c2.has(th) and not c2.has(ph)
assert sp.simplify(wx - c1 * XdY - c2 * Y2 * divX) == 0
print("   odd-even: 16 pi w^t = c_1(t,r) X^A d_A Y + c_2(t,r) Y D_A X^A: OK")

# reduction of the even-parity symplectic product to the Zerilli function
VZ = f * (lam**2 * (lam + 2) * r**3 + 6 * lam**2 * m * r**2 + 36 * lam * m**2 * r + 72 * m**3) / (r**3 * (lam * r + 6 * m)**2)
A_ = (lam * (lam + 2) * r**2 + 6 * lam * m * r + 24 * m**2) / (2 * r**2 * (lam * r + 6 * m))
B_ = (lam * r**2 - 3 * lam * m * r - 6 * m**2) / ((r - 2 * m) * (lam * r + 6 * m))
a, pa, b, pb = [sp.Function(n)(r) for n in ('a', 'pa', 'b', 'pb')]


def recon(u, pu):
    """Regge-Wheeler-gauge metric functions and their time derivatives from Psi = u, d_t Psi = pu (Zerilli equation used for d_t^2 Psi)."""
    utt = f * sp.diff(f * sp.diff(u, r), r) - VZ * u
    Hc = lambda q: (r - 2 * m) * sp.diff(q, r, 2) + (lam * r**2 - lam * m * r + 6 * m**2) / (r * (lam * r + 6 * m)) * sp.diff(q, r) - r * VZ / (2 * f) * q
    return dict(K=f * sp.diff(u, r) + A_ * u, Kt=f * sp.diff(pu, r) + A_ * pu,
                H1=r * sp.diff(pu, r) + B_ * pu, H1t=r * sp.diff(utt, r) + B_ * utt, H=Hc(u), Ht=Hc(pu))


Fa, Fb = recon(a, pa), recon(b, pb)
e = weven
for nm, key, Fd in (('H0a', 'H', Fa), ('H2a', 'H', Fa), ('H1a', 'H1', Fa), ('Ka', 'K', Fa), ('H0b', 'H', Fb), ('H2b', 'H', Fb), ('H1b', 'H1', Fb), ('Kb', 'K', Fb)):
    fn = Fn(nm)
    e = e.subs(sp.Derivative(fn, t), Fd[key + 't']).subs(sp.Derivative(fn, r), sp.diff(Fd[key], r)).subs(fn, Fd[key])
e = sp.simplify(e)
assert not e.has(t)
c0 = lam * (lam + 2) / (64 * sp.pi)
dens = sp.together(r**2 * e / (16 * sp.pi) - c0 * (b * pa - a * pb) / f)
for q in euler_equations(dens, [a, pa, b, pb], r):
    assert sp.simplify(q.lhs) == 0                  # the density is an exact r-derivative
print("   even: r^2 w^t = [lambda (lambda+2) / 64 pi] (Psi_b d_t Psi_a - Psi_a d_t Psi_b)/f + d_r(...): OK")
# odd: with h_r = r Psi_t/(2f) and CPM function Psi
Pa, Pb = sp.Function('Psi_a')(t, r), sp.Function('Psi_b')(t, r)
odd_red = (r * sp.diff(Pa, t) / (2 * f)) * (lam * Pb / (2 * r)) - (r * sp.diff(Pb, t) / (2 * f)) * (lam * Pa / (2 * r))
assert sp.simplify(odd_red - lam * (Pb * sp.diff(Pa, t) - Pa * sp.diff(Pb, t)) / (4 * f)) == 0
print("   odd: algebra of the substitution Q = lambda Psi/(2r), h_r = r Psi_t/(2f): OK")

# ---------------------------------------------------------------------------------------------- B
print("B. Schwarzschild-AdS")
Lads, mu, ell = sp.symbols('L mu ell', positive=True)
F = 1 - 2 * m / r + r**2 / Lads**2
g = sp.diag(-F, 1 / F, r**2, r**2 * sp.sin(th)**2)
gi, Gam = christoffel(g)


def ricci(b_, d_):
    e_ = 0
    for a_ in range(4):
        e_ += sp.diff(Gam[a_][b_][d_], X[a_]) - sp.diff(Gam[a_][b_][a_], X[d_])
        for l in range(4):
            e_ += Gam[a_][a_][l] * Gam[l][b_][d_] - Gam[a_][d_][l] * Gam[l][b_][a_]
    return e_


for i in range(4):
    for j in range(i, 4):
        assert sp.simplify(ricci(i, j) + 3 / Lads**2 * g[i, j]) == 0
rp = sp.symbols('r_p', positive=True)
m_of = (rp + rp**3 / Lads**2) / 2
assert sp.simplify(F.subs(m, m_of).subs(r, rp)) == 0
assert sp.simplify(sp.diff(F, r).subs(m, m_of).subs(r, rp) / 2 - (Lads**2 + 3 * rp**2) / (2 * Lads**2 * rp)) == 0
assert sp.simplify(sp.diff(r * F, r) - (1 + 3 * r**2 / Lads**2)) == 0                 # r F is increasing: a single horizon
# Klein-Gordon operator on Phi = psi(t, r) Y / r, with Delta_S2 Y = -l(l+1) Y
psi = sp.Function('psi')(t, r)
Phi = psi / r
box = -sp.diff(Phi, t, 2) / F + sp.diff(r**2 * F * sp.diff(Phi, r), r) / r**2 - ell * (ell + 1) * Phi / r**2
Vgen = F * (ell * (ell + 1) / r**2 + sp.diff(F, r) / r + mu**2)
master = -sp.diff(psi, t, 2) + F * sp.diff(F * sp.diff(psi, r), r) - Vgen * psi
assert sp.simplify(r * F * (box - mu**2 * Phi) - master) == 0
assert sp.simplify(Vgen.subs(mu**2, -2 / Lads**2) - F * (ell * (ell + 1) / r**2 + 2 * m / r**3)) == 0
assert sp.simplify(sp.diff(F / r**2, r) - (6 * m - 2 * r) / r**4) == 0
assert sp.simplify((F / r**2).subs(r, 3 * m) - (1 / (27 * m**2) + 1 / Lads**2)) == 0
# red-shift identity with F
u_, v_ = sp.symbols('u v')
rf = sp.Function('r')(u_, v_)
pf = sp.Function('psi')(u_, v_)
Ff = sp.Function('F')(rf)
Vf = sp.Function('V')(rf)
Lam = -2 * sp.diff(pf, u_) / Ff
dLam = sp.diff(Lam, v_).subs(sp.Derivative(rf, v_), Ff / 2).subs(sp.Derivative(pf, u_, v_), -Vf * pf / 4)
assert sp.simplify(dLam + sp.Derivative(Ff, rf) / 2 * Lam - Vf * pf / (2 * Ff)) == 0
print("   Ric = -(3/L^2) g; kappa = (L^2 + 3 r_+^2)/(2 L^2 r_+); master equation; conformal mass; F/r^2; red-shift identity: OK")

# ---------------------------------------------------------------------------------------------- C
print("C. Schwarzschild-AdS, numerical evolution (m = 1, L = 10, Dirichlet condition at infinity)")
M, LL = 1.0, 10.0
rplus = float(sp.nsolve((r**3 / LL**2 + r - 2 * M), r, 1.9))
kappa = (LL**2 + 3 * rplus**2) / (2 * LL**2 * rplus)
# x(r) = - int_r^infty dr'/F on a grid r = r_+ + exp(s)
s_ = np.linspace(-60.0, np.log(1e9), 500001)
rg = rplus + np.exp(s_)
# F = (r - r_+) (r^2 + r r_+ + r_+^2 + L^2) / (L^2 r), written in terms of delta = r - r_+ = exp(s) to avoid cancellations
Fd = lambda dl: dl * ((rplus + dl)**2 + (rplus + dl) * rplus + rplus**2 + LL**2) / (LL**2 * (rplus + dl))
assert abs(Fd(1.0) - (1 - 2 * M / (rplus + 1) + (rplus + 1)**2 / LL**2)) < 1e-12
integrand = np.exp(s_) / Fd(np.exp(s_))
xg_r = -(np.cumsum((integrand[::-1][1:] + integrand[::-1][:-1]) / 2 * np.diff(s_)))[::-1]
xg_r = np.append(xg_r, 0.0) - LL**2 / rg[-1]                       # tail: int_R^infty dr/F ~ L^2/R
h = 0.02
xmin = -90.0
xs = np.arange(xmin, 0.0 + h / 2, h)
xs[-1] = 0.0
ss = np.interp(xs, xg_r, s_)
rs = rplus + np.exp(ss)
Fs = Fd(np.exp(ss))
x3m = np.interp(3 * M, rg, xg_r)
assert abs(np.interp(-50.0, xg_r, s_) - np.interp(-51.0, xg_r, s_) - 2 * kappa) < 1e-6   # r - r_+ ~ exp(2 kappa x)
well = xs >= x3m
rates, fracs = {}, {}
for ell_ in (1, 2, 3, 4, 5):
    Vx = Fs * (ell_ * (ell_ + 1) / rs**2 + 2 * M / rs**3)
    Vx[-1] = ell_ * (ell_ + 1) / LL**2
    assert Vx.min() > 0 and abs(Vx[-2] - Vx[-1]) < 1e-2 * Vx[-1]
    vs_ = 2 * xs / x3m - 1
    psi0 = np.where(np.abs(vs_) < 1, np.exp(1 - 1 / np.maximum(1 - vs_**2, 1e-300)), 0.0)        # C^infinity bump supported in the well 3m <= r
    psi0[-1] = 0.0
    psi1 = np.zeros_like(xs)
    old = psi0.copy()
    d2 = np.zeros_like(xs)
    d2[1:-1] = (psi0[2:] - 2 * psi0[1:-1] + psi0[:-2]) / h**2
    cur = psi0 + 0.5 * h**2 * (d2 - Vx * psi0)
    cur[-1] = 0.0
    T = 3005.0
    n_t = int(T / h)
    ts, Ew, Etot = [], [], []
    for n in range(1, n_t):
        new = np.empty_like(cur)
        new[1:-1] = (cur[2:] + cur[:-2]) * (1 - 0.5 * h**2 * Vx[1:-1]) - old[1:-1]
        new[0] = cur[1]                      # outgoing condition towards the horizon (V is negligible at x = -90)
        new[-1] = 0.0                        # Dirichlet condition at infinity
        if n % 250 == 0:
            p_t = (new - old) / (2 * h)
            p_x = np.gradient(cur, h)
            dens = 0.5 * (p_t**2 + p_x**2 + Vx * cur**2)
            ts.append(round(n * h, 6))
            Ew.append(h * np.sum(dens[well]))
            Etot.append(h * np.sum(dens))
        old, cur = cur, new
    ts, Ew, Etot = np.array(ts), np.array(Ew), np.array(Etot)
    incr = np.max(np.diff(Etot) / Etot[:-1])
    assert incr <= 2e-3, incr                                        # the energy can only leave through the horizon (up to discretization errors)
    sel = (ts > 1500) & (Ew > 1e-25)
    gam = -np.polyfit(ts[sel], np.log(Ew[sel]), 1)[0] if sel.sum() > 10 else np.nan
    rates[ell_] = gam
    fracs[ell_] = (Ew[np.argmin(np.abs(ts - 1000))] / Etot[0], Ew[-1] / Etot[0])
    print("   l = %d: energy left in the well (3m < r) at t = 1000, 3000: %.3e, %.3e of the initial energy; fitted rate d ln E/dt = -%.3e"
          % (ell_, Ew[np.argmin(np.abs(ts - 1000))] / Etot[0], Ew[-1] / Etot[0], gam))
assert all(fracs[l + 1][1] > fracs[l][1] for l in (1, 2, 3, 4)) and rates[5] < rates[1] / 100 and rates[4] < rates[1] / 100
import os
gen = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')
def sci(v):
    e_ = int(np.floor(np.log10(v)))
    return "%.1f\\times 10^{%d}" % (v / 10**e_, e_)
with open(os.path.join(gen, 'cst_table.tex'), 'w') as fo:
    for l_ in (1, 2, 3, 4, 5):
        f1, f3 = fracs[l_]
        fo.write("$%d$ & $%s$ & $%s$ & $%s$ \\\\\n" % (l_, ("%.3f" % f1) if f1 > 1e-2 else sci(f1), ("%.3f" % f3) if f3 > 1e-2 else sci(f3), sci(rates[l_])))
    fo.write("\\hline%\n")
with open(os.path.join(gen, 'cst_potential.tex'), 'w') as fo:
    selx = (xs >= -30.0)
    for l_, style in ((1, 'thin'), (5, 'very thick')):
        Vx = Fs * (l_ * (l_ + 1) / rs**2 + 2 * M / rs**3)
        Vx[-1] = l_ * (l_ + 1) / LL**2
        pts = " -- ".join("(%.2f,%.4f)" % (xx, vv) for xx, vv in zip(xs[selx][::25], (Vx / Vx.max())[selx][::25]))
        fo.write("\\draw[%s] %s -- (0,%.4f);\n" % (style, pts, Vx[-1] / Vx.max()))
print("   x(3m) = %.3f, r_+ = %.5f, kappa = %.5f" % (x3m, rplus, kappa))
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
