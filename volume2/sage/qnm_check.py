#!/usr/bin/env python3
"""
Chapter 4 (qnm), first part: quasinormal modes of the Schwarzschild black hole -- checks and tables.

  1. Laplace transform of the wave equation; Wronskian identity for the Chandrasekhar transformation
  2. Poschl-Teller potential: hypergeometric form, quasinormal frequencies
  3. Leaver's method: equation for y(u), recurrence coefficients, asymptotics of the coefficients,
     quasinormal frequencies from the continued fraction, comparison with published values
  4. independent computation: zero of the Wronskian of R^in (Frobenius series at the horizon) and
     R^up (continued along a path of complex r)
  5. inverted harmonic oscillator; Schutz-Will formula; eikonal limit and photon sphere
Writes the LaTeX table gen/qnm_table.tex (frequencies in units of 1/m).
"""
import os, time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

T0 = time.time()
mp.mp.dps = 25
HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------------------------
print("1. Laplace transform, Wronskian identity")
t, x, om = sp.symbols('t x omega')
# int_0^infty e^{i w t} psi_tt dt = -psi_1 + i w psi_0 - w^2 psihat, tested on psi = e^{-k t} (Im w > 0 simulated by w = i c)
k, c = sp.symbols('k c', positive=True)
psi = sp.exp(-k * t)
w_ = sp.I * c
lhs = sp.integrate(sp.exp(sp.I * w_ * t) * sp.diff(psi, t, 2), (t, 0, sp.oo))
hat = sp.integrate(sp.exp(sp.I * w_ * t) * psi, (t, 0, sp.oo))
assert sp.simplify(lhs - (-sp.diff(psi, t).subs(t, 0) + sp.I * w_ * psi.subs(t, 0) - w_**2 * hat)) == 0
# Wr[C_+ R1, C_+ R2] = (beta^2 + omega^2) Wr[R1, R2] for solutions of R'' = (V - omega^2) R, V = W^2 - W' - beta^2
Wf, be = sp.Function('W')(x), sp.symbols('beta')
R1, R2, D1, D2 = sp.symbols('R1 R2 D1 D2')        # values and first derivatives
Vx = Wf**2 - sp.diff(Wf, x) - be**2
C = lambda R, D: D + Wf * R
dC = lambda R, D: (Vx - om**2) * R + sp.diff(Wf, x) * R + Wf * D
assert sp.expand(C(R1, D1) * dC(R2, D2) - C(R2, D2) * dC(R1, D1) - (be**2 + om**2) * (R1 * D2 - R2 * D1)) == 0
print("   OK")

# ----------------------------------------------------------------------------------------------
print("2. Poschl-Teller potential")
al, V0, xi = sp.symbols('alpha V_0 xi', positive=True)
# xi = 1/(1 + e^{-2 alpha x}): sech^2(alpha x) = 4 xi (1 - xi), d/dx = 2 alpha xi (1 - xi) d/dxi
xs = sp.symbols('x', real=True)
xi_x = 1 / (1 + sp.exp(-2 * al * xs))
assert sp.simplify(1 / sp.cosh(al * xs)**2 - 4 * xi_x * (1 - xi_x)) == 0
assert sp.simplify(sp.diff(xi_x, xs) - 2 * al * xi_x * (1 - xi_x)) == 0
a_, b_, c_ = sp.symbols('a b c')
rho_ = -sp.I * om / (2 * al)
U0, U1, U2 = sp.symbols('U0 U1 U2')               # u, u', u'' ; R = xi^rho (1 - xi)^rho u(xi)
Lg = rho_ / xi - rho_ / (1 - xi)                  # logarithmic derivative of the prefactor
Rx1 = Lg * U0 + U1                                # (dR/dxi)/prefactor
Rx2 = (sp.diff(Lg, xi) + Lg**2) * U0 + 2 * Lg * U1 + U2
g_ = 2 * al * xi * (1 - xi)                       # d/dx = g d/dxi
eqPT = g_**2 * Rx2 + g_ * sp.diff(g_, xi) * Rx1 + (om**2 - 4 * V0 * xi * (1 - xi)) * U0
g1 = sp.Rational(1, 2) + sp.I * sp.sqrt(V0 / al**2 - sp.Rational(1, 4))
g2 = sp.Rational(1, 2) - sp.I * sp.sqrt(V0 / al**2 - sp.Rational(1, 4))
aa, bb, cc = -sp.I * om / al + g1, -sp.I * om / al + g2, 1 - sp.I * om / al
hyp = xi * (1 - xi) * U2 + (cc - (aa + bb + 1) * xi) * U1 - aa * bb * U0
assert sp.simplify(sp.expand(eqPT / (4 * al**2 * xi * (1 - xi)) - hyp)) == 0
assert sp.simplify(cc - aa - bb - sp.I * om / al) == 0
# quasinormal frequencies: a = -n  <=>  omega = sqrt(V0 - alpha^2/4) - i alpha (n + 1/2); the solution is then
# purely outgoing at both ends (numerical check of the equation and of the asymptotic behaviour)
V0n, aln = mp.mpf('1.3'), mp.mpf('0.7')
for n in range(4):
    for sgn in (1, -1):
        w = sgn * mp.sqrt(V0n - aln**2 / 4) - 1j * aln * (n + mp.mpf(1) / 2)
        A = -1j * w / aln + mp.mpf(1) / 2 + sgn * 1j * mp.sqrt(V0n / aln**2 - mp.mpf(1) / 4)
        B = -1j * w / aln + mp.mpf(1) / 2 - sgn * 1j * mp.sqrt(V0n / aln**2 - mp.mpf(1) / 4)
        Cc = 1 - 1j * w / aln
        assert abs(A + n) < mp.mpf(10)**(-25)
        Rn = lambda xv: (lambda z: z**(-1j * w / (2 * aln)) * (1 - z)**(-1j * w / (2 * aln)) * mp.hyp2f1(A, B, Cc, z))(1 / (1 + mp.exp(-2 * aln * xv)))
        for xv in (mp.mpf('-1.1'), mp.mpf('0.4')):
            assert abs(mp.diff(Rn, xv, 2) + (w**2 - V0n / mp.cosh(aln * xv)**2) * Rn(xv)) < mp.mpf(10)**(-12) * abs(Rn(xv))
        # outgoing at +infinity: R' / R -> + i omega ; ingoing at -infinity: R'/R -> - i omega
        assert abs(mp.diff(Rn, 10) / Rn(10) - 1j * w) < mp.mpf(10)**(-4) and abs(mp.diff(Rn, -10) / Rn(-10) + 1j * w) < mp.mpf(10)**(-4)
# A_in = Gamma(c) Gamma(a+b-c)/(Gamma(a) Gamma(b)), A_out = Gamma(c) Gamma(c-a-b)/(Gamma(c-a) Gamma(c-b)): flux identity for real omega,
# and comparison with the asymptotic behaviour of R^in at large x
nu_ = mp.sqrt(V0n / aln**2 - mp.mpf(1) / 4)
for w in (mp.mpf('0.4'), mp.mpf('1.1'), mp.mpf('-2.3')):
    A, B, Cc = mp.mpf(1) / 2 - 1j * w / aln + 1j * nu_, mp.mpf(1) / 2 - 1j * w / aln - 1j * nu_, 1 - 1j * w / aln
    A_in = mp.gamma(Cc) * mp.gamma(A + B - Cc) / (mp.gamma(A) * mp.gamma(B))
    A_out = mp.gamma(Cc) * mp.gamma(Cc - A - B) / (mp.gamma(Cc - A) * mp.gamma(Cc - B))
    assert abs(abs(A_in)**2 - abs(A_out)**2 - 1) < mp.mpf(10)**(-20)
    assert abs(A_in - mp.gamma(1 - 1j * w / aln) * mp.gamma(-1j * w / aln) / (mp.gamma(A) * mp.gamma(B))) < mp.mpf(10)**(-20)
    Rin = lambda xv: (lambda z: (z * (1 - z))**(-1j * w / (2 * aln)) * mp.hyp2f1(A, B, Cc, z))(1 / (1 + mp.exp(-2 * aln * xv)))
    xv = mp.mpf(20)
    assert abs(Rin(xv) - A_in * mp.exp(-1j * w * xv) - A_out * mp.exp(1j * w * xv)) < mp.mpf(10)**(-8) * abs(A_in)
    assert abs(Rin(-xv) - mp.exp(1j * w * xv)) < mp.mpf(10)**(-8)
print("   reduction to the hypergeometric equation; omega_n = +-sqrt(V0 - alpha^2/4) - i alpha (n + 1/2): OK")

# ----------------------------------------------------------------------------------------------
print("3. Leaver's method")
r, rho, l, s, u, n = sp.symbols('r rho ell s u n')
half = sp.Rational(1, 2)                    # units 2m = 1; rho = -2 i m omega
wL = sp.I * rho
fL = 1 - 1 / r
VL = fL * (l * (l + 1) / r**2 + (1 - s**2) / r**3)
Llog = rho / (r - 1) - 2 * rho / r - rho           # chi'/chi, chi = (r-1)^rho r^(-2 rho) e^{-rho (r-1)}
up, Y0, Y1, Y2 = sp.diff((r - 1) / r, r), *sp.symbols('Y0 Y1 Y2')
upp = sp.diff(up, r)
Rp = Llog * Y0 + up * Y1
Rpp = (sp.diff(Llog, r) + Llog**2) * Y0 + (2 * Llog * up + upp) * Y1 + up**2 * Y2
eq = fL**2 * Rpp + fL * sp.diff(fL, r) * Rp + (wL**2 - VL) * Y0
eq = sp.simplify(eq.subs(r, 1 / (1 - u)) / ((1 - u)**4 * u)) * (1 - u)**2
target = u * (1 - u)**2 * Y2 + ((2 * rho + 1) - (8 * rho + 4) * u + (4 * rho + 3) * u**2) * Y1 \
    - (l * (l + 1) + 8 * rho**2 + 4 * rho + 1 - s**2 - ((2 * rho + 1)**2 - s**2) * u) * Y0
assert sp.simplify(eq - target) == 0
alpha_n = lambda n_: (n_ + 1) * (n_ + 2 * rho + 1)
beta_n = lambda n_: -(2 * n_**2 + (8 * rho + 2) * n_ + 8 * rho**2 + 4 * rho + l * (l + 1) + 1 - s**2)
gamma_n = lambda n_: (n_ + 2 * rho)**2 - s**2
# coefficient of u^n in the equation for y = sum a_n u^n
an1, an0, anm = sp.symbols('a_np1 a_n a_nm1')
coef = (n + 1) * n * an1 - 2 * n * (n - 1) * an0 + (n - 1) * (n - 2) * anm \
    + (2 * rho + 1) * (n + 1) * an1 - (8 * rho + 4) * n * an0 + (4 * rho + 3) * (n - 1) * anm \
    - (l * (l + 1) + 8 * rho**2 + 4 * rho + 1 - s**2) * an0 + ((2 * rho + 1)**2 - s**2) * anm
assert sp.expand(coef - (alpha_n(n) * an1 + beta_n(n) * an0 + gamma_n(n) * anm)) == 0
# direct check: truncated series in the ODE
NN = 7
acoef = [sp.Integer(1), sp.simplify(-beta_n(0) / alpha_n(0))]
for j in range(1, NN):
    acoef.append(sp.simplify(-(beta_n(j) * acoef[j] + gamma_n(j) * acoef[j - 1]) / alpha_n(j)))
yser = sum(acoef[j] * u**j for j in range(NN + 1))
res = sp.expand(sp.simplify(target.subs({Y0: yser, Y1: sp.diff(yser, u), Y2: sp.diff(yser, u, 2)})))
assert all(sp.simplify(res.coeff(u, j)) == 0 for j in range(NN))
# asymptotics a_{n+1}/a_n = 1 + c1 n^{-1/2} + c2 n^{-1} + ...: c1^2 = 2 rho, c2 = 2 rho - 3/4
eps, c1, c2, c3 = sp.symbols('epsilon c1 c2 c3')          # epsilon = n^{-1/2}
nn = 1 / eps**2
ratio = lambda e: 1 + c1 * e + c2 * e**2 + c3 * e**3
e_prev = eps / sp.sqrt(1 - eps**2)                          # (n-1)^{-1/2}
expr = (alpha_n(nn) * ratio(eps) + beta_n(nn) + gamma_n(nn) / ratio(e_prev)) * eps**4
ser = sp.series(expr, eps, 0, 4).removeO()
assert sp.simplify(ser.coeff(eps, 0)) == 0 and sp.simplify(ser.coeff(eps, 1)) == 0
assert sp.simplify(ser.coeff(eps, 2) - (c1**2 - 2 * rho)) == 0
assert sp.simplify(ser.coeff(eps, 3) + c1 * (2 * c1**2 - 4 * c2 + 4 * rho - 3) / 2) == 0     # with c1^2 = 2 rho: c2 = 2 rho - 3/4
assert sp.simplify((2 * c1**2 - 4 * c2 + 4 * rho - 3).subs({c2: 2 * rho - sp.Rational(3, 4)}) - 2 * (c1**2 - 2 * rho)) == 0


def leaver_cf(w2, ell, spin, N=500):
    """Left-hand side of the continued-fraction equation; w2 = 2 m omega."""
    rh = -1j * mp.mpc(w2)
    A = lambda j: (j + 1) * (j + 2 * rh + 1)
    B = lambda j: -(2 * j**2 + (8 * rh + 2) * j + 8 * rh**2 + 4 * rh + ell * (ell + 1) + 1 - spin**2)
    Gm = lambda j: (j + 2 * rh)**2 - spin**2
    sq = mp.sqrt(2 * rh)
    if sq.real < 0:
        sq = -sq
    ratio_tail = 1 - sq / mp.sqrt(N) + (2 * rh - mp.mpf(3) / 4) / N        # a_{N+1}/a_N for the minimal solution
    q = ratio_tail
    for j in range(N, 0, -1):                 # q_j = a_j/a_{j-1} = -gamma_j / (beta_j + alpha_j q_{j+1})
        q = -Gm(j) / (B(j) + A(j) * q)
    return B(0) + A(0) * q                    # = beta_0 - alpha_0 gamma_1/(beta_1 - alpha_1 gamma_2/(...))


def leaver_cf_inv(w2, ell, spin, inv, N=500):
    """Same equation after 'inv' inversions (same roots, better conditioned for the overtone number n = inv):
    beta_inv - alpha_{inv-1} gamma_inv/(beta_{inv-1} - ... - alpha_0 gamma_1/beta_0) - alpha_inv gamma_{inv+1}/(beta_{inv+1} - ...) = 0."""
    rh = -1j * mp.mpc(w2)
    A = lambda j: (j + 1) * (j + 2 * rh + 1)
    B = lambda j: -(2 * j**2 + (8 * rh + 2) * j + 8 * rh**2 + 4 * rh + ell * (ell + 1) + 1 - spin**2)
    Gm = lambda j: (j + 2 * rh)**2 - spin**2
    sq = mp.sqrt(2 * rh)
    if sq.real < 0:
        sq = -sq
    q = 1 - sq / mp.sqrt(N) + (2 * rh - mp.mpf(3) / 4) / N
    for j in range(N, inv, -1):               # q = a_{inv+1}/a_inv from above
        q = -Gm(j) / (B(j) + A(j) * q)
    d = B(0)                                  # finite fraction from below: d_j = beta_j - alpha_{j-1} gamma_j / d_{j-1}
    for j in range(1, inv + 1):
        d = B(j) - A(j - 1) * Gm(j) / d
    return d + A(inv) * q


def qnm(ell, spin, guess, inv=0):
    g = mp.mpc(guess)
    w2 = mp.findroot(lambda z: leaver_cf_inv(z, ell, spin, inv), (g, g * (1 + mp.mpf('0.0005'))), solver='secant', tol=1e-18, maxsteps=80)
    assert abs(leaver_cf(w2, ell, spin)) < 1e-9 * (1 + abs(leaver_cf(w2 * 1.01, ell, spin)))      # root of the original equation as well
    return w2


# reference values of 2 m omega from the literature (Leaver 1985 for s = 2; review of Berti, Cardoso & Starinets 2009),
# entered from memory by the author of this script: the agreement below is therefore a check of both
PUBLISHED = {(2, 2, 0): 0.747343 - 0.177925j, (2, 2, 1): 0.693422 - 0.547830j, (2, 2, 2): 0.602107 - 0.956554j,
             (2, 2, 3): 0.503010 - 1.410296j, (2, 3, 0): 1.198887 - 0.185406j, (2, 3, 1): 1.165288 - 0.562596j,
             (2, 4, 0): 1.618357 - 0.188328j,
             (0, 0, 0): 0.220910 - 0.209791j, (0, 1, 0): 0.585872 - 0.195320j, (0, 2, 0): 0.967288 - 0.193518j,
             (1, 1, 0): 0.496527 - 0.184975j, (1, 2, 0): 0.915191 - 0.190009j}
QNM = {}
for (spin, ell, nov), val in PUBLISHED.items():
    w2 = qnm(ell, spin, val, nov)
    assert abs(w2 - val) < 1e-6, (spin, ell, nov, w2)
    QNM[(spin, ell, nov)] = w2
# the result does not depend on the truncation order nor on the treatment of the tail
w2 = QNM[(2, 2, 0)]
assert abs(leaver_cf(w2, 2, 2, N=6000)) < 1e-9 and abs(leaver_cf(w2, 2, 2, N=300)) < 1e-7
# more modes for the table: seeds (published values) for the lowest l, then tracking in l at fixed overtone number
SEEDS = {(0, 0, 1): 0.172234 - 0.696105j, (0, 0, 2): 0.151484 - 1.202157j, (0, 1, 1): 0.528897 - 0.612515j, (0, 1, 2): 0.459079 - 1.080267j,
         (1, 1, 1): 0.429031 - 0.587335j, (1, 1, 2): 0.349547 - 1.050375j}
for key, val in SEEDS.items():
    QNM[key] = qnm(key[1], key[0], val, key[2])
    assert abs(QNM[key] - val) < 1e-6, (key, QNM[key])
for spin in (0, 1, 2):
    for nov in range(3):
        for ell in range(spin + 1, 5):
            if (spin, ell, nov) not in QNM:
                step = QNM[(spin, ell - 1, nov)] - QNM[(spin, ell - 2, nov)] if ell - 2 >= spin else mp.mpc(0.42 + 0.05 * nov, 0.02 * nov)
                QNM[(spin, ell, nov)] = qnm(ell, spin, QNM[(spin, ell - 1, nov)] + step, nov)
            # overtone label: Im(2 m omega_n) is close to -(n + 1/2) * 0.385 for l >= 2
            if ell >= 2:
                assert abs(QNM[(spin, ell, nov)].imag + (nov + 0.5) * 0.3849) < 0.06 * (nov + 1), (spin, ell, nov, QNM[(spin, ell, nov)])
                assert abs(QNM[(spin, ell, nov)].real - QNM[(spin, ell - 1, nov)].real - 0.385) < 0.12, (spin, ell, nov)
# sanity: all in the lower half-plane, damping increasing with n, and distinct
for (spin, ell, nov), w2 in QNM.items():
    assert w2.imag < 0 and w2.real > 0
    if nov > 0:
        assert w2.imag < QNM[(spin, ell, nov - 1)].imag - 0.2
print("   equation for y(u), recurrence coefficients, asymptotics of a_n; %d frequencies, 12 compared with published values: OK" % len(QNM))
print("   l = s = 2: m omega = %s, %s" % (mp.nstr(QNM[(2, 2, 0)] / 2, 9), mp.nstr(QNM[(2, 2, 1)] / 2, 9)))

# ----------------------------------------------------------------------------------------------
print("4. independent computation from the Wronskian of R^in and R^up (complex path in r), m = 1")
M = 1.0


def frob_in(omega, ell, spin, rv, N=120):
    """R^in and dR^in/dr at real r in (2M, 4M), up to a constant factor (Frobenius series at r = 2M)."""
    w = mp.mpc(omega)
    tp = lambda t_: 2 * M / (t_ + 2 * M)
    tq = lambda t_: w**2 * (t_ + 2 * M)**2 - t_ * (ell * (ell + 1) / (t_ + 2 * M) + 2 * M * (1 - spin**2) / (t_ + 2 * M)**2)
    pc, qc = mp.taylor(tp, 0, N), mp.taylor(tq, 0, N)
    al_ = -2j * M * w
    a = [mp.mpc(1)]
    for j in range(1, N + 1):
        ind = j * (j + 2 * al_)
        a.append(-sum(((al_ + k_) * pc[j - k_] + qc[j - k_]) * a[k_] for k_ in range(j)) / ind)
    t_ = mp.mpf(rv) - 2 * M
    R = sum(a[j] * t_**(j + al_) for j in range(N + 1))
    dR = sum((j + al_) * a[j] * t_**(j + al_ - 1) for j in range(N + 1))
    return complex(R), complex(dR)


def up_on_path(omega, ell, spin, r_end, Lpath=70.0, NS=30):
    """R^up and dR^up/dr at r_end, continued from r_end + i Lpath, where the asymptotic series is used."""
    a = [0.0, 1.0 + 0j]
    for j in range(0, NS):
        a.append(((j * (j + 1) - ell * (ell + 1)) * a[j + 1] - 2 * M * (j**2 - spin**2) * a[j]) / (2j * omega * (j + 1)))
    r0 = r_end + 1j * Lpath
    g = sum(a[j + 1] * r0**(-j) for j in range(NS + 1))
    dg = sum(-j * a[j + 1] * r0**(-j - 1) for j in range(NS + 1))
    rs = r0 + 2 * M * np.log(r0 / (2 * M) - 1)
    e = np.exp(1j * omega * rs)
    y0 = [e * g, e * (dg + 1j * omega * g / (1 - 2 * M / r0))]

    def rhs(sg, y):                       # r = r_end + i (Lpath - sg), dr/dsg = -i
        rv = r_end + 1j * (Lpath - sg)
        ff = 1 - 2 * M / rv
        return [-1j * y[1], 1j * ((2 * M / rv**2 / ff) * y[1] + (omega**2 - (ff * (ell * (ell + 1) / rv**2 + 2 * M * (1 - spin**2) / rv**3))) / ff**2 * y[0])]
    sol = solve_ivp(rhs, (0.0, Lpath), y0, method='DOP853', rtol=1e-12, atol=1e-200)
    return sol.y[0, -1], sol.y[1, -1]


def wronskian(omega, ell, spin, r_m=3.0):
    Ri, dRi = frob_in(omega, ell, spin, r_m)
    Ru, dRu = up_on_path(omega, ell, spin, r_m)
    return (Ri * dRu - Ru * dRi) / (abs(Ri) * abs(Ru))


# (a) for real omega the continued R^up coincides with the Jost solution: |A_in|^2 - |A_out|^2 = 1
for omega in (0.3, 0.6):
    Ri, dRi = frob_in(omega, 2, 2, 3.0)
    Ru, dRu = up_on_path(omega, 2, 2, 3.0)
    ff = 1 - 2 * M / 3.0
    # normalization of R^in: e^{i omega r_*} R -> 1, i.e. multiply the Frobenius series by (2M)^{2 i M omega} e^{-2 i M omega}
    norm = (2 * M)**(2j * M * omega) * np.exp(-2j * M * omega)
    A_in = norm * ff * (Ri * dRu - Ru * dRi) / (2j * omega)
    A_out = -norm * ff * (Ri * np.conj(dRu) - np.conj(Ru) * dRi) / (2j * omega)
    assert abs(abs(A_in)**2 - abs(A_out)**2 - 1) < 1e-7 * abs(A_in)**2
# (b) zeros of the Wronskian = quasinormal frequencies
for key in ((2, 2, 0), (2, 2, 1), (2, 3, 0), (0, 0, 0), (1, 1, 0), (0, 2, 1)):
    spin, ell, nov = key
    wl = complex(QNM[key]) / (2 * M)
    wz = complex(mp.findroot(lambda w: wronskian(complex(w), ell, spin), (mp.mpc(wl * (1 + 0.004j)), mp.mpc(wl) + 0.002, mp.mpc(wl) - 0.002j), solver='muller', tol=1e-9, maxsteps=40))
    assert abs(wz - wl) < 2e-7, (key, wz, wl)
# (c) normalization of Leaver's series: R^in = (2 m e)^rho (r-2m)^rho r^(-2 rho) e^{-rho (r-2m)/2m} sum a_k u^k
#     against the Jost-normalized Frobenius series, at r = 2.9 m
def leaver_sum(omega, ell, spin, rv, K=4000):
    rh = -2j * M * mp.mpc(omega)
    A = lambda j: (j + 1) * (j + 2 * rh + 1)
    B = lambda j: -(2 * j**2 + (8 * rh + 2) * j + 8 * rh**2 + 4 * rh + ell * (ell + 1) + 1 - spin**2)
    Gm = lambda j: (j + 2 * rh)**2 - spin**2
    a = [mp.mpc(1), -B(0) / A(0)]
    for j in range(1, K):
        a.append(-(B(j) * a[j] + Gm(j) * a[j - 1]) / A(j))
    uu = (mp.mpf(rv) - 2 * M) / mp.mpf(rv)
    pref = (2 * M * mp.e)**rh * (mp.mpf(rv) - 2 * M)**rh * mp.mpf(rv)**(-2 * rh) * mp.exp(-rh * (mp.mpf(rv) - 2 * M) / (2 * M))
    return pref * sum(a[j] * uu**j for j in range(K)), a


for omega in (0.4 + 0.1j, 0.37 - 0.09j, -0.3 - 0.2j, 0.2 - 0.4j):
    for (ell, spin) in ((2, 2), (1, 0)):
        Ri, _ = frob_in(omega, ell, spin, 2.9)
        Ri_jost = mp.mpc(Ri) * (2 * M)**(2j * M * mp.mpc(omega)) * mp.exp(-2j * M * mp.mpc(omega))
        RL, acoefs = leaver_sum(omega, ell, spin, 2.9, K=400)
        assert abs(RL - Ri_jost) < 1e-10 * abs(RL), (omega, ell, spin, RL, Ri_jost)
# (d) behaviour of the coefficients: dominant solution (generic omega, forward recursion) and minimal solution (at a
#     quasinormal frequency, forward recursion in high precision), ratio a_{k+1}/a_k = 1 +- sqrt(2 rho/k) + (2 rho - 3/4)/k + O(k^-3/2)
for (omega, sign) in ((0.4 + 0.1j, +1), (0.37 - 0.09j, -1), (0.2 - 0.4j, -1)):
    rh = -2j * M * mp.mpc(omega)
    sq = mp.sqrt(2 * rh)
    sq = sq if sq.real > 0 else -sq
    A = lambda j: (j + 1) * (j + 2 * rh + 1)
    B = lambda j: -(2 * j**2 + (8 * rh + 2) * j + 8 * rh**2 + 4 * rh + 2 * 3 + 1 - 4)
    Gm = lambda j: (j + 2 * rh)**2 - 4
    ratios = {}
    if sign > 0:                              # dominant: forward recursion from a_0 = 1
        _, ac = leaver_sum(omega, 2, 2, 2.9, K=3002)
        for kk in (750, 3000):
            ratios[kk] = ac[kk + 1] / ac[kk]
    else:                                     # minimal: backward recursion (Miller), q_k = a_k/a_{k-1}
        q = mp.mpc(1)
        for j in range(14000, 750, -1):
            q = -Gm(j) / (B(j) + A(j) * q)
            if j - 1 in (750, 3000):
                ratios[j - 1] = q             # q_j = a_j/a_{j-1}
    dev = []
    for kk in (750, 3000):
        pred = 1 + sign * sq / mp.sqrt(kk) + (2 * rh - mp.mpf(3) / 4) / kk
        dev.append(abs(ratios[kk] - pred) * kk**1.5)
    assert dev[0] < 5 and dev[1] < 5 and abs(dev[1] - dev[0]) < 0.3 * dev[0] + 0.05, dev
print("   zeros of Wr[R^in, R^up] agree with the continued-fraction frequencies to 2e-7; normalization of Leaver's series;")
print("   behaviour of the coefficients for a dominant and for the minimal solution: OK")

# ----------------------------------------------------------------------------------------------
print("5. inverted harmonic oscillator, Schutz-Will formula, eikonal limit")
aa_, E_ = sp.symbols('a E')
xr = sp.symbols('x')
for nn_ in range(4):
    # P'' + 2 i a x P' + (i a + E) P = 0 has a polynomial solution of degree n iff E = -i a (2n + 1)
    cs = sp.symbols('c0:%d' % (nn_ + 1))
    P = sum(cs[j] * xr**j for j in range(nn_ + 1))
    res = sp.expand(sp.diff(P, xr, 2) + 2 * sp.I * aa_ * xr * sp.diff(P, xr) + (sp.I * aa_ + E_) * P)
    lead = res.coeff(xr, nn_)
    assert sp.simplify(sp.solve(lead, E_)[0] + sp.I * aa_ * (2 * nn_ + 1)) == 0
    # and then R = e^{i a x^2/2} P solves R'' + (E + a^2 x^2) R = 0
    En = -sp.I * aa_ * (2 * nn_ + 1)
    cf_ = {nn_: sp.Integer(1)}                 # (j+2)(j+1) c_{j+2} = 2 i a (n - j) c_j
    for j in range(nn_ - 2, -1, -2):
        cf_[j] = (j + 2) * (j + 1) * cf_[j + 2] / (2 * sp.I * aa_ * (nn_ - j))
    Pn = sum(cf_[j] * xr**j for j in cf_)
    Rn = sp.exp(sp.I * aa_ * xr**2 / 2) * Pn
    assert sp.simplify(sp.diff(Rn, xr, 2) + (En + aa_**2 * xr**2) * Rn) == 0
# Schwarzschild: maximum of the potential, second derivative with respect to r_*
rS, mS = sp.symbols('r m', positive=True)
hS = (1 - 2 * mS / rS) / rS**2
assert sp.solve(sp.diff(hS, rS), rS) == [3 * mS] and sp.simplify(hS.subs(rS, 3 * mS) - 1 / (27 * mS**2)) == 0
d2 = ((1 - 2 * mS / rS)**2 * sp.diff(hS, rS, 2)).subs(rS, 3 * mS)
assert sp.simplify(d2 + 2 / (729 * mS**4)) == 0
# null geodesics: 1 - b_c^2 h(r) ~ (r - 3m)^2 / (3 m^2)
assert sp.simplify(sp.series(1 - 27 * mS**2 * hS, rS, 3 * mS, 3).removeO() - (rS - 3 * mS)**2 / (3 * mS**2)) == 0


def schutz_will(ell, spin, nov):
    V = lambda rv: (1 - 2 / rv) * (ell * (ell + 1) / rv**2 + 2 * (1 - spin**2) / rv**3)      # m = 1
    opt = minimize_scalar(lambda rv: -V(rv), bounds=(2.05, 6.0), method='bounded', options={'xatol': 1e-13})
    r0 = opt.x
    hstep = 1e-3
    dstar = lambda F: (lambda rv: (1 - 2 / rv) * (F(rv + hstep) - F(rv - hstep)) / (2 * hstep))
    V2 = dstar(dstar(V))(r0)
    assert V2 < 0                                   # non-degenerate maximum
    return np.sqrt(V(r0) - 1j * (nov + 0.5) * np.sqrt(-2 * V2) + 0j)


errs = {}
for key in ((2, 2, 0), (2, 3, 0), (2, 4, 0), (0, 0, 0), (0, 2, 0), (1, 1, 0), (2, 2, 1)):
    spin, ell, nov = key
    wsw = schutz_will(ell, spin, nov)
    wex = complex(QNM[key]) / 2
    errs[key] = abs(wsw - wex) / abs(wex)
assert errs[(2, 2, 0)] < 0.08 and errs[(2, 4, 0)] < errs[(2, 3, 0)] < errs[(2, 2, 0)]
# eikonal limit: m omega -> [(l + 1/2) - i (n + 1/2)] / (3 sqrt 3)
for spin in (0, 2):
    for nov in (0, 1, 2):
        devs = []
        for ell in (20, 40):
            eik = ((ell + 0.5) - 1j * (nov + 0.5)) / (3 * np.sqrt(3))
            w2 = qnm(ell, spin, 2 * eik, nov)
            devs.append(abs(complex(w2) / 2 - eik) * (ell + 0.5))
        assert devs[0] < 0.5 and abs(devs[1] - devs[0]) < 0.15 * devs[0] + 0.01, (spin, nov, devs)       # error = O(1/l)
# numbers quoted in the text for the fundamental l = 2 gravitational mode
w220 = complex(QNM[(2, 2, 0)]) / 2
GMsun = 4.925491e-6        # G M_sun / c^3 in seconds
assert abs(w220.real / (2 * np.pi * GMsun) - 12074) < 5 and abs(GMsun / abs(w220.imag) * 1e6 - 55.37) < 0.05
assert abs(w220.real / (2 * abs(w220.imag)) - 2.10) < 0.005 and abs(np.exp(2 * np.pi * abs(w220.imag) / w220.real) - 4.46) < 0.01
assert round(100 * errs[(2, 2, 0)]) == 7 and round(100 * errs[(2, 3, 0)]) == 3 and 100 * errs[(2, 4, 0)] < 2
print("   Schutz-Will relative errors: l=2: %.1f%%, l=3: %.1f%%, l=4: %.1f%% (s = 2, n = 0); eikonal limit: OK"
      % (100 * errs[(2, 2, 0)], 100 * errs[(2, 3, 0)], 100 * errs[(2, 4, 0)]))

# ----------------------------------------------------------------------------------------------
# LaTeX table: m omega for s = 0, 1, 2, l = s..4 (l >= 0), n = 0, 1, 2, with the Schutz-Will value for n = 0
fmt = lambda z: "%.6f %s %.6f\\,\\mathrm{i}" % (z.real, '-' if z.imag < 0 else '+', abs(z.imag))
lines = []
for spin in (0, 1, 2):
    for ell in range(spin, 5):
        row = ["%d" % spin, "%d" % ell] + ["$" + fmt(complex(QNM[(spin, ell, nov)]) / 2) + "$" for nov in range(3)]
        sw = schutz_will(ell, spin, 0)
        row.append("$%.4f - %.4f\\,\\mathrm{i}$" % (sw.real, abs(sw.imag)))
        lines.append(" & ".join(row) + " \\\\")
    if spin < 2:
        lines.append("\\hline")
with open(os.path.join(HERE, '..', 'Notes2', 'gen', 'qnm_table.tex'), 'w') as fo:
    fo.write("% generated by sage/qnm_check.py -- do not edit\n" + "\n".join(lines) + "\n\\hline%\n")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
