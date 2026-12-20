#!/usr/bin/env python3
"""
Chapter 7 (teu): the Teukolsky equation -- part 2 (angular and radial equations).

  A. angular equation: symmetries, virial identity <cos(theta)> = -s m/(l(l+1)), Leaver's form and three-term recurrence
  B. spheroidal eigenvalues by two independent methods (spectral expansion on the spin-weighted spherical harmonics,
     Leaver's continued fraction); slope at c = 0; table and figure data
  C. radial equation: Kerr coordinates and Hartle-Hawking tetrad, exponents at the horizon, behaviour at infinity,
     symmetry s -> -s, Wronskian, Schroedinger-type form
  D. numerical integration of the radial equation: horizon series against the asymptotic forms at infinity
"""
import os
import time
import numpy as np
import sympy as sp
from scipy.special import roots_jacobi, eval_jacobi, gammaln
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

T0 = time.time()
I = sp.I
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen')

# ----------------------------------------------------------------------------------------------------------------------
print("A. angular equation")
x, c, A, s, mm = sp.symbols('x c A s m')
S = sp.Function('S')(x)


def ang(Sx, s_, m_, c_, A_, var=x):
    """angular operator in the variable x = cos(theta)"""
    return sp.diff((1 - var**2) * sp.diff(Sx, var), var) + (c_**2 * var**2 - 2 * c_ * s_ * var - (m_ + s_ * var)**2 / (1 - var**2) + s_ + A_) * Sx


# change of variable theta -> x
th = sp.Symbol('theta')
# check on an explicit test function
test = sp.exp(2 * x) * (1 + x**3)
lhs_t = sp.diff(sp.sin(th) * sp.diff(test.subs(x, sp.cos(th)), th), th) / sp.sin(th) + (c**2 * sp.cos(th)**2 - 2 * c * s * sp.cos(th)
                                                                                         - (mm + s * sp.cos(th))**2 / sp.sin(th)**2 + s + A) * test.subs(x, sp.cos(th))
assert sp.simplify(lhs_t - ang(test, s, mm, c, A).subs(x, sp.cos(th))) == 0
# symmetries: (x,s) -> (-x,-s) with A -> A + 2s ; (x,c,m) -> (-x,-c,-m) ; (s,m,c) -> (-s,-m,-c) with A -> A + 2s
y = sp.Symbol('y')
f = sp.Function('f')
e0 = ang(f(x), s, mm, c, A)
ea = ang(f(-y), -s, mm, c, A + 2 * s, var=y).doit()
assert sp.simplify(ea.subs(y, -x) - e0) == 0
eb = ang(f(-y), s, -mm, -c, A, var=y).doit()
assert sp.simplify(eb.subs(y, -x) - e0) == 0
ec = ang(f(x), -s, -mm, -c, A + 2 * s)
assert sp.simplify(ec - e0) == 0
print("   change of variable and the three symmetries: OK")

# exponents at x = +1 and x = -1 :  (1-x)^(+-(m+s)/2), (1+x)^(+-(m-s)/2)
al = sp.Symbol('alpha')
for pt, expo in ((1, (mm + s) / 2), (-1, (mm - s) / 2)):
    u_ = sp.Symbol('u', positive=True)
    xx = pt - pt * u_                                     # x = 1 - u or x = -1 + u
    w = u_**al
    val = (sp.diff((1 - xx**2) * sp.diff(w, u_) * (-pt), u_) * (-pt)
           + (c**2 * xx**2 - 2 * c * s * xx - (mm + s * xx)**2 / (1 - xx**2) + s + A) * w)
    ind = sp.cancel(sp.powsimp(sp.expand(val / w), force=True) * u_).subs(u_, 0)
    assert sp.simplify(ind - 2 * (al**2 - expo**2)) == 0
print("   indicial equations at x = +-1: alpha^2 = ((m+s)/2)^2 and ((m-s)/2)^2: OK")

# Leaver's form:  S = e^{cx} (1+x)^{k-} (1-x)^{k+} u(x),  k+- = |m +- s|/2
kp, km = sp.symbols('k_p k_m', positive=True)
u = sp.Function('u')
z = sp.Symbol('z')
n = sp.Symbol('n')
found = None
for sgp in (1, -1):
    for sgm in (1, -1):
        m_ = sgp * kp + sgm * km           # m + s = 2 sgp kp ,  m - s = 2 sgm km
        s_ = sgp * kp - sgm * km
        pref = sp.exp(c * x) * (1 + x)**km * (1 - x)**kp
        e = sp.simplify(ang(pref * u(x), s_, m_, c, A).doit() / pref)
        e = sp.expand(sp.simplify(e))
        cu2 = sp.simplify(e.coeff(sp.Derivative(u(x), (x, 2))))
        cu1 = sp.simplify(e.coeff(sp.Derivative(u(x), x)))
        cu0 = sp.simplify((e - cu2 * sp.Derivative(u(x), (x, 2)) - cu1 * sp.Derivative(u(x), x)).subs(u(x), 1))
        assert sp.simplify(cu2 - (1 - x**2)) == 0
        B = sp.expand(cu1.subs(x, z - 1))
        C = sp.expand(sp.simplify(cu0).subs(x, z - 1))
        ss = sp.Symbol('s')
        B_text = 2 * (2 * km + 1) + (4 * c - 2 * (kp + km + 1)) * z - 2 * c * z**2
        C_text = (A + ss * (ss + 1) + c**2 - (kp + km) * (kp + km + 1) + 2 * c * (2 * km + ss + 1)) - 2 * c * (kp + km + ss + 1) * z
        assert sp.expand(B - B_text) == 0
        assert sp.expand(C - C_text.subs(ss, s_)) == 0
print("   Leaver's form  z(2-z)u'' + [2(2k_- + 1) + (4c - 2(k_+ + k_- + 1)) z - 2c z^2] u' + [C0 - 2c(k_+ + k_- + s + 1) z] u = 0: OK")


def leaver_coeffs(nn, s_, kp_, km_, c_, A_):
    """three-term recurrence  al_n a_{n+1} + be_n a_n + ga_n a_{n-1} = 0  for u = sum a_n (1+x)^n"""
    al_ = 2 * (nn + 1) * (nn + 2 * km_ + 1)
    be_ = -nn * (nn - 1) + (4 * c_ - 2 * (kp_ + km_ + 1)) * nn + (A_ + s_ * (s_ + 1) + c_**2 - (kp_ + km_) * (kp_ + km_ + 1) + 2 * c_ * (2 * km_ + s_ + 1))
    ga_ = -2 * c_ * (nn + kp_ + km_ + s_)
    return al_, be_, ga_


# check the recurrence on a truncated series: residual of the ODE is O(z^N)
ss = sp.Symbol('s')
N = 7
for num_pt in ({kp: sp.Rational(3, 2), km: sp.Rational(1, 2), ss: 1}, {kp: 0, km: 2, ss: -2}, {kp: sp.Rational(1, 2), km: sp.Rational(5, 2), ss: 2}):   # c and A symbolic
    a_ = [sp.Integer(1)]
    al0, be0, _ = leaver_coeffs(0, ss, kp, km, c, A)
    a_.append(sp.expand((-be0 / al0).subs(num_pt)))
    for k in range(1, N):
        al_, be_, ga_ = leaver_coeffs(k, ss, kp, km, c, A)
        a_.append(sp.expand((-(be_ * a_[k] + ga_ * a_[k - 1]) / al_).subs(num_pt)))
    useries = sum(a_[k] * z**k for k in range(N + 1))
    Bz = (2 * (2 * km + 1) + (4 * c - 2 * (kp + km + 1)) * z - 2 * c * z**2).subs(num_pt)
    Cz = ((A + ss * (ss + 1) + c**2 - (kp + km) * (kp + km + 1) + 2 * c * (2 * km + ss + 1)) - 2 * c * (kp + km + ss + 1) * z).subs(num_pt)
    res = sp.expand(z * (2 - z) * sp.diff(useries, z, 2) + Bz * sp.diff(useries, z) + Cz * useries)
    assert all(sp.expand(res.coeff(z, k)) == 0 for k in range(N)) and sp.expand(res.coeff(z, N + 1)) != 0
print("   three-term recurrence (alpha_n, beta_n, gamma_n): OK")

# ----------------------------------------------------------------------------------------------------------------------
print("B. spheroidal eigenvalues")


def basis(s_, m_, nb):
    """Gauss-Jacobi nodes/weights and the normalized theta-parts of sY_lm, l = lmin .. lmin+nb-1, as functions of x:
       (1-x)^{k+} (1+x)^{k-} P_n^{(2k+, 2k-)}(x) ; returns nodes, weights (weight (1-x)^{2k+}(1+x)^{2k-}) and polynomial values"""
    kp_, km_ = abs(m_ + s_) / 2, abs(m_ - s_) / 2
    xg, wg = roots_jacobi(nb + 6, 2 * kp_, 2 * km_)
    P = np.array([eval_jacobi(k, 2 * kp_, 2 * km_, xg) for k in range(nb)])
    P /= np.sqrt(np.sum(wg * P**2, axis=1))[:, None]
    return xg, wg, P


def spectral(s_, m_, c_, nb=40):
    """eigenvalues A (increasing) from the matrix of the angular operator on the c = 0 eigenfunctions"""
    xg, wg, P = basis(s_, m_, nb)
    lmin = max(abs(m_), abs(s_))
    A0 = np.array([(lmin + k - s_) * (lmin + k + s_ + 1) for k in range(nb)], dtype=float)
    X1 = (P * wg * xg) @ P.T
    X2 = (P * wg * xg**2) @ P.T
    M = np.diag(A0).astype(complex) - c_**2 * X2 + 2 * c_ * s_ * X1
    ev = np.linalg.eigvals(M)
    return np.sort_complex(ev) if abs(np.imag(c_)) > 0 else np.sort(ev.real)


def leaver_cf(Aval, s_, m_, c_, nmax=400):
    """continued-fraction function whose zeros are the eigenvalues:  beta_0 - alpha_0 gamma_1/(beta_1 - alpha_1 gamma_2/(beta_2 - ...))"""
    kp_, km_ = abs(m_ + s_) / 2, abs(m_ - s_) / 2
    fr = 0.0
    for k in range(nmax, 0, -1):
        al_, be_, ga_ = leaver_coeffs(k, s_, kp_, km_, c_, Aval)
        alm, _, _ = leaver_coeffs(k - 1, s_, kp_, km_, c_, Aval)
        fr = alm * ga_ / (be_ - fr)
    _, be0_, _ = leaver_coeffs(0, s_, kp_, km_, c_, Aval)
    return be0_ - fr


# the c = 0 eigenfunctions:  (1-x)^{k+} (1+x)^{k-} P_n^{(2k+,2k-)}(x) solves the angular equation with A = (l-s)(l+s+1), l = lmin + n
for (s_, m_) in ((2, 1), (-2, 2), (1, -1), (-1, 0), (0, 3), (-2, 0), (2, -2)):
    kp_, km_ = sp.Rational(abs(m_ + s_), 2), sp.Rational(abs(m_ - s_), 2)
    lmin = max(abs(m_), abs(s_))
    for nn_ in range(3):
        l_ = lmin + nn_
        Sj = (1 - x)**kp_ * (1 + x)**km_ * sp.jacobi(nn_, 2 * kp_, 2 * km_, x)
        resj = ang(Sj, s_, m_, 0, (l_ - s_) * (l_ + s_ + 1))
        for xv_ in (sp.Rational(1, 3), sp.Rational(-2, 5)):
            assert sp.simplify(resj.subs(x, xv_)) == 0
print("   Jacobi form of the c = 0 eigenfunctions: OK")

# virial identity <x> = - s m / (l(l+1)) at c = 0
for (s_, m_) in ((2, 1), (-2, 2), (1, -1), (-1, 0), (2, -2), (0, 3), (-2, 0)):
    xg, wg, P = basis(s_, m_, 6)
    lmin = max(abs(m_), abs(s_))
    for k in range(6):
        l_ = lmin + k
        assert abs(np.sum(wg * xg * P[k]**2) + s_ * m_ / (l_ * (l_ + 1))) < 1e-12
print("   <cos(theta)> = - s m / (l(l+1)) for the spin-weighted spherical harmonics: OK")

# virial identity for c != 0 :  int [ x (2c^2x^2 - 3csx + s(s+1) + A - c^2) + s(m + c) ] S^2 dx = 0
for (s_, m_, cv) in ((-2, 2, 0.7), (2, 1, -1.3), (-1, 0, 2.0), (0, 2, 1.5), (-2, -1, 0.4)):
    nb = 40
    xg, wg, P = basis(s_, m_, nb)
    lmin = max(abs(m_), abs(s_))
    A0 = np.array([(lmin + k - s_) * (lmin + k + s_ + 1) for k in range(nb)], dtype=float)
    M = np.diag(A0) - cv**2 * (P * wg * xg**2) @ P.T + 2 * cv * s_ * (P * wg * xg) @ P.T
    ev, vec = np.linalg.eigh(M)
    for k in range(3):
        Sx = vec[:, k] @ P
        integrand = (xg * (2 * cv**2 * xg**2 - 3 * cv * s_ * xg + s_ * (s_ + 1) + ev[k] - cv**2) + s_ * (m_ + cv)) * Sx**2
        assert abs(np.sum(wg * integrand)) < 1e-9
        # Feynman-Hellmann: dA/dc = int (2 s x - 2 c x^2) S^2 dx
        h = 1e-5
        dA = (spectral(s_, m_, cv + h)[k] - spectral(s_, m_, cv - h)[k]) / (2 * h)
        assert abs(dA - np.sum(wg * (2 * s_ * xg - 2 * cv * xg**2) * Sx**2)) < 1e-6
print("   virial identity and dA/dc formula for c != 0: OK")

# c = 0, symmetries, slope
cases = [(-2, 2, 2), (-2, 2, 1), (-2, 2, 0), (-2, 2, -1), (-2, 2, -2), (-2, 3, 2), (2, 2, 2), (0, 2, 2), (0, 1, 1), (-1, 1, 1), (1, 2, -1)]
for (s_, l_, m_) in cases:
    k = l_ - max(abs(m_), abs(s_))
    assert abs(spectral(s_, m_, 0.0)[k] - (l_ - s_) * (l_ + s_ + 1)) < 1e-10
    for cv in (0.3, 1.1):
        Av = spectral(s_, m_, cv)[k]
        assert abs(spectral(-s_, m_, cv)[k] - (Av + 2 * s_)) < 1e-9          # (x,s) -> (-x,-s)
        assert abs(spectral(s_, -m_, -cv)[k] - Av) < 1e-9                    # (x,c,m) -> (-x,-c,-m)
    h = 1e-4
    slope = (spectral(s_, m_, h)[k] - spectral(s_, m_, -h)[k]) / (2 * h)
    assert abs(slope + 2 * s_**2 * m_ / (l_ * (l_ + 1))) < 1e-6
print("   A = (l-s)(l+s+1) at c = 0; A(-s) = A(s) + 2s; A(s,-m,-c) = A(s,m,c); dA/dc(0) = -2 s^2 m/(l(l+1)): OK")

# the two methods agree
rows = []
maxdiff = 0.0
for (s_, l_, m_) in ((-2, 2, 2), (-2, 2, 0), (-2, 2, -2), (-2, 3, 2), (0, 2, 2), (0, 0, 0), (-1, 1, 1)):
    k = l_ - max(abs(m_), abs(s_))
    row = []
    for cv in (0.25, 0.5, 1.0, 2.0):
        Asp = spectral(s_, m_, cv, nb=50)[k]
        Acf = brentq(lambda t: leaver_cf(t, s_, m_, cv), Asp - 1e-3, Asp + 1e-3, xtol=1e-13)
        maxdiff = max(maxdiff, abs(Asp - Acf))
        row.append(Acf)
    rows.append(((s_, l_, m_), row))
assert maxdiff < 1e-10
print("   spectral method vs Leaver's continued fraction: max difference %.1e : OK" % maxdiff)
# complex c (needed for quasinormal modes): the continued fraction vanishes at the spectral eigenvalue
for cv in (0.5 - 0.3j, 1.0 + 0.2j):
    Asp = spectral(-2, 2, cv, nb=60)[0]
    # eigenvalue continuously connected to l = 2: pick the closest to the real-c value
    ev = spectral(-2, 2, cv, nb=60)
    Aref = spectral(-2, 2, cv.real, nb=60)[0]
    Asp = ev[np.argmin(abs(ev - Aref))]
    assert abs(leaver_cf(Asp, -2, 2, cv)) < 1e-6 * abs(leaver_cf(Asp + 0.1, -2, 2, cv))
print("   complex c: OK")
with open(os.path.join(GEN, 'teu_eigen_table.tex'), 'w') as fh:
    for (s_, l_, m_), row in rows:
        fh.write("$%d$ & $%d$ & $%d$ & $%d$ & " % (s_, l_, m_, (l_ - s_) * (l_ + s_ + 1)) + " & ".join("$%.6f$" % v for v in row) + " \\\\\n")
    fh.write("\\hline%\n")
with open(os.path.join(GEN, 'teu_eigen_curves.tex'), 'w') as fh:
    cs_ = np.linspace(-3, 3, 61)
    for m_ in (-2, -1, 0, 1, 2):
        pts_ = " -- ".join("(%.3f,%.4f)" % (cv, 0.25 * spectral(-2, m_, cv)[2 - max(abs(m_), 2)]) for cv in cs_)
        fh.write("\\draw[thick] %s;\n" % pts_)
        fh.write("%% m = %d : A(-3) = %.4f, A(3) = %.4f\n" % (m_, spectral(-2, m_, -3.0)[0], spectral(-2, m_, 3.0)[0]))
print("   table and figure data written (%d s)" % (time.time() - T0))

# ----------------------------------------------------------------------------------------------------------------------
print("C. radial equation")
r, m, a, w, lam, kk = sp.symbols('r m a omega lambda k_az', real=True)
sr = sp.Symbol('s', integer=True)
Dl = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * kk


def rad(Rr, s_, w_=w, lam_=lam, Kf=None, sgn=1):
    """radial Teukolsky operator; sgn = -1 gives the operator with i -> -i"""
    Kf = (r**2 + a**2) * w_ - a * kk if Kf is None else Kf
    return Dl**(-s_) * sp.diff(Dl**(s_ + 1) * sp.diff(Rr, r), r) + ((Kf**2 - sgn * 2 * I * s_ * (r - m) * Kf) / Dl + sgn * 4 * I * s_ * w_ * r - lam_) * Rr


# Kerr coordinates: components of the Kinnersley tetrad;  dv = dt + (r^2+a^2)/Delta dr , dphit = dphi + a/Delta dr
th_ = sp.Symbol('theta', real=True)
Sig = r**2 + a**2 * sp.cos(th_)**2
J = sp.Matrix([[1, (r**2 + a**2) / Dl, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, a / Dl, 0, 1]])      # d(v,r,theta,phit)/d(t,r,theta,phi)
l_BL = sp.Matrix([(r**2 + a**2) / Dl, 1, 0, a / Dl])
k_BL = sp.Matrix([(r**2 + a**2) / (2 * Sig), -Dl / (2 * Sig), 0, a / (2 * Sig)])
m_BL = sp.Matrix([I * a * sp.sin(th_), 0, 1, I / sp.sin(th_)]) / (sp.sqrt(2) * (r + I * a * sp.cos(th_)))
assert sp.simplify(J * l_BL - sp.Matrix([2 * (r**2 + a**2) / Dl, 1, 0, 2 * a / Dl])) == sp.zeros(4, 1)
assert sp.simplify(J * k_BL - sp.Matrix([0, -Dl / (2 * Sig), 0, 0])) == sp.zeros(4, 1)
assert sp.simplify(J * m_BL - m_BL) == sp.zeros(4, 1)
print("   Kinnersley tetrad in advanced Kerr coordinates: OK")

# horizon quantities
rp, rm_ = sp.symbols('r_p r_m', positive=True)
kap = (rp - rm_) / (2 * (rp**2 + a**2))
# with m = (rp+rm)/2, a^2 = rp rm
subs_h = {m: (rp + rm_) / 2}
a2 = rp * rm_
assert sp.simplify(kap.subs(a**2, a2) - ((rp**2 - a2) / (2 * rp * (rp**2 + a2)))) == 0          # Vol. 1 expression of kappa
# tortoise coordinate and the phase function
rs = r + (2 * m * rp / (rp - rm_)) * sp.log(r - rp) - (2 * m * rm_ / (rp - rm_)) * sp.log(r - rm_)
Dl_h = (r - rp) * (r - rm_)
assert sp.simplify(sp.diff(rs, r).subs(subs_h) - (r**2 + rp * rm_) / Dl_h) == 0
rsh = sp.log((r - rp) / (r - rm_)) / (rp - rm_)
assert sp.simplify(sp.diff(rsh, r) - 1 / Dl_h) == 0
# indicial equation at r = r_+ :  alpha^2 + s alpha + q^2 - i s q = 0,  q = K_+/(r_+ - r_-) = k/(2 kappa)
al = sp.Symbol('alpha')
q = sp.Symbol('q')
Kp = sp.Symbol('K_p')
u_ = sp.Symbol('u', positive=True)
ind_expr = al * (al - 1) + (sr + 1) * al + (Kp**2 - I * sr * (rp - rm_) * Kp) / (rp - rm_)**2
assert sp.simplify(ind_expr.subs(Kp, q * (rp - rm_)) - (al**2 + sr * al + q**2 - I * sr * q)) == 0
for root in (I * q, -sr - I * q):
    assert sp.expand((al**2 + sr * al + q**2 - I * sr * q).subs(al, root)) == 0
# explicit check of p0, q0 for the radial ODE at r = r_+  (exact rational parameters: m = 1, a = 3/5, r_+ = 9/5, r_- = 1/5)
Rf = sp.Function('R')
num = {m: 1, a: sp.Rational(3, 5)}
rpn, rmn = sp.Rational(9, 5), sp.Rational(1, 5)
for sv in (2, -2, 1, 0):
    ode = sp.expand(rad(Rf(r), sv).doit() / Dl)
    pcoef = ode.coeff(sp.Derivative(Rf(r), r)).subs(num)
    qcoef = ode.coeff(Rf(r)).subs(num)
    p0 = sp.cancel(sp.together(pcoef * (r - rpn))).subs(r, rpn)
    q0 = sp.cancel(sp.together(qcoef * (r - rpn)**2)).subs(r, rpn)
    Kp_num = (rpn**2 + sp.Rational(9, 25)) * w - sp.Rational(3, 5) * kk
    assert sp.simplify(p0 - (sv + 1)) == 0
    assert sp.simplify(q0 - (Kp_num**2 - I * sv * (rpn - rmn) * Kp_num) / (rpn - rmn)**2) == 0
Kp_val = ((rp**2 + rp * rm_) * w - sp.sqrt(rp * rm_) * kk)
OmH = sp.sqrt(rp * rm_) / (rp**2 + rp * rm_)
assert sp.simplify(Kp_val - (rp**2 + rp * rm_) * (w - kk * OmH)) == 0
assert sp.simplify(Kp_val / (rp - rm_) - (w - kk * OmH) / (2 * kap.subs(a**2, a2))) == 0
print("   horizon: p_0 = s+1, q_0 = (K_+^2 - i s (r_+ - r_-) K_+)/(r_+ - r_-)^2, exponents i q and -s - i q, q = k/(2 kappa): OK")

# infinity: p_1, q_0, q_1 and the exponents mu
for sv in (2, -2, 1, 0):
    ode = sp.expand(rad(Rf(r), sv).doit() / Dl)
    pcoef = ode.coeff(sp.Derivative(Rf(r), r))
    qcoef = ode.coeff(Rf(r))
    t_ = sp.Symbol('t', positive=True)
    pt_ = sp.cancel(sp.together(pcoef.subs(r, 1 / t_)))
    qt_ = sp.cancel(sp.together(qcoef.subs(r, 1 / t_)))
    assert pt_.subs(t_, 0) == 0 and sp.simplify(sp.diff(pt_, t_).subs(t_, 0) - 2 * (sv + 1)) == 0
    assert sp.simplify(qt_.subs(t_, 0) - w**2) == 0 and sp.simplify(sp.diff(qt_, t_).subs(t_, 0) - (4 * m * w**2 + 2 * I * sv * w)) == 0
    for Lam, mu_expected in ((I * w, -2 * sv - 1 + 2 * I * m * w), (-I * w, -1 - 2 * I * m * w)):
        mu_ = sp.simplify(-(2 * (sv + 1) * Lam + 4 * m * w**2 + 2 * I * sv * w) / (2 * Lam))
        assert sp.simplify(mu_ - mu_expected) == 0
print("   infinity: e^{+i omega r} r^{-2s-1+2i m omega} and e^{-i omega r} r^{-1-2i m omega}: OK")

# symmetry: R_{-s}[lambda + 2s] (Delta^s G) = Delta^s x (operator for s with i -> -i) G
G = sp.Function('G')(r)
for sv in (2, 1, -1, -2):
    lhs = rad(Dl**sv * G, -sv, lam_=lam + 2 * sv).doit()
    rhs = Dl**sv * rad(G, sv, sgn=-1).doit()
    assert sp.simplify(lhs - rhs) == 0
# (omega, m) -> (-omega, -m): K -> -K, same as i -> -i
for sv in (2, -2):
    assert sp.simplify(rad(G, sv).doit().subs({w: -w, kk: -kk}, simultaneous=True) - rad(G, sv, sgn=-1).doit()) == 0
# complex conjugation: conj(R_s[omega, m, lambda] R) = R_s[-conj(omega), -m, conj(lambda)] conj(R), at a numerical point
wc, lc = sp.Rational(2, 3) + sp.Rational(1, 5) * I, sp.Rational(7, 4) - sp.Rational(1, 3) * I
vals = {G: 1 + 2 * I, sp.Derivative(G, r): sp.Rational(1, 2) - I, sp.Derivative(G, (r, 2)): -3 + I / 4}
vals_c = {k_: sp.conjugate(v_) for k_, v_ in vals.items()}
ptc = {r: sp.Rational(7, 2), m: 1, a: sp.Rational(3, 5), kk: 2}
def evalrad(sv_, w__, lam__, kk__, vv):
    e_ = rad(G, sv_).doit()
    e_ = e_.subs(sp.Derivative(G, (r, 2)), vv[sp.Derivative(G, (r, 2))]).subs(sp.Derivative(G, r), vv[sp.Derivative(G, r)]).subs(G, vv[G])
    e_ = e_.subs({w: w__, lam: lam__, kk: kk__}, simultaneous=True).subs({r: ptc[r], m: 1, a: ptc[a]})
    return sp.simplify(e_)
for sv in (2, -2, 1):
    assert sp.simplify(sp.conjugate(evalrad(sv, wc, lc, 2, vals)) - evalrad(sv, -sp.conjugate(wc), sp.conjugate(lc), -2, vals_c)) == 0
# Wronskian
R1, R2 = sp.Function('R1')(r), sp.Function('R2')(r)
for sv in (2, -2, 1, 0):
    Wr = Dl**(sv + 1) * (R1 * sp.diff(R2, r) - R2 * sp.diff(R1, r))
    expr = sp.diff(Wr, r) - Dl**sv * (R1 * rad(R2, sv) - R2 * rad(R1, sv))
    assert sp.simplify(expr.doit()) == 0
print("   symmetries s -> -s, (omega, m) -> (-omega, -m) and Wronskian identity: OK")

# Schroedinger-type form: Y = Delta^{s/2} (r^2+a^2)^{1/2} R ;  d^2Y/dr_*^2 + V Y = (Delta^{s/2+1}/(r^2+a^2)^{3/2}) x radial operator
for sv in (2, -2, 1, 0):
    Gf = sv * (r - m) / (r**2 + a**2) + r * Dl / (r**2 + a**2)**2
    V = (K**2 - 2 * I * sv * (r - m) * K + Dl * (4 * I * r * w * sv - lam)) / (r**2 + a**2)**2 - Gf**2 - Dl / (r**2 + a**2) * sp.diff(Gf, r)
    Y = Dl**sp.Rational(sv, 2) * sp.sqrt(r**2 + a**2) * G
    dst = lambda F_: Dl / (r**2 + a**2) * sp.diff(F_, r)
    lhs = dst(dst(Y)) + V * Y
    rhs = Dl**(sp.Rational(sv, 2) + 1) / (r**2 + a**2)**sp.Rational(3, 2) * rad(G, sv)
    assert sp.simplify(sp.expand(((lhs - rhs).doit()) / Dl**sp.Rational(sv, 2))) == 0          # identity, G(r) arbitrary
    # limits of V (same exact rational parameters)
    Vn = sp.together(V.subs(num))
    Vh = sp.cancel(Vn).subs(r, rpn)
    OmHn = sp.Rational(3, 5) / (rpn**2 + sp.Rational(9, 25))
    kapn = (rpn - rmn) / (2 * (rpn**2 + sp.Rational(9, 25)))
    assert sp.simplify(Vh - (w - kk * OmHn - I * sv * kapn)**2) == 0
    t_ = sp.Symbol('t', positive=True)
    Vt = sp.cancel(Vn.subs(r, 1 / t_))
    assert sp.simplify(Vt.subs(t_, 0) - w**2) == 0
    assert sp.simplify(sp.diff(Vt, t_).subs(t_, 0) - 2 * I * sv * w) == 0
print("   Schroedinger-type form, V -> (k - i s kappa)^2 at the horizon, V = omega^2 + 2 i s omega/r + O(r^-2) at infinity: OK")

# ----------------------------------------------------------------------------------------------------------------------
print("D. numerical integration of the radial equation")


def radial_numeric(sv, l_, m_, av, wv, mv=1.0, rmax=400.0):
    """ingoing solution R ~ (r - r_+)^{-s - i q} (Frobenius series) integrated outwards; returns r-grid and R, R'"""
    rp_ = mv + np.sqrt(mv**2 - av**2)
    rm__ = mv - np.sqrt(mv**2 - av**2)
    cv = av * wv
    kidx = l_ - max(abs(m_), abs(sv))
    Aval = spectral(sv, m_, cv, nb=50)[kidx]
    lamv = Aval - 2 * av * m_ * wv + av**2 * wv**2
    Kf = lambda rr: (rr**2 + av**2) * wv - av * m_
    Df = lambda rr: (rr - rp_) * (rr - rm__)
    qv = Kf(rp_) / (rp_ - rm__)

    def rhs(rr, yv):
        R_, dR_ = yv
        d2 = -((sv + 1) * 2 * (rr - mv) / Df(rr)) * dR_ - ((Kf(rr)**2 - 2j * sv * (rr - mv) * Kf(rr)) / Df(rr) + 4j * sv * wv * rr - lamv) / Df(rr) * R_
        return [dR_, d2]
    # two-term Frobenius start: R = u^alpha (1 + a1 u), alpha = -s - i q, u = r - r_+
    alpha = -sv - 1j * qv
    usym = sp.Symbol('u')
    # a1 from the ODE numerically: evaluate residual of u^alpha(1 + a1 u) at two small u (linear in a1)
    def resid(a1, uu):
        rr = rp_ + uu
        R_ = uu**alpha * (1 + a1 * uu)
        dR_ = alpha * uu**(alpha - 1) * (1 + a1 * uu) + uu**alpha * a1
        d2R = alpha * (alpha - 1) * uu**(alpha - 2) * (1 + a1 * uu) + 2 * alpha * uu**(alpha - 1) * a1
        return (d2R - rhs(rr, [R_, dR_])[1]) / uu**(alpha - 1)
    u0 = 1e-7
    r0_, r1_ = resid(0.0, u0), resid(1.0, u0)
    a1 = -r0_ / (r1_ - r0_)
    ust = 1e-3
    y0 = [ust**alpha * (1 + a1 * ust), alpha * ust**(alpha - 1) * (1 + a1 * ust) + ust**alpha * a1]
    sol = solve_ivp(rhs, [rp_ + ust, rmax], np.array(y0, dtype=complex), method='DOP853', rtol=1e-11, atol=1e-13, dense_output=True)
    return sol, dict(rp=rp_, rm=rm__, lam=lamv, q=qv, Df=Df, Kf=Kf)


def rstar(rr, mv, rp_, rm__):
    return rr + (2 * mv * rp_ / (rp_ - rm__)) * np.log(rr - rp_) - (2 * mv * rm__ / (rp_ - rm__)) * np.log(rr - rm__)


for (sv, l_, m_, av, wv) in ((0, 2, 2, 0.7, 0.5), (-2, 2, 2, 0.7, 0.5), (2, 2, 1, 0.5, 0.8), (-2, 3, -1, 0.9, 0.6)):
    sol, info = radial_numeric(sv, l_, m_, av, wv)
    # fit  R = B_inc e^{-i w r*}/r (1 + c1/r + c2/r^2) + B_ref e^{+i w r*}/r^{2s+1} (1 + d1/r + d2/r^2)  on [150, 400]
    rr = np.linspace(150.0, 400.0, 600)
    Rv = sol.sol(rr)[0]
    xs = rstar(rr, 1.0, info['rp'], info['rm'])
    if sv == 0:        # both behaviours are of the same order
        cols = [np.exp(-1j * wv * xs) / rr**(1 + p_) for p_ in range(3)] + [np.exp(1j * wv * xs) / rr**(1 + p_) for p_ in range(3)]
    elif sv > 0:       # e^{-i w r*}/r dominates
        cols = [np.exp(-1j * wv * xs) / rr**(1 + p_) for p_ in range(3)]
    else:              # e^{+i w r*}/r^{2s+1} dominates
        cols = [np.exp(1j * wv * xs) / rr**(2 * sv + 1 + p_) for p_ in range(3)]
    Mfit = np.array(cols).T
    scale = np.abs(Mfit).max(axis=0)
    coef, *_ = np.linalg.lstsq(Mfit / scale, Rv, rcond=None)
    relres = np.linalg.norm((Mfit / scale) @ coef - Rv) / np.linalg.norm(Rv)
    assert relres < 2e-6, (sv, l_, m_, relres)
    # Wronskian Delta^{s+1}(R1 R2' - R2 R1') with R2 = Delta^{-s} conj(R of -s ...) is tested in the next part of the chapter;
    # here: constancy of Delta^{s+1} W[R, R~] for a second, independent numerical solution
    def rhs2(rv, yv):
        Df, Kf = info['Df'], info['Kf']
        R_, dR_ = yv
        return [dR_, -((sv + 1) * 2 * (rv - 1.0) / Df(rv)) * dR_ - ((Kf(rv)**2 - 2j * sv * (rv - 1.0) * Kf(rv)) / Df(rv) + 4j * sv * wv * rv - info['lam']) / Df(rv) * R_]
    ra, rb = info['rp'] + 0.5, 30.0
    s1 = solve_ivp(rhs2, [ra, rb], np.array([1.0, 0.3j], dtype=complex), method='DOP853', rtol=1e-11, atol=1e-13, dense_output=True)
    Wv = []
    for rv in (ra, 5.0, 12.0, rb):
        y1, y2 = sol.sol(rv), s1.sol(rv)
        Wv.append(info['Df'](rv)**(sv + 1) * (y1[0] * y2[1] - y2[0] * y1[1]))
    assert max(abs(np.array(Wv) - Wv[0])) < 1e-6 * abs(Wv[0])
print("   ingoing solution: dominant asymptotic form at infinity (both forms for s = 0; fit residual < 2e-6), Wronskian constant: OK")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
