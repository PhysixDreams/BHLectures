#!/usr/bin/env python3
"""
Appendix A (swh): spin-weighted spherical harmonics -- symbolic checks (SymPy).

Conventions (unit sphere, coordinates (theta, phi), orthonormal dyad e_theta = d_theta,
e_phi = (1/sin theta) d_phi, complex dyad m = (e_theta + i e_phi)/sqrt(2)):
  eth  eta = -(sin)^s  (d_theta + i/sin d_phi) [ (sin)^(-s) eta ]     (raises the spin weight)
  eth' eta = -(sin)^(-s) (d_theta - i/sin d_phi) [ (sin)^s eta ]      (lowers the spin weight)
  sY_lm = sqrt((l-s)!/(l+s)!) eth^s Y_lm            (0 <= s <= l)
  sY_lm = (-1)^s sqrt((l+s)!/(l-s)!) eth'^(-s) Y_lm (-l <= s <= 0)
"""
import sympy as sp
from sympy import sin, cos, cot, sqrt, I, pi, factorial, Rational, binomial, exp, conjugate

th, ph = sp.symbols('theta phi', real=True)
LMAX = 3
MONE = sp.Integer(-1)   # (-1)**n with a negative Python integer n would give a float

def simp(e):
    return sp.simplify(sp.expand_trig(sp.expand(e.rewrite(sp.exp).rewrite(sp.cos))))

import mpmath
mpmath.mp.dps = 40
PTS = ((mpmath.mpf(7) / 10, mpmath.mpf(3) / 10), (mpmath.mpf(19) / 10, -mpmath.mpf(21) / 10), (mpmath.mpf(14) / 5, mpmath.mpf(22) / 5))

def iszero(e):
    """Numerical test (40 digits, three generic points) that an expression of (theta, phi) vanishes."""
    e = sp.sympify(e)
    if e == 0:
        return True
    f = sp.lambdify((th, ph), e, 'mpmath')
    return all(abs(f(a, b)) < mpmath.mpf(10)**(-30) for (a, b) in PTS)

def eth(eta, s):
    return -(sp.diff(eta, th) + I / sin(th) * sp.diff(eta, ph) - s * cot(th) * eta)

def ethp(eta, s):
    return -(sp.diff(eta, th) - I / sin(th) * sp.diff(eta, ph) + s * cot(th) * eta)

# ---------------------------------------------------------------------------------------
print("1. dyad and connection on the unit sphere")
q = sp.diag(1, sin(th)**2)
qi = q.inv()
X = [th, ph]
Gam = [[[sum(qi[c, d] * (sp.diff(q[d, a], X[b]) + sp.diff(q[d, b], X[a]) - sp.diff(q[a, b], X[d])) for d in range(2)) / 2
         for b in range(2)] for a in range(2)] for c in range(2)]
m = [1 / sqrt(2), I / (sqrt(2) * sin(th))]
mb = [1 / sqrt(2), -I / (sqrt(2) * sin(th))]

def nab_vec(u, v):   # (nabla_u v)^c
    return [sp.simplify(sum(u[a] * (sp.diff(v[c], X[a]) + sum(Gam[c][a][b] * v[b] for b in range(2))) for a in range(2))) for c in range(2)]

r1 = nab_vec(m, m); r2 = nab_vec(mb, m); r3 = nab_vec(m, mb)
assert all(sp.simplify(r1[c] - cot(th) / sqrt(2) * m[c]) == 0 for c in range(2))
assert all(sp.simplify(r2[c] + cot(th) / sqrt(2) * m[c]) == 0 for c in range(2))
assert all(sp.simplify(r3[c] + cot(th) / sqrt(2) * mb[c]) == 0 for c in range(2))
assert sp.simplify(sum(q[a, b] * m[a] * mb[b] for a in range(2) for b in range(2)) - 1) == 0
assert sp.simplify(sum(q[a, b] * m[a] * m[b] for a in range(2) for b in range(2))) == 0
# eps_a^b m^a = -i m^b  with eps(e_theta, e_phi) = 1
eps = sp.Matrix([[0, sin(th)], [-sin(th), 0]])
epsm = [sp.simplify(sum(m[a] * eps[a, d] * qi[d, b] for a in range(2) for d in range(2))) for b in range(2)]
assert all(sp.simplify(epsm[b] + I * m[b]) == 0 for b in range(2))
print("   nabla_m m = (cot/sqrt2) m, nabla_mbar m = -(cot/sqrt2) m, nabla_m mbar = -(cot/sqrt2) mbar, eps_a^b m^a = -i m^b: OK")

# ---------------------------------------------------------------------------------------
print("2. operators eth, eth' on a generic function")
s = sp.Symbol('s')
eta = sp.Function('eta')(th, ph)
gtest = (1 + th**2) * sp.exp(I * ph * Rational(7, 10)) + sin(th * ph) + th * ph**2   # generic concrete function

def gen0(e):
    """True if the expression (linear in eta and its derivatives, depending on s) vanishes identically:
    exact simplification first, then numerical test with a generic function and several s."""
    e0 = sp.simplify(e)
    if e0 == 0:
        return True
    for sval in (Rational(-5, 2), -1, 0, 2, Rational(7, 3)):
        ee = e.subs(s, sval).subs(eta, gtest).doit()
        if not iszero(ee):
            return False
    return True

# equivalent forms
f1 = -sin(th)**s * (sp.diff(sin(th)**(-s) * eta, th) + I / sin(th) * sp.diff(sin(th)**(-s) * eta, ph))
assert gen0(f1 - eth(eta, s))
f2 = -sin(th)**(-s) * (sp.diff(sin(th)**s * eta, th) - I / sin(th) * sp.diff(sin(th)**s * eta, ph))
assert gen0(f2 - ethp(eta, s))
assert gen0(ethp(eth(eta, s), s + 1) - eth(ethp(eta, s), s - 1) - 2 * s * eta)
lap = sp.diff(sin(th) * sp.diff(eta, th), th) / sin(th) + sp.diff(eta, ph, 2) / sin(th)**2
op = lap + 2 * I * s * cos(th) / sin(th)**2 * sp.diff(eta, ph) - s**2 * cot(th)**2 * eta + s * eta
assert gen0(ethp(eth(eta, s), s + 1) - op)
assert gen0(eth(ethp(eta, s), s - 1) - (op - 2 * s * eta))
print("   (eth' eth - eth eth') eta = 2 s eta;  eth' eth = Lap + 2 i s cos/sin^2 d_phi - s^2 cot^2 + s: OK")

# covariant form: eth eta = -sqrt2 (nabla T)(m,...,m ; m), eth' eta = -sqrt2 (nabla T)(m,...,m ; mbar), T = eta mbar^s (s = 1, 2)
def low(v):
    return [sp.simplify(sum(q[a, b] * v[b] for b in range(2))) for a in range(2)]
ml, mbl = low(m), low(mb)
for sv in (1, 2, -1, -2):
    base = mbl if sv > 0 else ml       # T = eta mbar_a...mbar_a (s>0) or eta m_a...m_a (s<0)
    probe = m if sv > 0 else mb
    n = abs(sv)
    import itertools
    T = {idx: eta * sp.prod([base[i] for i in idx]) for idx in itertools.product(range(2), repeat=n)}
    def nabT(idx, c):
        e = sp.diff(T[idx], X[c])
        for k in range(n):
            for d in range(2):
                j = list(idx); j[k] = d
                e -= Gam[d][c][idx[k]] * T[tuple(j)]
        return e
    for (vec, opr, name) in ((m, eth(eta, sv), 'eth'), (mb, ethp(eta, sv), "eth'")):
        val = sum(nabT(idx, c) * sp.prod([probe[i] for i in idx]) * vec[c] for idx in T for c in range(2))
        assert gen0(-sqrt(2) * val - opr), (sv, name)
print("   eth eta = -sqrt2 (nabla_m T)(...), eth' eta = -sqrt2 (nabla_mbar T)(...) for s = 1, 2, -1, -2: OK")

# ---------------------------------------------------------------------------------------
print("3. spin-weighted spherical harmonics up to l = %d" % LMAX)
def Y(l, mm):
    """Y_lm with the Condon-Shortley phase, from Rodrigues' formula (no call to sympy's Ynm)."""
    xx = sp.Symbol('xx')
    ma = abs(mm)
    P = sp.diff((xx**2 - 1)**l, xx, l) / (2**l * factorial(l))
    Plm = sp.diff(P, xx, ma).subs(xx, cos(th)) * sin(th)**ma
    y = MONE**ma * sqrt(Rational(2 * l + 1) / (4 * pi) * factorial(l - ma) / factorial(l + ma)) * sp.expand(Plm) * exp(I * ma * ph)
    if mm < 0:
        y = MONE**ma * y.subs(ph, -ph)     # Y_{l,-m} = (-1)^m conj(Y_lm)
    return y

for l in range(LMAX + 1):
    for mm in range(-l, l + 1):
        assert iszero(Y(l, mm) - sp.Ynm(l, mm, th, ph).expand(func=True)), (l, mm)

sY = {}
for l in range(LMAX + 1):
    for mm in range(-l, l + 1):
        y = Y(l, mm)
        sY[(0, l, mm)] = y
        cur = y
        for sv in range(1, l + 1):
            cur = sp.factor_terms(sp.expand(eth(cur, sv - 1)))
            sY[(sv, l, mm)] = sqrt(factorial(l - sv) / factorial(l + sv)) * cur
        assert iszero(eth(cur, l)), "eth^(l+1) Y != 0"
        cur = y
        for sv in range(1, l + 1):
            cur = sp.factor_terms(sp.expand(ethp(cur, -(sv - 1))))
            sY[(-sv, l, mm)] = MONE**sv * sqrt(factorial(l - sv) / factorial(l + sv)) * cur
        assert iszero(ethp(cur, -l)), "eth'^(l+1) Y != 0"

for (sv, l, mm), y in sY.items():
    # ladder relations
    if sv < l:
        assert iszero(eth(y, sv) - sqrt((l - sv) * (l + sv + 1)) * sY[(sv + 1, l, mm)]), (sv, l, mm)
    else:
        assert iszero(eth(y, sv))
    if sv > -l:
        assert iszero(ethp(y, sv) + sqrt((l + sv) * (l - sv + 1)) * sY[(sv - 1, l, mm)]), (sv, l, mm)
    else:
        assert iszero(ethp(y, sv))
    assert iszero(ethp(eth(y, sv), sv + 1) + (l - sv) * (l + sv + 1) * y)
    # complex conjugation and parity
    assert iszero(conjugate(y) - MONE**(mm + sv) * sY[(-sv, l, -mm)]), ('conj', sv, l, mm)
    par = y.subs({th: pi - th, ph: ph + pi}, simultaneous=True)
    assert iszero(par - MONE**l * sY[(-sv, l, mm)]), ('parity', sv, l, mm)
print("   ladder relations, eigenvalue equation, conjugation and parity: OK")

# closed-form (Goldberg et al. 1967) expression
def goldberg(sv, l, mm, regular=False):
    tot = 0
    for r in range(0, l - sv + 1):
        k = r + sv - mm
        if k < 0 or k > l + sv:
            continue
        p = 2 * r + sv - mm
        assert 0 <= p <= 2 * l
        ang = sin(th / 2)**(2 * l - p) * cos(th / 2)**p if regular else sin(th / 2)**(2 * l) * cot(th / 2)**p
        tot += binomial(l - sv, r) * binomial(l + sv, k) * MONE**(l - r - sv) * ang
    return MONE**mm * sqrt(factorial(l + mm) * factorial(l - mm) * (2 * l + 1) / (4 * pi * factorial(l + sv) * factorial(l - sv))) \
        * tot * exp(I * mm * ph)
for key, y in sY.items():
    assert iszero(y - goldberg(*key)), ('goldberg', key)
print("   closed-form sum (A.x): OK")

# Rodrigues-type formulas
x = sp.Symbol('x', real=True)
for (sv, l, mm), y in sY.items():
    Th = (Y(l, mm).subs(ph, 0)).subs(cos(th), x)
    Th = Th.subs(sin(th), sqrt(1 - x**2))
    w = ((1 + x) / (1 - x))**Rational(mm, 2)
    if sv >= 0:
        F = sqrt(factorial(l - sv) / factorial(l + sv)) * (1 - x**2)**Rational(sv, 2) / w * sp.diff(w * Th, x, sv)
    else:
        n = -sv
        F = MONE**n * sqrt(factorial(l - n) / factorial(l + n)) * (1 - x**2)**Rational(n, 2) * w * sp.diff(Th / w, x, n)
    F = F.subs(x, cos(th)) * exp(I * mm * ph)
    assert iszero(y - F), ('rodrigues', sv, l, mm)
print("   Rodrigues-type formulas: OK")

# orthonormality (numerical quadrature, 40 digits) and sum rule
for sv in range(-3, 4):
    keys = [(l, mm) for l in range(abs(sv), LMAX + 1) for mm in range(-l, l + 1)]
    for i, (l1, m1) in enumerate(keys):
        for (l2, m2) in keys[i:]:
            if m1 != m2:
                continue   # the phi-integral of exp(i (m1 - m2) phi) vanishes
            # the closed form (checked above) is used, written without singular factors:
            # sin^(2l)(theta/2) cot^p(theta/2) = sin^(2l-p)(theta/2) cos^p(theta/2), 0 <= p <= 2l
            f = sp.lambdify(th, (goldberg(sv, l1, m1, regular=True) * conjugate(goldberg(sv, l2, m2, regular=True)) * sin(th)).subs(ph, 0), 'mpmath')
            val = 2 * mpmath.pi * mpmath.quad(f, [0, mpmath.pi / 2, mpmath.pi])
            assert abs(val - (1 if l1 == l2 else 0)) < mpmath.mpf(10)**(-30), (sv, l1, m1, l2, m2, val)
    for l in range(abs(sv), LMAX + 1):
        tot = sum(sY[(sv, l, mm)] * conjugate(sY[(sv, l, mm)]) for mm in range(-l, l + 1))
        assert iszero(tot - Rational(2 * l + 1) / (4 * pi)), ('sum rule', sv, l)
print("   orthonormality and sum rule sum_m |sY_lm|^2 = (2l+1)/(4 pi): OK")

# ---------------------------------------------------------------------------------------
print("4. vector and tensor harmonics")
def cov1(v):      # D_a v_b
    return [[sp.diff(v[b], X[a]) - sum(Gam[c][a][b] * v[c] for c in range(2)) for b in range(2)] for a in range(2)]
epsud = [[sp.simplify(sum(eps[a, d] * qi[d, b] for d in range(2))) for b in range(2)] for a in range(2)]   # eps_a^b
for l in range(1, LMAX + 1):
    for mm in range(-l, l + 1):
        y = sY[(0, l, mm)]
        Ya = [sp.diff(y, X[a]) for a in range(2)]
        Xa = [-sum(epsud[a][b] * Ya[b] for b in range(2)) for a in range(2)]
        DDY = cov1(Ya)
        Yab = [[DDY[a][b] + Rational(l * (l + 1), 2) * q[a, b] * y for b in range(2)] for a in range(2)]
        Xab = [[-Rational(1, 2) * sum(epsud[a][c] * DDY[b][c] + epsud[b][c] * DDY[a][c] for c in range(2)) for b in range(2)] for a in range(2)]
        # dyad components
        assert iszero(sum(Ya[a] * m[a] for a in range(2)) + sqrt(Rational(l * (l + 1), 2)) * sY[(1, l, mm)])
        assert iszero(sum(Xa[a] * m[a] for a in range(2)) + I * sqrt(Rational(l * (l + 1), 2)) * sY[(1, l, mm)])
        assert iszero(sum(Ya[a] * mb[a] for a in range(2)) - sqrt(Rational(l * (l + 1), 2)) * sY[(-1, l, mm)])
        assert iszero(sum(Xa[a] * mb[a] for a in range(2)) + I * sqrt(Rational(l * (l + 1), 2)) * sY[(-1, l, mm)])
        assert iszero(sum(qi[a, b] * Yab[a][b] for a in range(2) for b in range(2)))
        assert iszero(sum(qi[a, b] * Xab[a][b] for a in range(2) for b in range(2)))
        if l >= 2:
            N2 = sqrt(Rational((l - 1) * l * (l + 1) * (l + 2), 1)) / 2
            assert iszero(sum(Yab[a][b] * m[a] * m[b] for a in range(2) for b in range(2)) - N2 * sY[(2, l, mm)])
            assert iszero(sum(Xab[a][b] * m[a] * m[b] for a in range(2) for b in range(2)) - I * N2 * sY[(2, l, mm)])
            assert iszero(sum(Yab[a][b] * mb[a] * mb[b] for a in range(2) for b in range(2)) - N2 * sY[(-2, l, mm)])
            assert iszero(sum(Xab[a][b] * mb[a] * mb[b] for a in range(2) for b in range(2)) + I * N2 * sY[(-2, l, mm)])
        else:
            assert all(iszero(Yab[a][b]) and iszero(Xab[a][b]) for a in range(2) for b in range(2))
        # divergences
        divY = sum(qi[a, b] * DDY[a][b] for a in range(2) for b in range(2))
        assert iszero(divY + l * (l + 1) * y)
        DX = cov1(Xa)
        assert iszero(sum(qi[a, b] * DX[a][b] for a in range(2) for b in range(2)))
print("   Y_a, X_a, Y_ab, X_ab versus spin-weighted harmonics of weight +-1, +-2; traces; divergences: OK")

# ---------------------------------------------------------------------------------------
print("5. table of low-order harmonics (LaTeX)")
def nice(e):
    e = sp.simplify(e / exp(I * 0))
    return sp.latex(sp.factor(sp.simplify(e)))
for (sv, l) in ((1, 1), (-1, 1), (2, 2), (-2, 2)):
    for mm in range(-l, l + 1):
        print("   s=%2d l=%d m=%2d : %s" % (sv, l, mm, sp.simplify(sY[(sv, l, mm)].rewrite(cos))))
print("ALL CHECKS PASSED")
