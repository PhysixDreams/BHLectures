#!/usr/bin/env python3
"""
Chapter 7 (teu): the Teukolsky equation -- part 1.

  A. Kinnersley tetrad operators and spin coefficients of Kerr: commutation relations, type D relations for Psi_2
  B. commutator lemma  [D-(p+1)eps+epsb+q rho-rhob](delta-p beta+q tau) = [delta-(p+1)beta-alphab+pib+q tau](D-p eps+q rho)
     and its primed version
  C. decoupled operators for Psi_0 and Psi_4 versus the Teukolsky master operator T_s (s = +2, -2); scalar wave operator (s = 0)
  D. Schwarzschild limit: the perturbed Weyl scalars of Chap. 3 obey the s = +-2 radial equations

Identities between differential operators are tested on functions exp(-i w t + i k phi) R(r) S(theta) with arbitrary R, S, w, k;
with cos(theta) -> x, sin(theta) -> y, the resulting expressions are rational functions of the symbols r, m, a, w, k, x, y and of the
values of R, S and their derivatives; they are checked to vanish identically modulo x^2 + y^2 = 1 (exact test).
"""
import time
import sys
import sympy as sp

T0 = time.time()
I = sp.I
t, r, th, ph = sp.symbols('t r theta phi', real=True)
m, a = sp.symbols('m a', positive=True)
w, kk = sp.symbols('omega k', real=True)
R = sp.Function('R')(r)
S = sp.Function('S')(th)
sn, cs = sp.sin(th), sp.cos(th)
Sig = r**2 + a**2 * cs**2
Dl = r**2 - 2 * m * r + a**2
rho = -1 / (r - I * a * cs)
rhob = -1 / (r + I * a * cs)

# tetrad operators
Dop = lambda F: (r**2 + a**2) / Dl * sp.diff(F, t) + sp.diff(F, r) + a / Dl * sp.diff(F, ph)
Kop = lambda F: ((r**2 + a**2) * sp.diff(F, t) - Dl * sp.diff(F, r) + a * sp.diff(F, ph)) / (2 * Sig)          # "Delta" of NP
dop = lambda F: (I * a * sn * sp.diff(F, t) + sp.diff(F, th) + I / sn * sp.diff(F, ph)) / (sp.sqrt(2) * (r + I * a * cs))
dbop = lambda F: (-I * a * sn * sp.diff(F, t) + sp.diff(F, th) - I / sn * sp.diff(F, ph)) / (sp.sqrt(2) * (r - I * a * cs))
# spin coefficients (Chap. 1)
mu = Dl / 2 * rho**2 * rhob
mub = Dl / 2 * rhob**2 * rho
gam = mu + (r - m) / 2 * rho * rhob
gamb = mub + (r - m) / 2 * rho * rhob
tau = -I * a * sn / sp.sqrt(2) * rho * rhob
taub = I * a * sn / sp.sqrt(2) * rho * rhob
pi_ = I * a * sn / sp.sqrt(2) * rho**2
pib = -I * a * sn / sp.sqrt(2) * rhob**2
bet = -cs / sn / (2 * sp.sqrt(2)) * rhob
betb = -cs / sn / (2 * sp.sqrt(2)) * rho
alp = pi_ - betb
alpb = pib - bet
eps = epsb = 0
Psi2 = m * rho**3

F = sp.exp(-I * w * t + I * kk * ph) * R * S
Rs = sp.symbols('R0:5')
Ss = sp.symbols('S0:5')
xv, sv = sp.symbols('x y')
Ex = sp.Symbol('E')


def _vanishes(e):
    """e: rational expression in r, m, a, omega, k, x = cos(theta), y = sin(theta), bilinear in (R_i) x (S_j).  Exact test: each coefficient
    of R_i S_j is put over a common denominator and its numerator is reduced modulo x^2 + y^2 - 1 as a polynomial in y; the remainder
    A(x) + y B(x) vanishes on the circle iff A = B = 0."""
    assert e.subs({Ri: 0 for Ri in Rs}) == 0 and e.subs({Sj: 0 for Sj in Ss}) == 0
    for X_ in (Rs, Ss):
        for Xi in X_:
            for Xj in X_:
                assert sp.diff(e, Xi, Xj) == 0
    for Ri in Rs:
        ei = sp.diff(e, Ri)
        if ei == 0:
            continue
        for Sj in Ss:
            c = sp.diff(ei, Sj)
            if c == 0:
                continue
            num = sp.expand(sp.fraction(sp.together(c))[0])
            if num == 0:
                continue
            if not sp.rem(sp.Poly(num, sv), sp.Poly(sv**2 + xv**2 - 1, sv)).is_zero:
                return False
    return True


def is_zero(expr):
    """expr: combination of F = exp(-i w t + i k phi) R(r) S(theta) and its derivatives.  EXACT test that expr vanishes identically:
    r, m, a, omega, k and the values of R, S and of their derivatives are kept as independent symbols."""
    e = expr
    for ex in expr.atoms(sp.exp):          # the factor exp(-i w t + i k phi), possibly written differently
        assert sp.expand(ex.args[0] - (-I * w * t + I * kk * ph)) == 0
        e = e.subs(ex, Ex)
    for n in range(4, 0, -1):
        e = e.subs(sp.Derivative(R, (r, n)), Rs[n]).subs(sp.Derivative(S, (th, n)), Ss[n])
    e = e.subs(sp.Derivative(R, r), Rs[1]).subs(sp.Derivative(S, th), Ss[1]).subs(R, Rs[0]).subs(S, Ss[0])
    assert not e.has(sp.Derivative) and not e.has(t) and not e.has(ph)
    e = e.subs({sp.tan(th): sv / xv, sp.cot(th): xv / sv}).subs({sp.cos(th): xv, sp.sin(th): sv})
    assert not e.has(th)
    e1 = e.subs(Ex, 1)
    # every term must carry exactly one factor exp(...): e is homogeneous of degree 1 in Ex
    assert _vanishes(e.subs(Ex, 2) - 2 * e1) and _vanishes(e.subs(Ex, 3) - 3 * e1)
    return _vanishes(e1)


print("A. commutators and type D relations")
assert is_zero(Kop(Dop(F)) - Dop(Kop(F)) - ((gam + gamb) * Dop(F) + (eps + epsb) * Kop(F) - (taub + pi_) * dop(F) - (tau + pib) * dbop(F)))
assert is_zero(dop(Dop(F)) - Dop(dop(F)) - ((alpb + bet - pib) * Dop(F) - (rhob + eps - epsb) * dop(F)))
assert is_zero(dop(Kop(F)) - Kop(dop(F)) - ((tau - alpb - bet) * Kop(F) + (mu - gam + gamb) * dop(F)))
assert is_zero(dbop(dop(F)) - dop(dbop(F)) - ((mub - mu) * Dop(F) + (rhob - rho) * Kop(F) + (alp - betb) * dop(F) + (bet - alpb) * dbop(F)))
for lhs, rhs in ((Dop(Psi2), 3 * rho * Psi2), (Kop(Psi2), -3 * mu * Psi2), (dop(Psi2), 3 * tau * Psi2), (dbop(Psi2), -3 * pi_ * Psi2)):
    assert is_zero((lhs - rhs) * F)
print("   OK")

print("B. commutator lemma")
p_, q_ = sp.symbols('p q')
lhs = (lambda G: Dop(G) + (-(p_ + 1) * eps + epsb + q_ * rho - rhob) * G)(dop(F) + (-p_ * bet + q_ * tau) * F)
rhs = (lambda G: dop(G) + (-(p_ + 1) * bet - alpb + pib + q_ * tau) * G)(Dop(F) + (-p_ * eps + q_ * rho) * F)
assert is_zero(lhs - rhs)   # p, q symbolic
# primed version: D -> K, delta -> deltab, eps -> -gam, rho -> -mu, beta -> -alpha, tau -> -pi, alphab -> -betab, pib -> -taub, rhob -> -mub, epsb -> -gamb
lhs = (lambda G: Kop(G) + ((p_ + 1) * gam - gamb - q_ * mu + mub) * G)(dbop(F) + (p_ * alp - q_ * pi_) * F)
rhs = (lambda G: dbop(G) + ((p_ + 1) * alp + betb - taub - q_ * pi_) * G)(Kop(F) + (p_ * gam - q_ * mu) * F)
assert is_zero(lhs - rhs)   # p, q symbolic
print("   OK")

print("C. decoupled operators and the Teukolsky master operator")


def Teuk(s, G):
    return (((r**2 + a**2)**2 / Dl - a**2 * sn**2) * sp.diff(G, t, 2) + 4 * m * a * r / Dl * sp.diff(G, t, ph) + (a**2 / Dl - 1 / sn**2) * sp.diff(G, ph, 2)
            - Dl**(-s) * sp.diff(Dl**(s + 1) * sp.diff(G, r), r) - sp.diff(sn * sp.diff(G, th), th) / sn
            - 2 * s * (a * (r - m) / Dl + I * cs / sn**2) * sp.diff(G, ph) - 2 * s * (m * (r**2 - a**2) / Dl - r - I * a * cs) * sp.diff(G, t)
            + (s**2 * cs**2 / sn**2 - s) * G)


O0 = (lambda G: Dop(G) + (-3 * eps + epsb - 4 * rho - rhob) * G)(Kop(F) + (-4 * gam + mu) * F) \
    - (lambda G: dop(G) + (pib - alpb - 3 * bet - 4 * tau) * G)(dbop(F) + (pi_ - 4 * alp) * F) - 3 * Psi2 * F
assert is_zero(2 * Sig * O0 - Teuk(2, F))
print("   2 Sigma O_0 = T_{+2}: OK")
F4 = rho**4 * F
O4 = (lambda G: Kop(G) + (3 * gam - gamb + 4 * mu + mub) * G)(Dop(F4) + (4 * eps - rho) * F4) \
    - (lambda G: dbop(G) + (-taub + betb + 3 * alp + 4 * pi_) * G)(dop(F4) + (-tau + 4 * bet) * F4) - 3 * Psi2 * F4
assert is_zero(2 * Sig * O4 / rho**4 - Teuk(-2, F))
print("   2 Sigma rho^-4 O_4 rho^4 = T_{-2}: OK")
# intermediate formulas of the hand proof (Sec. 7.4)
zeta, zetab = r - I * a * cs, r + I * a * cs
Kc = lambda G: (r**2 + a**2) * sp.diff(G, t) + a * sp.diff(G, ph)
Qc = lambda G: I * a * sn * sp.diff(G, t) + I / sn * sp.diff(G, ph)
Dn = lambda n, sg, G: sp.diff(G, r) + sg * Kc(G) / Dl + n * 2 * (r - m) / Dl * G
Ln = lambda n, sg, G: sp.diff(G, th) + sg * Qc(G) + n * cs / sn * G
assert is_zero(Dop(F) - Dn(0, 1, F)) and is_zero(Kop(F) + Dl / (2 * Sig) * Dn(0, -1, F))
assert is_zero(dop(F) - Ln(0, 1, F) / (sp.sqrt(2) * zetab)) and is_zero(dbop(F) - Ln(0, -1, F) / (sp.sqrt(2) * zeta))
radial_block = (lambda G: Dop(G) + (-4 * rho - rhob) * G)(Kop(F) + (-4 * gam + mu) * F)
assert is_zero(radial_block + (lambda G: Dn(0, 1, G) + 3 / zeta * G)(Dl * (Dn(2, -1, F) - 3 / zeta * F)) / (2 * Sig))
assert is_zero(radial_block + (Dn(0, 1, Dl * Dn(2, -1, F)) - 6 / zeta * Kc(F) + 6 * (r - m) / zeta * F - 6 * Dl / zeta**2 * F) / (2 * Sig))
angular_block = (lambda G: dop(G) + (pib - alpb - 3 * bet - 4 * tau) * G)(dbop(F) + (pi_ - 4 * alp) * F)
assert is_zero(angular_block - (lambda G: Ln(-1, 1, G) + 3 * I * a * sn / zeta * G)(Ln(2, -1, F) - 3 * I * a * sn / zeta * F) / (2 * Sig))
assert is_zero(angular_block - (Ln(-1, 1, Ln(2, -1, F)) - 6 * I * a * sn / zeta * Qc(F) + 6 * I * a * cs / zeta * F + 6 * a**2 * sn**2 / zeta**2 * F) / (2 * Sig))
assert is_zero(2 * Sig * O0 - (-Dn(0, 1, Dl * Dn(2, -1, F)) - Ln(-1, 1, Ln(2, -1, F)) + 6 * zetab * sp.diff(F, t)))
assert is_zero(2 * Sig * O4 / rho**4 - (-Dl * Dn(-1, -1, Dn(0, 1, F)) - Ln(-1, -1, Ln(2, 1, F)) - 6 * zetab * sp.diff(F, t)))
rb4 = (lambda G: Kop(G) + (3 * gam - gamb + 4 * mu + mub) * G)(Dop(F4) - rho * F4)
assert is_zero(rb4 * zeta**4 + (Dl * Dn(-1, -1, Dn(0, 1, F)) + 6 / zeta * Kc(F) + 6 * (r - m) / zeta * F - 6 * Dl / zeta**2 * F) / (2 * Sig))
ab4 = (lambda G: dbop(G) + (-taub + betb + 3 * alp + 4 * pi_) * G)(dop(F4) + (-tau + 4 * bet) * F4)
assert is_zero(ab4 * zeta**4 - (Ln(-1, -1, Ln(2, 1, F)) + 6 * I * a * sn / zeta * Qc(F) + 6 * I * a * cs / zeta * F + 6 * a**2 * sn**2 / zeta**2 * F) / (2 * Sig))
assert is_zero(Dn(0, 1, Dl * Dn(2, -1, F)) - (Dl**(-2) * sp.diff(Dl**3 * sp.diff(F, r), r) - Kc(Kc(F)) / Dl + 4 * (r - m) / Dl * Kc(F) - 2 * r * sp.diff(F, t) + 4 * F))
assert is_zero(Dl * Dn(-1, -1, Dn(0, 1, F)) - (Dl**2 * sp.diff(sp.diff(F, r) / Dl, r) - Kc(Kc(F)) / Dl - 4 * (r - m) / Dl * Kc(F) + 2 * r * sp.diff(F, t)))
for sg in (1, -1):
    assert is_zero(Ln(-1, sg, Ln(2, -sg, F)) - (sp.diff(sn * sp.diff(F, th), th) / sn - Qc(Qc(F)) + sg * 2 * I * a * cs * sp.diff(F, t)
                                                + sg * 4 * I * cs / sn**2 * sp.diff(F, ph) - (2 + 4 * cs**2 / sn**2) * F))
assert is_zero(sp.diff(Kc(F), r) - Kc(sp.diff(F, r)) - 2 * r * sp.diff(F, t))
assert is_zero(sp.diff(Qc(F), th) - Qc(sp.diff(F, th)) - I * a * cs * sp.diff(F, t) + I * cs / sn**2 * sp.diff(F, ph))
assert is_zero(Kc(F) + I * a * sn * Qc(F) - Sig * sp.diff(F, t))
assert is_zero(Kc(Kc(F)) / Dl + Qc(Qc(F)) - (((r**2 + a**2)**2 / Dl - a**2 * sn**2) * sp.diff(F, t, 2) + 4 * m * a * r / Dl * sp.diff(F, t, ph)
                                             + (a**2 / Dl - 1 / sn**2) * sp.diff(F, ph, 2)))
assert sp.simplify((r - m) * (r**2 + a**2) / Dl - 2 * r - (m * (r**2 - a**2) / Dl - r)) == 0
for lhs, rhs in ((mu, -Dl / (2 * Sig * zeta)), (gam, mu + (r - m) / (2 * Sig)), (tau, -I * a * sn / (sp.sqrt(2) * Sig)), (pi_, I * a * sn / (sp.sqrt(2) * zeta**2)),
                 (bet, cs / sn / (2 * sp.sqrt(2) * zetab)), (Psi2, -m / zeta**3), (-3 * Dl / zeta * 2 * (r - m) / Dl - 6 * I * a * cs / zeta
                                                                                + (6 * (Dl - a**2 * sn**2) + 6 * m * zetab) / zeta**2, 0)):
    assert is_zero((lhs - rhs) * F)
print("   intermediate formulas of the hand proof (radial and angular blocks, Chandrasekhar-type forms): OK")
# scalar wave operator: inverse Kerr metric from the tetrad, g^{mu nu} = -l k - k l + m mb + mb m ; sqrt(-g) = Sigma sin(theta)
X = [t, r, th, ph]
lv = [(r**2 + a**2) / Dl, 1, 0, a / Dl]
kv = [(r**2 + a**2) / (2 * Sig), -Dl / (2 * Sig), 0, a / (2 * Sig)]
mv = [I * a * sn / (sp.sqrt(2) * (r + I * a * cs)), 0, 1 / (sp.sqrt(2) * (r + I * a * cs)), I / (sn * sp.sqrt(2) * (r + I * a * cs))]
mbv = [-I * a * sn / (sp.sqrt(2) * (r - I * a * cs)), 0, 1 / (sp.sqrt(2) * (r - I * a * cs)), -I / (sn * sp.sqrt(2) * (r - I * a * cs))]
ginv = sp.zeros(4, 4)
ginv[0, 0] = -((r**2 + a**2)**2 - a**2 * Dl * sn**2) / (Sig * Dl)
ginv[0, 3] = ginv[3, 0] = -2 * m * a * r / (Sig * Dl)
ginv[3, 3] = (Dl - a**2 * sn**2) / (Sig * Dl * sn**2)
ginv[1, 1] = Dl / Sig
ginv[2, 2] = 1 / Sig
for i in range(4):
    for j in range(4):
        d_ = ginv[i, j] - (-lv[i] * kv[j] - kv[i] * lv[j] + mv[i] * mbv[j] + mbv[i] * mv[j])
        assert is_zero(d_ * F)
box = sum(sp.diff(Sig * sn * ginv[i, j] * sp.diff(F, X[j]), X[i]) for i in range(4) for j in range(4)) / (Sig * sn)
assert is_zero(Sig * box + Teuk(0, F))
print("   Sigma Box = - T_0: OK")
# negative controls: the exact test must reject wrong identities
assert not is_zero(F * cs) and not is_zero(F - R * S * sp.exp(-I * w * t + I * kk * ph) * (1 + a)) and not is_zero(sp.diff(F, r) * sn - sp.diff(F, th) / zeta)
assert not is_zero(2 * Sig * O0 - Teuk(2, F) + sp.Rational(1, 1000) * I * a * cs * sp.diff(F, t))
assert not is_zero(2 * Sig * O0 - Teuk(2, F) + 6 * Sig * Psi2 * F / 100)
assert not is_zero(2 * Sig * O4 / rho**4 - Teuk(2, F)) and not is_zero(2 * Sig * (O4 / rho) / rho**3 - Teuk(-2, F) + F / sn**2 - F * (1 + cs**2 / sn**2) + F / 7)
assert not is_zero(Sig * box + Teuk(0, F) + sp.diff(F, ph, 2) * (sn**2 + cs**2 - 1 + sp.Rational(1, 10**6)))
assert is_zero(sp.diff(F, ph, 2) * (sn**2 + cs**2 - 1) / zeta**3)
print("   negative controls: OK")
# separated form
lamS = sp.Symbol('lambda')
Kr = (r**2 + a**2) * w - a * kk
rad = lambda s: Dl**(-s) * sp.diff(Dl**(s + 1) * sp.diff(R, r), r) + ((Kr**2 - 2 * I * s * (r - m) * Kr) / Dl + 4 * I * s * w * r - lamS) * R
ang = lambda s: sp.diff(sn * sp.diff(S, th), th) / sn + (a**2 * w**2 * cs**2 - kk**2 / sn**2 - 2 * a * w * s * cs - 2 * kk * s * cs / sn**2 - s**2 * cs**2 / sn**2 + s
                                                         + lamS - a**2 * w**2 + 2 * a * w * kk) * S
for s in (2, -2, 0, 1, -1):
    assert is_zero(Teuk(s, F) + (rad(s) * S + ang(s) * R) * sp.exp(-I * w * t + I * kk * ph))
print("   separation: T_s[e^{-iwt+ik phi} R S] = -e^{...} (S x radial + R x angular), with symbolic separation constant lambda (A = lambda + 2 a k w - a^2 w^2): OK")

print("   (%d s)" % (time.time() - T0))
print("D. Schwarzschild limit and Chap. 3")
f = 1 - 2 * m / r
Psi = sp.Function('Psi')(t, r)
ell = sp.Symbol('ell', positive=True)
lam_ = (ell - 1) * (ell + 2)
V2 = f * (ell * (ell + 1) / r**2 - 6 * m / r**3)
VZ = f * (lam_**2 * (lam_ + 2) * r**3 + 6 * lam_**2 * m * r**2 + 36 * lam_ * m**2 * r + 72 * m**3) / (r**3 * (lam_ * r + 6 * m)**2)
B_ = (lam_ * r**2 - 3 * lam_ * m * r - 6 * m**2) / ((r - 2 * m) * (lam_ * r + 6 * m))
dx = lambda G: f * sp.diff(G, r)
Dl0 = r**2 - 2 * m * r


# a solution Psi(t, r) of the master equation is represented at fixed t by u = Psi and p = d_t Psi (functions of r);
# the time derivative acts on expressions in (u, p) by  u -> p,  p -> A u,  A := f d_r f d_r - V
u = sp.Function('u')(r)
p = sp.Function('p')(r)
tmp = sp.Function('tmp')(r)


def make_ops(V, fn):
    dxn = lambda G: fn * sp.diff(G, r)
    A = lambda G: dxn(dxn(G)) - V * G
    Tm = lambda E: E.subs(p, tmp).subs(u, p).subs(tmp, A(u)).doit()
    return Tm, (lambda E: Tm(E) + dxn(E)), (lambda E: Tm(E) - dxn(E))


def radial_teuk(s, G, Tm):       # a = 0, angular eigenvalue (l - s)(l + s + 1) for the spin-weighted spherical harmonic
    return r**4 / Dl0 * Tm(Tm(G)) - Dl0**(-s) * sp.diff(Dl0**(s + 1) * sp.diff(G, r), r) - 2 * s * (m * r**2 / Dl0 - r) * Tm(G) + (ell - s) * (ell + s + 1) * G


def vanishes(e):
    e = sp.expand(e.doit())
    ds = sorted(e.atoms(sp.Derivative), key=str) + [u, p]
    rest = e
    for d_ in ds:
        cfc = e.coeff(d_)
        rest = rest - cfc * d_
        if sp.simplify(cfc) != 0:
            return False
    return sp.simplify(sp.expand(rest)) == 0


for name, V, coef in (('odd', V2, 2 * (r - 3 * m) / r**2), ('even', VZ, 2 * f * B_ / r)):
    for (mv_, lv_) in ((1, 2), (sp.Rational(3, 2), 3), (1, 5)):          # exact rational values of m and l (rational functions of r remain)
        num = {m: mv_, ell: lv_}
        Tm, Dp, Dm = make_ops(V.subs(num), f.subs(num))
        P0 = (Dp(Dp(u)) + coef.subs(num) * Dp(u)) / (r * f.subs(num)**2)                # radial part of delta Psi_0
        P4 = (Dm(Dm(u)) - coef.subs(num) * Dm(u)) / r                                   # radial part of delta Psi_4
        for s, G in ((2, P0), (-2, r**4 * P4)):
            assert vanishes(radial_teuk(s, G, Tm).subs(num)), (name, s, mv_, lv_)
print("   delta Psi_0 and r^4 delta Psi_4 of Chap. 3 (both parities) obey the s = +2 and s = -2 equations with a = 0: OK")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
