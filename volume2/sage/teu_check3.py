#!/usr/bin/env python3
"""
Chapter 7 (teu): the Teukolsky equation -- part 3 (Teukolsky-Starobinsky identities).

  A. exact proof, in the Weyl algebra with polynomial coefficients and symbolic parameters, of the intertwining relation
     O~ T = T O and of the identity T~ T = Pi(O) for the operators of Sec. 7.7.2
  B. reduced forms of the radial and angular operators for s = +-2, dictionaries, Starobinsky constants
  C. numerical check of the angular identities (sign and value of the constant D)
  D. numerical check of the radial identities on the ingoing solution (factor Gamma, constant C)
"""
import time
from math import comb
import numpy as np
import sympy as sp
from numpy.polynomial import Polynomial as NP
from scipy.special import roots_jacobi, eval_jacobi, jacobi as sjacobi
from scipy.integrate import solve_ivp

T0 = time.time()
I = sp.I

# ----------------------------------------------------------------------------------------------------------------------
print("A. Weyl algebra: intertwining and T~ T = Pi(O)")
y = sp.Symbol('y')
p2, p1, p0, k2, k1, k0 = sp.symbols('p2 p1 p0 k2 k1 k0')
GENS = (y, p2, p1, p0, k2, k1, k0)


class Op:
    """element of the Weyl algebra: sum_j c_j(y) d^j, d = d/dy, with coefficients polynomial in y and in the six parameters"""

    def __init__(self, c):
        c = [sp.Poly(x, *GENS) for x in c]
        while len(c) > 1 and c[-1].is_zero:
            c.pop()
        self.c = c

    def __add__(self, o):
        n = max(len(self.c), len(o.c))
        z = sp.Poly(0, *GENS)
        a = self.c + [z] * (n - len(self.c))
        b = o.c + [z] * (n - len(o.c))
        return Op([u + v for u, v in zip(a, b)])

    def scale(self, k):
        return Op([sp.Poly(k, *GENS) * u for u in self.c])

    def __sub__(self, o):
        return self + o.scale(-1)

    def __mul__(self, o):
        """composition: (a d^i)(b d^j) = sum_m binom(i,m) a b^(m) d^(i+j-m)"""
        z = sp.Poly(0, *GENS)
        res = [z] * (len(self.c) + len(o.c) - 1)
        for i, a in enumerate(self.c):
            if a.is_zero:
                continue
            for j, b in enumerate(o.c):
                db = b
                for m in range(i + 1):
                    if db.is_zero:
                        break
                    res[i + j - m] = res[i + j - m] + comb(i, m) * a * db
                    db = db.diff(y)
        return Op(res)

    def iszero(self):
        return all(u.is_zero for u in self.c)


fn = lambda g: Op([g])
d = Op([0, 1])
d4 = d * d * d * d
P = p2 * y**2 + p1 * y + p0
K = k2 * y**2 + k1 * y + k0
dP, dK = sp.diff(P, y), sp.diff(K, y)
# After conjugation by g (g'/g = K/P):  g D g^-1 = d,  g D~ g^-1 = E := d - 2K/P,  and all the operators below have polynomial coefficients.
PE = fn(P) * d - fn(2 * K)                                   # P E
O = fn(P) * d * d - fn(2 * K + dP) * d + fn(3 * dK)          # g O g^-1          [Eq. (O_abstract)]
# O from its definition:  g O g^-1 = P^2 E P^-1 d + 3K' = (PE - P') d + 3K' , since P E P^-1 = E - P'/P, i.e. PE P = P (PE + P'):
assert (PE * fn(P) - fn(P) * (PE + fn(dP))).iszero()
assert ((PE - fn(dP)) * d + fn(3 * dK) - O).iszero()
# rule  PE P^j = P^j (PE + j P')  (j = 1, 2, 3), from which  P^{j+1} E^{j+1} = (PE - j P') P^j E^j
for j_ in (1, 2, 3):
    assert (PE * fn(P**j_) - fn(P**j_) * (PE + fn(j_ * dP))).iszero()
# P^-2 O~ P^2 = P d^2 + (3P' - 2K) d + 2P'' - 5K'  [Eq. (O_tilde_conj)], checked from the definition  g O~ g^-1 = P^2 d P^-1 E - 3K':
#   P (g O~ g^-1) P^2 = P^2 (P d - P') E P^2 - 3K' P^3 = P (P d - P') P (PE + 2P') - 3K' P^3
Ot_conj = fn(P) * d * d + fn(3 * dP - 2 * K) * d + fn(2 * sp.diff(P, y, 2) - 5 * dK)
lhs = fn(P) * (fn(P) * d - fn(dP)) * fn(P) * (PE + fn(2 * dP)) - fn(3 * dK * P**3)
assert (lhs - fn(P**3) * Ot_conj).iszero()
assert (Ot_conj * d4 - d4 * O).iszero()
print("   P^-2 O~ P^2 = P D^2 + (3P' - 2K) D + 2P'' - 5K'  and  O~ T = T O : OK")
dd = k1**2 - 4 * k0 * k2
c3 = 4 * p2
c2 = 4 * p2**2 - 10 * dd
c1 = -12 * (8 * p0 * k2**2 - 4 * p1 * k1 * k2 - 4 * p2 * k0 * k2 + 3 * p2 * k1**2)
c0 = 9 * dd**2 - 36 * (p1 * k2 - p2 * k1)**2
X_ = sp.Symbol('X')
Pi_poly = X_**4 + c3 * X_**3 + c2 * X_**2 + c1 * X_ + c0
assert sp.expand(Pi_poly - (X_**2 * (X_ + 2 * p2)**2 - 10 * dd * X_**2 + c1 * X_ + c0)) == 0
assert sp.expand(Pi_poly - Pi_poly.subs({k2: -k2, k1: -k1, k0: -k0}, simultaneous=True)) == 0        # Pi is even in K
O2 = O * O
O3 = O2 * O
O4 = O3 * O
PiO = O4 + O3.scale(c3) + O2.scale(c2) + O.scale(c1) + fn(c0)
# T~ T = P^2 E^4 P^2 d^4 ,  and  P^4 E^4 = (PE - 3P')(PE - 2P')(PE - P') PE
P4E4 = (PE - fn(3 * dP)) * (PE - fn(2 * dP)) * (PE - fn(dP)) * PE
assert (P4E4 * fn(P**2) * d4 - fn(P**2) * PiO).iszero()
print("   T~ T = Pi(O), all parameters symbolic: OK")
# negative controls
assert not (P4E4 * fn(P**2) * d4 - fn(P**2) * (PiO + O.scale(p2 * k1**2))).iszero()
assert not (P4E4 * fn(P**2) * d4 - fn(P**2) * (PiO + fn(k2**2 * p1**2))).iszero()
print("   negative controls: OK  (%.1f s)" % (time.time() - T0))

# ----------------------------------------------------------------------------------------------------------------------
print("B. reduced forms, dictionaries, Starobinsky constants")
r, m, a, w, lam = sp.symbols('r m a omega lambda')
kk = sp.Symbol('k_az')
th = sp.Symbol('theta')
Dl = r**2 - 2 * m * r + a**2
Kr = (r**2 + a**2) * w - a * kk
Q = a * w * sp.sin(th) - kk / sp.sin(th)
R = sp.Function('R')(r)
S = sp.Function('S')(th)
Dn = lambda n, sg, F: sp.diff(F, r) - sg * I * Kr / Dl * F + n * 2 * (r - m) / Dl * F
Ln = lambda n, sg, F: sp.diff(F, th) + sg * Q * F + n * sp.cos(th) / sp.sin(th) * F


def rad(Rr, s_, lam_):
    return Dl**(-s_) * sp.diff(Dl**(s_ + 1) * sp.diff(Rr, r), r) + ((Kr**2 - 2 * I * s_ * (r - m) * Kr) / Dl + 4 * I * s_ * w * r - lam_) * Rr


def ang(Sx, s_, lam_):
    A_ = lam_ + 2 * a * kk * w - a**2 * w**2
    return sp.diff(sp.sin(th) * sp.diff(Sx, th), th) / sp.sin(th) + (a**2 * w**2 * sp.cos(th)**2 - 2 * a * w * s_ * sp.cos(th)
                                                                      - (kk + s_ * sp.cos(th))**2 / sp.sin(th)**2 + s_ + A_) * Sx


def zero_r(e):
    e = e.doit()
    e = e.subs(sp.Derivative(R, (r, 2)), sp.Symbol('R2')).subs(sp.Derivative(R, r), sp.Symbol('R1')).subs(R, sp.Symbol('R0'))
    return sp.simplify(e) == 0


def zero_th(e):
    e = e.doit()
    e = e.subs(sp.Derivative(S, (th, 2)), sp.Symbol('S2')).subs(sp.Derivative(S, th), sp.Symbol('S1')).subs(S, sp.Symbol('S0'))
    return sp.simplify(e) == 0


assert zero_r(rad(R, 2, lam) - (Dn(0, 1, Dl * Dn(2, -1, R)) + (6 * I * w * r - (lam + 4)) * R))
assert zero_r(rad(R, -2, lam) - (Dl * Dn(-1, -1, Dn(0, 1, R)) - (6 * I * w * r + lam) * R))
assert zero_th(ang(S, 2, lam) - (Ln(-1, 1, Ln(2, -1, S)) + (-6 * a * w * sp.cos(th) + lam + 4) * S))
assert zero_th(ang(S, -2, lam) - (Ln(-1, -1, Ln(2, 1, S)) + (6 * a * w * sp.cos(th) + lam) * S))
# D_0^+ Delta D_2^- (Delta^-2 P) = Delta^-2 Delta D_{-1}^+ D_0^- P
assert zero_r(Dn(0, 1, Dl * Dn(2, -1, R / Dl**2)) - Dn(-1, 1, Dn(0, -1, R)) / Dl)
# shift rules
for n_ in (-1, 0, 2):
    for j_ in (-2, 1, 3):
        for sg in (1, -1):
            assert zero_r(Dn(n_, sg, Dl**j_ * R) - Dl**j_ * Dn(n_ + j_, sg, R))
            assert zero_th(Ln(n_, sg, sp.sin(th)**j_ * S) - sp.sin(th)**j_ * Ln(n_ + j_, sg, S))
print("   Lemma (reduced forms for s = +-2), shift rules: OK")

# radial dictionary: O = Delta D_{-1}^- D_0^+ - 6 i w r,  O~ = Delta D_{-1}^+ D_0^- + 6 i w r  in terms of the abstract definitions
Dabs = lambda F: sp.diff(F, r) + (-I * Kr) / Dl * F
Dtabs = lambda F: sp.diff(F, r) - (-I * Kr) / Dl * F
assert zero_r(Dl**2 * Dtabs(Dabs(R) / Dl) + 3 * sp.diff(-I * Kr, r) * R - (Dl * Dn(-1, -1, Dn(0, 1, R)) - 6 * I * w * r * R))
assert zero_r(Dl**2 * Dabs(Dtabs(R) / Dl) - 3 * sp.diff(-I * Kr, r) * R - (Dl * Dn(-1, 1, Dn(0, -1, R)) + 6 * I * w * r * R))
# angular dictionary (x = cos(theta)):  L_0^- = - sin D,  L_0^+ = - sin D~  on functions of theta
xs = sp.cos(th)
c_ = a * w
KP = (c_ * (1 - xs**2) - kk) / (1 - xs**2)
ddx = lambda F: -sp.diff(F, th) / sp.sin(th)
Da = lambda F: ddx(F) + KP * F
Dta = lambda F: ddx(F) - KP * F
assert zero_th(Ln(0, -1, S) + sp.sin(th) * Da(S)) and zero_th(Ln(0, 1, S) + sp.sin(th) * Dta(S))
Pth = sp.sin(th)**2
Oa = lambda F: Pth**2 * Dta(Da(F) / Pth) + 3 * (-2 * c_ * xs) * F
Ota = lambda F: Pth**2 * Da(Dta(F) / Pth) - 3 * (-2 * c_ * xs) * F
assert zero_th(Ln(-1, 1, Ln(2, -1, S)) - 6 * c_ * xs * S - Oa(Pth * S) / Pth)
assert zero_th(Ln(-1, -1, Ln(2, 1, S)) + 6 * c_ * xs * S - Ota(Pth * S) / Pth)
def pw(op, n_, F):
    for _ in range(n_):
        F = op(F)
    return F


Ssym = sp.symbols('S0:5')
for sg, Dop in ((-1, Da), (1, Dta)):
    e_ = (Ln(-1, sg, Ln(0, sg, Ln(1, sg, Ln(2, sg, S)))) - Pth * pw(Dop, 4, Pth * S)).doit()
    for n_ in range(4, 0, -1):
        e_ = e_.subs(sp.Derivative(S, (th, n_)), Ssym[n_])
    e_ = e_.subs(S, Ssym[0])
    assert not e_.has(sp.Derivative)
    xv_, sv_ = sp.symbols('x_c y_s')
    e_ = e_.subs({sp.tan(th): sv_ / xv_, sp.cot(th): xv_ / sv_}).subs({sp.cos(th): xv_, sp.sin(th): sv_})
    assert not e_.has(th)
    num_ = sp.expand(sp.fraction(sp.together(e_))[0])
    assert sp.rem(sp.Poly(num_, sv_), sp.Poly(sv_**2 + xv_**2 - 1, sv_)).is_zero        # identity modulo cos^2 + sin^2 = 1
print("   radial and angular dictionaries, L_{-1} L_0 L_1 L_2 = P D^4 P: OK")

# Starobinsky constants from Pi
lb = sp.Symbol('lambdabar')
cc, mm_ = sp.symbols('c m_az')
sub_rad = {p2: 1, p1: -2 * m, p0: a**2, k2: -I * w, k1: 0, k0: -I * (a**2 * w - a * kk)}
C_text = (lb**2 * (lb + 2)**2 - 8 * lb * (a * w * (a * w - kk) * (5 * lb + 6) - 12 * a**2 * w**2) + 144 * a**2 * w**2 * (a * w - kk)**2 + 144 * m**2 * w**2)
assert sp.expand(Pi_poly.subs(sub_rad).subs(X_, lb) - C_text) == 0
sub_ang = {p2: -1, p1: 0, p0: 1, k2: -cc, k1: 0, k0: cc - mm_}
D2_text = lb**2 * (lb + 2)**2 - 8 * lb * (cc * (cc - mm_) * (5 * lb + 6) - 12 * cc**2) + 144 * cc**2 * (cc - mm_)**2
assert sp.expand(Pi_poly.subs(sub_ang).subs(X_, -lb) - D2_text) == 0
assert sp.expand((C_text - 144 * m**2 * w**2).subs({a * w: cc}).subs({a: cc / w, kk: mm_}) - D2_text) == 0
# Gamma
qq = sp.Symbol('q', real=True)
Gam = (2 - 2 * I * qq) * (1 - 2 * I * qq) * (-2 * I * qq) * (-1 - 2 * I * qq)
assert sp.expand(Gam - 4 * I * qq * (1 - I * qq) * (1 + 4 * qq**2)) == 0
kH, kap = sp.symbols('k kappa', positive=True)
assert sp.simplify(Gam.subs(qq, kH / (2 * kap)) - I * kH * (2 * kap - I * kH) * (kH**2 + kap**2) / kap**4) == 0
assert sp.expand(sp.conjugate(Gam) - (2 + 2 * I * qq) * (1 + 2 * I * qq) * (2 * I * qq) * (-1 + 2 * I * qq)) == 0
print("   Starobinsky constants C and D^2 from Pi, expressions of Gamma: OK")

# ----------------------------------------------------------------------------------------------------------------------
print("C. angular identities, numerically")


def spheroidal(s_, m_, cv, nb=16):
    """eigenvalues and eigenvectors on the basis N_k (1-x)^{k+}(1+x)^{k-} P_k^{(2k+,2k-)}; returns (A list, function building S_l as
    (prefactor exponents, numpy polynomial))"""
    kp_, km_ = abs(m_ + s_) / 2, abs(m_ - s_) / 2
    xg, wg = roots_jacobi(nb + 6, 2 * kp_, 2 * km_)
    Pv = np.array([eval_jacobi(k, 2 * kp_, 2 * km_, xg) for k in range(nb)])
    norms = np.sqrt(np.sum(wg * Pv**2, axis=1))
    Pv /= norms[:, None]
    lmin = max(abs(m_), abs(s_))
    A0 = np.array([(lmin + k - s_) * (lmin + k + s_ + 1) for k in range(nb)], dtype=float)
    M = np.diag(A0) - cv**2 * (Pv * wg * xg**2) @ Pv.T + 2 * cv * s_ * (Pv * wg * xg) @ Pv.T
    ev_, vec = np.linalg.eigh(M)
    polys = []
    for idx in range(nb):
        pol = NP([0.0])
        for k in range(nb):
            pol = pol + vec[k, idx] / norms[k] * NP(sjacobi(k, 2 * kp_, 2 * km_).coeffs[::-1])
        polys.append(pol)
    return ev_, polys, kp_, km_


for (l_, m_, cv) in ((2, 2, 0.6), (2, 0, 1.1), (3, -1, 0.8), (2, -2, -0.9), (4, 3, 0.5), (3, 1, 0.0), (5, -4, 1.3)):
    idx = l_ - max(abs(m_), 2)
    evp, polys, kp_, km_ = spheroidal(2, m_, cv)
    A2 = evp[idx]
    pol = polys[idx]                                             # S_{+2} = (1-x)^{k+} (1+x)^{k-} pol(x)
    S2 = lambda x_: (1 - x_)**kp_ * (1 + x_)**km_ * pol(x_)
    Sm2 = lambda x_: (-1)**(l_ + m_) * S2(-x_)                   # Eq. (sym_S)
    evm, _, _, _ = spheroidal(-2, m_, cv)
    assert abs(evm[idx] - (A2 + 4)) < 1e-9
    lbar = A2 + 4 - 2 * cv * m_ + cv**2
    D2 = lbar**2 * (lbar + 2)**2 - 8 * lbar * (cv * (cv - m_) * (5 * lbar + 6) - 12 * cv**2) + 144 * cv**2 * (cv - m_)**2
    assert D2 > 0
    # g P S_{+2} = e^{cx} (1-x)^{n+} (1+x)^{n-} pol ,  n+ = m/2 + 1 + k+ ,  n- = -m/2 + 1 + k-   (non-negative integers)
    npl, nmi = int(round(m_ / 2 + 1 + kp_)), int(round(-m_ / 2 + 1 + km_))
    assert npl == (m_ + 2 if m_ >= -2 else 0) and nmi == (2 - m_ if m_ <= 2 else 0)
    Fp = NP([1.0, -1.0])**npl * NP([1.0, 1.0])**nmi * pol          # polynomial factor of e^{cx} (...)
    for _ in range(4):                                             # d/dx (e^{cx} F) = e^{cx} (F' + c F)
        Fp = Fp.deriv() + cv * Fp
    Phi = lambda x_: (1 - x_**2) * ((1 + x_) / (1 - x_))**(m_ / 2) * Fp(x_)     # P g^-1 d^4 (g P S_{+2})
    ratios = np.array([Phi(x_) / Sm2(x_) for x_ in (-0.83, -0.4, 0.05, 0.37, 0.71, 0.9)])
    assert np.max(abs(ratios - np.sqrt(D2))) < 2e-6 * np.sqrt(D2), (l_, m_, cv, ratios, np.sqrt(D2))
    if cv == 0.0:
        assert abs(np.sqrt(D2) - (l_ - 1) * l_ * (l_ + 1) * (l_ + 2)) < 1e-9
    # second identity: L^+ ... S_{-2} = P g d^4 (g^-1 P S_{-2}) = + sqrt(D^2) S_{+2}, with S_{-2} taken from the s = -2 eigenproblem
    evm, polys_m, kpm_, kmm_ = spheroidal(-2, m_, cv)
    polm = polys_m[idx]
    Sm2b = lambda x_: (1 - x_)**kpm_ * (1 + x_)**kmm_ * polm(x_)
    sgn = np.sign(Sm2b(0.37) / Sm2(0.37))                          # fix the sign of the numerical eigenvector by Eq. (sym_S)
    assert abs(sgn * Sm2b(-0.4) - Sm2(-0.4)) < 1e-7 * abs(Sm2(-0.4)) + 1e-9
    npl2, nmi2 = int(round(-m_ / 2 + 1 + kpm_)), int(round(m_ / 2 + 1 + kmm_))
    Fm = NP([1.0, -1.0])**npl2 * NP([1.0, 1.0])**nmi2 * (sgn * polm)   # g^-1 P S_{-2} = e^{-cx} (1-x)^{n-} (1+x)^{n+} pol
    for _ in range(4):
        Fm = Fm.deriv() - cv * Fm
    Phi2 = lambda x_: (1 - x_**2) * ((1 - x_) / (1 + x_))**(m_ / 2) * Fm(x_)
    ratios2 = np.array([Phi2(x_) / S2(x_) for x_ in (-0.83, -0.4, 0.05, 0.37, 0.71, 0.9)])
    assert np.max(abs(ratios2 - np.sqrt(D2))) < 2e-6 * np.sqrt(D2), (l_, m_, cv, ratios2, np.sqrt(D2))
print("   L_{-1}^- L_0^- L_1^- L_2^- S_{+2} = + sqrt(D^2) S_{-2}  and  L_{-1}^+ L_0^+ L_1^+ L_2^+ S_{-2} = + sqrt(D^2) S_{+2},")
print("   with S_{-2}(theta) = (-1)^(l+m) S_{+2}(pi - theta): OK")

# ----------------------------------------------------------------------------------------------------------------------
print("D. radial identities, numerically")


def radial_setup(sv, mv, av, wv, mz, lamv):
    """numerical right-hand side and the coefficients (A4, B4) such that (D_0^sg)^4 R = A4 R + B4 R' on solutions"""
    rr = sp.Symbol('r')
    Dls = rr**2 - 2 * mv * rr + av**2
    Ks = (rr**2 + av**2) * wv - av * mz
    pc = (sv + 1) * sp.diff(Dls, rr) / Dls
    qc = (Ks**2 - 2 * I * sv * (rr - mv) * Ks) / Dls**2 + (4 * I * sv * wv * rr - lamv) / Dls
    out = {}
    for sg in (1, -1):
        A_, B_ = sp.Integer(1), sp.Integer(0)                      # represents A R + B R'
        for _ in range(4):
            # d/dr (A R + B R') = A' R + A R' + B' R' + B (-p R' - q R) ; then D = d/dr - sg i K/Delta
            A_, B_ = (sp.diff(A_, rr) - B_ * qc - sg * I * Ks / Dls * A_, A_ + sp.diff(B_, rr) - B_ * pc - sg * I * Ks / Dls * B_)
            A_, B_ = sp.together(A_), sp.together(B_)
        out[sg] = (sp.lambdify(rr, A_, 'numpy'), sp.lambdify(rr, B_, 'numpy'))
    f_p = sp.lambdify(rr, pc, 'numpy')
    f_q = sp.lambdify(rr, qc, 'numpy')
    return out, f_p, f_q


def frobenius_in(sv, mv, av, wv, mz, lamv, f_p, f_q, rgrid, nterms=10, out=False):
    """ingoing solution normalized as (r - r_+)^{-s - iq} (1 + a_1 u + ...), u = r - r_+ : Frobenius series (recurrence of
    Property p:ode:Frobenius with the Taylor coefficients of u p and u^2 q), then numerical integration outwards"""
    rp_ = mv + np.sqrt(mv**2 - av**2)
    rm_ = mv - np.sqrt(mv**2 - av**2)
    qv = ((rp_**2 + av**2) * wv - av * mz) / (rp_ - rm_)
    alpha = 1j * qv if out else -sv - 1j * qv          # out=True: the other Frobenius solution, (r - r_+)^{iq} (1 + ...)
    u = sp.Symbol('u')
    rr = rp_ + u
    Dlu = u * (u + rp_ - rm_)
    Ku = (rr**2 + av**2) * wv - av * mz
    up = sp.cancel(sp.together((sv + 1) * (2 * rr - 2 * mv) * u / Dlu))                                   # u p(u)
    u2q = sp.cancel(sp.together(((Ku**2 - 2 * I * sv * (rr - mv) * Ku) / Dlu**2 + (4 * I * sv * wv * rr - lamv) / Dlu) * u**2))   # u^2 q(u)
    pser = sp.Poly(sp.series(up, u, 0, nterms + 1).removeO(), u).all_coeffs()[::-1]
    qser = sp.Poly(sp.series(u2q, u, 0, nterms + 1).removeO(), u).all_coeffs()[::-1]
    pn = [complex(v) for v in pser] + [0j] * (nterms + 1)
    qn = [complex(v) for v in qser] + [0j] * (nterms + 1)
    ind = lambda al: al * (al - 1) + pn[0] * al + qn[0]
    assert abs(ind(alpha)) < 1e-9
    an = [1.0 + 0j]
    for n_ in range(1, nterms + 1):
        an.append(-sum(((alpha + k_) * pn[n_ - k_] + qn[n_ - k_]) * an[k_] for k_ in range(n_)) / ind(alpha + n_))
    ust = 0.05 * (rp_ - rm_)
    ser = sum(an[n_] * ust**n_ for n_ in range(nterms + 1))
    dser = sum(n_ * an[n_] * ust**(n_ - 1) for n_ in range(1, nterms + 1))
    y0 = [ust**alpha * ser, alpha * ust**(alpha - 1) * ser + ust**alpha * dser]
    rhs = lambda rv, yv: [yv[1], -f_p(rv) * yv[1] - f_q(rv) * yv[0]]
    sol = solve_ivp(rhs, [rp_ + ust, rgrid[-1]], np.array(y0, dtype=complex), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
    return sol, rp_, rm_, qv


for (l_, mz, av, wv) in ((2, 2, 0.7, 0.5), (2, 1, 0.5, 0.8), (3, -1, 0.9, 0.6), (2, 0, 0.3, 0.4)):
    mv = 1.0
    cv = av * wv
    idx = l_ - max(abs(mz), 2)
    Am2 = spheroidal(-2, mz, cv)[0][idx]
    lbar = Am2 - 2 * cv * mz + cv**2
    Cst = (lbar**2 * (lbar + 2)**2 - 8 * lbar * (cv * (cv - mz) * (5 * lbar + 6) - 12 * cv**2) + 144 * cv**2 * (cv - mz)**2 + 144 * mv**2 * wv**2)
    rgrid = np.array([2.6, 3.5, 6.0, 9.0])
    opm, f_p, f_q = radial_setup(-2, mv, av, wv, mz, lbar)           # s = -2, lambda = lbar
    opp, g_p, g_q = radial_setup(2, mv, av, wv, mz, lbar - 4)        # s = +2, lambda = lbar - 4
    solm, rp_, rm_, qv = frobenius_in(-2, mv, av, wv, mz, lbar, f_p, f_q, rgrid)
    solp, _, _, _ = frobenius_in(2, mv, av, wv, mz, lbar - 4, g_p, g_q, rgrid)
    Gam_v = (2 - 2j * qv) * (1 - 2j * qv) * (-2j * qv) * (-1 - 2j * qv)
    for rv in rgrid:
        Dlv = rv**2 - 2 * mv * rv + av**2
        Rm, dRm = solm.sol(rv)
        Rp, dRp = solp.sol(rv)
        TRm = Dlv**2 * (opm[1][0](rv) * Rm + opm[1][1](rv) * dRm)             # Delta^2 (D_0^+)^4 R_{-2}^{H,in}
        assert abs(TRm - Gam_v * Dlv**2 * Rp) < 3e-6 * abs(TRm), (l_, mz, rv, TRm, Gam_v * Dlv**2 * Rp)
    # T~ T = C on solutions: apply (D_0^-)^4 to P_{+2} = Delta^2 R_{+2}; with R_{+2} = T R_{-2}/(Gamma Delta^2):
    # Delta^2 (D_0^-)^4 (Delta^2 R_{+2}^{H,in}) = (C/Gamma) R_{-2}^{H,in} ; (D_0^-)^4 Delta^2 = Delta^2 (D_2^-)^4 : use an operator table for D_2^-
    rr = sp.Symbol('r')
    Dls = rr**2 - 2 * mv * rr + av**2
    Ks = (rr**2 + av**2) * wv - av * mz
    pc = 3 * sp.diff(Dls, rr) / Dls
    qc = (Ks**2 - 4 * I * (rr - mv) * Ks) / Dls**2 + (8 * I * wv * rr - (lbar - 4)) / Dls
    A_, B_ = sp.Integer(1), sp.Integer(0)
    for _ in range(4):
        shift = I * Ks / Dls + 2 * sp.diff(Dls, rr) / Dls                         # D_2^- = d/dr + iK/Delta + 2 Delta'/Delta
        A_, B_ = sp.together(sp.diff(A_, rr) - B_ * qc + shift * A_), sp.together(A_ + sp.diff(B_, rr) - B_ * pc + shift * B_)
    fA, fB = sp.lambdify(rr, A_, 'numpy'), sp.lambdify(rr, B_, 'numpy')
    for rv in rgrid:
        Dlv = rv**2 - 2 * mv * rv + av**2
        Rm, dRm = solm.sol(rv)
        Rp, dRp = solp.sol(rv)
        TtP = Dlv**4 * (fA(rv) * Rp + fB(rv) * dRp)                               # Delta^2 (D_0^-)^4 Delta^2 R_{+2}
        assert abs(TtP - Cst / Gam_v * Rm) < 3e-6 * abs(TtP), (l_, mz, rv, TtP, Cst / Gam_v * Rm)
    # outgoing solutions at the horizon: Delta^2 (D_0^-)^4 Delta^2 R_{+2}^{H,out} = (r_+ - r_-)^4 conj(Gamma) R_{-2}^{H,out}
    solmo, _, _, _ = frobenius_in(-2, mv, av, wv, mz, lbar, f_p, f_q, rgrid, out=True)
    solpo, _, _, _ = frobenius_in(2, mv, av, wv, mz, lbar - 4, g_p, g_q, rgrid, out=True)
    for rv in rgrid:
        Dlv = rv**2 - 2 * mv * rv + av**2
        TtP = Dlv**4 * (fA(rv) * solpo.sol(rv)[0] + fB(rv) * solpo.sol(rv)[1])
        ref = (rp_ - rm_)**4 * np.conj(Gam_v) * solmo.sol(rv)[0]
        assert abs(TtP - ref) < 3e-6 * abs(ref), (l_, mz, rv, TtP, ref)
print("   Delta^2 (D_0^+)^4 R_{-2}^{H,in} = Gamma Delta^2 R_{+2}^{H,in},  Delta^2 (D_0^-)^4 Delta^2 R_{+2}^{H,in} = (C/Gamma) R_{-2}^{H,in},")
print("   Delta^2 (D_0^-)^4 Delta^2 R_{+2}^{H,out} = (r_+ - r_-)^4 conj(Gamma) R_{-2}^{H,out}: OK")
print("ALL CHECKS PASSED  (%d s)" % (time.time() - T0))
