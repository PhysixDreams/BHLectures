#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.5 "Radiation gauges", second part (perturbations within the Kerr family): checks.

Usage:  python3 rec_check5.py          (SymPy + mpmath; about half a minute)

Everything is done in the retarded Kerr coordinates (u, r, theta, phi~), obtained from the Boyer-Lindquist form of the metric by
dt = du + (r^2+a^2)/Delta dr, dphi = dphi~ + a/Delta dr; the script does not use the module kerr_np.py.

Part A  (exact) metric in retarded coordinates; Kerr-Schild form g = g|_{m=0} + (2 m r/rho^2) l (x) l with l = -du + a sin^2 dphi~
        (e:rec:Kerr_Schild_retarded); null tetrad (e:rec:Kinnersley_retarded)
Part B  mass perturbation h_M = dg/dm = (2r/rho^2) l (x) l (exact); it differs from dg/dm at fixed Boyer-Lindquist coordinates by the
        Lie derivative along (d r_*/dm) d_u + a (d r_sharp/dm) d_phi~  (e:rec:gauge_BL_retarded), and likewise for d/da
Part C  angular-momentum perturbation: h_J = dg/da + L_xi g with xi_l = 0, xi_m = i sin/sqrt2, xi_k = a r sin^2/rho^2:
        h_J l = 0, trace 0, h_mbmb = 0, h_kmb = sqrt2 i m r sin/(rho^2 zetabar), h_kk = -2 m a r (1 + cos^2)/rho^4   (e:rec:h_J)
Part D  Hertz potentials (reduced forms (e:rec:IRG_Kerr) with D_0^+ = d_r and L_n^+ = delta-ring + n cot in retarded coordinates):
        D1  kernel of S_0^dagger: psi = zeta^3 A + B with (delta-ring + 2 cot) A = (delta-ring + 2 cot) B = 0   (Lemma p:rec:kernel_S0)
        D2  h_J = Re S_0^dagger psi_J, psi_J = 4 i m (cos^3 - 3 cos + 3 c0)/(3 sin^2), T_{-2} psi_J = 0 (exact)   (Property p:rec:h_J_Hertz)
        D3  for a generic psi the three components do not vanish (negative control)
        D4  transcription of D_0^+ and L_n^+ (e:teu:def_DL) from Boyer-Lindquist to retarded coordinates; averaged equation of the proof
            of Property p:rec:h_J_Hertz: functions of u + i a cos(theta) solve (i a sin d_u + d_theta) f = 0
Part E  (exact) regularity: l in advanced Kerr coordinates, (h_M)_rr = 8 r rho^2/Delta^2;  the ORG form (2r/rho^2) k^ (x) k^ is dg/dm
        at fixed advanced coordinates
"""
import time
import sympy as sp
import mpmath as mp

T0 = time.time()
I = sp.I
s2 = sp.sqrt(2)
half = sp.Rational(1, 2)
NCHECK = [0]
mp.mp.dps = 30


def done(label):
    NCHECK[0] += 1
    print("  [ok] " + label, flush=True)


u, r, th, ph = sp.symbols('u r theta phi', real=True)
a, m = sp.symbols('a m', positive=True)
X = (u, r, th, ph)
sn, cs = sp.sin(th), sp.cos(th)
ze, zb = r - I * a * cs, r + I * a * cs
rho2 = r**2 + a**2 * cs**2
De = r**2 - 2 * m * r + a**2
VAL = {a: sp.Rational(3, 5), m: 1}
PTS = [{u: sp.Rational(1, 3), r: sp.Rational(31, 10), th: sp.Rational(7, 10), ph: sp.Rational(2, 7)},
       {u: sp.Rational(-1, 2), r: sp.Rational(23, 10), th: sp.Rational(21, 10), ph: sp.Rational(1, 5)}]


def num(e, pt):
    return mp.mpc(sp.N(sp.sympify(e).subs(VAL).subs(pt), 30))


def rel(x, y, floor=True):
    out = mp.mpf(0)
    for pt in PTS:
        X_, Y_ = num(x, pt), num(y, pt)
        if floor:
            assert abs(X_) > mp.mpf(10)**(-8), "trivial comparison"
        out = max(out, abs(X_ - Y_) / (abs(X_) + abs(Y_)))
    return out


def small(x, ref):
    return max(abs(num(x, pt)) / abs(num(ref, pt)) for pt in PTS)


def ok(label, value, tol=1e-25):
    assert float(value) < tol, "FAILED: %s (%.3e)" % (label, float(value))
    done("%-92s %.1e" % (label, float(value)))


def big(label, value, floor=1e-3):
    assert float(value) > floor, "NEGATIVE CONTROL NOT DETECTED: %s" % label
    done("%-92s %.1e (must be > %.0e)" % (label, float(value), floor))


# ------------------------------------------------------------------------------------------------------------------ A
print("Part A: Kerr metric in retarded coordinates", flush=True)


def kerr_BL(a_, m_):
    rho2_ = r**2 + a_**2 * cs**2
    De_ = r**2 - 2 * m_ * r + a_**2
    g_ = sp.zeros(4, 4)
    g_[0, 0] = -(1 - 2 * m_ * r / rho2_)
    g_[0, 3] = g_[3, 0] = -2 * a_ * m_ * r * sn**2 / rho2_
    g_[1, 1] = rho2_ / De_
    g_[2, 2] = rho2_
    g_[3, 3] = (r**2 + a_**2 + 2 * a_**2 * m_ * r * sn**2 / rho2_) * sn**2
    return g_, De_


gBL, _ = kerr_BL(a, m)
J = sp.eye(4)                      # d x_BL / d x_ret
J[0, 1] = (r**2 + a**2) / De
J[3, 1] = a / De
g = (J.T * gBL * J).applyfunc(sp.simplify)
lcov = sp.Matrix([-1, 0, 0, a * sn**2])
assert (g - g.subs(m, 0) - (2 * m * r / rho2) * lcov * lcov.T).applyfunc(sp.simplify) == sp.zeros(4, 4)
done("g = g|_{m=0} + (2 m r/rho^2) l (x) l,  l = -du + a sin^2 dphi~   (exact)")
lup = sp.Matrix([0, 1, 0, 0])
kup = sp.Matrix([(r**2 + a**2) / rho2, -De / (2 * rho2), 0, a / rho2])
mup = sp.Matrix([I * a * sn, 0, 1, I / sn]) / (s2 * zb)
mbup = sp.Matrix([-I * a * sn, 0, 1, -I / sn]) / (s2 * ze)


def dot(x, y, met=None):
    met = g if met is None else met
    return sp.simplify((x.T * met * y)[0])


assert (g * lup - lcov).applyfunc(sp.simplify) == sp.zeros(4, 1)
assert [dot(lup, kup), dot(mup, mbup)] == [-1, 1]
assert [dot(lup, lup), dot(kup, kup), dot(mup, mup), dot(lup, mup), dot(kup, mup)] == [0, 0, 0, 0, 0]
done("the vectors (e:rec:Kinnersley_retarded) form a null tetrad, and g(l, .) = -du + a sin^2 dphi~   (exact)")


def lie(xi, met=None):
    met = g if met is None else met
    return sp.Matrix(4, 4, lambda A, B: sum(xi[C] * sp.diff(met[A, B], X[C]) + met[C, B] * sp.diff(xi[C], X[A]) + met[A, C] * sp.diff(xi[C], X[B]) for C in range(4)))


def comp(h, x, y):
    return (x.T * h * y)[0]


# flat coordinates (e:rec:KS_Cartesian): T = u + r, x + i y = (r - i a) sin(theta) e^{i phi~}, z = r cos(theta)
Tc, zc = u + r, r * cs
xc = sn * (r * sp.cos(ph) + a * sp.sin(ph))
yc = sn * (r * sp.sin(ph) - a * sp.cos(ph))
assert sp.simplify(sp.expand(xc + I * yc - (r - I * a) * sn * (sp.cos(ph) + I * sp.sin(ph)))) == 0
Jc = sp.Matrix(4, 4, lambda A, B: sp.diff((Tc, xc, yc, zc)[A], X[B]))
g0 = g.subs(m, 0)
assert (Jc.T * sp.diag(-1, 1, 1, 1) * Jc - g0).applyfunc(sp.simplify) == sp.zeros(4, 4)
done("g|_{m=0} = -dT^2 + dx^2 + dy^2 + dz^2 in the coordinates (e:rec:KS_Cartesian)   (exact)")

# ------------------------------------------------------------------------------------------------------------------ B
print("Part B: mass perturbation", flush=True)
hM = sp.diff(g, m)
assert (hM - (2 * r / rho2) * lcov * lcov.T).applyfunc(sp.simplify) == sp.zeros(4, 4)
done("dg/dm at fixed retarded coordinates = (2r/rho^2) l (x) l   (exact)")
ok("h_M: value of the tetrad component h_kk = 2r/rho^2 (the other components vanish by the exact identity above)", rel(comp(hM, kup, kup), 2 * r / rho2))
# explicit r_*, r_sharp as functions of (r; a, m)
rp, rmn = m + sp.sqrt(m**2 - a**2), m - sp.sqrt(m**2 - a**2)
rstar = r + 2 * m * rp / (rp - rmn) * sp.log((r - rp) / (2 * m)) - 2 * m * rmn / (rp - rmn) * sp.log((r - rmn) / (2 * m))
rsharp = sp.log((r - rp) / (r - rmn)) / (rp - rmn)
ok("d r_*/dr = (r^2+a^2)/Delta and d r_sharp/dr = 1/Delta", max(rel(sp.diff(rstar, r), (r**2 + a**2) / De), rel(sp.diff(rsharp, r), 1 / De)))
for par, name in ((m, "m"), (a, "a")):
    hBL = J.T * sp.diff(gBL, par) * J              # dg/d(par) at fixed Boyer-Lindquist coordinates, components in the retarded chart
    xi = [sp.diff(rstar, par), 0, 0, sp.diff(a * rsharp, par)]
    diff_ = sp.diff(g, par) - hBL - lie(xi)
    ok("dg/d%s|_ret = dg/d%s|_BL + Lie derivative along (d r_*/d%s) d_u + (d(a r_sharp)/d%s) d_phi~" % (name, name, name, name),
       max(small(diff_[A, B], hBL[1, 1]) for A in range(4) for B in range(A, 4)))
big("negative control: opposite sign of the gauge vector (parameter m)",
    max(small((sp.diff(g, m) - J.T * sp.diff(gBL, m) * J + lie([sp.diff(rstar, m), 0, 0, a * sp.diff(rsharp, m)]))[A, B], (J.T * sp.diff(gBL, m) * J)[1, 1]) for A in range(4) for B in range(A, 4)))

# ------------------------------------------------------------------------------------------------------------------ C
print("Part C: angular-momentum perturbation", flush=True)
ha = sp.diff(g, a)
x_m, x_mb, x_k = I * sn / s2, -I * sn / s2, a * r * sn**2 / rho2
xiJ = -x_k * lup + x_mb * mup + x_m * mbup
xi_closed = sp.Matrix([a * r * sn**2 / rho2, -a * r * sn**2 / rho2, -a * sn * cs / rho2, r / rho2])
ok("xi_J = (r/rho^2)(a sin^2 d_u + d_phi~) - (a sin cos/rho^2) d_theta - (a r sin^2/rho^2) d_r", max(rel(xiJ[A], xi_closed[A]) for A in range(4)))
hJ = ha + lie(list(xi_closed))
ref = comp(hJ, kup, kup)
ok("h_J l = 0", max(small((hJ * lup)[A], ref) for A in range(4)))
ok("h_J: trace = 0 and h_mmbar = 0, h_mbmb = 0", max(small(comp(hJ, mup, mbup), ref), small(comp(hJ, mbup, mbup), ref), small(comp(hJ, mup, mup), ref)))
hJ_kk = -2 * m * a * r * (1 + cs**2) / rho2**2
hJ_kmb = s2 * I * m * r * sn / (rho2 * zb)
ok("h_J: h_kk = -2 m a r (1 + cos^2)/rho^4,  h_kmb = sqrt2 i m r sin/(rho^2 zetabar)   (e:rec:h_J)", max(rel(ref, hJ_kk), rel(comp(hJ, kup, mbup), hJ_kmb)))
ok("the components of dg/da along l before the gauge transformation: h_ll = 0, h_lm, h_lk",
   max(small(comp(ha, lup, lup), ref), rel(comp(ha, lup, mup), I * sn / (s2 * zb)), rel(comp(ha, lup, kup), a * sn**2 / rho2)))
big("negative control: dg/da itself is not in the gauge h l = 0", small(comp(ha, lup, kup), ref))
# hand proof: W = pull-back of d Phi_a/da is -xi_J, hence d g_0/da + Lie_{xi_J} g_0 = 0   (e:rec:flat_part)
Vc = sp.Matrix([sp.diff(c_, a) for c_ in (Tc, xc, yc, zc)])
assert (Jc * xi_closed + Vc).applyfunc(sp.simplify) == sp.zeros(4, 1)
flat = sp.diff(g0, a) + lie(list(xi_closed), g0)
assert flat.applyfunc(sp.simplify) == sp.zeros(4, 4)
done("d Phi_a/da = -dPhi_a(xi_J) and d g_0/da + Lie_{xi_J} g_0 = 0   (exact)")
Phi_ = 2 * m * r / rho2
wcov = sp.Matrix([0, 0, -2 * a * r * sn * cs / rho2, sn**2 * (r**2 - a**2 * cs**2) / rho2])
lie_l = sp.Matrix(4, 1, lambda A, _: sum(xi_closed[C] * sp.diff(lcov[A], X[C]) + lcov[C] * sp.diff(xi_closed[C], X[A]) for C in range(4)))
assert (sp.diff(lcov, a) + lie_l - wcov).applyfunc(sp.simplify) == sp.zeros(4, 1)
P_ = sp.diff(Phi_, a) + sum(xi_closed[C] * sp.diff(Phi_, X[C]) for C in range(4))
assert sp.simplify(sum(xi_closed[C] * sp.diff(Phi_, X[C]) for C in range(4)) + 2 * m * a * r * sn**2 * (3 * a**2 * cs**2 - r**2) / rho2**3) == 0
struct = P_ * lcov * lcov.T + Phi_ * (lcov * wcov.T + wcov * lcov.T)
ok("h_J = P l (x) l + Phi (l (x) w + w (x) l)   (e:rec:h_J_structure), with w = d l/da + Lie_{xi_J} l in closed form",
   max(small((hJ - struct)[A, B], ref) for A in range(4) for B in range(A, 4)))
assert sp.simplify((wcov.T * mbup)[0] + I * sn / (s2 * zb)) == 0 and sp.simplify((wcov.T * kup)[0] - a * sn**2 * (r**2 - a**2 * cs**2) / rho2**2) == 0
done("w.mbar = -i sin/(sqrt2 zetabar), w.k = a sin^2 (r^2 - a^2 cos^2)/rho^4, xi_J(Phi) in closed form   (exact)")
ok("the formulas (e:rec:h_J) at a = 0: h_kk = 0 and h_kmb = sqrt2 i m sin/r^2 (substitution in the formulas only)", max(abs(sp.simplify(hJ_kk.subs(a, 0))), abs(sp.simplify(hJ_kmb.subs(a, 0) - s2 * I * m * sn / r**2))) + sp.Integer(0))
# the vector provided by the construction of Property p:rec:IRG_existence: the ODEs (e:rec:l_gauge_ODE) with xi_l = 0
tau_ = -I * a * sn / (s2 * rho2)
pi_ = I * a * sn / (s2 * ze**2)
ode_m = zb * sp.diff(x_m / zb, r) + I * sn / (s2 * zb)
ode_k = sp.diff(x_k, r) + a * sn**2 / rho2 + (sp.conjugate(tau_) - pi_) * x_m + (tau_ - sp.conjugate(pi_)) * x_mb
ok("xi_J solves the ODEs (e:rec:l_gauge_ODE) with xi_l = 0 for h = dg/da", max(small(ode_m, x_m), small(ode_k, x_k)))

# ------------------------------------------------------------------------------------------------------------------ D
print("Part D: Hertz potentials", flush=True)


def dring(f):
    return I * a * sn * sp.diff(f, u) + sp.diff(f, th) + I / sn * sp.diff(f, ph)


def Lp(n, f):
    return dring(f) + n * cs / sn * f


def S0dag_reduced(psi):
    """h_kk, h_mbmb, h_kmb of the complex tensor S_0^dagger psi, (e:rec:IRG_Kerr), in retarded coordinates (D_0^+ = d_r)."""
    pt_ = psi / ze**3
    hkk = -Lp(1, ze**4 * Lp(2, pt_)) / (4 * ze * zb**2)
    hmbmb = -sp.diff(ze**4 * sp.diff(pt_, r), r) / (2 * ze)
    hkmb = -zb / (4 * s2 * ze) * (sp.diff(ze**4 / zb**2 * Lp(2, pt_), r) + Lp(2, ze**4 / zb**2 * sp.diff(pt_, r)))
    return hkk, hmbmb, hkmb


w1 = u + I * a * cs                               # delta-ring w = 0
w2 = sp.exp(I * ph) * sp.tan(th / 2)
A_ = (w1**2 + 3 * w2) / sn**2
B_ = (w2**2 * w1 + 2 - I) / sn**2
ok("D1 the test functions: delta-ring w = 0 for w = u + i a cos, e^{i phi~} tan(theta/2); (delta-ring + 2 cot) A = (delta-ring + 2 cot) B = 0",
   max(small(dring(w1), w1), small(dring(w2), w2), small(Lp(2, A_), A_), small(Lp(2, B_), B_)))
psi_gen = sp.exp(I * (u / 3 + 2 * ph)) * (r**2 + 1 / r) * sp.cos(th + sp.Rational(2, 5))
gk, gmm, gkm = S0dag_reduced(psi_gen)
kk, mm_, km = S0dag_reduced(ze**3 * A_ + B_)
ok("D1 S_0^dagger (zeta^3 A + B) = 0 when (delta-ring + 2 cot) A = (delta-ring + 2 cot) B = 0", max(small(kk, gk), small(mm_, gmm), small(km, gkm)))
big("D3 negative control: the three components for a generic psi (relative to each other)", min(abs(num(gk, PTS[0])), abs(num(gmm, PTS[0])), abs(num(gkm, PTS[0]))), 1e-6)
kk, mm_, km = S0dag_reduced(ze**3 * A_ * (1 + sp.Rational(1, 10) * cs) + B_)
big("D3 negative control: A not in the kernel of (delta-ring + 2 cot)", max(small(kk, gk), small(km, gkm)))
Ag = sp.exp(I * (u / 3 + 2 * ph)) * sp.cos(th + sp.Rational(2, 5))            # generic functions of (u, theta, phi~)
Bg = sp.exp(I * (u / 7 - ph)) * (sp.sin(2 * th) + sp.Rational(1, 3))
pt_ = Ag + Bg / ze**3
braces = sp.diff(ze**4 / zb**2 * Lp(2, pt_), r) + Lp(2, ze**4 / zb**2 * sp.diff(pt_, r))
ok("kernel lemma: braces of h_kmb for psi~ = A + B/zeta^3 = (2/zetabar^3)[zeta^3 (r + 3 i a cos) A° - 2 r B°], generic A, B",
   rel(braces, 2 / zb**3 * (ze**3 * (r + 3 * I * a * cs) * Lp(2, Ag) - 2 * r * Lp(2, Bg))))
ok("kernel lemma: h_mbmb = 0 for psi~ = A + B/zeta^3, generic A, B", small(sp.diff(ze**4 * sp.diff(pt_, r), r), braces))
c0 = sp.Symbol('c0')
psiJ = 4 * I * m * (cs**3 - 3 * cs + 3 * c0) / (3 * sn**2)
assert sp.simplify(Lp(2, psiJ) - 4 * I * m * sn) == 0
TpsiJ = -sp.diff(sn * sp.diff(psiJ, th), th) / sn + (4 * cs**2 / sn**2 + 2) * psiJ      # T_{-2} on a function of theta only (e:teu:def_T)
assert sp.simplify(TpsiJ) == 0
done("D2 (delta-ring + 2 cot) psi_J = 4 i m sin and T_{-2} psi_J = 0 for every c0   (exact)")
kk, mm_, km = S0dag_reduced(psiJ.subs(c0, sp.Rational(2, 3)))
# real part of the complex tensor: h_kk -> Re, h_mbmb -> 1/2, h_kmb -> 1/2
ok("D2 Re S_0^dagger psi_J = h_J: kk, mbmb, kmb components   (Property p:rec:h_J_Hertz)",
   max(rel(sp.re(sp.expand_complex(kk.subs(VAL))), hJ_kk.subs(VAL)), small(mm_, hJ_kk), rel(km / 2, hJ_kmb)))
kk0, _, km0 = S0dag_reduced(psiJ)
ok("complex components of S_0^dagger psi_J for every c0: kk = -2m(a + i r cos)(r - i a cos)/rho^4, kmb = 2 sqrt2 i m r sin/(rho^2 zetabar)",
   max(rel(kk0.subs(c0, sp.Rational(1, 7) + I / 3), -2 * m * (a + I * r * cs) * (r - I * a * cs) / rho2**2), rel(km0.subs(c0, sp.Rational(1, 7) + I / 3), 2 * s2 * I * m * r * sn / (rho2 * zb))))
assert sp.simplify(psiJ.subs(c0, sp.Rational(2, 3)) - 4 * I * m * (1 - cs) * (2 + cs) / (3 * (1 + cs))) == 0
assert sp.simplify(psiJ.subs(c0, -sp.Rational(2, 3)) - 4 * I * m * (1 + cs) * (cs - 2) / (3 * (1 - cs))) == 0
done("D2 psi_J = 4 i m (1 - cos)(2 + cos)/(3 (1 + cos)) for c0 = 2/3 and 4 i m (1 + cos)(cos - 2)/(3 (1 - cos)) for c0 = -2/3   (exact)")

# transcription of the operators (e:teu:def_DL) to the retarded coordinates: D_0^+ u = D_0^+ phi~ = 0, hence D_0^+ = d_r at fixed (u, theta, phi~)
tB, phB = sp.symbols('t varphi', real=True)
uB, phtB = tB - rstar, phB - a * rsharp
D0p = lambda f: sp.diff(f, r) + ((r**2 + a**2) * sp.diff(f, tB) + a * sp.diff(f, phB)) / De
ok("D_0^+ u = 0 and D_0^+ phi~ = 0 (Boyer-Lindquist form of D_0^+, explicit r_*, r_sharp)",
   max(abs(num(D0p(uB), PTS[0])), abs(num(D0p(phtB), PTS[0])), abs(num(D0p(uB), PTS[1])), abs(num(D0p(phtB), PTS[1]))))

# L_2^+ in its Boyer-Lindquist form (e:teu:def_DL) against delta-ring + 2 cot, on a function of (t - r_*, r, theta, phi - a r_sharp)
fgen = lambda U, R, TH, PH: sp.exp(I * (U / 3 + 2 * PH)) * (R**2 + 1 / R) * sp.cos(TH + sp.Rational(2, 5)) + U**2 * sp.sin(PH) * R
fB = fgen(uB, r, th, phtB)
L2_BL = sp.diff(fB, th) + I * a * sn * sp.diff(fB, tB) + I / sn * sp.diff(fB, phB) + 2 * cs / sn * fB
L2_ret = Lp(2, fgen(u, r, th, ph)).subs({u: uB, ph: phtB})
BLPTS = [{tB: sp.Rational(4, 3), r: sp.Rational(31, 10), th: sp.Rational(7, 10), phB: sp.Rational(2, 7)},
         {tB: sp.Rational(-1, 2), r: sp.Rational(23, 10), th: sp.Rational(21, 10), phB: sp.Rational(1, 5)}]
ok("L_2^+ (Boyer-Lindquist form) = delta-ring + 2 cot on a function of (t - r_*, r, theta, phi - a r_sharp)",
   max(abs(num(L2_BL, pt) - num(L2_ret, pt)) / (abs(num(L2_BL, pt)) + abs(num(L2_ret, pt))) for pt in BLPTS))
L2_bad = L2_BL - 2 * I * a * sn * sp.diff(fB, tB)
big("negative control: opposite sign of the d_t term of L_2^+",
    max(abs(num(L2_bad, pt) - num(L2_ret, pt)) / (abs(num(L2_bad, pt)) + abs(num(L2_ret, pt))) for pt in BLPTS))
fz = sp.Function('f')
assert sp.simplify((I * a * sn * sp.diff(fz(u + I * a * cs), u) + sp.diff(fz(u + I * a * cs), th)).doit()) == 0
done("(i a sin d_u + d_theta) f(u + i a cos) = 0 for any f   (exact; averaged equation of the proof of Property p:rec:h_J_Hertz)")

# ------------------------------------------------------------------------------------------------------------------ E
print("Part E: regularity at the future horizon", flush=True)
# advanced coordinates (v, r, theta, phi^): dt = dv - (r^2+a^2)/Delta dr, dphi = dphi^ - a/Delta dr
Jadv = sp.eye(4)
Jadv[0, 1] = -(r**2 + a**2) / De
Jadv[3, 1] = -a / De
gadv = (Jadv.T * gBL * Jadv).applyfunc(sp.simplify)
lBL = sp.Matrix([-1, rho2 / De, 0, a * sn**2])                # l_a in Boyer-Lindquist coordinates
l_adv = (Jadv.T * lBL).applyfunc(sp.simplify)
assert (l_adv - sp.Matrix([-1, 2 * rho2 / De, 0, a * sn**2])).applyfunc(sp.simplify) == sp.zeros(4, 1)
hM_adv = (2 * r / rho2) * l_adv * l_adv.T
assert sp.simplify(hM_adv[1, 1] - 8 * r * rho2 / De**2) == 0
done("in advanced coordinates l = -dv + a sin^2 dphi^ + (2 rho^2/Delta) dr and (h_M)_rr = 8 r rho^2/Delta^2   (exact)")
khat = sp.Matrix([-1, 0, 0, a * sn**2])
assert (sp.diff(gadv, m) - (2 * r / rho2) * khat * khat.T).applyfunc(sp.simplify) == sp.zeros(4, 4)
kBL = sp.Matrix([-1, -rho2 / De, 0, a * sn**2]) * De / (2 * rho2)   # k_a (Kinnersley) in Boyer-Lindquist coordinates
assert ((Jadv.T * kBL) - De / (2 * rho2) * khat).applyfunc(sp.simplify) == sp.zeros(4, 1)
done("dg/dm at fixed advanced coordinates = (2r/rho^2) k^ (x) k^,  k^ = -dv + a sin^2 dphi^ = (2 rho^2/Delta) k   (exact)")

# the two representatives of the mass perturbation differ by the Lie derivative along 2 (d r_*/dm) d_t + 2 a (d r_sharp/dm) d_phi
kcov = g * kup
hM_org = (2 * r / rho2) * (2 * rho2 / De)**2 * kcov * kcov.T          # (2r/rho^2) k^ (x) k^ in the retarded chart
diff_ = hM - hM_org - lie([2 * sp.diff(rstar, m), 0, 0, 2 * a * sp.diff(rsharp, m)])
ok("h_M (ingoing gauge) - (2r/rho^2) k^ (x) k^ (outgoing gauge) = Lie derivative along 2 (d r_*/dm) d_t + 2a (d r_sharp/dm) d_phi",
   max(small(diff_[A, B], hM_org[1, 1]) for A in range(4) for B in range(A, 4)))

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
