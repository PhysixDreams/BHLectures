#!/usr/bin/env python3
"""
Chapter 3 (psc), first part: fields and metric perturbations on Schwarzschild spacetime -- symbolic checks (SymPy).

Background: g = -f dt^2 + dr^2/f + r^2 (dtheta^2 + sin^2 theta dphi^2), f = 1 - 2m/r.
Angular dependence: a generic axisymmetric harmonic Y(theta) obeying Y'' + cot(theta) Y' + L Y = 0, L = l(l+1)
(the extension to m != 0 is argued in the text; an explicit check with Y_22 is done in Sec. 7 below).
Notation: lam = L - 2 = (l-1)(l+2), Lam = lam + 6m/r.
"""
import sympy as sp, random, time
t, r, th, ph, eps = sp.symbols('t r theta phi epsilon')
m = sp.Symbol('m', positive=True)
L = sp.Symbol('L')
f = 1 - 2 * m / r
X = [t, r, th, ph]
Y = sp.Function('Y')(th)
Yp = sp.diff(Y, th)
g0 = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th)**2)
gi0 = g0.inv()
lam = L - 2
Lam = lam + 6 * m / r
T0 = time.time()

def christoffel(g, gi):
    return [[[sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(4)) / 2
              for c in range(4)] for b in range(4)] for a in range(4)]

G0 = christoffel(g0, gi0)

def dric(h):
    """First-order perturbation of the Ricci tensor, computed from scratch as d/d(eps) Ric[g0 + eps h] at eps = 0."""
    g = g0 + eps * h
    gi = gi0 - eps * gi0 * h * gi0
    G = christoffel(g, gi)
    G = [[[sp.expand(x).coeff(eps, 0) + eps * sp.expand(x).coeff(eps, 1) for x in row] for row in mat] for mat in G]
    R = sp.zeros(4, 4)
    for b in range(4):
        for c in range(b, 4):
            e = sum(sp.diff(G[a][b][c], X[a]) - sp.diff(G[a][b][a], X[c])
                    + sum(G[a][a][d] * G[d][b][c] - G[a][c][d] * G[d][b][a] for d in range(4)) for a in range(4))
            R[b, c] = R[c, b] = sp.expand(e).coeff(eps, 1)
    return R

def red(e, Yf=Y, Lval=L):
    """Use the harmonic equation to eliminate Y'' and Y'''."""
    Y2 = -sp.cot(th) * sp.diff(Yf, th) - Lval * Yf
    e = e.subs(sp.Derivative(Yf, (th, 3)), sp.diff(Y2, th)).subs(sp.Derivative(Yf, (th, 2)), Y2)
    e = e.subs(sp.Derivative(Yf, (th, 2)), Y2)
    return sp.simplify(e)

def lie_g(xi_low):
    """(Lie_xi g)_{mu nu} = nabla_mu xi_nu + nabla_nu xi_mu for the background metric."""
    h = sp.zeros(4, 4)
    for a in range(4):
        for b in range(a, 4):
            e = sp.diff(xi_low[b], X[a]) + sp.diff(xi_low[a], X[b]) - 2 * sum(G0[c][a][b] * xi_low[c] for c in range(4))
            h[a, b] = h[b, a] = e
    return h

def dstar(u):
    return f * sp.diff(u, r)

def jets_zero(e, funcs):
    """Test that an expression, linear in the given functions of (t, r) and their derivatives, vanishes identically,
    by exact rational evaluation at random values of r, m, L and of all the jets."""
    e = e.doit()
    ders = [d for d in e.atoms(sp.Derivative)] + list(funcs)
    for _ in range(3):
        vals = {d: sp.Rational(random.randint(-50, 50), random.randint(1, 9)) for d in ders}
        num = {r: sp.Rational(random.randint(30, 90), 7), m: sp.Rational(random.randint(1, 9), 5), L: sp.Rational(random.randint(7, 40), 3)}
        if sp.nsimplify(e.xreplace(vals).xreplace(num)) != 0:
            return False
    return True

# Harmonics for the azimuthal number 0: Y_A = (Y', 0), X_A = (0, sin Y'),
# Y_thth = Y'' + L Y/2, Y_phph = sin cos Y' + L sin^2 Y/2, X_thph = (sin/2) (Y'' - cot Y')
Xph = sp.sin(th) * Yp
X_thph = red(sp.sin(th) / 2 * (sp.diff(Y, th, 2) - sp.cot(th) * Yp))
Y_thth = red(sp.diff(Y, th, 2) + L * Y / 2)
Y_phph = sp.sin(th) * sp.cos(th) * Yp + L * sp.sin(th)**2 * Y / 2

# ----------------------------------------------------------------------------------------------
print("1. scalar field")
psi = sp.Function('psi')(t, r)
Phi = psi / r * Y
sqrtg = r**2 * sp.sin(th)
box = sum(sp.diff(sqrtg * gi0[a, a] * sp.diff(Phi, X[a]), X[a]) for a in range(4)) / sqrtg
mus = sp.Symbol('mu_s')
KG = red(box - mus**2 * Phi)
Vs = f * (L / r**2 + 2 * m / r**3 + mus**2)
assert sp.simplify(KG - Y / (r * f) * (-sp.diff(psi, t, 2) + dstar(dstar(psi)) - Vs * psi)) == 0
rs = sp.Function('rstar')(r)
assert sp.simplify(sp.diff(r + 2 * m * sp.log(r / (2 * m) - 1), r) - 1 / f) == 0
print("   Box Phi - mu_s^2 Phi = (Y / (r f)) (-psi_tt + psi_r*r* - V psi), V = f (L/r^2 + 2m/r^3 + mu_s^2): OK")

# ----------------------------------------------------------------------------------------------
print("2. electromagnetic field (potential A = (a_t Y, a_r Y, alpha Y_A + beta X_A))")
at, ar, al, be = [sp.Function(n)(t, r) for n in ('a_t', 'a_r', 'alpha', 'beta')]
A = [at * Y, ar * Y, al * Yp, be * Xph]
F = sp.Matrix(4, 4, lambda a, b: sp.diff(A[b], X[a]) - sp.diff(A[a], X[b]))
Fup = gi0 * F * gi0
# nabla_mu F^{alpha mu} = (1/sqrt(-g)) d_mu (sqrt(-g) F^{alpha mu})
Max = [red(sp.simplify(sum(sp.diff(sqrtg * Fup[a, b], X[b]) for b in range(4)) / sqrtg)) for a in range(4)]
# odd sector: only the phi component involves beta
VEM = f * L / r**2
sgn_odd = sp.simplify(Max[3] * r**2 * sp.sin(th) * f / Yp / (-sp.diff(be, t, 2) + dstar(dstar(be)) - VEM * be))
assert sgn_odd == -1 and all(sp.simplify(Max[a].subs({at: 0, ar: 0, al: 0}).doit()) == 0 for a in range(3))
# even sector
psiE = r**2 / L * (sp.diff(at, r) - sp.diff(ar, t))
Mt = sp.simplify(Max[0] / Y); Mr = sp.simplify(Max[1] / Y); Mth = sp.simplify(Max[2] / Yp)
# components: Mt = nabla_mu F^{t mu}, etc.  Expected relations:
#   (M_t): a_t - d_t alpha = -f d_r psiE ... determined below
e1 = sp.simplify(Mt * r**2 * f / L)       # should be  (a_t - alpha_t) + f d_r(psiE) up to sign
e2 = sp.simplify(Mr * r**2 / (f * L))     # should be  (a_r - alpha_r) + (1/f) d_t(psiE) up to sign
c1 = sp.simplify(e1 + (at - sp.diff(al, t)) - f * sp.diff(psiE, r)), sp.simplify(e1 - (at - sp.diff(al, t)) + f * sp.diff(psiE, r))
c2 = sp.simplify(e2 + (ar - sp.diff(al, r)) - sp.diff(psiE, t) / f), sp.simplify(e2 - (ar - sp.diff(al, r)) + sp.diff(psiE, t) / f)
assert 0 in c1 and 0 in c2, (c1, c2)
# hence a_t - alpha_t = f psiE_r and a_r - alpha_r = psiE_t / f on shell; then psiE definition gives the wave equation:
wt = f * sp.diff(psiE, r); wr = sp.diff(psiE, t) / f      # = a_t - alpha_t, a_r - alpha_r
wave = sp.simplify(f * L / r**2 * (r**2 / L * (sp.diff(wt, r) - sp.diff(wr, t)) - psiE) - (-sp.diff(psiE, t, 2) + dstar(dstar(psiE)) - VEM * psiE))
assert wave == 0
print("   odd: -beta_tt + beta_r*r* - f L/r^2 beta = 0 (factor %s); even: same equation for psi = r^2 (a_t,r - a_r,t)/L: OK" % sgn_odd)

# ----------------------------------------------------------------------------------------------
print("3. gauge transformations of metric perturbations")
Lmb = sp.Function('Lambda_g')(t, r)
hg = lie_g([0, 0, 0, Lmb * Xph])
assert sp.simplify(hg[0, 3] - sp.diff(Lmb, t) * Xph) == 0
assert sp.simplify(hg[1, 3] - (sp.diff(Lmb, r) - 2 * Lmb / r) * Xph) == 0
assert red(hg[2, 3] - 2 * Lmb * X_thph) == 0
assert all(sp.simplify(hg[a, b]) == 0 for (a, b) in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (3, 3)))
xt, xr, xs = [sp.Function(n)(t, r) for n in ('xi_t', 'xi_r', 'xi_s')]
hg = lie_g([xt * Y, xr * Y, xs * Yp, 0])
assert sp.simplify(hg[0, 0] - (2 * sp.diff(xt, t) - f * sp.diff(f, r) * xr) * Y) == 0          # 2 nabla_t xi_t
assert sp.simplify(hg[0, 1] - (sp.diff(xt, r) + sp.diff(xr, t) - sp.diff(f, r) / f * xt) * Y) == 0
assert sp.simplify(hg[1, 1] - (2 * sp.diff(xr, r) + sp.diff(f, r) / f * xr) * Y) == 0
assert sp.simplify(hg[0, 2] - (xt + sp.diff(xs, t)) * Yp) == 0
assert sp.simplify(hg[1, 2] - (xr + sp.diff(xs, r) - 2 * xs / r) * Yp) == 0
Kg = -L * xs / r**2 + 2 * f * xr / r; Gg = 2 * xs / r**2
assert red(hg[2, 2] - r**2 * (Kg * Y + Gg * Y_thth)) == 0
assert red(hg[3, 3] - r**2 * (Kg * sp.sin(th)**2 * Y + Gg * Y_phph)) == 0
print("   odd: dh_t = Lambda_t, dh_r = Lambda_r - 2 Lambda/r, dh_2 = 2 Lambda; even: dh_ab = 2 nabla_(a xi_b), dj_a = xi_a + xi_,a - 2 xi r_a/r,")
print("   dK = -L xi/r^2 + 2 f xi_r / r, dG = 2 xi/r^2: OK")

# ----------------------------------------------------------------------------------------------
print("4. odd-parity sector (Regge-Wheeler gauge)")
h0, h1 = sp.Function('h0')(t, r), sp.Function('h1')(t, r)
h = sp.zeros(4, 4); h[0, 3] = h[3, 0] = h0 * Xph; h[1, 3] = h[3, 1] = h1 * Xph
R = dric(h)
Pt = sp.simplify(red(R[0, 3]) / Xph); Pr = sp.simplify(red(R[1, 3]) / Xph); P2 = sp.simplify(red(R[2, 3]) / X_thph)
assert all(red(R[a, b]) == 0 for (a, b) in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (3, 3)))
h0r, h1r, h0t, h1t = sp.diff(h0, r), sp.diff(h1, r), sp.diff(h0, t), sp.diff(h1, t)
assert sp.simplify(Pt - (-(f / 2) * (sp.diff(h0, r, 2) - sp.diff(h1, t, r) - 2 * h1t / r) + (L * r - 4 * m) * h0 / (2 * r**3))) == 0
assert sp.simplify(Pr - ((sp.diff(h1, t, 2) - sp.diff(h0, t, r) + 2 * h0t / r) / (2 * f) + lam * h1 / (2 * r**2))) == 0
assert sp.simplify(P2 - (-(h0t / f - sp.diff(f * h1, r)))) == 0
# linearized Bianchi identity (odd sector)
assert sp.simplify(-sp.diff(Pt, t) / f + sp.diff(r**2 * f * Pr, r) / r**2 - lam / (2 * r**2) * P2) == 0
VRW = f * (L / r**2 - 6 * m / r**3)
def RW(u): return -sp.diff(u, t, 2) + dstar(dstar(u)) - VRW * u
psiRW = f * h1 / r
# RW[psi_RW] as a combination of the field equations
comb = sp.simplify(RW(psiRW) + (2 * f**2 / r) * Pr)
# remaining part must be expressible with P2: find a, b with comb = a P2 + b dP2/dr
a_, b_ = sp.symbols('a_ b_')
ex = sp.expand(comb - a_ * P2 - b_ * sp.diff(P2, r))
jets = list(ex.atoms(sp.Derivative)) + [h0, h1]
sol = sp.solve([sp.numer(sp.together(ex.coeff(j))) for j in jets], [a_, b_], dict=True)[0]
print("   RW[f h1/r] = -(2 f^2/r) P_r + (%s) P + (%s) dP/dr" % (sp.factor(sol[a_]), sp.factor(sol[b_])))
PsiO = 2 * r / lam * (h0r - h1t - 2 * h0 / r)
assert sp.simplify(sp.diff(PsiO, t) - 2 * psiRW - (-4 * r * f / lam) * Pr) == 0           # d_t Psi_odd = 2 psi_RW - (4 r f/lam) P_r
assert sp.simplify(h0 - f / 2 * sp.diff(r * PsiO, r) - (2 * r**2 / lam) * Pt) == 0        # h0 = (f/2)(r Psi)_r + (2 r^2/lam) P_t
assert sp.simplify(h1 - r / (2 * f) * sp.diff(PsiO, t) - (2 * r**2 / lam) * Pr) == 0      # h1 = r Psi_t/(2f) + (2 r^2/lam) P_r
# RW[Psi_odd] as a combination
ex = sp.simplify(RW(PsiO))
c = sp.symbols('c0:6')
cand = [Pt, Pr, P2, sp.diff(Pt, r), sp.diff(Pr, t), sp.diff(P2, r)]
ex2 = sp.expand(ex - sum(ci * ca for ci, ca in zip(c, cand)))
jets = list(ex2.atoms(sp.Derivative)) + [h0, h1]
sol = sp.solve([sp.numer(sp.together(ex2.coeff(j))) for j in jets], list(c), dict=True)[0]
solz = {ci: sp.factor(sp.simplify(sol.get(ci, ci).subs({cj: 0 for cj in c if cj not in sol}))) for ci in c}
print("   RW[Psi_odd] = sum c_i E_i with (P_t, P_r, P, dP_t/dr, dP_r/dt, dP/dr) coefficients:", [solz[ci] for ci in c])
# reconstruction: h0 = (f/2)(r Psi)_r, h1 = r Psi_t/(2f) solves the three equations iff RW[Psi] = 0
Ps = sp.Function('Psi')(t, r)
rec = {h0: f / 2 * sp.diff(r * Ps, r), h1: r / (2 * f) * sp.diff(Ps, t)}
rPt = sp.simplify(Pt.subs(rec).doit()); rPr = sp.simplify(Pr.subs(rec).doit()); rP2 = sp.simplify(P2.subs(rec).doit())
assert rP2 == 0
assert sp.simplify(rPr - (-r / (4 * f**2)) * sp.diff(RW(Ps), t)) == 0
kk = sp.symbols('k0:2')
exr = sp.expand(rPt - kk[0] * RW(Ps) - kk[1] * sp.diff(RW(Ps), r))
jets = list(exr.atoms(sp.Derivative)) + [Ps]
solr = sp.solve([sp.numer(sp.together(exr.coeff(j))) for j in jets], list(kk), dict=True)[0]
print("   reconstruction: P = 0, P_r = -(r/(4 f^2)) d_t RW[Psi], P_t = (%s) RW[Psi] + (%s) d_r RW[Psi]" % (sp.factor(solr[kk[0]]), sp.factor(solr[kk[1]])))
assert sp.simplify(PsiO.subs(rec).doit() - Ps - (r**2 / (lam * f)) * RW(Ps)) == 0          # Psi_odd[rec] = Psi + (r^2/(lam f)) RW[Psi]
print("   field equations, RW equation, CPM function and reconstruction: OK")

# ----------------------------------------------------------------------------------------------
print("5. even-parity sector (Regge-Wheeler gauge)")
H0, H1, H2, K = [sp.Function(n)(t, r) for n in ('H0', 'H1', 'H2', 'K')]
H = sp.Function('H')(t, r)
h = sp.zeros(4, 4); h[0, 0] = f * H0 * Y; h[0, 1] = h[1, 0] = H1 * Y; h[1, 1] = H2 * Y / f; h[2, 2] = r**2 * K * Y; h[3, 3] = r**2 * sp.sin(th)**2 * K * Y
R = dric(h)
assert all(red(R[a, b]) == 0 for (a, b) in ((0, 3), (1, 3), (2, 3)))
Att = sp.simplify(red(R[0, 0]) / Y); Atr = sp.simplify(red(R[0, 1]) / Y); Arr = sp.simplify(red(R[1, 1]) / Y)
Bt = sp.simplify(red(R[0, 2]) / Yp); Br = sp.simplify(red(R[1, 2]) / Yp)
Rthth = red(R[2, 2]); Rphph = red(sp.simplify(R[3, 3] / sp.sin(th)**2))
C = sp.simplify((Rthth + Rphph) / (2 * Y))                       # dR_AB = C Omega_AB Y + D Y_AB
D = sp.simplify((Rthth - Rphph) / (Y_thth - sp.simplify(Y_phph / sp.sin(th)**2)))
assert sp.simplify(D - (H0 - H2) / 2) == 0
sH = {H0: H, H2: H}
Att, Atr, Arr, Bt, Br, C = [sp.simplify(e.subs(sH).doit()) for e in (Att, Atr, Arr, Bt, Br, C)]
Ht, Hr, Kt, Kr = sp.diff(H, t), sp.diff(H, r), sp.diff(K, t), sp.diff(K, r)
assert sp.simplify(Bt - (sp.diff(f * H1, r) - Ht - Kt) / 2) == 0
assert sp.simplify(Br - (Hr - Kr + 2 * m * H / (r**2 * f) - sp.diff(H1, t) / f) / 2) == 0
assert sp.simplify(Atr - (-sp.diff(K, t, r) - (r - 3 * m) / (r**2 * f) * Kt + Ht / r + L * H1 / (2 * r**2))) == 0
print("   B_t = [(f H1)_r - H_t - K_t]/2,  B_r = [H_r - K_r + 2mH/(r^2 f) - H1_t/f]/2,")
print("   A_tr = -K_tr - (r-3m)/(r^2 f) K_t + H_t/r + L H1/(2 r^2): OK")
def show(nm, e):
    e = sp.expand(e)
    terms = []
    for j in sorted(e.atoms(sp.Derivative), key=str) + [H, H1, K]:
        c = e.coeff(j) if isinstance(j, sp.Derivative) else e.subs({d: 0 for d in e.atoms(sp.Derivative)}).coeff(j)
        if c != 0:
            terms.append("(%s) %s" % (sp.factor(c), j))
    print("   %s = %s" % (nm, " + ".join(terms)))
for nm, e in (('A_tt', Att), ('A_rr', Arr), ('C', C)):
    show(nm, e)
H1t, H1tr = sp.diff(H1, t), sp.diff(H1, t, r)
assert jets_zero(Att - (-f**2 / 2 * sp.diff(H, r, 2) - f / r * Hr + m * f / r**2 * Kr + f * H1tr + (2 * r - 3 * m) / r**2 * H1t
                        - sp.diff(H, t, 2) / 2 - sp.diff(K, t, 2) + f * L / (2 * r**2) * H), [H, H1, K])
assert jets_zero(Arr - (sp.diff(H, r, 2) / 2 + Hr / (r * f) - sp.diff(K, r, 2) - (2 * r - 3 * m) / (r**2 * f) * Kr - H1tr / f - m / (r**2 * f**2) * H1t
                        + sp.diff(H, t, 2) / (2 * f**2) + L / (2 * r**2 * f) * H), [H, H1, K])
assert jets_zero(C - (-r**2 * f / 2 * sp.diff(K, r, 2) - (2 * r - 3 * m) * Kr + r**2 / (2 * f) * sp.diff(K, t, 2) + r * f * Hr - r * H1t + H + lam / 2 * K), [H, H1, K])
PsiZ = 2 * r / L * (K + 2 * f / Lam * (H - r * Kr))
VZ = f / Lam**2 * (lam**2 * ((lam + 2) / r**2 + 6 * m / r**3) + 36 * m**2 / r**4 * (lam + 2 * m / r))
def ZE(u): return -sp.diff(u, t, 2) + dstar(dstar(u)) - VZ * u
ident = ZE(PsiZ) - (4 * f * (lam * r + 12 * m) / (L * Lam**2) * Att
                   - 4 * lam * r * f**3 / (L * Lam**2) * Arr
                   + 8 * f**2 / Lam * Br
                   - 4 * f * (lam * (lam + 2) + 4 * lam * m / r + 12 * m**2 / r**2) / (L * r * Lam**2) * C
                   + 8 * f**2 / (L * Lam) * sp.diff(C, r))
ok = jets_zero(ident, [H, H1, K])
if not ok:
    # determine the coefficients by linear algebra and print them
    cand = [Att, Arr, Br, C, sp.diff(C, r)]
    c = sp.symbols('c0:5')
    ex = sp.expand(sp.simplify(ZE(PsiZ)) - sum(ci * ca for ci, ca in zip(c, cand)))
    jets = list(ex.atoms(sp.Derivative)) + [H, H1, K]
    sol = sp.solve([sp.numer(sp.together(ex.coeff(j))) for j in jets], list(c), dict=True)[0]
    print("   coefficients of (A_tt, A_rr, B_r, C, C_r):", [sp.factor(sol[ci]) for ci in c])
assert ok, "Zerilli identity"
print("   Z[Psi_even] = 4f(lam r+12m)/(L Lam^2) A_tt - 4 lam r f^3/(L Lam^2) A_rr + 8 f^2/Lam B_r")
print("                 - 4f[lam(lam+2)+4 lam m/r+12 m^2/r^2]/(L r Lam^2) C + 8 f^2/(L Lam) C_r : OK")
# reconstruction
Ps = sp.Function('Psi')(t, r)
Arec = (lam * (lam + 2) * r**2 + 6 * lam * m * r + 24 * m**2) / (2 * r**2 * (lam * r + 6 * m))
Brec = (lam * r**2 - 3 * lam * m * r - 6 * m**2) / ((r - 2 * m) * (lam * r + 6 * m))
Krec = f * sp.diff(Ps, r) + Arec * Ps
Hrec = Lam / (2 * f) * (L * Ps / (2 * r) - Krec) + r * sp.diff(Krec, r)
H1rec = r * sp.diff(Ps, t, r) + Brec * sp.diff(Ps, t)
Hexp = (r - 2 * m) * sp.diff(Ps, r, 2) + (lam * r**2 - lam * m * r + 6 * m**2) / (r * (lam * r + 6 * m)) * sp.diff(Ps, r) \
    - (lam**2 * (lam + 2) * r**3 + 6 * lam**2 * m * r**2 + 36 * lam * m**2 * r + 72 * m**3) / (2 * r**2 * (lam * r + 6 * m)**2) * Ps
assert jets_zero(Hrec - Hexp, [Ps])
Ptt = dstar(dstar(Ps)) - VZ * Ps
def elim(e):
    def fix(d):
        cnt = dict(d.variable_count)
        if d.expr == Ps and cnt.get(t, 0) >= 2:
            return sp.diff(Ptt, (r, cnt.get(r, 0)), (t, cnt.get(t, 0) - 2))
        return d
    for _ in range(3):
        e = e.doit().replace(lambda x: isinstance(x, sp.Derivative), fix)
    return e.doit()
srec = {H: Hrec, K: Krec, H1: H1rec}
for nm, e in (('A_tt', Att), ('A_tr', Atr), ('A_rr', Arr), ('B_t', Bt), ('B_r', Br), ('C', C)):
    assert jets_zero(elim(e.subs(srec)), [Ps]), nm
assert sp.simplify(PsiZ.subs(srec).doit() - Ps) == 0
# inverse: K and H1 of any solution are given by the reconstruction formulas applied to Psi_even
dK = K - (f * sp.diff(PsiZ, r) + Arec * PsiZ) + 2 * r**2 / (L * Lam) * (Att + f**2 * Arr + 2 * f / r**2 * C)
assert jets_zero(dK, [H, H1, K])
dH1 = H1 - (r * sp.diff(PsiZ, t, r) + Brec * sp.diff(PsiZ, t)) - (2 * r * (lam * r + 10 * m - 4 * r) / (L * Lam) * Atr
                                                                   - 4 * r**3 * f / (L * Lam) * sp.diff(Atr, r) + 4 * r / Lam * Bt * 2 / 2)
ok = jets_zero(dH1, [H, H1, K])
if not ok:
    cand = [Atr, sp.diff(Atr, r), Bt]
    c = sp.symbols('c0:3')
    ex = sp.expand(sp.simplify(H1 - (r * sp.diff(PsiZ, t, r) + Brec * sp.diff(PsiZ, t))) - sum(ci * ca for ci, ca in zip(c, cand)))
    jets = list(ex.atoms(sp.Derivative)) + [H, H1, K]
    sol = sp.solve([sp.numer(sp.together(ex.coeff(j))) for j in jets], list(c), dict=True)[0]
    print("   coefficients of (A_tr, dA_tr/dr, B_t):", [sp.factor(sol[ci]) for ci in c])
assert ok
print("   Zerilli-Moncrief function, Zerilli equation, reconstruction formulas and their inverse: OK")

# ----------------------------------------------------------------------------------------------
print("6. potentials")
x = sp.Symbol('x', positive=True)
for nm, V in (('RW', VRW), ('Z', VZ)):
    num = sp.factor(sp.simplify(V / f * r**3 * (Lam**2 if nm == 'Z' else 1)))
    print("   V_%s r^3/f %s= %s" % (nm, '* Lam^2 ' if nm == 'Z' else '', num))
# V_Z - V_RW = dW/dr* with W = (lam(lam+2)/(6m))... (Chandrasekhar): check the identity V_Z,RW = +-dW/dr* + W^2 + kappa
W = 6 * m * f / (r * (lam * r + 6 * m))
kap = -(lam * (lam + 2) / (12 * m))**2
W2 = W + lam * (lam + 2) / (12 * m)
assert sp.simplify(VZ - (W2**2 + f * sp.diff(W2, r) + kap)) == 0 or sp.simplify(VZ - (W2**2 - f * sp.diff(W2, r) + kap)) == 0
sgnZ = '+' if sp.simplify(VZ - (W2**2 + f * sp.diff(W2, r) + kap)) == 0 else '-'
assert sp.simplify(VRW - (W2**2 - f * sp.diff(W2, r) + kap)) == 0 or sp.simplify(VRW - (W2**2 + f * sp.diff(W2, r) + kap)) == 0
print("   V_Z = W^2 %s dW/dr* + kappa, V_RW = W^2 %s dW/dr* + kappa, W = lam(lam+2)/(12m) + 6mf/(r(lam r+6m)), kappa = -[lam(lam+2)/(12m)]^2: OK"
      % (sgnZ, '-' if sgnZ == '+' else '+'))

# ----------------------------------------------------------------------------------------------
print("7. explicit check with the non-axisymmetric harmonic Y_22")
Y22 = sp.sin(th)**2 * sp.exp(2 * sp.I * ph)          # proportional to Y_22
dY = [sp.diff(Y22, th), sp.diff(Y22, ph)]
epsud = [[0, 1 / sp.sin(th)], [-sp.sin(th), 0]]       # eps_A^B
XA = [-sum(epsud[a][b] * dY[b] for b in range(2)) for a in range(2)]
h = sp.zeros(4, 4)
for a in range(2):
    h[0, 2 + a] = h[2 + a, 0] = h0 * XA[a]
    h[1, 2 + a] = h[2 + a, 1] = h1 * XA[a]
R = dric(h)
Pt6, Pr6 = Pt.subs(L, 6), Pr.subs(L, 6)
for a in range(2):
    assert sp.simplify(R[0, 2 + a] - Pt6 * XA[a]) == 0 and sp.simplify(R[1, 2 + a] - Pr6 * XA[a]) == 0
# X_AB = D_(A X_B) for Y_22, and the remaining components
G2 = [[[0, 0], [0, -sp.sin(th) * sp.cos(th)]], [[0, sp.cot(th)], [sp.cot(th), 0]]]     # Christoffel symbols of the unit sphere
ang = [th, ph]
DX = [[sp.diff(XA[b], ang[a]) - sum(G2[c][a][b] * XA[c] for c in range(2)) for b in range(2)] for a in range(2)]
XAB = [[(DX[a][b] + DX[b][a]) / 2 for b in range(2)] for a in range(2)]
P26 = P2.subs(L, 6)
for a in range(2):
    for b in range(2):
        assert sp.simplify(R[2 + a, 2 + b] - P26 * XAB[a][b]) == 0
assert all(sp.simplify(R[a, b]) == 0 for a in range(2) for b in range(2))
h = sp.zeros(4, 4); h[0, 0] = f * H * Y22; h[0, 1] = h[1, 0] = H1 * Y22; h[1, 1] = H * Y22 / f; h[2, 2] = r**2 * K * Y22; h[3, 3] = r**2 * sp.sin(th)**2 * K * Y22
R = dric(h)
assert sp.simplify(R[0, 0] - Att.subs(L, 6) * Y22) == 0 and sp.simplify(R[0, 1] - Atr.subs(L, 6) * Y22) == 0 and sp.simplify(R[1, 1] - Arr.subs(L, 6) * Y22) == 0
for a in range(2):
    assert sp.simplify(R[0, 2 + a] - Bt.subs(L, 6) * dY[a]) == 0 and sp.simplify(R[1, 2 + a] - Br.subs(L, 6) * dY[a]) == 0
assert sp.simplify(R[2, 2] + R[3, 3] / sp.sin(th)**2 - 2 * C.subs(L, 6) * Y22) == 0
qS = [[1, 0], [0, sp.sin(th)**2]]
for a in range(2):
    for b in range(2):       # D = (H0 - H2)/2 = 0 here: dR_AB = C q_AB Y (no Y_AB part, no odd-parity part)
        assert sp.simplify(R[2 + a, 2 + b] - C.subs(L, 6) * qS[a][b] * Y22) == 0
print("   same radial operators for (l, m) = (2, 2): OK")
# ----------------------------------------------------------------------------------------------
print("8. Chandrasekhar transformation")
Wc = lam * (lam + 2) / (12 * m) + 6 * m * f / (r * (lam * r + 6 * m))
bet = lam * (lam + 2) / (12 * m)
assert sp.simplify(VZ - (Wc**2 + f * sp.diff(Wc, r) - bet**2)) == 0
assert sp.simplify(VRW - (Wc**2 - f * sp.diff(Wc, r) - bet**2)) == 0
u = sp.Function('u')(t, r)
Aop = lambda v: dstar(v) + Wc * v          # A = d/dr* + W
Adag = lambda v: -dstar(v) + Wc * v        # A^dagger = -d/dr* + W
assert jets_zero(ZE(Aop(u)) - Aop(RW(u)), [u])       # W_{V^Z} A = A W_{V^RW}
assert jets_zero(RW(Adag(u)) - Adag(ZE(u)), [u])     # W_{V^RW} A^dagger = A^dagger W_{V^Z}
assert jets_zero(Adag(Aop(u)) - (-dstar(dstar(u)) + (VRW + bet**2) * u), [u])
assert jets_zero(Aop(Adag(u)) - (-dstar(dstar(u)) + (VZ + bet**2) * u), [u])
# algebraically special solutions
Psi1 = (lam + 6 * m / r) * sp.exp(-bet * t) * sp.Function('E')(r); Psi2 = (lam + 6 * m / r) * sp.exp(bet * t) * sp.Function('E')(r)
Er = sp.Function('E')(r)      # E = exp(-beta r_*):  dE/dr = -beta E / f
def withE(e):
    e = e.doit()
    for n in (3, 2, 1):
        e = e.subs(sp.Derivative(Er, (r, n)), sp.diff(-bet * Er / f, r, n - 1)).doit()
    return sp.simplify(e)
for Psi_ in (Psi1, Psi2):
    assert withE(withE(withE(Aop(Psi_)))) == 0 and withE(withE(withE(RW(Psi_)))) == 0
Dm_ = lambda v: sp.diff(v, t) - dstar(v)
Dp_ = lambda v: sp.diff(v, t) + dstar(v)
cO_ = 2 * (r - 3 * m) / r**2
assert withE(withE(withE(Dm_(Dm_(Psi1)) - cO_ * Dm_(Psi1)))) == 0       # delta Psi_4 = 0 for Psi_(1)
assert withE(withE(withE(Dp_(Dp_(Psi2)) + cO_ * Dp_(Psi2)))) == 0       # delta Psi_0 = 0 for Psi_(2)
print("   V_Z = W^2 + dW/dr* - beta^2, V_RW = W^2 - dW/dr* - beta^2; intertwining relations: OK")

# ----------------------------------------------------------------------------------------------
print("9. low multipoles")
# l = 0, gauge K = H1 = 0
Yc = sp.Symbol('Yc')
h = sp.zeros(4, 4); h[0, 0] = f * H0 * Yc; h[1, 1] = H2 * Yc / f
R = dric(h)
E = {k: sp.simplify(R[k] / Yc) for k in ((0, 0), (0, 1), (1, 1), (2, 2))}
assert sp.simplify(E[(0, 1)] - sp.diff(H2, t) / r) == 0
assert sp.simplify(E[(2, 2)] - (r * f * (sp.diff(H0, r) + sp.diff(H2, r)) + 2 * H2) / 2) == 0
assert sp.simplify(R[3, 3] - sp.sin(th)**2 * R[2, 2]) == 0 and all(sp.simplify(R[a, b]) == 0 for (a, b) in ((0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
st = {sp.Derivative(H2, (t, 2)): 0}      # H2 independent of t by the (t,r) equation
assert sp.simplify(E[(1, 1)].subs(st) - (r**2 * f * sp.diff(H0, r, 2) + 3 * m * sp.diff(H0, r) + (2 * r - 3 * m) * sp.diff(H2, r)) / (2 * r**2 * f)) == 0
assert sp.simplify(E[(0, 0)].subs(st) + f * (r**2 * f * sp.diff(H0, r, 2) + (2 * r - m) * sp.diff(H0, r) + m * sp.diff(H2, r)) / (2 * r**2)) == 0
dm = sp.Symbol('delta_m'); aa = sp.Function('a')(t)
sol0 = {H0: 2 * dm / (r * f) + aa, H2: 2 * dm / (r * f)}
assert all(sp.simplify(E[k].subs(sol0).doit()) == 0 for k in E)
# the mass shift: d/dm of the Schwarzschild metric
assert sp.simplify(sp.diff(-f, m) - f * (2 / (r * f)) ) == 0 and sp.simplify(sp.diff(1 / f, m) - (2 / (r * f)) / f) == 0
# l = 1, odd: h_r = 0, h_t = c(t) r^2 + 2 J sqrt(4 pi/3)/r
J = sp.Symbol('J'); cc = sp.Function('c')(t)
P1t, P1r = Pt.subs(L, 2), Pr.subs(L, 2)
assert sp.simplify(P1r.subs(h1, 0).doit() - (-sp.diff(r**-2 * sp.diff(h0, t), r) * r**2 / (2 * f))) == 0
assert sp.simplify(P1t.subs(h1, 0).doit() - (-f / 2 * (sp.diff(h0, r, 2) - 2 * h0 / r**2))) == 0
s1 = {h1: 0, h0: cc * r**2 + 2 * J * sp.sqrt(4 * sp.pi / 3) / r}
assert sp.simplify(P1t.subs(s1).doit()) == 0 and sp.simplify(P1r.subs(s1).doit()) == 0
# comparison with the Kerr metric linearized in a (J = a m): g_{t phi} = -(2 a m / r) sin^2(theta)
Y10 = sp.sqrt(3 / (4 * sp.pi)) * sp.cos(th)
assert sp.simplify(2 * J * sp.sqrt(4 * sp.pi / 3) / r * sp.sin(th) * sp.diff(Y10, th) + 2 * J * sp.sin(th)**2 / r) == 0
aK = sp.Symbol('a'); rho2 = r**2 + aK**2 * sp.cos(th)**2
gtph_kerr = -2 * aK * m * r * sp.sin(th)**2 / rho2
assert sp.simplify(sp.diff(gtph_kerr, aK).subs(aK, 0) + 2 * m * sp.sin(th)**2 / r) == 0
# l = 1, even, gauge K = j_a = 0 (Y = cos theta up to normalization)
Y1 = sp.cos(th)
h = sp.zeros(4, 4); h[0, 0] = f * H0 * Y1; h[0, 1] = h[1, 0] = H1 * Y1; h[1, 1] = H2 * Y1 / f
R = dric(h)
E1 = {'tr': sp.simplify(R[0, 1] / Y1), 'tA': sp.simplify(R[0, 2] / sp.diff(Y1, th)), 'rA': sp.simplify(R[1, 2] / sp.diff(Y1, th)),
      'C': sp.simplify(R[2, 2] / Y1), 'tt': sp.simplify(R[0, 0] / Y1), 'rr': sp.simplify(R[1, 1] / Y1)}
assert sp.simplify(R[3, 3] - sp.sin(th)**2 * R[2, 2]) == 0
assert sp.simplify(E1['tr'] - (r * sp.diff(H2, t) + H1) / r**2) == 0
assert sp.simplify(E1['tA'] - (sp.diff(f * H1, r) - sp.diff(H2, t)) / 2) == 0
assert sp.simplify(E1['rA'] - (r**2 * f * sp.diff(H0, r) - (r - 3 * m) * H0 + (r - m) * H2 - r**2 * sp.diff(H1, t)) / (2 * r**2 * f)) == 0
assert sp.simplify(E1['C'] - (r * f * (sp.diff(H0, r) + sp.diff(H2, r)) - 2 * r * sp.diff(H1, t) - H0 + 3 * H2) / 2) == 0
Gf = sp.Function('G')(r)
H2s = (cc + Gf) / (r - 2 * m)**2; H1s = -r * sp.diff(H2s, t)
H0s = r / (3 * m) * (3 * H2s - (r - m) * H2s / r + r * f * sp.diff(H2s, r) - r * sp.diff(H1s, t))
ss = {H0: H0s, H1: H1s, H2: H2s}
assert sp.simplify(E1['tr'].subs(ss).doit()) == 0 and sp.simplify(E1['tA'].subs(ss).doit()) == 0
assert sp.simplify(E1['rA'].subs(ss).doit() - (r * sp.diff(Gf, r, 2) - sp.diff(Gf, r)) / (6 * m * (r - 2 * m))) == 0
assert sp.simplify(E1['C'].subs(ss).doit() - (r * sp.diff(Gf, r, 2) - sp.diff(Gf, r)) / (6 * m)) == 0
H1t_, H2tt_ = sp.diff(H1, t), sp.diff(H2, t, 2)
assert sp.simplify(E1['rr'] - (sp.diff(H0, r, 2) / 2 + 3 * m / (2 * r**2 * f) * sp.diff(H0, r) + (2 * r - 3 * m) / (2 * r**2 * f) * sp.diff(H2, r)
                              - sp.diff(H1, t, r) / f - m / (r**2 * f**2) * H1t_ + H2 / (r**2 * f) + H2tt_ / (2 * f**2))) == 0
kk_ = sp.Symbol('k')
assert sp.simplify(E1['rr'].subs(ss).doit().subs(Gf, kk_ * r**2 / 2).doit() - kk_ / (r - 2 * m)**2) == 0
# with G = 0 the solution is the pure gauge generated by xi = C r/f, xi_a = -d_a xi + 2 xi r_a / r, C = -c/(6m)
Cg = -cc / (6 * m); xi_s = Cg * r / f
hg = lie_g([-sp.diff(xi_s, t) * Y1, (-sp.diff(xi_s, r) + 2 * xi_s / r) * Y1, xi_s * sp.diff(Y1, th), 0])
s0 = {k: v.subs(Gf, 0).doit() for k, v in ss.items()}
assert sp.simplify(hg[0, 0] - f * s0[H0] * Y1) == 0 and sp.simplify(hg[0, 1] - s0[H1] * Y1) == 0 and sp.simplify(hg[1, 1] - s0[H2] * Y1 / f) == 0
assert all(sp.simplify(hg[a, b]) == 0 for (a, b) in ((0, 2), (1, 2), (2, 2), (3, 3), (0, 3), (1, 3), (2, 3)))
print("   l = 0: mass shift 2 dm/(r f) (+ gauge); l = 1 odd: h_t = 2 J sqrt(4 pi/3)/r (+ gauge) = linearized Kerr; l = 1 even: pure gauge: OK")

# ----------------------------------------------------------------------------------------------
print("10. perturbed Weyl scalars")
def driem_low(h):
    """Coefficient of eps in R_{abcd}[g0 + eps h] (all indices down), as a function (a,b,c,d) -> expression."""
    g = g0 + eps * h
    gi = gi0 - eps * gi0 * h * gi0
    G = christoffel(g, gi)
    G = [[[sp.expand(x).coeff(eps, 0) + eps * sp.expand(x).coeff(eps, 1) for x in row] for row in mat] for mat in G]
    def Rup(a, b, c, d):
        e = sp.diff(G[a][b][d], X[c]) - sp.diff(G[a][b][c], X[d]) + sum(G[a][c][k] * G[k][b][d] - G[a][d][k] * G[k][b][c] for k in range(4))
        e = sp.expand(e)
        return e.coeff(eps, 0) + eps * e.coeff(eps, 1)
    cache = {}
    def Rlow(a, b, c, d):
        if (a, b, c, d) not in cache:
            cache[(a, b, c, d)] = sp.expand(sum(g[a, k] * Rup(k, b, c, d) for k in range(4))).coeff(eps, 1)
        return cache[(a, b, c, d)]
    return Rlow
def contract(Rl, v1, v2, v3, v4):
    return sum(v1[a] * v2[b] * v3[c] * v4[d] * Rl(a, b, c, d) for a in range(4) for b in range(4) for c in range(4) for d in range(4)
               if v1[a] != 0 and v2[b] != 0 and v3[c] != 0 and v4[d] != 0)
lv = [1 / f, 1, 0, 0]; kv = [sp.Rational(1, 2), -f / 2, 0, 0]                    # null tetrad (1.x) of Schwarzschild spacetime
mv = [0, 0, 1 / (sp.sqrt(2) * r), sp.I / (sp.sqrt(2) * r * sp.sin(th))]
mbv = [0, 0, 1 / (sp.sqrt(2) * r), -sp.I / (sp.sqrt(2) * r * sp.sin(th))]
S2 = red((sp.diff(Y, th, 2) - sp.cot(th) * Yp) / 2)      # = m^A m^B D_A D_B Y = mbar^A mbar^B D_A D_B Y on the unit sphere for azimuthal number 0
Dm = lambda v: sp.diff(v, t) - dstar(v)
Dp = lambda v: sp.diff(v, t) + dstar(v)
# even parity: algebraic expressions in terms of H, H1
h = sp.zeros(4, 4); h[0, 0] = f * H * Y; h[0, 1] = h[1, 0] = H1 * Y; h[1, 1] = H * Y / f; h[2, 2] = r**2 * K * Y; h[3, 3] = r**2 * sp.sin(th)**2 * K * Y
Rl = driem_low(h)
P4e = sp.simplify(red(contract(Rl, kv, mbv, kv, mbv)) / S2); P0e = sp.simplify(red(contract(Rl, lv, mv, lv, mv)) / S2)
assert sp.simplify(P4e + f * (H - H1) / (4 * r**2)) == 0 and sp.simplify(P0e + (H + H1) / (r**2 * f)) == 0
cB = 2 * f * Brec / r
assert jets_zero(elim((Hrec - H1rec) - r / (2 * f) * (Dm(Dm(Ps)) - cB * Dm(Ps))), [Ps])
assert jets_zero(elim((Hrec + H1rec) - r / (2 * f) * (Dp(Dp(Ps)) + cB * Dp(Ps))), [Ps])
# odd parity
h = sp.zeros(4, 4); h[0, 3] = h[3, 0] = (f / 2 * sp.diff(r * Ps, r)) * Xph; h[1, 3] = h[3, 1] = (r / (2 * f) * sp.diff(Ps, t)) * Xph
Rl = driem_low(h)
P4o = sp.simplify(red(contract(Rl, kv, mbv, kv, mbv)) / S2); P0o = sp.simplify(red(contract(Rl, lv, mv, lv, mv)) / S2)
cO = 2 * (r - 3 * m) / r**2
assert sp.simplify(P4o - sp.I / (8 * r) * (Dm(Dm(Ps)) - cO * Dm(Ps))) == 0
assert sp.simplify(P0o - sp.I / (2 * r * f**2) * (Dp(Dp(Ps)) + cO * Dp(Ps))) == 0
print("   delta Psi_4 = -(N2/8r) {[D_-^2 - (2 f B_l/r) D_-] Psi_even - i [D_-^2 - (2(r-3m)/r^2) D_-] Psi_odd} (-2)Y,")
print("   delta Psi_0 = -(N2/(2 r f^2)) {[D_+^2 + (2 f B_l/r) D_+] Psi_even - i [D_+^2 + (2(r-3m)/r^2) D_+] Psi_odd} (2)Y, D_+- = d_t +- d_r*: OK")
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
