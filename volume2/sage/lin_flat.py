#!/usr/bin/env python3
"""
Chapter 2 (lin) -- symbolic checks (SymPy) on Minkowski spacetime and on gauge transformations:
 1. gauge transformation of the metric perturbation at first and second order
    (pullback by a one-parameter family of diffeomorphisms), in dimension 2 with explicit functions;
 2. plane gravitational wave in the TT gauge: linearized Riemann tensor, Weyl scalars, Petrov type N;
 3. action of a rotation about the propagation direction (helicity 2);
 4. Isaacson effective energy-momentum tensor of a monochromatic wave from the second-order Ricci tensor.
"""
import itertools
import sympy as sp

# ------------------------------------------------------------------ 1. second-order gauge transformations
x, y, eps = sp.symbols('x y epsilon')
X = [x, y]
g = sp.Matrix([[-(1 + x**2 + y), x * y / 3], [x * y / 3, 2 + sp.sin(x) + y**2]])        # arbitrary "metric"
h = sp.Matrix([[x * y, sp.cos(y) + x], [sp.cos(y) + x, x**2 - y]])
j = sp.Matrix([[sp.sin(x + y), x**2 * y], [x**2 * y, y**3 + x]])
xi = [x**2 / 2 + sp.sin(y), x * y + 1]
zeta = [y**2 - x, sp.cos(x) + y / 2]


def lie(v, T):
    """Lie derivative of a type-(0,2) tensor field"""
    n = len(X)
    out = sp.zeros(n, n)
    for a in range(n):
        for b in range(n):
            out[a, b] = sum(v[c] * sp.diff(T[a, b], X[c]) + T[c, b] * sp.diff(v[c], X[a]) + T[a, c] * sp.diff(v[c], X[b])
                            for c in range(n))
    return out


def pullback(phi, T):
    """(phi^* T)_{ab}(x) = T_{cd}(phi(x)) d phi^c/dx^a d phi^d/dx^b"""
    n = len(X)
    sub = {X[c]: phi[c] for c in range(n)}
    Tphi = T.subs(sub, simultaneous=True)
    out = sp.zeros(n, n)
    for a in range(n):
        for b in range(n):
            out[a, b] = sum(Tphi[c, d] * sp.diff(phi[c], X[a]) * sp.diff(phi[d], X[b]) for c in range(n) for d in range(n))
    return out


# phi_eps(x) = x + eps xi + eps^2/2 (zeta + xi.d xi) + O(eps^3)
phi = [X[c] + eps * xi[c] + eps**2 / 2 * (zeta[c] + sum(xi[d] * sp.diff(xi[c], X[d]) for d in range(2))) for c in range(2)]
geps = g + eps * h + eps**2 / 2 * j
pb = pullback(phi, geps)
first = pb.applyfunc(lambda e: sp.diff(e, eps).subs(eps, 0))
second = pb.applyfunc(lambda e: sp.diff(e, eps, 2).subs(eps, 0))
assert (first - (h + lie(xi, g))).applyfunc(sp.simplify) == sp.zeros(2, 2)
assert (second - (j + 2 * lie(xi, h) + lie(xi, lie(xi, g)) + lie(zeta, g))).applyfunc(sp.simplify) == sp.zeros(2, 2)
print("1. gauge transformations: h' = h + L_xi g ;  j' = j + 2 L_xi h + L_xi L_xi g + L_zeta g : OK")

# ------------------------------------------------------------------ 2. plane wave in TT gauge
t, xx, yy, z = sp.symbols('t x y z', real=True)
Xm = [t, xx, yy, z]
hp = sp.Function('h_p'); hc = sp.Function('h_c')
u = t - z
H = sp.zeros(4, 4)
H[1, 1] = hp(u); H[2, 2] = -hp(u); H[1, 2] = H[2, 1] = hc(u)
etaM = sp.diag(-1, 1, 1, 1)
R4 = range(4)
# Lorenz gauge and tracelessness
assert all(sp.simplify(sum(etaM[a, a] * sp.diff(H[a, b], Xm[a]) for a in R4)) == 0 for b in R4)
assert sum(etaM[a, a] * H[a, a] for a in R4) == 0


def lin_riemann(Hm):
    """delta R_{abcd} = 1/2 (d_b d_c h_ad + d_a d_d h_bc - d_a d_c h_bd - d_b d_d h_ac)"""
    Rl = {}
    for a, b, c, d in itertools.product(R4, repeat=4):
        Rl[(a, b, c, d)] = (sp.diff(Hm[a, d], Xm[b], Xm[c]) + sp.diff(Hm[b, c], Xm[a], Xm[d])
                            - sp.diff(Hm[b, d], Xm[a], Xm[c]) - sp.diff(Hm[a, c], Xm[b], Xm[d])) / 2
    return Rl


Rl = lin_riemann(H)
# linearized Ricci tensor vanishes
for b, d in itertools.product(R4, repeat=2):
    assert sp.simplify(sum(etaM[a, a] * Rl[(a, b, a, d)] for a in R4)) == 0
s2 = sp.sqrt(2)
l = [1 / s2, 0, 0, 1 / s2]; k = [1 / s2, 0, 0, -1 / s2]
m = [0, 1 / s2, sp.I / s2, 0]; mb = [0, 1 / s2, -sp.I / s2, 0]


def comp(e1, e2, e3, e4, Rq=None):
    Rq = Rq or Rl
    return sp.simplify(sum(Rq[(a, b, c, d)] * e1[a] * e2[b] * e3[c] * e4[d] for a, b, c, d in itertools.product(R4, repeat=4)))


psi = [comp(l, m, l, m), comp(l, k, l, m), comp(l, m, mb, k), comp(l, k, mb, k), comp(k, mb, k, mb)]
U = sp.Symbol('u')
d2p = sp.diff(hp(U), U, 2); d2c = sp.diff(hc(U), U, 2)
psi4_expected = -(d2p - sp.I * d2c)
assert all(p == 0 for p in psi[:4]), psi
assert sp.simplify(psi[4].subs(u, U).doit() - psi4_expected.subs(U, U)) == 0 or \
    sp.simplify(psi[4] - psi4_expected.subs(U, u)) == 0, psi[4]
print("2. TT plane wave along z, tetrad l=(d_t+d_z)/sqrt2, k=(d_t-d_z)/sqrt2, m=(d_x+i d_y)/sqrt2:")
print("   Psi0=Psi1=Psi2=Psi3=0, Psi4 = -(h_+'' - i h_x'')  (type N, repeated principal null direction l): OK")
# geodesic deviation components: delta R_{t x t x} = -1/2 h_+'' etc.
assert sp.simplify(Rl[(0, 1, 0, 1)] + sp.diff(hp(u), t, 2) / 2) == 0
assert sp.simplify(Rl[(0, 1, 0, 2)] + sp.diff(hc(u), t, 2) / 2) == 0
print("   delta R_{txtx} = -h_+''/2, delta R_{txty} = -h_x''/2: OK")

# reduction of a general Lorenz-gauge plane wave to the TT gauge
om = sp.Symbol('omega', positive=True)
Asym = sp.Matrix(4, 4, lambda i, j_: sp.Symbol('A%d%d' % (min(i, j_), max(i, j_))))    # hbar_{mn} = Re(A_{mn} e^{i k.x})
kdn = [-om, 0, 0, om]; kup = [om, 0, 0, om]
lorenz = [sum(Asym[mu, nu] * kup[nu] for nu in R4) for mu in R4]
solL = sp.solve(lorenz, [Asym[0, 0], Asym[0, 1], Asym[0, 2], Asym[3, 3]], dict=True)[0]   # A_{m0} = - A_{m3}
AL = Asym.subs(solL)
Cs = sp.symbols('C0:4')
kC = sum(kup[mu] * Cs[mu] for mu in R4)
Anew = sp.Matrix(4, 4, lambda mu, nu: AL[mu, nu] + sp.I * (kdn[mu] * Cs[nu] + kdn[nu] * Cs[mu] - etaM[mu, nu] * kC))
trA = lambda Mx: sum(etaM[a, a] * Mx[a, a] for a in R4)
solC = sp.solve([Anew[0, 1], Anew[0, 2], Anew[0, 3], trA(Anew)], Cs, dict=True)[0]
ATT = Anew.subs(solC).applyfunc(sp.simplify)
assert all(ATT[0, mu] == 0 and ATT[3, mu] == 0 for mu in R4) and sp.simplify(ATT[1, 1] + ATT[2, 2]) == 0
assert sp.simplify(ATT[1, 1] - (AL[1, 1] - AL[2, 2]) / 2) == 0 and sp.simplify(ATT[1, 2] - AL[1, 2]) == 0
print("   reduction to the TT gauge by a residual gauge transformation: A^TT_xx = (A_xx - A_yy)/2, A^TT_xy = A_xy: OK;  C =", solC)

# ------------------------------------------------------------------ 3. helicity
psi_ = sp.Symbol('psi', real=True)
Rot = sp.eye(4)
Rot[1, 1] = sp.cos(psi_); Rot[1, 2] = -sp.sin(psi_); Rot[2, 1] = sp.sin(psi_); Rot[2, 2] = sp.cos(psi_)
# components of the same tensor h in the rotated frame e'_a = Rot^b_a e_b : h'_{ab} = Rot^c_a Rot^d_b h_cd
Hrot = (Rot.T * H * Rot).applyfunc(sp.simplify)
hp_new = Hrot[1, 1]; hc_new = Hrot[1, 2]
lhs = sp.simplify(sp.expand_complex(hp_new - sp.I * hc_new - sp.exp(2 * sp.I * psi_) * (hp(u) - sp.I * hc(u))))
assert sp.simplify(sp.expand(lhs.rewrite(sp.cos))) == 0 or sp.simplify(lhs.rewrite(sp.exp)) == 0
print("3. rotation by psi about the propagation axis: h_+' - i h_x' = e^{2 i psi} (h_+ - i h_x): OK")

# ------------------------------------------------------------------ 4. Isaacson
A, B, w, ph0 = sp.symbols('A B omega varphi_0', positive=True)
Hw = sp.zeros(4, 4)
fp = A * sp.cos(w * u); fc = B * sp.cos(w * u + ph0)
Hw[1, 1] = fp; Hw[2, 2] = -fp; Hw[1, 2] = Hw[2, 1] = fc
inv = etaM  # eta^{ab}


def dH(a, b, c):
    return sp.diff(Hw[b, c], Xm[a])


def ddH(a, b, c, d):
    return sp.diff(Hw[c, d], Xm[a], Xm[b])


Hup = inv * Hw * inv
trH = sum(inv[a, a] * Hw[a, a] for a in R4)
R2 = sp.zeros(4, 4)
for mm in R4:
    for nn in R4:
        T1 = sum(inv[a, a] * inv[b, b] * dH(mm, a, b) * dH(nn, a, b) for a in R4 for b in R4) / 2
        T2 = sum(Hup[a, b] * (ddH(nn, mm, a, b) + ddH(b, a, mm, nn) - ddH(b, nn, a, mm) - ddH(b, mm, a, nn)) for a in R4 for b in R4)
        T3 = sum(inv[b, b] * inv[a, a] * dH(b, a, nn) * (dH(b, a, mm) - dH(a, b, mm)) for a in R4 for b in R4)
        divhb = [sum(inv[b, b] * inv[a, a] * dH(b, a, b) for b in R4) - inv[a, a] * sp.diff(trH, Xm[a]) / 2 for a in R4]
        T4 = -sum(divhb[a] * (dH(nn, a, mm) + dH(mm, a, nn) - dH(a, mm, nn)) for a in R4)
        R2[mm, nn] = sp.simplify((T1 + T2 + T3 + T4) / 2)
period = 2 * sp.pi / w


def avg(e):
    return sp.simplify(sp.integrate(e, (t, 0, period)) / period)


R2avg = R2.applyfunc(avg)
target = sp.zeros(4, 4)
for mm in R4:
    for nn in R4:
        target[mm, nn] = avg(sum(inv[a, a] * inv[b, b] * dH(mm, a, b) * dH(nn, a, b) for a in R4 for b in R4))
assert (R2avg + target / 4).applyfunc(sp.simplify) == sp.zeros(4, 4), R2avg
R2tr = sp.simplify(sum(inv[a, a] * R2avg[a, a] for a in R4))
assert R2tr == 0
Teff = (-(R2avg - etaM * R2tr / 2) / (8 * sp.pi)).applyfunc(sp.simplify)
assert sp.simplify(Teff[0, 0] - w**2 * (A**2 + B**2) / (32 * sp.pi)) == 0
assert sp.simplify(Teff[0, 3] + Teff[0, 0]) == 0 and sp.simplify(Teff[3, 3] - Teff[0, 0]) == 0
print("4. <R^(2)_mn> = -1/4 <d_m h_ab d_n h^ab>, <R^(2)> = 0, T^eff_mn = (1/32 pi) <d_m h_ab d_n h^ab>;")
print("   monochromatic wave: T^eff_tt = omega^2 (A^2 + B^2) / (32 pi) = -T^eff_tz = T^eff_zz: OK")
print("ALL CHECKS PASSED")
