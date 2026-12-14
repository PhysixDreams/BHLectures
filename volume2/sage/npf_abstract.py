#!/usr/bin/env python3
"""
Chapter 1 (npf) -- abstract derivation of the Newman-Penrose equations
in the conventions of Volume 2:

  signature (-,+,+,+), null tetrad (e_0,e_1,e_2,e_3) = (l, k, m, mbar),
  l.k = -1, m.mbar = +1, Riemann tensor as in Vol. 1 (MTW sign).

Connection coefficients  Gam_{abc} := g(e_a, nabla_{e_c} e_b)  (antisymmetric in ab).
Spin coefficients:
  varkappa = -g(m, nabla_l l)   tau = -g(m, nabla_k l)
  sigma    = -g(m, nabla_m l)   varrho = -g(m, nabla_mbar l)
  pi = g(mbar, nabla_l k)       nu = g(mbar, nabla_k k)
  mu = g(mbar, nabla_m k)       lambda = g(mbar, nabla_mbar k)
  epsilon = -1/2 [ g(k, nabla_l l) - g(mbar, nabla_l m) ]   (gamma, beta, alpha:
  same with nabla_l replaced by nabla_k, nabla_m, nabla_mbar)

The script
  1. derives the commutators of the tetrad vectors,
  2. derives the frame components of the Riemann tensor from the connection
     coefficients and checks the 18 "Ricci identities" written by hand,
  3. derives the Bianchi identities and checks the 8 vacuum ones written by hand,
  4. derives the transformation laws of the Weyl scalars under the three classes
     of tetrad transformations,
  5. checks the discriminant identity for the Petrov quartic.
Everything is done with formal symbols: no metric is specified.
"""
import itertools, sys
import sympy as sp

# ---------------------------------------------------------------- symbols
names = ['kap', 'sig', 'rho', 'tau', 'eps', 'bet', 'alp', 'gam', 'pi', 'lam', 'mu', 'nu']
S = {n: sp.Symbol(n) for n in names}
Sb = {n: sp.Symbol(n + 'b') for n in names}
psi = [sp.Symbol('Psi%d' % i) for i in range(5)]
psib = [sp.Symbol('Psi%db' % i) for i in range(5)]
# Ricci scalars: Phi_ij with conj(Phi_ij) = Phi_ji ; Lam real
Phi = {(i, j): sp.Symbol('Phi%d%d' % (i, j)) for i in range(3) for j in range(3)}
Lam = sp.Symbol('Lam')

conj_map = {}
for n in names:
    conj_map[S[n]] = Sb[n]; conj_map[Sb[n]] = S[n]
for i in range(5):
    conj_map[psi[i]] = psib[i]; conj_map[psib[i]] = psi[i]
for (i, j), s in Phi.items():
    conj_map[s] = Phi[(j, i)]
conj_map[Lam] = Lam
base_syms = list(conj_map.keys())
cidx = {0: 0, 1: 1, 2: 3, 3: 2}  # complex conjugation of frame indices

# formal directional derivatives d[c][s] = e_c(s)
dsym = {c: {s: sp.Symbol('d%d_%s' % (c, s.name)) for s in base_syms} for c in range(4)}
for c in range(4):
    for s in base_syms:
        conj_map[dsym[c][s]] = dsym[cidx[c]][conj_map[s]]


def conj(expr):
    return sp.sympify(expr).xreplace(conj_map).subs(sp.I, -sp.I) if expr != 0 else 0


def conj(expr):  # noqa: F811  (I handled explicitly)
    expr = sp.sympify(expr)
    return expr.xreplace({**conj_map, sp.I: -sp.I})


def der(c, expr):
    """formal derivative of a polynomial in the base symbols along e_c"""
    expr = sp.sympify(expr)
    return sp.expand(sum(sp.diff(expr, s) * dsym[c][s] for s in base_syms))


# ---------------------------------------------------------------- frame metric
eta = sp.zeros(4, 4)
eta[0, 1] = eta[1, 0] = -1
eta[2, 3] = eta[3, 2] = 1
etainv = eta.inv()
assert etainv == eta

# ---------------------------------------------------------------- connection
k_, s_, r_, t_ = S['kap'], S['sig'], S['rho'], S['tau']
e_, b_, a_, g_ = S['eps'], S['bet'], S['alp'], S['gam']
p_, l_, m_, n_ = S['pi'], S['lam'], S['mu'], S['nu']
kb, sb, rb, tb = Sb['kap'], Sb['sig'], Sb['rho'], Sb['tau']
eb, bb, ab, gb = Sb['eps'], Sb['bet'], Sb['alp'], Sb['gam']
pb, lb, mb, nb = Sb['pi'], Sb['lam'], Sb['mu'], Sb['nu']

G = {}  # G[(a,b,c)] = Gam_{abc}


def setG(a, b, c, val):
    G[(a, b, c)] = val
    G[(b, a, c)] = -val


for c, val in zip(range(4), [-k_, -t_, -s_, -r_]):
    setG(2, 0, c, val)
for c, val in zip(range(4), [p_, n_, m_, l_]):
    setG(3, 1, c, val)
for c in range(4):
    setG(3, 0, c, conj(G[(2, 0, cidx[c])]))
    setG(2, 1, c, conj(G[(3, 1, cidx[c])]))
setG(1, 0, 0, -(e_ + eb)); setG(3, 2, 0, e_ - eb)
setG(1, 0, 1, -(g_ + gb)); setG(3, 2, 1, g_ - gb)
setG(1, 0, 2, -(b_ + ab)); setG(3, 2, 2, b_ - ab)
setG(1, 0, 3, -(a_ + bb)); setG(3, 2, 3, a_ - bb)
for a in range(4):
    for c in range(4):
        G[(a, a, c)] = 0
# reality check: conj(Gam_{abc}) = Gam_{conj(a) conj(b) conj(c)}
for (a, b, c), v in G.items():
    assert sp.expand(conj(v) - G[(cidx[a], cidx[b], cidx[c])]) == 0
# definitions of eps, gam, bet, alp recovered
for c, x in zip(range(4), [e_, g_, b_, a_]):
    assert sp.expand(-sp.Rational(1, 2) * (G[(1, 0, c)] - G[(3, 2, c)]) - x) == 0


def Gup(a, b, c):  # Gam^a_{bc}
    return sum(etainv[a, f] * G[(f, b, c)] for f in range(4))


# ---------------------------------------------------------------- 1. commutators
# [e_c, e_d] = nabla_c e_d - nabla_d e_c = (Gam^f_{dc} - Gam^f_{cd}) e_f
def comm(c, d):
    return [sp.expand(Gup(f, d, c) - Gup(f, c, d)) for f in range(4)]


hand_comm = {
    # [k, l] = (gam+gamb) l + (eps+epsb) k - (taub+pi) m - (tau+pib) mbar
    (1, 0): [g_ + gb, e_ + eb, -(tb + p_), -(t_ + pb)],
    # [m, l] = (alpb+bet-pib) l + kap k - (rhob+eps-epsb) m - sig mbar
    (2, 0): [ab + b_ - pb, k_, -(rb + e_ - eb), -s_],
    # [m, k] = -nub l + (tau-alpb-bet) k + (mu-gam+gamb) m + lamb mbar
    (2, 1): [-nb, t_ - ab - b_, m_ - g_ + gb, lb],
    # [mbar, m] = (mub-mu) l + (rhob-rho) k + (alp-betb) m + (bet-alpb) mbar
    (3, 2): [mb - m_, rb - r_, a_ - bb, b_ - ab],
}
for (c, d), h in hand_comm.items():
    der_ = comm(c, d)
    assert all(sp.expand(x - y) == 0 for x, y in zip(der_, h)), ((c, d), der_)
print("1. commutators: OK")


# ---------------------------------------------------------------- 2. Riemann from connection
def Riem_up(a, b, c, d):
    """R^a_{bcd} = e_c(Gam^a_{bd}) - e_d(Gam^a_{bc}) + Gam^f_{bd} Gam^a_{fc}
                   - Gam^f_{bc} Gam^a_{fd} - (Gam^f_{dc} - Gam^f_{cd}) Gam^a_{bf}"""
    r = der(c, Gup(a, b, d)) - der(d, Gup(a, b, c))
    for f in range(4):
        r += Gup(f, b, d) * Gup(a, f, c) - Gup(f, b, c) * Gup(a, f, d)
        r -= (Gup(f, d, c) - Gup(f, c, d)) * Gup(a, b, f)
    return sp.expand(r)


Rconn = {}
for a, b, c, d in itertools.product(range(4), repeat=4):
    Rconn[(a, b, c, d)] = sp.expand(sum(eta[a, f] * Riem_up(f, b, c, d) for f in range(4)))

# --- curvature side: Weyl tensor parametrized by Psi's
pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
unk = {}
for i, P in enumerate(pairs):
    for j, Q in enumerate(pairs):
        if i <= j:
            unk[(P, Q)] = sp.Symbol('c_%d%d_%d%d' % (P + Q))


def Csym(a, b, c, d):
    if a == b or c == d:
        return 0
    sgn = 1
    if a > b:
        a, b = b, a; sgn = -sgn
    if c > d:
        c, d = d, c; sgn = -sgn
    P, Q = (a, b), (c, d)
    if pairs.index(P) > pairs.index(Q):
        P, Q = Q, P
    return sgn * unk[(P, Q)]


eqs = []
# cyclic identity
eqs.append(Csym(0, 1, 2, 3) + Csym(0, 2, 3, 1) + Csym(0, 3, 1, 2))
# trace-free
for b in range(4):
    for d in range(4):
        eqs.append(sum(etainv[a, c] * Csym(a, b, c, d) for a in range(4) for c in range(4)))
# definitions of the Weyl scalars
defs = [((0, 2, 0, 2), psi[0]), ((0, 1, 0, 2), psi[1]), ((0, 2, 3, 1), psi[2]),
        ((0, 1, 3, 1), psi[3]), ((1, 3, 1, 3), psi[4])]
for (a, b, c, d), p in defs:
    eqs.append(Csym(a, b, c, d) - p)
    eqs.append(Csym(cidx[a], cidx[b], cidx[c], cidx[d]) - conj(p))
sol = sp.solve(eqs, list(unk.values()), dict=True)
assert len(sol) == 1 and len(sol[0]) == len(unk), "Weyl parametrization not unique"
sol = sol[0]


def Weyl(a, b, c, d):
    return sp.expand(sp.sympify(Csym(a, b, c, d)).xreplace(sol))


# --- Ricci tensor parametrized by Phi's and Lam
# Phi00 = R(l,l)/2, Phi01 = R(l,m)/2, Phi02 = R(m,m)/2, Phi11 = (R(l,k)+R(m,mbar))/4,
# Phi12 = R(k,m)/2, Phi22 = R(k,k)/2, Lam = R/24,  R = -2R(l,k) + 2R(m,mbar)
Ric = sp.zeros(4, 4)


def setR(a, b, v):
    Ric[a, b] = v; Ric[b, a] = v


setR(0, 0, 2 * Phi[(0, 0)]); setR(1, 1, 2 * Phi[(2, 2)])
setR(0, 2, 2 * Phi[(0, 1)]); setR(0, 3, 2 * Phi[(1, 0)])
setR(1, 2, 2 * Phi[(1, 2)]); setR(1, 3, 2 * Phi[(2, 1)])
setR(2, 2, 2 * Phi[(0, 2)]); setR(3, 3, 2 * Phi[(2, 0)])
# R(l,k) + R(m,mbar) = 4 Phi11 ; -2R(l,k) + 2R(m,mbar) = 24 Lam
setR(0, 1, 2 * Phi[(1, 1)] - 6 * Lam)
setR(2, 3, 2 * Phi[(1, 1)] + 6 * Lam)
Rscal = sp.expand(sum(etainv[a, b] * Ric[a, b] for a in range(4) for b in range(4)))
assert Rscal == 24 * Lam


def Rcurv(a, b, c, d):
    r = Weyl(a, b, c, d)
    r += sp.Rational(1, 2) * (eta[a, c] * Ric[b, d] - eta[a, d] * Ric[b, c]
                              - eta[b, c] * Ric[a, d] + eta[b, d] * Ric[a, c])
    r -= Rscal / 6 * (eta[a, c] * eta[b, d] - eta[a, d] * eta[b, c])
    return sp.expand(r)


# the identities  E_{abcd} := Rconn_{abcd} - Rcurv_{abcd} = 0
E = {key: sp.expand(Rconn[key] - Rcurv(*key)) for key in Rconn}

D, Dk, dl, dlb = (lambda x: dsym[0][x]), (lambda x: dsym[1][x]), (lambda x: dsym[2][x]), (lambda x: dsym[3][x])
P = Phi
hand_ricci = {
    'a': D(r_) - dlb(k_) - (r_**2 + s_*sb + r_*(e_ + eb) - kb*t_ - k_*(3*a_ + bb - p_) + P[(0, 0)]),
    'b': D(s_) - dl(k_) - (s_*(r_ + rb + 3*e_ - eb) - k_*(t_ - pb + ab + 3*b_) + psi[0]),
    'c': D(t_) - Dk(k_) - (r_*(t_ + pb) + s_*(tb + p_) + t_*(e_ - eb) - k_*(3*g_ + gb) + psi[1] + P[(0, 1)]),
    'd': D(a_) - dlb(e_) - (a_*(r_ + eb - 2*e_) + b_*sb - bb*e_ - k_*l_ - kb*g_ + p_*(e_ + r_) + P[(1, 0)]),
    'e': D(b_) - dl(e_) - (s_*(a_ + p_) + b_*(rb - eb) - k_*(m_ + g_) - e_*(ab - pb) + psi[1]),
    'f': D(g_) - Dk(e_) - (a_*(t_ + pb) + b_*(tb + p_) - g_*(e_ + eb) - e_*(g_ + gb) + t_*p_ - n_*k_
                           + psi[2] + P[(1, 1)] - Lam),
    'g': D(l_) - dlb(p_) - (r_*l_ + sb*m_ + p_*(p_ + a_ - bb) - n_*kb - l_*(3*e_ - eb) + P[(2, 0)]),
    'h': D(m_) - dl(p_) - (rb*m_ + s_*l_ + p_*(pb - ab + b_) - m_*(e_ + eb) - n_*k_ + psi[2] + 2*Lam),
    'i': D(n_) - Dk(p_) - (m_*(p_ + tb) + l_*(pb + t_) + p_*(g_ - gb) - n_*(3*e_ + eb) + psi[3] + P[(2, 1)]),
    'j': Dk(l_) - dlb(n_) - (-l_*(m_ + mb + 3*g_ - gb) + n_*(3*a_ + bb + p_ - tb) - psi[4]),
    'k': dl(r_) - dlb(s_) - (r_*(ab + b_) - s_*(3*a_ - bb) + t_*(r_ - rb) + k_*(m_ - mb) - psi[1] + P[(0, 1)]),
    'l': dl(a_) - dlb(b_) - (m_*r_ - l_*s_ + a_*ab + b_*bb - 2*a_*b_ + g_*(r_ - rb) + e_*(m_ - mb)
                             - psi[2] + P[(1, 1)] + Lam),
    'm': dl(l_) - dlb(m_) - (n_*(r_ - rb) + p_*(m_ - mb) + m_*(a_ + bb) + l_*(ab - 3*b_) - psi[3] + P[(2, 1)]),
    'n': dl(n_) - Dk(m_) - (m_**2 + l_*lb + m_*(g_ + gb) - nb*p_ + n_*(t_ - 3*b_ - ab) + P[(2, 2)]),
    'o': dl(g_) - Dk(b_) - (g_*(t_ - ab - b_) + m_*t_ - s_*n_ - e_*nb - b_*(g_ - gb - m_) + a_*lb + P[(1, 2)]),
    'p': dl(t_) - Dk(s_) - (m_*s_ + lb*r_ + t_*(t_ + b_ - ab) - s_*(3*g_ - gb) - k_*nb + P[(0, 2)]),
    'q': Dk(r_) - dlb(t_) - (-(r_*mb + s_*l_) + t_*(bb - a_ - tb) + r_*(g_ + gb) + n_*k_ - psi[2] - 2*Lam),
    'r': Dk(a_) - dlb(g_) - (n_*(r_ + e_) - l_*(t_ + b_) + a_*(gb - mb) + g_*(bb - tb) - psi[3]),
}
# candidates: components R_{20cd}, R_{31cd}, (R_{10cd}-R_{32cd})/2
cands = {}
for (c, d) in pairs:
    cands[('20', c, d)] = E[(2, 0, c, d)]
    cands[('31', c, d)] = E[(3, 1, c, d)]
    cands[('eps', c, d)] = sp.expand((E[(1, 0, c, d)] - E[(3, 2, c, d)]) / 2)
ok = True
ricci_origin = {}
for name, h in hand_ricci.items():
    h = sp.expand(h)
    found = None
    for key, ex in cands.items():
        for sgn in (1, -1):
            if sp.expand(h - sgn * ex) == 0:
                found = (key, sgn)
    if found is None:
        ok = False
        print("   Ricci identity (%s): NO MATCH" % name)
    else:
        ricci_origin[name] = found
assert ok
assert len(set(v[0] for v in ricci_origin.values())) == 18
print("2. the 18 Ricci identities (a)-(r): OK")
for name in sorted(ricci_origin):
    print("     (%s) <- component %s, sign %+d" % (name, ricci_origin[name][0], ricci_origin[name][1]))

# print the frame components of the Weyl tensor (for the text)
print("   Weyl components:")
for (Pp, Q) in sorted(unk):
    print("     C_%d%d%d%d =" % (Pp + Q), Weyl(*(Pp + Q)))

# ---------------------------------------------------------------- 3. Bianchi identities
# R_{abcd} as functions of Psi, Phi, Lam
Rc = {key: Rcurv(*key) for key in Rconn}


def nablaR(e, a, b, c, d):
    r = der(e, Rc[(a, b, c, d)])
    for f in range(4):
        r -= Gup(f, a, e) * Rc[(f, b, c, d)] + Gup(f, b, e) * Rc[(a, f, c, d)] \
             + Gup(f, c, e) * Rc[(a, b, f, d)] + Gup(f, d, e) * Rc[(a, b, c, f)]
    return sp.expand(r)


vac = {s: 0 for s in list(Phi.values()) + [Lam]}
for c in range(4):
    for s in list(Phi.values()) + [Lam]:
        vac[dsym[c][s]] = 0
B = {}
for (e, a, b) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
    for (c, d) in pairs:
        B[(e, a, b, c, d)] = sp.expand(nablaR(e, a, b, c, d) + nablaR(a, b, e, c, d) + nablaR(b, e, a, c, d))
Bvac = {key: sp.expand(v.xreplace(vac)) for key, v in B.items()}
p0, p1, p2, p3, p4 = psi
hand_bianchi = {
    1: D(p1) - dlb(p0) - (-3*k_*p2 + (2*e_ + 4*r_)*p1 - (-p_ + 4*a_)*p0),
    2: D(p2) - dlb(p1) - (-2*k_*p3 + 3*r_*p2 - (-2*p_ + 2*a_)*p1 - l_*p0),
    3: D(p3) - dlb(p2) - (-k_*p4 - (2*e_ - 2*r_)*p3 + 3*p_*p2 - 2*l_*p1),
    4: D(p4) - dlb(p3) - (-(4*e_ - r_)*p4 + (4*p_ + 2*a_)*p3 - 3*l_*p2),
    5: Dk(p0) - dl(p1) - ((4*g_ - m_)*p0 - (4*t_ + 2*b_)*p1 + 3*s_*p2),
    6: Dk(p1) - dl(p2) - (n_*p0 + (2*g_ - 2*m_)*p1 - 3*t_*p2 + 2*s_*p3),
    7: Dk(p2) - dl(p3) - (2*n_*p1 - 3*m_*p2 + (2*b_ - 2*t_)*p3 + s_*p4),
    8: Dk(p3) - dl(p4) - (3*n_*p2 - (2*g_ + 4*m_)*p3 + (4*b_ - t_)*p4),
}
okB = True
bianchi_origin = {}
for name, h in hand_bianchi.items():
    h = sp.expand(h)
    found = None
    for key, ex in Bvac.items():
        for sgn in (1, -1):
            if ex != 0 and sp.expand(h - sgn * ex) == 0:
                found = (key, sgn)
    if found is None:
        okB = False
        print("   Bianchi identity (%d): NO MATCH" % name)
    else:
        bianchi_origin[name] = found
assert okB
print("3. the 8 vacuum Bianchi identities: OK")
for name in sorted(bianchi_origin):
    print("     (%d) <- cyclic sum %s, sign %+d" % (name, bianchi_origin[name][0], bianchi_origin[name][1]))
# full (non-vacuum) versions of the same components, for later chapters
full_bianchi = {name: sp.expand(sgn * B[key]) for name, (key, sgn) in bianchi_origin.items()}
for name in sorted(full_bianchi):
    extra = sp.expand(full_bianchi[name] - sp.expand(hand_bianchi[name]))
    print("     (%d) matter terms to add to LHS-RHS: %s" % (name, extra))


# ---------------------------------------------------------------- 4. tetrad transformations
def transformed_psis(L):
    """L[a][b]: new frame e'_a = L[a][b] e_b ; returns the new Weyl scalars"""
    out = []
    for (a, b, c, d), _ in defs:
        v = 0
        for f, g, h, i in itertools.product(range(4), repeat=4):
            coef = L[a][f] * L[b][g] * L[c][h] * L[d][i]
            if coef != 0:
                v += coef * Weyl(f, g, h, i)
        out.append(sp.expand(v))
    return out


def check_frame(L):
    for a in range(4):
        for b in range(4):
            v = sum(L[a][f] * L[b][g] * eta[f, g] for f in range(4) for g in range(4))
            assert sp.simplify(v - eta[a, b]) == 0


aa, aab = sp.symbols('a ab')      # complex parameter and its conjugate
bbp, bbpb = sp.symbols('b bb')
A, th = sp.symbols('A theta', positive=True)
# class I : l' = l, m' = m + a l, mbar' = mbar + ab l, k' = k + ab m + a mbar + a ab l
L1 = [[1, 0, 0, 0], [aa * aab, 1, aab, aa], [aa, 0, 1, 0], [aab, 0, 0, 1]]
# class II: k' = k, m' = m + b k, mbar' = mbar + bb k, l' = l + bb m + b mbar + b bb k
L2 = [[1, bbp * bbpb, bbpb, bbp], [0, 1, 0, 0], [0, bbp, 1, 0], [0, bbpb, 0, 1]]
# class III: l' = A l, k' = k/A, m' = e^{i th} m
ei = sp.exp(sp.I * th)
L3 = [[A, 0, 0, 0], [0, 1 / A, 0, 0], [0, 0, ei, 0], [0, 0, 0, 1 / ei]]
for L in (L1, L2, L3):
    check_frame(L)
t1 = transformed_psis(L1)
hand1 = [p0, p1 + aab * p0, p2 + 2 * aab * p1 + aab**2 * p0,
         p3 + 3 * aab * p2 + 3 * aab**2 * p1 + aab**3 * p0,
         p4 + 4 * aab * p3 + 6 * aab**2 * p2 + 4 * aab**3 * p1 + aab**4 * p0]
assert all(sp.expand(x - y) == 0 for x, y in zip(t1, hand1)), t1
t2 = transformed_psis(L2)
hand2 = [p0 + 4 * bbp * p1 + 6 * bbp**2 * p2 + 4 * bbp**3 * p3 + bbp**4 * p4,
         p1 + 3 * bbp * p2 + 3 * bbp**2 * p3 + bbp**3 * p4,
         p2 + 2 * bbp * p3 + bbp**2 * p4, p3 + bbp * p4, p4]
assert all(sp.expand(x - y) == 0 for x, y in zip(t2, hand2)), t2
t3 = transformed_psis(L3)
hand3 = [A**2 * ei**2 * p0, A * ei * p1, p2, p3 / (A * ei), p4 / (A**2 * ei**2)]
assert all(sp.simplify(x - y) == 0 for x, y in zip(t3, hand3)), t3
print("4. transformation laws of the Weyl scalars (classes I, II, III): OK")

# ---------------------------------------------------------------- 5. Petrov quartic
bq = sp.Symbol('bq')
quartic = p4 * bq**4 + 4 * p3 * bq**3 + 6 * p2 * bq**2 + 4 * p1 * bq + p0
I_ = p0 * p4 - 4 * p1 * p3 + 3 * p2**2
J_ = sp.Matrix([[p4, p3, p2], [p3, p2, p1], [p2, p1, p0]]).det()
disc = sp.discriminant(quartic, bq)
assert sp.expand(disc - 256 * (I_**3 - 27 * J_**2)) == 0
# invariance of I and J under the three classes
for t in (t1, t2, t3):
    sub = dict(zip(psi, t))
    assert sp.simplify(sp.expand(I_.xreplace(sub)) - I_) == 0
    assert sp.simplify(sp.expand(J_.xreplace(sub)) - J_) == 0
print("5. discriminant of the Petrov quartic = 256 (I^3 - 27 J^2); I, J invariant: OK")
print("ALL CHECKS PASSED")
