#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec), Sec. 10.4 "Adjoint operators and Hertz potentials": computer algebra checks.

Usage:  python3 rec_check3.py          (SymPy + mpmath; about 7 minutes, most of it in part C)

Part A  (general formulas; Kerr, a = 3/5, m = 1; Kinnersley tetrad and a tetrad with eps != 0)
  A1  divergences of the tetrad vectors (e:rec:div_tetrad)
  A2  the sixteen first-order adjoints of Table t:rec:adjoints and six electromagnetic ones
  A3  adjoints of the decoupled operators: (e:rec:O_dagger), (e:rec:O_dagger_em)
  A4  adjoints of the source operators: (e:rec:S_dagger), (e:rec:S_dagger_em), against adjoints built from coordinate divergences
  A5  negative control
Part B  (Kerr, Kinnersley tetrad)
  B1  reduced forms (e:rec:IRG_Kerr), (e:rec:ORG_Kerr), (e:rec:Hertz_em_Kerr_l), (e:rec:Hertz_em_Kerr_k)
  B2  adjoint of the Teukolsky operator, Lemma p:rec:adjoint_T, with the explicit current of its proof (s = 2, 1, 1/2)
  B3  O_0^dagger = T_{-2}/(2 rho^2), O_4^dagger = rho^{-4} T_2 rho^4/(2 rho^2), and the same for s = -1, +1
Part C  (Wald's theorem, end to end, on local solutions of the Teukolsky equations given by exact Taylor polynomials)
  C1  psi with T_{-2} psi = 0  ->  h = S_0^dagger psi:  delta Ric[h] = 0,  h_ab l^b = 0,  trace = 0   (Property p:rec:Hertz_Kerr, 1)
  C2  psi = zeta^4 psi', T_2 psi' = 0  ->  h = S_4^dagger psi:  delta Ric[h] = 0,  h_ab k^b = 0,  trace = 0
  C3  negative controls for C1 and C2: the same tensors at a point where the Taylor polynomial is not a solution
  C4  electromagnetic potentials (e:rec:Hertz_em_l), (e:rec:Hertz_em_k): Maxwell equations, gauge conditions, negative control
  C5  self-adjointness identity (e:rec:self_adjoint_em) of the Maxwell operator
Part D  Example x:rec:Hertz_flat (flat spacetime): psi = r^2 sin(theta) and sin(theta)/r; a potential depending on phi
Part E  Property p:rec:reciprocity
  E1  Delta^{-2} R S e^{i w t - i m phi} solves T_2 when R, S solve the radial and angular equations of spin weight -2
  E2  -16 pi rho^2 T.(S_4^dagger psi^sharp) = 4 pi {braces of (e:rec:Z_integral)}, component by component
  E3  electromagnetic analogue: first line of (e:rec:Z_integral_em) = -2 mu_0 rho^2 j.A^sharp
  E4  h^sharp = (1/4) iota^* (S_0^dagger psi_sharp), iota = reflection (t, phi) -> (-t, -phi)   (e:rec:reflection)
"""
import sys, os, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import mpmath as mp
import kerr_np as kn

T0 = time.time()
I = sp.I
half = sp.Rational(1, 2)
mp.mp.dps = 40
NCHECK = [0]


def ok(label, value, tol, extra=""):
    v = float(value)
    assert v < tol, "FAILED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-78s %.1e %s" % (label, v, extra), flush=True)


def big(label, value, floor):
    v = float(value)
    assert v > floor, "NEGATIVE CONTROL NOT DETECTED: %s (%.3e)" % (label, v)
    NCHECK[0] += 1
    print("  [ok] %-78s %.1e (must be > %.0e)" % (label, v, floor), flush=True)


# ------------------------------------------------------------------------------------------------------------------
K = kn.setup()
t, r, th, ph = K.X
a, m = K.a, K.m
KIN = kn.kinnersley(K)
ROT = kn.rotate(K, KIN, 1 + r / 7 + sp.cos(th) / 5, r / 3 + sp.sin(th) / 2)
ze, zb, De, Sig = K.zet, K.zetb, K.Dl, K.Sig
Dep = sp.diff(De, r)
cot = sp.cos(th) / sp.sin(th)
s2 = sp.sqrt(2)

random.seed(5)


def rf(seed_shift=0):
    """A 'generic' complex function of the four coordinates."""
    c = sp.Rational(random.randint(1, 9), random.randint(1, 5)) * (1 + I * sp.Rational(random.randint(-3, 3), 4))
    return c * r**(-random.randint(0, 2)) * sp.exp(sp.Rational(random.randint(-2, 2), 10) * r) * sp.cos(th + sp.Rational(random.randint(0, 6), 5)) \
        * sp.exp(I * (sp.Rational(random.randint(-5, 5), 7) * t + random.randint(-2, 2) * ph))


PTS = [(mp.mpf('3.1'), mp.mpf('0.7')), (mp.mpf('2.3'), mp.mpf('2.1'))]


def num(e, pt):
    return mp.mpc(sp.N(e.subs({t: sp.Rational(1, 3), ph: sp.Rational(2, 7)}).subs({r: sp.Float(str(pt[0]), 45), th: sp.Float(str(pt[1]), 45)}), 40))


def rel(x, y):
    out = mp.mpf(0)
    for pt in PTS:
        X_, Y_ = num(x, pt), num(y, pt)
        assert abs(X_) > mp.mpf(10)**(-8), "trivial comparison"
        out = max(out, abs(X_ - Y_) / (abs(X_) + abs(Y_)))
    return out


# ==================================================================================================================
print("Part A: adjoints in terms of the spin coefficients", flush=True)
for name, T in (("Kinnersley", KIN), ("eps != 0", ROT)):
    c = T['c']
    VEC = {n: kn.vec(K, T[n]) for n in ('l', 'k', 'm', 'mb')}
    dv = {n: kn.div(K, T[n]) for n in ('l', 'k', 'm', 'mb')}
    # A1
    e = max(rel(dv['l'], c['eps'] + c['epsb'] - c['rho'] - c['rhob']), rel(dv['k'], c['mu'] + c['mub'] - c['gam'] - c['gamb']),
            rel(dv['m'], c['pib'] - c['tau'] + c['bet'] - c['alpb']), rel(dv['mb'], c['pi'] - c['taub'] + c['betb'] - c['alp']))
    ok("A1 [%s] divergences of l, k, m, mbar" % name, e, 1e-30)
    V = {'D': 'l', 'K': 'k', 'd': 'm', 'db': 'mb'}

    def op(v, cc):
        return lambda f: VEC[V[v]](f) + cc * f

    def adj(v, cc):                 # exact adjoint, from the coordinate divergence of the vector field
        return lambda f: -VEC[V[v]](f) - dv[V[v]] * f + cc * f

    psi = rf()
    P2 = c['Psi2']
    eps, epb, rho, rhb, mu, mub, gam, gab = c['eps'], c['epsb'], c['rho'], c['rhob'], c['mu'], c['mub'], c['gam'], c['gamb']
    tau, tab, pi_, pib, bet, beb, alp, alb = c['tau'], c['taub'], c['pi'], c['pib'], c['bet'], c['betb'], c['alp'], c['alpb']
    # A2: Table t:rec:adjoints  (operator, minus its adjoint)
    table = [
        (('D', -3 * eps + epb - 4 * rho - rhb), ('D', 4 * eps + 3 * rho)),
        (('d', pib - alb - 3 * bet - 4 * tau), ('d', 4 * bet + 3 * tau)),
        (('d', 2 * pib - 2 * bet), ('d', 3 * bet - alb - tau - pib)),
        (('D', -2 * eps + 2 * epb - rhb), ('D', 3 * eps - epb - rho)),
        (('d', pib - 2 * alb - 2 * bet), ('d', 3 * bet + alb - tau)),
        (('D', -2 * eps - 2 * rhb), ('D', 3 * eps + epb - rho + rhb)),
        (('K', -4 * gam + mu), ('K', 3 * gam - gab + mub)),
        (('db', pi_ - 4 * alp), ('db', beb + 3 * alp - tab)),
        (('K', 3 * gam - gab + 4 * mu + mub), ('K', -4 * gam - 3 * mu)),
        (('db', -tab + beb + 3 * alp + 4 * pi_), ('db', -4 * alp - 3 * pi_)),
        (('db', -2 * tab + 2 * alp), ('db', beb - 3 * alp + tab + pi_)),
        (('K', 2 * gam - 2 * gab + mub), ('K', -3 * gam + gab + mu)),
        (('db', -tab + 2 * beb + 2 * alp), ('db', -beb - 3 * alp + pi_)),
        (('K', 2 * gam + 2 * mub), ('K', -3 * gam - gab + mu - mub)),
        (('D', 4 * eps - rho), ('D', -3 * eps + epb - rhb)),
        (('d', -tau + 4 * bet), ('d', -3 * bet - alb + pib)),
    ]
    e = max(rel(adj(*A)(psi), -op(*B)(psi)) for A, B in table)
    ok("A2 [%s] the 16 entries of Table t:rec:adjoints" % name, e, 1e-30)
    em_table = [
        (('D', -eps + epb - 2 * rho - rhb), ('D', 2 * eps + rho)),
        (('d', -bet - alb - 2 * tau + pib), ('d', 2 * bet + tau)),
        (('K', gam - gab + 2 * mu + mub), ('K', -2 * gam - mu)),
        (('db', alp + beb + 2 * pi_ - tab), ('db', -2 * alp - pi_)),
        (('K', mu - 2 * gam), ('K', gam - gab + mub)),
        (('db', pi_ - 2 * alp), ('db', alp + beb - tab)),
    ]
    e = max(rel(adj(*A)(psi), -op(*B)(psi)) for A, B in em_table)
    ok("A2 [%s] first-order adjoints of the electromagnetic operators" % name, e, 1e-30)
    # A3: decoupled operators
    a1, a2, a3, a4 = table[0][0], table[6][0], table[1][0], table[7][0]
    b1, b2, b3, b4 = table[8][0], table[14][0], table[9][0], table[15][0]

    def O0(f):
        return op(*a1)(op(*a2)(f)) - op(*a3)(op(*a4)(f)) - 3 * P2 * f

    def O4(f):
        return op(*b1)(op(*b2)(f)) - op(*b3)(op(*b4)(f)) - 3 * P2 * f

    O0adj = adj(*a2)(adj(*a1)(psi)) - adj(*a4)(adj(*a3)(psi)) - 3 * P2 * psi
    O4adj = adj(*b2)(adj(*b1)(psi)) - adj(*b4)(adj(*b3)(psi)) - 3 * P2 * psi
    w43 = P2**sp.Rational(4, 3)
    ok("A3 [%s] O_0^dag = Psi2^-4/3 O_4 Psi2^4/3" % name, rel(O0adj, O4(w43 * psi) / w43), 1e-30)
    ok("A3 [%s] O_4^dag = Psi2^-4/3 O_0 Psi2^4/3" % name, rel(O4adj, O0(w43 * psi) / w43), 1e-30)
    O0dag_printed = op('K', 3 * gam - gab + mub)(op('D', 4 * eps + 3 * rho)(psi)) - op('db', beb + 3 * alp - tab)(op('d', 4 * bet + 3 * tau)(psi)) - 3 * P2 * psi
    ok("A3 [%s] explicit form (e:rec:O0_dagger_explicit)" % name, rel(O0adj, O0dag_printed), 1e-30)
    e1_, e2_, e3_, e4_ = em_table[0][0], em_table[4][0], em_table[1][0], em_table[5][0]
    f1, f2, f3, f4 = em_table[2][0], ('D', 2 * eps - rho), em_table[3][0], ('d', 2 * bet - tau)

    def Op0(f):
        return op(*e1_)(op(*e2_)(f)) - op(*e3_)(op(*e4_)(f))

    def Op2(f):
        return op(*f1)(op(*f2)(f)) - op(*f3)(op(*f4)(f))

    Op0adj = adj(*e2_)(adj(*e1_)(psi)) - adj(*e4_)(adj(*e3_)(psi))
    Op2adj = adj(*f2)(adj(*f1)(psi)) - adj(*f4)(adj(*f3)(psi))
    w23 = P2**sp.Rational(2, 3)
    ok("A3 [%s] O_phi0^dag = Psi2^-2/3 O_phi2 Psi2^2/3" % name, rel(Op0adj, Op2(w23 * psi) / w23), 1e-30)
    ok("A3 [%s] O_phi2^dag = Psi2^-2/3 O_phi0 Psi2^2/3" % name, rel(Op2adj, Op0(w23 * psi) / w23), 1e-30)
    Op0dag_printed = op('K', gam - gab + mub)(op('D', 2 * eps + rho)(psi)) - op('db', alp + beb - tab)(op('d', 2 * bet + tau)(psi))
    ok("A3 [%s] explicit form (e:rec:O_phi0_dagger)" % name, rel(Op0adj, Op0dag_printed), 1e-30)
    # A4: source operators.  S_0 T = 1/2 A1 [A3 T_lm - A4 T_mm] - 1/2 A2 [A5 T_ll - A6 T_lm]  (A_i = lines 1..6 of the table)
    A1_, A2_, A3_, A4_, A5_, A6_ = [table[i][0] for i in range(6)]
    Y_lm = half * (adj(*A3_)(adj(*A1_)(psi)) + adj(*A6_)(adj(*A2_)(psi)))       # coefficient of l^(a m^b)
    Y_mm = -half * adj(*A4_)(adj(*A1_)(psi))
    Y_ll = -half * adj(*A5_)(adj(*A2_)(psi))
    pr_ll = -half * op('d', 3 * bet + alb - tau)(op('d', 4 * bet + 3 * tau)(psi))
    pr_mm = -half * op('D', 3 * eps - epb - rho)(op('D', 4 * eps + 3 * rho)(psi))
    pr_lm = half * (op('D', 3 * eps + epb - rho + rhb)(op('d', 4 * bet + 3 * tau)(psi)) + op('d', 3 * bet - alb - tau - pib)(op('D', 4 * eps + 3 * rho)(psi)))
    ok("A4 [%s] S_0^dag: coefficients of ll, mm, l(m  (e:rec:S0_dagger)" % name, max(rel(Y_ll, pr_ll), rel(Y_mm, pr_mm), rel(Y_lm, pr_lm)), 1e-30)
    B1_, B2_, B3_, B4_, B5_, B6_ = [table[i][0] for i in range(8, 14)]
    Z_kmb = half * (adj(*B3_)(adj(*B1_)(psi)) + adj(*B6_)(adj(*B2_)(psi)))
    Z_mbmb = -half * adj(*B4_)(adj(*B1_)(psi))
    Z_kk = -half * adj(*B5_)(adj(*B2_)(psi))
    q_kk = -half * op('db', -beb - 3 * alp + pi_)(op('db', -4 * alp - 3 * pi_)(psi))
    q_mbmb = -half * op('K', -3 * gam + gab + mu)(op('K', -4 * gam - 3 * mu)(psi))
    q_kmb = half * (op('K', -3 * gam - gab + mu - mub)(op('db', -4 * alp - 3 * pi_)(psi)) + op('db', beb - 3 * alp + tab + pi_)(op('K', -4 * gam - 3 * mu)(psi)))
    ok("A4 [%s] S_4^dag: coefficients of kk, mbmb, k(mb  (e:rec:S4_dagger)" % name, max(rel(Z_kk, q_kk), rel(Z_mbmb, q_mbmb), rel(Z_kmb, q_kmb)), 1e-30)
    # S_phi0 j = 1/2 [e1 j_m - e3 j_l]  ->  adjoint 1/2 [m e1^dag psi - l e3^dag psi];  printed 1/2 [(d + 2 bet + tau) psi l - (D + 2 eps + rho) psi m]
    e = max(rel(-half * adj(*e3_)(psi), half * op('d', 2 * bet + tau)(psi)), rel(half * adj(*e1_)(psi), -half * op('D', 2 * eps + rho)(psi)),
            rel(-half * adj(*f1)(psi), half * op('K', -2 * gam - mu)(psi)), rel(half * adj(*f3)(psi), -half * op('db', -2 * alp - pi_)(psi)))
    ok("A4 [%s] S_phi0^dag and S_phi2^dag  (e:rec:S_dagger_em)" % name, e, 1e-30)
    if name == "eps != 0":
        # A5: negative controls (one coefficient altered)
        bad = op('K', 3 * gam - gab + mub)(op('D', 4 * eps + 2 * rho)(psi)) - op('db', beb + 3 * alp - tab)(op('d', 4 * bet + 3 * tau)(psi)) - 3 * P2 * psi
        big("A5 O_0^dag with 3 rho replaced by 2 rho", rel(O0adj, bad), 1e-3)
        bad = half * (op('D', 3 * eps + epb - rho + rhb)(op('d', 4 * bet + 3 * tau)(psi)) + op('d', 3 * bet - alb - tau + pib)(op('D', 4 * eps + 3 * rho)(psi)))
        big("A5 S_0^dag, l(m coefficient with -pib replaced by +pib", rel(Y_lm, bad), 1e-3)
        big("A5 adjoint of D without the divergence term", rel(adj('D', 0)(psi), -VEC['l'](psi)), 1e-3)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part B: Kerr, Kinnersley tetrad", flush=True)
c = KIN['c']
COV = kn.covectors(K, KIN)
D, Dk, de, deb = [kn.vec(K, KIN[n]) for n in ('l', 'k', 'm', 'mb')]


def opk(v, cc):
    return lambda f: v(f) + cc * f


def Kop(f):
    return (r**2 + a**2) * sp.diff(f, t) + a * sp.diff(f, ph)


def Qop(f):
    return I * a * sp.sin(th) * sp.diff(f, t) + I / sp.sin(th) * sp.diff(f, ph)


def Dp(n, f):
    return sp.diff(f, r) + Kop(f) / De + n * Dep * f / De


def Dm(n, f):
    return sp.diff(f, r) - Kop(f) / De + n * Dep * f / De


def Lp(n, f):
    return sp.diff(f, th) + Qop(f) + n * cot * f


def Lm(n, f):
    return sp.diff(f, th) - Qop(f) + n * cot * f


def S0dag(psi):
    """Coefficients of l_a l_b, m_a m_b and l_(a m_b) in (e:rec:S0_dagger), Kinnersley tetrad (eps = 0)."""
    g_ll = -half * opk(de, 3 * c['bet'] + c['alpb'] - c['tau'])(opk(de, 4 * c['bet'] + 3 * c['tau'])(psi))
    g_mm = -half * opk(D, -c['rho'])(opk(D, 3 * c['rho'])(psi))
    g_lm = half * (opk(D, -c['rho'] + c['rhob'])(opk(de, 4 * c['bet'] + 3 * c['tau'])(psi)) + opk(de, 3 * c['bet'] - c['alpb'] - c['tau'] - c['pib'])(opk(D, 3 * c['rho'])(psi)))
    return g_ll, g_mm, g_lm


def S4dag(psi):
    """Coefficients of k_a k_b, mb_a mb_b and k_(a mb_b) in (e:rec:S4_dagger)."""
    q_kk = -half * opk(deb, -c['betb'] - 3 * c['alp'] + c['pi'])(opk(deb, -4 * c['alp'] - 3 * c['pi'])(psi))
    q_mbmb = -half * opk(Dk, -3 * c['gam'] + c['gamb'] + c['mu'])(opk(Dk, -4 * c['gam'] - 3 * c['mu'])(psi))
    q_kmb = half * (opk(Dk, -3 * c['gam'] - c['gamb'] + c['mu'] - c['mub'])(opk(deb, -4 * c['alp'] - 3 * c['pi'])(psi))
                    + opk(deb, c['betb'] - 3 * c['alp'] + c['taub'] + c['pi'])(opk(Dk, -4 * c['gam'] - 3 * c['mu'])(psi)))
    return q_kk, q_mbmb, q_kmb


psi = rf()
g_ll, g_mm, g_lm = S0dag(psi)
pt_ = psi / ze**3
# h_kk = coefficient of ll, h_mbmb = coefficient of mm, h_kmb = -1/2 coefficient of l(m
e = max(rel(g_ll, -Lp(1, ze**4 * Lp(2, pt_)) / (4 * ze * zb**2)), rel(g_mm, -Dp(0, ze**4 * Dp(0, pt_)) / (2 * ze)),
        rel(-half * g_lm, -zb / (4 * s2 * ze) * (Dp(0, ze**4 / zb**2 * Lp(2, pt_)) + Lp(2, ze**4 / zb**2 * Dp(0, pt_)))))
ok("B1 ingoing radiation gauge: h_kk, h_mbmb, h_kmb  (e:rec:IRG_Kerr)", e, 1e-30)
q_kk, q_mbmb, q_kmb = S4dag(psi)
pc = psi / ze**7
e = max(rel(q_kk, -ze / 4 * Lm(1, ze**4 * Lm(2, pc))), rel(q_mbmb, -De**2 * ze / (8 * zb**2) * Dm(2, ze**4 * Dm(2, pc))),
        rel(-half * q_kmb, De * ze * zb / (8 * s2) * (Dm(2, ze**4 / zb**2 * Lm(2, pc)) + Lm(2, ze**4 / zb**2 * Dm(2, pc)))))
ok("B1 outgoing radiation gauge: h_ll, h_mm, h_lm  (e:rec:ORG_Kerr)", e, 1e-30)
A_l = half * opk(de, 2 * c['bet'] + c['tau'])(psi)
A_m = -half * opk(D, c['rho'])(psi)
ok("B1 (e:rec:Hertz_em_Kerr_l)", max(rel(A_l, ze / (2 * s2 * zb) * Lp(1, psi / ze)), rel(A_m, -ze / 2 * Dp(0, psi / ze))), 1e-30)
B_mb = half * opk(Dk, -2 * c['gam'] - c['mu'])(psi)
B_k = -half * opk(deb, -2 * c['alp'] - c['pi'])(psi)
ok("B1 (e:rec:Hertz_em_Kerr_k)", max(rel(B_mb, -De * ze**2 / (4 * zb) * Dm(1, psi / ze**3)), rel(B_k, -ze**2 / (2 * s2) * Lm(1, psi / ze**3))), 1e-30)


def Teuk(s, F):
    return ((r**2 + a**2)**2 / De - a**2 * sp.sin(th)**2) * sp.diff(F, t, 2) + 4 * m * a * r / De * sp.diff(F, t, ph) + (a**2 / De - 1 / sp.sin(th)**2) * sp.diff(F, ph, 2) \
        - De**(-s) * sp.diff(De**(s + 1) * sp.diff(F, r), r) - sp.diff(sp.sin(th) * sp.diff(F, th), th) / sp.sin(th) \
        - 2 * s * (a * (r - m) / De + I * sp.cos(th) / sp.sin(th)**2) * sp.diff(F, ph) - 2 * s * (m * (r**2 - a**2) / De - r - I * a * sp.cos(th)) * sp.diff(F, t) \
        + (s**2 * sp.cos(th)**2 / sp.sin(th)**2 - s) * F


# B2: psi1 T_s psi2 - psi2 T_{-s} psi1 = d_t sig^t + d_r sig^r + (1/sin) d_th (sin sig^th) + d_ph sig^ph, with the current of the proof
p1, p2 = rf(), rf()
ctt = (r**2 + a**2)**2 / De - a**2 * sp.sin(th)**2
ctp = 4 * m * a * r / De
cpp = a**2 / De - 1 / sp.sin(th)**2
cph = a * (r - m) / De + I * sp.cos(th) / sp.sin(th)**2
ct = m * (r**2 - a**2) / De - r - I * a * sp.cos(th)
RHS = {}
for s in (2, 1, half):
    sig_t = ctt * (p1 * sp.diff(p2, t) - p2 * sp.diff(p1, t)) + ctp * p1 * sp.diff(p2, ph) - 2 * s * ct * p1 * p2
    sig_p = cpp * (p1 * sp.diff(p2, ph) - p2 * sp.diff(p1, ph)) - ctp * p2 * sp.diff(p1, t) - 2 * s * cph * p1 * p2
    sig_th = -(p1 * sp.diff(p2, th) - p2 * sp.diff(p1, th))
    sig_r = De**(s + 1) * (p2 * sp.diff(De**(-s) * p1, r) - De**(-s) * p1 * sp.diff(p2, r))
    lhs = p1 * Teuk(s, p2) - p2 * Teuk(-s, p1)
    rhs = sp.diff(sig_t, t) + sp.diff(sig_r, r) + sp.diff(sp.sin(th) * sig_th, th) / sp.sin(th) + sp.diff(sig_p, ph)
    RHS[s] = rhs
    ok("B2 adjoint of the Teukolsky operator, s = %s  (Lemma p:rec:adjoint_T)" % s, rel(lhs, rhs), 1e-30)
big("B2 negative control: T_s in place of T_{-s} (s = 2)", rel(p1 * Teuk(2, p2) - p2 * Teuk(2, p1), RHS[2]), 1e-3)

# B3: exact adjoints against the Teukolsky operators
dvk = {n: kn.div(K, KIN[n]) for n in ('l', 'k', 'm', 'mb')}
VK = {'D': (D, dvk['l']), 'K': (Dk, dvk['k']), 'd': (de, dvk['m']), 'db': (deb, dvk['mb'])}


def adjk(v, cc):
    return lambda f: -VK[v][0](f) - VK[v][1] * f + cc * f


rho, rhb, mu, mub, gam, gab = c['rho'], c['rhob'], c['mu'], c['mub'], c['gam'], c['gamb']
tau, tab, pi_, pib, bet, beb, alp, alb, P2 = c['tau'], c['taub'], c['pi'], c['pib'], c['bet'], c['betb'], c['alp'], c['alpb'], c['Psi2']
O0adj = adjk('K', -4 * gam + mu)(adjk('D', -4 * rho - rhb)(psi)) - adjk('db', pi_ - 4 * alp)(adjk('d', pib - alb - 3 * bet - 4 * tau)(psi)) - 3 * P2 * psi
O4adj = adjk('D', -rho)(adjk('K', 3 * gam - gab + 4 * mu + mub)(psi)) - adjk('d', -tau + 4 * bet)(adjk('db', -tab + beb + 3 * alp + 4 * pi_)(psi)) - 3 * P2 * psi
ok("B3 O_0^dag = T_{-2}/(2 rho^2)", rel(O0adj, Teuk(-2, psi) / (2 * Sig)), 1e-30)
ok("B3 O_4^dag = rho^-4 T_2 rho^4/(2 rho^2)", rel(O4adj, Teuk(2, rho**4 * psi) / rho**4 / (2 * Sig)), 1e-30)
Op0adj = adjk('K', mu - 2 * gam)(adjk('D', -2 * rho - rhb)(psi)) - adjk('db', pi_ - 2 * alp)(adjk('d', -bet - alb - 2 * tau + pib)(psi))
Op2adj = adjk('D', -rho)(adjk('K', gam - gab + 2 * mu + mub)(psi)) - adjk('d', 2 * bet - tau)(adjk('db', alp + beb + 2 * pi_ - tab)(psi))
ok("B3 O_phi0^dag = T_{-1}/(2 rho^2)", rel(Op0adj, Teuk(-1, psi) / (2 * Sig)), 1e-30)
ok("B3 O_phi2^dag = rho^-2 T_1 rho^2/(2 rho^2)", rel(Op2adj, Teuk(1, rho**2 * psi) / rho**2 / (2 * Sig)), 1e-30)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part C: Wald's theorem on local solutions", flush=True)
w0, mz0 = sp.Rational(7, 10), 2
r0, c0, s0 = sp.Rational(31, 10), sp.Rational(3, 5), sp.Rational(4, 5)          # base point: r = 31/10, cos(theta) = 3/5
tht0 = sp.acos(c0)


def local_solution(s, lam, Rdata, Sdata, N, w=w0, mz=mz0):
    """Exact Taylor coefficients at the base point, up to order N-1, of the solutions R(r), S(theta) of the radial and angular
    Teukolsky equations (e:teu:radial_op), (e:teu:angular_op) of spin weight s, frequency w, azimuthal number mz and separation
    constant lam (an arbitrary number: no regularity is required from a local solution), with the data (R, R') and (S, S')."""
    Kf = (r**2 + a**2) * w - a * mz
    Pi = (Kf**2 - 2 * I * s * (r - m) * Kf) / De + 4 * I * s * w * r - lam
    A_, B_ = [sp.Integer(1), sp.Integer(0)], [sp.Integer(0), sp.Integer(1)]      # R^(n) = A_n R + B_n R'
    for n in range(1, N):
        An, Bn = A_[-1], B_[-1]
        A_.append(sp.diff(An, r) - Bn * Pi / De)
        B_.append(An + sp.diff(Bn, r) - Bn * (s + 1) * Dep / De)
    Rn = [sp.simplify((A_[n] * Rdata[0] + B_[n] * Rdata[1]).subs(r, r0)) for n in range(N)]
    Aang = lam + 2 * a * mz * w - a**2 * w**2
    Qf = a**2 * w**2 * sp.cos(th)**2 - 2 * a * w * s * sp.cos(th) - (mz + s * sp.cos(th))**2 / sp.sin(th)**2 + s + Aang
    A_, B_ = [sp.Integer(1), sp.Integer(0)], [sp.Integer(0), sp.Integer(1)]
    for n in range(1, N):
        An, Bn = A_[-1], B_[-1]
        A_.append(sp.diff(An, th) - Bn * Qf)
        B_.append(An + sp.diff(Bn, th) - Bn * cot)
    Sn = [sp.simplify((A_[n] * Sdata[0] + B_[n] * Sdata[1]).subs({sp.cos(th): c0, sp.sin(th): s0})) for n in range(N)]
    Rpol = sum(Rn[n] * (r - r0)**n / sp.factorial(n) for n in range(N))
    Spol = sum(Sn[n] * (th - tht0)**n / sp.factorial(n) for n in range(N))
    return Rpol, Spol


mp.mp.dps = 60
BASE = (mp.mpf(0), mp.mpf(31) / 10, mp.acos(mp.mpf(3) / 5), mp.mpf(0))
AWAY = (mp.mpf(0), mp.mpf(31) / 10 + mp.mpf(3) / 10, mp.acos(mp.mpf(3) / 5) + mp.mpf(1) / 5, mp.mpf(0))


JJ = sp.Symbol('JJ')


def evaluator(exprs):
    """Numerical evaluation with mpmath at the working precision.  The imaginary unit is passed as an argument: printed as
    the Python constant 1j, it would turn the exact Gaussian rationals of the Taylor coefficients into double-precision numbers."""
    f = sp.lambdify((t, r, th, ph, JJ), [sp.sympify(e).xreplace({sp.I: JJ}) for e in exprs], modules='mpmath', cse=True)
    return lambda pt: [mp.mpc(v) for v in f(*pt, mp.mpc(0, 1))]


def maxabs(vals):
    return max(abs(v) for v in vals)


lam = sp.Rational(13, 7)
Rdat, Sdat = (sp.Rational(3, 2) + I / 3, sp.Rational(-2, 5) + I), (sp.Rational(4, 3), sp.Rational(-1, 2))
l_, k_, m_, mb_ = COV['l'], COV['k'], COV['m'], COV['mb']
IDX = [(A, B) for A in range(4) for B in range(A, 4)]


def wald_test(label, psi, Tpsi, coeffs, pair, gauge_vec):
    """h = c1 u u + c2 v v + c3 u_(a v_b); checks of the equation obeyed by psi, of delta Ric[h] and of the gauge conditions."""
    u, v = pair
    c1, c2, c3 = coeffs
    h = sp.Matrix(4, 4, lambda A, B: c1 * u[A] * u[B] + c2 * v[A] * v[B] + c3 * (u[A] * v[B] + u[B] * v[A]) / 2)
    ev = evaluator([Tpsi, psi] + [sp.diff(Tpsi, x) for x in (r, th)] + [sp.diff(Tpsi, *x) for x in ((r, r), (r, th), (th, th))])
    vb = ev(BASE)
    ok("%s: Teukolsky equation and its derivatives up to order 2 at the base point" % label, maxabs([vb[0]] + vb[2:]) / abs(vb[1]), 1e-40)
    hv = evaluator([h[A, B] for A, B in IDX])
    hsize = maxabs(hv(BASE))
    gau = [sum(h[A, B] * gauge_vec[B] for B in range(4)) for A in range(4)] + [sum(K.gi[A, B] * h[A, B] for A in range(4) for B in range(4) if K.gi[A, B] != 0)]
    gv = evaluator(gau)
    ok("%s: gauge conditions h_ab n^b = 0 and trace = 0 (base point and second point)" % label, max(maxabs(gv(BASE)), maxabs(gv(AWAY))) / hsize, 1e-40)
    tc = time.time()
    Xr, dRic = kn.curvature(K, h)
    rv = evaluator([dRic[A, B] for A, B in IDX])
    res = maxabs(rv(BASE))
    ok("%s: max |delta Ric_ab| / max |h_ab| at the base point" % label, res / hsize, 1e-35, "(max |h| = %s; %.0f s)" % (mp.nstr(hsize, 3), time.time() - tc))
    away = rv(AWAY)
    hs2 = maxabs(hv(AWAY))
    big("C3 %s: the same ratio away from the base point (Taylor polynomial not a solution)" % label, maxabs(away) / hs2, 1e-6)


# C1: ingoing radiation gauge
Rp, Sp = local_solution(-2, lam, Rdat, Sdat, 5)
psi = sp.exp(-I * w0 * t + I * mz0 * ph) * Rp * Sp
g_ll, g_mm, g_lm = S0dag(psi)
wald_test("C1 IRG", psi, Teuk(-2, psi), (g_ll, g_mm, g_lm), (l_, m_), KIN['l'])
print("  (%.0f s)" % (time.time() - T0), flush=True)
# C2: outgoing radiation gauge
Rp, Sp = local_solution(2, lam, Rdat, Sdat, 5)
psip = sp.exp(-I * w0 * t + I * mz0 * ph) * Rp * Sp
psi = ze**4 * psip
q_kk, q_mbmb, q_kmb = S4dag(psi)
wald_test("C2 ORG", psip, Teuk(2, psip), (q_kk, q_mbmb, q_kmb), (k_, mb_), KIN['k'])
print("  (%.0f s)" % (time.time() - T0), flush=True)


# C4: electromagnetic potentials
def maxwell(Acov):
    """nabla_mu F^{alpha mu} for F = dA, A given by its covariant components."""
    X = K.X
    F = sp.Matrix(4, 4, lambda A, B: sp.diff(Acov[B], X[A]) - sp.diff(Acov[A], X[B]))
    Fup = K.gi * F * K.gi
    return [sum(sp.diff(K.sqrtg * Fup[A, B], X[B]) for B in range(4)) / K.sqrtg for A in range(4)], Fup


def em_test(label, psi, Tpsi, Acov, gauge_vec):
    ev = evaluator([Tpsi, psi] + [sp.diff(Tpsi, x) for x in (r, th)])
    vb = ev(BASE)
    ok("%s: Teukolsky equation and its first derivatives at the base point" % label, maxabs([vb[0]] + vb[2:]) / abs(vb[1]), 1e-40)
    Mx, _ = maxwell(Acov)
    av = evaluator(list(Acov) + [sum(Acov[A] * gauge_vec[A] for A in range(4))])
    ab_ = av(BASE)
    asize = maxabs(ab_[:4])
    ok("%s: gauge condition A.n = 0" % label, max(abs(ab_[4]), abs(av(AWAY)[4])) / asize, 1e-40)
    mv = evaluator(Mx)
    ok("%s: max |nabla_mu F^{alpha mu}| / max |A_alpha| at the base point" % label, maxabs(mv(BASE)) / asize, 1e-35)
    big("%s: the same ratio away from the base point" % label, maxabs(mv(AWAY)) / maxabs(av(AWAY)[:4]), 1e-6)


Rp, Sp = local_solution(-1, lam, Rdat, Sdat, 4)
psi = sp.exp(-I * w0 * t + I * mz0 * ph) * Rp * Sp
A_l = half * opk(de, 2 * c['bet'] + c['tau'])(psi)
A_m = -half * opk(D, c['rho'])(psi)
em_test("C4 A = S_phi0^dag psi, T_{-1} psi = 0", psi, Teuk(-1, psi), [A_l * l_[A] + A_m * m_[A] for A in range(4)], KIN['l'])
Rp, Sp = local_solution(1, lam, Rdat, Sdat, 4)
psip = sp.exp(-I * w0 * t + I * mz0 * ph) * Rp * Sp
psi = ze**2 * psip
B_mb = half * opk(Dk, -2 * c['gam'] - c['mu'])(psi)
B_k = -half * opk(deb, -2 * c['alp'] - c['pi'])(psi)
em_test("C4 A = S_phi2^dag (zeta^2 psi'), T_1 psi' = 0", psip, Teuk(1, psip), [B_mb * mb_[A] + B_k * k_[A] for A in range(4)], KIN['k'])

# C5: A'.E A - A.E A' = nabla_mu (A'_alpha F^{alpha mu} - A_alpha F'^{alpha mu}) for two generic 1-forms
mp.mp.dps = 40
random.seed(11)
A1c, A2c = [rf() for _ in range(4)], [rf() for _ in range(4)]
M1, F1 = maxwell(A1c)
M2, F2 = maxwell(A2c)
lhs = sum(A2c[A] * M1[A] - A1c[A] * M2[A] for A in range(4))
cur = [sum(A2c[A] * F1[A, B] - A1c[A] * F2[A, B] for A in range(4)) for B in range(4)]
ok("C5 self-adjointness of the Maxwell operator (e:rec:self_adjoint_em)", rel(lhs, kn.div(K, cur)), 1e-30)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part D: flat spacetime (Example x:rec:Hertz_flat)", flush=True)
K0 = kn.setup(a=sp.Integer(0), m=sp.Integer(0))
t_, r_, th_, ph_ = K0.X
T00 = kn.kinnersley(K0)
c00 = T00['c']
C00 = kn.covectors(K0, T00)
D0, Dk0, de0, deb0 = [kn.vec(K0, T00[n]) for n in ('l', 'k', 'm', 'mb')]
assert c00['Psi2'] == 0 and sp.simplify(c00['rho'] + 1 / r_) == 0 and sp.simplify(c00['mu'] + 1 / (2 * r_)) == 0
assert sp.simplify(c00['bet'] - sp.cos(th_) / sp.sin(th_) / (2 * s2 * r_)) == 0 and sp.simplify(c00['alp'] + c00['bet']) == 0
assert all(c00[n] == 0 for n in ('tau', 'pi', 'eps')) and sp.simplify(c00['gam']) == 0
assert [sp.simplify(x) for x in C00['l']] == [-1, 1, 0, 0]
assert [sp.simplify(x - y) for x, y in zip(C00['m'], [0, 0, r_ / s2, I * r_ * sp.sin(th_) / s2])] == [0, 0, 0, 0]
NCHECK[0] += 1
print("  [ok] flat limit of the Kinnersley tetrad, of its 1-forms and of its spin coefficients (exact)")


def Ophi0dag_flat(f):       # (e:rec:O_phi0_dagger) with the flat coefficients
    g1 = D0(f) + c00['rho'] * f
    g2 = de0(f) + 2 * c00['bet'] * f
    return Dk0(g1) + c00['mub'] * g1 - (deb0(g2) + (c00['alp'] + c00['betb']) * g2)


def maxwell0(Acov):
    X = K0.X
    F = sp.Matrix(4, 4, lambda A, B: sp.diff(Acov[B], X[A]) - sp.diff(Acov[A], X[B]))
    Fup = K0.gi * F * K0.gi
    return [sp.simplify(sum(sp.diff(K0.sqrtg * Fup[A, B], X[B]) for B in range(4)) / K0.sqrtg) for A in range(4)], F


z_ = r_ * sp.cos(th_)
for nm, psi0, closed in (
        ("psi = r^2 sin(theta)", r_**2 * sp.sin(th_),
         [-z_ / s2, sp.diff(r_ * z_, r_) / (2 * s2), sp.diff(r_ * z_, th_) / (2 * s2), -I * r_**2 * sp.sin(th_)**2 / (2 * s2)]),
        ("psi = sin(theta)/r", sp.sin(th_) / r_,
         [-sp.cos(th_) / (s2 * r_**2), -sp.diff(sp.cos(th_) / r_, r_) / s2, -sp.diff(sp.cos(th_) / r_, th_) / s2, I * sp.sin(th_)**2 / (s2 * r_)])):
    assert sp.simplify(Ophi0dag_flat(psi0)) == 0
    Al = half * (de0(psi0) + 2 * c00['bet'] * psi0)
    Am = -half * (D0(psi0) + c00['rho'] * psi0)
    Acov = [sp.simplify(Al * C00['l'][A] + Am * C00['m'][A]) for A in range(4)]
    assert [sp.simplify(x - y) for x, y in zip(Acov, closed)] == [0, 0, 0, 0]
    Mx, F = maxwell0(Acov)
    assert Mx == [0, 0, 0, 0]
    NCHECK[0] += 1
    print("  [ok] %s: O_phi0^dag psi = 0, closed form of A, Maxwell equations (exact)" % nm)
    if nm.startswith("psi = r^2"):
        # fields: E_i = F_{i t}; uniform electric field -e_z/sqrt2 has E_r = -cos/sqrt2, E_theta (covariant) = r sin/sqrt2
        assert sp.simplify(F[1, 0] + sp.cos(th_) / s2) == 0 and sp.simplify(F[2, 0] - r_ * sp.sin(th_) / s2) == 0
        # magnetic part: A_phi = (B/2) r^2 sin^2  with B = -i/sqrt2
        assert sp.simplify(Acov[3] - (-I / s2) / 2 * r_**2 * sp.sin(th_)**2) == 0
        NCHECK[0] += 1
        print("  [ok] uniform fields: E = -e_z/sqrt(2), B = -i e_z/sqrt(2) (exact)")
psic = r_**2 * (sp.cos(th_) * sp.cos(ph_) + I * sp.sin(ph_))
assert sp.simplify(Ophi0dag_flat(psic)) == 0 and sp.simplify(Ophi0dag_flat(r_**2 * sp.cos(th_) * sp.cos(ph_))) != 0
Acov = [sp.simplify(half * (de0(psic) + 2 * c00['bet'] * psic) * C00['l'][A] - half * (D0(psic) + c00['rho'] * psic) * C00['m'][A]) for A in range(4)]
Mx, F = maxwell0(Acov)
x_ = r_ * sp.sin(th_) * sp.cos(ph_)
y_ = r_ * sp.sin(th_) * sp.sin(ph_)
assert Mx == [0, 0, 0, 0] and all(sp.simplify(F[i, 0] - sp.diff(x_, K0.X[i]) / s2) == 0 for i in (1, 2, 3))      # E = e_x/sqrt2
Bpot = [(I / s2) * (y_ * sp.diff(z_, v) - z_ * sp.diff(y_, v)) / 2 for v in (r_, th_, ph_)]                        # (B/2)(y dz - z dy), B = i/sqrt2
assert all(sp.simplify(F[i, j] - (sp.diff(Bpot[j - 1], K0.X[i]) - sp.diff(Bpot[i - 1], K0.X[j]))) == 0 for i, j in ((1, 2), (1, 3), (2, 3)))
NCHECK[0] += 1
print("  [ok] psi = r^2 (cos(theta) cos(phi) + i sin(phi)): solution, E = e_x/sqrt(2), B = i e_x/sqrt(2); its real part is not a solution (exact)")
big("D negative control: psi = r^3 sin(theta) is not a Hertz potential", abs(complex(sp.N(Ophi0dag_flat(r_**3 * sp.sin(th_)).subs({r_: 2, th_: 1})))), 1e-3)
print("  (%.0f s)" % (time.time() - T0), flush=True)

# ==================================================================================================================
print("Part E: the amplitudes as overlaps (Property p:rec:reciprocity)", flush=True)
mp.mp.dps = 60
# E1: R, S local solutions for s = -2 (w, m, lam)  ->  Delta^-2 R S e^{+i w t - i m phi} solves T_2
Rp, Sp = local_solution(-2, lam, Rdat, Sdat, 4)
psip = sp.exp(I * w0 * t - I * mz0 * ph) * Rp * Sp / De**2
ev = evaluator([Teuk(2, psip), psip])
vb = ev(BASE)
ok("E1 T_2 [Delta^-2 R S e^{i w t - i m phi}] = 0 at the base point", abs(vb[0]) / abs(vb[1]), 1e-40)
big("E1 negative control: T_{-2} of the same function", abs(evaluator([Teuk(-2, psip)])(BASE)[0]) / abs(vb[1]), 1e-3)
Rp1, Sp1 = local_solution(-1, lam, Rdat, Sdat, 4)
psip1 = sp.exp(I * w0 * t - I * mz0 * ph) * Rp1 * Sp1 / De
vb = evaluator([Teuk(1, psip1), psip1])(BASE)
ok("E1 T_1 [Delta^-1 R S e^{i w t - i m phi}] = 0 at the base point (s = -1)", abs(vb[0]) / abs(vb[1]), 1e-40)

# E2: generic R(r), S(theta) (the identity is algebraic); mode operators (e:rec:DL_modes)
mp.mp.dps = 40
Rg = (1 + I / 3) * r**2 * sp.exp(-r / 5) + (2 - I) / r
Sg = sp.cos(th + sp.Rational(2, 5)) + I * sp.sin(2 * th) / 3
Kf = (r**2 + a**2) * w0 - a * mz0
Qf = a * w0 * sp.sin(th) - mz0 / sp.sin(th)


def Dpm(n, f):          # D_n^+ on amplitudes
    return sp.diff(f, r) - I * Kf * f / De + n * Dep * f / De


def Lpm(n, f):          # L_n^+ on amplitudes
    return sp.diff(f, th) + Qf * f + n * cot * f


fs = Rg * Sg / (ze**3 * De**2)
Eminus = sp.exp(I * w0 * t - I * mz0 * ph)
psis = Eminus * ze**4 * Rg * Sg / De**2
q_kk, q_mbmb, q_kmb = S4dag(psis)
Y_kk = ze**2 * zb * Lpm(1, ze**4 * Lpm(2, fs))
Y_kmb = ze**2 * zb**2 / s2 * (Lpm(2, ze**4 / zb**2 * Dpm(1, De * fs)) + Dpm(1, ze**4 / zb**2 * Lpm(2, De * fs)))
Y_mbmb = ze**2 / (2 * zb) * Dpm(0, ze**4 * Dpm(0, De**2 * fs))
e = max(rel(-16 * sp.pi * Sig * q_kk, 4 * sp.pi * Eminus * Y_kk), rel(-16 * sp.pi * Sig * q_kmb, 4 * sp.pi * Eminus * Y_kmb),
        rel(-16 * sp.pi * Sig * q_mbmb, 4 * sp.pi * Eminus * Y_mbmb))
ok("E2 -16 pi rho^2 (S_4^dag psi^sharp) = 4 pi {braces of (e:rec:Z_integral)}: kk, k mbar, mbar mbar", e, 1e-30)
big("E2 negative control: factor -8 pi in place of -16 pi", rel(-8 * sp.pi * Sig * q_kk, 4 * sp.pi * Eminus * Y_kk), 1e-3)
# the contraction T^{ab} h_ab = q_kk T_kk + q_mbmb T_mbmb + q_kmb T_kmb for an arbitrary symmetric T
random.seed(3)
Tup = sp.Matrix(4, 4, lambda A, B: 0)
comp = {}
for A in range(4):
    for B in range(A, 4):
        comp[(A, B)] = rf()
Tup = sp.Matrix(4, 4, lambda A, B: comp[(min(A, B), max(A, B))])
hs = sp.Matrix(4, 4, lambda A, B: q_kk * k_[A] * k_[B] + q_mbmb * mb_[A] * mb_[B] + q_kmb * (k_[A] * mb_[B] + k_[B] * mb_[A]) / 2)
Tlow = K.g * Tup * K.g
T_kk = sum(Tlow[A, B] * KIN['k'][A] * KIN['k'][B] for A in range(4) for B in range(4))
T_kmb = sum(Tlow[A, B] * KIN['k'][A] * KIN['mb'][B] for A in range(4) for B in range(4))
T_mbmb = sum(Tlow[A, B] * KIN['mb'][A] * KIN['mb'][B] for A in range(4) for B in range(4))
ok("E2 T^{ab} h_ab = h_ll T_kk + h_mm T_mbmb - 2 h_lm T_kmb", rel(sum(Tup[A, B] * hs[A, B] for A in range(4) for B in range(4)), q_kk * T_kk + q_mbmb * T_mbmb + q_kmb * T_kmb), 1e-30)
# E3: s = -1.  psi^sharp = e^{i w t - i m phi} zeta^2 R S / Delta;  A^sharp = B_mb mbar + B_k k;  j.A = B_mb j_mb + B_k j_k
f1s = Rg * Sg / (ze * De)
psi1 = Eminus * ze**2 * Rg * Sg / De
B_mb = half * opk(Dk, -2 * c['gam'] - c['mu'])(psi1)
B_k = -half * opk(deb, -2 * c['alp'] - c['pi'])(psi1)
e = max(rel(-2 * Sig * B_mb, Eminus * ze**3 / 2 * Dpm(0, De * f1s)), rel(-2 * Sig * B_k, Eminus * ze**3 * zb / s2 * Lpm(1, f1s)))
ok("E3 first line of (e:rec:Z_integral_em) = -2 mu_0 rho^2 j.A^sharp: coefficients of j_mbar and j_k", e, 1e-30)

# E4: h^sharp = (1/4) iota^* h_0, h_0 = S_0^dagger [e^{-i w t + i m phi} R S] (generic R, S: the identity is algebraic)
psi0 = sp.exp(-I * w0 * t + I * mz0 * ph) * Rg * Sg
g_ll, g_mm, g_lm = S0dag(psi0)
h0 = sp.Matrix(4, 4, lambda A, B: g_ll * l_[A] * l_[B] + g_mm * m_[A] * m_[B] + g_lm * (l_[A] * m_[B] + l_[B] * m_[A]) / 2)
sgn = (-1, 1, 1, -1)
refl = {t: -t, ph: -ph}
e = max(rel(hs[A, B], sgn[A] * sgn[B] * h0[A, B].subs(refl, simultaneous=True) / 4) for A, B in IDX)
ok("E4 h^sharp = (1/4) iota^* (S_0^dag psi_sharp), ten components  (e:rec:reflection)", e, 1e-30)
big("E4 negative control: without the reflection of the components (sign of h_tr)", rel(hs[0, 1], h0[0, 1].subs(refl, simultaneous=True) / 4), 1e-3)

print("\nALL CHECKS PASSED (%d checks, %.0f s)" % (NCHECK[0], time.time() - T0))
