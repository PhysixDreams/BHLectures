#!/usr/bin/env python3
"""
Chapter 1 (npf) -- complements to npf_abstract.py:
 6. covariant derivatives of the tetrad vectors in terms of spin coefficients;
 7. the algebraic step of the proof of the Goldberg-Sachs theorem;
 8. the prime symmetry (l <-> k, m <-> mbar);
 9. Sachs equations versus the null Raychaudhuri equation of Vol. 1.
"""
import sympy as sp
import npf_abstract as ab
from npf_abstract import (S, Sb, G, Gup, psi, dsym, hand_ricci, hand_bianchi, Phi, Lam, E, pairs, Weyl)

k_, s_, r_, t_, e_, b_, a_, g_, p_, l_, m_, n_ = (S[n] for n in ['kap', 'sig', 'rho', 'tau', 'eps', 'bet', 'alp', 'gam', 'pi', 'lam', 'mu', 'nu'])
kb, sb, rb, tb, eb, bb, ab_, gb, pb, lb, mb, nb = (Sb[n] for n in ['kap', 'sig', 'rho', 'tau', 'eps', 'bet', 'alp', 'gam', 'pi', 'lam', 'mu', 'nu'])

# 6. nabla_{e_c} e_b = Gam^a_{bc} e_a
vec = ['l', 'k', 'm', 'mbar']
dname = ['D', 'Delta', 'delta', 'deltabar']
hand_nabla = {  # (c, b): coefficients on (l, k, m, mbar)
    (0, 0): [e_ + eb, 0, -kb, -k_],
    (0, 1): [0, -(e_ + eb), p_, pb],
    (0, 2): [pb, -k_, e_ - eb, 0],
    (1, 0): [g_ + gb, 0, -tb, -t_],
    (1, 1): [0, -(g_ + gb), n_, nb],
    (1, 2): [nb, -t_, g_ - gb, 0],
    (2, 0): [ab_ + b_, 0, -rb, -s_],
    (2, 1): [0, -(ab_ + b_), m_, lb],
    (2, 2): [lb, -s_, b_ - ab_, 0],
    (3, 0): [a_ + bb, 0, -sb, -r_],
    (3, 1): [0, -(a_ + bb), l_, mb],
    (3, 2): [mb, -r_, a_ - bb, 0],
}
for (c, b), h in hand_nabla.items():
    d = [sp.expand(Gup(a, b, c)) for a in range(4)]
    assert all(sp.expand(x - y) == 0 for x, y in zip(d, h)), ((c, b), d)
print("6. table of the covariant derivatives of l, k, m along the tetrad: OK")

# 7. Goldberg-Sachs: with kap = sig = eps = 0, Psi0 = 0, vacuum,
#    D Psi1 = 4 rho Psi1, delta Psi1 = (4 tau + 2 bet) Psi1  and the commutator [delta, D]
#    applied to ln Psi1 give 10 Psi1 = 0
D = lambda x: dsym[0][x]; Dk = lambda x: dsym[1][x]; dl = lambda x: dsym[2][x]; dlb = lambda x: dsym[3][x]
zero = {k_: 0, kb: 0, s_: 0, sb: 0, e_: 0, eb: 0, psi[0]: 0, Lam: 0}
for s in list(Phi.values()):
    zero[s] = 0
for c in range(4):
    for s in (k_, kb, s_, sb, e_, eb, psi[0]):
        zero[dsym[c][s]] = 0
p1 = psi[1]
# Bianchi (1) and (5) reduce to
assert sp.expand(hand_bianchi[1].xreplace(zero) - (D(p1) - 4 * r_ * p1)) == 0
assert sp.expand(hand_bianchi[5].xreplace(zero) - (-dl(p1) + (4 * t_ + 2 * b_) * p1)) == 0
# Ricci identities (c), (e), (k) reduce to
Dtau = sp.solve(hand_ricci['c'].xreplace(zero), D(t_))[0]
Dbet = sp.solve(hand_ricci['e'].xreplace(zero), D(b_))[0]
drho = sp.solve(hand_ricci['k'].xreplace(zero), dl(r_))[0]
assert sp.expand(Dtau - (r_ * (t_ + pb) + p1)) == 0
assert sp.expand(Dbet - (b_ * rb + p1)) == 0
assert sp.expand(drho - (r_ * (ab_ + b_) + t_ * (r_ - rb) - p1)) == 0
# (delta D - D delta) phi with D phi = 4 rho, delta phi = 4 tau + 2 bet
lhs = 4 * drho - 4 * Dtau - 2 * Dbet
rhs = (ab_ + b_ - pb) * 4 * r_ - rb * (4 * t_ + 2 * b_)      # commutator with kap = sig = eps = 0
assert sp.expand(lhs - rhs + 10 * p1) == 0
print("7. Goldberg-Sachs: commutator identity reduces to 10 Psi1 = 0: OK")

# 8. prime symmetry: exchange 0 <-> 1 and 2 <-> 3 in the connection coefficients
sw = {0: 1, 1: 0, 2: 3, 3: 2}
def Gs(a, b, c):
    return G[(sw[a], sw[b], sw[c])]
half = sp.Rational(1, 2)
prime = {
    'kap': -Gs(2, 0, 0), 'tau': -Gs(2, 0, 1), 'sig': -Gs(2, 0, 2), 'rho': -Gs(2, 0, 3),
    'pi': Gs(3, 1, 0), 'nu': Gs(3, 1, 1), 'mu': Gs(3, 1, 2), 'lam': Gs(3, 1, 3),
    'eps': -half * (Gs(1, 0, 0) - Gs(3, 2, 0)), 'gam': -half * (Gs(1, 0, 1) - Gs(3, 2, 1)),
    'bet': -half * (Gs(1, 0, 2) - Gs(3, 2, 2)), 'alp': -half * (Gs(1, 0, 3) - Gs(3, 2, 3)),
}
expected = {'kap': -n_, 'sig': -l_, 'rho': -m_, 'tau': -p_, 'eps': -g_, 'bet': -a_,
            'nu': -k_, 'lam': -s_, 'mu': -r_, 'pi': -t_, 'gam': -e_, 'alp': -b_}
for n, v in expected.items():
    assert sp.expand(prime[n] - v) == 0, n
wp = [Weyl(1, 3, 1, 3), Weyl(1, 0, 1, 3), Weyl(1, 3, 2, 0), Weyl(1, 0, 2, 0), Weyl(0, 2, 0, 2)]
assert all(sp.expand(x - y) == 0 for x, y in zip(wp, [psi[4], psi[3], psi[2], psi[1], psi[0]]))
print("8. prime symmetry: kap<->-nu, sig<->-lam, rho<->-mu, tau<->-pi, eps<->-gam, bet<->-alp, Psi_n<->Psi_{4-n}: OK")

# 9. Sachs equation (a) with kap = 0, rho real = -theta/2  vs  Raychaudhuri (Vol. 1, Eq. (3.x)):
#    D theta = kappa theta - theta^2/2 - sigma_ab sigma^ab - R(l,l), kappa = eps+epsb, sigma_ab sigma^ab = 2 sig sigb,
#    R(l,l) = 2 Phi00
th, kappa = sp.symbols('theta kappa')
Drho = sp.solve(hand_ricci['a'].xreplace({k_: 0, kb: 0, dsym[3][k_]: 0}), D(r_))[0]
Dtheta = -2 * Drho.xreplace({r_: -th / 2, eb: kappa - e_})
assert sp.expand(Dtheta - (kappa * th - th**2 / 2 - 2 * s_ * sb - 2 * Phi[(0, 0)])) == 0
print("9. Sachs equation for rho reproduces the null Raychaudhuri equation of Vol. 1: OK")
print("ALL CHECKS PASSED")
