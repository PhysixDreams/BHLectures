#!/usr/bin/env python3
"""
Chapter 1 (npf) -- generates the LaTeX source of the Newman-Penrose equations from the
very expressions that are checked against the abstract derivation (npf_abstract.py),
so that the printed equations are exactly the verified ones.
Output: ../Notes2/gen/npf_ricci.tex, npf_bianchi.tex
"""
import re, os
import sympy as sp
import npf_abstract as ab

ns = {}
for n in ab.names:
    ns[n] = ab.S[n]; ns[n + 'b'] = ab.Sb[n]
for i in range(5):
    ns['Psi%d' % i] = ab.psi[i]
for (i, j), s in ab.Phi.items():
    ns['Phi%d%d' % (i, j)] = s
ns['Lam'] = ab.Lam
ops = {'D': 0, 'Dk': 1, 'dl': 2, 'dlb': 3}
optex = {'D': r'D', 'Dk': r'\Dk', 'dl': r'\delta', 'dlb': r'\bar\delta'}
tex = {'kap': r'\spk', 'sig': r'\sigma', 'rho': r'\spr', 'tau': r'\tau', 'eps': r'\varepsilon',
       'bet': r'\beta', 'alp': r'\alpha', 'gam': r'\gamma', 'pi': r'\pi', 'lam': r'\lambda',
       'mu': r'\mu', 'nu': r'\nu'}


def totex(s):
    s = s.replace('2*Lam', r'\frac{R}{12}').replace('Lam', r'\frac{R}{24}')
    s = re.sub(r'Psi(\d)', r'\\Psi_\1', s)
    s = re.sub(r'Phi(\d)(\d)', r'\\Phi_{\1\2}', s)

    def rep(mo):
        w = mo.group(0)
        if w in tex:
            return tex[w] + ' '
        if w.endswith('b') and w[:-1] in tex:
            return r'\bar{' + tex[w[:-1]] + '} '
        return w
    s = re.sub(r'[A-Za-z]+', lambda mo: rep(mo) if (mo.group(0) in tex or mo.group(0)[:-1] in tex) else mo.group(0), s)
    s = s.replace('**2', '^2').replace('**', '^').replace('*', r'\,')
    s = re.sub(r'(\d)\\,', r'\1', s)
    s = re.sub(r' +', ' ', s).replace(' )', ')').replace(' ^', '^').replace(r' \,', r'\,')
    return s.strip()


def lhs_expr(l):
    (o1, v1, o2, v2) = l
    return ab.dsym[ops[o1]][ns[v1]] - ab.dsym[ops[o2]][ns[v2]]


def lhs_tex(l):
    (o1, v1, o2, v2) = l
    return '%s %s - %s %s' % (optex[o1], totex(v1), optex[o2], totex(v2))


ricci = [
 ('a', ('D', 'rho', 'dlb', 'kap'), "rho**2 + sig*sigb + rho*(eps + epsb) - kapb*tau - kap*(3*alp + betb - pi) + Phi00"),
 ('b', ('D', 'sig', 'dl', 'kap'), "sig*(rho + rhob + 3*eps - epsb) - kap*(tau - pib + alpb + 3*bet) + Psi0"),
 ('c', ('D', 'tau', 'Dk', 'kap'), "rho*(tau + pib) + sig*(taub + pi) + tau*(eps - epsb) - kap*(3*gam + gamb) + Psi1 + Phi01"),
 ('d', ('D', 'alp', 'dlb', 'eps'), "alp*(rho + epsb - 2*eps) + bet*sigb - betb*eps - kap*lam - kapb*gam + pi*(eps + rho) + Phi10"),
 ('e', ('D', 'bet', 'dl', 'eps'), "sig*(alp + pi) + bet*(rhob - epsb) - kap*(mu + gam) - eps*(alpb - pib) + Psi1"),
 ('f', ('D', 'gam', 'Dk', 'eps'), "alp*(tau + pib) + bet*(taub + pi) - gam*(eps + epsb) - eps*(gam + gamb) | + tau*pi - nu*kap + Psi2 + Phi11 - Lam"),
 ('g', ('D', 'lam', 'dlb', 'pi'), "rho*lam + sigb*mu + pi*(pi + alp - betb) - nu*kapb - lam*(3*eps - epsb) + Phi20"),
 ('h', ('D', 'mu', 'dl', 'pi'), "rhob*mu + sig*lam + pi*(pib - alpb + bet) - mu*(eps + epsb) - nu*kap + Psi2 + 2*Lam"),
 ('i', ('D', 'nu', 'Dk', 'pi'), "mu*(pi + taub) + lam*(pib + tau) + pi*(gam - gamb) - nu*(3*eps + epsb) + Psi3 + Phi21"),
 ('j', ('Dk', 'lam', 'dlb', 'nu'), "-lam*(mu + mub + 3*gam - gamb) + nu*(3*alp + betb + pi - taub) - Psi4"),
 ('k', ('dl', 'rho', 'dlb', 'sig'), "rho*(alpb + bet) - sig*(3*alp - betb) + tau*(rho - rhob) + kap*(mu - mub) - Psi1 + Phi01"),
 ('l', ('dl', 'alp', 'dlb', 'bet'), "mu*rho - lam*sig + alp*alpb + bet*betb - 2*alp*bet + gam*(rho - rhob) + eps*(mu - mub) | - Psi2 + Phi11 + Lam"),
 ('m', ('dl', 'lam', 'dlb', 'mu'), "nu*(rho - rhob) + pi*(mu - mub) + mu*(alp + betb) + lam*(alpb - 3*bet) - Psi3 + Phi21"),
 ('n', ('dl', 'nu', 'Dk', 'mu'), "mu**2 + lam*lamb + mu*(gam + gamb) - nub*pi + nu*(tau - 3*bet - alpb) + Phi22"),
 ('o', ('dl', 'gam', 'Dk', 'bet'), "gam*(tau - alpb - bet) + mu*tau - sig*nu - eps*nub - bet*(gam - gamb - mu) + alp*lamb + Phi12"),
 ('p', ('dl', 'tau', 'Dk', 'sig'), "mu*sig + lamb*rho + tau*(tau + bet - alpb) - sig*(3*gam - gamb) - kap*nub + Phi02"),
 ('q', ('Dk', 'rho', 'dlb', 'tau'), "-rho*mub - sig*lam + tau*(betb - alp - taub) + rho*(gam + gamb) + nu*kap - Psi2 - 2*Lam"),
 ('r', ('Dk', 'alp', 'dlb', 'gam'), "nu*(rho + eps) - lam*(tau + bet) + alp*(gamb - mub) + gam*(betb - taub) - Psi3"),
]
bianchi = [
 (1, ('D', 'Psi1', 'dlb', 'Psi0'), "-3*kap*Psi2 + (2*eps + 4*rho)*Psi1 - (4*alp - pi)*Psi0"),
 (2, ('D', 'Psi2', 'dlb', 'Psi1'), "-2*kap*Psi3 + 3*rho*Psi2 - (2*alp - 2*pi)*Psi1 - lam*Psi0"),
 (3, ('D', 'Psi3', 'dlb', 'Psi2'), "-kap*Psi4 - (2*eps - 2*rho)*Psi3 + 3*pi*Psi2 - 2*lam*Psi1"),
 (4, ('D', 'Psi4', 'dlb', 'Psi3'), "-(4*eps - rho)*Psi4 + (4*pi + 2*alp)*Psi3 - 3*lam*Psi2"),
 (5, ('Dk', 'Psi0', 'dl', 'Psi1'), "(4*gam - mu)*Psi0 - (4*tau + 2*bet)*Psi1 + 3*sig*Psi2"),
 (6, ('Dk', 'Psi1', 'dl', 'Psi2'), "nu*Psi0 + (2*gam - 2*mu)*Psi1 - 3*tau*Psi2 + 2*sig*Psi3"),
 (7, ('Dk', 'Psi2', 'dl', 'Psi3'), "2*nu*Psi1 - 3*mu*Psi2 + (2*bet - 2*tau)*Psi3 + sig*Psi4"),
 (8, ('Dk', 'Psi3', 'dl', 'Psi4'), "3*nu*Psi2 - (2*gam + 4*mu)*Psi3 + (4*bet - tau)*Psi4"),
]
os.makedirs('../Notes2/gen', exist_ok=True)
out = []
for name, l, r in ricci:
    expr = lhs_expr(l) - eval(r.replace('|', ''), {}, ns)
    assert sp.expand(expr - ab.hand_ricci[name]) == 0, name
    rt = ' \\nonumber \\\\\n  & \\quad '.join(totex(p) for p in r.split('|'))
    out.append('  %s & = %s \\label{e:npf:NP_%s}' % (lhs_tex(l), rt, name))
open('../Notes2/gen/npf_ricci.tex', 'w').write(' \\\\\n'.join(out) + '\n')
out = []
for name, l, r in bianchi:
    expr = lhs_expr(l) - eval(r, {}, ns)
    assert sp.expand(expr - ab.hand_bianchi[name]) == 0, name
    out.append('  %s & = %s \\label{e:npf:Bianchi_%d}' % (lhs_tex(l), totex(r), name))
open('../Notes2/gen/npf_bianchi.tex', 'w').write(' \\\\\n'.join(out) + '\n')
print("LaTeX of the 18 Ricci identities and 8 Bianchi identities generated and verified")
