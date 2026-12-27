#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec): Kerr metric in Boyer-Lindquist coordinates, null tetrads with their spin coefficients and
perturbations of the curvature, as SymPy expressions (module used by rec_check3.py; the same constructions are written
out in rec_check1.py).

  setup(a, m)        -> namespace with the coordinates, the metric g, its inverse gi, sqrt(-det g) and the Christoffel symbols
  kinnersley(K)      -> Kinnersley tetrad (vectors, Boyer-Lindquist components) and its spin coefficients (Chap. 1)
  rotate(K, T, A, chi) -> tetrad l' = A l, k' = k/A, m' = e^{i chi} m with the transformation laws of the spin coefficients
  covectors(K, T)    -> the 1-forms l_a, k_a, m_a, mbar_a
  div(K, v)          -> divergence of a vector field
  curvature(K, h)    -> g_{ae} delta R^e_{bcd} and delta R_{bd} for a metric perturbation h (4x4 matrix of expressions)
"""
import itertools
from types import SimpleNamespace
import sympy as sp

I = sp.I


def setup(a=sp.Rational(3, 5), m=sp.Integer(1)):
    K = SimpleNamespace()
    K.t, K.r, K.th, K.ph = sp.symbols('t r theta phi', real=True)
    K.X = (K.t, K.r, K.th, K.ph)
    K.a, K.m = a, m
    r, th = K.r, K.th
    sn, cs = sp.sin(th), sp.cos(th)
    K.Sig = r**2 + a**2 * cs**2
    K.Dl = r**2 - 2 * m * r + a**2
    K.zet, K.zetb = r - I * a * cs, r + I * a * cs
    g = sp.zeros(4, 4)
    g[0, 0] = -(1 - 2 * m * r / K.Sig)
    g[0, 3] = g[3, 0] = -2 * m * a * r * sn**2 / K.Sig
    g[1, 1] = K.Sig / K.Dl
    g[2, 2] = K.Sig
    g[3, 3] = (r**2 + a**2 + 2 * m * a**2 * r * sn**2 / K.Sig) * sn**2
    gi = sp.zeros(4, 4)
    det2 = sp.simplify(g[0, 0] * g[3, 3] - g[0, 3]**2)
    gi[0, 0], gi[3, 3] = sp.simplify(g[3, 3] / det2), sp.simplify(g[0, 0] / det2)
    gi[0, 3] = gi[3, 0] = sp.simplify(-g[0, 3] / det2)
    gi[1, 1], gi[2, 2] = 1 / g[1, 1], 1 / g[2, 2]
    K.g, K.gi = g, gi
    K.sqrtg = K.Sig * sn
    assert sp.simplify(-det2 * g[1, 1] * g[2, 2] - K.sqrtg**2) == 0
    X = K.X
    K.Gam = [[[sp.simplify(sum(gi[A, D] * (sp.diff(g[D, C], X[B]) + sp.diff(g[D, B], X[C]) - sp.diff(g[B, C], X[D])) for D in range(4)) / 2)
               for C in range(4)] for B in range(4)] for A in range(4)]
    return K


def vec(K, v):
    """The vector field v as a derivation."""
    return lambda F: sum(v[A] * sp.diff(F, K.X[A]) for A in range(4) if v[A] != 0)


def div(K, v):
    return sum(sp.diff(K.sqrtg * v[A], K.X[A]) for A in range(4)) / K.sqrtg


def kinnersley(K):
    r, a, m, Dl, Sig, zet, zetb = K.r, K.a, K.m, K.Dl, K.Sig, K.zet, K.zetb
    sn, cs = sp.sin(K.th), sp.cos(K.th)
    T = {}
    T['l'] = [(r**2 + a**2) / Dl, 1, 0, a / Dl]
    T['k'] = [(r**2 + a**2) / (2 * Sig), -Dl / (2 * Sig), 0, a / (2 * Sig)]
    T['m'] = [I * a * sn / (sp.sqrt(2) * zetb), 0, 1 / (sp.sqrt(2) * zetb), I / sn / (sp.sqrt(2) * zetb)]
    T['mb'] = [-I * a * sn / (sp.sqrt(2) * zet), 0, 1 / (sp.sqrt(2) * zet), -I / sn / (sp.sqrt(2) * zet)]
    c = {}
    c['rho'], c['rhob'] = -1 / zet, -1 / zetb
    c['mu'] = Dl / 2 * c['rho']**2 * c['rhob']
    c['mub'] = Dl / 2 * c['rhob']**2 * c['rho']
    c['gam'] = c['mu'] + (r - m) / 2 * c['rho'] * c['rhob']
    c['gamb'] = c['mub'] + (r - m) / 2 * c['rho'] * c['rhob']
    c['tau'] = -I * a * sn / sp.sqrt(2) * c['rho'] * c['rhob']
    c['taub'] = I * a * sn / sp.sqrt(2) * c['rho'] * c['rhob']
    c['pi'] = I * a * sn / sp.sqrt(2) * c['rho']**2
    c['pib'] = -I * a * sn / sp.sqrt(2) * c['rhob']**2
    c['bet'] = -cs / sn / (2 * sp.sqrt(2)) * c['rhob']
    c['betb'] = -cs / sn / (2 * sp.sqrt(2)) * c['rho']
    c['alp'] = c['pi'] - c['betb']
    c['alpb'] = c['pib'] - c['bet']
    c['eps'] = c['epsb'] = sp.Integer(0)
    c['Psi2'] = m * c['rho']**3
    T['c'] = c
    return T


def rotate(K, T, Ab, chi):
    D0, K0, d0, db0 = vec(K, T['l']), vec(K, T['k']), vec(K, T['m']), vec(K, T['mb'])
    ex, exb = sp.exp(I * chi), sp.exp(-I * chi)
    lnA = sp.log(Ab)
    c, n = T['c'], {}
    n['rho'], n['rhob'] = Ab * c['rho'], Ab * c['rhob']
    n['mu'], n['mub'] = c['mu'] / Ab, c['mub'] / Ab
    n['tau'], n['taub'] = ex * c['tau'], exb * c['taub']
    n['pi'], n['pib'] = exb * c['pi'], ex * c['pib']
    n['eps'] = Ab * (c['eps'] + D0(lnA) / 2 + I * D0(chi) / 2)
    n['epsb'] = Ab * (c['epsb'] + D0(lnA) / 2 - I * D0(chi) / 2)
    n['gam'] = (c['gam'] + K0(lnA) / 2 + I * K0(chi) / 2) / Ab
    n['gamb'] = (c['gamb'] + K0(lnA) / 2 - I * K0(chi) / 2) / Ab
    n['bet'] = ex * (c['bet'] + d0(lnA) / 2 + I * d0(chi) / 2)
    n['betb'] = exb * (c['betb'] + db0(lnA) / 2 - I * db0(chi) / 2)
    n['alp'] = exb * (c['alp'] + db0(lnA) / 2 + I * db0(chi) / 2)
    n['alpb'] = ex * (c['alpb'] + d0(lnA) / 2 - I * d0(chi) / 2)
    n['Psi2'] = c['Psi2']
    return {'l': [Ab * x for x in T['l']], 'k': [x / Ab for x in T['k']], 'm': [ex * x for x in T['m']], 'mb': [exb * x for x in T['mb']], 'c': n}


def covectors(K, T):
    return {nm: [sum(K.g[A, B] * T[nm][B] for B in range(4)) for A in range(4)] for nm in ('l', 'k', 'm', 'mb')}


def curvature(K, hh):
    """g_{ae} delta R^e_{bcd} = nabla_c deltaGamma_{abd} - nabla_d deltaGamma_{abc} (dictionary) and delta R_{bd} (matrix)."""
    X, Gam, gi = K.X, K.Gam, K.gi
    dG = [[[(sp.diff(hh[A, B], X[C]) + sp.diff(hh[A, C], X[B]) - sp.diff(hh[B, C], X[A])) / 2 - sum(hh[A, e] * Gam[e][B][C] for e in range(4))
            for C in range(4)] for B in range(4)] for A in range(4)]

    def nab(A, B, D, C):
        return sp.diff(dG[A][B][D], X[C]) - sum(Gam[e][C][A] * dG[e][B][D] + Gam[e][C][B] * dG[A][e][D] for e in range(4))

    Xr = {}
    for A, B in itertools.product(range(4), repeat=2):
        for C in range(4):
            Xr[(A, B, C, C)] = sp.Integer(0)
            for D in range(C + 1, 4):
                v = nab(A, B, D, C) - nab(A, B, C, D)
                Xr[(A, B, C, D)] = v
                Xr[(A, B, D, C)] = -v
    dRic = sp.zeros(4, 4)
    for B in range(4):
        for D in range(B, 4):
            dRic[B, D] = dRic[D, B] = sum(gi[A, C] * Xr[(A, B, C, D)] for A in range(4) for C in range(4) if gi[A, C] != 0)
    return Xr, dRic
