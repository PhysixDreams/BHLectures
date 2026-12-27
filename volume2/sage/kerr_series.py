#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 10 (rec): the Kerr metric, the Kinnersley tetrad, the operators D_n^+-, L_n^+- and the linearized curvature
in truncated power series arithmetic (module used by rec_check8.py).

All the fields are represented by their Taylor coefficients in (r - r0, theta - theta0) at a base point (r0, theta0), with
mpmath numbers; a field proportional to exp(-i w t + i mz phi) is represented by its amplitude, the derivatives with respect to
t and phi being the multiplications by -i w and i mz.  A series with N coefficients in each variable gives exact values (up to
rounding) for all the quantities that involve at most N - 1 derivatives with respect to each variable.

  setup(a, m, r0, th0, N, NS)   -> namespace K: background functions, metric g, inverse gi, Christoffel symbols Gam,
                                   Kinnersley tetrad (vectors l, k, mv, mb and 1-forms lf, kf, mf, mbf), all as 2D series
  K.env(w, mz)                  -> the operators D_n^+-, L_n^+- (e:teu:def_DL) on amplitudes of exp(-i w t + i mz phi)
  K.radial(s, w, mz, lam, R, dR), K.angular(s, w, mz, A, S, dS)
                                -> 1D Taylor series of the solution of the radial (angular) Teukolsky equation with given data
  K.ops1(w, mz)                 -> the ordinary differential operators (e:teu:DL_modes) on 1D series
  S0dag, S4dag, P0_Kerr, P4_Kerr-> reduced forms (e:rec:IRG_Kerr), (e:rec:ORG_Kerr), (e:rec:P0_Kerr), (e:rec:P4_Kerr)
  tensor_l(K, comps), tensor_k(K, comps)
                                -> coordinate components of the tensors built on (l, m) [ingoing radiation gauge] or (k, mbar)
  curvature(K, hh, w, mz)       -> g_{ae} delta R^e_{bcd} (4x4x4x4 complex numbers at the base point) and delta R_{bd}, for the
                                   complex perturbation exp(-i w t + i mz phi) hh(r, theta)  (complex-linear extension)
  contract(X, v1, v2, v3, v4)   -> X_{abcd} v1^a v2^b v3^c v4^d at the base point
"""
from types import SimpleNamespace
import mpmath as mp

J = mp.mpc(0, 1)


# ---------------------------------------------------------------------------------------------------------------------
# one variable: lists of coefficients
def s_add(*xs):
    return [mp.fsum(c) for c in zip(*xs)]


def s_scal(c, x):
    return [c * v for v in x]


def s_mul(x, y):
    n_ = len(x)
    return [mp.fsum(x[k] * y[n - k] for k in range(n + 1)) for n in range(n_)]


def s_der(x):
    return [(n + 1) * x[n + 1] for n in range(len(x) - 1)] + [mp.mpc(0)]


def s_inv(x):
    y = [1 / x[0]]
    for n in range(1, len(x)):
        y.append(-mp.fsum(x[k] * y[n - k] for k in range(1, n + 1)) / x[0])
    return y


def s_ode(p, q, y0, y1):
    """series solution of y'' + p y' + q y = 0"""
    y = [mp.mpc(y0), mp.mpc(y1)]
    for n in range(len(p) - 2):
        y.append(-mp.fsum(p[k] * (n - k + 1) * y[n - k + 1] + q[k] * y[n - k] for k in range(n + 1)) / ((n + 2) * (n + 1)))
    return y


# ---------------------------------------------------------------------------------------------------------------------
# two variables
class Ser2:
    __slots__ = ('c', 'n')

    def __init__(self, c):
        self.c = c
        self.n = len(c)

    @staticmethod
    def outer(xr, xt, n):
        return Ser2([[mp.mpc(xr[i]) * xt[j] for j in range(n)] for i in range(n)])

    @staticmethod
    def const(v, n):
        return Ser2([[mp.mpc(v) if (i == 0 and j == 0) else mp.mpc(0) for j in range(n)] for i in range(n)])

    def _co(self, o):
        return o if isinstance(o, Ser2) else Ser2.const(o, self.n)

    def __add__(self, o):
        o = self._co(o)
        return Ser2([[self.c[i][j] + o.c[i][j] for j in range(self.n)] for i in range(self.n)])
    __radd__ = __add__

    def __neg__(self):
        return Ser2([[-v for v in row] for row in self.c])

    def __sub__(self, o):
        return self + (-self._co(o))

    def __rsub__(self, o):
        return self._co(o) + (-self)

    def __mul__(self, o):
        if not isinstance(o, Ser2):
            o = mp.mpc(o)
            return Ser2([[o * v for v in row] for row in self.c])
        n = self.n
        return Ser2([[mp.fsum(self.c[k][l] * o.c[i - k][j - l] for k in range(i + 1) for l in range(j + 1)) for j in range(n)] for i in range(n)])
    __rmul__ = __mul__

    def inv(self):
        n = self.n
        y = [[mp.mpc(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                acc = mp.mpc(1) if (i == 0 and j == 0) else mp.mpc(0)
                acc -= mp.fsum(self.c[k][l] * y[i - k][j - l] for k in range(i + 1) for l in range(j + 1) if (k, l) != (0, 0))
                y[i][j] = acc / self.c[0][0]
        return Ser2(y)

    def __truediv__(self, o):
        return self * o.inv() if isinstance(o, Ser2) else self * (1 / mp.mpc(o))

    def __rtruediv__(self, o):
        return self.inv() * o

    def __pow__(self, k):
        out = self
        for _ in range(k - 1):
            out = out * self
        return out

    def dr(self):
        n = self.n
        return Ser2([[(i + 1) * self.c[i + 1][j] if i + 1 < n else mp.mpc(0) for j in range(n)] for i in range(n)])

    def dth(self):
        n = self.n
        return Ser2([[(j + 1) * self.c[i][j + 1] if j + 1 < n else mp.mpc(0) for j in range(n)] for i in range(n)])

    def conj(self):
        return Ser2([[mp.conj(v) for v in row] for row in self.c])

    @property
    def v(self):
        """value at the base point"""
        return self.c[0][0]


# ---------------------------------------------------------------------------------------------------------------------
def setup(a, m, r0, th0, N=5, NS=16):
    """Kerr background at the base point (r0, th0); N coefficients per variable for the 2D series, NS for the 1D ones."""
    K = SimpleNamespace(a=mp.mpf(a), m=mp.mpf(m), r0=mp.mpf(r0), th0=mp.mpf(th0), N=N, NS=NS)
    a, m, r0, th0 = K.a, K.m, K.r0, K.th0
    zero1 = [mp.mpf(0)] * NS
    const1 = lambda c: [mp.mpc(c)] + [mp.mpc(0)] * (NS - 1)
    K.const1 = const1
    # functions of r
    K.rs = [r0, mp.mpf(1)] + [mp.mpf(0)] * (NS - 2)
    K.De_s = s_add(s_mul(K.rs, K.rs), s_scal(-2 * m, K.rs), const1(a**2))
    K.Dep_s = s_add(s_scal(2, K.rs), const1(-2 * m))
    K.iDe_s = s_inv(K.De_s)
    K.r2a2_s = s_add(s_mul(K.rs, K.rs), const1(a**2))
    # functions of theta
    cosh = [(-1)**(n // 2) / mp.factorial(n) if n % 2 == 0 else mp.mpf(0) for n in range(NS)]
    sinh_ = [(-1)**(n // 2) / mp.factorial(n) if n % 2 == 1 else mp.mpf(0) for n in range(NS)]
    c0, s0 = mp.cos(th0), mp.sin(th0)
    K.sn_s = s_add(s_scal(s0, cosh), s_scal(c0, sinh_))
    K.cs_s = s_add(s_scal(c0, cosh), s_scal(-s0, sinh_))
    K.isn_s = s_inv(K.sn_s)
    K.cot_s = s_mul(K.cs_s, K.isn_s)
    one = [mp.mpf(1)] + [mp.mpf(0)] * (NS - 1)
    K.fr = lambda x: Ser2.outer(x[:N], one[:N], N)                 # a function of r
    K.ft = lambda x: Ser2.outer(one[:N], x[:N], N)                 # a function of theta
    K.frt = lambda xr, xt: Ser2.outer(xr[:N], xt[:N], N)           # a product f(r) g(theta)
    K.r, K.sn, K.cs = K.fr(K.rs), K.ft(K.sn_s), K.ft(K.cs_s)
    K.De, K.Dep, K.cot, K.isn = K.fr(K.De_s), K.fr(K.Dep_s), K.ft(K.cot_s), K.ft(K.isn_s)
    K.ze, K.zb = K.r - J * a * K.cs, K.r + J * a * K.cs
    K.Sig = K.r * K.r + a**2 * K.cs * K.cs
    K.sqrt2 = mp.sqrt(2)
    # metric (Boyer-Lindquist coordinates t, r, theta, phi)
    iSig = K.Sig.inv()
    sn2 = K.sn * K.sn
    g = [[None] * 4 for _ in range(4)]
    g[0][0] = -(1 - 2 * m * (K.r * iSig))
    g[0][3] = g[3][0] = -2 * m * a * (K.r * sn2 * iSig)
    g[1][1] = K.Sig * K.De.inv()
    g[2][2] = K.Sig
    g[3][3] = (K.r * K.r + a**2 + 2 * m * a**2 * (K.r * sn2 * iSig)) * sn2
    det2 = g[0][0] * g[3][3] - g[0][3] * g[0][3]
    idet2 = det2.inv()
    gi = [[None] * 4 for _ in range(4)]
    gi[0][0], gi[3][3] = g[3][3] * idet2, g[0][0] * idet2
    gi[0][3] = gi[3][0] = -(g[0][3] * idet2)
    gi[1][1], gi[2][2] = g[1][1].inv(), g[2][2].inv()
    K.g, K.gi = g, gi
    d = lambda F, mu: None if (F is None or mu in (0, 3)) else (F.dr() if mu == 1 else F.dth())
    K.d = d

    def addn(*xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        out = xs[0]
        for x in xs[1:]:
            out = out + x
        return out

    def muln(x, y):
        return None if (x is None or y is None) else x * y

    def negn(x):
        return None if x is None else -x
    K.addn, K.muln, K.negn = addn, muln, negn
    Gam = [[[None] * 4 for _ in range(4)] for _ in range(4)]
    for A in range(4):
        for B in range(4):
            for C in range(B, 4):
                tot = None
                for D in range(4):
                    if gi[A][D] is None:
                        continue
                    br = addn(d(g[D][C], B), d(g[D][B], C), negn(d(g[B][C], D)))
                    tot = addn(tot, muln(gi[A][D], br))
                Gam[A][B][C] = Gam[A][C][B] = None if tot is None else tot * mp.mpf('0.5')
    K.Gam = Gam
    # Kinnersley tetrad (e:npf:Kinnersley): contravariant components
    iDe = K.De.inv()
    r2a2 = K.r * K.r + a**2
    K.l = [r2a2 * iDe, Ser2.const(1, N), None, a * iDe]
    K.k = [r2a2 * iSig * mp.mpf('0.5'), -(K.De * iSig) * mp.mpf('0.5'), None, a * iSig * mp.mpf('0.5')]
    izb, ize = K.zb.inv(), K.ze.inv()
    K.mv = [J * a * (K.sn * izb) / K.sqrt2, None, izb / K.sqrt2, J * (K.isn * izb) / K.sqrt2]
    K.mb = [-J * a * (K.sn * ize) / K.sqrt2, None, ize / K.sqrt2, -J * (K.isn * ize) / K.sqrt2]
    lower = lambda v: [addn(*[muln(g[A][B], v[B]) for B in range(4)]) for A in range(4)]
    K.lf, K.kf, K.mf, K.mbf = lower(K.l), lower(K.k), lower(K.mv), lower(K.mb)
    val = lambda v: [mp.mpc(0) if x is None else x.v for x in v]
    K.val = val

    def env(w, mz):
        E = SimpleNamespace(ze=K.ze, zb=K.zb, De=K.De, s2=K.sqrt2, w=w, mz=mz)
        Kp = K.fr(s_mul(s_add(s_scal(w, K.r2a2_s), const1(-a * mz)), K.iDe_s))          # K/Delta, K = (r^2 + a^2) w - a mz
        DpD = K.fr(s_mul(K.Dep_s, K.iDe_s))
        Qp = K.ft(s_add(s_scal(a * w, K.sn_s), s_scal(-mz, K.isn_s)))                   # Q = a w sin(theta) - mz/sin(theta)
        E.Dp = lambda n, f: f.dr() - J * (Kp * f) + n * (DpD * f)
        E.Dm = lambda n, f: f.dr() + J * (Kp * f) + n * (DpD * f)
        E.Lp = lambda n, f: f.dth() + Qp * f + n * (K.cot * f)
        E.Lm = lambda n, f: f.dth() - Qp * f + n * (K.cot * f)
        E.dt = lambda f: f * (-J * w)
        return E
    K.env = env

    def ops1(w, mz):
        O = SimpleNamespace()
        KoD = s_mul(s_add(s_scal(w, K.r2a2_s), const1(-a * mz)), K.iDe_s)
        DpD = s_mul(K.Dep_s, K.iDe_s)
        Q1 = s_add(s_scal(a * w, K.sn_s), s_scal(-mz, K.isn_s))
        O.dp = lambda n, f: s_add(s_der(f), s_scal(-J, s_mul(KoD, f)), s_scal(n, s_mul(DpD, f)))
        O.dm = lambda n, f: s_add(s_der(f), s_scal(J, s_mul(KoD, f)), s_scal(n, s_mul(DpD, f)))
        O.lp = lambda n, f: s_add(s_der(f), s_mul(Q1, f), s_scal(n, s_mul(K.cot_s, f)))
        O.lm = lambda n, f: s_add(s_der(f), s_scal(-1, s_mul(Q1, f)), s_scal(n, s_mul(K.cot_s, f)))
        O.De2 = s_mul(K.De_s, K.De_s)
        return O
    K.ops1 = ops1

    def radial(s, w, mz, lam, R, dR):
        """Delta^{-s} (Delta^{s+1} R')' + [ (K^2 - 2 i s (r - m) K)/Delta + 4 i s w r - lam ] R = 0   (e:teu:radial_op)"""
        Kf = s_add(s_scal(w, K.r2a2_s), const1(-a * mz))
        Pi = s_add(s_mul(s_add(s_mul(Kf, Kf), s_scal(-2 * J * s, s_mul(s_add(K.rs, const1(-m)), Kf))), K.iDe_s), s_scal(4 * J * s * w, K.rs), const1(-lam))
        return s_ode(s_scal(s + 1, s_mul(K.Dep_s, K.iDe_s)), s_mul(Pi, K.iDe_s), R, dR)
    K.radial = radial

    def angular(s, w, mz, A, S, dS):
        """(1/sin) (sin S')' + [ c^2 cos^2 - 2 c s cos - (mz + s cos)^2/sin^2 + s + A ] S = 0, c = a w   (e:teu:angular_op)"""
        c = a * w
        u = s_add(const1(mz), s_scal(s, K.cs_s))
        V = s_add(s_scal(c**2, s_mul(K.cs_s, K.cs_s)), s_scal(-2 * c * s, K.cs_s), s_scal(-1, s_mul(s_mul(u, u), s_mul(K.isn_s, K.isn_s))), const1(s + A))
        return s_ode(K.cot_s, V, S, dS)
    K.angular = angular
    return K


# ---------------------------------------------------------------------------------------------------------------------
# reduced forms of Chap. 10 (E: the namespace returned by K.env, or any object with the same attributes)
def S0dag(psi, E):
    """(e:rec:IRG_Kerr): components kk, mbar-mbar, k-mbar of S_0^dagger psi"""
    ze, zb = E.ze, E.zb
    pt_ = psi / ze**3
    return (-E.Lp(1, ze**4 * E.Lp(2, pt_)) / (4 * ze * zb**2), -E.Dp(0, ze**4 * E.Dp(0, pt_)) / (2 * ze),
            -zb / (4 * E.s2 * ze) * (E.Dp(0, ze**4 / zb**2 * E.Lp(2, pt_)) + E.Lp(2, ze**4 / zb**2 * E.Dp(0, pt_))))


def S4dag(psip, E):
    """(e:rec:ORG_Kerr): components ll, mm, lm of S_4^dagger (rho^{-4} psi'), in terms of psi' = rho^4 psi"""
    ze, zb, De = E.ze, E.zb, E.De
    pc = psip / ze**3
    return (-ze / 4 * E.Lm(1, ze**4 * E.Lm(2, pc)), -De**2 * ze / (8 * zb**2) * E.Dm(2, ze**4 * E.Dm(2, pc)),
            De * ze * zb / (8 * E.s2) * (E.Dm(2, ze**4 / zb**2 * E.Lm(2, pc)) + E.Lm(2, ze**4 / zb**2 * E.Dm(2, pc))))


def P0_Kerr(h_ll, h_lm, h_mm, E):
    """(e:rec:P0_Kerr)"""
    zb = E.zb
    return -(E.Lp(-1, E.Lp(0, h_ll / zb)) + 2 * E.Dp(0, E.Dp(0, zb * h_mm))
             - E.s2 * (E.Dp(0, E.Lp(-1, zb**2 * h_lm) / zb**2) + E.Lp(-1, E.Dp(0, zb**2 * h_lm) / zb**2))) / (4 * zb)


def P4_Kerr(h_kk, h_kmb, h_mbmb, E):
    """(e:rec:P4_Kerr)"""
    ze, zb, De = E.ze, E.zb, E.De
    return -(E.Lm(-1, E.Lm(0, ze**2 * zb * h_kk)) + De**2 / 2 * E.Dm(0, E.Dm(0, ze**2 / zb * h_mbmb))
             + De / E.s2 * (E.Dm(-1, E.Lm(-1, ze**2 * zb**2 * h_kmb) / zb**2) + E.Lm(-1, E.Dm(-1, ze**2 * zb**2 * h_kmb) / zb**2))) / (4 * ze**4 * zb)


def _tensor(K, u, v, comps):
    """T = c_uu u u + c_vv v v - c_uv (u v + v u) for the 1-forms u, v (lists of 2D series or None)"""
    c_uu, c_vv, c_uv = comps
    T = [[None] * 4 for _ in range(4)]
    for A in range(4):
        for B in range(A, 4):
            tot = K.addn(K.muln(c_uu, K.muln(u[A], u[B])), K.muln(c_vv, K.muln(v[A], v[B])),
                         K.negn(K.muln(c_uv, K.addn(K.muln(u[A], v[B]), K.muln(v[A], u[B])))))
            T[A][B] = T[B][A] = tot
    return T


def tensor_l(K, comps):
    """tensor with the components (t_kk, t_mbmb, t_kmb) along (k,k), (mbar,mbar), (k,mbar) and no other one: built on the 1-forms l, m"""
    t_kk, t_mbmb, t_kmb = comps
    return _tensor(K, K.lf, K.mf, (t_kk, t_mbmb, t_kmb))


def tensor_k(K, comps):
    """tensor with the components (h_ll, h_mm, h_lm) along (l,l), (m,m), (l,m) and no other one: built on the 1-forms k, mbar"""
    h_ll, h_mm, h_lm = comps
    return _tensor(K, K.kf, K.mbf, (h_ll, h_mm, h_lm))


# ---------------------------------------------------------------------------------------------------------------------
def curvature(K, hh, w, mz):
    """For the complex perturbation exp(-i w t + i mz phi) hh_{ab}(r, theta):
       X[a][b][c][d] = g_{ae} delta R^e_{bcd} = nabla_c dG_{abd} - nabla_d dG_{abc},  dG_{abc} = g_{ae} delta Gamma^e_{bc},
       and the linearized Ricci tensor delta R_{bd} = g^{ac} X_{abcd}; values at the base point."""
    fac = (-J * w, None, None, J * mz)

    def dd(F, mu):
        if F is None:
            return None
        if mu == 0 or mu == 3:
            return F * fac[mu]
        return F.dr() if mu == 1 else F.dth()

    Gam, addn, muln, negn = K.Gam, K.addn, K.muln, K.negn
    dG = [[[None] * 4 for _ in range(4)] for _ in range(4)]
    for A in range(4):
        for B in range(4):
            for C in range(B, 4):
                tot = addn(dd(hh[A][B], C), dd(hh[A][C], B), negn(dd(hh[B][C], A)))
                tot = None if tot is None else tot * mp.mpf('0.5')
                for e in range(4):
                    tot = addn(tot, negn(muln(hh[A][e], Gam[e][B][C])))
                dG[A][B][C] = dG[A][C][B] = tot
    gv = lambda F: mp.mpc(0) if F is None else F.v
    G0 = [[[gv(Gam[A][B][C]) for C in range(4)] for B in range(4)] for A in range(4)]
    dG0 = [[[gv(dG[A][B][C]) for C in range(4)] for B in range(4)] for A in range(4)]
    ddG0 = [[[[gv(dd(dG[A][B][D], C)) for C in range(4)] for D in range(4)] for B in range(4)] for A in range(4)]     # [A][B][D][C] = d_C dG_{ABD}

    def nab(A, B, D, C):
        return ddG0[A][B][D][C] - mp.fsum(G0[e][C][A] * dG0[e][B][D] + G0[e][C][B] * dG0[A][e][D] for e in range(4))

    X = [[[[mp.mpc(0)] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for A in range(4):
        for B in range(4):
            for C in range(4):
                for D in range(C + 1, 4):
                    v = nab(A, B, D, C) - nab(A, B, C, D)
                    X[A][B][C][D], X[A][B][D][C] = v, -v
    gi0 = [[gv(K.gi[A][C]) for C in range(4)] for A in range(4)]
    dRic = [[mp.fsum(gi0[A][C] * X[A][B][C][D] for A in range(4) for C in range(4)) for D in range(4)] for B in range(4)]
    return X, dRic


def contract(X, v1, v2, v3, v4):
    return mp.fsum(X[A][B][C][D] * v1[A] * v2[B] * v3[C] * v4[D] for A in range(4) for B in range(4) for C in range(4) for D in range(4)
                   if v1[A] != 0 and v2[B] != 0 and v3[C] != 0 and v4[D] != 0)
