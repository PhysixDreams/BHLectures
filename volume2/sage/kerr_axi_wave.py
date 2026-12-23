#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 8 (sup): time evolution of the axisymmetric scalar wave equation on the Kerr spacetime (a <= m),
up to and including the event horizon.

Coordinates: (tt, r, theta) with tt := v - r (Kerr 3+1 time of Vol. 1), v advanced Kerr time.  For an axisymmetric
field, rho^2 Box Phi = 0 reads

    (r^2 + 2 m r + a^2 mu^2) Phi_tt - 4 m r Phi_tr - 2 m Phi_t = d_r(Delta d_r Phi) + Lap_S2 Phi ,   mu = cos(theta).

Expansion Phi = sum_l phi_l(tt, r) P_l(mu) over even l <= lmax; first-order system (Phi, Pi := Phi_tt... i.e. d Phi/d tt):

    Phi_t = Pi ,   M(r) Pi_t = 4 m r Pi_r + 2 m Pi + d_r(Delta Phi_r) - l(l+1) Phi ,   M = (r^2 + 2 m r) 1 + a^2 C ,

C being the matrix of mu^2 in the Legendre basis.  The horizon r = r_+ is the inner boundary: both characteristic
speeds are <= 0 there, so that no boundary condition is needed (one-sided differences).  Outer boundary: Phi = Pi = 0
at r_max (the run must stop before the reflected waves come back).  Radial grid: uniform in s, with
ds/dx = 1/(eps + x) + 1/L, x = r - r_+ (logarithmic near the horizon, uniform far away).  Time integration:
Crank-Nicolson (implicit midpoint), the constant matrix being factorized once.

Transverse derivatives.  Y := d_r at fixed v (= d_r|_tt - d_tt) commutes with d_v and d_theta, and Phi_n := Y^n Phi obeys

    rho^2 Box Phi_n + n Delta' Y Phi_n + n(n+1) Phi_n + 4 n r d_v Phi_n + 2 n^2 d_v Phi_{n-1} = 0 ,

i.e.  M Om_n,t = 4 m r Om_n,r + 2 m Om_n + d_r(Delta Phi_n,r) - l(l+1) Phi_n
                 + n Delta' (Phi_n,r - Om_n) + n(n+1) Phi_n + 4 n r Om_n + 2 n^2 Om_{n-1} ,     Om_n := d Phi_n/d tt.

The levels n = 0, ..., nlev-1 are evolved together (triangular system), so that the transverse derivatives of Phi on the
horizon are obtained as values of evolved fields, without numerical differentiation.  The initial data of the level n
are computed from those of the level n-1 with the discrete operators:  Phi_n = d_r Phi_{n-1} - Om_{n-1},
Om_n = d_r Om_{n-1} - d_tt Om_{n-1}.
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from numpy.polynomial import legendre as npleg


def mu2_matrix(ls):
    """matrix C of mu^2 in the basis P_l, l in ls (even):  mu^2 P_l = sum_l' C[l', l] P_l'."""
    xg, wg = npleg.leggauss(4 * (max(ls) + 4))
    P = np.array([npleg.legval(xg, [0] * l + [1]) for l in ls])
    C = np.zeros((len(ls), len(ls)))
    for i, lp in enumerate(ls):
        for j, l in enumerate(ls):
            C[i, j] = (2 * lp + 1) / 2.0 * np.sum(wg * xg**2 * P[j] * P[i])
    return C


class AxiWave:
    def __init__(self, a, m=1.0, lmax=8, ds=0.01, eps=2e-3, L=5.0, xmax=260.0, dt=0.02, nlev=3):
        self.a, self.m, self.dt, self.nlev = a, m, dt, nlev
        self.rp = m + np.sqrt(max(m * m - a * a, 0.0))
        self.rm = m - np.sqrt(max(m * m - a * a, 0.0))
        self.d = self.rp - self.rm
        self.kappa = self.d / (4 * m * self.rp)
        self.ls = list(range(0, lmax + 1, 2))
        nl = self.nl = len(self.ls)
        # radial grid
        smax = np.log((eps + xmax) / eps) + xmax / L
        N = self.N = int(np.ceil(smax / ds))
        s = ds * np.arange(N + 1)
        x = np.zeros(N + 1)
        xx = 0.0
        for j in range(1, N + 1):                      # Newton iteration for s(x) = ln((eps+x)/eps) + x/L
            for _ in range(80):
                f = np.log((eps + xx) / eps) + xx / L - s[j]
                step = f / (1.0 / (eps + xx) + 1.0 / L)
                xx -= step
                if abs(step) < 1e-15 * (eps + abs(xx)):
                    break
            x[j] = xx
        self.s, self.x, self.ds = s, x, ds
        self.r = r = self.rp + x
        xp = self.xp = (eps + x) * L / (eps + x + L)                       # dx/ds
        Deltap = 2 * x + self.d                                            # d Delta/dr
        n = N + 1
        D = sps.lil_matrix((n, n))
        for j in range(1, N):
            D[j, j - 1], D[j, j + 1] = -0.5 / ds, 0.5 / ds
        D[0, 0], D[0, 1], D[0, 2] = -1.5 / ds, 2.0 / ds, -0.5 / ds
        D[N, N], D[N, N - 1], D[N, N - 2] = 1.5 / ds, -2.0 / ds, 0.5 / ds
        D1 = self.D1 = (sps.diags(1.0 / xp) @ D.tocsr()).tocsr()           # d/dr
        xh = 0.5 * (x[1:] + x[:-1])
        Dh = xh * (xh + self.d) / (0.5 * (xp[1:] + xp[:-1]))               # (Delta/x') at the half points
        D2 = sps.lil_matrix((n, n))
        for j in range(1, N):
            D2[j, j - 1] = Dh[j - 1] / ds**2 / xp[j]
            D2[j, j + 1] = Dh[j] / ds**2 / xp[j]
            D2[j, j] = -(Dh[j - 1] + Dh[j]) / ds**2 / xp[j]
        D2[0, 0], D2[0, 1], D2[0, 2] = self.d * D1[0, 0], self.d * D1[0, 1], self.d * D1[0, 2]   # d_r(Delta Phi_r) = Delta'(r_+) Phi_r at the horizon
        D2 = D2.tocsr()
        C = self.C = mu2_matrix(self.ls)
        self.Lam = np.array([l * (l + 1.0) for l in self.ls])
        I_l, I_r = sps.identity(nl), sps.identity(n)
        Epp = sps.csr_matrix(np.array([[0.0, 0.0], [0.0, 1.0]]))
        Efp = sps.csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
        Epf = sps.csr_matrix(np.array([[0.0, 0.0], [1.0, 0.0]]))
        Eff = sps.csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))
        k3 = lambda R, E, S: sps.kron(R, sps.kron(E, S), format='csr')
        B = self.B = (k3(I_r, Eff, I_l) + k3(sps.diags(r**2 + 2 * m * r), Epp, I_l) + k3(I_r, Epp, sps.csr_matrix(a * a * C))).tocsr()
        A0 = (k3(I_r, Efp, I_l) + k3(sps.diags(4 * m * r) @ D1, Epp, I_l) + k3(2 * m * I_r, Epp, I_l)
              + k3(D2, Epf, I_l) - k3(I_r, Epf, sps.csr_matrix(np.diag(self.Lam))))
        self.A, self.lu, self.rhs = [], [], []
        nb = 2 * nl
        for lev in range(nlev):
            A = (A0 + k3(sps.diags(lev * Deltap) @ D1, Epf, I_l) + k3(sps.diags(-lev * Deltap + 4 * lev * r), Epp, I_l)
                 + k3(lev * (lev + 1) * I_r, Epf, I_l)).tocsr()
            self.A.append(A)
            lhs = (B - 0.5 * dt * A).tolil()
            rhs = (B + 0.5 * dt * A).tolil()
            for q in range(N * nb, (N + 1) * nb):                          # outer boundary: Phi_n = Om_n = 0
                lhs.rows[q], lhs.data[q] = [q], [1.0]
                rhs.rows[q], rhs.data[q] = [], []
            self.lu.append(spla.splu(lhs.tocsc()))
            self.rhs.append(rhs.tocsr())
        self.Bsolve = None
        self.t = 0.0
        self.U = [np.zeros(n * nb) for _ in range(nlev)]

    # --- access -----------------------------------------------------------------------------------------------
    def fields(self, lev=0):
        V = self.U[lev].reshape(self.N + 1, 2, self.nl)
        return V[:, 0, :], V[:, 1, :]                                      # Phi_n[j, l], Om_n[j, l]

    def _embed(self, Om):
        """vector with Om (shape (N+1, nl)) in the second block and zero in the first."""
        V = np.zeros((self.N + 1, 2, self.nl))
        V[:, 1, :] = Om
        V[self.N] = 0.0
        return V.reshape(-1)

    def time_derivative(self, lev):
        """d/dtt of (Phi_n, Om_n) from the discrete operators (used for the initial data of the next level)."""
        if self.Bsolve is None:
            self.Bsolve = spla.splu(self.B.tocsc())
        src = self.A[lev] @ self.U[lev]
        if lev > 0:
            src = src + self._embed(2 * lev**2 * self.fields(lev - 1)[1])
        return self.Bsolve.solve(src).reshape(self.N + 1, 2, self.nl)

    def set_data(self, radial_profile, coeffs):
        """Phi(tt=0) = radial_profile(r) * sum_l coeffs[l] P_l(mu),  d Phi/d tt = 0;  higher levels by differentiation."""
        V = np.zeros((self.N + 1, 2, self.nl))
        prof = radial_profile(self.r)
        for l, c in coeffs.items():
            V[:, 0, self.ls.index(l)] = c * prof
        self.U[0] = V.reshape(-1)
        for lev in range(1, self.nlev):
            Phi, Om = self.fields(lev - 1)
            dU = self.time_derivative(lev - 1)
            W = np.zeros((self.N + 1, 2, self.nl))
            W[:, 0, :] = self.D1 @ Phi - Om
            W[:, 1, :] = self.D1 @ Om - dU[:, 1, :]
            W[self.N] = 0.0
            self.U[lev] = W.reshape(-1)
        self.t = 0.0

    def set_gaussian(self, rc, wd, coeffs):
        """Phi(tt=0) = exp(-(r-rc)^2/wd^2) * sum_l coeffs[l] P_l(mu),  d Phi/d tt = 0, with exact (analytic) initial data
        for the levels 1 and 2:  with P := Phi_tt = M^{-1} S, S := d_r(Delta F_r) - l(l+1) F,
            Phi_1 = F_r, Om_1 = -P;   Phi_2 = F_rr + P, Om_2 = -2 P_r + Phi_ttt,
            P_r = M^{-1} (S_r - M_r P),  Phi_ttt = M^{-1} (4 m r P_r + 2 m P)."""
        assert self.nlev <= 3
        m, r, x = self.m, self.r, self.x
        g = np.exp(-(r - rc)**2 / wd**2)
        u = -2 * (r - rc) / wd**2
        g1 = u * g
        g2 = (u**2 - 2 / wd**2) * g
        g3 = (u**3 - 6 * u / wd**2) * g
        Delta, Dp = x * (x + self.d), 2 * x + self.d
        c = np.zeros(self.nl)
        for l, val in coeffs.items():
            c[self.ls.index(l)] = val
        F, F1, F2 = np.outer(g, c), np.outer(g1, c), np.outer(g2, c)
        S = np.outer(Delta * g2 + Dp * g1, c) - np.outer(g, c * self.Lam)
        S1 = np.outer(Delta * g3 + 2 * Dp * g2 + 2 * g1, c) - np.outer(g1, c * self.Lam)
        M = (r**2 + 2 * m * r)[:, None, None] * np.eye(self.nl)[None] + self.a**2 * self.C[None]
        P = np.linalg.solve(M, S[:, :, None])[:, :, 0]
        Pr = np.linalg.solve(M, (S1 - (2 * r + 2 * m)[:, None] * P)[:, :, None])[:, :, 0]
        Pt = np.linalg.solve(M, (4 * m * r[:, None] * Pr + 2 * m * P)[:, :, None])[:, :, 0]
        data = [(F, 0 * F), (F1, -P), (F2 + P, -2 * Pr + Pt)]
        for lev in range(self.nlev):
            V = np.zeros((self.N + 1, 2, self.nl))
            V[:, 0, :], V[:, 1, :] = data[lev]
            V[self.N] = 0.0
            self.U[lev] = V.reshape(-1)
        self.t = 0.0

    def step(self):
        dt = self.dt
        Om_old = None
        for lev in range(self.nlev):
            b = self.rhs[lev] @ self.U[lev]
            if lev > 0:
                b = b + 0.5 * dt * 2 * lev**2 * self._embed(Om_old + self.fields(lev - 1)[1])
            Om_old = self.fields(lev)[1].copy()
            self.U[lev] = self.lu[lev].solve(b)
        self.t += dt

    # --- diagnostics on the horizon -----------------------------------------------------------------------------
    def _der0(self, F):
        """first derivative with respect to r at the horizon (j = 0), one-sided 6-point formula, for F[j, l]."""
        c1 = np.array([-137.0 / 60, 5.0, -5.0, 10.0 / 3, -5.0 / 4, 1.0 / 5]) / self.ds
        return (c1 @ F[:6]) / self.xp[0]

    def means(self):
        """A_n = <Y^n Phi>, n = 0..nlev (the last one by differentiation), B_n' = <sin^2 d_v Y^n Phi>, B_n, n < nlev;
        <.> := int_0^pi . sin(theta) d theta on the horizon."""
        i0 = self.ls.index(0)
        i2 = self.ls.index(2) if 2 in self.ls else None
        mean = lambda c: 2.0 * c[i0]
        mean_s2 = lambda c: 4.0 / 3 * c[i0] - (4.0 / 15 * c[i2] if i2 is not None else 0.0)
        A, Bp, Bn = [], [], []
        for lev in range(self.nlev):
            Phi, Om = self.fields(lev)
            A.append(mean(Phi[0]))
            Bp.append(mean_s2(Om[0]))
            Bn.append(mean_s2(Phi[0]))
        Phi, Om = self.fields(self.nlev - 1)
        A.append(mean(self._der0(Phi) - Om[0]))
        return np.array(A), np.array(Bp), np.array(Bn)

    def constraint(self, lev):
        """max over l of |Phi_n - (d_r Phi_{n-1} - Om_{n-1})| on the horizon (consistency of the levels)."""
        Phi, Om = self.fields(lev - 1)
        return np.max(np.abs(self.fields(lev)[0][0] - (self._der0(Phi) - Om[0])))


def run(a, rc, wd, coeffs, T, every=10, **kw):
    """evolve the Gaussian initial data (see set_gaussian) up to tt = T.  Returns the solver and a dictionary of time
    series on the horizon: v, A (shape (nt, nlev+1)), Bp, B (shape (nt, nlev)), top (largest-l coefficient of Phi),
    cons (constraints), phi (Legendre coefficients of Phi)."""
    w = AxiWave(a, **kw)
    w.set_gaussian(rc, wd, coeffs)
    out = dict(v=[], A=[], Bp=[], B=[], top=[], cons=[], phi=[])
    nsteps = int(round(T / w.dt))
    for i in range(nsteps + 1):
        if i % every == 0:
            A, Bp, Bn = w.means()
            out['v'].append(w.t + w.rp)
            out['A'].append(A); out['Bp'].append(Bp); out['B'].append(Bn)
            out['top'].append(abs(w.fields(0)[0][0, -1]))
            out['phi'].append(w.fields(0)[0][0].copy())
            out['cons'].append([w.constraint(lev) for lev in range(1, w.nlev)])
        if i < nsteps:
            w.step()
    return w, {k: np.array(val) for k, val in out.items()}


def hierarchy_residuals(w, o):
    """sphere means of the horizon identities (any a <= m):
        G_n := 4 m r_+ A_{n+1} + (4n+2) r_+ A_n + 2 n^2 A_{n-1} + a^2 B_n' ,
        d G_n/dv = - (n+1) (r_+ - r_-) A_{n+1} - n(n+1) A_n .
    Returns G_0 (= m H_0 for a = m) and the list of G_n(v) + int [(n+1)(r_+ - r_-) A_{n+1} + n(n+1) A_n] dv, n < nlev,
    each of which must be constant."""
    v, A, Bp = o['v'], o['A'], o['Bp']
    integ = lambda f: np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(v))])
    res, G0 = [], None
    for n in range(w.nlev):
        G = 4 * w.m * w.rp * A[:, n + 1] + (4 * n + 2) * w.rp * A[:, n] + w.a**2 * Bp[:, n]
        if n >= 1:
            G = G + 2 * n**2 * A[:, n - 1]
        if n == 0:
            G0 = G
        res.append(G + integ((n + 1) * w.d * A[:, n + 1] + n * (n + 1) * A[:, n]))
    return G0, res
