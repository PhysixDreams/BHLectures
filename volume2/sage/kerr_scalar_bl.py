#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Sec. "Excitation and content of a ringdown": time evolution of a scalar field of azimuthal
number mz on the Kerr spacetime, in Boyer-Lindquist coordinates (t, r_*, theta) (module used by rin_check5.py).

With  Phi = e^{i mz phi} sum_l u_l(t, x) S^0_l(theta) / varpi,  varpi := (r^2 + a^2)^{1/2},  x := r_*,  S^0_l e^{i mz phi}
= sqrt(2 pi) Y_{l mz},  the wave equation  Box Phi = 0  reads

    M(x) u_tt + d(x) u_t = u_xx - V(x) u ,

    M := 1 - g (1 - C) ,   g := a^2 Delta / varpi^4 ,   C := matrix of cos^2(theta) in the basis (S^0_l),
    d := 4 i mz m a r / varpi^4 ,
    V := diag( G^2 + dG/dx + Delta l(l+1)/varpi^4 - a^2 mz^2/varpi^4 ) ,   G := r Delta / varpi^4 .

Only the harmonics with l - |mz| even (or odd) are coupled; the basis is l = l0, l0 + 2, ..., with l0 = |mz| + parity.
Space discretization: centred finite differences of order 6 on a uniform grid in x; time integration: RK4.
The boundaries are placed far enough not to influence the observer during the run (u = 0 there).
"""
import numpy as np
import kerr_qnm as kq
import kerr_excitation as ke


def r_of_x(x, a, m=1.0):
    """Inverse of the tortoise coordinate r_*(r) of Chap. 7 (vectorized Newton iteration on y = ln(r - r_+))."""
    b = np.sqrt(m * m - a * a)
    rp, rm = m + b, m - b
    eps = rp - rm
    c1, c2 = 2 * m * rp / eps, 2 * m * rm / eps
    x = np.asarray(x, dtype=float)

    def rs(y):
        return rp + np.exp(y) + c1 * (y - np.log(2 * m)) - c2 * np.log((np.exp(y) + eps) / (2 * m))
    y = np.where(x < 0, (x - rp + c2 * np.log(eps / (2 * m))) / c1 + np.log(2 * m), np.log(np.maximum(x, 1.0)))
    for _ in range(200):
        ey = np.exp(y)
        r = rp + ey
        f = rs(y) - x
        dy = -f / ((r * r + a * a) / (ey + eps))            # d r_*/dy = (r^2 + a^2) e^y / Delta
        dy = np.clip(dy, -2.0, 2.0)
        y = y + dy
        if np.max(abs(dy)) < 1e-15:
            break
    assert np.max(abs(rs(y) - x)) < 1e-11 * (1 + np.max(abs(x)))
    return rp + np.exp(y), np.exp(y) * (np.exp(y) + eps)          # r, Delta


class ScalarBL:
    def __init__(self, a, mz, nl=6, parity=0, x_min=-130.0, x_max=170.0, h=0.05, m=1.0, nb=40):
        self.a, self.mz, self.m, self.h = a, mz, m, h
        self.x = np.arange(x_min, x_max + h / 2, h)
        self.r, self.Delta = r_of_x(self.x, a, m)
        r, D = self.r, self.Delta
        w2 = r * r + a * a
        self.varpi = np.sqrt(w2)
        l0 = abs(mz) + parity
        self.ls = np.array([l0 + 2 * i for i in range(nl)])
        key = (0, mz, nb)
        if key not in kq._GAL:
            kq._GAL[key] = kq.galerkin_matrix(0, mz, nb)
        if key not in ke._SGN:
            ke._SGN[key] = ke.sign_table(0, mz, 14)
        sg = np.ones(nb)
        sg[:14] = ke._SGN[key]
        X2 = kq._GAL[key][2] * sg[:, None] * sg[None, :]
        idx = self.ls - abs(mz)
        self.C = X2[np.ix_(idx, idx)]
        g = a * a * D / w2**2
        self.g = g
        nl_ = len(self.ls)
        self.M = np.eye(nl_)[None, :, :] - g[:, None, None] * (np.eye(nl_) - self.C)[None, :, :]
        lamC, self.Q = np.linalg.eigh(np.eye(nl_) - self.C)             # M^{-1} = Q diag(1/(1 - g lam)) Q^T
        self.Minv_diag = 1.0 / (1.0 - g[:, None] * lamC[None, :])
        G = r * D / w2**2
        dG = (D / w2) * ((D + r * (2 * r - 2 * m)) / w2**2 - 4 * r * r * D / w2**3)
        self.V = (G * G + dG)[:, None] + (D / w2**2)[:, None] * (self.ls * (self.ls + 1))[None, :] - (a * a * mz * mz / w2**2)[:, None]
        self.d = (4j * mz * m * a * r / w2**2)[:, None]

    def uxx(self, u):
        h2 = self.h**2
        out = np.zeros_like(u)
        out[3:-3] = (u[:-6] / 90 - 3 * u[1:-5] / 20 + 3 * u[2:-4] / 2 - 49 * u[3:-3] / 18 + 3 * u[4:-2] / 2 - 3 * u[5:-1] / 20 + u[6:] / 90) / h2
        return out

    def rhs(self, u, p):
        f = self.uxx(u) - self.V * u - self.d * p
        return p, ((f @ self.Q) * self.Minv_diag) @ self.Q.T

    def evolve(self, u0, p0, T, cfl=0.5, x_obs=(40.0,), every=1):
        dt = cfl * self.h
        nsteps = int(round(T / dt))
        u, p = u0.astype(complex).copy(), p0.astype(complex).copy()
        iobs = [int(round((xo - self.x[0]) / self.h)) for xo in x_obs]
        ts, rec = [0.0], [u[iobs].copy()]
        for n in range(nsteps):
            k1u, k1p = self.rhs(u, p)
            k2u, k2p = self.rhs(u + dt / 2 * k1u, p + dt / 2 * k1p)
            k3u, k3p = self.rhs(u + dt / 2 * k2u, p + dt / 2 * k2p)
            k4u, k4p = self.rhs(u + dt * k3u, p + dt * k3p)
            u = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
            p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            if (n + 1) % every == 0:
                ts.append((n + 1) * dt)
                rec.append(u[iobs].copy())
        return np.array(ts), np.array(rec)          # rec[it, iobs, il]


def bump(x, xc, w, k=6):
    """Polynomial bump (1 - xi^2)^k on |xi| < 1, xi = (x - xc)/w (of class C^{k-1}, with compact support)."""
    xi = (np.asarray(x, dtype=float) - xc) / w
    return np.where(abs(xi) < 1, (1 - np.minimum(xi * xi, 1.0))**k, 0.0)
