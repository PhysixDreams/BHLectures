"""
Quasinormal frequencies of the radial equation

        f d/dr ( f dR/dr ) + ( omega^2 - f Vr(r) ) R = 0 ,     f = 1 - rH/r ,          (*)

where Vr(r) = sum_k v_k r^(-k) is a polynomial in 1/r (so that the potential of the
equation in the tortoise coordinate x is V = f Vr).  Units: rH = 2m = 1 by default.
For the Regge-Wheeler potential of spin s and degree l, Vr = l(l+1)/r^2 + (1-s^2) rH/r^3;
a perturbation  delta Vr = alpha rH^(j-2) r^(-j)  is that of the "parametrized ringdown"
formalism of Cardoso et al. (2019).

Tools:
  * R_in : Frobenius series at the horizon, normalized by R_in ~ exp(-i omega x),
           x = r + rH ln(r/rH - 1);
  * R_up : solution that is recessive along a half-line of the complex r-plane
           (Sec. 9.2 of the notes), started from its asymptotic expansion and integrated
           inwards; normalized by exp(-i k r) r^(-i nu) f^(1/2) R_up -> rH^(-i nu)
           (for the unperturbed equation k = omega, nu = omega rH and R_up ~ exp(i omega x));
  * the Wronskian in x, its zeros (quasinormal frequencies);
  * the regularized integrals  reg int F(r) R_up^2 dr  (finite part at the horizon,
    complex half-line at infinity) of Sec. 9.6.

Used by rin_check8.py.
"""
import numpy as np
from scipy.integrate import solve_ivp
from math import comb


class RadialEq:
    def __init__(self, vcoef, rH=1.0):
        """vcoef: dict {k: v_k} of the coefficients of Vr = sum v_k r^(-k)."""
        self.v = dict(vcoef)
        self.rH = rH

    def Vr(self, r):
        return sum(c * r ** (-k) for k, c in self.v.items())

    def with_pert(self, j, alpha):
        v = dict(self.v)
        v[j] = v.get(j, 0.0) + alpha * self.rH ** (j - 2)
        return RadialEq(v, self.rH)

    # ---------------------------------------------------------------- horizon
    def frobenius(self, w, N=160):
        """Coefficients a_n of R = y^rho sum a_n y^n, y = r - rH, rho = -i w rH, a_0 = 1."""
        rH = self.rH
        rho = -1j * w * rH
        # p(y) = y f'/f = rH/(rH + y);  q(y) = w^2 r^2 - y r Vr(r) = w^2 (rH+y)^2 - y sum v_k (rH+y)^(1-k)
        p = np.array([(-1.0) ** k / rH ** k for k in range(N + 1)], dtype=complex)
        q = np.zeros(N + 1, dtype=complex)
        q[0] += w * w * rH * rH
        q[1] += 2 * w * w * rH
        q[2] += w * w
        for k, c in self.v.items():
            e = 1 - k                       # (rH + y)^e = rH^e sum_n binom(e, n) (y/rH)^n
            b = 1.0
            for n in range(N):
                q[n + 1] -= c * rH ** e * b / rH ** n
                b = b * (e - n) / (n + 1)
        a = np.zeros(N + 1, dtype=complex)
        a[0] = 1.0
        for n in range(1, N + 1):
            s = 0.0
            for k in range(1, n + 1):
                s += (p[k] * (rho + n - k) + q[k]) * a[n - k]
            a[n] = -s / (n * (n + 2 * rho))
        return rho, a

    def R_in(self, w, r, N=160):
        """R_in and dR_in/dr at r (|r - rH| < rH), with R_in ~ exp(-i w x) at the horizon."""
        rH = self.rH
        rho, a = self.frobenius(w, N)
        y = r - rH
        n = np.arange(N + 1)
        S = np.sum(a * y ** n)
        dS = np.sum(a[1:] * n[1:] * y ** (n[1:] - 1))
        C = np.exp(-1j * w * rH) * rH ** (1j * w * rH)
        R = C * y ** rho * S
        dR = C * (rho * y ** (rho - 1) * S + y ** rho * dS)
        return R, dR

    # --------------------------------------------------------------- infinity
    def Q_laurent(self, w, order=40):
        """Coefficients q_0..q_order of Q = sum q_j u^j, u = 1/r, for W = f^(1/2) R, W'' + Q W = 0."""
        rH = self.rH
        P = np.polynomial.polynomial

        def trunc(c):
            c = np.asarray(c, dtype=complex)
            out = np.zeros(order + 1, dtype=complex)
            out[: min(len(c), order + 1)] = c[: order + 1]
            return out

        def mul(a, b):
            return trunc(P.polymul(a, b))

        finv = np.array([rH ** k for k in range(order + 1)], dtype=complex)      # 1/f = sum (rH u)^k
        finv2 = mul(finv, finv)
        Vr = np.zeros(order + 1, dtype=complex)
        for k, c in self.v.items():
            if k <= order:
                Vr[k] += c
        # Q = w^2/f^2 - Vr/f - (1/2)(f'/f)' - (1/4)(f'/f)^2,  f'/f = rH u^2/(1 - rH u) =: g(u)
        g = np.zeros(order + 1, dtype=complex)
        for k in range(order - 1):
            g[k + 2] = rH ** (k + 1)
        # d/dr = -u^2 d/du
        dg_du = trunc(P.polyder(g))
        dg_dr = -mul(np.array([0, 0, 1.0]), dg_du)
        Q = w * w * finv2 - mul(Vr, finv) - 0.5 * dg_dr - 0.25 * mul(g, g)
        return Q

    def asymptotic(self, w, nterms=14):
        """k, nu and the coefficients c_n of H = sum c_n/r^n (W = e^{i(k r + nu ln r)} H)."""
        Q = self.Q_laurent(w, order=nterms + 4)
        k = np.sqrt(Q[0])
        if (k * np.conj(w)).real < 0:
            k = -k
        nu = Q[1] / (2 * k)
        fj = Q.copy()
        fj[0] = 0.0
        fj[1] = 0.0
        fj[2] = Q[2] - nu * nu - 1j * nu
        c = np.zeros(nterms + 1, dtype=complex)
        c[0] = 1.0
        for n in range(1, nterms + 1):
            s = (n - 1) * (n - 2j * nu) * c[n - 1]
            for j in range(2, n + 2):
                s += fj[j] * c[n + 1 - j]
            c[n] = s / (2j * k * n)
        return k, nu, c

    def Qfun(self, w, r):
        f = 1 - self.rH / r
        fp_f = self.rH / (r * r * f)                  # f'/f
        dfp_f = -self.rH * (2 * r - self.rH) / (r * r - self.rH * r) ** 2
        return (w * w - f * self.Vr(r)) / f ** 2 - 0.5 * dfp_f - 0.25 * fp_f ** 2

    def R_up(self, w, r_m, theta=1.25, L=60.0, nterms=14, weights=(), rtol=1e-12):
        """R_up and dR_up/dr at r_m, from the recessive solution along r = r_m + sigma e^{i theta}.

        weights: list of functions F(r); returns in addition the integrals of F(r) R_up^2
        from r_m to infinity along the half-line.
        """
        rH = self.rH
        k, nu, c = self.asymptotic(w, nterms)
        e = np.exp(1j * theta)
        r1 = r_m + L * e
        n = np.arange(nterms + 1)
        H = np.sum(c / r1 ** n)
        dH = np.sum(-n * c / r1 ** (n + 1))
        ph = np.exp(1j * (k * r1 + nu * np.log(r1)))      # tiny number: factored out of the integration
        W1 = H
        dW1 = 1j * (k + nu / r1) * H + dH
        nw = len(weights)

        def rhs(sig, y):
            r = r_m + sig * e
            W, dW = y[0], y[1]
            out = [e * dW, -e * self.Qfun(w, r) * W]
            if nw:
                f = 1 - rH / r
                R2 = W * W / f
                for F in weights:
                    out.append(e * F(r) * R2)
            return out

        y0 = [W1, dW1] + [0.0j] * nw
        sol = solve_ivp(rhs, [L, 0.0], y0, method="DOP853", rtol=rtol, atol=1e-30)
        W, dW = ph * sol.y[0, -1], ph * sol.y[1, -1]
        f = 1 - rH / r_m
        norm = rH ** (-1j * nu)
        R = norm * W / np.sqrt(f)
        dR = norm * (dW / np.sqrt(f) - 0.5 * W * (rH / r_m ** 2) / f ** 1.5)
        # integrals from r_m to infinity = - (accumulated from L down to 0); tail beyond L neglected
        ints = [-norm * norm * ph * ph * sol.y[2 + i, -1] for i in range(nw)]
        return R, dR, ints

    # -------------------------------------------------------------- Wronskian
    def wronskian(self, w, r_m=None, **kw):
        """Wronskian in the tortoise coordinate: R_in dR_up/dx - dR_in/dx R_up."""
        rH = self.rH
        if r_m is None:
            r_m = 1.5 * rH
        Ri, dRi = self.R_in(w, r_m)
        Ru, dRu, _ = self.R_up(w, r_m, **kw)
        f = 1 - rH / r_m
        return f * (Ri * dRu - dRi * Ru)

    def qnm(self, w0, tol=1e-13, itmax=40, **kw):
        """Zero of the Wronskian near w0 (secant method)."""
        wa, wb = w0, w0 * (1 + 1e-5)
        Fa, Fb = self.wronskian(wa, **kw), self.wronskian(wb, **kw)
        for _ in range(itmax):
            wc = wb - Fb * (wb - wa) / (Fb - Fa)
            if abs(wc - wb) < tol * abs(wc):
                return wc
            wa, Fa = wb, Fb
            wb, Fb = wc, self.wronskian(wc, **kw)
        raise RuntimeError("no convergence")

    # ---------------------------------------------------- regularized integrals
    def reg_integrals(self, w, weights_series, weights_fun, r_m=None, N=160, **kw):
        """reg int_{rH}^{infinity} F(r) R_up^2 dr for a quasinormal frequency w.

        Each weight is given twice: weights_series[i](y_series_order) -> array of the Taylor
        coefficients G_n of  G(y) := y^p F(rH + y)  around y = 0, together with the integer p
        (returned as (p, coefficients)), and weights_fun[i](r) = F(r).
        The horizon part is the finite part computed from the Frobenius series of R_in = A_out R_up.
        Returns (A_out, [integrals]).
        """
        rH = self.rH
        if r_m is None:
            r_m = 1.5 * rH
        rho, a = self.frobenius(w, N)
        C = np.exp(-1j * w * rH) * rH ** (1j * w * rH)
        Ri, dRi = self.R_in(w, r_m, N)
        Ru, dRu, ints = self.R_up(w, r_m, weights=list(weights_fun), **kw)
        A_out = Ri / Ru
        varrho = r_m - rH
        S2 = np.polynomial.polynomial.polymul(a, a)[: N + 1]
        res = []
        for (p, G), outer in zip(weights_series, ints):
            G = np.asarray(G, dtype=complex)[: N + 1]
            Fser = np.polynomial.polynomial.polymul(S2, G)[: N + 1]
            beta = 2 * rho - p
            n = np.arange(N + 1)
            fp = C * C * np.sum(Fser * varrho ** (beta + n + 1) / (beta + n + 1))
            res.append(fp / A_out ** 2 + outer)
        return A_out, res


def regge_wheeler(ell, s, rH=1.0):
    return RadialEq({2: ell * (ell + 1.0), 3: (1.0 - s * s) * rH}, rH)


def series_power(j, rH, N):
    """Taylor coefficients in y of (rH + y)^(-j)."""
    out = np.zeros(N + 1, dtype=complex)
    b = 1.0
    for n in range(N + 1):
        out[n] = rH ** (-j) * b / rH ** n
        b = b * (-j - n) / (n + 1)
    return out
