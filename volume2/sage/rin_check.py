#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume 2, Chapter 9 (rin), Section "Quasinormal modes of the Kerr black hole: definition and first properties": checks.

 A. symbolic checks (SymPy): normal form W'' + Q W = 0 of the radial Teukolsky equation and its expansion at infinity;
    comparison functions e^{+-i p}; equation for H; recurrence for the coefficients c_n of the asymptotic expansion;
    symmetries of the radial and angular equations; tortoise coordinate at infinity; operators D_0^+-;
 B. numerical checks (mpmath, module kerr_qnm.py):
    B1  R^up does not depend on the half-line; it is the decaying solution for Im(omega) > 0 and the outgoing solution of
        Chap. 7 for real omega (comparison with the asymptotic series on the real axis and with B^inc of teu_radial.py);
    B2  asymptotic expansion of H to the order N in a sector;
    B3  quasinormal frequencies from the definition; comparison with Leaver's continued fraction for the Regge-Wheeler
        equation (Chap. 4) at a = 0;
    B4  mirror symmetry (omega, m, A) -> (-conj(omega), -m, conj(A));
    B5  s <-> -s: same frequencies, A_{-s} = A_s + 2s  (s = 2 and s = 1);  s = 2 at a = 0: algebraically special frequency;
    B6  angular eigenvalue near c = 0:  dA/dc = -2 s^2 m / (l(l+1));  dD/dA = int S_- S_+ ;
    B7  slow rotation: omega_{l m n}(a) = omega_{l n} + a m varpi_1 + O(a^2), omega_{l,-m,n}(a) = omega_{l m n}(-a);
    B8  exceptional frequencies of the horizon;
    B9  trajectories of the five frequencies omega_{2 m 0} for a/m = 0..0.5 (figure).

Run:  python3 rin_check.py        (about 8 min)
     (B9 writes the figure data Notes2/gen/rin_splitting_fig.tex)
"""
import sys
import time
import sympy as sp
import mpmath as mp
import numpy as np
import kerr_qnm as kq

T0 = time.time()
j = mp.mpc(0, 1)

# ---------------------------------------------------------------------------------------------------------------------
print("A. symbolic checks")
r, m, a, w, lam, nu = sp.symbols('r m a omega lambda nu')
mz = sp.Symbol('m_z')
I = sp.I
Dl = r**2 - 2 * m * r + a**2
K = (r**2 + a**2) * w - a * mz


def calV(s):
    return (K**2 - 2 * I * s * (r - m) * K) / Dl + 4 * I * s * w * r - lam


def Qf(s):
    return (K**2 - 2 * I * s * (r - m) * K) / Dl**2 + (4 * I * s * w * r - lam - s - 1) / Dl + (1 - s**2) * (r - m)**2 / Dl**2


# A1. normal form: with R = Delta^{-(s+1)/2} W,  Delta R'' + (s+1) Delta' R' + calV R = Delta^{(1-s)/2} (W'' + Q W)
Wf = sp.Function('W')(r)
D_ = sp.Symbol('D', positive=True)
for s in (-2, -1, 0, 1, 2):
    R_ = Dl**sp.Rational(-(s + 1), 2) * Wf
    lhs = Dl * sp.diff(R_, r, 2) + (s + 1) * sp.diff(Dl, r) * sp.diff(R_, r) + calV(s) * R_
    rhs = Dl**sp.Rational(1 - s, 2) * (sp.diff(Wf, r, 2) + Qf(s) * Wf)
    assert sp.simplify(sp.powsimp(sp.expand((lhs - rhs) / Dl**sp.Rational(1 - s, 2)))) == 0
print("   A1. R = Delta^{-(s+1)/2} W  =>  W'' + Q W = 0 with the stated Q (s = -2..2): OK")

# A2. expansion of Q at infinity: Q = omega^2 + 2 omega nu / r + q_2 / r^2 + O(1/r^3),  nu = 2 m omega + i s
z = sp.Symbol('z')
s_ = sp.Symbol('s')
Qs = Qf(s_).subs(r, 1 / z)
ser = sp.series(sp.together(Qs), z, 0, 4).removeO()
q0, q1, q2 = [sp.simplify(ser.coeff(z, i_)) for i_ in range(3)]
assert sp.simplify(q0 - w**2) == 0 and sp.simplify(q1 - 2 * w * (2 * m * w + I * s_)) == 0
q2_text = (12 * m**2 * w**2 + 2 * I * s_ * m * w - 2 * a * mz * w - lam - s_**2 - s_)
assert sp.simplify(q2 - q2_text) == 0
print("   A2. Q = omega^2 + 2 omega (2 m omega + i s)/r + [12 m^2 omega^2 + 2 i s m omega - 2 a m_z omega - lambda - s(s+1)]/r^2 + ...: OK")

# A3. comparison functions and equation for H
pp = w * r + nu * sp.log(r)
for sg in (1, -1):
    wpm = sp.exp(sg * I * pp)
    assert sp.simplify((sp.diff(wpm, r, 2) + (w**2 + 2 * w * nu / r + (nu**2 + sg * I * nu) / r**2) * wpm) / wpm) == 0
Hf = sp.Function('H')(r)
Ff = sp.Function('F')(r)
Qgen = w**2 + 2 * w * nu / r + (nu**2 + I * nu) / r**2 + Ff
Wg = sp.exp(I * pp) * Hf
assert sp.simplify((sp.diff(Wg, r, 2) + Qgen * Wg) / sp.exp(I * pp) - (sp.diff(Hf, r, 2) + 2 * I * sp.diff(pp, r) * sp.diff(Hf, r) + Ff * Hf)) == 0
assert sp.simplify(sp.diff(sp.exp(2 * I * pp) * sp.diff(Hf, r), r) - sp.exp(2 * I * pp) * (sp.diff(Hf, r, 2) + 2 * I * sp.diff(pp, r) * sp.diff(Hf, r))) == 0
print("   A3. (e^{+-ip})'' + [omega^2 + 2 omega nu/r + (nu^2 +- i nu)/r^2] e^{+-ip} = 0;  H'' + 2 i p' H' + F H = 0: OK")

# A4. recurrence  2 i omega n c_n = (n-1)(n - 2 i nu) c_{n-1} + sum_{j=2}^{n+1} f_j c_{n+1-j}
NN = 6
fs = sp.symbols('f2:%d' % (NN + 3))
fdict = {jj + 2: fs[jj] for jj in range(len(fs))}
cs = [sp.Integer(1)]
for n in range(1, NN):
    cs.append(sp.expand(((n - 1) * (n - 2 * I * nu) * cs[n - 1] + sum(fdict[jj] * cs[n + 1 - jj] for jj in range(2, n + 2))) / (2 * I * w * n)))
hN = sum(cs[n] * z**n for n in range(NN))
Fz = sum(fdict[jj] * z**jj for jj in fdict)
# d/dr = -z^2 d/dz
d1 = -z**2 * sp.diff(hN, z)
d2 = -z**2 * sp.diff(d1, z)
EN = sp.expand(d2 + 2 * I * (w + nu * z) * d1 + Fz * hN)
for i_ in range(0, NN + 1):
    assert sp.simplify(EN.coeff(z, i_)) == 0, i_
assert sp.simplify(EN.coeff(z, NN + 1)) != 0
assert sp.simplify(cs[1] - fs[0] / (2 * I * w)) == 0
print("   A4. recurrence for c_n: the residual of h_N is O(r^{-N-1}) (N = %d);  c_1 = f_2/(2 i omega): OK" % NN)

# A5. symmetries.  (i) conj Q(r; omega, m_z, lambda) = Q(conj r; -conj omega, -m_z, conj lambda)   (real a, m, integer s)
ar, mr = sp.symbols('a m', real=True)
mzr = sp.Symbol('m_z', real=True)
for s in (-2, 1):
    Qc = Qf(s).subs({a: ar, m: mr, mz: mzr})
    lhs = sp.conjugate(Qc)
    rhs = Qc.subs({w: -sp.conjugate(w), lam: sp.conjugate(lam), mzr: -mzr, r: sp.conjugate(r)}, simultaneous=True)
    vals = {w: sp.Rational(3, 7) - sp.Rational(2, 9) * I, lam: 2 + sp.Rational(1, 3) * I, r: 5 + 2 * I, ar: sp.Rational(3, 5), mr: 1, mzr: 2}
    assert abs(sp.N((lhs - rhs).subs(vals), 30)) < 1e-25
#     (ii) (a, m_z) -> (-a, -m_z) leaves Q invariant;  (iii) angular equation
assert sp.simplify(Qf(s_) - Qf(s_).subs({a: -a, mz: -mz}, simultaneous=True)) == 0
x, c, A = sp.symbols('x c A')
ang = lambda s, mm, cc, AA, xx: cc**2 * xx**2 - 2 * cc * s * xx - (mm + s * xx)**2 / (1 - xx**2) + s + AA
assert sp.simplify(ang(s_, mz, c, A, -x) - ang(s_, -mz, -c, A, x)) == 0                      # S(-x): (s, -m, -c, A)
assert sp.simplify(ang(s_, mz, c, A, -x) - ang(-s_, mz, c, A + 2 * s_, x)) == 0              # S(-x): (-s, m, c, A + 2s)
print("   A5. symmetries of the radial and angular equations: OK")

# A6. tortoise coordinate at infinity and the operators D_0^+-
rp_, rm_ = sp.symbols('r_p r_m', positive=True)
rs = r + (rp_ + rm_) * rp_ / (rp_ - rm_) * sp.log((r - rp_) / (rp_ + rm_)) - (rp_ + rm_) * rm_ / (rp_ - rm_) * sp.log((r - rm_) / (rp_ + rm_))   # 2m = r_+ + r_-
lim = sp.limit(rs - r - (rp_ + rm_) * sp.log(r / (rp_ + rm_)), r, sp.oo)
assert lim == 0
varpi = sp.Function('varpi')(r)
Rf = sp.Function('R')(r)
for sg in (1, -1):
    assert sp.simplify(sp.exp(sg * I * varpi) * sp.diff(sp.exp(-sg * I * varpi) * Rf, r) - (sp.diff(Rf, r) - sg * I * sp.diff(varpi, r) * Rf)) == 0
print("   A6. r_* = r + 2m ln(r/2m) + o(1);  D_0^+- = e^{+-i varpi} d/dr e^{-+i varpi}: OK")

# ---------------------------------------------------------------------------------------------------------------------
print("B. numerical checks")
mp.mp.dps = 32
a7 = mp.mpf('0.7')

# B1. independence of the half-line
worst = 0
for (s, wv, lv, mzv) in ((-2, mp.mpc('0.5', '-0.1'), mp.mpc('3', '0.2'), 2), (-2, mp.mpc('-0.45', '-0.2'), mp.mpc('2.5', '-0.3'), -1),
                         (0, mp.mpc('0.3', '-0.35'), mp.mpc('1.7', '0.4'), 1), (2, mp.mpc('0.6', '-0.05'), mp.mpc('-1', '0.1'), 2),
                         (1, mp.mpc('0.4', '0.15'), mp.mpc('2', '0'), 0), (-2, mp.mpc('0.4', '0'), mp.mpc('3.1', '0'), 2), (-1, mp.mpc('-0.3', '0'), mp.mpc('1.5', '0'), 1)):
    eq = kq.RadialC(s, 1, a7, wv, mzv, lv)
    lo, hi = eq.admissible()
    rc = eq.rp + 2
    vals = []
    for fr in ('0.15', '0.5', '0.85'):
        Ru, dRu = eq.up_at(rc, lo + mp.mpf(fr) * (hi - lo))
        vals.append((Ru, dRu))
    dev = max(abs(v[0] / vals[0][0] - 1) + abs(v[1] / vals[0][1] - 1) for v in vals[1:])
    worst = max(worst, dev)
    assert dev < mp.mpf(10)**(-22), (s, wv, dev)
    if mp.im(wv) >= 0:
        # real axis: asymptotic series of the outgoing (decaying if Im omega > 0) solution, continued along the real axis
        rfar = mp.mpf(400)
        Ro, dRo = eq.infinity_series(+1, rfar)
        Ro, dRo = eq.path(rfar, Ro, dRo, rc)
        dev = abs(Ro / vals[0][0] - 1) + abs(dRo / vals[0][1] - 1)
        assert dev < mp.mpf(10)**(-20), (s, wv, dev)
        worst = max(worst, dev)
print("   B1. R^up independent of the half-line (7 cases, 3 directions each); real-axis outgoing solution recovered for Im(omega) >= 0: max deviation %s" % mp.nstr(worst, 3))

# B1'. real frequency: Wronskian = 2 i omega B^inc, with B^inc computed on the real axis by teu_radial.py
from teu_radial import Radial
mp.mp.dps = 60                                   # the real-axis integration of teu_radial.py uses long Taylor steps
for (s, wv, lv, mzv) in ((-2, '0.4', '3.1', 2), (0, '0.25', '2.3', 1)):
    eqr = Radial(s, 1, a7, mp.mpf(wv), mzv, mp.mpf(lv))
    Binc = eqr.amplitudes()[0]
    Wc = kq.RadialC(s, 1, a7, mp.mpf(wv), mzv, mp.mpf(lv)).wronskian()
    assert abs(Wc / (2 * j * mp.mpf(wv) * Binc) - 1) < mp.mpf(10)**(-35)
mp.mp.dps = 32
print("   B1'. real omega: Delta^{s+1} Wr[R^in, R^up] = 2 i omega B^inc (B^inc from the real-axis computation of Chap. 7): OK")

# B2. asymptotic expansion of H in the sector
s, wv, lv, mzv = -2, mp.mpc('0.5', '-0.1'), mp.mpc('3', '0.2'), 2
eq = kq.RadialC(s, 1, a7, wv, mzv, lv)
nuv = 2 * wv + j * s


def Qnum(rr):
    Dv = rr**2 - 2 * rr + a7**2
    Kv = (rr**2 + a7**2) * wv - a7 * mzv
    return (Kv**2 - 2 * j * s * (rr - 1) * Kv) / Dv**2 + (4 * j * s * wv * rr - lv - s - 1) / Dv + (1 - s**2) * (rr - 1)**2 / Dv**2


Fnum = lambda zz: Qnum(1 / zz) - wv**2 - 2 * wv * nuv * zz - (nuv**2 + j * nuv) * zz**2 if zz != 0 else mp.mpc(0)
mp.mp.dps = 60
ftay = mp.taylor(Fnum, mp.mpf('1e-30'), 9, radius=mp.mpf('0.05'))          # coefficients f_0..f_9 (f_0 = f_1 = 0)
mp.mp.dps = 32
assert abs(ftay[0]) < 1e-20 and abs(ftay[1]) < 1e-20
q2v = 12 * wv**2 + 2 * j * s * wv - 2 * a7 * mzv * wv - lv - s * (s + 1)
assert abs(ftay[2] - (q2v - nuv**2 - j * nuv)) < 1e-18
cn = [mp.mpc(1)]
for n in range(1, 8):
    cn.append(((n - 1) * (n - 2 * j * nuv) * cn[n - 1] + sum(ftay[jj] * cn[n + 1 - jj] for jj in range(2, n + 2))) / (2 * j * wv * n))
lo, hi = eq.admissible()
th = (lo + hi) / 2
rc = eq.rp + 2


def Hval(rr):
    """H = e^{-ip} Delta^{(s+1)/2} (2m)^{2 i m omega} R^up at the complex point rr of the half-line."""
    far = rc + 300 * mp.exp(j * th)
    Ru, dRu = eq.infinity_series(+1, far)
    Ru, dRu = eq.path(far, Ru, dRu, rr)
    Dv = rr**2 - 2 * rr + a7**2
    sq = rr * mp.sqrt(Dv / rr**2)                         # determination of Delta^{1/2} equivalent to r
    return mp.exp(-j * (wv * rr + nuv * mp.log(rr))) * sq**(s + 1) * 2**(2 * j * wv) * Ru


pts = [rc + sg * mp.exp(j * th) for sg in (20, 40, 80)]
Hs = [Hval(p_) for p_ in pts]
for N in range(1, 6):
    errs = [abs(Hs[i_] - sum(cn[n] * pts[i_]**(-n) for n in range(N))) * abs(pts[i_])**N for i_ in range(3)]
    assert abs(errs[2] / abs(cn[N]) - 1) < 0.25 and abs(errs[1] / abs(cn[N]) - 1) < 0.5, (N, errs, abs(cn[N]))
print("   B2. |H - sum_{n<N} c_n r^{-n}| |r|^N -> |c_N| on a half-line of the sector (N = 1..5, |r| = 20, 40, 80): OK;  c_1 = %s" % mp.nstr(cn[1], 8))

# B3. quasinormal frequencies from the definition
QN = {}


def solve(s, l, mzv, av, w0):
    key = (s, l, mzv, mp.nstr(av, 12))
    wq, Aq = kq.qnm(s, l, mzv, av, w0)
    QN[key] = (wq, Aq)
    return wq, Aq


w220_0, _ = solve(-2, 2, 2, mp.mpf(0), mp.mpc('0.3737', '-0.0890'))
w330_0, _ = solve(-2, 3, 3, mp.mpf(0), mp.mpc('0.5994', '-0.0927'))
w220, A220 = solve(-2, 2, 2, a7, mp.mpc('0.5326', '-0.0808'))
assert abs(w220_0 - mp.mpc('0.37367168441804', '-0.08896231568894')) < 1e-13
assert abs(w330_0 - mp.mpc('0.59944328843749', '-0.09270304794495')) < 1e-12
assert abs(w220 - mp.mpc('0.5326002436', '-0.0807928732')) < 2e-10


def leaver_RW(wv, l, s=2, ninv=0, depth=4000):
    """Leaver's continued fraction for the Regge-Wheeler equation (coefficients of Chap. 4), m = 1."""
    rho = -2 * j * wv
    al = lambda k: (k + 1) * (k + 2 * rho + 1)
    be = lambda k: -(2 * k**2 + (8 * rho + 2) * k + 8 * rho**2 + 4 * rho + l * (l + 1) + 1 - s**2)
    ga = lambda k: (k + 2 * rho)**2 - s**2
    tail = mp.mpc(0)
    for k in range(depth, ninv, -1):
        tail = al(k - 1) * ga(k) / (be(k) - tail)
    return be(0) - tail


for (l, wt) in ((2, w220_0), (3, w330_0)):
    wl = mp.findroot(lambda ww: leaver_RW(ww, l), (wt * (1 + mp.mpf('1e-3')), wt * (1 - mp.mpf('1e-3'))), solver='secant', tol=mp.mpf(10)**(-22))
    assert abs(wl - wt) < mp.mpf(10)**(-9), (l, wl, wt)               # the truncated continued fraction limits the accuracy
print("   B3. m omega_220 = %s (a = 0), %s (a = 0.7 m); a = 0: agreement with the Regge-Wheeler continued fraction of Chap. 4 (l = 2, 3): OK"
      % (mp.nstr(w220_0, 12), mp.nstr(w220, 12)))
sys.stdout.flush()

# B4. mirror symmetry
wm, Am = solve(-2, 2, -2, a7, -mp.conj(w220) * (1 + mp.mpf('1e-3')))
assert abs(wm + mp.conj(w220)) < mp.mpf(10)**(-16) and abs(Am - mp.conj(A220)) < mp.mpf(10)**(-14)
w2m20, A2m20 = solve(-2, 2, -2, a7, mp.mpc('0.3133', '-0.0906'))            # counter-rotating mode
wmm, Amm = solve(-2, 2, 2, a7, -mp.conj(w2m20) * (1 - mp.mpf('1e-3')))
assert abs(wmm + mp.conj(w2m20)) < mp.mpf(10)**(-16) and abs(Amm - mp.conj(A2m20)) < mp.mpf(10)**(-14) and mp.re(w2m20) > 0
print("   B4. mirror symmetry: (-conj(omega), conj(A)) is a quasinormal pair for -m_z (two cases); m omega_{2,-2,0}(0.7) = %s: OK" % mp.nstr(w2m20, 10))
sys.stdout.flush()

# B5. s <-> -s
wp2, Ap2 = solve(2, 2, 2, a7, w220 * (1 + mp.mpf('1e-3')))
assert abs(wp2 - w220) < mp.mpf(10)**(-16) and abs(Ap2 - (A220 - 4)) < mp.mpf(10)**(-14)
wm1, Am1 = solve(-1, 1, 1, a7, mp.mpc('0.31', '-0.09'))
wp1, Ap1 = solve(1, 1, 1, a7, wm1 * (1 + mp.mpf('1e-3')))
assert abs(wp1 - wm1) < mp.mpf(10)**(-16) and abs(Ap1 - (Am1 - 2)) < mp.mpf(10)**(-14)
w0s, A0s = solve(0, 1, 1, a7, mp.mpc('0.35', '-0.09'))
lb = A220 - 2 * a7 * 2 * w220 + (a7 * w220)**2
Cst = lb**2 * (lb + 2)**2 - 8 * lb * (a7 * w220 * (a7 * w220 - 2) * (5 * lb + 6) - 12 * (a7 * w220)**2) + 144 * (a7 * w220)**2 * (a7 * w220 - 2)**2 + 144 * w220**2
assert abs(Cst) > 1
print("   B5. s = 2 and s = -2 (resp. 1 and -1) have the same frequency, A_{-s} = A_s + 2s; Starobinsky constant at omega_220: |C| = %s; m omega (s=-1, l=m=1) = %s, (s=0, l=m=1) = %s: OK"
      % (mp.nstr(abs(Cst), 5), mp.nstr(wm1, 10), mp.nstr(w0s, 10)))
sys.stdout.flush()

# B6. angular eigenvalue near c = 0
for (s, l, mzv) in ((-2, 2, 2), (-2, 3, -1), (1, 2, 1), (0, 2, 1), (-2, 2, 0)):
    cc = mp.mpc('1e-5', '2e-5')
    Ap = kq.angular_eig(s, l, mzv, cc)
    Am_ = kq.angular_eig(s, l, mzv, -cc)
    der = (Ap - Am_) / (2 * cc)
    assert abs(der - (-2 * mp.mpf(s)**2 * mzv / (l * (l + 1)))) < mp.mpf(10)**(-8), (s, l, mzv, der)


def ang_sol(s, mzv, cc, AA, x0, side, nt=120):
    """Solution of the angular equation bounded at x = side (+1 or -1), normalized as (1 -+ x)^{k} (1 + ...), and its derivative at x0
    (Frobenius series in y = 1 -+ x; the equation multiplied by (1 - x^2) has polynomial coefficients)."""
    kk = mp.mpf(abs(mzv + side * s)) / 2
    # in terms of y: x = side (1 - y); (1-x^2) = y (2 - y);  equation: y(2-y) S_yy + 2(1-y) S_y + [q + A] S = 0 with
    # (1-x^2)(q + A) = (c^2 x^2 - 2 c s x + s + A) y (2-y) - (m + s x)^2
    y = sp.Symbol('y')
    xs = side * (1 - y)
    P0 = sp.Poly(sp.expand((sp.Symbol('c')**2 * xs**2 - 2 * sp.Symbol('c') * s * xs + s + sp.Symbol('A')) * y * (2 - y) - (mzv + s * xs)**2), y)
    c0 = [mp.mpc(complex(sp.N(co.subs({sp.Symbol('c'): complex(cc), sp.Symbol('A'): complex(AA)}), 30))) for co in reversed(P0.all_coeffs())]
    c0 = [mp.mpc(sp.re(sp.N(co.subs({sp.Symbol('c'): sp.Float(str(mp.re(cc)), 40) + sp.I * sp.Float(str(mp.im(cc)), 40),
                                      sp.Symbol('A'): sp.Float(str(mp.re(AA)), 40) + sp.I * sp.Float(str(mp.im(AA)), 40)}), 40)),
                 sp.im(sp.N(co.subs({sp.Symbol('c'): sp.Float(str(mp.re(cc)), 40) + sp.I * sp.Float(str(mp.im(cc)), 40),
                                      sp.Symbol('A'): sp.Float(str(mp.re(AA)), 40) + sp.I * sp.Float(str(mp.im(AA)), 40)}), 40))) for co in reversed(P0.all_coeffs())]
    # y^2 (2-y)^2 S'' + 2 (1-y) y (2-y) S' + P0 S = 0
    p2 = [0, 0, 4, -4, 1]
    p1 = [0, 4, -6, 2]
    f = [mp.mpc(1)]
    for n in range(1, nt):
        acc = mp.mpc(0)
        for jj in range(2, 5):
            i_ = n - (jj - 2)
            if 0 <= i_ < n:
                acc += p2[jj] * (kk + i_) * (kk + i_ - 1) * f[i_]
        for jj in range(1, 4):
            i_ = n - (jj - 1)
            if 0 <= i_ < n:
                acc += p1[jj] * (kk + i_) * f[i_]
        for jj in range(len(c0)):
            i_ = n - jj
            if 0 <= i_ < n:
                acc += c0[jj] * f[i_]
        ind = 4 * (kk + n) * (kk + n - 1) + 4 * (kk + n) + c0[0]
        f.append(-acc / ind)
    yv = 1 - side * x0
    S = sum(fn * yv**(kk + n) for n, fn in enumerate(f))
    dS = -side * sum((kk + n) * fn * yv**(kk + n - 1) for n, fn in enumerate(f))
    return S, dS


def Dang(s, mzv, cc, AA):
    (Sm, dSm), (Sp, dSp) = ang_sol(s, mzv, cc, AA, mp.mpf(0), -1), ang_sol(s, mzv, cc, AA, mp.mpf(0), +1)
    return Sm * dSp - Sp * dSm                         # (1 - x^2) = 1 at x = 0


s, l, mzv = -2, 2, 2
cq = a7 * w220
assert abs(Dang(s, mzv, cq, A220)) < mp.mpf(10)**(-20) and abs(Dang(s, mzv, cq, A220 + mp.mpf('0.3'))) > mp.mpf(10)**(-3)
dA = mp.mpf('1e-8')
dD = (Dang(s, mzv, cq, A220 + dA) - Dang(s, mzv, cq, A220 - dA)) / (2 * dA)
# int_{-1}^{1} S_- S_+ dx, with S_- on [-1, 0] and S_+ = kappa_0 S_- ; both series converge on |y| < 2
integ = mp.quad(lambda xx: ang_sol(s, mzv, cq, A220, xx, -1)[0] * ang_sol(s, mzv, cq, A220, xx, +1)[0], [-1, -0.5, 0, 0.5, 1])
assert abs(dD / integ - 1) < mp.mpf(10)**(-7), (dD, integ)
print("   B6. dA/dc(0) = -2 s^2 m_z/(l(l+1)) (5 cases);  D(c, A) = 0 at the eigenvalue and dD/dA = int S_- S_+ dx (complex c = a omega_220): OK")
sys.stdout.flush()

# B7. slow rotation
da = mp.mpf('0.002')
der = {}
for mzv in (2, 1, 0, -1, -2):
    wp_, _ = kq.qnm(-2, 2, mzv, da, w220_0)
    wm_, _ = kq.qnm(-2, 2, mzv, -da, w220_0)
    der[mzv] = ((wp_ - wm_) / (2 * da), (wp_ + wm_ - 2 * w220_0) / da**2, wp_, wm_)
varpi1 = der[2][0] / 2
for mzv in (2, 1, -1, -2):
    assert abs(der[mzv][0] - mzv * varpi1) < mp.mpf(10)**(-6), (mzv, der[mzv][0], varpi1)       # O(a^2) error of the centred difference
assert abs(der[0][0]) < mp.mpf(10)**(-12)
for mzv in (1, 2):
    assert abs(der[mzv][2] - der[-mzv][3]) < mp.mpf(10)**(-17) and abs(der[mzv][3] - der[-mzv][2]) < mp.mpf(10)**(-17)
print("   B7. slow rotation (s = -2, l = 2, n = 0): d(m omega)/d(a/m) = m_z x (%s) for m_z = -2..2; omega_{l,-m}(a) = omega_{l m}(-a): OK" % mp.nstr(varpi1, 8))
print("       second-order coefficients (1/2) d^2(m omega)/d(a/m)^2: " + ", ".join("m_z=%d: %s" % (mzv, mp.nstr(der[mzv][1] / 2, 5)) for mzv in (0, 1, 2)))
sys.stdout.flush()

# B8. exceptional frequencies: s + 2 i q = N; the Frobenius coefficient f_N of the exponent -s - i q has a simple pole there
s, mzv, N = -2, 2, 1
eq0 = kq.RadialC(s, 1, a7, 1, mzv, 0)
wexc = mzv * a7 / (2 * eq0.rp) - j * eq0.kap * (N - s)
eq1 = kq.RadialC(s, 1, a7, wexc, mzv, mp.mpc(3, 0.2))
assert abs(s + 2 * j * eq1.q - N) < mp.mpf(10)**(-25)
vals = []
for dw in (mp.mpf('1e-6'), mp.mpf('1e-7')):
    eqd = kq.RadialC(s, 1, a7, wexc + dw, mzv, mp.mpc(3, 0.2))
    Rv, _ = eqd.frobenius(-s - j * eqd.q, eqd.eps / 4, nt=3)       # 1 + f_1 x + f_2 x^2
    Rv1, _ = eqd.frobenius(-s - j * eqd.q, eqd.eps / 4, nt=2)
    fN = (Rv - Rv1) / (eqd.eps / 4)**(-s - j * eqd.q + 2) if N == 2 else (Rv1 - (eqd.eps / 4)**(-s - j * eqd.q)) / (eqd.eps / 4)**(-s - j * eqd.q + 1)
    vals.append(fN * dw)
assert abs(vals[0] / vals[1] - 1) < 1e-4 and abs(vals[0]) > 1e-3
print("   B8. exceptional frequency m_z Omega_H - i kappa (N - s) (N = 1, s = -2): the coefficient f_N of R^{H,in} has a simple pole: OK")

# B9. figure: splitting of the fundamental quadrupolar mode (a/m = 0 .. 0.5), written to Notes2/gen/rin_splitting_fig.tex
import os
avals = [mp.mpf(i_) / 20 for i_ in range(0, 11)]
traj = {}
for mzv in (-2, -1, 0, 1, 2):
    wq = w220_0
    traj[mzv] = [wq]
    for av in avals[1:]:
        guess = wq + (traj[mzv][-1] - traj[mzv][-2] if len(traj[mzv]) > 1 else mzv * varpi1 * av)
        wq, _ = kq.qnm(-2, 2, mzv, av, guess)
        traj[mzv].append(wq)
    # consistency with the expansion to second order at a = 0.1 m
    w2 = w220_0 + mzv * varpi1 * avals[2] + der[mzv][1] / 2 * avals[2]**2
    assert abs(traj[mzv][2] - w2) < 1.5e-4, (mzv, traj[mzv][2], w2)          # third-order terms
assert abs(traj[2][10] - mp.mpc('0.464123', '-0.085639')) < 2e-6            # value of the literature for a = 0.5 m
gen = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Notes2', 'gen', 'rin_splitting_fig.tex')
cols = {-2: 'blue', -1: 'blue!60!green', 0: 'black', 1: 'orange!90!black', 2: 'red'}
with open(gen, 'w') as fh:
    for mzv in (-2, -1, 0, 1, 2):
        fh.write("\\draw[thick, %s] plot[smooth] coordinates {%s};\n" % (cols[mzv], " ".join("(%.6f,%.6f)" % (float(mp.re(w_)), float(mp.im(w_))) for w_ in traj[mzv])))
        for i_ in (2, 4, 6, 8, 10):
            fh.write("\\node[circle, fill=%s, inner sep=1.1pt] at (%.6f,%.6f) {};\n" % (cols[mzv], float(mp.re(traj[mzv][i_])), float(mp.im(traj[mzv][i_]))))
        fh.write("\\node[%s, above] at (%.6f,%.6f) {\\small $%d$};\n" % (cols[mzv], float(mp.re(traj[mzv][10])), float(mp.im(traj[mzv][10])) + 0.0001, mzv))
    fh.write("\\node[circle, fill=black, inner sep=1.4pt] at (%.6f,%.6f) {};\n" % (float(mp.re(w220_0)), float(mp.im(w220_0))))
print("   B9. trajectories of omega_{2 m 0} for a/m = 0..0.5 (figure written); second-order expansion reproduces a = 0.1 m to 1.5e-4;")
print("       a = 0.5 m: " + ", ".join("m_z=%d: %s" % (mzv, mp.nstr(traj[mzv][10], 8)) for mzv in (-2, -1, 0, 1, 2)))

for key in sorted(QN):
    print("      QN pair %s: m omega = %s, A = %s" % (key, mp.nstr(QN[key][0], 14), mp.nstr(QN[key][1], 12)))
assert all(mp.im(v[0]) < 0 for v in QN.values())
print("ALL CHECKS PASSED  (%.0f s)" % (time.time() - T0))
