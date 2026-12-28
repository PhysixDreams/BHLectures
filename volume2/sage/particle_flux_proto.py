#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROTOTYPE (Session 52, 29 Dec 2026) -- to be superseded by the code of Sec. 10.8 (a particle on a circular orbit).

Feasibility test for the plan of Sec. 10.8: gravitational energy fluxes of a particle of mass mu on a circular orbit of the
Schwarzschild black hole (m = 1), at infinity and through the horizon, computed
  - from the formula (e:rec:Z_integral) of Sec. 10.3 (amplitudes as integrals over the energy-momentum tensor), applied to
    the Dirac distribution of the particle (operators D_n^+, L_n^+ applied symbolically, then evaluated on the orbit),
  - with the radial functions of teu_radial.py (R^in, R^up, B^inc; 40 digits) and the spin-weighted spherical harmonics,
  - P_infinity = |Z^infty|^2/(2 omega^2) per (l, m), doubled for (l, -m)  [Eq. (e:rec:power_Z)],
  - P_horizon = alpha |Z^H|^2/(2 omega^2) with the coefficient alpha of Teukolsky & Press (1974), NOT yet derived in the book.

Results obtained (units mu^2/m^2):
  r0 = 10 m: (l,m) = (2,2): 5.36879547910211e-5; (2,1): 1.93160935115669e-7 [= value of Fujita & Tagoshi quoted in
             Berndtson's thesis, Table 8.3, to 15 digits]; (3,3): 6.42608275624723e-6; (4,4): 9.53960039485195e-7;
  r0 = 6 m, l <= 8: infinity 9.3718053e-4 (the tail l > 8 adds about 9e-8: 9.37270411e-4 in Berndtson's Table 8.2),
             horizon 3.06894559037e-6 (3.06894559e-6 in the same table).

Usage: python3 particle_flux_proto.py r0 lmax        (about 1 s per mode)
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmath as mp, sympy as sp
import teu_radial as tr
mp.mp.dps=40
T0=time.time()
def Rin_at(eq, r_target):
    x0=eq.eps/4
    (R,dR),_=eq.horizon_basis(x0)
    r0=eq.rp+x0
    while r0<r_target:
        r1=min(r_target,r0+(r0-eq.rp)/2)
        R,dR=eq.taylor_step(r0,R,dR,r1); r0=r1
    return R,dR
def Rup_at(eq, r_target, rmax=None):
    if rmax is None: rmax=90/abs(eq.w)
    R,dR=eq.infinity_series(+1,rmax); r0=rmax
    while r0>r_target:
        r1=max(r_target,r0-(r0-eq.rp)/2)
        R,dR=eq.taylor_step(r0,R,dR,r1); r0=r1
    return R,dR
# symbolic integrand at (r0, pi/2) for a = 0
r,th=sp.symbols('r theta',positive=True); M=1
w_,m_=sp.symbols('omega m_z')
Rf=sp.Function('R')(r); Sf=sp.Function('S')(th)
a=0
zeta=r-sp.I*a*sp.cos(th); zb=r+sp.I*a*sp.cos(th); Dl=r**2-2*M*r+a**2
K=(r**2+a**2)*w_-a*m_
Dop=lambda n,sg,F: sp.diff(F,r)+sg*(-sp.I*K/Dl)*F+2*n*(r-M)/Dl*F
Qm=a*w_*sp.sin(th)-m_/sp.sin(th)
Lop=lambda n,sg,F: sp.diff(F,th)+sg*Qm*F+n*sp.cos(th)/sp.sin(th)*F
f=Rf*Sf/(zeta**3*Dl**2)
t_kk=zeta**2*zb*Lop(1,1,zeta**4*Lop(2,1,f))
t_km=zeta**2*zb**2/sp.sqrt(2)*(Lop(2,1,zeta**4/zb**2*Dop(1,1,Dl*f))+Dop(1,1,zeta**4/zb**2*Lop(2,1,Dl*f)))
t_mm=zeta**2/(2*zb)*Dop(0,1,zeta**4*Dop(0,1,Dl**2*f))
def flux(r0v,l,mz):
    r0v=mp.mpf(r0v)
    Om=mp.sqrt(1/r0v**3); ut=1/mp.sqrt(1-3/r0v); fv=1-2/r0v
    wv=mz*Om
    lam=(l-1)*(l+2)   # s=-2: lambda = A = (l-s)(l+s+1) = (l+2)(l-1)
    eq=tr.Radial(-2,1,0,wv,mz,lam)
    Binc,Bref=tr.in_amplitudes(eq)
    R0,dR0=Rin_at(eq,r0v)
    # R'' from ODE: Delta^2 R'' + (s+1) Delta' Delta R' + [K^2 - 2 i s (r-m) K + Delta (4 i s w r - lam)] R = 0
    s=-2; D0=r0v**2-2*r0v; Kv=r0v**2*wv
    d2R0=-((s+1)*2*(r0v-1)*D0*dR0+(Kv**2-2j*s*(r0v-1)*Kv+D0*(4j*s*wv*r0v-lam))*R0)/D0**2
    # S = spin-weighted spherical harmonic s=-2 normalized on [0,pi]: use sympy Jacobi form
    x=sp.Symbol('x')
    al,be=abs(mz+s),abs(mz-s)
    k=l-max(abs(mz),abs(s))
    Sx=(1-x)**sp.Rational(al,2)*(1+x)**sp.Rational(be,2)*sp.jacobi(k,al,be,x)
    nrm=sp.sqrt(sp.integrate(sp.expand(Sx**2),(x,-1,1)))
    Sth=(Sx/nrm).subs(x,sp.cos(th))
    S0=[sp.N(sp.diff(Sth,th,i).subs(th,sp.pi/2),40) for i in range(3)]
    uk=-fv*ut/2; umb=-1j*r0v*Om*ut/mp.sqrt(2)
    tot=0
    for expr,c in ((t_kk,uk**2),(t_km,uk*umb),(t_mm,umb**2)):
        e=expr.subs({w_:wv,m_:mz}).doit()
        e=e.subs({sp.Derivative(Rf,(r,2)):d2R0,sp.Derivative(Rf,r):dR0,Rf:R0,sp.Derivative(Sf,(th,2)):S0[2],sp.Derivative(Sf,th):S0[1],Sf:S0[0]})
        e=e.subs({th:sp.pi/2,r:r0v})
        tot+=c*complex(sp.N(e,30)) if False else c*mp.mpmathify(sp.N(e,35))
    I=4*mp.pi/(2*mp.pi*ut*r0v**2)*tot
    W=2j*wv*Binc
    Z=I/W
    return abs(Z)**2/(2*wv**2)


def both(r0v,l,mz):
    r0v=mp.mpf(r0v)
    Om=mp.sqrt(1/r0v**3); ut=1/mp.sqrt(1-3/r0v); fv=1-2/r0v
    wv=mz*Om; s=-2
    lam=(l-1)*(l+2)
    eq=tr.Radial(-2,1,0,wv,mz,lam)
    Binc,Bref=tr.in_amplitudes(eq)
    D0=r0v**2-2*r0v; Kv=r0v**2*wv
    x=sp.Symbol('x'); al,be=abs(mz+s),abs(mz-s); k=l-max(abs(mz),abs(s))
    Sx=(1-x)**sp.Rational(al,2)*(1+x)**sp.Rational(be,2)*sp.jacobi(k,al,be,x)
    nrm=sp.sqrt(sp.integrate(sp.expand(Sx**2),(x,-1,1)))
    Sth=(Sx/nrm).subs(x,sp.cos(th))
    S0=[sp.N(sp.diff(Sth,th,i).subs(th,sp.pi/2),40) for i in range(3)]
    uk=-fv*ut/2; umb=-1j*r0v*Om*ut/mp.sqrt(2)
    out=[]
    for getter in (Rin_at,Rup_at):
        R0,dR0=getter(eq,r0v)
        d2R0=-((s+1)*2*(r0v-1)*D0*dR0+(Kv**2-2j*s*(r0v-1)*Kv+D0*(4j*s*wv*r0v-lam))*R0)/D0**2
        tot=0
        for expr,c in ((t_kk,uk**2),(t_km,uk*umb),(t_mm,umb**2)):
            e=expr.subs({w_:wv,m_:mz}).doit()
            e=e.subs({sp.Derivative(Rf,(r,2)):d2R0,sp.Derivative(Rf,r):dR0,Rf:R0,sp.Derivative(Sf,(th,2)):S0[2],sp.Derivative(Sf,th):S0[1],Sf:S0[0]})
            e=e.subs({th:sp.pi/2,r:r0v})
            tot+=c*mp.mpmathify(sp.N(e,35))
        out.append(4*mp.pi/(2*mp.pi*ut*r0v**2)*tot/(2j*wv*Binc))
    Zinf,ZH=out
    Pinf=abs(Zinf)**2/(2*wv**2)
    # Teukolsky-Press alpha (a=0): 2Mr+ = 4, eps = kappa/2 = 1/8, k = w
    C2=tr.starobinsky(mp.mpf(lam),0,wv,mz,1)
    eps=mp.mpf(1)/8
    alpha=256*4**5*wv*(wv**2+4*eps**2)*(wv**2+16*eps**2)*wv**3/C2
    PH=alpha*abs(ZH)**2/(2*wv**2)
    return Pinf,PH
r0=float(sys.argv[1]); lmax=int(sys.argv[2])
ti=th_=0
for l in range(2,lmax+1):
    si=sh=0
    for mz in range(1,l+1):
        a_,b_=both(r0,l,mz); si+=2*a_; sh+=2*b_
    ti+=si; th_+=sh
    print(l, mp.nstr(si,12), mp.nstr(sh,12), 'cum', mp.nstr(ti,12), mp.nstr(th_,12), '%.0f s'%(time.time()-T0), flush=True)
