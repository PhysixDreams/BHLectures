#!/usr/bin/env python3
"""
Energy fluxes of a particle on a circular equatorial geodesic of the Kerr black hole (Chapter 10, Sec. 10.8.5):
production of the data used by the tables and the figures of that section.

    python3 particle_fluxes.py [-j NPROC] [--tol TOL] [--lmax LMAX] [--out FILE]

The data file distributed with the sources was produced with the default values: -j 2 --tol 1e-5 --lmax 18.

For each orbit of the grid defined below, the contributions of the modes (l, m), m >= 1, to

    E_infty = sum_{l,m} |Z^infty_lm|^2 / (m^2 Omega^2) ,
    E_H     = sum_{l,m} 256 (2 r_+)^5 omega k (k^2 + kappa^2)(k^2 + 4 kappa^2) |Z^H_lm|^2 / frak C_lm

(the modes m and -m being counted together; units m = 1, m_0 = 1) are computed with the module particle_circ.py and
appended, one JSON record per orbit, to the output file (default: data/rec_fluxes.jsonl).  Orbits already present in the
file are skipped: the computation can be resumed.

Truncation.  For each l, the modes are computed for m = l, l-1, ... as long as their contribution exceeds tol/10 times
the running totals; the sum over l is stopped when the contribution of a whole multipole order is below tol times the
totals (for E_infty and for E_H), or at l = lmax.  The record contains the contribution `shell[l]` of each multipole
order and an estimate `tail` of the neglected terms, from a geometric extrapolation of the last two orders.
"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpmath as mp
from particle_circ import orbit, amplitudes
from teu_radial import starobinsky

DPS = 15


def r_isco(a, sign=1):
    """Radius of the innermost stable circular orbit (Volume 1); sign = +1 prograde, -1 retrograde; m = 1."""
    a = mp.mpf(a)
    Z1 = 1 + mp.cbrt(1 - a * a) * (mp.cbrt(1 + a) + mp.cbrt(1 - a))
    Z2 = mp.sqrt(3 * a * a + Z1 * Z1)
    return 3 + Z2 - sign * mp.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))


def r_photon(a, sign=1):
    """Radius of the circular photon orbit (Volume 1)."""
    a = mp.mpf(a)
    return 2 * (1 + mp.cos(mp.mpf(2) / 3 * mp.acos(-sign * a)))


def mode_fluxes(a, r0, l, mz, sign):
    """Contributions of the pair of modes (l, +-mz) to E_infty and E_H, and the amplitudes."""
    a = mp.mpf(a)
    rp = 1 + mp.sqrt(1 - a * a); kap = mp.sqrt(1 - a * a) / (2 * rp); OmH = a / (2 * rp)
    d = amplitudes(a, r0, l, mz, sign, full=True)
    w = d['w']; k = w - mz * d['orb']['a'] / (2 * rp)
    C = starobinsky(d['lam'], d['orb']['a'], w, mz, 1)
    Einf = abs(d['Zinf'])**2 / (w * w)
    EH = 256 * (2 * rp)**5 * w * k * (k * k + kap * kap) * (k * k + 4 * kap * kap) * abs(d['ZH'])**2 / C
    return Einf, EH, d['Zinf'], d['ZH']


def orbit_fluxes(a, r0, sign=1, tol=1e-5, lmax=18, verbose=False):
    """All the modes of the orbit (a, r0, sign) up to the truncation described in the header; returns a dictionary."""
    mp.mp.dps = DPS
    t0 = time.time()
    a_ = mp.mpf(a); r0_ = mp.mpf(r0)
    orb = orbit(a_, r0_, sign)
    modes = []
    shell = {}
    Ei = mp.mpf(0); Eh = mp.mpf(0)
    lused = None
    for l in range(2, lmax + 1):
        si = mp.mpf(0); sh = mp.mpf(0)
        for mz in range(l, 0, -1):
            ei, eh, zi, zh = mode_fluxes(a_, r0_, l, mz, sign)
            modes.append([l, mz, float(ei), float(eh), float(zi.real), float(zi.imag), float(zh.real), float(zh.imag)])
            si += ei; sh += eh
            if mz < l and ei < tol / 10 * (Ei + si) and abs(eh) < tol / 10 * abs(Eh + sh):
                break
        Ei += si; Eh += sh
        shell[l] = (float(si), float(sh))
        lused = l
        if verbose:
            print('   l=%d  shell %s %s  total %s %s  (%.0f s)' % (l, mp.nstr(si, 6), mp.nstr(sh, 6), mp.nstr(Ei, 10), mp.nstr(Eh, 10), time.time() - t0), flush=True)
        if l >= 4 and si < tol * Ei and abs(sh) < tol * abs(Eh):
            break
    # geometric estimate of the neglected multipole orders
    tail = [0.0, 0.0]
    if lused >= 3:
        for i in (0, 1):
            x1, x0 = shell[lused][i], shell[lused - 1][i]
            q = x1 / x0 if x0 != 0 else 0.0
            tail[i] = x1 * q / (1 - q) if 0 < q < 1 else float('nan')
    Om = orb['Om']
    return dict(a=str(a), r0=str(r0), sign=sign, Omega=float(Om), ut=float(orb['ut']), E=float(orb['eps']), L=float(orb['ell']),
                Einf=float(Ei), EH=float(Eh), tail_inf=tail[0], tail_H=tail[1], lmax=lused, tol=tol, shell={str(k): v for k, v in shell.items()},
                modes=modes, seconds=round(time.time() - t0, 1))


def grid():
    """Orbits of Sec. 10.8.5: six families (a, sign); radii from the ISCO to 20 m."""
    fam = [('0', 1), ('0.5', 1), ('0.9', 1), ('0.99', 1), ('0.5', -1), ('0.9', -1)]
    pts = []
    for a, sg in fam:
        ri = r_isco(a, sg)
        radii = [ri * f for f in (1, mp.mpf('1.03'), mp.mpf('1.08'), mp.mpf('1.15'), mp.mpf('1.25'), mp.mpf('1.4'), mp.mpf('1.6'))]
        radii += [mp.mpf(x) for x in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)]
        radii = sorted(r for r in radii if r >= ri * (1 - mp.mpf('1e-12')) and r <= 20)
        keep = []
        for r in radii:
            if not keep or r / keep[-1] > mp.mpf('1.025'):
                keep.append(r)
            elif r == int(r):                      # prefer the integer value
                keep[-1] = r
        for r in keep:
            tag = 'isco' if abs(r / ri - 1) < mp.mpf('1e-12') else ''
            pts.append((a, mp.nstr(r, 15) if r != int(r) else str(int(r)), sg, tag))
    return pts


def _work(args):
    a, r0, sg, tag, tol, lmax = args
    rec = orbit_fluxes(a, r0, sg, tol, lmax)
    rec['tag'] = tag
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-j', type=int, default=2)
    ap.add_argument('--tol', type=float, default=1e-5)
    ap.add_argument('--lmax', type=int, default=18)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'rec_fluxes.jsonl'))
    ap.add_argument('--only', default=None, help='restrict to the family a,sign (e.g. 0.9,1)')
    opt = ap.parse_args()
    os.makedirs(os.path.dirname(opt.out), exist_ok=True)
    done = set()
    if os.path.exists(opt.out):
        for line in open(opt.out):
            r = json.loads(line)
            done.add((r['a'], r['r0'], r['sign']))
    todo = [(a, r0, sg, tag, opt.tol, opt.lmax) for (a, r0, sg, tag) in grid() if (a, r0, sg) not in done]
    if opt.only:
        a_, s_ = opt.only.split(',')
        todo = [t for t in todo if t[0] == a_ and t[2] == int(s_)]
    # the orbits close to the black hole are the most expensive: start with the others, so that results come early
    todo.sort(key=lambda t: -float(t[1]))
    print('%d orbits to compute, %d already done' % (len(todo), len(done)), flush=True)
    from multiprocessing import Pool
    with Pool(opt.j) as pool:
        for rec in pool.imap_unordered(_work, todo):
            with open(opt.out, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            print('a=%s r0=%s sign=%+d  lmax=%d  Einf=%.9e  EH=%.9e  tails %.1e %.1e  (%.0f s)'
                  % (rec['a'], rec['r0'], rec['sign'], rec['lmax'], rec['Einf'], rec['EH'], rec['tail_inf'], rec['tail_H'], rec['seconds']), flush=True)
    print('DONE', flush=True)
