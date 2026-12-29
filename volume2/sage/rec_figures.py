#!/usr/bin/env python3
"""
Figures and table of Sec. 10.8.5 (Chapter 10): energy fluxes of a particle on a circular equatorial orbit.

    python3 rec_figures.py            figures -> ../Notes2/rec_flux_inf.pdf, rec_flux_hor.pdf, rec_flux_modes.pdf, rec_waveform.pdf
    python3 rec_figures.py table      prints the LaTeX rows of Table t:rec:fluxes

The data are read from data/rec_fluxes.jsonl, produced by particle_fluxes.py (units m = 1, m_0 = 1).
The totals include the geometric estimate of the neglected multipole orders (fields tail_inf, tail_H of the records).
"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '..', 'Notes2')

FAMILIES = [('0.99', 1), ('0.9', 1), ('0.5', 1), ('0', 1), ('0.5', -1), ('0.9', -1)]
STYLE = {('0.99', 1): ('C3', '-'), ('0.9', 1): ('C1', '-'), ('0.5', 1): ('C2', '-'), ('0', 1): ('k', '-'),
         ('0.5', -1): ('C0', '--'), ('0.9', -1): ('C4', '--')}


def label(a, sg):
    if a == '0':
        return r'$a = 0$'
    return r'$a = %s\,m$, %s' % (a, 'prograde' if sg > 0 else 'retrograde')


def load(path=None):
    path = path or os.path.join(HERE, 'data', 'rec_fluxes.jsonl')
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[(r['a'], r['sign'], r['r0'])] = r
    return recs


def totals(r):
    """(E_infty, E_H) including the estimate of the tail (when it is defined)."""
    ti = r['tail_inf'] if r['tail_inf'] == r['tail_inf'] else 0.0
    th = r['tail_H'] if r['tail_H'] == r['tail_H'] else 0.0
    return r['Einf'] + ti, r['EH'] + th


def newton(r):
    """Quadrupole formula expressed with the angular velocity: (32/5) |Omega|^(10/3)."""
    return 32.0 / 5.0 * abs(r['Omega'])**(10.0 / 3.0)


def family(recs, a, sg):
    pts = sorted((float(k[2]), v) for k, v in recs.items() if k[0] == a and k[1] == sg)
    return pts


def sci(x, nd=4):
    if x == 0:
        return '$0$'
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10**e
    if abs(round(m, nd)) >= 10:
        m /= 10; e += 1
    return r'$%.*f\times 10^{%d}$' % (nd, m, e)


def table(recs):
    rows = []
    for (a, sg) in FAMILIES:
        pts = family(recs, a, sg)
        chosen = [p for p in pts if p[1].get('tag') == 'isco' or p[0] in (6.0, 10.0, 20.0)]
        first = True
        for r0, r in chosen:
            ei, eh = totals(r)
            name = (r'$%s$%s' % (a, '' if sg > 0 else ' (retr.)')) if first else ''
            rr = ('$%.4f$' % r0) if r.get('tag') == 'isco' else ('$%d$' % r0)
            rows.append('%s & %s & $%.5f$ & %s & $%.4f$ & %s & %s \\\\' % (name, rr, abs(r['Omega']), sci(ei), ei / newton(r), sci(eh), sci(eh / ei, 3)))
            first = False
        rows.append('\\hline')
    return '\n'.join(rows)


def figures(recs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'legend.fontsize': 8.5, 'mathtext.fontset': 'cm'})

    # --- Fig. 1: E_infty / E_Newton
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for (a, sg) in FAMILIES:
        pts = family(recs, a, sg)
        if not pts:
            continue
        x = [p[0] for p in pts]; y = [totals(p[1])[0] / newton(p[1]) for p in pts]
        c, ls = STYLE[(a, sg)]
        ax.plot(x, y, ls, color=c, label=label(a, sg), lw=1.2, marker='.', ms=3.5)
        ax.plot(x[0], y[0], 'o', color=c, ms=5)
    ax.set_xscale('log'); ax.set_xlim(1.3, 21)
    ax.set_xticks([1.5, 2, 3, 4, 6, 8, 10, 15, 20]); ax.set_xticklabels(['1.5', '2', '3', '4', '6', '8', '10', '15', '20'])
    ax.set_xlabel(r'$r_0/m$'); ax.set_ylabel(r'$\dot E_\infty / \dot E_{\rm N}$')
    ax.axhline(1, color='gray', lw=0.6)
    ax.legend(loc='lower right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rec_flux_inf.pdf')); plt.close(fig)

    # --- Fig. 2: E_H / E_infty (linear, and modulus in logarithmic scales)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.7))
    for (a, sg) in FAMILIES:
        pts = family(recs, a, sg)
        if not pts:
            continue
        x = [p[0] for p in pts]; y = [totals(p[1])[1] / totals(p[1])[0] for p in pts]
        c, ls = STYLE[(a, sg)]
        ax1.plot(x, y, ls, color=c, label=label(a, sg), lw=1.2, marker='.', ms=3.5); ax1.plot(x[0], y[0], 'o', color=c, ms=5)
        ax2.plot(x, [abs(v) for v in y], ls, color=c, lw=1.2, marker='.', ms=3.5); ax2.plot(x[0], abs(y[0]), 'o', color=c, ms=5)
    ax1.set_xscale('log'); ax1.set_xlim(1.3, 21); ax1.set_xticks([1.5, 2, 3, 4, 6, 10, 20]); ax1.set_xticklabels(['1.5', '2', '3', '4', '6', '10', '20'])
    ax1.axhline(0, color='gray', lw=0.6)
    ax1.set_xlabel(r'$r_0/m$'); ax1.set_ylabel(r'$\dot E_{\mathscr{H}} / \dot E_\infty$'.replace(r'\mathscr', r'\mathcal'))
    ax1.legend(loc='lower right')
    ax2.set_xscale('log'); ax2.set_yscale('log'); ax2.set_xlim(1.3, 21); ax2.set_xticks([1.5, 2, 3, 4, 6, 10, 20]); ax2.set_xticklabels(['1.5', '2', '3', '4', '6', '10', '20'])
    # guides: slopes r^(-5/2) and r^(-4)
    xs = [8.0, 20.0]
    ax2.plot(xs, [1.6e-4 * (x / 8.0)**(-2.5) for x in xs], ':', color='gray', lw=1.2); ax2.text(8.6, 6.0e-5, r'$\propto r_0^{-5/2}$', fontsize=8.5, color='dimgray')
    ax2.plot(xs, [4.0e-5 * (x / 8.0)**(-4) for x in xs], ':', color='gray', lw=1.2); ax2.text(8.6, 6.0e-6, r'$\propto r_0^{-4}$', fontsize=8.5, color='dimgray')
    ax2.set_ylim(6e-7, 0.2)
    ax2.set_xlabel(r'$r_0/m$'); ax2.set_ylabel(r'$|\dot E_{\mathcal{H}} / \dot E_\infty|$')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rec_flux_hor.pdf')); plt.close(fig)

    # --- Fig. 3: contributions of the multipole orders
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    sel = [('0', 1, '10', r'$a = 0$, $r_0 = 10\,m$', 'k', 's'), ('0', 1, 'isco', r'$a = 0$, ISCO', 'k', 'o'),
           ('0.9', 1, 'isco', r'$a = 0.9\,m$, ISCO', 'C1', 'o'), ('0.99', 1, 'isco', r'$a = 0.99\,m$, ISCO', 'C3', 'o'), ('0.9', -1, 'isco', r'$a = 0.9\,m$, retrograde, ISCO', 'C4', '^')]
    for (a, sg, which, lab, c, mk) in sel:
        cand = [v for k, v in recs.items() if k[0] == a and k[1] == sg and ((which == 'isco' and v.get('tag') == 'isco') or k[2] == which)]
        if not cand:
            continue
        r = cand[0]
        ls = sorted(int(k) for k in r['shell'])
        ax.semilogy(ls, [r['shell'][str(l)][0] / totals(r)[0] for l in ls], '-' + mk, color=c, ms=4, lw=1, label=lab)
    ax.set_xlabel(r'$\ell$'); ax.set_ylabel(r'fraction of $\dot E_\infty$ in the multipole order $\ell$')
    ax.set_xticks(range(2, 19, 2)); ax.set_ylim(5e-7, 1.5)
    ax.legend(loc='upper right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rec_flux_modes.pdf')); plt.close(fig)

    # --- Fig. 4: waveforms in the equatorial plane and at 60 degrees from the axis
    import mpmath as mp
    from particle_circ import swsh
    mp.mp.dps = 15
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    cases = [('0', 1, '10', r'$a = 0$, $r_0 = 10\,m$'), ('0.99', 1, 'isco', r'$a = 0.99\,m$, ISCO')]
    nphi = 400
    for ax, (a, sg, which, lab) in zip(axes, cases):
        cand = [v for k, v in recs.items() if k[0] == a and k[1] == sg and ((which == 'isco' and v.get('tag') == 'isco') or k[2] == which)]
        if not cand:
            continue
        r = cand[0]; Om = r['Omega']
        angles = (math.pi / 2, math.pi / 3)
        hp = {th: [0.0] * nphi for th in angles}; hx = {th: [0.0] * nphi for th in angles}
        for (l, mz, ei, eh, zr, zi_, hr, hi) in r['modes']:
            if ei < 1e-7 * r['Einf']:
                continue
            _, S = swsh(-2, l, mz, mp.mpf(a) * mz * Om)
            amp = 2 * math.hypot(zr, zi_) / (mz * Om)**2; vt = math.atan2(zi_, zr)
            for th in angles:
                s1 = float(S(mp.mpf(th), deriv=False)); s2 = float(S(mp.pi - mp.mpf(th), deriv=False))
                for i in range(nphi):
                    psi = -4 * math.pi * i / (nphi - 1)            # phi - Omega u, over two orbital periods (phi = 0)
                    hp[th][i] += amp * (s1 + s2) * math.cos(mz * psi + vt)
                    hx[th][i] += -amp * (s1 - s2) * math.sin(mz * psi + vt)
        tt = [2.0 * i / (nphi - 1) for i in range(nphi)]
        ax.plot(tt, hp[angles[0]], '-', color='k', lw=1.2, label=r'$h_+$, $\theta = \pi/2$')
        ax.plot(tt, hp[angles[1]], '-', color='C0', lw=1.2, label=r'$h_+$, $\theta = \pi/3$')
        ax.plot(tt, hx[angles[1]], '--', color='C3', lw=1.1, label=r'$h_\times$, $\theta = \pi/3$')
        ax.set_ylabel(r'$r\,h / m_0$'); ax.set_title(lab, fontsize=9.5)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.33 * (hi - lo))          # room for the legend above the curves
        ax.legend(loc='upper center', ncol=3, fontsize=8)
    axes[-1].set_xlabel(r'$\Omega u / 2\pi$ (orbital periods)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rec_waveform.pdf')); plt.close(fig)


if __name__ == '__main__':
    recs = load()
    if len(sys.argv) > 1 and sys.argv[1] == 'table':
        print(table(recs))
    else:
        figures(recs)
        print('figures written in', os.path.normpath(OUT))
