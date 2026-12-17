"""Diagnostic sheet of each reported candidate, and the folded-light-curve figure of representative candidates.

Each sheet (one PDF page) shows the light curve of every unit, the folded primary with the trapezoid of the vetting,
the odd and even transits separately, the phase of the secondary eclipse (the any-phase scan result, else phase 0.5),
the whole phase curve, and a table of the measured quantities, the vetting and classification notes and the
TRICERATOPS probabilities. The light curves are the detrended series of `occulta classify --lc --keep`
(data/cache/cls_<TIC>/series.npz), the same data on which the secondary scan ran.
Usage: occulta sheets [--out DIR] [TIC ...]   (default: every ready candidate with a cached series; DIR default
findings/sheets)"""
import argparse, json, textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import sources


def _bin(x, y, w):
    if x.size == 0:
        return x, y, y
    e = np.arange(x.min(), x.max() + w, w)
    k = np.digitize(x, e)
    u = [i for i in np.unique(k) if (k == i).sum() >= 2]
    xb = np.array([x[k == i].mean() for i in u]); yb = np.array([y[k == i].mean() for i in u])
    eb = np.array([y[k == i].std() / np.sqrt((k == i).sum()) for i in u])
    return xb, yb, eb


def _wdepth(x, y, t14):
    """Box depth within 0.35 T14 of x = 0 against the flanks at 0.75-2 T14, with its error."""
    i = np.abs(x) < 0.35 * t14
    o = (np.abs(x) > 0.75 * t14) & (np.abs(x) < 2 * t14)
    if i.sum() < 3 or o.sum() < 5:
        return np.nan, np.nan
    return float(np.median(y[o]) - y[i].mean()), float(1.4826 * np.median(np.abs(y[o] - np.median(y[o]))) / np.sqrt(i.sum()))


def panels(axes, T, Y, P, t0, t14_h, sec_phase=0.5, ms=1.5):
    """Folded primary, odd/even and secondary panels on three axes; returns the odd/even and secondary depths (ppm)."""
    t14 = t14_h / 24
    ph = ((T - t0) / P + 0.5) % 1 - 0.5
    x = ph * P
    n = np.round((T - t0) / P).astype(int)
    span = 3 * t14
    w = max(t14 / 12, 5 / 1440)
    a = axes[0]
    m = np.abs(x) < span
    a.plot(x[m] * 24, Y[m] * 1e3, '.', ms=ms, color='0.75', rasterized=True)
    xb, yb, eb = _bin(x[m], Y[m], w)
    a.errorbar(xb * 24, yb * 1e3, eb * 1e3, fmt='o', ms=2.5, color='#1f4e79', elinewidth=0.6)
    a.set_xlabel('Time From Mid-Transit (h)'); a.set_ylabel('Relative Flux (ppt)')
    a = axes[1]
    res = []
    for par, col in ((0, '#1f4e79'), (1, '#b03a2e')):
        mm = m & (n % 2 == par)
        xb, yb, eb = _bin(x[mm], Y[mm], w)
        a.errorbar(xb * 24, yb * 1e3, eb * 1e3, fmt='o', ms=2.5, color=col, elinewidth=0.6,
                   label='Even' if par == 0 else 'Odd')
        res.append(_wdepth(x[mm], Y[mm], t14))
    a.legend(frameon=False, loc='lower right')
    a.set_xlabel('Time From Mid-Transit (h)'); a.set_ylabel('Relative Flux (ppt)')
    a = axes[2]
    xs = (((T - t0) / P - sec_phase + 0.5) % 1 - 0.5) * P
    ms_ = np.abs(xs) < span
    a.plot(xs[ms_] * 24, Y[ms_] * 1e3, '.', ms=ms, color='0.75', rasterized=True)
    xb, yb, eb = _bin(xs[ms_], Y[ms_], w)
    a.errorbar(xb * 24, yb * 1e3, eb * 1e3, fmt='o', ms=2.5, color='#1f4e79', elinewidth=0.6)
    a.set_xlabel('Time From Secondary (h)'); a.set_ylabel('Relative Flux (ppt)')
    sd = _wdepth(xs[ms_], Y[ms_], t14)
    (d0, e0), (d1, e1) = res
    oe = abs(d0 - d1) / np.hypot(e0, e1) if np.all(np.isfinite([d0, d1, e0, e1])) else np.nan
    return {'even_ppm': d0 * 1e6, 'odd_ppm': d1 * 1e6, 'odd_even_sigma': oe, 'sec_ppm': sd[0] * 1e6,
            'sec_sigma': sd[0] / sd[1] if sd[1] else np.nan}


def sheet(info, T, Y, U, out):
    """One PDF page for one candidate; info holds tic, objtype, period, t0 (BTJD), dur_h, depth_ppm and notes."""
    P, t0, t14_h = info['period'], info['t0'], info['dur_h']
    sa = info.get('secondary_any') or {}
    sph = sa['phase'] if sa.get('ok') and sa.get('detected') else 0.5
    fig = plt.figure(figsize=(8.27, 11.69))
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, 1.5], hspace=0.55, wspace=0.35)
    a = fig.add_subplot(gs[0, :])
    units = np.unique(U)
    off = 0.0
    for u in units:
        m = U == u
        tt = T[m] - T[m].min() + off
        a.plot(tt, Y[m] * 1e3, '.', ms=0.8, color='0.3', rasterized=True)
        tr = np.abs((((T[m] - t0) / P + 0.5) % 1 - 0.5) * P) < t14_h / 48
        a.plot(tt[tr], Y[m][tr] * 1e3, '.', ms=1.2, color='#b03a2e', rasterized=True)
        a.text(off, 1.02, str(sources.unit_name(int(u))) if hasattr(sources, 'unit_name') else str(int(u)),
               transform=a.get_xaxis_transform(), fontsize=6)
        off = tt.max() + 2
    a.set_xlabel('Time Within Unit, Units Concatenated (d)'); a.set_ylabel('Relative Flux (ppt)')
    ax = [fig.add_subplot(gs[1, i]) for i in range(3)]
    r = panels(ax, T, Y, P, t0, t14_h, sph)
    a = fig.add_subplot(gs[2, :])
    ph = ((T - t0) / P + 0.25) % 1 - 0.25
    xb, yb, eb = _bin(ph, Y, 1 / 200)
    a.plot(ph, Y * 1e3, '.', ms=0.5, color='0.8', rasterized=True)
    a.plot(xb, yb * 1e3, 'o', ms=2, color='#1f4e79')
    a.set_xlabel('Phase'); a.set_ylabel('Relative Flux (ppt)')
    a = fig.add_subplot(gs[3, :])
    seen = []
    for u in units:
        m = U == u
        x = (((T[m] - t0) / P + 0.5) % 1 - 0.5) * P
        d, e = _wdepth(x, Y[m], t14_h / 24)
        if np.isfinite(d):
            seen.append((u, d * 1e6, e * 1e6))
    if seen:
        a.errorbar(range(len(seen)), [s[1] for s in seen], [s[2] for s in seen], fmt='o', color='#1f4e79')
        a.set_xticks(range(len(seen))); a.set_xticklabels([str(int(s[0])) for s in seen], fontsize=6, rotation=90)
    a.set_xlabel('Unit (Sector, 2000 + Campaign, 3000 + Quarter)'); a.set_ylabel('Depth (ppm)')
    a = fig.add_subplot(gs[4, :]); a.axis('off')
    f = info.get('fpp') or {}
    lines = [f"{sources.name_of(info['tic'])}   class: {info.get('objtype')}",
             f"P = {P:.6f} d   T0 = {t0 + 2457000:.5f} BJD   T14 = {t14_h:.2f} h   depth = {info['depth_ppm']:.0f} ppm",
             f"host: Tmag {info.get('mag')}  Teff {info.get('teff')} K  R* {info.get('rad')} Rsun   companion "
             f"{info.get('rp_rj', float('nan')):.2f} RJ",
             f"odd {r['odd_ppm']:.0f} ppm, even {r['even_ppm']:.0f} ppm ({r['odd_even_sigma']:.1f} sigma); "
             f"phase {sph:.3f}: {r['sec_ppm']:.0f} ppm ({r['sec_sigma']:.1f} sigma)",
             f"any-phase secondary scan: " + (f"{sa.get('sigma', np.nan):.1f} sigma at phase {sa.get('phase', np.nan):.3f}, "
                                               f"threshold {sa.get('threshold', np.nan):.1f}" if sa.get('ok') else
                                               str(sa.get('note', 'not run'))),
             f"TRICERATOPS: FPP {f.get('fpp', np.nan):.3g}, NFPP {f.get('nfpp', np.nan):.3g} ({f.get('verdict', 'not computed')})"]
    txt = '\n'.join(lines) + '\n\n' + '\n'.join(textwrap.wrap('notes: ' + (info.get('notes') or ''), 120)[:22])
    a.text(0, 1, txt, va='top', ha='left', fontsize=6.5, family='monospace', transform=a.transAxes)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return r


def figure(rows, out):
    """Folded primary, odd/even and secondary panels for representative candidates, one row each (paper figure)."""
    plt.rcParams.update({'font.size': 10, 'axes.labelsize': 10, 'legend.fontsize': 9, 'xtick.labelsize': 9,
                         'ytick.labelsize': 9, 'font.family': 'serif', 'axes.linewidth': 0.7})
    fig, ax = plt.subplots(len(rows), 3, figsize=(6.5, 2.0 * len(rows)), squeeze=False)
    for i, (info, T, Y) in enumerate(rows):
        sa = info.get('secondary_any') or {}
        sph = sa['phase'] if sa.get('ok') and sa.get('detected') else 0.5
        panels(ax[i], T, Y, info['period'], info['t0'], info['dur_h'], sph, ms=1.0)
        if i < len(rows) - 1:
            for a in ax[i]:
                a.set_xlabel(a.get_xlabel())
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv):
    from . import survey, paths
    ap = argparse.ArgumentParser(prog='occulta sheets', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None)
    ap.add_argument('tic', type=int, nargs='*')
    a = ap.parse_args(argv)
    out = paths.Path(a.out) if a.out else survey.FIND / 'sheets'
    out.mkdir(parents=True, exist_ok=True)
    con = survey.db()
    rows = con.execute("SELECT tic, objtype, period, t0, dur_h, depth_ppm, notes FROM candidate WHERE status IN "
                       "('ready','reviewed','review_user')").fetchall()
    for tic, ot, P, t0, dur, dep, notes in rows:
        if a.tic and tic not in a.tic:
            continue
        c = survey.CACHE / f'cls_{tic}' / 'series.npz'
        if not c.exists():
            continue
        z = np.load(c)
        p = survey.FIND / sources.name_of(tic).replace(' ', '') / 'summary.json'
        s = json.loads(p.read_text()) if p.exists() else {}
        P_, t0_, d_, dp_ = s.get('period_d') or P, s.get('t0_bjd') or t0, s.get('t14_h') or dur, s.get('depth_ppm') or dep
        info = dict(tic=tic, objtype=ot, period=P_, t0=t0_ - 2457000 if t0_ > 2e6 else t0_, dur_h=d_, depth_ppm=dp_,
                    notes=notes, secondary_any=s.get('secondary_any'), fpp=s.get('fpp'))
        sheet(info, z['T'], z['Y'], z['U'] if 'U' in z.files else np.zeros(z['T'].size), out / f'{sources.name_of(tic).replace(" ", "")}.pdf')
