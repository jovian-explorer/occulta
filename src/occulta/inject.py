"""Injection-recovery tests on real light curves.

Synthetic limb-darkened transits are multiplied into the flux of a real TESS light curve, which is then passed through
the same detrending, single-event search and BLS that the survey uses, with the survey thresholds. A transit counts
as recovered when the per-sector BLS returns its period (or half or twice it) with the promotion cuts, or when at least
two injected transits are found as single events above `event_snr`, which is what `survey.promote` needs to make a
'multi' candidate. Running this over a random sample of star-sectors gives the completeness of the pipeline as a
function of period, depth and noise.
"""
import numpy as np
from . import lightcurves as L, paths

CFG = paths.config()


def draw(rng, span):
    """One random transit: log-uniform period 0.5-30 d (capped at the sector span), log-uniform depth 100 ppm-3%,
    duration of a central transit across a Sun-like star scaled by sqrt(1-b^2)."""
    P = float(np.exp(rng.uniform(np.log(0.5), np.log(min(30.0, max(1.0, span))))))
    depth = float(np.exp(rng.uniform(np.log(1e-4), np.log(3e-2))))
    b = rng.uniform(0, 0.9)
    dur_h = float(13.0 * (P / 365.25) ** (1 / 3) * np.sqrt(1 - b ** 2))
    return P, depth, max(dur_h, 0.5)


def model(t, P, t0, depth, dur_h):
    """Trapezoid transit, ingress and egress each 15% of the duration."""
    d = dur_h / 24.0
    x = np.abs(((t - t0) / P + 0.5) % 1 - 0.5) * P
    tin = 0.15 * d
    m = np.clip((d / 2 - x) / tin, 0, 1)
    return 1.0 - depth * m


def search(t, f, bkg, cx, cy):
    """The detection half of lightcurves.process, returning events, BLS result and the inverted-flux SNR."""
    o = np.argsort(t); t, f, bkg, cx, cy = t[o], f[o], bkg[o], cx[o], cy[o]
    y, segs = L.detrend(t, f)
    segs_t = [(t[s[0]], t[s[-1]]) for s in segs if s.size]
    tg, dt, (yg, bg, xg, yg2) = L.to_grid(t, y, bkg, cx, cy)
    sigma = L.mad_std(yg)
    evs = L.single_events(tg, dt, yg, sigma)
    interior = np.ones(tg.size, bool)
    for a, b in segs_t:
        interior &= ~(((tg > a - 0.01) & (tg < a + 0.3)) | ((tg > b - 0.3) & (tg < b + 0.01)))
    inv = L.single_events(tg, dt, yg, sigma, invert=True, interior=interior)
    events = [L.characterise(e, tg, dt, yg, bg, xg, yg2, segs_t) for e in evs]
    bls = L.run_bls(t, y, t[-1] - t[0])
    k1 = max(1, int(round(1 / 24 / dt)))
    _, m_in, _, _, ok = L.box_scan(yg, k1)
    return events, bls, inv, float(L.mad_std(np.where(ok, m_in, np.nan)) * 1e6)


def recovered(P, t0, dur_h, epochs, events, bls, inv):
    """Apply the survey promotion cuts to what the search returned for one injected transit."""
    tol = dur_h / 48 + 0.1
    hit = [e for e in events if e['snr'] >= CFG['event_snr'] and e['snr'] >= CFG['inv_ratio'] * inv
           and e['flags'] in ('', 'edge') and np.min(np.abs(epochs - e['t0'])) < tol]
    nev = len({int(np.argmin(np.abs(epochs - e['t0']))) for e in hit})
    bls_ok = False
    if bls and bls['sde'] >= CFG['bls_sde'] and bls['snr'] >= CFG['bls_snr'] and bls['ntr'] >= 3 \
            and bls['oddeven_sig'] < 3:
        for h in (0.5, 1.0, 2.0):
            if abs(bls['period'] / (P * h) - 1) < 0.01:
                ph = ((bls['t0'] - t0) / (P * h) + 0.5) % 1 - 0.5
                bls_ok |= abs(ph * P * h) < tol
    return nev, bool(bls_ok)


def run(path, fmt='qlp', n=5, seed=0):
    """`n` independent injections into one light curve. Returns a list of result dicts (empty on unreadable files)."""
    rng = np.random.default_rng(seed)
    try:
        t, f, bkg, cx, cy, meta = L.read_lc(path, fmt)
    except Exception:
        return []
    if t.size < 300:
        return []
    span = float(t.max() - t.min())
    out = []
    if n == 0:      # null run: the untouched light curve, for the false-alarm side of any cut change
        events, bls, inv, n1h = search(t, f, bkg, cx, cy)
        return [{'P': 0.0, 't0': 0.0, 'depth_ppm': 0.0, 'dur_h': 0.0, 'ntr': bls['ntr'] if bls else 0,
                 'nev': sum(1 for e in events if e.get('flags', '') in ('', 'edge')), 'bls_ok': False, 'rec': False,
                 'noise1h_ppm': n1h, 'inv_snr': float(inv), 'cam': meta['cam'], 'ccd': meta['ccd'],
                 'bls_P': bls['period'] if bls else np.nan, 'bls_sde': bls['sde'] if bls else np.nan,
                 'bls_snr': bls['snr'] if bls else np.nan, 'bls_oe': bls['oddeven_sig'] if bls else np.nan,
                 'ev_max': max([e['snr'] for e in events], default=0.0)}]
    for _ in range(n):
        P, depth, dur_h = draw(rng, span)
        t0 = float(t.min() + rng.uniform(0, P))
        epochs = t0 + P * np.arange(0, int(span / P) + 2)
        near = np.array([np.any(np.abs(t - e) < dur_h / 48) for e in epochs])
        epochs = epochs[near]
        if epochs.size == 0:
            continue
        try:
            events, bls, inv, n1h = search(t, f * model(t, P, t0, depth, dur_h), bkg, cx, cy)
        except Exception:
            continue
        nev, bls_ok = recovered(P, t0, dur_h, epochs, events, bls, inv)
        out.append({'P': P, 't0': t0, 'depth_ppm': depth * 1e6, 'dur_h': dur_h, 'ntr': int(epochs.size),
                    'nev': nev, 'bls_ok': bls_ok, 'rec': bool(bls_ok or nev >= 2), 'noise1h_ppm': n1h,
                    'inv_snr': float(inv), 'cam': meta['cam'], 'ccd': meta['ccd'],
                    'bls_P': bls['period'] if bls else np.nan, 'bls_sde': bls['sde'] if bls else np.nan,
                    'bls_snr': bls['snr'] if bls else np.nan, 'bls_oe': bls['oddeven_sig'] if bls else np.nan,
                    'ev_max': max([e['snr'] for e in events], default=0.0)})
    return out


# ---- the whole chain: detection, vetting and classification (reviewer test of 26 Nov 2026) ----------------------------
AUTH_ORDER = ('QLP', 'TESS-SPOC', 'SPOC', 'Kepler', 'K2SFF')


def hook(mode, rng=None, P=None, t0=None, depth=None, dur_h=None, block_d=0.5):
    """FLUX_HOOK for lightcurves.read_lc. 'inject' multiplies a transit into the raw flux; 'invert' reflects the flux
    about its median, so that every dip becomes a brightening; 'scramble' shuffles blocks of block_d days within each
    light curve, which keeps the noise and variability on shorter time scales but breaks every ephemeris."""
    seeds = {}

    def f(path, t, flux):
        if mode == 'inject':
            return flux * model(t, P, t0, depth, dur_h)
        if mode == 'invert':
            return 2 * np.median(flux) - flux
        if mode == 'scramble':
            r = np.random.default_rng(seeds.setdefault(path, int(rng.integers(1 << 31))))
            b = np.floor((t - t[0]) / block_d).astype(int)
            order = r.permutation(np.unique(b))
            return np.concatenate([flux[b == k] for k in order])
        return flux
    return f


def detect(files):
    """Survey detection on the light curves [(author, unit, path)]: per-unit event search and BLS on one light curve
    per unit (QLP first, as in the survey), then the promotion rules of survey.promote. Returns a candidate dict or None."""
    by = {}
    for a, u, pth in files:
        by.setdefault(u, {})[a] = pth
    ev, bl = [], []
    for u, d in by.items():
        a = next((x for x in AUTH_ORDER if x in d), None)
        if a is None:
            continue
        fmt = {'QLP': 'qlp', 'K2SFF': 'k2sff', 'Kepler': 'kepler'}.get(a, 'spoc')
        try:
            t, f, bkg, cx, cy, _ = L.read_lc(d[a], fmt)
            if t.size < 300:
                continue
            events, bls, inv, _ = search(t, f, bkg, cx, cy)
        except Exception:
            continue
        ev += [(u, e['t0'], e['dur_h'], e['depth_ppm'], e['snr'], e['flags']) for e in events
               if e['snr'] >= CFG['event_snr'] and e['flags'] in ('', 'edge') and e['snr'] >= CFG['inv_ratio'] * inv]
        if bls and bls['ntr'] >= 3 and bls['oddeven_sig'] < 3 and bls['snr'] >= CFG['bls_snr'] and bls['sde'] >= CFG['bls_sde']:
            bl.append((u, bls))
    if len(ev) >= 2 and any(e[5] == '' for e in ev):
        ev.sort(key=lambda e: -e[4])
        ref = ev[0]
        grp = []
        for e in ev:
            if 0.6 < e[3] / ref[3] < 1.6 and 0.5 <= e[2] / ref[2] <= 2.0 and all(abs(e[1] - g[1]) >= 0.5 for g in grp):
                grp.append(e)
        if len(grp) >= 2:
            return dict(kind='multi', period=None, t0=min(e[1] for e in grp), dur_h=float(np.median([e[2] for e in grp])),
                        depth_ppm=float(np.median([e[3] for e in grp])), snr=float(np.sqrt(sum(e[4] ** 2 for e in grp))),
                        n_events=len(grp), sectors=','.join(str(e[0]) for e in grp))
    if bl:
        u, b = max(bl, key=lambda x: x[1]['snr'])
        return dict(kind='bls', period=b['period'], t0=b['t0'], dur_h=b['dur_h'], depth_ppm=b['depth_ppm'], snr=b['snr'],
                    n_events=b['ntr'], sectors=str(u))
    return None


def chain(sid, star, mode, home, seed=0, P=None, t0=None, depth=None, dur_h=None):
    """One trial of the whole chain on star `sid` (star = ra, dec, tmag, teff, rad, mass, dist, gaia, contratio).
    Returns a dict with the stage reached: 'not detected', 'vet_error', 'rejected', or the class of the photometric
    classification (radius, duration, contact and any-phase secondary tests of occulta classify)."""
    import shutil, json
    from pathlib import Path
    from . import planets, survey, classify, sources
    work = Path(home) / 'chain' / f'{mode}_{sid}_{seed}'
    lc = work / 'lc'
    lc.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out = dict(sid=sid, mode=mode, seed=seed, P=P, t0=t0, depth_ppm=(depth or 0) * 1e6, dur_h=dur_h)
    real_fetch = planets.fetch_all
    try:
        files = real_fetch(sid, lc)
        if not files:
            out['stage'] = 'no light curves'; return out
        L.FLUX_HOOK = hook(mode, rng, P, t0, depth, dur_h)
        c = detect(files)
        if c is None:
            out['stage'] = 'not detected'; return out
        out.update({'det_' + k: v for k, v in c.items()})
        con = survey.db(':memory:')
        con.execute('INSERT INTO tic VALUES (?,?,?,?,?,?,?,?,?,?)', (sid, *star))
        con.execute('INSERT INTO candidate VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (sid, c['kind'], c['period'], c['t0'], c['dur_h'], c['depth_ppm'], c['snr'], c['n_events'],
                     c['sectors'], 'new', None, '', '', None))
        planets.fetch_all = lambda s_, w_: files       # the vetting reads the same (transformed) files
        planets.vet(con, sid, str(work / 'findings'))
        st, Pv, t0v, dv, depv, notes = con.execute('SELECT status, period, t0, dur_h, depth_ppm, notes FROM candidate').fetchone()
        out.update(vet_status=st, vet_P=Pv, vet_t0=t0v, vet_dur_h=dv, vet_depth_ppm=depv, vet_notes=(notes or '')[:400])
        if st != 'ready':
            out['stage'] = 'vet_error' if st == 'vet_error' else 'rejected'; return out
        sm = json.loads((work / 'findings' / sources.name_of(sid).replace(' ', '') / 'summary.json').read_text())
        rs, m1 = star[4], star[5]
        t, why = classify.label(depv, rs, sm.get('odd_even_sigma', np.nan) or np.nan, sm.get('secondary_sigma', np.nan) or np.nan)
        ceb, _ = classify.contact_test(dv, Pv)
        if ceb:
            t = 'eclipsing binary'
        long_, _ = classify.duration_test(dv, Pv, classify.stellar_density(rs, m1), depv or 0)
        if long_ and t in ('planet', 'brown dwarf or low-mass star'):
            t = 'unclassified'
        T, Y = [], []
        for a, u, pth in files:
            ser = planets.series(a, pth)
            if ser is not None:
                T.append(ser[0]); Y.append(ser[1])
        T, Y = np.concatenate(T), np.concatenate(Y)
        o = np.argsort(T)
        sa = classify.secondary_scan(T[o], Y[o], Pv, t0v, dv, depv, star[3] or 5750.0)
        eb, _ = classify.lc_test(sa, {})
        if eb:
            t = 'eclipsing binary'
        if t in ('planet', 'brown dwarf or low-mass star') and rs:
            aeb, _ = classify.alias_test(Pv, depv, rs)
            if aeb:
                t = 'eclipsing binary'
        out['stage'] = t
        if P:
            out['period_ok'] = bool(any(abs(Pv / (P * h) - 1) < 0.01 for h in (0.5, 1.0, 2.0, 1 / 3, 3.0)))
        return out
    except Exception as e:
        out['stage'] = 'error'; out['error'] = f'{type(e).__name__}: {e}'[:300]; return out
    finally:
        L.FLUX_HOOK = None
        planets.fetch_all = real_fetch
        shutil.rmtree(work, ignore_errors=True)


def draw_planet(rng, rad, mass, span):
    """Injected planet for the chain test: log-uniform period 0.5-20 d (at most half the baseline), log-uniform radius
    0.3-1.8 R_J, impact parameter 0-0.8, duration from the host density for a circular orbit."""
    P = float(np.exp(rng.uniform(np.log(0.5), np.log(min(20.0, max(1.0, span / 2))))))
    rp = float(np.exp(rng.uniform(np.log(0.3), np.log(1.8)))) * 0.10045   # R_J in R_sun
    b = rng.uniform(0, 0.8)
    a_r = 215.03 * (mass * (P / 365.25) ** 2) ** (1 / 3) / rad
    k = rp / rad
    arg = np.sqrt(max((1 + k) ** 2 - b ** 2, 1e-6)) / (a_r * np.sqrt(1 - (b / a_r) ** 2))
    dur_h = float(P / np.pi * np.arcsin(min(arg, 1.0)) * 24)
    return P, float(k ** 2), max(dur_h, 0.5), rp / 0.10045
