"""Gaia DR4 epoch tests of the classified candidates (Gaia Collaboration 2026, DR4 summary arXiv:2612.02808).

Three checks use the Gaia DR4 data of each host and of its neighbours, and each one changes a class only through a
rule written here, applied to every candidate alike:

gaia_epoch_phot  Host exclusion and neighbour eclipse. The G-band epoch photometry of the host (at least PHOT_MIN_N
                 transits) is folded on the candidate ephemeris and the box depth in the transit window is measured
                 against the out-of-eclipse scatter. When the host shows no dip, i.e. its depth plus HOST_SIGMA sigma is
                 below HOST_FRAC of the TESS/Kepler depth (the TESS depth is diluted by blended light, so a dip on the
                 host is at least that deep in G, whose 0.18 arcsec resolution blends nothing), and a Gaia neighbour
                 within NB_ARCSEC that is bright enough to give the depth alone eclipses at the same ephemeris (box S/N
                 above NB_SNR with at least NB_MIN_IN points in eclipse), the candidate is an eclipsing binary blended
                 on that neighbour (as classify.blend_test). The off-phase control: the same box at the four phases
                 CTRL_PHASES, away from the primary and secondary windows, must stay below CTRL_SNR on that neighbour,
                 so that a neighbour that dims at any phase (noise, rotation, other variability) never counts.
gaia_epoch_rv    The DR4 epoch RVS radial velocities (at least RV_MIN_N valid epochs) are fitted with a circular orbit
                 phased to the transit, v = gamma - K sin(2 pi (t - T0) / P), so that the star approaches after the transit;
                 the error of K is scaled up by sqrt(chi2/dof) when the fit leaves excess scatter. A planet or brown-dwarf
                 candidate with K above RV_SNR sigma is a stellar companion when M2 (sin i = 1) exceeds MSTAR_MIN, and
                 a brown dwarf or low-mass star between M_MAX_MJ and MSTAR_MIN. False-alarm control: K is refitted at
                 RV_N_TRIAL wrong trial periods (log-uniform between RV_TRIAL_RANGE times P, away from P, P/2 and 2P,
                 with the same T0); the signal counts only when fewer than RV_FAP of them reach the same K/sigma, which
                 removes hosts that vary for any other reason. Without a signal, the 3-sigma upper limit on M2
                 (K + 3 sigma, K clipped at zero) goes into the notes.
gaia_dr4_radius  The class rests on the TIC v8.2 radius (classify.label). Where the Gaia DR4 FLAME radius differs from
                 that radius by more than a factor R_FLAME_FAC, one of the two cannot hold for one star (TIC radii come
                 from dwarf relations or DR2 parallaxes; FLAME uses the DR4 parallax and XP spectra), and the companion
                 radius is recomputed with the FLAME radius. Only classes that rest on the radius are changed.

Epoch data come from the Gaia DataLink service (RETRIEVAL_TYPE EPOCH_PHOTOMETRY and EPOCH_PARAMETERS_RVS_SINGLE,
FORMAT=ECSV, DATA_STRUCTURE=DATAMODEL_GAIA), the host and its neighbours from one cone query per candidate and the
FLAME radii from an IN-list query by source_id; everything is cached in the cache folder (CSV), and only sources
missing from the cache are fetched.

    occulta classify --gaia-epoch [--cache DIR] [--dry-run]
"""
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

GAIA2BTJD = 2455197.5 - 2457000.0   # Gaia obs_time is BJD(TCB) - 2455197.5; TCB - TDB (16 s) is ignored
DATALINK = 'https://gea.esac.esa.int/data-server/data'
TAP_SYNC = 'https://gea.esac.esa.int/tap-server/tap/sync'
HOST_ARCSEC = 3.0                   # brightest DR4 source within this of the TIC position is the host (classify.GAIA4_RADIUS_DEG)
NB_ARCSEC = 42.0                    # two TESS pixels: neighbours whose light falls in the photometric aperture
NB_MAX = 6                          # brightest neighbours tested per candidate
PHOT_MIN_N = 10                     # G transits needed before the host photometry is used
HOST_SIGMA = 3.0                    # host depth + 3 sigma ...
HOST_FRAC = 0.5                     # ... below half the TESS/Kepler depth: no dip on the host
NB_SNR = 8.0                        # neighbour eclipse box S/N: off-phase boxes on all hosts reach S/N > 8 with >= 3 points in 1.4 per cent of trials (2.9 per cent at S/N > 5)
NB_MIN_IN = 3                       # with at least three G points in eclipse
CTRL_PHASES = (0.2, 0.3, 0.7, 0.8)  # control phases, clear of the primary (0) and secondary (0.5) windows
CTRL_SNR = 5.0                      # a neighbour above this at any control phase is variable at all phases: no blend
RV_MIN_N = 3                        # valid RVS epochs needed for the orbit fit
RV_SNR = 4.0                        # K / sigma(K) for a detected reflex motion
RV_N_TRIAL = 200                    # wrong trial periods of the false-alarm control
RV_TRIAL_RANGE = (0.3, 3.0)         # trial periods between 0.3 and 3 times P ...
RV_TRIAL_EXCL = 0.05                # ... more than 5 per cent from P, P/2 and 2P
RV_FAP = 0.01                       # fewer than 1 per cent of the wrong periods may reach the K/sigma of the true one
R_FLAME_FAC = 1.5                   # |ln(R_FLAME / R_TIC)| > ln 1.5: about 5 sigma for TIC 7 per cent and FLAME 5 per cent
G_SI, MSUN_KG, MJUP_KG = 6.674e-11, 1.989e30, 1.898e27


# --------------------------------------------------------------------------------------------------- photometry tests
def robust_std(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def g_band(t_gaia, flux):
    """(BTJD, normalised flux) of the valid G points; brightenings above 5 sigma are clipped (eclipses are dimmings)."""
    t = np.asarray(t_gaia, float) + GAIA2BTJD
    f = np.asarray(flux, float)
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    t, f = t[ok], f[ok]
    if f.size < 5:
        return t, f
    f = f / np.median(f)
    keep = f < 1 + 5 * robust_std(f)
    return t[keep], f[keep]


def phase(t, period, t0):
    return ((t - t0) / period + 0.5) % 1 - 0.5


def box_depth(t, f, period, t0, half, ph0=0.0):
    """(depth, error, n_in) of a box of half-width half (phase units) at phase ph0. The baseline is the median of the
    points more than 2 half from phase 0, 0.5 and ph0; the error is their robust scatter over sqrt(n_in)."""
    ph = phase(t, period, t0)
    d0 = np.abs(((ph - ph0) + 0.5) % 1 - 0.5)
    ind = d0 < half
    out = (np.abs(ph) > 2 * half) & (np.abs(np.abs(ph) - 0.5) > 2 * half) & (d0 > 2 * half)
    if ind.sum() == 0 or out.sum() < 5:
        return np.nan, np.nan, int(ind.sum())
    s = robust_std(f[out])
    return float(np.median(f[out]) - np.mean(f[ind])), float(s / np.sqrt(ind.sum())), int(ind.sum())


def snr(d, e):
    return d / e if np.isfinite(d) and np.isfinite(e) and e > 0 else np.nan


def phot_test(host, nbs, period, t0, dur_h, depth_ppm):
    """(verdict, note, info) of gaia_epoch_phot. host: (t, f) of the host G band; nbs: list of (source_id, sep_arcsec,
    dG, t, f). Verdict True: blended eclipsing binary on a neighbour; False otherwise."""
    info = {}
    if host is None or len(host[0]) < PHOT_MIN_N or not (period and depth_ppm and depth_ppm > 0 and dur_h):
        return False, '', info
    half = 0.5 * dur_h / 24 / period
    d, e, n = box_depth(host[0], host[1], period, t0, half)
    info.update(host_depth=d, host_err=e, host_nin=n)
    tess = depth_ppm / 1e6
    excluded = n >= 1 and np.isfinite(d) and d + HOST_SIGMA * e < HOST_FRAC * tess
    info['host_excluded'] = bool(excluded)
    best = None
    for sid, sep, dg, t, f in nbs:
        if len(t) < PHOT_MIN_N:
            continue
        nd, ne, nn = box_depth(t, f, period, t0, half)
        s = snr(nd, ne)
        if not (nn >= NB_MIN_IN and s > NB_SNR):
            continue
        ctrl = [snr(*box_depth(t, f, period, t0, half, ph0=p)[:2]) for p in CTRL_PHASES]
        if any(c > CTRL_SNR for c in ctrl if np.isfinite(c)):
            continue
        if best is None or s > best[2]:
            best = (sid, sep, s, nd, nn, dg)
    if best:
        info.update(nb_source=best[0], nb_sep=best[1], nb_snr=best[2], nb_depth=best[3], nb_nin=best[4], nb_dg=best[5])
    if excluded and best:
        return True, (f'eclipses on the neighbour Gaia DR4 {best[0]} ({best[1]:.1f} arcsec, dG {best[5]:+.2f}): '
                      f'G eclipse {best[3]:.3f} at S/N {best[2]:.0f} ({best[4]} points) at the transit ephemeris, host G '
                      f'depth {d * 1e6:.0f}+-{e * 1e6:.0f} ppm against {depth_ppm:.0f} ppm (Gaia DR4 epoch photometry)'), info
    if excluded:
        return False, f'Gaia DR4 epoch G: no dip on the host ({d * 1e6:.0f}+-{e * 1e6:.0f} ppm, {n} points in transit)', info
    return False, '', info


# --------------------------------------------------------------------------------------------------- radial velocities
def k_fit(t, v, s, period, t0):
    """(K, sigma_K) of v = gamma - K sin(2 pi (t - T0) / P), weighted, sigma inflated by sqrt(chi2/dof) above 1."""
    w = 1 / s ** 2
    A = np.vstack([np.ones_like(t), -np.sin(2 * np.pi * (t - t0) / period)]).T
    Aw, yw = A * np.sqrt(w)[:, None], v * np.sqrt(w)
    c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.pinv(Aw.T @ Aw)
    chi = float(np.sum(w * (v - A @ c) ** 2))
    infl = max(1.0, np.sqrt(chi / max(len(v) - 2, 1)))
    return float(c[1]), float(np.sqrt(cov[1, 1]) * infl)


def m2_of(k_kms, period_d, m1):
    """Companion mass (M_J) at sin i = 1 from K, P and the host mass m1 (M_sun), iterated."""
    if not k_kms or k_kms <= 0:
        return 0.0
    c = k_kms * 1e3 * (period_d * 86400 / (2 * np.pi * G_SI)) ** (1 / 3)
    m2 = c * (m1 * MSUN_KG) ** (2 / 3)
    for _ in range(60):
        m2 = c * (m1 * MSUN_KG + m2) ** (2 / 3)
    return m2 / MJUP_KG


def trial_periods(period, n=RV_N_TRIAL, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        f = float(np.exp(rng.uniform(*np.log(RV_TRIAL_RANGE))))
        if all(abs(f / m - 1) > RV_TRIAL_EXCL for m in (1, 0.5, 2)):
            out.append(f * period)
    return np.array(out)


def rv_test(t, v, s, period, t0, m1, mmax_mj=13.0, mstar_msun=0.08):
    """(verdict, note, info) of gaia_epoch_rv: True for a stellar companion, 'low' for a brown-dwarf or low-mass
    companion, False otherwise (with the 3-sigma mass limit in the note when there is no signal)."""
    t, v, s = (np.asarray(x, float) for x in (t, v, s))
    ok = np.isfinite(t) & np.isfinite(v) & np.isfinite(s) & (s > 0)
    t, v, s = t[ok], v[ok], s[ok]
    info = {'n_rv': int(t.size)}
    if t.size < RV_MIN_N or not period:
        return False, '', info
    K, sK = k_fit(t, v, s, period, t0)
    ksnr = K / sK if sK > 0 else np.nan
    trials = np.array([(lambda k: k[0] / k[1] if k[1] > 0 else np.nan)(k_fit(t, v, s, p, t0)) for p in trial_periods(period)])
    fap = float(np.mean(trials >= ksnr)) if np.isfinite(ksnr) else 1.0
    m2, m2up = m2_of(K, period, m1), m2_of(max(K, 0.0) + 3 * sK, period, m1)
    info.update(K=K, K_err=sK, K_snr=ksnr, fap=fap, m2_mj=m2, m2_up3_mj=m2up, m1=m1)
    head = f'Gaia DR4 epoch RVS: K {K:.1f}+-{sK:.1f} km/s at the transit phase ({t.size} epochs, wrong-period FAP {fap:.3f})'
    if ksnr > RV_SNR and fap < RV_FAP:
        txt = f'{head}, M2 {m2:.0f} M_J (sin i = 1)'
        if m2 > mstar_msun * MSUN_KG / MJUP_KG:
            return True, txt, info
        if m2 > mmax_mj:
            return 'low', txt, info
        return False, txt, info
    return False, f'{head}; M2 < {m2up:.0f} M_J (3 sigma, sin i = 1)', info


# --------------------------------------------------------------------------------------------------- DR4 radius
RP_NOTE = re.compile(r'Rp ([0-9.]+) R_J from R_star ([0-9.]+) R_sun')


def size_class(rp):
    from .classify import PLANET_MAX_RJ, BD_MAX_RJ
    return 'planet' if rp < PLANET_MAX_RJ else 'brown dwarf or low-mass star' if rp <= BD_MAX_RJ else 'eclipsing binary'


def radius_test(objtype, notes, r_flame):
    """(new class or None, note) of gaia_dr4_radius. Only a class that equals the size class of the Rp in the class
    note (so that it rests on the radius) is changed."""
    m = RP_NOTE.search((notes or '').split('class: ')[-1])
    if not m or not r_flame or r_flame <= 0:
        return None, ''
    rp, rs = float(m.group(1)), float(m.group(2))
    if rs <= 0 or abs(np.log(r_flame / rs)) <= np.log(R_FLAME_FAC) or objtype != size_class(rp):
        return None, ''
    rp2 = rp * r_flame / rs
    new = size_class(rp2)
    note = f'Gaia DR4 FLAME radius {r_flame:.2f} R_sun against {rs:.2f} R_sun: Rp {rp2:.2f} R_J'
    return (new if new != objtype else None), note


# --------------------------------------------------------------------------------------------------- archive access
def tap(query, timeout=600, tries=5):
    """CSV rows (list of dict) of a synchronous ADQL query at the ESA archive."""
    import csv
    import io
    import requests
    err = None
    for k in range(tries):
        try:
            r = requests.post(TAP_SYNC, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=query), timeout=timeout)
            if r.status_code == 200:
                return list(csv.DictReader(io.StringIO(r.text)))
            err = f'HTTP {r.status_code}'
        except Exception as e:
            err = str(e)[:200]
        time.sleep(15 * (k + 1))
    raise RuntimeError(f'Gaia TAP query failed: {err}')


def cones(pos, cache, workers=8):
    """{tic: [(source_id, sep_arcsec, gmag), ...]} of the DR4 sources within NB_ARCSEC of each position, sorted by
    separation; one cone query per star, cached in cache/host_cones_new.csv (columns source_id, gmag, sid, sep)."""
    import csv
    f = Path(cache) / 'host_cones_new.csv'
    have = {}
    for p in (Path(cache) / 'host_cones.csv', f):   # host_cones.csv: an earlier run with more columns, read only
        if p.exists():
            for r in csv.DictReader(open(p, encoding='utf-8')):
                if r.get('source_id'):
                    have.setdefault(int(r['sid']), []).append((int(r['source_id']), float(r['sep']),
                                                               float(r['gmag']) if r['gmag'] else 99.0))
    done = Path(cache) / 'host_cones.empty'
    empty = set(int(x) for x in done.read_text().split()) if done.exists() else set()
    miss = [t for t in pos if t not in have and t not in empty]

    def one(tic):
        ra, dec = pos[tic]
        return tic, tap(f"SELECT source_id, phot_g_mean_mag AS gmag, 3600*DISTANCE(POINT({ra},{dec}), POINT(ra,dec)) AS sep "
                        f"FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({ra},{dec},{NB_ARCSEC / 3600}))")
    if miss:
        new = not f.exists()
        with open(f, 'a', newline='', encoding='utf-8') as fo, ThreadPoolExecutor(workers) as ex:
            w = csv.writer(fo)
            if new:
                w.writerow(['source_id', 'gmag', 'sid', 'sep'])
            for tic, rows in ex.map(one, miss):
                if not rows:
                    empty.add(tic)
                for r in rows:
                    w.writerow([r['source_id'], r['gmag'], tic, r['sep']])
                    have.setdefault(tic, []).append((int(r['source_id']), float(r['sep']), float(r['gmag']) if r['gmag'] else 99.0))
        done.write_text(' '.join(map(str, sorted(empty))))
    return {t: sorted(v, key=lambda x: x[1]) for t, v in have.items()}


def host_of(cone):
    """(source_id, gmag) of the brightest source within HOST_ARCSEC, or None."""
    c = [x for x in cone if x[1] <= HOST_ARCSEC]
    return min(c, key=lambda x: x[2])[::2] if c else None


def flame(ids, cache):
    """{source_id: radius_flame} from gaiadr4.ap_xp (astrophysical parameters from the XP spectra), IN-list queries; cached in cache/ap_flame.csv."""
    import csv
    f = Path(cache) / 'ap_flame.csv'
    have = {}
    if f.exists():
        for r in csv.DictReader(open(f, encoding='utf-8')):
            have[int(r['source_id'])] = float(r['radius_flame']) if r['radius_flame'] else None
    old = Path(cache) / 'ap_xp.csv'                 # the exploration's table, same column
    if old.exists():
        for r in csv.DictReader(open(old, encoding='utf-8')):
            have.setdefault(int(r['source_id']), float(r['radius_flame']) if r['radius_flame'] else None)
    miss = sorted(set(ids) - set(have))
    new = not f.exists()
    with open(f, 'a', newline='', encoding='utf-8') as fo:
        w = csv.writer(fo)
        if new:
            w.writerow(['source_id', 'radius_flame'])
        for i in range(0, len(miss), 400):
            part = miss[i:i + 400]
            got = {int(r['source_id']): (float(r['radius_flame']) if r['radius_flame'] else None) for r in tap(
                'SELECT source_id, radius_flame FROM gaiadr4.ap_xp WHERE source_id IN (%s)'
                % ','.join(map(str, part)))}
            for s in part:
                have[s] = got.get(s)
                w.writerow([s, '' if got.get(s) is None else got[s]])
    return have


def _datalink(kind, ids, parts):
    import requests
    key = parts / f"{kind}_{hashlib.sha1(','.join(map(str, ids)).encode()).hexdigest()[:12]}.ecsv"
    if key.exists():
        return key
    err = None
    for k in range(6):
        try:
            r = requests.get(DATALINK, params=dict(RETRIEVAL_TYPE=kind, ID=','.join(map(str, ids)), RELEASE='Gaia DR4',
                                                   FORMAT='ECSV', DATA_STRUCTURE='DATAMODEL_GAIA'), timeout=900)
            if r.status_code == 200:
                key.write_bytes(r.content)
                return key
            err = f'HTTP {r.status_code}'
        except Exception as e:
            err = str(e)[:150]
        time.sleep(20 * (k + 1))
    raise RuntimeError(f'Gaia DataLink {kind} failed for {len(ids)} sources: {err}')


EPOCH_COLS = {'EPOCH_PHOTOMETRY': ('source_id', 'g_obs_time', 'g_flux'),
              'EPOCH_PARAMETERS_RVS_SINGLE': ('source_id', 'obs_time_rv', 'radial_velocity', 'radial_velocity_error',
                                              'rv_validity_flag')}
EPOCH_FILES = {'EPOCH_PHOTOMETRY': ('epoch_phot_host.csv', 'epoch_phot_nb.csv', 'epoch_phot.csv'),
               'EPOCH_PARAMETERS_RVS_SINGLE': ('epoch_rv.csv',)}


def epochs(kind, ids, cache, batch=20, workers=6):
    """{source_id: dict of column arrays} of the DR4 epoch data of the given sources. Sources found in the CSV files of
    the cache (EPOCH_FILES, written by earlier runs) are read from there; the rest are fetched from DataLink in batches,
    kept as ECSV in cache/parts and appended to cache/epoch_<kind>_new.csv. Sources that DataLink returns empty are
    listed in cache/epoch_<kind>.empty so that they are not asked for again."""
    import pandas as pd
    from astropy.table import Table
    cache = Path(cache)
    cols = EPOCH_COLS[kind]
    files = [cache / n for n in EPOCH_FILES[kind]] + [cache / f'epoch_{kind.lower()}_new.csv']
    want = set(int(i) for i in ids)
    out = {}
    for p in files:
        if p.exists() and p.stat().st_size > 10:
            for ch in pd.read_csv(p, usecols=lambda c: c in cols, chunksize=500000):
                ch = ch[ch.source_id.isin(want)]
                for s, d in ch.groupby('source_id'):
                    if int(s) not in out:
                        out[int(s)] = d
                    else:
                        out[int(s)] = pd.concat([out[int(s)], d]).drop_duplicates()
    ef = cache / f'epoch_{kind.lower()}.empty'
    empty = set(int(x) for x in ef.read_text().split()) if ef.exists() else set()
    miss = sorted(want - set(out) - empty)
    if miss:
        parts = cache / 'parts'
        parts.mkdir(exist_ok=True)
        jobs = [miss[i:i + batch] for i in range(0, len(miss), batch)]
        new = []
        with ThreadPoolExecutor(workers) as ex:
            for key in ex.map(lambda j: _datalink(kind, j, parts), jobs):
                if key.stat().st_size > 200:
                    t = Table.read(key, format='ascii.ecsv')
                    new.append(t[[c for c in cols if c in t.colnames]].to_pandas())
        d = pd.concat(new, ignore_index=True) if new else pd.DataFrame(columns=cols)
        nf = files[-1]
        d.to_csv(nf, mode='a', header=not nf.exists(), index=False)
        for s, g in d.groupby('source_id'):
            out[int(s)] = g
        empty |= set(miss) - set(out)
        ef.write_text(' '.join(map(str, sorted(empty))))
    return {s: {c: d[c].to_numpy() for c in cols if c in d} for s, d in out.items()}


def valid_rv(d):
    """(t, v, s) of the valid RVS epochs (rv_validity_flag true or absent)."""
    t, v, s = (np.asarray(d[c], float) for c in ('obs_time_rv', 'radial_velocity', 'radial_velocity_error'))
    if 'rv_validity_flag' in d:
        fl = np.array([str(x).lower() for x in d['rv_validity_flag']])
        ok = np.isin(fl, ['true', '1', 'nan', 'none', ''])
        t, v, s = t[ok], v[ok], s[ok]
    return t + GAIA2BTJD, v, s


# --------------------------------------------------------------------------------------------------- pipeline step
def recheck(cache, statuses=('ready', 'reviewed', 'review_user'), dry=False, log=print):
    """Apply gaia_epoch_phot, gaia_epoch_rv and gaia_dr4_radius to the classified candidates, in this order, and write
    objtype and the notes (the DR4 note goes in front of the class reason, as in classify.gaia_recheck). A candidate
    whose notes already carry a 'Gaia DR4 epoch' note is skipped, so that a rerun changes nothing. Returns
    {check: {'old -> new': [tic]}} and the per-candidate records."""
    from . import classify, survey
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    con = survey.db()
    q = ','.join('?' * len(statuses))
    rows = con.execute(f'SELECT tic, period, t0, dur_h, depth_ppm, objtype, notes FROM candidate WHERE status IN ({q})',
                       statuses).fetchall()
    pos = classify.positions(con, [r[0] for r in rows])
    cn = cones(pos, cache)
    hosts = {t: host_of(c) for t, c in cn.items()}
    hosts = {t: h for t, h in hosts.items() if h}
    # neighbours bright enough to give the depth alone (Delta G < -2.5 log10 depth), brightest NB_MAX, for the classes a
    # blend can change
    nbsel = {}
    for tic, P, t0, dur, dep, ot, _ in rows:
        if tic not in hosts or ot not in ('planet', 'brown dwarf or low-mass star', 'unclassified'):
            continue
        dmax = -2.5 * np.log10(min(dep / 1e6, 0.99)) if dep and dep > 0 else -2.5 * np.log10(0.01)
        hid, hg = hosts[tic]
        c = [x for x in cn[tic] if x[0] != hid and x[1] < NB_ARCSEC and x[2] - hg < dmax]
        nbsel[tic] = sorted(c, key=lambda x: x[2])[:NB_MAX]
    ids = {h[0] for h in hosts.values()} | {x[0] for v in nbsel.values() for x in v}
    ph = epochs('EPOCH_PHOTOMETRY', ids, cache)
    rv = epochs('EPOCH_PARAMETERS_RVS_SINGLE', {h[0] for h in hosts.values()}, cache)
    fl = flame({h[0] for h in hosts.values()}, cache)
    log(f'Gaia DR4: {len(hosts)} hosts, {sum(map(len, nbsel.values()))} neighbours, photometry {len(ph)}, RVS {len(rv)} sources')
    counts = {'gaia_epoch_phot': {}, 'gaia_epoch_rv': {}, 'gaia_dr4_radius': {}}
    recs = []
    for tic, P, t0, dur, dep, ot, notes in rows:
        if 'Gaia DR4 epoch' in (notes or '') or tic not in hosts or ot is None:
            continue
        t0b = t0 - 2457000.0 if t0 and t0 > 2e6 else t0     # the candidate table keeps T0 in BTJD for every mission
        hid = hosts[tic][0]
        rec = dict(tic=tic, objtype_old=ot, source_id=hid)
        new, pre, extra = ot, [], []
        hp = ph.get(hid)
        host = g_band(hp['g_obs_time'], hp['g_flux']) if hp is not None else None
        nbs = []
        for sid, sep, gm in nbsel.get(tic, []):
            d = ph.get(sid)
            if d is not None:
                nbs.append((sid, sep, gm - hosts[tic][1], *g_band(d['g_obs_time'], d['g_flux'])))
        if new in ('planet', 'brown dwarf or low-mass star', 'unclassified'):
            v, note, inf = phot_test(host, nbs, P, t0b, dur, dep)
            rec.update({f'phot_{k}': x for k, x in inf.items()})
            if v:
                counts['gaia_epoch_phot'].setdefault(f'{new} -> eclipsing binary', []).append(tic)
                new = 'eclipsing binary'
                pre.append(note)
            elif note:
                extra.append(note)
        r = rv.get(hid)
        if r is not None:
            m1 = classify.stellar_mass(con, tic)
            mnote = '' if m1 else ' (host mass 1 M_sun assumed)'
            v, note, inf = rv_test(*valid_rv(r), P, t0b, m1 or 1.0, classify.M_MAX_MJ, classify.MSTAR_MIN)
            rec.update({f'rv_{k}': x for k, x in inf.items()})
            if note:
                note += mnote
            if v and new in ('planet', 'brown dwarf or low-mass star'):
                nn = 'eclipsing binary' if v is True else 'brown dwarf or low-mass star'
                if nn != new:
                    counts['gaia_epoch_rv'].setdefault(f'{new} -> {nn}', []).append(tic)
                    new = nn
                    pre.append(note)
                else:
                    extra.append(note)
            elif note:
                extra.append(note)
        rf = fl.get(hid)
        if new == ot:                              # only a class still resting on the catalogue radius
            nr, note = radius_test(new, notes, rf)
            if nr:
                counts['gaia_dr4_radius'].setdefault(f'{new} -> {nr}', []).append(tic)
                new = nr
                pre.append(note)
            elif note:
                extra.append(note)
        rec.update(objtype_new=new, r_flame=rf)
        recs.append(rec)
        if not (pre or extra):
            continue
        # a test that changes the class goes in front of the class reason (as in classify.gaia_recheck), so that the
        # reason names it first; the other DR4 results go at the end of the notes, leaving the class reason as it was
        body = notes or ''
        if pre:
            i = body.rfind('class: ')
            j = body.find('(', i) if i >= 0 else -1
            head = f"class: {new} (Gaia DR4 epoch tests: {'; '.join(pre)}; "
            body = body[:i] + head + body[j + 1:] if j >= 0 else f"{body}; {head.rstrip('; ')})"
        if extra:
            body += f"; Gaia DR4 epoch notes: {'; '.join(extra)}"
        if not dry:
            con.execute('UPDATE candidate SET objtype=?, notes=?, updated=? WHERE tic=?',
                        (new, body, time.strftime('%Y-%m-%d %H:%M'), tic))
    if not dry:
        con.commit()
    for k, v in counts.items():
        for ch, tics in sorted(v.items()):
            log(f'{k:16s} {ch:45s} {len(tics)}: ' + ' '.join(map(str, tics)))
    return counts, recs
