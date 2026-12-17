"""False-positive probabilities of the planet candidates with TRICERATOPS (Giacalone et al. 2021).

For each candidate, TRICERATOPS queries the TIC sources within 10 pixels, projects them onto TESScut (or Kepler/K2
pixel) images of up to MAX_SECTORS units, computes the depth each source would need if it were the eclipsed star, and
compares the likelihood of the folded light curve under the planet, eclipsing-binary, hierarchical and background
scenarios on the target and on every neighbour that can produce the depth. FPP is the total probability of all
false-positive scenarios and NFPP that of the scenarios on resolved neighbours.

The folded light curve is the detrended series of `occulta classify --lc --keep` (data/cache/cls_<TIC>/series.npz),
binned within 2.5 transit durations of mid-transit. The aperture is 3 x 3 pixels around the target for TESS (close to
the QLP apertures of stars of T = 10-13) and the TRICERATOPS default of 5 x 5 Kepler pixels otherwise. Since the QLP
flux is not corrected for dilution, depths and light curves are passed as raw aperture values
(dilution_corrected=False). Thresholds of Giacalone et al. (2021): FPP < 0.015 and NFPP < 0.001 validate a planet,
FPP < 0.5 and NFPP < 0.001 mark a likely planet, and NFPP > 0.1 marks a likely nearby false positive.

Results go to summary.json (key 'fpp') of each candidate and to findings/fpp.csv.
Usage: occulta fpp [--objtype planet] [--workers N] [--draws N] [TIC ...]"""
import argparse, csv, json, os, time
import numpy as np

from . import sources

MAX_SECTORS = 3            # TESScut images per target: the three units with the most in-transit points
N_DRAWS = 1_000_000        # Monte Carlo draws per scenario (TRICERATOPS default)
FPP_VALID, FPP_LIKELY, NFPP_VALID, NFPP_NEARBY = 0.015, 0.5, 1e-3, 0.1
TRIES = 3


def verdict(fpp, nfpp):
    """Disposition of Giacalone et al. (2021), Section 4."""
    if not np.isfinite(fpp) or not np.isfinite(nfpp):
        return 'not computed'
    if nfpp > NFPP_NEARBY:
        return 'likely nearby false positive'
    if fpp < FPP_VALID and nfpp < NFPP_VALID:
        return 'validatable'
    if fpp < FPP_LIKELY and nfpp < NFPP_VALID:
        return 'likely planet'
    return 'ambiguous'


TIER_A_FPP, TIER_A_NFPP = 0.5, 0.1      # tier a: TRICERATOPS FPP below this and NFPP below that (likely planet, no nearby source)
TIER_B_RJ, TIER_B_RJ_USP, TIER_B_USP_D = 1.5, 1.0, 1.0   # tier b: Rp above 1.5 R_J, or above 1 R_J inside 1 d (not tier a)


def tier(rp_rj, period_d, fpp, nfpp):
    """Planet-candidate tier: 'a' (FPP < 0.5 and NFPP < 0.1), else 'b' (Rp > 1.5 R_J, or > 1 R_J at P < 1 d: radii that
    are hard to reach for a planet and that the Gaia/TIC dilution may still inflate), else 'c' (all other planet
    candidates). A candidate without a TRICERATOPS result cannot be tier a."""
    if np.isfinite(fpp) and np.isfinite(nfpp) and fpp < TIER_A_FPP and nfpp < TIER_A_NFPP:
        return 'a'
    if rp_rj is not None and np.isfinite(rp_rj) and (rp_rj > TIER_B_RJ or (rp_rj > TIER_B_RJ_USP and period_d < TIER_B_USP_D)):
        return 'b'
    return 'c'


def fold(T, Y, P, t0, t14_d):
    """Binned folded light curve within 2.5 durations: (time from mid-transit [d], flux around 1, flux error)."""
    x = (((T - t0) / P + 0.5) % 1 - 0.5) * P
    m = np.abs(x) < 2.5 * t14_d
    x, y = x[m], Y[m]
    if x.size <= 1000:      # sparse (30-min cadence, few transits): every point, no binning
        o = np.argsort(x)
        xb, yb = x[o], y[o]
    else:
        w = max(2 / 1440, t14_d / 40)
        edges = np.arange(-2.5 * t14_d, 2.5 * t14_d + w, w)
        k = np.digitize(x, edges)
        xb = np.array([x[k == i].mean() for i in np.unique(k) if (k == i).sum() >= 3])
        yb = np.array([y[k == i].mean() for i in np.unique(k) if (k == i).sum() >= 3])
    oot = np.abs(xb) > 0.75 * t14_d
    err = float(np.std(yb[oot])) if oot.sum() >= 5 else float(np.std(yb))
    return xb, 1 + yb - np.median(yb[oot]) if oot.any() else 1 + yb, err


def _patch_gaia():
    """TRICERATOPS draws its field-star population from the ESA Gaia archive and silently drops the background
    scenarios (DTP, DEB, BTP, BEB) when that archive fails, which lowers the FPP. While the archive is down the same
    Gaia DR3 columns are taken from the VizieR mirrors (planets._vizier); the result records which source served."""
    import re
    from astroquery.gaia import Gaia
    from . import planets
    if getattr(Gaia, '_occulta_patched', False):
        return
    real, real_a = Gaia.launch_job, Gaia.launch_job_async

    class _Job:
        def __init__(self, t):
            self.t = t

        def get_results(self):
            return self.t

    def via_vizier(adql):
        m = re.search(r"CIRCLE\('ICRS', ([-0-9.e]+), ([-0-9.e]+), ([-0-9.e]+)\)\) AND phot_g_mean_mag < ([0-9.]+)", adql)
        if not m:
            raise RuntimeError('ESA Gaia archive failed and the query has no VizieR equivalent')
        ra, dec, r, gl = map(float, m.groups())
        t = planets._vizier('I/355/gaiadr3', 'Gmag,BPmag,RPmag,Plx,RPlx',
                            **{'-c': f'{ra} {dec}', '-c.rd': r, 'Gmag': f'<{gl}'})
        for a_, b_ in (('Gmag', 'phot_g_mean_mag'), ('BPmag', 'phot_bp_mean_mag'), ('RPmag', 'phot_rp_mean_mag'),
                       ('Plx', 'parallax'), ('RPlx', 'parallax_over_error')):
            t.rename_column(a_, b_)
        os.environ['OCCULTA_FPP_GAIA'] = 'VizieR mirror'
        return t

    def wrap(fn):
        def f(query, *a, **k):
            try:
                return fn(query, *a, **k)
            except Exception:
                return _Job(via_vizier(query))
        return f
    Gaia.launch_job, Gaia.launch_job_async = wrap(real), wrap(real_a)
    Gaia._occulta_patched = True


def run_one(tic, P, t0, t14_h, depth_ppm, T, Y, U, draws=N_DRAWS, ra=None, dec=None):
    import triceratops.triceratops as tr
    _patch_gaia()
    os.environ['OCCULTA_FPP_GAIA'] = 'ESA archive'
    mission = sources.mission_of(tic)
    ID = tic - sources.KEP_OFF if mission == 'Kepler' else tic - sources.K2_OFF if mission == 'K2' else tic
    t14 = t14_h / 24
    x = np.abs((((T - t0) / P + 0.5) % 1 - 0.5) * P) < t14 / 2
    units, n_in = np.unique(U[x], return_counts=True)
    order = units[np.argsort(-n_in)]
    secs = [int(u) - (3000 if mission == 'Kepler' else 2000 if mission == 'K2' else 0) for u in order[:MAX_SECTORS]]
    if mission == 'TESS':
        secs = [s for s in secs if s < 1000]
    if not secs:
        raise RuntimeError('no unit with in-transit data')
    last = None
    for k in range(TRIES):
        try:
            # Kepler and K2 targets: the coordinates of the star table, since TRICERATOPS otherwise resolves them at CDS
            kw = dict(ra=ra, dec=dec) if mission != 'TESS' and ra is not None else {}
            tg = tr.target(ID=ID, sectors=np.array(secs), mission=mission, **kw)
            if not len(tg.pix_coords):
                raise RuntimeError('no pixel images')
            break
        except Exception as e:
            last = e
            time.sleep(30 * (k + 1))
    else:
        raise RuntimeError(f'TRICERATOPS target failed: {last}')
    aps = None
    if mission == 'TESS':
        aps = []
        for pc in tg.pix_coords:
            c, r = np.round(pc[0])
            aps.append(np.array([[c + i, r + j] for i in (-1, 0, 1) for j in (-1, 0, 1)]))
    tg.calc_depths(tdepth=depth_ppm / 1e6, all_ap_pixels=aps, dilution_corrected=False)
    xb, fb, err = fold(T, Y, P, t0, t14)
    exptime = float(np.median(np.diff(T))) if T.size > 1 else 0.00139
    tg.calc_probs(time=xb, flux_0=fb, flux_err_0=err, P_orb=float(P), N=draws, parallel=False, verbose=0,
                  exptime=min(exptime, 0.0208), dilution_corrected=False)
    probs = tg.probs.sort_values('prob', ascending=False)
    top = [(str(r.scenario), int(r.ID), float(r.prob)) for r in probs.head(3).itertuples()]
    n_near = int(np.sum(tg.stars['tdepth'].values[1:] < 1.0)) if 'tdepth' in tg.stars else -1
    return {'fpp': float(tg.FPP), 'nfpp': float(tg.NFPP), 'verdict': verdict(tg.FPP, tg.NFPP), 'units': secs,
            'n_neighbours_possible': n_near, 'top_scenarios': top, 'n_points': int(xb.size), 'flux_err': err,
            'draws': draws, 'computed': time.strftime('%Y-%m-%d %H:%M'),
            'field_stars': 'none (background scenarios skipped)' if not getattr(tg, 'trilegal_fname', None)
            else os.environ.get('OCCULTA_FPP_GAIA', '')}


def one(args):
    """Worker: one candidate from its cached series; returns (tic, result dict)."""
    tic, P, t0, t14_h, depth_ppm, home, draws = args
    from . import paths
    cache = paths.HOME / 'data' / 'cache' / f'cls_{tic}' / 'series.npz'
    try:
        z = np.load(cache)
        if 'U' not in z.files:
            raise RuntimeError('series.npz without units: rerun occulta classify --lc --keep')
        t0b = t0 - 2457000.0 if t0 > 2e6 else t0
        import sqlite3
        con = sqlite3.connect(paths.HOME / 'data' / 'hunt.db')
        pos = con.execute('SELECT ra, dec FROM star WHERE sid=?', (tic,)).fetchone() or (None, None)
        con.close()
        res = run_one(tic, P, t0b, t14_h, depth_ppm, z['T'], z['Y'], z['U'], draws, *pos)
    except Exception as e:
        res = {'fpp': np.nan, 'nfpp': np.nan, 'verdict': 'not computed', 'error': f'{type(e).__name__}: {e}'[:300]}
    p = paths.HOME / 'findings' / sources.name_of(tic).replace(' ', '') / 'summary.json'
    if p.exists():
        s = json.loads(p.read_text())
        s['fpp'] = res
        p.write_text(json.dumps(s, indent=1, default=float))
    return tic, res


def run(objtype='planet', tics=None, workers=8, draws=N_DRAWS):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from . import survey
    con = survey.db()
    rows = con.execute("SELECT tic, period, t0, dur_h, depth_ppm FROM candidate WHERE status IN ('ready','reviewed',"
                       "'review_user') AND objtype=?", (objtype,)).fetchall()
    if tics:
        rows = [r for r in rows if r[0] in set(tics)]
    out = survey.FIND / 'fpp.csv'
    done = set()
    if out.exists():
        done = {int(r['tic']) for r in csv.DictReader(open(out)) if r['verdict'] != 'not computed'}
    jobs = []
    for tic, P, t0, dur, dep in rows:
        if tic in done:
            continue
        p = survey.FIND / sources.name_of(tic).replace(' ', '') / 'summary.json'
        s = json.loads(p.read_text()) if p.exists() else {}
        jobs.append((tic, s.get('period_d') or P, s.get('t0_bjd') or t0, s.get('t14_h') or dur,
                     s.get('depth_ppm') or dep, str(survey.ROOT), draws))
    new = not out.exists()
    with open(out, 'a', newline='') as f, ProcessPoolExecutor(workers) as ex:
        w = csv.writer(f)
        if new:
            w.writerow(['tic', 'fpp', 'nfpp', 'verdict', 'top_scenario', 'units', 'error'])
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            tic, r = fu.result()
            w.writerow([tic, r['fpp'], r['nfpp'], r['verdict'], (r.get('top_scenarios') or [('', 0, 0)])[0][0],
                        ' '.join(map(str, r.get('units', []))), r.get('error', '')])
            f.flush()
            print(time.strftime('%H:%M'), tic, r['verdict'], r.get('fpp'), r.get('nfpp'), r.get('error', ''), flush=True)


def main(argv):
    ap = argparse.ArgumentParser(prog='occulta fpp', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--objtype', default='planet')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--draws', type=int, default=N_DRAWS)
    ap.add_argument('tic', type=int, nargs='*')
    a = ap.parse_args(argv)
    run(a.objtype, a.tic, a.workers, a.draws)
