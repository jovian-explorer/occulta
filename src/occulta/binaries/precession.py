"""Changing eclipses of an eccentric binary: depth systematics, a per-sector eclipse model with its own inclination
and argument of periastron, and the apsidal rate expected from tides, rotation and general relativity.

1. Depth systematics. The eclipses of every TESScut sector are measured with square apertures of 1, 3, 5 and 7
   pixels and with two backgrounds (median and 20th percentile of the pixels outside a 5 x 5 box). If the fading were
   an artefact of the photometry, the depths of one sector would scatter over these choices by as much as they change
   between sectors.
2. Eclipse model. Two limb-darkened spheres on a Keplerian orbit (quadratic limb darkening, the eclipsed flux
   integrated over 400 annuli). The radius ratio k = R2/R1, the scaled separation a/R1, the eccentricity e, the
   surface-brightness ratio J and the third light L3 (the 1.7-arcsec visual companion and neighbours inside the
   aperture) are common to all sectors; the inclination i, the argument of periastron omega and the time of primary
   conjunction are fitted in each sector. The errors come from a bootstrap over the eclipses (whole eclipses resampled).
3. Apsidal rate. omega-dot from the fitted omega against time is compared with the classical rate of the tidal and
   rotational distortion (Kopal 1978; Claret & Gimenez 2010, apsidal constants k2 from Claret 2004 for the masses
   given) plus the relativistic rate (Gimenez 1985).
Usage: occulta binaries precession <TIC> <ra> <dec> <P_d> <T0_btjd> [M1 M2 k2_1 k2_2]
Writes binaries/eb/precession/<TIC>.json and <TIC>.png."""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from .. import paths

OUT = paths.BIN / 'eb' / 'precession'
U_PRI, U_SEC = (0.22, 0.30), (0.33, 0.25)     # quadratic limb darkening, TESS band: A2 (7600 K) and an F/G companion
APERTURES = (1, 3, 5, 7)
N_ANN = 400
WIN_D = 0.45                                   # eclipse windows: +-0.45 d around each conjunction


# ---- photometry -------------------------------------------------------------------------------------------------
def cutouts(tic, ra, dec, size=11):
    from astroquery.mast import Tesscut
    from astropy.coordinates import SkyCoord
    work = paths.HOME / 'data' / 'cache' / f'tesscut_{tic}'
    work.mkdir(parents=True, exist_ok=True)
    have = sorted(work.glob('*.fits'))
    if have:
        return have
    return [p['Local Path'] for p in Tesscut.download_cutouts(coordinates=SkyCoord(ra, dec, unit='deg'), size=size,
                                                                  path=str(work))]


def phot(path, n_ap, bkg='median'):
    from astropy.io import fits
    with fits.open(path) as h:
        d = h[1].data
        t, cube, q = np.asarray(d['TIME'], float), np.asarray(d['FLUX'], float), np.asarray(d['QUALITY'], int)
        sector = int(h[0].header.get('SECTOR'))
    ny, nx = cube.shape[1:]
    cy, cx = ny // 2, nx // 2
    yy, xx = np.mgrid[:ny, :nx]
    bmask = (np.abs(yy - cy) > 2) | (np.abs(xx - cx) > 2)
    amask = (np.abs(yy - cy) <= n_ap // 2) & (np.abs(xx - cx) <= n_ap // 2)
    b = np.nanmedian(cube[:, bmask], axis=1) if bkg == 'median' else np.nanpercentile(cube[:, bmask], 20, axis=1)
    f = np.nansum(cube[:, amask], axis=1) - amask.sum() * b
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0) & (f > 0)
    return sector, t[ok], f[ok]


def normalise(t, f, P, t0, ph2, w_d=0.3):
    """Flux over a running out-of-eclipse median (1-d window), both eclipses masked."""
    ph = ((t - t0) / P) % 1
    oot = (np.minimum(ph, 1 - ph) * P > w_d) & (np.abs(ph - ph2) * P > w_d)
    e = np.arange(t.min(), t.max() + 0.25, 0.25)
    k = np.digitize(t[oot], e)
    c = np.array([t[oot][k == i].mean() for i in np.unique(k) if (k == i).sum() > 5])
    m = np.array([np.median(f[oot][k == i]) for i in np.unique(k) if (k == i).sum() > 5])
    return f / np.interp(t, c, m)


def box_depths(t, y, P, t0, ph2, half_d):
    """Mean depth and standard error over the eclipses of one sector (box of +-half_d, one value per eclipse)."""
    out = {}
    for name, ph in (('primary', 0.0), ('secondary', ph2)):
        n = np.round((t - t0) / P - ph)
        ds = []
        for k in np.unique(n):
            tc = t0 + (k + ph) * P
            inn = np.abs(t - tc) < half_d
            if inn.sum() >= 3:
                ds.append(1 - np.nanmean(y[inn]))
        ds = np.array(ds)
        out[name] = (float(ds.mean()), float(ds.std(ddof=1) / np.sqrt(ds.size)) if ds.size > 1 else np.nan, int(ds.size))
    return out


# ---- eclipse model ----------------------------------------------------------------------------------------------
_R = (np.arange(N_ANN) + 0.5) / N_ANN


def occult(d, p, u):
    """Fraction of the flux of a quadratically limb-darkened star (radius 1) hidden by an opaque disk of radius p at
    projected separation d (arrays)."""
    mu = np.sqrt(1 - _R ** 2)
    I = 1 - u[0] * (1 - mu) - u[1] * (1 - mu) ** 2
    w = I * 2 * _R / N_ANN
    w = w / w.sum()
    d = np.atleast_1d(d)[:, None]
    r = _R[None, :]
    full = (r + d <= p)
    cosang = np.clip((r ** 2 + d ** 2 - p ** 2) / np.maximum(2 * r * d, 1e-12), -1, 1)
    part = np.where(np.abs(r - d) < p, np.arccos(cosang) / np.pi, 0.0)
    part = np.where(r + d <= p, 1.0, np.where(r >= d + p, 0.0, part))
    frac = np.where(full, 1.0, part)
    return (frac * w[None, :]).sum(axis=1)


def kepler_sep(t, P, tc, e, w, inc, aR):
    """Projected separation in units of R1, and the sign of the line-of-sight coordinate (+: star 2 in front)."""
    nu_c = np.pi / 2 - w                                  # true anomaly at primary conjunction
    E_c = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu_c / 2))
    tp = tc - (E_c - e * np.sin(E_c)) * P / (2 * np.pi)
    M = 2 * np.pi * (t - tp) / P
    E = M.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = aR * (1 - e ** 2) / (1 + e * np.cos(nu))
    x = -r * np.cos(nu + w)
    y = -r * np.sin(nu + w) * np.cos(inc)
    z = r * np.sin(nu + w) * np.sin(inc)
    return np.hypot(x, y), z


def model(t, P, tc, e, w, inc, aR, k, J, L3):
    d, z = kepler_sep(t, P, tc, e, w, inc, aR)
    L1, L2 = 1.0, J * k ** 2
    b1 = np.where(z > 0, occult(d, k, U_PRI), 0.0)
    b2 = np.where(z < 0, occult(d / k, 1 / k, U_SEC), 0.0)
    return (L1 * (1 - b1) + L2 * (1 - b2) + L3 * (L1 + L2)) / ((L1 + L2) * (1 + L3))


def fit(sectors, P, e0=0.2):
    """sectors: list of (sector, t, y, tc0, ph2). Returns the parameter dict and the residual function."""
    ns = len(sectors)

    def unpack(p):
        aR, k, e, J, L3 = p[:5]
        per = p[5:].reshape(ns, 3)                         # inc (deg), omega (deg), dtc (d)
        return aR, k, e, J, L3, per

    def res(p):
        aR, k, e, J, L3, per = unpack(p)
        out = []
        for (s, t, y, tc0, ph2), (inc, w, dtc) in zip(sectors, per):
            out.append(y - model(t, P, tc0 + dtc, e, np.radians(w), np.radians(inc), aR, k, J, L3))
        return np.concatenate(out)
    p0 = [3.4, 0.7, e0, 0.6, 0.05]
    lo = [1.5, 0.2, 0.0, 0.05, 0.0]
    hi = [15, 2.0, 0.6, 3.0, 1.0]
    for s, t, y, tc0, ph2 in sectors:
        ecw = np.pi / 2 * (ph2 - 0.5)
        p0 += [85.0, np.degrees(np.arccos(np.clip(ecw / e0, -1, 1))), 0.0]
        lo += [60.0, -180.0, -0.05]
        hi += [90.0, 180.0, 0.05]
    return unpack, res, np.array(p0), np.array(lo), np.array(hi)


# ---- apsidal rate -----------------------------------------------------------------------------------------------
def apsidal_expected(P, e, m1, m2, r1, r2, k21, k22, sync_peri=True):
    """Classical and relativistic apsidal rates (degrees per year). r = R/a. Rotation: pseudo-synchronous at
    periastron when sync_peri, otherwise synchronous with the mean motion."""
    f = (1 - e ** 2) ** -2
    g = (8 + 12 * e ** 2 + e ** 4) * (1 - e ** 2) ** -5 / 8
    rot2 = (1 + e) / (1 - e) ** 3 if sync_peri else 1.0          # (Omega / Omega_K)^2
    c1 = r1 ** 5 * (rot2 * (1 + m2 / m1) * f + 15 * m2 / m1 * g)
    c2 = r2 ** 5 * (rot2 * (1 + m1 / m2) * f + 15 * m1 / m2 * g)
    w_cl = 360 * (k21 * c1 + k22 * c2)                          # degrees per orbit
    w_gr = 5.45e-4 / (1 - e ** 2) * ((m1 + m2) / P) ** (2 / 3)  # degrees per orbit (Gimenez 1985)
    per_yr = 365.25 / P
    return w_cl * per_yr, w_gr * per_yr


def checked_depths(syst):
    """Per-sector eclipse depths over the apertures of 3, 5 and 7 pixels and both backgrounds (the 1-pixel aperture
    loses too much of the star). Returns {sector: {'primary': (depth, error, n), 'secondary': ...}} in fractional flux.
    The error adds the scatter over the photometric choices and the mean formal error of the box depths in quadrature."""
    out = {}
    for s, v in syst.items():
        out[s] = {}
        for nm in ('primary', 'secondary'):
            x = np.array([[w[nm][0], w[nm][1]] for k, w in v.items() if k[:3] in ('ap3', 'ap5', 'ap7')])
            out[s][nm] = (float(x[:, 0].mean()), float(np.hypot(x[:, 0].std(ddof=1), x[:, 1].mean())), int(len(x)))
    return out


def mirrored_start(sol, ns):
    """Sign of e sin(omega). The light curve fixes e cos(omega) from the timing of the secondary eclipse, and e sin(omega)
    from the ratio of the eclipse durations, whose sign is a branch ambiguity omega -> -omega. The joint fit is repeated
    from the mirrored start of every sector (see the branch test in main)."""
    p1 = sol.x.copy()
    for j in range(ns):
        p1[5 + 3 * j + 1] = -p1[5 + 3 * j + 1]
    return p1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    tic, ra, dec, P, T0 = int(argv[0]), *map(float, argv[1:5])
    m1, m2, k21, k22 = (list(map(float, argv[5:9])) + [None] * 4)[:4] if len(argv) > 5 else (2.3, 1.3, 0.0025, 0.006)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    paths_ = cutouts(tic, ra, dec)
    # ---- 1. depth systematics: every aperture and background in every sector
    syst, series = {}, {}
    for pth in paths_:
        s, t, f = phot(pth, 3)
        ph2 = None
        # secondary phase of this sector: deepest box over phases 0.3-0.7 (aperture 3, median background)
        trial = np.arange(0.3, 0.7, 0.0005)
        best = (np.inf, 0.6)
        for ph in trial:
            x = ((t - T0) / P - ph + 0.5) % 1 - 0.5
            inn = np.abs(x * P) < 0.08
            if inn.sum() > 3:
                v = np.median(f[inn]) / np.median(f)
                best = min(best, (v, ph))
        ph2 = best[1]
        tcs = T0 + np.round((np.median(t) - T0) / P) * P
        syst[s] = {}
        for n_ap in APERTURES:
            for bkg in ('median', 'p20'):
                s_, t_, f_ = phot(pth, n_ap, bkg)
                y = normalise(t_, f_, P, T0, ph2)
                syst[s][f'ap{n_ap}_{bkg}'] = box_depths(t_, y, P, T0, ph2, 0.06)
        y = normalise(t, f, P, T0, ph2)
        ph = ((t - T0) / P) % 1
        win = (np.minimum(ph, 1 - ph) * P < WIN_D) | (np.abs(ph - ph2) * P < WIN_D)
        m = win & np.isfinite(y)
        series[s] = (t[m], y[m], ph2)
        print(f'sector {s}: secondary phase {ph2:.4f}; primary depth over apertures/backgrounds '
              + ', '.join(f"{k} {v['primary'][0] * 100:.2f}" for k, v in syst[s].items()), flush=True)
    secs = sorted(series)
    # ---- 2. joint eclipse model
    sectors = []
    for s in secs:
        t, y, ph2 = series[s]
        tc0 = T0 + np.round((np.median(t) - T0) / P) * P
        sectors.append((s, t, y, tc0, ph2))
    unpack, res, p0, lo, hi = fit(sectors, P)
    sol = least_squares(res, p0, bounds=(lo, hi), x_scale='jac', max_nfev=4000)
    # branch test: the fit is repeated from the mirrored start (omega -> -omega in every sector); the branch with the
    # lower residual is kept, and the other one is reported with its chi-square excess
    sol_a = sol
    sol_b = least_squares(res, mirrored_start(sol_a, len(sectors)), bounds=(lo, hi), x_scale='jac', max_nfev=4000)
    sol = sol_a if sol_a.cost <= sol_b.cost else sol_b
    other = sol_b if sol is sol_a else sol_a
    aR, k, e, J, L3, per = unpack(sol.x)
    rms = float(np.std(sol.fun))
    dchi2 = float(2 * (other.cost - sol.cost) / rms ** 2)
    esin_best = float(np.mean(e * np.sin(np.radians(per[:, 1]))))
    ob = unpack(other.x)
    print(f'fit: a/R1 {aR:.3f} k {k:.3f} e {e:.4f} J {J:.3f} L3 {L3:.3f}; rms {rms * 1e6:.0f} ppm; mean e sin w {esin_best:+.3f}',
          flush=True)
    print(f'branch test: other branch a/R1 {ob[0]:.3f} k {ob[1]:.3f} e {ob[2]:.4f} J {ob[3]:.3f} omega {np.round(ob[5][:, 1], 1)}; '
          f'rms {np.std(other.fun) * 1e6:.0f} ppm; chi2 excess {dchi2:.0f}; start status {sol_a.status}/{sol_b.status}', flush=True)
    w2 = ob[5][:, 1]
    # bootstrap over eclipses: resample the eclipse windows of each sector with replacement
    boots = []
    for b in range(40):
        bs = []
        for (s, t, y, tc0, ph2) in sectors:
            n = np.round((t - tc0) / P * 2) / 2                   # half-orbit index: primary and secondary windows
            ids = np.unique(n)
            pick = rng.choice(ids, ids.size)
            idx = np.concatenate([np.where(n == i)[0] for i in pick])
            bs.append((s, t[idx], y[idx], tc0, ph2))
        _, rb, _, _, _ = fit(bs, P)
        try:
            sb = least_squares(rb, sol.x, bounds=(lo, hi), x_scale='jac', max_nfev=800)
            boots.append(sb.x)
        except Exception:
            pass
    boots = np.array(boots)
    err = np.std(boots, axis=0) if len(boots) > 5 else np.full(sol.x.size, np.nan)
    _, _, _, _, _, per_e = unpack(err)
    yrs = {13: 2019.54, 66: 2023.46, 93: 2025.46, 104: 2026.37}
    rows = []
    for (s, *_), (inc, w, dtc), (ei, ew, _) in zip(sectors, per, per_e):
        rows.append({'sector': s, 'year': yrs.get(s), 'inc_deg': inc, 'inc_err': ei, 'omega_deg': w, 'omega_err': ew,
                     'ecosw': e * np.cos(np.radians(w)), 'esinw': e * np.sin(np.radians(w))})
        print(f"sector {s}: i {inc:.2f} +- {ei:.2f} deg, omega {w:.2f} +- {ew:.2f} deg, e cos w {rows[-1]['ecosw']:.4f}")
    # ---- 3. apsidal rate: observed against expected
    yr = np.array([r['year'] for r in rows]); om = np.array([r['omega_deg'] for r in rows])
    oe = np.array([r['omega_err'] for r in rows]); ii = np.array([r['inc_deg'] for r in rows])
    ie = np.array([r['inc_err'] for r in rows])
    wt = 1 / np.maximum(oe, 0.05) ** 2
    A = np.vstack([np.ones_like(yr), yr - yr.mean()]).T
    cov = np.linalg.inv(A.T @ (A * wt[:, None]))
    cw = cov @ A.T @ (wt * om)
    wt_i = 1 / np.maximum(ie, 0.01) ** 2
    covi = np.linalg.inv(A.T @ (A * wt_i[:, None]))
    ci = covi @ A.T @ (wt_i * ii)
    r1, r2 = 1 / aR, k / aR
    w_cl, w_gr = apsidal_expected(P, e, m1, m2, r1, r2, k21, k22)
    w_cl_s, _ = apsidal_expected(P, e, m1, m2, r1, r2, k21, k22, sync_peri=False)
    out = {'tic': tic, 'period_d': P, 'fit': {'aR1': aR, 'k': k, 'e': e, 'J': J, 'L3': L3, 'rms_ppm': rms * 1e6,
                                              'errors': dict(zip(['aR1', 'k', 'e', 'J', 'L3'], err[:5].tolist()))},
           'sectors': rows, 'depth_systematics': syst,
           'omega_dot_obs_deg_yr': float(cw[1]), 'omega_dot_obs_err': float(np.sqrt(cov[1, 1])),
           'inc_dot_obs_deg_yr': float(ci[1]), 'inc_dot_obs_err': float(np.sqrt(covi[1, 1])),
           'omega_dot_classical_deg_yr': w_cl, 'omega_dot_classical_sync_mean_motion': w_cl_s,
           'omega_dot_gr_deg_yr': w_gr, 'assumed': {'M1': m1, 'M2': m2, 'k2_1': k21, 'k2_2': k22, 'u1': U_PRI, 'u2': U_SEC},
           'n_boot': int(len(boots)), 'depth_checked': checked_depths(syst),
           'branch_test': {'kept_mean_esinw': esin_best, 'delta_chi2_other_branch': dchi2, 'omega_other_branch_deg': w2.tolist(),
                           'other_branch_fit': dict(zip(['aR1', 'k', 'e', 'J', 'L3'], map(float, ob[:5]))),
                           'rms_other_branch_ppm': float(np.std(other.fun) * 1e6)}}
    print(f"omega-dot observed {cw[1]:.3f} +- {np.sqrt(cov[1, 1]):.3f} deg/yr; expected classical {w_cl:.3f} "
          f"(synchronous {w_cl_s:.3f}) + relativistic {w_gr:.4f} deg/yr; di/dt {ci[1]:.3f} +- {np.sqrt(covi[1, 1]):.3f} deg/yr")
    (OUT / f'{tic}.json').write_text(json.dumps(out, indent=1, default=float))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(sectors), figsize=(3 * len(sectors), 5), squeeze=False)
    for j, ((s, t, y, tc0, ph2), (inc, w, dtc)) in enumerate(zip(sectors, per)):
        for row, ph in ((0, 0.0), (1, ph2)):
            x = (((t - tc0) / P - ph + 0.5) % 1 - 0.5) * P
            m = np.abs(x) < WIN_D
            ax[row, j].plot(x[m] * 24, y[m], '.', ms=1.5, color='0.5')
            xs = np.linspace(-WIN_D, WIN_D, 400)
            tt = tc0 + ph * P + xs
            ax[row, j].plot(xs * 24, model(tt, P, tc0 + dtc, e, np.radians(w), np.radians(inc), aR, k, J, L3), 'C3-', lw=1)
            ax[row, j].set_xlabel('Time From Eclipse (h)')
        ax[0, j].set_ylabel('Relative Flux')
    fig.tight_layout(); fig.savefig(OUT / f'{tic}.png', dpi=120); plt.close(fig)
    return out


if __name__ == '__main__':
    main()
