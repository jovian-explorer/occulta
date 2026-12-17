"""Which vetted candidates are already known?  Period-aware cross-match of the ready candidates with the planet and
eclipsing-binary catalogues.

A candidate is "recovered" (independently found by occulta, but not new) when a catalogue lists the same star, by TIC
number or within MATCH_ARCSEC of its position, with a period equal to the candidate period P, to 2P or to P/2 within
REL_TOL (a BLS or a QLP search often locks on a harmonic, and the catalogue period may be the half or the double).
The catalogues are read from one folder of plain files (fetch() writes them):

    planet:  NASA Exoplanet Archive confirmed planets (pscomppars), TOI table, K2 candidates and Kepler cumulative
             KOI table; ExoFOP TOI and CTOI lists; the internal known table of the survey database
    EB:      Villanova TESS EB catalogue (Prsa et al. 2022), Kepler EB catalogue (Kirk et al. 2016), TESS Ten Thousand
             Catalog (Kostov et al. 2025), TESS OBAF eclipsing binaries, Gaia DR3 eclipsing binaries (period = 1 /
             frequency), Gaia DR4 eclipsing binaries within BLEND_ARCSEC (gaia_dr4_nb.csv, written by fetch_dr4),
             VSX eclipsing types and SIMBAD eclipsing-binary types (no period: star-level only)
    literature: T16 planet hunt (Roth et al. 2026, multi- and single-transit tables), the published FFI searches and
             Kepler single-event lists copied into arxiv_entries.csv (optional t0, ra, dec columns)
    TCE:     the RAVEN table of unvetted threshold-crossing events (Lafarga et al. 2026); such rows are written to the
             match table for the record but never make a candidate known

Matches are returned as a table with one row per (candidate, catalogue entry); decide() reduces it to one verdict per
candidate: 'recovered' (period-compatible match), 'known_variable' (the period of a catalogued pulsator or rotator, or a
harmonic of it), 'known_star' (the star is listed with another period; kept as a note, never as a new detection when
the catalogue says eclipsing binary). A catalogued star between MATCH_ARCSEC and BLEND_ARCSEC (two TESS pixels) counts
only at a related period, since its signal then reaches the candidate's aperture.

    occulta recovered [--catalogues DIR] [--out FILE.csv]
"""
import csv
import io
import re
import sys
from pathlib import Path

import numpy as np

REL_TOL = 0.015            # fractional period agreement
MATCH_ARCSEC = 10.0        # within this separation the catalogue star is the candidate star (3 TESS pixels would blend)
BLEND_ARCSEC = 42.0        # two TESS pixels: a catalogued signal this close, at a related period, is the same signal blended
GAIA_SAME_ARCSEC = 3.0     # a Gaia source this close is the candidate star itself
RELATIONS = (('P', 1.0), ('2P', 2.0), ('P/2', 0.5), ('3P', 3.0), ('P/3', 1 / 3))
EB_VSX = ('E', 'EA', 'EB', 'EW', 'EC', 'ED', 'ELL', 'GS', 'AR', 'D', 'DM', 'DS', 'DW', 'K', 'KE', 'KW', 'SD', 'DC', 'PN')
EB_SIMBAD = ('EB*', 'Al*', 'bL*', 'WU*', 'EP*', 'EB?', 'Al?', 'SB*', 'SB?')


def period_relation(p, q, tol=REL_TOL):
    """'P', '2P' or 'P/2' when the candidate period p equals q, 2q or q/2 within tol, otherwise None.
    '2P' reads: the candidate period is twice the catalogue period."""
    try:
        p, q = float(p), float(q)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(p) and np.isfinite(q)) or p <= 0 or q <= 0:
        return None
    best = None
    for name, f in RELATIONS:
        err = abs(p / q - f) / f
        if err < tol and (best is None or err < best[0]):
            best = (err, name)
    return best[1] if best else None


def phase_consistent(t0_a, p_a, t0_b, p_b, rel, dur_d=0.2):
    """Whether two ephemerides (BTJD) put a transit at the same time: at the shorter common period the transit times
    must agree to within dur_d. None when an epoch is missing."""
    try:
        t0_a, t0_b, p_a, p_b = float(t0_a), float(t0_b), float(p_a), float(p_b)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite([t0_a, t0_b, p_a, p_b])):
        return None
    p = min(p_a, p_b)
    d = (t0_a - t0_b + 0.5 * p) % p - 0.5 * p
    return bool(abs(d) < max(dur_d, 0.02 * p))


def on_ephemeris(c, t0):
    """Whether a catalogue transit time t0 (BTJD) falls on the candidate ephemeris within half the candidate's transit
    duration, so that it is one of the candidate's own transits."""
    try:
        p, tc, half = float(c['period']), float(c['t0']), float(c['dur_h']) / 48
        t0 = float(t0)
    except (KeyError, TypeError, ValueError):
        return False
    return p > 0 and abs(((t0 - tc) / p + 0.5) % 1 - 0.5) * p <= half


def _btjd(x):
    """BTJD from a full BJD catalogue epoch; None when the catalogue gives none (ExoFOP writes 0 or a blank)."""
    v = _num(x)
    return v - 2457000 if v else None


def _deg(x, hours=False):
    """Decimal degrees from a decimal or a sexagesimal string ('02:51:50.69' in hours for RA, '-15:37:57.8' for Dec);
    ExoFOP writes the TOI positions sexagesimal."""
    s = str(x or '').strip()
    if ':' not in s:
        return _num(s)
    try:
        d, m, sec = (abs(float(v)) for v in s.split(':'))
    except ValueError:
        return None
    v = (d + m / 60 + sec / 3600) * (15 if hours else 1)
    return -v if s.startswith('-') else v


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _read_asu(path):
    """VizieR ASU tab-separated file: comment lines, a header, a units line and a dashes line."""
    lines = [l for l in Path(path).read_text(encoding='utf8', errors='ignore').splitlines() if l.strip() and not l.startswith('#')]
    head = [h.strip() for h in lines[0].split('\t')]
    rows = [[x.strip() for x in l.split('\t')] for l in lines[3:] if not l.startswith('-')]
    return [dict(zip(head, r)) for r in rows if len(r) == len(head)]


def _ads(html):
    m = re.search(r'abs/([^/]+)/abstract', html or '')
    return m.group(1) if m else ''


def _short_ref(html):
    return re.sub(r'<[^>]+>', '', html or '').strip()


def load(folder):
    """List of catalogue entries: dicts with cat, kind ('planet', 'planet candidate', 'EB', 'BD', 'variable'), id (TIC
    or None), ra, dec, period, t0 (BTJD), cls (catalogue class text), ref (reference text) and bib (ADS bibcode)."""
    d = Path(folder)
    out = []

    def add(**k):
        k.setdefault('id', None); k.setdefault('period', None); k.setdefault('t0', None); k.setdefault('cls', '')
        k.setdefault('ref', ''); k.setdefault('bib', ''); k.setdefault('name', '')
        out.append(k)

    def csvrows(name):
        p = d / name
        return list(csv.DictReader(io.StringIO(p.read_text(encoding='utf8', errors='ignore')))) if p.exists() else []

    for r in csvrows('pscomppars.csv'):
        t = re.sub(r'\D', '', r.get('tic_id') or '')
        add(cat='NASA Exoplanet Archive (confirmed)', kind='planet', id=int(t) if t else None, ra=_num(r['ra']),
            dec=_num(r['dec']), period=_num(r['pl_orbper']), cls='confirmed planet', name=r['pl_name'],
            ref=_short_ref(r['disc_refname']), bib=_ads(r['disc_refname']))
    for r in csvrows('toi_nea.csv'):
        add(cat='NASA Exoplanet Archive (TOI)', kind='planet candidate', id=int(r['tid']), ra=_num(r['ra']),
            dec=_num(r['dec']), period=_num(r['pl_orbper']), t0=_btjd(r['pl_tranmid']),
            cls=f"TOI {r['tfopwg_disp']}", name=r['toidisplay'], ref='TESS Objects of Interest', bib='')
    for r in csvrows('exofop_toi.csv'):
        add(cat='ExoFOP TOI', kind='planet candidate', id=int(r['TIC ID']), ra=_deg(r.get('RA'), True), dec=_deg(r.get('Dec')),
            period=_num(r['Period (days)']), t0=_btjd(r['Epoch (BJD)']),
            cls=f"TOI {r.get('TFOPWG Disposition', '')}", name=f"TOI-{r['TOI']}", ref='ExoFOP TESS TOI list')
    for r in csvrows('exofop_ctoi.csv'):
        add(cat='ExoFOP CTOI', kind='planet candidate', id=int(r['TIC ID']), ra=_deg(r['RA'], True), dec=_deg(r['Dec']),
            period=_num(r['Period (days)']), t0=_btjd(r['Transit Epoch (BJD)']),
            cls=f"CTOI {r.get('TFOPWG Disposition', '')}", name=f"CTOI {r['CTOI']}",
            ref=f"ExoFOP CTOI ({r.get('User', '')})")
    for r in csvrows('arxiv_entries.csv'):  # tables copied from papers (cat kind id period cls ref bib; optional t0 ra dec)
        add(cat=r['cat'], kind=r['kind'], id=int(r['id']), ra=_num(r.get('ra')), dec=_num(r.get('dec')),
            period=_num(r['period']), t0=_num(r.get('t0')), cls=r['cls'], name=r.get('name') or f"TIC {r['id']}",
            ref=r['ref'], bib=r['bib'])
    for f, tab in (('t16_candidates.tab', 'multi-transit'), ('t16_single.tab', 'single-transit')):
        for r in csvrows(f):                    # T16 tables of the Harvard Dataverse (doi:10.7910/DVN/CWEUGW), BTJD epochs
            add(cat=f'T16 planet hunt ({tab})', kind='planet candidate', id=int(r['TICID']), ra=_num(r.get('ra')),
                dec=_num(r.get('dec')), period=_num(r.get('P_med')), t0=_num(r.get('Tc_med') or r.get('Tc')),
                cls='T16 candidate', name=f"T16 TIC {r['TICID']}", ref='Roth et al. 2026', bib='2026ApJS..284...19R')
    for f, kind, tab in (('raven_val_table.csv', 'planet', 'validated'), ('raven_vet_table.csv', 'planet candidate', 'vetted'),
                         ('raven_nsfp09_table.csv', 'TCE', 'unvetted TCE')):
        for r in csvrows(f):                    # RAVEN online tables (zenodo.org/records/19661443), BTJD epochs
            add(cat=f'RAVEN ({tab})', kind=kind, id=int(r['ticid']), ra=_num(r['ra']), dec=_num(r['dec']),
                period=_num(r['bls_per']), t0=_num(r['bls_t0']), cls=f'RAVEN {tab}', name=f"RAVEN TIC {r['ticid']}",
                ref='Lafarga et al. 2026', bib='2026MNRAS.548..512L')
    for r in csvrows('k2pandc.csv'):
        add(cat='K2 planets and candidates', kind='planet candidate', ra=_num(r['ra']), dec=_num(r['dec']),
            period=_num(r['pl_orbper']), cls=r['disposition'].lower(), name=r['pl_name'], ref=r['disp_refname'])
    for r in csvrows('koi.csv'):
        add(cat='Kepler KOI', kind='planet candidate', ra=_num(r['ra']), dec=_num(r['dec']), period=_num(r['koi_period']),
            cls=r['koi_disposition'].lower(), name=r['kepoi_name'], ref='Kepler cumulative KOI table')
    if (d / 'prsa2022.tsv').exists():
        for r in _read_asu(d / 'prsa2022.tsv'):
            add(cat='TESS EB catalogue', kind='EB', id=int(r['TIC']), ra=_num(r['RAJ2000']), dec=_num(r['DEJ2000']),
                period=_num(r['Per']), cls='EB', name=f"TIC {int(r['TIC'])}", ref='Prša et al. 2022', bib='2022ApJS..258...16P')
    if (d / 'kirk2016.tsv').exists():
        for r in _read_asu(d / 'kirk2016.tsv'):
            add(cat='Kepler EB catalogue', kind='EB', ra=_num(r['_RA']), dec=_num(r['_DE']), period=_num(r['Per']),
                cls='EB', name=f"KIC {r['KIC'].strip()}", ref='Kirk et al. 2016', bib='2016AJ....151...68K')
    for f, tab, dis in (('t10k_vetted.tsv', 'vetted', 'EB'), ('t10k_unvetted.tsv', 'unvetted', 'EB candidate')):
        if (d / f).exists():
            for r in _read_asu(d / f):
                if _num(r.get('Per')) is None:
                    continue
                add(cat=f'TESS Ten Thousand Catalog ({tab})', kind='EB', id=int(r['TIC']), ra=_num(r['RAJ2000']),
                    dec=_num(r['DEJ2000']), period=_num(r['Per']), cls=dis, name=f"TIC {int(r['TIC'])}",
                    ref='Kostov et al. 2025', bib='2025ApJS..279...50K')
    if (d / 'obaf.tsv').exists():
        for r in _read_asu(d / 'obaf.tsv'):
            per = _num(r.get('Per') or r.get('Porb') or r.get('P'))
            tic = _num(str(r.get('TIC')).strip())
            add(cat='TESS OBAF eclipsing binaries', kind='EB', id=int(tic) if tic else None,
                ra=_num(r.get('RAJ2000')), dec=_num(r.get('DEJ2000')), period=per, cls='EB',
                name=f"TIC {int(tic)}" if tic else '', ref='IJspeert et al. 2024', bib='2024A&A...691A.242I')
    # published FFI planet-candidate searches whose candidates did not all enter the TOI/CTOI lists (VizieR ASU files)
    if (d / 'diamante2020.tsv').exists():
        for r in _read_asu(d / 'diamante2020.tsv'):
            add(cat='DIAmante (Montalto et al. 2020)', kind='planet candidate', id=int(r['TIC']), ra=_num(r['RA_ICRS']),
                dec=_num(r['DE_ICRS']), period=_num(r['PBLS']), t0=_num(r['t0fit']), cls='DIAmante candidate',
                name=f"TIC {int(r['TIC'])}", ref='Montalto et al. 2020', bib='2020MNRAS.498.1726M')
    if (d / 'olmschenk2021.tsv').exists():
        for r in _read_asu(d / 'olmschenk2021.tsv'):
            add(cat='CNN search (Olmschenk et al. 2021)', kind='planet candidate', id=int(r['TIC']), ra=_num(r['_RA']),
                dec=_num(r['_DE']), period=_num(r['Porb']), t0=_num(r['BJD']), cls='CNN candidate',
                name=f"TIC {int(r['TIC'])}", ref='Olmschenk et al. 2021', bib='2021AJ....161..273O')
    for r in csvrows('gaia_nb.csv'):
        fq = _num(r.get('ebfreq'))
        if fq and _num(r.get('sep_arcsec')) is not None and float(r['sep_arcsec']) <= GAIA_SAME_ARCSEC:
            add(cat='Gaia DR3 eclipsing binaries', kind='EB', ra=None, dec=None, period=1 / fq, cls='EB',
                name=f"Gaia DR3 {r['source_id']}", ref='Mowlavi et al. 2023', bib='2023A&A...674A..16M',
                sid=int(r['sid']))
    for r in csvrows('gaia_dr4_nb.csv'):      # fetch_dr4: DR4 eclipsing binaries within BLEND_ARCSEC of each candidate
        fq = _num(r.get('ebfreq'))
        if fq:
            add(cat='Gaia DR4 eclipsing binaries', kind='EB', ra=None, dec=None, period=1 / fq, cls='EB',
                name=f"Gaia DR4 {r['source_id']}", ref='Gaia Collaboration 2026', bib='arXiv:2612.06191',
                sid=int(r['sid']), sep=_num(r['sep_arcsec']))
    p = d / 'vsx.tsv'
    if p.exists():
        for l in p.read_text(encoding='utf8', errors='ignore').splitlines():
            f = l.split('\t')
            if len(f) < 7 or f[1] == 'ERR':
                continue
            typ = f[2].strip()
            base = typ.split('|')[0].split('+')[0]
            kind = 'EB' if base in EB_VSX else 'variable'
            add(cat='VSX', kind=kind, ra=_num(f[4]), dec=_num(f[5]), period=_num(f[3]), cls=typ,
                name=f[1].strip(), ref='AAVSO VSX', sid=int(f[0]))
    p = d / 'simbad.csv'
    if p.exists():
        for r in csv.DictReader(io.StringIO(p.read_text(encoding='utf8'))):
            ot = r['otype']
            kind = 'EB' if ot in EB_SIMBAD else ('planet candidate' if ot in ('Pl', 'Pl?') else 'variable')
            m = re.search(r'(TIC|EPIC|KIC) (\d+)', r['id'])
            add(cat='SIMBAD', kind=kind, ra=_num(r['ra']), dec=_num(r['dec']), cls=ot, name=r['main_id'],
                ref='SIMBAD', sidname=r['id'])
    return out


def match(cands, entries, arcsec=MATCH_ARCSEC):
    """One row per (candidate, catalogue entry) on the same star. cands: dicts with tic, name, ra, dec, period, t0.
    Entries match by TIC number, by candidate sid (VSX and Gaia, queried per star), by name (SIMBAD), or by position."""
    byid, bysid, byname = {}, {}, {}
    pos = []
    for e in entries:
        if e.get('id'):
            byid.setdefault(e['id'], []).append(e)
        if e.get('sid'):
            bysid.setdefault(e['sid'], []).append(e)
        if e.get('sidname'):
            byname.setdefault(e['sidname'], []).append(e)
        if e.get('ra') is not None and e.get('dec') is not None and not e.get('sid') and not e.get('sidname'):
            pos.append(e)
    pra = np.radians([e['ra'] for e in pos])
    pde = np.radians([e['dec'] for e in pos])
    rows = []
    for c in cands:
        hits = {}
        for e in byid.get(c['tic'], []):
            hits[id(e)] = (e, 'TIC', 0.0)
        for e in bysid.get(c['tic'], []):        # queried around the candidate; Gaia DR4 rows carry their separation
            s = e.get('sep')
            hits[id(e)] = (e, 'coord' if s is None or s <= GAIA_SAME_ARCSEC else 'blend', s)
        for e in byname.get(c['name'], []):
            hits[id(e)] = (e, 'name', 0.0)
        if c.get('ra') is not None and len(pos):
            ra, de = np.radians(c['ra']), np.radians(c['dec'])
            cs = np.sin(de) * np.sin(pde) + np.cos(de) * np.cos(pde) * np.cos(ra - pra)
            sep = np.degrees(np.arccos(np.clip(cs, -1, 1))) * 3600
            for i in np.where(sep <= max(arcsec, BLEND_ARCSEC))[0]:
                e = pos[i]
                if id(e) not in hits:
                    hits[id(e)] = (e, 'coord' if sep[i] <= arcsec else 'blend', float(sep[i]))
        for e, how, sep in hits.values():
            rel = period_relation(c['period'], e['period'])
            if not rel and not e['period'] and on_ephemeris(c, e.get('t0')):     # ExoFOP writes 0 for no period
                rel = 'epoch'       # a single-transit catalogue entry (no period) whose transit our ephemeris predicts
            if how == 'blend' and not rel:
                continue            # a neighbour within two pixels counts only when it shows the same signal
            rows.append({'tic': c['tic'], 'cat': e['cat'], 'kind': e['kind'], 'how': how, 'sep': sep,
                         'cat_name': e['name'], 'cat_period': e['period'], 'cat_class': e['cls'], 'ref': e['ref'],
                         'bib': e['bib'], 'relation': rel,
                         'phase_ok': True if rel == 'epoch' else
                         phase_consistent(c.get('t0'), c['period'], e.get('t0'), e['period'] or 0, rel) if rel else None})
    return rows


PRIORITY = {'NASA Exoplanet Archive (confirmed)': 0, 'ExoFOP TOI': 1, 'NASA Exoplanet Archive (TOI)': 1, 'ExoFOP CTOI': 2}


def decide(rows):
    """{tic: verdict dict} from match() rows. 'recovered' when an entry has a period relation to the candidate, with
    confirmed planets, then TOIs, then CTOIs, then EB catalogues preferred as the reported entry; 'known_eb_star'
    when only a catalogue of eclipsing binaries lists the star (another period, or none); 'known_star' otherwise."""
    by = {}
    for r in rows:
        by.setdefault(r['tic'], []).append(r)
    out = {}
    for tic, rs in by.items():
        rec = [r for r in rs if r['relation']]
        # a period match to a variable that is not eclipsing (a pulsator) is not a recovery of a transit or eclipse
        rec = [r for r in rec if r['kind'] in ('planet', 'planet candidate', 'EB')]
        if rec:
            rec.sort(key=lambda r: (PRIORITY.get(r['cat'], 5), r['sep'] if r['sep'] is not None else 0))
            r = rec[0]
            out[tic] = dict(verdict='recovered', match=r, others=sorted({x['cat'] for x in rec}))
            continue
        # a candidate at the period of a catalogued pulsator or rotator (or a harmonic of it) is that known variability
        var = [r for r in rs if r['relation'] and r['kind'] == 'variable']
        if var:
            out[tic] = dict(verdict='known_variable', match=var[0], others=sorted({x['cat'] for x in var}))
            continue
        rs = [r for r in rs if r['how'] != 'blend']     # an unrelated neighbour two pixels away says nothing of this star
        eb = [r for r in rs if r['kind'] == 'EB']
        if eb:
            out[tic] = dict(verdict='known_eb_star', match=eb[0], others=sorted({x['cat'] for x in eb}))
        elif any(r['kind'] in ('planet', 'planet candidate') for r in rs):
            m = [r for r in rs if r['kind'] in ('planet', 'planet candidate')]
            out[tic] = dict(verdict='known_star', match=m[0], others=sorted({x['cat'] for x in m}))
    return out


def tic_positions(sids):
    """{sid: (ra, dec)} from the MAST TIC (TESS) or the MAST name resolver (KIC, EPIC) for candidates whose position
    the survey database lacks; without a position a candidate escapes every coordinate and blend match."""
    from astroquery.mast import Catalogs
    from . import sources
    out = {}
    tess = [s for s in sids if sources.mission_of(s) == 'TESS']
    for i in range(0, len(tess), 200):
        for r in Catalogs.query_criteria(catalog='Tic', ID=tess[i:i + 200]):
            out[int(r['ID'])] = (float(r['ra']), float(r['dec']))
    for s in sids:
        if sources.mission_of(s) != 'TESS':
            try:
                t = Catalogs.query_object(sources.name_of(s), catalog='Tic', radius=3 / 3600)
                if len(t):
                    r = t[int(np.argmin(t['dstArcSec']))]
                    out[s] = (float(r['ra']), float(r['dec']))
            except Exception as e:              # name not resolved
                print(f'{sources.name_of(s)}: {e}')
    return out


def fetch_dr4(cands, out, chunk=1, workers=8, tap=None):
    """Gaia DR4 eclipsing binaries (vari_eclipsing_binary) within BLEND_ARCSEC of each candidate position, by upload
    cross-match at the ESA archive (or at the TAP service tap, such as the ARI Heidelberg mirror). The default is one
    synchronous cone query per star, which the archive serves when it refuses wide upload joins (HTTP 500); a chunk of
    several stars is an upload join, retried and then split in halves down to single stars. Every finished chunk is
    kept in <out>.parts/, so that a rerun after an archive outage queries only the missing ones. Writes out (CSV)."""
    import hashlib
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from astropy.table import Table, vstack
    if tap:
        from astroquery.utils.tap.core import TapPlus
        svc = TapPlus(url=tap)
    else:
        from astroquery.gaia import Gaia as svc
    q = f"""SELECT u.sid, g.source_id, 3600*DISTANCE(POINT(u.ra, u.dec), POINT(g.ra, g.dec)) AS sep_arcsec,
        e.frequency AS ebfreq, e.reference_time AS ebt0
        FROM tap_upload.pos AS u JOIN gaiadr4.gaia_source AS g
        ON 1=CONTAINS(POINT(g.ra, g.dec), CIRCLE(u.ra, u.dec, {BLEND_ARCSEC / 3600}))
        JOIN gaiadr4.vari_eclipsing_binary AS e ON e.source_id=g.source_id"""
    cache = Path(str(out) + '.parts')
    cache.mkdir(exist_ok=True)
    cols = ('sid', 'source_id', 'sep_arcsec', 'ebfreq', 'ebt0')

    def run(part):
        key = cache / (hashlib.sha1(','.join(str(c['tic']) for c in part).encode()).hexdigest()[:16] + '.csv')
        if key.exists():
            return [Table.read(key, format='csv')] if key.stat().st_size > len(','.join(cols)) + 2 else []
        f = Path(tempfile.mkdtemp()) / 'pos.xml'
        Table(rows=[(c['tic'], c['ra'], c['dec']) for c in part], names=('sid', 'ra', 'dec'),
              dtype=('i8', 'f8', 'f8')).write(f, format='votable')
        c0 = part[0]
        one = f"""SELECT {c0['tic']} AS sid, g.source_id,
            3600*DISTANCE(POINT({c0['ra']}, {c0['dec']}), POINT(g.ra, g.dec)) AS sep_arcsec,
            e.frequency AS ebfreq, e.reference_time AS ebt0
            FROM gaiadr4.gaia_source AS g JOIN gaiadr4.vari_eclipsing_binary AS e ON e.source_id=g.source_id
            WHERE 1=CONTAINS(POINT(g.ra, g.dec), CIRCLE({c0['ra']}, {c0['dec']}, {BLEND_ARCSEC / 3600}))"""
        for k in range(3):
            try:
                t = (svc.launch_job(one).get_results() if len(part) == 1 else
                     svc.launch_job_async(q, upload_resource=str(f), upload_table_name='pos').get_results())
                (t if len(t) else Table(names=cols)).write(key, format='csv', overwrite=True)
                return [t] if len(t) else []
            except Exception as e:
                err = e
                time.sleep(10)
        if len(part) == 1:
            raise RuntimeError(f"Gaia DR4 query failed for {part[0]['tic']}: {err}")
        h = len(part) // 2
        return run(part[:h]) + run(part[h:])

    pos = [c for c in cands if c.get('ra') is not None]
    parts, done = [], 0
    with ThreadPoolExecutor(workers) as ex:          # the archive answers slowly but in parallel
        for got in ex.map(run, [pos[i:i + chunk] for i in range(0, len(pos), chunk)]):
            parts += got
            done += 1
            print(f'Gaia DR4: chunk {done} of {-(-len(pos) // chunk)} done', flush=True)
    keep = [x[list(cols)] for x in parts if len(x)]
    t = vstack(keep) if keep else Table(names=cols)
    t.write(out, format='csv', overwrite=True)
    print('Gaia DR4 eclipsing binaries within', BLEND_ARCSEC, 'arcsec:', len(t), 'rows', flush=True)


def main(argv=None):
    import argparse
    import sqlite3
    from . import paths
    ap = argparse.ArgumentParser(prog='occulta recovered')
    ap.add_argument('--catalogues', default=str(paths.HOME / 'xmatch' / 'cat'))
    ap.add_argument('--out', default=str(paths.HOME / 'xmatch' / 'matches.csv'))
    ap.add_argument('--gaia-dr4', action='store_true', help='(re)query the Gaia DR4 eclipsing binaries around each '
                    'candidate into gaia_dr4_nb.csv of the catalogue folder before matching')
    ap.add_argument('--gaia-tap', help='TAP service for --gaia-dr4 in place of the ESA archive, e.g. '
                    'https://gaia.ari.uni-heidelberg.de/tap')
    ap.add_argument('--extra', help='CSV of further stars to match (tic, ra, dec, period, t0 in BTJD, dur_h), such as the '
                    'eclipsing binaries of the binary analysis, whose detections are not ready candidates')
    a = ap.parse_args(argv)
    from . import sources
    con = sqlite3.connect(paths.HOME / 'data' / 'hunt.db')
    cands = []
    for tic, kind, p, t0, dur, ot in con.execute("SELECT tic, kind, period, t0, dur_h, objtype FROM candidate WHERE status IN ('ready', 'reviewed', 'review_user')"):
        m = sources.mission_of(tic)
        pos = con.execute('SELECT ra, dec FROM tic WHERE tic=?' if m == 'TESS' else 'SELECT ra, dec FROM star WHERE sid=?',
                          (tic,)).fetchone()
        cands.append({'tic': tic, 'name': sources.name_of(tic), 'ra': pos[0] if pos else None,
                      'dec': pos[1] if pos else None, 'period': p, 't0': t0, 'dur_h': dur, 'objtype': ot})
    if a.extra:
        with open(a.extra, encoding='utf8') as f:
            cands += [{'tic': int(r['tic']), 'name': sources.name_of(int(r['tic'])), 'ra': _num(r['ra']),
                       'dec': _num(r['dec']), 'period': _num(r['period']), 't0': _num(r['t0']),
                       'dur_h': _num(r['dur_h']), 'objtype': 'eclipsing binary'} for r in csv.DictReader(f)]
    miss = [c['tic'] for c in cands if c['ra'] is None]
    if miss:
        got = tic_positions(miss)
        for c in cands:
            if c['tic'] in got:
                c['ra'], c['dec'] = got[c['tic']]
        left = [c['tic'] for c in cands if c['ra'] is None]
        print(f'{len(miss)} candidates without a database position, {len(miss) - len(left)} taken from MAST'
              + (f"; no position (TIC/name match only): {' '.join(map(str, left))}" if left else ''))
    if a.gaia_dr4:
        fetch_dr4(cands, Path(a.catalogues) / 'gaia_dr4_nb.csv', tap=a.gaia_tap)
    entries = load(a.catalogues)
    for tic, src, per, ep in con.execute('SELECT tic, src, period, epoch FROM known'):   # the survey's own copy of the lists
        entries.append({'cat': 'survey known table', 'kind': 'planet candidate', 'id': tic, 'ra': None, 'dec': None,
                        'period': per or None, 't0': ep - 2457000 if ep and ep > 2e6 else ep, 'cls': src, 'ref': 'ExoFOP/NASA lists at survey time',
                        'bib': '', 'name': src})
    rows = match(cands, entries)
    with open(a.out, 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    v = decide(rows)
    n = {}
    for x in v.values():
        n[x['verdict']] = n.get(x['verdict'], 0) + 1
    print(len(cands), 'candidates;', n)
    tce = {r['tic'] for r in rows if r['kind'] == 'TCE' and r['relation']}
    print(len(tce), 'candidates at the period of an unvetted TCE (recorded only, no class change)')


if __name__ == '__main__':
    main()
