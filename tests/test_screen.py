from occulta import recovered, screen


def row(**k):
    r = dict(tic=1000, kind='multi', period=5.0, t0=100.0, dur_h=3.0, snr=40.0, n_events=3, sectors='10,11,12',
             objtype='planet', notes='class: planet (Rp 1.0 R_J from R_star 1.0 R_sun)')
    r.update(k)
    return r


def events(n=3, p=5.0, t0=100.0, depth=5000.0, flags='', sector=10):
    return [(sector + i, t0 + i * p, depth, flags) for i in range(n)]


def codes(r, ev, star=None, sib=0):
    return {c for c, _ in screen.reject(r, ev, star or {}, sib)}


def test_clean_candidate_is_kept():
    assert codes(row(), events()) == set()


def test_few_transits_in_one_sector():
    assert 'FEW' in codes(row(n_events=2, snr=20.0, sectors='10,10'), events(2, sector=10))
    assert 'FEW' not in codes(row(n_events=2, snr=60.0, sectors='10,10'), events(2))
    assert 'FEW' not in codes(row(n_events=2, snr=20.0, sectors='10,11'), events(2))


def test_provisional_sectors_only():
    assert 'PROV' in codes(row(sectors='100,101,101'), events(3, sector=100))
    assert 'PROV' not in codes(row(sectors='100,101,40'), events(3, sector=100))


def test_edge_and_orbit_alias():
    assert 'GAP' in codes(row(), events(flags='edge'))
    r = row(period=13.7)
    assert 'GAP' in codes(r, events(3, p=13.7, flags='edge')[:1] + events(3, p=13.7)[1:])
    assert 'GAP' not in codes(r, events(3, p=13.7))


def test_centroid_background_vshape():
    assert 'CENTROID' in codes(row(), events(flags='centroid_x'))
    assert 'BKG' in codes(row(), events(flags='bkg'))
    assert 'VSHAPE' in codes(row(), events(flags='vshape'))
    assert 'VSHAPE' not in codes(row(objtype='eclipsing binary'), events(flags='vshape'))


def test_depth_changes_between_sectors():
    ev = [(10, 100.0, 1000.0, ''), (11, 105.0, 6000.0, ''), (12, 110.0, 1100.0, '')]
    assert 'DEPTH' in codes(row(), ev)


def test_cross_star_and_blend():
    assert 'CROSS' in codes(row(), events(), sib=2)
    assert 'CROSS' not in codes(row(), events(), sib=1)
    assert 'BLEND' in codes(row(), events(), {'contratio': 1.4})
    assert 'BLEND' not in codes(row(), events(), {'contratio': 0.2})


def test_sync_twin_in_shared_sector(tmp_path):
    from occulta import survey
    con = survey.db(tmp_path / 'hunt.db')
    for t, p, t0 in ((1, 5.0, 100.0), (2, 5.01, 100.1), (3, 5.0, 100.0), (4, 5.0, 102.0)):
        con.execute("INSERT INTO candidate(tic, kind, period, t0, status) VALUES (?, 'bls', ?, ?, 'new')", (t, p, t0))
    for t, s in ((1, 10), (2, 10), (3, 11), (4, 10)):
        con.execute('INSERT INTO star_sector(tic, sector, cam, ccd) VALUES (?, ?, 1, 1)', (t, s))
    assert screen.sync_twins(con, 1, 5.0, 100.0) == [2]      # 3: no shared sector; 4: another epoch
    assert 'SYNC' in codes(row(), events(), sib=0) | {c for c, _ in screen.reject(row(), events(), {}, 0, [2])}
    assert 'SYNC' not in codes(row(), events())


def test_stored_statistics_repeated():
    assert 'ODDEVEN' in codes(row(notes='odd/even 4.2 sigma'), events())
    assert 'ODDEVEN' not in codes(row(objtype='eclipsing binary', notes='odd/even 4.2 sigma'), events())
    assert 'SECOND' in codes(row(notes='no secondary at any phase (best 12.0 sigma, threshold 10.0)'), events())


def test_oversized_planet_is_relabelled():
    big = row(notes='class: planet (Rp 1.8 R_J from R_star 1.0 R_sun)')
    assert screen.relabel(big, {'contratio': 0.5})[0] == 'unclassified'
    assert screen.relabel(big, {'contratio': 0.0}) is None
    assert screen.relabel(row(objtype='eclipsing binary'), {}) is None


def test_siblings_share_period_and_epoch():
    rs = [row(tic=1, period=5.0, t0=100.0), row(tic=2, period=5.005, t0=100.05), row(tic=3, period=5.001, t0=110.04),
          row(tic=4, period=7.0, t0=100.0)]
    assert screen.siblings_of(rs) == {1: 2, 2: 2, 3: 2, 4: 0}


def test_period_relation_and_phase():
    assert recovered.period_relation(5.0, 5.04) == 'P'
    assert recovered.period_relation(10.0, 5.0) == '2P'
    assert recovered.period_relation(5.0, 10.0) == 'P/2'
    assert not recovered.period_relation(5.0, 7.0)
    assert recovered.period_relation(28.68, 9.56) == '3P'


def test_single_transit_entry_recovered_by_epoch():
    """A CTOI with no period is the candidate when its transit time lies on the candidate ephemeris within half the
    transit duration; 2 h off a 3 h transit it is not."""
    c = {'tic': 7, 'name': 'TIC 7', 'ra': None, 'dec': None, 'period': 25.0, 't0': 100.0, 'dur_h': 3.0}
    on = {'cat': 'ExoFOP CTOI', 'kind': 'planet candidate', 'id': 7, 'period': None, 't0': 175.0 + 1 / 24,
          'name': 'CTOI 7.01', 'cls': 'CTOI', 'ref': '', 'bib': ''}
    assert recovered.decide(recovered.match([c], [on]))[7]['verdict'] == 'recovered'
    off = dict(on, t0=175.0 + 2 / 24)
    assert recovered.decide(recovered.match([c], [off]))[7]['verdict'] == 'known_star'


def test_sync_window_is_one_duration(tmp_path):
    """At P = 0.4 d a 0.3 d window spans every phase; the window is the transit duration."""
    from occulta import survey
    con = survey.db(tmp_path / 'hunt.db')
    for t, p, t0 in ((1, 0.4, 100.0), (2, 0.4, 100.15), (3, 0.4, 100.02)):
        con.execute("INSERT INTO candidate(tic, kind, period, t0, status) VALUES (?, 'bls', ?, ?, 'new')", (t, p, t0))
        con.execute('INSERT INTO star_sector(tic, sector, cam, ccd) VALUES (?, 10, 1, 1)', (t,))
    assert sorted(screen.sync_twins(con, 1, 0.4, 100.0)) == [2, 3]
    assert screen.sync_twins(con, 1, 0.4, 100.0, dur_h=1.0) == [3]


def test_blended_neighbour_and_known_variable():
    c = {'tic': 7, 'name': 'TIC 7', 'ra': 10.0, 'dec': 0.0, 'period': 1.2732, 't0': 100.0, 'dur_h': 2.0}
    toi = {'cat': 'ExoFOP TOI', 'kind': 'planet candidate', 'id': 8, 'ra': 10.0 + 20 / 3600, 'dec': 0.0,
           'period': 1.27322, 't0': None, 'name': 'TOI-4238.01', 'cls': 'TOI', 'ref': '', 'bib': ''}
    assert recovered.decide(recovered.match([c], [toi]))[7]['verdict'] == 'recovered'
    assert 7 not in recovered.decide(recovered.match([c], [dict(toi, period=3.1)]))
    rr = {'cat': 'VSX', 'kind': 'variable', 'id': 7, 'ra': None, 'dec': None, 'period': 0.4244, 't0': None,
          'name': 'V1', 'cls': 'RRC', 'ref': '', 'bib': ''}
    assert recovered.decide(recovered.match([c], [rr]))[7]['verdict'] == 'known_variable'
    assert recovered._btjd('0') is None and recovered._btjd('') is None and recovered._btjd('2459000.5') == 2000.5


def test_exofop_toi_position_is_sexagesimal(tmp_path):
    """TIC 30016083 lies 19.4 arcsec from TOI-2693.01 (TIC 30016082) at the same 1.3226 d period: the ExoFOP TOI
    position is sexagesimal, and a candidate without a database position escaped every coordinate match (11 Dec 2026)."""
    head = 'TIC ID,TOI,TFOPWG Disposition,RA,Dec,Epoch (BJD),Period (days)\n'
    (tmp_path / 'exofop_toi.csv').write_text(head + '30016082,2693.01,PC,02:51:50.69,-15:37:57.8,2459167.861473,1.3225635\n'
                                             '334597566,6020.01,FP,22:05:15.22,64:05:53.32,2459854.717427,9.109850688\n')
    e = recovered.load(tmp_path)
    assert abs(e[0]['ra'] - 42.96121) < 1e-4 and abs(e[0]['dec'] + 15.63272) < 1e-4
    cands = [{'tic': 30016083, 'name': 'TIC 30016083', 'ra': 42.9666991618919, 'dec': -15.6317369404997,
              'period': 1.3225626110259703, 't0': 1790.9307702360443, 'dur_h': 2.08},
             {'tic': 334798921, 'name': 'TIC 334798921', 'ra': 331.33437375458, 'dec': 64.105245785093,
              'period': 9.109422216994094, 't0': 1743.3937051090902, 'dur_h': 9.98}]
    rows = recovered.match(cands, e)
    got = {r['tic']: r for r in rows}
    assert got[30016083]['cat_name'] == 'TOI-2693.01' and got[30016083]['how'] == 'blend' and got[30016083]['relation'] == 'P'
    assert 19 < got[30016083]['sep'] < 20
    assert got[334798921]['cat_name'] == 'TOI-6020.01' and 41 < got[334798921]['sep'] < 42
    v = recovered.decide(rows)
    assert v[30016083]['verdict'] == v[334798921]['verdict'] == 'recovered'
    assert recovered._deg('-00:30:00') == -0.5 and recovered._deg('12.5') == 12.5


def test_unvetted_tce_is_recorded_not_known(tmp_path):
    (tmp_path / 'raven_nsfp09_table.csv').write_text('ticid,ra,dec,bls_per,bls_t0\n7,10.0,0.0,1.2732,100.0\n')
    c = {'tic': 7, 'name': 'TIC 7', 'ra': 10.0, 'dec': 0.0, 'period': 1.2732, 't0': 100.0, 'dur_h': 2.0}
    rows = recovered.match([c], recovered.load(tmp_path))
    assert rows and rows[0]['kind'] == 'TCE' and rows[0]['relation'] == 'P'
    assert recovered.decide(rows) == {}


def test_gaia_dr4_eclipsing_binary_blend(tmp_path):
    """A DR4 eclipsing binary within two pixels is the same signal only at a related period; within 3 arcsec it is
    the star itself."""
    (tmp_path / 'gaia_dr4_nb.csv').write_text('sid,source_id,sep_arcsec,ebfreq,ebt0\n7,1,20.0,0.3927,0\n7,2,30.0,0.11,0\n')
    c = {'tic': 7, 'name': 'TIC 7', 'ra': 10.0, 'dec': 0.0, 'period': 5.0929, 't0': 100.0, 'dur_h': 2.0}
    rows = recovered.match([c], recovered.load(tmp_path))
    assert [(r['how'], r['relation']) for r in rows] == [('blend', '2P')]
    assert recovered.decide(rows)[7]['verdict'] == 'recovered'


def test_gaia_dr4_orbit_mass_logic():
    from occulta import classify
    g = {'release': 'DR4', 'orbits': [('AstroSpectroSB1', 288.9, 0.1, None), ('SB1', 8.10, 0.0, 30.0)],
         'ebper': None, 'acc': None, 'ruwe': None}
    eb, note = classify.gaia_test(g, 8.1, 1.0)
    assert eb is True and 'Gaia DR4 SB1 orbit P 8.100 d' in note
    eb, note = classify.gaia_test(dict(g, orbits=[('SB1', 8.10, 0.0, 3.0)]), 8.1, 1.0)   # M2 ~ 0.03 M_sun
    assert eb == 'low'
    assert classify.gaia_test(dict(g, orbits=[('SB1', 8.10, 0.0, 0.1)]), 8.1, 1.0)[0] is False   # planetary mass
