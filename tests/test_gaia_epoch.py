import numpy as np

from occulta import gaia_epoch as ge

P, T0, DUR = 3.0, 100.0, 3.0          # d, BTJD, h


def series(n=120, depth=0.0, noise=0.002, period=P, t0=T0, dur_h=DUR, seed=1, extra=None):
    """Gaia-like sparse G light curve (BTJD) with a box eclipse at the ephemeris; extra adds a dip at other phases."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(t0 - 1500, t0 + 500, n))
    # put a fixed share of the points inside the eclipse window so that the tests do not depend on the sampling
    k = max(n // 15, 4)
    t[:k] = t0 + period * rng.integers(-400, 100, k) + rng.uniform(-0.3, 0.3, k) * dur_h / 24
    f = 1 + noise * rng.standard_normal(n)
    ph = ((t - t0) / period + 0.5) % 1 - 0.5
    f[np.abs(ph) < 0.5 * dur_h / 24 / period] -= depth
    if extra is not None:
        f -= extra(ph)
    return t, f


def test_neighbour_eclipse_with_quiet_host_is_a_blend():
    host = series(depth=0.0, seed=2)
    nb = series(depth=0.2, seed=3)
    v, note, info = ge.phot_test(host, [(42, 12.0, 3.0, *nb)], P, T0, DUR, 5000)
    assert v is True and info['host_excluded'] and 'eclipses on the neighbour' in note


def test_host_with_the_dip_is_not_a_blend():
    host = series(depth=0.006, seed=4)
    nb = series(depth=0.2, seed=5)
    v, _, info = ge.phot_test(host, [(42, 12.0, 3.0, *nb)], P, T0, DUR, 5000)
    assert v is False and not info['host_excluded']


def test_neighbour_dimming_at_all_phases_fails_the_off_phase_control():
    host = series(seed=6)
    t, f = series(depth=0.2, seed=7)
    rng = np.random.default_rng(8)
    t2 = T0 + P * rng.integers(-400, 100, 40) + P * rng.choice(CTRL := np.array(ge.CTRL_PHASES), 40)
    f2 = np.full(t2.size, 0.8)                     # deep dips at every control phase too
    nb = (np.concatenate([t, t2]), np.concatenate([f, f2]))
    v, _, info = ge.phot_test(host, [(42, 12.0, 3.0, *nb)], P, T0, DUR, 5000)
    assert v is False and 'nb_source' not in info


def test_too_few_host_points_skips_the_test():
    host = series(n=8)
    v, note, _ = ge.phot_test(host, [], P, T0, DUR, 5000)
    assert v is False and note == ''


def rvs(K=0.0, n=40, period=P, t0=T0, err=1.0, seed=1, other=None):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(t0 - 1500, t0 + 500, n))
    v = 20 - K * np.sin(2 * np.pi * (t - t0) / period) + err * rng.standard_normal(n)
    if other:
        v += other(t)
    return t, v, np.full(n, err)


def test_stellar_reflex_motion_at_the_transit_phase():
    v, note, info = ge.rv_test(*rvs(K=25.0), P, T0, 1.0)
    assert v is True and info['K_snr'] > ge.RV_SNR and info['fap'] < ge.RV_FAP and info['m2_mj'] > 80


def test_constant_star_gives_an_upper_limit():
    v, note, info = ge.rv_test(*rvs(K=0.0, err=0.5), P, T0, 1.0)
    assert v is False and 'M2 <' in note and 0 < info['m2_up3_mj'] < 80


def test_variability_at_another_period_fails_the_false_alarm_control():
    # a binary at 7.3 d seen through a 3 d ephemeris, with few epochs: large K at many wrong periods
    other = lambda t: 30 * np.sin(2 * np.pi * t / 7.3)
    v, _, info = ge.rv_test(*rvs(K=0.0, n=12, other=other, seed=4), P, T0, 1.0)
    assert v is False


def test_anti_phased_signal_is_not_a_detection():
    v, _, info = ge.rv_test(*rvs(K=-25.0), P, T0, 1.0)
    assert v is False and info['K'] < 0


def test_too_few_epochs():
    v, note, info = ge.rv_test(*rvs(n=2), P, T0, 1.0)
    assert v is False and note == '' and info['n_rv'] == 2


def test_companion_mass_of_jupiter():
    # the Sun's reflex motion from Jupiter: K = 12.5 m/s at P = 4333 d
    assert abs(ge.m2_of(0.01247, 4332.6, 1.0) - 1.0) < 0.03


def test_trial_periods_avoid_harmonics():
    tp = ge.trial_periods(P) / P
    for m in (1, 0.5, 2):
        assert np.all(np.abs(tp / m - 1) > ge.RV_TRIAL_EXCL)
    assert tp.min() >= ge.RV_TRIAL_RANGE[0] and tp.max() <= ge.RV_TRIAL_RANGE[1]


def test_flame_radius_moves_a_class_resting_on_the_radius():
    notes = 'vet ok; class: planet (Rp 1.40 R_J from R_star 0.54 R_sun; duration ok)'
    new, note = ge.radius_test('planet', notes, 1.65)
    assert new == 'eclipsing binary' and 'Rp 4.28 R_J' in note


def test_small_radius_change_is_ignored():
    notes = 'class: planet (Rp 1.95 R_J from R_star 1.00 R_sun)'
    assert ge.radius_test('planet', notes, 1.2) == (None, '')


def test_class_from_another_test_is_kept():
    notes = 'class: eclipsing binary (Gaia DR3 SB1 orbit P 3.000 d; Rp 1.00 R_J from R_star 0.50 R_sun)'
    assert ge.radius_test('eclipsing binary', notes, 1.0) == (None, '')


def test_box_depth_recovers_a_known_depth():
    t, f = series(depth=0.01, noise=0.0005, seed=9)
    d, e, n = ge.box_depth(t, f, P, T0, 0.5 * DUR / 24 / P)
    assert abs(d - 0.01) < 5 * e and n >= 4
