"""engine/ngon_eval.py: the twist spectrum, mode shares and nearest-equivalent error on synthetic sample sets."""
import math

import numpy as np

from pose3d.engine import ngon_eval as ne
from pose3d.engine.highsym_modes import axis_turn


def _rng():
    return np.random.default_rng(0)


def test_twist_and_axis_of_pure_turns_and_swings():
    phi = np.linspace(-3.0, 3.0, 13)
    got, axis = ne.twist_and_axis(axis_turn(2, np.degrees(phi)))
    assert np.allclose(got, phi, atol=1e-9) and np.allclose(axis, 0, atol=1e-6)
    # swing about e1 by 30 degrees after a twist of 1 rad: M = Rx(30) Rz(1)
    M = axis_turn(0, 30.0) @ axis_turn(2, np.degrees(1.0))
    t, a = ne.twist_and_axis(M)
    assert abs(t - 1.0) < 1e-9 and abs(a - 30.0) < 1e-6


def test_nearest_equivalent_error():
    n = 7
    M = axis_turn(2, 360.0 / n * 3 + 2.0)          # 2 degrees past the 4th equivalent
    assert abs(ne.nearest_equivalent_error(M, n) - 2.0) < 1e-6
    assert abs(ne.nearest_equivalent_error(axis_turn(2, 180.0 / n), n) - 180.0 / n) < 1e-6


def _samples(n, S=64, N=50, jitter=1.0, rng=None):
    """N images x S samples spread evenly at random over the n turns, with `jitter` degrees of noise."""
    rng = rng or _rng()
    j = rng.integers(0, n, (N, S))
    return axis_turn(2, 360.0 * j / n + rng.normal(0, jitter, (N, S)))


def test_spectrum_peaks_at_multiples_of_n_for_an_even_spread():
    for n in (3, 7, 13):
        m = ne.summarize_shape(_samples(n), n)
        spec = m["spectrum"]
        assert m["peak_k"] % n == 0 and spec[n - 1] > 0.9
        others = [spec[k - 1] for k in range(1, 17) if k % n]
        assert max(others) < 0.45 and np.mean(others) < 2 * m["noise"]
        assert m["coverage"] > 0.8 and m["eff_modes"] > 0.85 and m["ne_med"] < 2


def test_collapse_and_memorisation_are_told_apart():
    one = ne.summarize_shape(axis_turn(2, _rng().normal(0, 1, (50, 64))), 7)      # one mode only
    assert one["spectrum"].min() > 0.9 and one["eff_modes"] < 0.2 and one["coverage"] < 0.2
    mem = ne.summarize_shape(_samples(6), 7)                                      # a 6-fold answer to a 7-gon
    assert mem["peak_k"] in (6, 12) and mem["R_n"] < 0.45 and mem["ne_med"] > 3


def test_mode_shares_sum_to_one_and_ring_spectrum():
    shares = ne.mode_shares(_rng().uniform(-math.pi, math.pi, (4, 100)), 5)
    assert np.allclose(shares.sum(-1), 1)
    phi = np.arange(72) * 2 * math.pi / 72
    ring = 1 + np.cos(9 * phi)                                                    # a 9-fold density
    rs = ne.ring_spectrum(ring[None])[0]
    assert np.argmax(rs) + 1 == 9 and abs(rs[8] - 0.5) < 1e-9 and rs[:8].max() < 1e-9


def test_split_of():
    tr = {3, 4, 5, 6, 8}
    assert ne.split_of(5, tr) == "in" and ne.split_of(7, tr) == "interp" and ne.split_of(13, tr) == "extrap"


def test_aligned_strength_tells_misplaced_sets_apart():
    n = 9
    right = ne.summarize_shape(_samples(n), n)
    rng = _rng()
    off = axis_turn(2, rng.uniform(0, 360.0 / n, (50, 1))) @ _samples(n, rng=rng)    # the 9-fold set at a random turn
    wrong = ne.summarize_shape(off, n, train_ns=(3, 4, 5, 6, 8))
    assert right["A_n"] > 0.9 and right["psi_med"] < 1
    assert wrong["R_n"] > 0.9 and abs(wrong["A_n"]) < 0.3 and wrong["psi_med"] > 5 and wrong["dom_n"] > 0.9
    mem = ne.summarize_shape(_samples(8), 11, train_ns=(3, 4, 5, 6, 8))
    assert mem["dom_train"] > 0.9 and mem["dom_n"] < 0.1
