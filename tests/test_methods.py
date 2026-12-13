import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evoconn import crossspecies as cs  # noqa: E402
from evoconn import network, spin  # noqa: E402


def _sphere_points(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_spin_gives_valid_permutations():
    lh, rh = _sphere_points(34, 0), _sphere_points(34, 1)
    perms = spin.spin_permutations(lh, rh, n_rot=50)
    for p in perms:
        assert sorted(p[:34]) == list(range(34))      # left stays left, no repeats
        assert sorted(p[34:]) == list(range(34, 68))  # right stays right


def test_spin_finds_a_real_relation_and_not_a_fake_one():
    lh, rh = _sphere_points(34, 0), _sphere_points(34, 1)
    pts = np.vstack([lh, rh])
    perms = spin.spin_permutations(lh, rh, n_rot=500)
    x = pts[:, 2]                                   # a smooth map: height on the sphere
    rng = np.random.default_rng(3)
    _, p_same, _ = spin.spin_test(x, x + rng.normal(0, 0.1, 68), perms)
    _, p_none, _ = spin.spin_test(x, rng.normal(size=68), perms)
    assert p_same < 0.05
    assert p_none > 0.05


def test_planted_human_specific_edges_are_recovered():
    rng = np.random.default_rng(0)
    w = rng.random((40, 40)) * (rng.random((40, 40)) < 0.3)
    w = np.triu(w, 1)
    w = w + w.T
    truth_c, planted = cs.plant_differences(w, 10, 5, seed=1)
    sh = cs.simulate_subjects(w > 0, 40, 0.9, 0.03, seed=2)
    sc_ = cs.simulate_subjects(truth_c, 30, 0.9, 0.03, seed=3)
    s = cs.score(cs.fisher_and_absent(sh, sc_), planted)
    assert s["recall"] >= 0.9 and s["precision"] >= 0.9


def test_coupling_is_one_when_function_copies_structure():
    rng = np.random.default_rng(0)
    w = rng.random((20, 20))
    w = np.triu(w, 1)
    w = w + w.T
    assert np.allclose(network.sc_fc_coupling(w, w), 1)
