"""Tests for darts.adaptive: the decision rules compared in notebook 27."""
import numpy as np
import pytest

from darts.adaptive import (RULES, ModelSet, lognormal_prior, play_session,
                            solve_model)

STATES = [(501, 1, 501), (40, 1, 40), (2, 2, 2), (2, 3, 4), (32, 2, 52),
          (16, 3, 76), (121, 2, 141), (50, 3, 170), (170, 2, 200)]


@pytest.fixture(scope="module")
def solved():
    return [solve_model(s) for s in (9.0, 15.0)]


@pytest.fixture(scope="module")
def models(solved):
    return ModelSet(solved)


def test_values_match_the_solver(solved, models):
    for u, d, s in STATES:
        q = models.q(u, d, s)
        for k, (_, m) in enumerate(solved):
            exact = -m.q_values(u, d, s)
            assert np.abs(q[k] - exact).max() < 1e-9
            assert abs(q[k].min() - models.value(u, d, s)[k]) < 1e-6
            assert abs(exact[models.policy(k, u, d, s)] - exact.min()) < 1e-9


def test_observation_probabilities_sum_to_one(models):
    assert np.allclose(models.obs.sum(axis=2), 1.0, atol=1e-9)


def test_information_is_zero_for_a_settled_belief(models):
    aims = np.arange(0, models.n, 50)
    g_settled = models.information(np.array([1.0]), np.array([1]), aims)
    g_split = models.information(np.array([0.5, 0.5]), np.array([0, 1]), aims)
    assert np.allclose(g_settled, 0.0)
    assert (g_split >= 0).all() and g_split.max() > 0.01


def test_oracle_loses_nothing_and_the_belief_finds_the_truth(solved, models):
    truth = ModelSet([solved[1]])
    sig = np.array([9.0, 15.0])
    rows = play_session("oracle", models, sig, np.array([0.5, 0.5]), 0, truth, 2, seed=3)
    assert all(r["loss"] == 0 for r in rows)
    assert rows[-1]["sigma_mean"] > 14.9


def test_every_rule_plays_a_legal_leg_with_nonnegative_loss(solved, models):
    truth = ModelSet([solved[0]])
    sig = np.array([9.0, 15.0])
    for rule in RULES:
        rows = play_session(rule, models, sig, np.array([0.5, 0.5]), 1, truth, 1, seed=5)
        assert rows[0]["loss"] >= -1e-12 and rows[0]["visits"] >= 3


def test_common_random_numbers(solved, models):
    """Two rules that make the same choices see the same darts."""
    truth = ModelSet([solved[1]])
    sig = np.array([9.0, 15.0])
    a = play_session("oracle", models, sig, np.array([0.0, 1.0]), 1, truth, 2, seed=11)
    b = play_session("fixed", models, sig, np.array([0.0, 1.0]), 1, truth, 2, seed=11)
    assert [r["darts"] for r in a] == [r["darts"] for r in b]


def test_prior_is_centred_on_the_stated_standard():
    sig = np.geomspace(5, 36, 23)
    w = lognormal_prior(sig, 16.0)
    assert abs(sig[np.argmax(w)] - 16.0) < 1.5 and abs(w.sum() - 1) < 1e-12
