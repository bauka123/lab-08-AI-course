"""Checks supplied by the instructor plus explicit illegal-action tests."""

import numpy as np

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, legal_mask
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_instructor_bellman_checks():
    check_bellman_backup(bellman_backup)


def test_instructor_q_checks():
    check_q_learning(epsilon_greedy, q_update)


def test_never_choose_illegal_action_even_if_q_is_large():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = 1e9
    rng = np.random.default_rng(123)
    for stock in range(11):
        for epsilon in (0.0, 0.2, 1.0):
            for _ in range(30):
                action = epsilon_greedy(q, stock, epsilon, mask, rng)
                assert mask[stock, action]


def test_update_changes_exactly_one_pair():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    old = q.copy()
    q_update(q, 3, 1, 70.0, 2, 0.5, 0.95, mask)
    assert q[3, 1] == 35.0
    old[3, 1] = q[3, 1]
    np.testing.assert_array_equal(q, old)
