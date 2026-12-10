"""The three learner functions from Lab 07, kept separate from the CLI."""

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute R(s,a) + gamma * sum_s' P(s'|s,a) V(s')."""
    q = reward + gamma * np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Explore uniformly among valid actions, otherwise take smallest best order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update only the visited pair; bootstrap also on a truncated episode."""
    next_best = float(np.max(q[next_state, mask[next_state]]))
    target = reward + gamma * next_best
    q[state, action] += alpha * (target - q[state, action])
