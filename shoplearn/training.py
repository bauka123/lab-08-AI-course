"""Incremental Q-learning: persist the complete learning and simulation state."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update
from .storage import CheckpointError

GAMMA = 0.95


def new_learner(*, fee: int, seed: int, alpha: float = 0.5,
                half_life: float = 50.0, epsilon: float = 0.2) -> dict[str, Any]:
    """Create matching independent RNG streams using Lab 07's seed spawning."""
    params = ShopParams(order_fixed_cost=fee)
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    return _snapshot(fee, seed, 0, alpha, half_life, epsilon, q, visits, env, agent_rng)


def _snapshot(fee: int, seed: int, days: int, alpha: float,
              half_life: float, epsilon: float, q: np.ndarray, visits: np.ndarray,
              env: InventoryEnv, agent_rng: np.random.Generator) -> dict[str, Any]:
    mask = legal_mask(env.params)
    return {
        "fee": fee,
        "seed": seed,
        "days_trained": days,
        "alpha": alpha,
        "half_life": "inf" if math.isinf(half_life) else half_life,
        "epsilon": epsilon,
        "q": [[float(q[s, a]) if mask[s, a] else None
               for a in range(mask.shape[1])] for s in range(mask.shape[0])],
        "visits": [[int(visits[s, a]) for a in range(mask.shape[1])]
                   for s in range(mask.shape[0])],
        "env_state": env.get_state(),
        "agent_rng_state": agent_rng.bit_generator.state,
    }


def q_from_payload(payload: dict[str, Any]) -> np.ndarray:
    """Turn JSON's null illegal actions back into negative infinity."""
    return np.array([[float(value) if value is not None else -np.inf for value in row]
                     for row in payload["q"]], dtype=np.float64)


def advance(payload: dict[str, Any], days: int) -> dict[str, Any]:
    """Advance exactly `days` new days without replaying the saved days."""
    fee = payload["fee"]
    params = ShopParams(order_fixed_cost=fee)
    mask = legal_mask(params)
    q = q_from_payload(payload)
    visits = np.asarray(payload["visits"], dtype=np.float64)
    env = InventoryEnv(params)
    env.set_state(payload["env_state"])
    agent_rng = np.random.default_rng(0)
    try:
        agent_rng.bit_generator.state = payload["agent_rng_state"]
    except (TypeError, ValueError, KeyError) as exc:
        raise CheckpointError(f"invalid saved random state: {exc}") from exc
    state = env.get_state()["stock"]
    if state is None:
        raise CheckpointError("missing shop stock")
    half_life = float(payload["half_life"])
    alpha = float(payload["alpha"])
    epsilon = float(payload["epsilon"])
    for _ in range(days):
        action = epsilon_greedy(q, state, epsilon, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # same continuing demand RNG; never replay the day
    return _snapshot(fee, payload["seed"], payload["days_trained"] + days, alpha,
                     half_life, epsilon, q, visits, env, agent_rng)
