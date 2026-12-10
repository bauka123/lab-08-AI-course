"""Catch regressions in resuming, file integrity and command-line behaviour."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from lab08_core import (InventoryEnv, ShopParams, legal_mask, run_q_learning,
                        greedy_policy, score_policy)
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.storage import CheckpointError, load_checkpoint, save_checkpoint
from shoplearn.training import GAMMA, advance, new_learner, q_from_payload


def _run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          capture_output=True, text=True, timeout=40)


def test_reference_learning_loop_q_is_bit_identical():
    """The reference Lab 07 loop and our initial run take the same RNG draws."""
    params = ShopParams(order_fixed_cost=200)
    n = 145
    seed = 12
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    state, _ = env.reset(seed=env_seed)
    for _ in range(n):
        action = epsilon_greedy(q, state, 0.2, mask, agent_rng)
        nxt, reward, terminated, truncated, _ = env.step(action)
        step = 0.5 / (1.0 + visits[state, action] / 50.0)
        visits[state, action] += 1
        q_update(q, state, action, reward, nxt, step, GAMMA, mask)
        state = nxt
        if terminated or truncated:
            state, _ = env.reset()
    actual = advance(new_learner(fee=200, seed=12), n)
    np.testing.assert_array_equal(q, q_from_payload(actual))
    np.testing.assert_array_equal(visits, actual["visits"])
    policy = greedy_policy(q, mask)
    ref = run_q_learning(params, GAMMA, n, seed, epsilon_greedy, q_update)
    assert score_policy(params, policy, GAMMA) == ref.score


@pytest.mark.parametrize("first,second", [(1, 1), (7, 93), (99, 1),
                                           (100, 1), (101, 222), (160, 140)])
def test_resume_exact_after_file_roundtrip(first, second, tmp_path):
    one = advance(new_learner(fee=200, seed=17, half_life=23.0, epsilon=0.4), first + second)
    first_chunk = advance(new_learner(fee=200, seed=17, half_life=23.0, epsilon=0.4), first)
    file = tmp_path / "state.json"
    save_checkpoint(file, first_chunk)
    second_chunk = advance(load_checkpoint(file), second)
    np.testing.assert_array_equal(q_from_payload(one), q_from_payload(second_chunk))
    assert one["visits"] == second_chunk["visits"]
    assert one["env_state"] == second_chunk["env_state"]
    assert one["agent_rng_state"] == second_chunk["agent_rng_state"]


def test_constant_step_size_with_inf(tmp_path):
    first = advance(new_learner(fee=0, seed=9, half_life=float("inf")), 19)
    path = tmp_path / "constant.json"
    save_checkpoint(path, first)
    joined = advance(load_checkpoint(path), 25)
    uninterrupted = advance(new_learner(fee=0, seed=9, half_life=float("inf")), 44)
    np.testing.assert_array_equal(q_from_payload(joined), q_from_payload(uninterrupted))


def test_determinism_same_seed():
    a = advance(new_learner(fee=100, seed=42), 120)
    b = advance(new_learner(fee=100, seed=42), 120)
    assert a == b


def test_checkpoint_rejects_truncation_damage_and_wrong_version(tmp_path):
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, advance(new_learner(fee=0, seed=1), 3))
    complete = path.read_text()
    path.write_text(complete[:len(complete) // 2])
    with pytest.raises(CheckpointError):
        load_checkpoint(path)
    path.write_text(complete.replace('"version": 1', '"version": 999'))
    with pytest.raises(CheckpointError, match="version"):
        load_checkpoint(path)
    path.write_text(complete.replace('"days_trained": 3', '"days_trained": 4'))
    with pytest.raises(CheckpointError, match="checksum"):
        load_checkpoint(path)


def test_evaluate_correct_hash_and_policy(tmp_path):
    file = tmp_path / "model.json"
    payload = advance(new_learner(fee=80, seed=5), 53)
    save_checkpoint(file, payload)
    result = _run("evaluate", file)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert set(data) >= {"days_trained", "fee", "seed", "score", "optimum",
                         "regret", "policy", "q_sha256"}
    q = q_from_payload(payload)
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert data["q_sha256"] == digest
    assert len(data["policy"]) == 11
    assert data["days_trained"] == 53
    assert data["regret"] == pytest.approx(data["optimum"] - data["score"])


def test_command_line_resume_and_no_out_on_mismatch(tmp_path):
    file = tmp_path / "run.json"
    result = _run("train", "--fee", 200, "--days", 9, "--seed", 7, "--out", file)
    assert result.returncode == 0, result.stderr
    assert file.exists()
    destination = tmp_path / "should-not-exist.json"
    bad = _run("train", "--fee", 300, "--days", 3, "--seed", 7,
               "--resume", file, "--out", destination)
    assert bad.returncode != 0
    assert not destination.exists()
    assert "mismatch" in bad.stderr.lower()
    assert "Traceback" not in bad.stderr
    ok = _run("train", "--fee", 200, "--days", 21, "--seed", 7,
              "--resume", file, "--out", file)
    assert ok.returncode == 0, ok.stderr
    assert load_checkpoint(file)["days_trained"] == 30


@pytest.mark.parametrize("args", [
    ("train", "--fee", "-1", "--days", "1", "--seed", "0", "--out", "x"),
    ("train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x"),
    ("train", "--fee", "0", "--days", "1", "--seed", "0", "--out", "x", "--alpha", "0"),
    ("train", "--fee", "0", "--days", "1", "--seed", "0", "--out", "x", "--half-life", "nan"),
    ("train", "--fee", "0", "--days", "1", "--seed", "0", "--out", "x", "--epsilon", "2"),
    ("train", "--fee", "0", "--days", "1", "--seed", "0"),
    ("compare", "--fee", "0", "--days", "10", "--n-seeds", "1"),
    ("evaluate", "not-found-checkpoint.json"),
])
def test_bad_cli_inputs_are_friendly(args):
    result = _run(*args)
    assert result.returncode != 0
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr


def test_compare_json_contract():
    result = _run("compare", "--fee", 200, "--days", 12, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["fee"] == 200 and data["n_seeds"] == 2
    assert [r["route"] for r in data["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    assert [r["runs"] for r in data["routes"]] == [2, 1, 2]
    assert all("regret_mean" in r and "score_sd" in r for r in data["routes"])


def test_resume_does_not_replay_earlier_days(monkeypatch, tmp_path):
    calls = 0
    real_step = InventoryEnv.step

    def counted_step(self, action):
        nonlocal calls
        calls += 1
        return real_step(self, action)

    saved = advance(new_learner(fee=200, seed=41), 123)
    path = tmp_path / "state.json"
    save_checkpoint(path, saved)
    monkeypatch.setattr(InventoryEnv, "step", counted_step)
    resumed = advance(load_checkpoint(path), 7)
    assert resumed["days_trained"] == 130
    assert calls == 7  # Not 123+7!


def test_cli_resumed_hash_equals_one_long_session(tmp_path):
    short = tmp_path / "short.json"
    long = tmp_path / "long.json"
    for args in [
        ("train", "--fee", 210, "--days", 97, "--seed", 7, "--out", short),
        ("train", "--fee", 210, "--days", 110, "--seed", 7, "--resume", short, "--out", short),
        ("train", "--fee", 210, "--days", 207, "--seed", 7, "--out", long),
    ]:
        result = _run(*args)
        assert result.returncode == 0, result.stderr
    from_resumed = json.loads(_run("evaluate", short).stdout)
    from_long = json.loads(_run("evaluate", long).stdout)
    assert from_resumed["q_sha256"] == from_long["q_sha256"]
    assert from_resumed["days_trained"] == 207
