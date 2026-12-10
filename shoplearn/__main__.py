"""Command-line entry point: python -m shoplearn train|evaluate|compare."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)
from .learners import bellman_backup, epsilon_greedy, q_update
from .storage import CheckpointError, load_checkpoint, save_checkpoint
from .training import GAMMA, advance, new_learner, q_from_payload


def _natural(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer >= 0") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be an integer >= 0")
    return number


def _positive_int(value: str) -> int:
    number = _natural(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1")
    return number


def _at_least_two(value: str) -> int:
    number = _natural(value)
    if number < 2:
        raise argparse.ArgumentTypeError("must be an integer >= 2")
    return number


def _bounded_float(value: str, *, minimum: float, maximum: float | None = None,
                   strict_min: bool = False, allow_inf: bool = False) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if (math.isnan(number) or math.isinf(number) and not (allow_inf and number > 0)
            or number < minimum or strict_min and number == minimum
            or maximum is not None and number > maximum):
        raise argparse.ArgumentTypeError("value is outside the allowed range")
    return number


def _alpha(value: str) -> float:
    return _bounded_float(value, minimum=0, maximum=1, strict_min=True)


def _epsilon(value: str) -> float:
    return _bounded_float(value, minimum=0, maximum=1)


def _half_life(value: str) -> float:
    return _bounded_float(value, minimum=0, strict_min=True, allow_inf=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m shoplearn", description="Lab 08 inventory learner")
    sub = p.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train N more days and save a checkpoint")
    train.add_argument("--fee", type=_natural, required=True)
    train.add_argument("--days", type=_positive_int, required=True)
    train.add_argument("--seed", type=_natural, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume", default=None)
    train.add_argument("--alpha", type=_alpha, default=None)
    train.add_argument("--half-life", type=_half_life, default=None)
    train.add_argument("--epsilon", type=_epsilon, default=None)

    evaluate = sub.add_parser("evaluate", help="Score a saved greedy policy")
    evaluate.add_argument("file")

    compare = sub.add_parser("compare", help="Compare the three Lab 07 routes")
    compare.add_argument("--fee", type=_natural, required=True)
    compare.add_argument("--days", type=_positive_int, required=True)
    compare.add_argument("--n-seeds", type=_at_least_two, required=True)
    return p


def do_train(args: argparse.Namespace) -> dict:
    if args.resume is None:
        payload = new_learner(fee=args.fee, seed=args.seed,
                              alpha=0.5 if args.alpha is None else args.alpha,
                              half_life=50.0 if args.half_life is None else args.half_life,
                              epsilon=0.2 if args.epsilon is None else args.epsilon)
    else:
        payload = load_checkpoint(args.resume)
        for name, incoming in (("fee", args.fee), ("seed", args.seed),
                               ("alpha", args.alpha), ("half_life", args.half_life),
                               ("epsilon", args.epsilon)):
            if incoming is not None and incoming != (float(payload[name]) if name in ("alpha", "half_life", "epsilon") else payload[name]):
                raise ValueError(f"resume settings mismatch: {name}")
    result = advance(payload, args.days)
    save_checkpoint(args.out, result)
    return {"days_trained": result["days_trained"], "fee": result["fee"],
            "seed": result["seed"], "out": args.out}


def do_evaluate(filename: str) -> dict:
    payload = load_checkpoint(filename)
    params = ShopParams(order_fixed_cost=payload["fee"])
    mask = legal_mask(params)
    q = q_from_payload(payload)
    policy = greedy_policy(q, mask)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    score = score_policy(params, policy, GAMMA)
    return {
        "days_trained": payload["days_trained"],
        "fee": payload["fee"], "seed": payload["seed"],
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": np.argmax(np.where(mask, q, -np.inf), axis=1).astype(int).tolist(),
        "q_sha256": hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest(),
    }


def do_compare(args: argparse.Namespace) -> dict:
    cmp = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                             backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days,
                             seeds=tuple(range(args.n_seeds)))
    # Wall-clock seconds are intentionally excluded to keep the JSON reproducible.
    rows = [{key: value for key, value in row.items() if key != "seconds_per_run"}
            for row in cmp.rows()]
    return {"fee": args.fee, "days": args.days,
            "n_seeds": args.n_seeds, "optimum": cmp.optimum, "routes": rows}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "train":
            result = do_train(args)
        elif args.command == "evaluate":
            result = do_evaluate(args.file)
        else:
            result = do_compare(args)
    except (CheckpointError, OSError, ValueError, RuntimeError, OverflowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
