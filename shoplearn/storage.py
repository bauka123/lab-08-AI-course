"""Versioned, integrity-checked JSON checkpoint persistence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

CHECKPOINT_VERSION = 1


class CheckpointError(ValueError):
    """An invalid, unreadable or incompatible checkpoint."""


def _serialize(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _int(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CheckpointError(f"checkpoint has invalid {label}")
    return value


def _float(value: Any, label: str, *, min_exclusive: float | None = None,
           max_inclusive: float | None = None, allow_inf: bool = False) -> float:
    if type(value) not in (int, float, str) or isinstance(value, str) and value != "inf":
        raise CheckpointError(f"checkpoint has invalid {label}")
    try:
        x = float(value)
    except (ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint has invalid {label}") from exc
    if math.isnan(x) or (math.isinf(x) and not (allow_inf and x > 0)):
        raise CheckpointError(f"checkpoint has invalid {label}")
    if min_exclusive is not None and not x > min_exclusive:
        raise CheckpointError(f"checkpoint has invalid {label}")
    if max_inclusive is not None and not x <= max_inclusive:
        raise CheckpointError(f"checkpoint has invalid {label}")
    return x


def validate_payload(payload: Any) -> dict[str, Any]:
    """Validate all checkpoint fields, including the two RNGs and shop state."""
    if not isinstance(payload, dict):
        raise CheckpointError("checkpoint payload must be an object")
    required = {"fee", "seed", "days_trained", "alpha", "half_life", "epsilon",
                "q", "visits", "env_state", "agent_rng_state"}
    if set(payload) != required:
        raise CheckpointError("checkpoint has missing or unknown fields")
    fee = _int(payload["fee"], "fee")
    _int(payload["seed"], "seed")
    days = _int(payload["days_trained"], "days_trained", 1)
    _float(payload["alpha"], "alpha", min_exclusive=0, max_inclusive=1)
    _float(payload["half_life"], "half_life", min_exclusive=0, allow_inf=True)
    _float(payload["epsilon"], "epsilon", max_inclusive=1)
    if float(payload["epsilon"]) < 0:
        raise CheckpointError("checkpoint has invalid epsilon")

    mask = legal_mask(ShopParams(order_fixed_cost=fee))
    shape = mask.shape
    q_raw, visits_raw = payload["q"], payload["visits"]
    if not isinstance(q_raw, list) or not isinstance(visits_raw, list):
        raise CheckpointError("checkpoint tables must be lists")
    if len(q_raw) != shape[0] or len(visits_raw) != shape[0]:
        raise CheckpointError("checkpoint tables have wrong dimensions")
    q = np.full(shape, -np.inf, dtype=np.float64)
    visits = np.zeros(shape, dtype=np.float64)
    for s in range(shape[0]):
        if (not isinstance(q_raw[s], list) or not isinstance(visits_raw[s], list)
                or len(q_raw[s]) != shape[1] or len(visits_raw[s]) != shape[1]):
            raise CheckpointError("checkpoint tables have wrong dimensions")
        for a in range(shape[1]):
            value, count = q_raw[s][a], visits_raw[s][a]
            if mask[s, a]:
                if type(value) not in (int, float) or not math.isfinite(float(value)):
                    raise CheckpointError("checkpoint has invalid Q value")
                q[s, a] = float(value)
                if type(count) is not int or count < 0 or count > days:
                    raise CheckpointError("checkpoint has invalid visit count")
                visits[s, a] = float(count)
            elif value is not None or count != 0:
                raise CheckpointError("checkpoint has invalid illegal-action entries")
    if int(visits.sum()) != days:
        raise CheckpointError("checkpoint visits do not match days_trained")

    try:
        agent = np.random.default_rng(0)
        agent.bit_generator.state = payload["agent_rng_state"]
        env = InventoryEnv(ShopParams(order_fixed_cost=fee))
        env.set_state(payload["env_state"])
        env_state = env.get_state()
        if (env_state["stock"] is None or env_state["rng"] is None
                or env_state["day"] != days % env.params.horizon):
            raise ValueError("environment does not point to the next training day")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint has invalid random/environment state: {exc}") from exc
    return payload


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Verify checksum, format version, shape, values and generators before use."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, UnicodeError, ValueError) as exc:
        raise CheckpointError(f"cannot read checkpoint '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError("checkpoint must be an object")
    if data.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError("unsupported checkpoint version")
    if set(data) != {"version", "payload", "sha256"}:
        raise CheckpointError("checkpoint wrapper is invalid")
    try:
        digest = hashlib.sha256(_serialize(data["payload"])).hexdigest()
    except (TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError("checkpoint content is invalid") from exc
    if not isinstance(data["sha256"], str) or data["sha256"] != digest:
        raise CheckpointError("checkpoint checksum does not match (file damaged)")
    return validate_payload(data["payload"])


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Write safely: replace the target only after a complete temporary write."""
    validate_payload(payload)
    content = {"version": CHECKPOINT_VERSION, "payload": payload,
               "sha256": hashlib.sha256(_serialize(payload)).hexdigest()}
    output = Path(path)
    temporary: str | None = None
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=output.parent, prefix=".shoplearn-", suffix=".tmp") as handle:
            temporary = handle.name
            json.dump(content, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, output)
    except (OSError, ValueError, TypeError) as exc:
        raise CheckpointError(f"cannot write checkpoint '{path}': {exc}") from exc
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
