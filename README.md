# ShopLearn — Lab 08 (Reinforcement Learning)

ShopLearn is a deterministic command-line implementation of the shop from Lab 07. It trains a tabular Q-learner, saves a checkpoint with **the entire state required for exact continuation**, evaluates the saved greedy policy, and compares Q-learning with value iteration and an order-up-to sweep. It uses the instructor-supplied **unchanged** `lab08_core.py`.

## Requirements and installation

Python **3.12** and Git. No GPU, notebook, network API, or API key required.

```bash
# From the repository root on macOS/Linux:
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements file pins exact versions compatible with Python 3.12. For a Windows PowerShell terminal, activate with `.venv\Scripts\Activate.ps1` instead.

## Train, resume, evaluate, compare

All commands below run from the repository root in the activated environment.

```bash
python -m shoplearn train --fee 200 --days 150 --seed 42 --out checkpoints/shop.json
python -m shoplearn train --fee 200 --days 150 --seed 42 --resume checkpoints/shop.json --out checkpoints/shop.json
python -m shoplearn evaluate checkpoints/shop.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
python -m pytest -q
```

`train` takes `--fee` (integer >= 0), `--days` (additional integer days >= 1), `--seed` (integer >= 0), and `--out` (checkpoint file). The options `--alpha` (0 < A <= 1, default 0.5), `--half-life` (H > 0 or `inf`, default 50), and `--epsilon` (0 <= E <= 1, default 0.2) are optional. `--resume FILE` restores learning after a previous session without replaying the already-trained days. With resume, fee and seed must still be supplied and match; omitted optional settings use the checkpoint's values.

`evaluate FILE` prints one JSON object containing `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, a list of 11 greedy orders, and `q_sha256` (SHA-256 of little-endian float64 Q values, including `-inf` for forbidden orders). `compare` prints a JSON object for the three Lab 07 routes. All routes use `gamma = 0.95`. Invalid inputs and damaged checkpoints produce short errors on standard error with a nonzero exit status and no Python traceback.

## How saving works

The checkpoint is versioned JSON and records Q, per-state-action visit counts, the complete shop episode state, the demand RNG state, the independent action RNG state, training parameters, total days, and a SHA-256 checksum. The saved tables are restored without rounding. The training loop exactly matches Lab 07's `run_q_learning`: `SeedSequence(seed).spawn(2)`, initial stock, decaying learning rate per state-action pair, and fresh episodes every 100 days without resetting the demand RNG. The last day of an episode still bootstraps because the episode is truncated, not terminated. A temporary file is written first and only then atomically replaces the checkpoint.

## Tests and continuous integration

Run `python -m pytest -q`. Tests cover the instructor's two learner checks, legal actions, original Q-learning loop equivalence, split-vs-uninterrupted training (including crossing 100-day boundaries), constant step size, deterministic reruns, checkpoint corruption, evaluation hash and policy, CLI inputs, and comparison JSON. `.github/workflows/ci.yml` installs the pinned dependencies and runs the suite on every GitHub push (and pull request) using Python 3.12.

## Project layout

- `lab08_core.py`: instructor's supplied shop and routes — unchanged.
- `shoplearn/learners.py`: the three Lab 07 functions.
- `shoplearn/training.py`: RNG setup, training, and exact resume.
- `shoplearn/storage.py`: checkpoint validation and atomic writes.
- `shoplearn/__main__.py`: `train`, `evaluate`, and `compare` command-line interface.
- `tests/`: regression checks and end-to-end CLI tests.
- `.github/workflows/ci.yml`: GitHub Actions checks.
- `DESIGN.md`: engineering design choices, failure behavior, and AI disclosure.

Do not commit `.venv`, cache directories, or checkpoint files; they are excluded by `.gitignore`.
