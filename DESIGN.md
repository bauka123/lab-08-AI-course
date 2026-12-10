# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Full Q table (including the legal-action layout) | Saved; illegal actions encoded as JSON `null` and restored as `-inf` | Q values must be bit-identical after resuming. |
| State-action visit counts | Saved | The learning rate depends on visits for each pair, not only on total days. |
| Number of days trained | Saved | Correct reporting and continuous total across sessions. |
| Fee, seed, alpha, half-life, epsilon | Saved | Detect configuration mismatches; avoid changing the learning process. |
| Current shop stock, episode day, shop demand RNG state | Saved by `InventoryEnv.get_state()` | Continue at the exact next demand draw, including across the 100-day boundary. |
| Agent exploration RNG state | Saved | Epsilon-greedy must make the same random choices after a restart. |
| File version and SHA-256 checksum | Saved | Detect incompatible or damaged checkpoint files before training. |
| Shop parameters other than fee; legal-action mask | Recomputed from `ShopParams` and `legal_mask()` | They are fixed by the supplied code and do not change during training. |
| Greedy policy, score, optimum, regret, Q SHA-256 | Recomputed at evaluation | These are outputs derived from the Q table and the fixed shop model. |

Saving only the fee, seed, and day count would require replaying every earlier day. That violates the explicit no-replay requirement, has cost proportional to all earlier training days, and makes the checkpoint useless for fast continuation. Exact continuation requires the current Q values, per-pair visit counters, both RNG states, and the shop state. JSON serialization preserves Python float round trips exactly.

## 2. Tools and storage

| Choice | Alternative | Reason |
|---|---|---|
| Versioned JSON checkpoint with checksum and atomic replacement | Pickle or compressed NumPy NPZ | JSON is inspectable, portable, and avoids executing pickled objects; the small 11×11 arrays do not need compression. |
| Standard `argparse` | Typer / Click | Comes with Python, provides typed options and readable argument errors with no extra dependency. |
| `pytest` | `unittest` | Concise parametrized tests and convenient temporary directory fixtures. |
| Exact `==` version pins in `requirements.txt` | `uv.lock` | A simple `pip install -r requirements.txt` is sufficient for the small project on Python 3.12. |
| GitHub Actions, Python 3.12 | Manual local testing only | Every push is checked on a clean runner, matching the instructor's Python version. |
| NumPy vectorization for Bellman backup and Q table | Nested Python loops | Direct expression of the mathematical operations with a familiar library from Lab 07. |

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint | Nonzero exit code and short stderr message; no traceback | `test_bad_cli_inputs_are_friendly` |
| Truncated, corrupted or unsupported checkpoint | Reject before training or writing output | `test_checkpoint_rejects_truncation_damage_and_wrong_version` |
| Missing or out-of-range CLI argument | `argparse` reports invalid input and exits nonzero | `test_bad_cli_inputs_are_friendly` |
| Resume with wrong fee/seed/hyperparameter | Reject mismatch; destination file not created | `test_command_line_resume_and_no_out_on_mismatch` |
| A fresh session after the 100-day episode boundary | Restore correct state, no skipped/duplicated days | `test_resume_exact_after_file_roundtrip` |
| Unwritable output path | Report a short file error; never show a Python traceback | `save_checkpoint`'s error handling |

One failure not handled is a system-level crash or power loss during the filesystem's final rename/fsync sequence; stronger durability guarantees would require file and directory `fsync`, multi-file backups and filesystem-specific tests. The existing write strategy reduces exposure by writing to a temporary file first.

## 4. AI-use declaration

I used **ChatGPT (OpenAI)** to help draft and review the command-line interface, training persistence, checkpoint verification, tests, GitHub Actions workflow, README, and this DESIGN.md. The `lab08_core.py` file is provided by the instructor and is kept unchanged. The three algorithm functions in `shoplearn/learners.py` follow the Lab 07 formulas and were checked with the instructor's self-checks. I am responsible for understanding, testing, and explaining the submitted work.
