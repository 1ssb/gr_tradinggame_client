# Challenge 1 environment and collaboration

Use this fork: `https://github.com/1ssb/gr_tradinggame_client`. Preparation is on `codex/challenge-preparation`. Keep strategy candidates on separate branches and compare results under the same confirmed Challenge 1 rules before merging. Work on the remaining two challenges and live submissions comes later.

## Reproduce the environment

Follow the repository's Python 3.11 and uv setup, preserving the existing lockfile:

```bash
uv sync --locked --python 3.11
uv run --locked --python 3.11 python test.py
uv run --locked --python 3.11 python scripts/check_environment.py
uv pip check --python .venv/bin/python
```

The full offline validation report is written to `artifacts/environment.json`, which is ignored by Git. It records the Python and package versions, source revision, lockfile hash, solution hash, serialization checks and callback timing. For an already installed environment, `.venv/bin/python scripts/check_environment.py` runs the same checks directly.

On the prepared Mac, uv is available at `../.venv/bin/uv`, and the client interpreter is `challenge/.venv/bin/python` relative to the surrounding workspace. The client environment is isolated and contains only this project's locked dependency closure. Its Python 3.11.18 installation and package imports have been verified locally.

## Library boundary

Submitted strategy code may use the **Python standard library, NumPy and pandas**, as documented in the README. The client's declared requests, cloudpickle and IPython packages implement local testing and submission transport. They do not extend the strategy's permitted libraries. Make strategy implementations original and self-contained in `solution.py`; keep credentials empty in committed `config.py`.

The shared team name is `SSBKNB`. Store its privately shared credentials in the ignored `config.local.json`, using `config.local.example.json` as the format. `config.py` loads this local file; its checked-in team and password defaults remain empty. The server sets the password on the first submission, which remains a later step.

## What the offline check establishes

The validation script checks the exact seven-argument signature and explicit strategy imports. It exercises both the callable/cloudpickle test route and the source-text route used for submission, checks adapter state, decodes the source payload, and executes a complete deterministic 2,000-call timing trace. It also runs `submit.py` with synthetic configuration and mocked HTTP, validating the source payload without contacting the game server or using real credentials.

These are compatibility and timing checks. They do not score a strategy against the actual game or establish its reward distribution. The original always-accept baseline is preserved at commit `abdff756856cc20120e64c73362e2861a5293ff1`; `solution.py` now contains the history-adaptive Gamma/empirical-tail candidate.

The candidate learns from all finite offers, including locked rounds. It blends a fitted positive Gamma tail with the empirical tail, computes the opportunity cost of lockout, and uses a finite-horizon correction near the end. Its imports are only `math` and `bisect` from the standard library. Local source-wrapper validation measured 0.307 ms per call, below the 15 ms local target. The paired synthetic benchmark is reproducible with `python analysis/benchmark_challenge1.py --seeds 8 --output artifacts/challenge1_benchmark.json`; those synthetic results are conditional on independent full payouts and the modeled lockout convention.

## First-challenge method

Read the [rule ledger](CHALLENGE_1_RULES.md) first. Confirm the reward process, payoff calculation, winning objective and precise lockout boundary from the organiser's README before building a game evaluator. Check that evaluator against hand-calculated cases, then preserve baseline results and compare original candidates under identical conditions. Record the rules revision, source commit, evaluation inputs, score and runtime for each comparison.

Routine development and evaluation stay on the Mac. Use the cluster allocation for large optimization workloads when justified by the confirmed game and evaluation cost. Any research tooling used separately does not become a submission dependency.
