# Challenge 1: rule ledger

The working scope is **Challenge 1**. This ledger records the participant client at commit `abdff756856cc20120e64c73362e2861a5293ff1`. The client describes a sequential reward-acceptance game, but the current README does not yet supply Challenge 1's reward process, payoff mechanics or scoring objective. Resolve those details from the organiser's README before designing algorithms.

## Documented interface and rules

The strategy must expose the exact seven-parameter function below. It returns `True` to accept the offered reward or `False` to skip. The local client accepts Python `bool` and NumPy `bool_` return values. Sources: [AGENTS.md](../AGENTS.md#L8-L20), [starter strategy](../solution.py#L4-L21), [return-type checks](../src/gr_tradinggame/coding/client.py#L52-L71).

```python
def play(reward: float, lockout: int, t: int, T: int,
         your_score: float, other_scores: list[tuple[float, bool]],
         is_locked: bool) -> bool:
```

| Argument | Documented meaning |
| --- | --- |
| `reward` | Reward offered this round; the distribution is not specified. |
| `lockout` | Number of rounds locked out following acceptance; documented default is 15. |
| `t` | Current round, indexed from 1 through `T`. |
| `T` | Total rounds; AGENTS.md describes a 2,000-round simulation. |
| `your_score` | Own cumulative score through round `t-1`. |
| `other_scores` | Other teams' `(score, is_locked)` values from round `t-1`; empty on round 1. |
| `is_locked` | Own lockout status for the current round `t`. |

The function is called every round, including during lockout. Returning `True` while locked has no effect, but the strategy still observes the reward and game state. In particular, the opponents' lock flags refer to the preceding round, whereas the supplied own lock flag refers to the current round. Sources: [README](../README.md#L33), [argument definitions](../AGENTS.md#L14-L20).

Variables may store state within a run, not between runs. The source wrapper executes the submitted source and subsequently calls its `play` function in the same namespace. The repository does not supply the server's game-reset implementation. Sources: [starter state comment](../solution.py#L1-L2), [source wrapper](../src/gr_tradinggame/coding/blackbox.py#L8-L32).

Use Python 3.11 or newer and `uv` as instructed in the README; the package metadata's broader `>=3.10` floor is not a reason to disregard that setup instruction. Strategy code on the server may use the Python standard library, NumPy and pandas. Other locally installed packages are not documented as available to strategies. The local client's requests, cloudpickle and IPython dependencies support testing and transport. Sources: [setup](../README.md#L3-L11), [server packages](../README.md#L43), [package metadata](../pyproject.toml#L5-L11).

The documented server budget is 60 seconds per team per game; a team exceeding it is benched for the remainder of that game. The local game-like check requires an average below 15 ms per call. Passing it does not verify timing on the server. Source: [runtime requirements](../README.md#L35-L43).

The original starter at commit `abdff756856cc20120e64c73362e2861a5293ff1` appends every observed reward to `history` and unconditionally returns `True`, including while locked. The current candidate uses a history-adaptive Gamma/empirical tail and opportunity-cost threshold; its score model remains conditional on the payoff and timing assumptions recorded here. The public portal observed on 2 December labels Round 1 as exponential with mean 10 and identifies best score as the ranking objective. That portal label is separate evidence from the client README.

## Local harness behavior, not additional game rules

`test.py` tests an imported callable through cloudpickle. `submit.py` first tests a callable, then submits the text of `solution.py`; that text follows the IPython source wrapper. Both routes can be checked offline using `Client.test`, without invoking `Client.submit`. Sources: [test entry point](../test.py#L1-L5), [submission entry point](../submit.py#L10-L13), [wrapper selection](../src/gr_tradinggame/coding/client.py#L45-L50), [decoding](../src/gr_tradinggame/coding/blackbox.py#L46-L50).

The harness checks a small set of edge cases three times, then runs **300** sequential calls with `T=2000`, lockout 15 and 23 synthetic opponents. It follows these with 1,000 randomized calls using varying `T`, `t`, lockout, scores and opponent counts. These calls share a wrapper instance and are not a complete chronological game. Source: [test sequence](../src/gr_tradinggame/coding/client.py#L39-L120).

In the sequential speed check only, rewards are sampled from an exponential distribution with rate 0.1. An acceptance at `t` sets `locked_until = t + 15`, and later calls are marked locked while their index is at most that value. Opponent scores and own scores are generated synthetically rather than calculated from a complete game. These implementation choices **do not establish** the actual reward law, opponent behavior, payoff calculation or server lockout boundary. Source: [synthetic speed check](../src/gr_tradinggame/coding/client.py#L77-L95).

The tests establish interface compatibility and provide a local speed check. They do not calculate a competitive score, model contention for rewards, compare policies, or validate the server's distribution. The server game engine is absent from this checkout.

## Questions requiring organiser rules or the game engine

Before selecting an objective or implementing game-specific logic, resolve these points:

1. **Challenge 1 specification:** What reward process, payoff mechanics and scoring objective apply specifically to Challenge 1? What marks its start and end?
2. **Payoff and contention:** Does each eligible acceptor receive the full reward independently, or is the payoff shared, normalized, contested or otherwise affected by other teams' actions? Is the displayed `reward` already the amount credited?
3. **Winning objective:** Is success determined by cumulative score, expected score across games, probability of winning, rank, a normalized score, or another aggregate? How are ties and the three challenges combined?
4. **Reward process:** What are its support and distribution? Is it stationary or changing within or between games? Are rewards independent over time and common to all teams? Can rewards be negative?
5. **Exact timing:** After accepting on round `t` with lockout `L`, what is the first eligible round? Is lockout applied immediately, and can its length change? How are previous-round opponent lock flags advanced to the current round?
6. **State and runtime:** Is a fresh strategy instance created for every game and challenge? Does the 60-second budget include initialization, and what Python and NumPy/pandas versions run on the server?

Submission remains a later step. The README documents unlimited resubmission, use of the latest submission, and setting the team password on the first submission. Keep committed credentials empty. Sources: [submission rules](../README.md#L45-L57), [credential convention](../AGENTS.md#L25). No submission or server contact is required to resolve the local client contract.

## Shared working method

The current preparation branch is `codex/challenge-preparation`. Keep candidate strategy work on separate feature branches. Develop original implementations using the permitted libraries; do not copy external strategy implementations. Live submissions are not part of environment setup or offline validation.

Proceed in this order:

1. Formalize Challenge 1's mechanics from the organiser's README, recording the exact source revision and any remaining ambiguity. Do not design algorithms while the required mechanics remain unspecified.
2. Check the formalization against simple examples with exact, hand-calculated payoffs, scores and lockout boundaries.
3. Run and preserve the unchanged starter baseline under the confirmed mechanics.
4. Compare each candidate with that baseline under the same conditions: rules, evaluation games, random seeds where applicable, runtime limits and scoring objective. Record source revisions and results together.
5. Share the comparable results before merging. Merge candidate strategy changes only after they demonstrate better results under the agreed evaluation conditions.
