# Round 2 notes

## Mechanics seen on the portal (2 December)
- One reward stream per game, shared by every team. Rewards can be negative and look close to N(0, 1), but the strategy does not assume this.
- Accepting at round t locks rounds t+1 to t+15. The next decision is at t+16.
- The ranking objective is each team's best score over many runs, and every run uses a fresh seed.

## Strategy (`solution.py`)
- Record every reward, including those seen while locked, and treat their empirical distribution as the reward law.
- Accept iff `x > V(n-1) - V(n-L-1)`, the exact finite-horizon optimal threshold under that law. It never accepts a reward of zero or less.
- Reset at each new game.

## Evidence
- `lab/sim.py`: over 80 games on each of 11 reward laws, the mean score is within about 0.5 percent of an oracle that knows the true law.
- `lab/tail_scaling.py`: scaling the threshold by c in 0.8 to 1.35 over 20,000 games. c = 1 is best or tied at the 99th and 99.9th percentiles for both N(0, 1) and Exp(10), so the mean-optimal rule is already the right rule for a best-score ranking.
- Predictability check (3 live runs, unbiased samples from bot-greedy and bot-random): the lag 1 to 15 correlation is +0.02 (2 SE 0.08), the absolute-value correlation is +0.04 (2 SE 0.10), and the lag 16 correlation is +0.03 (2 SE 0.09). There is no detectable serial dependence or volatility clustering, so past rewards carry no information about the next one beyond the distribution itself.
