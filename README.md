# Objectively Smartest Wordle

Can a small Bayesian neural network learn when to spend a guess on a clue? In this version of Wordle, the evaluator picks the opening word at random. The solver has at most five guesses left to win.

**Phase 1 · Bayesian ML** — We plan to train a compact guess scorer in Google Colab and evaluate the complete solver on a CPU. The long-term goal is to find the smallest tested solver that wins **at least 99% of games** under uniform random openings.

[Bayesian ML and Colab implementation plan](bayesian_wordle_colab_plan.md) · [Research PRD](wordle_random_opening_prd.md) · [Benchmark rules and word lists](wordle_roadmap.md)

## When is a clue worth a guess?

Imagine two turns remain and four answers are equally likely.

| Possible answer | Feedback for `LEMON` |
| --- | --- |
| `LIGHT` | 🟩 ⬜ ⬜ ⬜ ⬜ |
| `MIGHT` | ⬜ ⬜ 🟨 ⬜ ⬜ |
| `NIGHT` | ⬜ ⬜ ⬜ ⬜ 🟨 |
| `RIGHT` | ⬜ ⬜ ⬜ ⬜ ⬜ |

Guessing one of the four answers gives a 50% chance of winning within two turns. If the guess misses, all three remaining words give the same feedback.

**Playing `LEMON` guarantees a win in this example.** Each answer produces a different pattern, so the solver knows exactly what to play on the last turn. A word played for information like this is called a *probe*.

Now suppose only `LIGHT` and `MIGHT` remain. Guessing either one guarantees a win and takes 1.5 turns on average. The probe always takes two. We’ll use both cases to check whether the model learns when to change tactics.

## How the Bayesian solver will work

1. **Update the possible answers.** Start with 2,315 equally likely historical answers. After each guess, keep only words that reproduce every clue, including feedback for repeated letters. If 10 answers survive, each has a 10% chance of being correct.
2. **Predict what happens after a miss.** A shared neural network scores one proposed guess at a time. It learns from completed simulations how likely the solver is to win in one, two, three, or four more guesses, or to lose. Training fits a probability distribution over the network’s weights. At decision time, the solver averages predictions across sampled weights.
3. **Choose the next word.** Combine the exact chance of solving immediately with the predicted outcomes after a miss. Prefer the lowest expected guess cost, with an extra penalty for losing tuned on validation games.

The proposed PyTorch model has **12 inputs, 16 hidden units, and 5 outputs**. It learns a mean and scale for each of 293 weights and biases, giving 586 trainable values. The same network evaluates every word, so adding legal guesses does not increase the parameter count.

## Phase 1 milestones

- [x] **Validate the benchmark on CPU.** Verify the word lists, reserve held-out answers and openers, test duplicate-letter scoring, and replay 1,000 seeded games.
- [x] **Generate training examples.** Try different guesses from the same game position and play each branch to completion. The outcomes supply the labels without an expert solver.
- [ ] **Train in Colab.** Fit the Bayesian scorer and a control with the same architecture and a single estimate for each weight. Check that training resumes on a fresh runtime and that the CPU export reproduces predictions.
- [ ] **Evaluate on identical games.** Tune on validation games, freeze the finalists, then compare win rates, loss predictions, probe decisions, and resource use on the full benchmark and held-out games.

The [Colab plan](bayesian_wordle_colab_plan.md) sets the current implementation order. We’ll decide which other algorithms to explore after reviewing the Bayesian results.

## Reproduce the CPU pilot

Run from the repository root on Python 3.11 or later. The recorded run used Python 3.12.14, NumPy 2.5.5 and pytest 9.2.0 on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q
wordle-bench prepare
wordle-bench replay
wordle-bench generate
python scripts/audit.py
```

`prepare` rebuilds the sorted corpus, identity lists and ordered CSV pairs from the pinned [sources](data/sources.json) and [settings](configs/bayes_v1.toml). Replay and generation verify the frozen files before use. Check [the manifest index](data/manifests/index.json) for hashes, seeds and pool assignments. The split uses floor boundaries at 80% and 90% after independent shuffles.

| Identity | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Answer | 1,852 | 231 | 232 |
| Opener | 10,377 | 1,297 | 1,298 |

All 2,315 answers remain in the initial belief. The smoke and training panels draw independently with replacement from training identities. Validation, three holdout panels and the 100,000-game full-corpus panel remain unevaluated.

**[CPU replay](reports/smoke.json)**. Uniform guesses from surviving answers won 988 of 1,000 games. Wins took 4.063 guesses on average. Mean cost was 4.098 with losses scored as seven. Two runs produced the same trace hash. The distribution in the report lists wins on turns one through six followed by losses. These results measure the random control on the smoke panel.

**[Round-zero training data](reports/train.json)**. Generation took about 68 seconds for 10,000 games in this workspace. Three openers won immediately. The audit verified 123,968 branches from 15,496 positions, including 69,423 probe moves, 7,720 losses and 5,136 immediate wins. That leaves 118,832 conditional examples.

The continuation policy samples a survivor uniformly, with a 10% chance of a random unplayed probe when multiple candidates and turns remain. It plays a sole survivor directly. We sample eight distinct actions per position, aiming for four candidates and four probes and filling shortages from the other group. Collection covers turn two and one uniformly preselected turn from three through six if reached. This avoids selecting positions based on future outcomes and produces more early examples. Even a forced position can have exploratory branches.

The trace and ten 1,000-game NumPy shards live under ignored `artifacts/`. Use only the 12 columns in `x` as model inputs. Each shard lists their names in `features`. For example, load one shard for conditional training with

```python
import numpy as np

with np.load("artifacts/train/random-v0-000.npz") as shard:
    rows = shard["rows"]
misses = rows[rows["outcome"] != 0]
x = misses["x"]
y = misses["outcome"].astype("int64") - 1
mask = misses["mask"]
```

Outcome 0 marks an immediate win. Values 1–4 count additional guesses after a miss and 5 means loss. The five mask entries mark feasible conditional classes in that order. Game IDs are zero-based CSV data row numbers. For audit only, `words` and `feedback` store the complete path with empty words and −1 padding. The first `turn - 1` entries are public history. Later entries reveal the outcome. For example, game 0 reached turn six after POPSY, SIEGE, SAINT, SWIFT and SKIRT. STILT won immediately and all seven probe branches lost.

## How we’ll measure success

The evaluator draws the opener uniformly from all 12,972 legal guesses, independently of the hidden answer. The opener counts as turn one, even if it wins immediately. Invalid and repeated guesses each consume a turn under the benchmark rules.

| Question | What we’ll report |
| --- | --- |
| How often does it win? | Six-turn win rate with a 95% confidence interval. The initial target is 99% and the stretch target is 99.9%. |
| How efficiently does it play? | Guess-count distribution, average guesses on wins, and mean cost counting each loss as seven guesses. |
| Does Bayesian learning help? | Paired results against the control, how closely predicted loss probabilities match observed losses, and performance with probes enabled or disabled. |
| How small and fast is it? | Deployment bytes including code, dictionaries, tables, scalers, and weights, plus peak memory, startup time, and CPU latency per turn and per game. |

Phase 1 will deliver a CPU-ready solver, replayable game lists, and a report covering the model comparison, probe decisions, and resource use. All targets above are provisional.

## License

[MIT](LICENSE)
