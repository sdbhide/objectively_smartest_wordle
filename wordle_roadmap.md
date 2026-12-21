# Randomized-opening Wordle benchmark roadmap

The [CPU pilot](README.md#reproduce-the-cpu-pilot) completes benchmark steps 1 and 2 below and generates round-zero labels. The [Colab plan](bayesian_wordle_colab_plan.md) moves Bayesian training and its point-estimate control ahead of the remaining classical comparisons. The installed CLI combines corpus and manifest preparation in one command. The [training workflow](README.md#train-and-save-the-scorers) now fits both scorers and verifies CPU exports locally. A Colab runtime reset remains to be checked. Generated traces, shards, checkpoints and exports stay outside Git. The evaluator picks the opening word independently of the answer. Every policy plays the same opener–answer pairs, so differences in results measure decisions made after the opening. The research goal is to identify the smallest evaluated solver that meets the performance targets.

## Files to download

Use these two pinned historical word lists for the first benchmark. Save each file unchanged in `data/raw/`.

| File | Purpose | Download |
| --- | --- | --- |
| `wordle-answers-alphabetical.txt` | 2,315 possible hidden answers in alphabetical order | [Pinned answer list](https://gist.githubusercontent.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b/raw/50838083dca5359b3cacf1ab677059b40c0e025e/wordle-answers-alphabetical.txt) |
| `wordle-allowed-guesses.txt` | 10,657 additional legal guesses | [Pinned additional guesses](https://gist.githubusercontent.com/cfreshman/cdcdf777450c5b5301e439061d29694c/raw/cc443a0688b07ab5947afd3975160975547fc513/wordle-allowed-guesses.txt) |

Record the URLs, SHA-256 checksums of the raw bytes, and expected word counts in `data/sources.json`. Generate `data/corpus/answers.txt` by sorting the answers. Generate `data/corpus/guesses.txt` by sorting the union of both lists. **Draw uniform random openings from this full set of 12,972 words.** An answer word is also a legal opener.

## Proposed repository layout

Use Python for the first implementation. The evaluator owns the hidden answer and the game manifest. Each policy receives the public guess and feedback history, the remaining turn budget, and access to its declared inference resources.

```text
wordle-random-opening/
├── README.md                  # Setup and commands to reproduce the baseline report
├── ROADMAP.md
├── pyproject.toml             # Dependencies, packaging, and CLI entry points
├── docs/
│   └── research-prd.md        # Supplied research specification
├── data/
│   ├── sources.json           # Download provenance, checksums, and word counts
│   ├── raw/                   # Two original downloads
│   ├── corpus/                # Generated answers.txt and guesses.txt
│   └── manifests/             # Frozen opener–answer pairs for evaluator replay
├── configs/                   # Seeds, sample sizes, split rules, opener distributions
├── scripts/                   # Fetch and verify data, build corpus and manifests
├── src/wordle_bench/
│   ├── feedback.py            # Duplicate-aware letter scoring
│   ├── evaluator.py           # Game state, imposed opener, and turn accounting
│   ├── policies/              # Classical baselines and later policy experiments
│   ├── metrics.py             # Outcomes, timing, and resource accounting
│   └── cli.py                 # Benchmark and reporting commands
├── tests/                     # Corpus, feedback, evaluator, policy, and replay checks
└── reports/                   # Results, resource profiles, and comparison plots
```

## Implementation milestones

1. **Freeze the benchmark.** Validate that every corpus entry is five lowercase ASCII letters, that the answer list contains 2,315 distinct words, and that all answers belong to the 12,972-word legal guess pool. Sample the hidden answer uniformly and the opener independently. Record the seed, corpus version, and ordered pairs. **Acceptance:** rebuilding the manifest with the same inputs yields identical pairs, and every policy replays them in order.

2. **Validate six-turn normal mode.** Count the imposed opening as guess one, including when it solves the game. Under the strict benchmark rules, invalid and repeated guesses each consume a turn. Test an opening win, a sixth-turn win, and a loss on budget exhaustion. **Acceptance:** all turn-count fixtures pass, as does the duplicate-letter fixture. Guessing `ALLEY` against `APPLE` must yield green, yellow, gray, yellow, gray.

3. **Compare classical policies.** Start with random-consistent and highest-answer-probability guesses. Add greedy feedback entropy, minimax worst-bucket scoring, and a turn-aware policy that can choose a legal non-answer probe. Run exact search where tractable and lookahead on larger states. **Acceptance:** one documented command produces six-turn win rate, guess-count distribution, mean guesses on wins, and mean cost with each loss scored as seven. Report opening-conditioned regret only against an exact reference with the same opener, prior, budget, and objective. Label comparisons with lookahead as heuristic gaps.

4. **Measure resource use and generalization.** Profile deployment bytes (including dictionaries and tables), peak solver-owned memory, total process peak RSS, cold initialization, and per-turn and per-game latency on named hardware. Compare fixed, restricted, weighted, uniform, and challenging openers. Reserve held-out openers, answers, and joint holdouts before tuning. **Acceptance:** publish paired comparisons with uncertainty and a memory–compute–performance Pareto frontier. Identify the smallest evaluated solver reaching the provisional 99% win target under uniform openings, or quantify the shortfall.

5. **Evaluate learned policies if warranted.** Use the baseline profiles to select a cost worth reducing, such as lookahead latency. First test a compact learned scoring rule with exact candidate filtering. If a standalone neural policy is pursued, evaluate it from history alone, without dictionary lookup or search at inference. **Acceptance:** compare each addition on the frozen games, account for all inference resources, and report training costs separately. A classical solver can be the final research result.
