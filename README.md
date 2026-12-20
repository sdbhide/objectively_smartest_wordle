# Objectively Smartest Wordle

How small can a Wordle solver be and still win **at least 99% of games** when it has no say in the opening word?

The evaluator picks the first guess at random. Every solver plays the same opening words against the same hidden answers, so the comparison measures what each solver does with the clues it gets and the five guesses it has left.

**Status** — Research proposal. The first milestone is a replayable Python benchmark for classical solvers. The targets below are provisional. No solver or benchmark results are available yet.

[Research PRD](wordle_random_opening_prd.md) · [Implementation roadmap and word lists](wordle_roadmap.md)

## How the benchmark works

1. Draw a hidden answer uniformly from 2,315 historical answers. Independently draw the opener uniformly from all 12,972 legal guesses, including the answers.
2. Count the opener as guess one of six. If it matches the answer, the game ends immediately.
3. Give the solver the public guess and feedback history and the remaining turn count. In normal mode, it can play any legal word, including a probe that cannot be the answer. Under the benchmark’s strict scoring rules, repeated and invalid guesses each cost a turn.
4. Save the seed, word-list version, and ordered opener–answer pairs so every solver can replay the same games.

For example, if the evaluator opens with **ALLEY** against **APPLE**, the solver sees the following feedback.

| A | L | L | E | Y |
|:-:|:-:|:-:|:-:|:-:|
| 🟩 | 🟨 | ⬜ | 🟨 | ⬜ |

The first L is yellow and the second is gray, so the answer contains exactly one L. With five turns left, the solver can try a plausible answer or use a probe to distinguish several candidates at once.

## What counts as success?

| Measure | Initial target | Stretch target |
| --- | ---: | ---: |
| Win rate within six guesses under uniform random openings | ≥99% | ≥99.9% |
| Mean extra guesses versus a matched exact policy, with losses scored as seven | ≤0.15 | ≤0.05 |

Scoring a loss as seven prevents a solver from looking fast simply because it loses difficult games. Reports will also show the full guess-count distribution and mean guesses on wins. Where exact search is feasible, the reference policy must face the same opener, answer prior, rules, budget, and scoring objective. Comparisons with approximate lookahead will be labeled as heuristic gaps.

**Size includes everything the solver needs to play.** A solver with zero learned parameters might still rely on a large lookup table. For example, caching one byte of feedback for every guess–answer pair would take about 30 MB before overhead. Computing feedback on demand saves storage but costs time.

The benchmark will report deployment size, peak memory, startup time, and latency per turn and per game. The goal is to identify the smallest tested solver that meets the performance targets and show where extra memory or computation improves play.

## Roadmap

1. **Freeze the games.** Verify the pinned word lists and generate reproducible opener–answer pairs.
2. **Validate the evaluator.** Test duplicate letters, opening wins, sixth-turn wins, and losses.
3. **Compare classical solvers.** Start with random consistent guesses and likely answers, then test entropy, minimax, turn-aware probes, and search.
4. **Measure efficiency and generalization.** Profile each solver on the same hardware and test on held-out openers, answers, and combinations of both.
5. **Test learning where it helps.** If the baselines reveal a bottleneck, try a compact learned scoring rule alongside exact candidate filtering. A standalone neural solver would have to play from history alone, without dictionary lookup or search. A classical solver could be the final result.

See the [roadmap](wordle_roadmap.md) for data sources and acceptance criteria, and the [research PRD](wordle_random_opening_prd.md) for hypotheses, evaluation design, and resource accounting.

## License

[MIT](LICENSE)
