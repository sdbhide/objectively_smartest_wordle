# Wordle Under Randomized Initial Conditions
## Research PRD — Resource-constrained sequential decision-making

**Status:** Proposed specification (v0.2)

## 1. Executive summary

Develop the smallest, most resource-efficient Wordle-solving system capable of near-optimal sequential decision-making when its opening word is independently randomized rather than strategically chosen.

The system must adapt to the evidence revealed by any legal opening, including intentionally poor openings. It must determine when to gather information (exploration) and when to attempt a solution (exploitation), while operating within a limited guess budget and a small computational and memory footprint.

The project is **architecture-agnostic**. A handcrafted algorithm, mathematical optimization method, compact learned policy, neural network or hybrid may be the best solution. Machine learning is a means of improving the decision policy, not a requirement for success.

The intended contribution is to characterize the **memory–compute–performance–generalization frontier of resource-constrained sequential decision-making under randomized initial conditions**, using Wordle as a controlled experimental environment.

## 2. Research question and hypotheses

> What is the minimum memory and computational capacity required for an adaptive decision-making system to achieve near-optimal Wordle performance when the opening action is independently randomized?

Supporting questions:

- Can a small policy dynamically balance exploration and exploitation as its uncertainty and remaining decision budget change?
- Can strong performance be retained on previously unseen openings and across different opening distributions?
- Is a classical, Bayesian or information-theoretic algorithm sufficient, or does a learned policy improve the resource–performance trade-off?
- Can a compact system approximate expensive lookahead while using substantially less memory and/or computation?
- Is storing knowledge in a compressed dictionary, a small decision policy, learned weights or some combination most efficient?

**Working hypotheses, not conclusions:**

1. Randomized initial conditions broaden the reachable state distribution, reducing the usefulness of a single fixed-opening decision tree and testing strategic adaptability. Randomness is an experimental constraint, not itself proof of intelligence or a way to beat the optimal fixed opener.
2. Exact symbolic/Bayesian state estimation may be inexpensive enough that learning it is unnecessary.
3. A compact state-dependent scoring policy, potentially using only a few learned coefficients or a tiny neural network, may achieve most of the benefit of expensive lookahead.
4. Classical and hybrid approaches may outperform a standalone neural network in total resource efficiency. A zero-trainable-parameter winner is a valid result.

## 3. Problem definition and interface

- Use standard five-letter, six-guess, normal-mode rules, including correct duplicate-letter handling. Freeze and version both the possible-answer list and the permitted-guess list.
- At the start of each episode, the evaluator samples a legal opening guess independently of the hidden answer using a seeded pseudorandom number generator. This imposed guess counts as guess one.
- The solver receives the opening word and feedback, subsequent available guess/feedback history, and remaining guess budget. The model or algorithm does not choose the primary experiment's opening.
- The solver outputs one next guess per turn. It may choose a legal probe that is not a currently plausible answer.
- No hidden answer, solution order, or access to the evaluator's secret-dependent state is allowed. For the strict benchmark, invalid and repeated guesses consume a turn; this is an explicit evaluation convention for fair comparison, not a claim about Wordle's native rejection of invalid guesses.
- All information available to the solver must be declared and accounted for, including candidate lists, learned parameters, fixed heuristics, cached feedback, external lookup tables and precomputed policies.

Compare three explicitly labeled implementation tracks using a common evaluation harness:

| Track | Inference-time resources |
|---|---|
| Classical/symbolic | Handwritten rules, dictionary, Bayesian filtering, information-theoretic scoring and/or lookahead; no learned weights required |
| Hybrid/learned scoring | A symbolic state estimator plus a compact learned decision policy or value approximation; all auxiliary resources counted |
| Standalone neural | A learned policy that emits guesses directly from history without dictionary lookup, candidate filtering, external search or teacher calls at inference |

A precomputed decision table may be included as a measured baseline, not used as a hidden shortcut. The evaluator's word corpus and feedback engine are common test infrastructure, but any corpus or auxiliary data actually accessed by the solver for decisions must count as part of its inference resources.

## 4. Randomized initial conditions

| Condition | Definition | Purpose |
|---|---|---|
| Fixed opener | Same strong opening word each game | Conventional comparison |
| Restricted random | Uniform sample from a fixed top-K informative opener set | Moderate diversity |
| Weighted random | Sample from a frozen information-weighted distribution | Diversity/quality trade-off |
| Uniform random (primary) | Each permitted guess is equally likely, independently of the target | Broad robustness benchmark |
| Challenging openers | Frozen low-information, repeated-letter and rare-letter opener set | Stress test |

Use a versioned corpus, explicit distributions, random seeds and a shared opener–answer evaluation manifest. Uniform random means uniform over legal guesses, not random strings of letters. No information about the hidden answer may influence the opener.

## 5. Conceptual framework: exploration–exploitation

### 5.1 State estimation

Wordle can be expressed as Bayesian sequential decision-making with a hidden but fixed answer. Let b(w) be the current belief about possible answer w. After guess g and observed feedback f:

    b_next(w) ∝ b(w) × 1[feedback(g,w) = f]

The deterministic likelihood is zero or one. With a uniform initial answer prior, this reduces to exact filtering and renormalization over all consistent answers. Other explicitly declared priors can be tested separately.

Bayesian belief updating is conceptually distinct from Bayesian parameter learning: a neural network or reinforcement-learning policy need not have Bayesian weights to act on a Bayesian state. Standalone neural methods may instead approximate the belief or decision policy directly from history.

### 5.2 Action selection under a shrinking budget

An exploratory guess may deliberately be a non-answer that separates possible answers. An exploitative guess attempts to win now. A good policy considers both expected information gain and the value of preserving future turns.

Example: with two turns left and four equally plausible answers LIGHT, MIGHT, NIGHT and RIGHT, the probe LEMON produces four distinguishable feedback patterns. It can identify the answer in one turn and leave the final turn to solve it. Simply guessing among those four candidates has a 50% win probability with two turns. With only two candidates and two turns, attempting a candidate now guarantees a win and may finish sooner.

Consequently, the exploration–exploitation balance depends on:

- Turns remaining.
- Posterior probability of immediate success.
- Number and probability distribution of surviving answers.
- Expected information gain and the sizes/probabilities of feedback partitions.
- Worst or high-risk feedback branches, including families of near-identical words.
- Cost of computing a more sophisticated decision.

Test adaptive scoring, for example:

    score(g | b, r) = α(b,r) H(g) + β(b,r) P(win now | g) − γ(b,r) R(g | b,r)

Here b is the current belief; r is the remaining guess count; H is feedback entropy; R is a proposed estimate of future failure risk. The weights may be handwritten, optimized over training games, or predicted by a tiny learned function. This is an illustrative policy family, not a prescribed architecture or a proof of optimality. Normalize or otherwise reconcile feature scales, and define the risk estimator before experiments.

A successful policy should not optimize colored tiles or immediate information gain alone; judge it on complete game outcomes and its resource costs.

## 6. Optimization objective and resource accounting

Minimize total solver resources subject to chosen win-rate and decision-efficiency constraints, rather than minimizing trainable parameter count alone. Retain a Pareto frontier across footprint, peak memory, computation, success and generalization; do not collapse them into an arbitrary composite score.

### Primary performance metrics

- Win rate within six guesses.
- Mean guesses conditional on wins and full guess-count distribution.
- Loss-adjusted mean cost: actual guesses for a win, seven for a failure. This prevents a policy from appearing faster by losing difficult games.
- Opening-conditioned regret: difference in expected loss-adjusted cost versus an exact policy optimizing the same cost under the same imposed opener, hidden-answer prior, rules and remaining budget. Pair results on identical games; use the win rate as a separate quality constraint.
- When exact optimization is impractical, report a gap to a strong entropy/lookahead baseline, explicitly labeled as a heuristic gap rather than proven regret.

The global fixed-opener optimum is not a fair target in the uniform-random benchmark: the imposed opening may already have lost information that no subsequent policy can recover without extra guesses.

### Resource metrics

| Metric | Accounting rule |
|---|---|
| Total deployment footprint | Uncompressed bytes of solver-specific code, model weights, dictionaries, tables, cached policies and other required static data; report compressed distribution size separately |
| Peak working memory | Maximum solver-owned dynamic state, arrays, buffers and temporary caches, plus report total process peak RSS separately |
| Inference computation | Per-turn and per-game CPU wall time on a specified machine, including filtering, feature calculation and search; report operation counts where practical |
| Trainable and fixed parameters | Report separately, including zero-parameter algorithms |
| Training resources | Time, data volume and compute for learned approaches, reported separately from inference |

Use a consistent runtime and hardware where practical. Report any interpreter/library/runtime overhead separately from solver-specific memory and disclose all external resources. Measure cold initialization separately from steady-state inference; include any loaded lookup tables even if generated on demand and retained.

**Illustrative storage trade-off:** A corpus of 12,972 five-letter words needs about 65 KB for the raw characters alone. A 12,972 × 2,315 table of one-byte feedback codes requires about 30 MB before overhead. Calculating feedback on demand, compact word encoding and streaming partition histograms could reduce memory at the expense of computation. These are approximate examples, not measured implementation results.

### Initial targets (provisional)

| Metric | Initial target | Stretch target |
|---|---:|---:|
| Win rate on uniform random openings | ≥99% | ≥99.9% |
| Mean excess loss-adjusted guesses vs. matched exact policy, where tractable | ≤0.15 | ≤0.05 |
| Learned component size (if used) | ≤100,000 parameters | ≤10,000 parameters |

Learned size is a diagnostic target, not an eligibility condition. Establish the feasible total memory and latency budgets after classical baseline measurements, then compare methods at matched resource budgets. Explore approximate solver-specific footprint tiers such as 32, 64, 128 and 256 KiB, as well as larger reference implementations if useful. Report failed targets and trade-offs honestly.

## 7. Experimental roadmap and candidate methods

**Phase 1 — Ground truth and classical baselines.** Build the reproducible evaluator; measure candidate filtering with random-consistent guessing, immediate-success maximization, greedy entropy, minimax/worst-bucket heuristics, and strong lookahead or exact dynamic programming where tractable. Include adaptive handwritten exploration–exploitation rules. Profile all resources.

**Phase 2 — Small adaptive decision policies.** Keep deterministic state estimation where it is beneficial. Test optimized linear scoring, a handful of state-dependent coefficients, shallow trees or other compact value approximations. Compare fixed, manually adaptive and learned weights. This phase may establish that complex ML is unnecessary.

**Phase 3 — Learned and hybrid alternatives.** If worthwhile, use supervised distillation from diverse opening-conditioned teacher trajectories, reinforcement learning for end-to-end game reward, or small neural architectures. Compare compact MLPs, recurrent models, attention or shared-weight scoring with non-neural alternatives. Sweep from zero/few trainable parameters through approximately 1K, 5K, 10K, 25K, 50K, 100K and 500K if appropriate. Examine pruning, quantization, compact dictionaries and algorithmic alternatives.

**Phase 4 — Generalization and efficiency ablations.** Compare forced fixed-opening versus randomized-opening training/evaluation; constant versus adaptive exploration; table-based versus on-the-fly feedback; candidate-restricted versus full probe selection; dictionary-assisted versus dictionary-free inference. Run memory/compute/accuracy sweeps and report the Pareto frontier.

Each phase must justify additional complexity through measured gains under identical evaluation conditions. It is not necessary to progress to neural approaches to declare a successful result.

## 8. Evaluation and validation

- **In-distribution:** Seeded uniformly randomized opener–answer pairs.
- **Held-out openers:** Exclude a disjoint subset of opening words from learned-policy training/tuning, then evaluate them. They may still be present in the declared vocabulary or used in later turns; this tests opening generalization, not spelling novelty.
- **Held-out answers:** Exclude selected target words from training episodes; specify whether words remain known to the dictionary, were observed elsewhere, or are lexically unseen. Prevent teacher labels, target-based tuning and caches from leaking evaluation identities or outcomes. Separate known-corpus from genuinely unseen-answer benchmarks.
- **Joint holdout:** Evaluate both held-out opening and answer conditions.
- **Distribution shift:** Evaluate restricted, weighted, uniform and challenging openers. Stratify by opening information quality, repeated letters and difficult word families.
- **Exploration diagnostics:** Measure the fraction of non-candidate probes, success after probing, guess-budget sensitivity, and decisions in ambiguous endgame states. Compare probe decisions with matched teacher/lookahead decisions. Probe frequency alone is not a quality metric.
- Compare all models on the same opener–answer manifest, consistent resource limits and evaluation rules. Report sample uncertainty (paired comparisons when applicable) and variation across training seeds; do not tune on final test pairs.
- Start with predeclared reproducible benchmark samples and expand to exhaustive opener × answer coverage or stratified evaluation as compute permits.

## 9. Deliverables and definition of done

- Reproducible simulator/evaluation harness with versioned word corpus, independent randomized opener selection and seeded test sets.
- Classical baseline implementations and resource profiles; adaptive-policy and learned experiments when justified, with configurations/checkpoints and reproducible commands.
- Memory–performance and compute–performance Pareto curves, plus breakdowns by opening quality, guess budget, held-out conditions and exploration behavior.
- Transparent accounting of solver-specific code, dictionaries, lookup tables, cached data, learned weights, working memory and runtime costs.
- Research report identifying the smallest evaluated system meeting the selected performance criteria or explaining why none did; compare exact and approximate baselines fairly and state the scope of any near-optimality claim.

A result with no learned model is just as valid as a learned result. The contribution is understanding which decision strategies and representations are sufficient under constraints, not merely demonstrating another neural Wordle solver.

## 10. Out of scope

Daily answer prediction, exploiting the historical order of solutions, hard mode, consumer-facing game UI, proving human-like intelligence from opening randomization alone, and claiming a global smallest-model record without comparable benchmarks and sufficient evidence.

## 11. Prior-work reference points

- Bertsimas & Paskov, *An Exact Solution to Wordle*, Operations Research (2025): https://doi.org/10.1287/opre.2022.0434
- Wordle-Guesser (public implementation and research notes): https://github.com/ihvo/wordle-solver
- Townsend's dictionary-free neural solver: https://github.com/talontownsend/wordle-neural-solver

These references motivate classical and learned comparisons. Their fixed-opening results are not directly comparable to the proposed randomized-opening benchmark, and they do not establish that its targets are achievable.
