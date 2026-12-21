# Bayesian ML first · A Colab implementation plan for Objectively Smartest Wordle

**Phase 1 research plan** · [Repository snapshot](https://github.com/sdbhide/objectively_smartest_wordle/tree/f39803f9fdf5572a6a591387f21536eb52deceea) · Companion to the [v0.2 PRD](https://github.com/sdbhide/objectively_smartest_wordle/blob/f39803f9fdf5572a6a591387f21536eb52deceea/wordle_random_opening_prd.md) and [roadmap](https://github.com/sdbhide/objectively_smartest_wordle/blob/f39803f9fdf5572a6a591387f21536eb52deceea/wordle_roadmap.md)

> How little memory does a solver need to learn when a clue is worth spending a guess on, given a first word it did not choose?

Start with a **small Bayesian neural network that scores one proposed guess at a time**. Give it the same task for every legal word. Sharing weights across guesses keeps its size independent of vocabulary size. Use a CPU for the benchmark and final deployment measurements. Use paid Colab for batched training, parallel simulations when they help, and size comparisons.

The first deliverable is a reproducible experiment that learns from completed games and runs on an ordinary CPU. The longer-term goal is the smallest tested system reaching 99% wins under uniform random openings. All sizes, sample counts and training settings below are starting proposals.

## 1. Keep the benchmark and change the order of work

The original roadmap prioritized classical solvers. Keep their corpus, replay and scoring specifications. Move the learned policy immediately after evaluator validation. Defer a suite of entropy, minimax, lookahead and exact-search solvers to a later comparison phase. No expert solver or optimal trajectory dataset is needed to start.

This first experiment belongs to the PRD’s **hybrid track**. It uses a dictionary and an exact consistency check. Two kinds of uncertainty play different roles.

| Question | How the system answers it | When it changes |
|---|---|---|
| Which answer could be hidden? | Start uniform over the 2,315 answers. Keep words whose simulated feedback matches every observation. Each of the N survivors has probability 1/N. | After every valid guess |
| How good is this move with the turns left? | Learn a probability distribution over network weights from training outcomes. Average its outcome predictions to rank guesses. | Fit during training and freeze for evaluation |

The first row alone is Bayesian inference. The second makes this Bayesian ML. A probe can reveal the hidden answer even when the network is confident about its value. Uncertainty about model weights alone is a poor reason to spend a turn.

## 2. Prepare a reproducible CPU workspace

Start on Ubuntu or a CPU-only cloud workspace. Keep the Python package in GitHub and the Colab notebook thin. The following commands use the public repository. Skip cloning if you already have a checkout.

```bash
git clone https://github.com/sdbhide/objectively_smartest_wordle.git
cd objectively_smartest_wordle
git switch -c research/bayesian-policy
git rev-parse HEAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pytest torch
```

Record the Python and package versions that pass the tests. Add project dependencies to `pyproject.toml` and keep separate CPU and Colab environment records. Ignore virtual environments, generated episode data, caches and training checkpoints in Git. Commit source, configurations, tests, concise reports and the notebook with outputs cleared.

### Proposed files in implementation order

| Path | Responsibility |
|---|---|
| `scripts/prepare_corpus.py`, `scripts/make_manifests.py` | Verify raw data, freeze splits and generate replayable games |
| `src/wordle_bench/feedback.py`, `evaluator.py` | Score guesses, keep the answer private and enforce turn limits |
| `src/wordle_bench/belief.py`, `features.py` | Update candidates and summarize each possible action |
| `src/wordle_bench/rollouts.py`, `policies/bayesian.py` | Produce outcome labels and score guesses |
| `src/wordle_bench/train.py`, `metrics.py`, `cli.py` | Fit, resume, export, replay and profile |
| `configs/bayes_v1.toml`, `tests/`, `notebooks/01_bayesian_policy.py` | Store settings, regression tests and the Colab workflow |

**Done when** a fresh checkout can install the package and run its tests on CPU. The [CPU pilot](README.md#reproduce-the-cpu-pilot) combines preparation and manifest generation in the installed CLI. The [Jupytext source](notebooks/01_bayesian_policy.py) drives training, recovery and export. See the [local run](README.md#local-validation-run).

## 3. Freeze the corpus and split before generating training games

I checked the files on GitHub at the linked revision. The raw data is already present. Preserve it unchanged.

| Existing path | Verified distinct words |
|---|---:|
| `data/raw/wordle-answers-alphabetical.txt` | 2,315 |
| `data/raw/wordle-allowed-guesses.txt` | 10,657 |
| Sorted union used for opening and guessing | 12,972 |

1. Verify five lowercase ASCII letters per word, uniqueness, disjoint raw lists and the union size. Save raw-byte SHA-256 hashes, source URLs from the roadmap and counts in `data/sources.json`. Generate sorted `data/corpus/answers.txt` and `guesses.txt`.
2. Use independent seeded permutations to partition **opener identities** and **answer identities** separately into 80% training, 10% validation and 10% test. Save the actual partitions and rounding rule. Never pass split membership to the policy. Keep the entire public answer list available for belief updates, including held-out words.
3. Draw training games independently and uniformly from the two training partitions. Use validation partitions for tuning. Reserve three diagnostic panels for unseen openers, unseen target identities and both together. For single-axis panels use the other axis’s training identities. An unseen target can still appear in the dictionary or as a guess. This tests exposure as a hidden target.
4. Separately freeze a **headline benchmark** over the full 12,972 × 2,315 product. Draw 100,000 independent uniform pairs with replacement using a dedicated evaluation seed. This estimates performance on the known corpus and can overlap training. Report the disjoint panels alongside it. Keep the headline results sealed until configuration selection is complete.
5. Save corpus hashes, split IDs, seeds, RNG implementation, ordered pairs and a manifest hash. Only the evaluator sees the answer column. Use identical pairs across variants. For the disjoint panels, exclude test games and all their branches from training and tuning. The uniform belief over the public corpus is the deployment assumption. Its probabilities can be miscalibrated on identity-restricted splits, so report calibration by panel.

**Done when** independent builds reproduce identical manifest hashes, the split intersections are empty within each axis and the opener has no dependence on the secret. An opening win is legal.

## 4. Validate feedback and belief updates before training

- Match greens first. Allocate yellows from remaining letter counts, left to right. Encode the five colors as a base-3 integer from 0 to 242 and check decoding. `ALLEY` against `APPLE` must yield green, yellow, gray, yellow, gray.
- Count the opener as turn one. Stop immediately on a win. Test a first-turn win, sixth-turn win, six-turn loss, and repeated and invalid guesses. Each invalid or repeated guess costs one turn under the benchmark. Invalid strings provide no new evidence.
- After each legal observation, remove every answer that would have produced different feedback. Test that the true answer always survives, the posterior sums to one and the survivor count never increases. An empty set on a generated game is a bug. Halt and log the replay.
- Test that two hidden answers producing identical public history give identical policy inputs, including any action shortlist. Keep secret IDs, seeds, episode order and future feedback out of the input.

**First checkpoint** — replay 1,000 CPU games using uniformly random surviving candidates after the opener. Store a trace and metrics. This gives a cheap control and catches evaluator failures before GPU time is spent.

## 5. Define what the network learns

For each unplayed legal guess g, calculate its immediate solve probability **p** exactly. It is 1/N for a survivor and zero for a pure probe. The network predicts what happens **if g misses** and the current continuation policy plays the rest of the game.

Use 12 input features per state–guess pair. Compute them from public history and the declared corpus. Partition the surviving answers by the feedback each would give for g. For a bucket containing k answers, its mass is k/N.

| Group | Features |
|---|---|
| State (3) | Turns left r including the proposed move, log(1 + N), indicator N ≤ r |
| Immediate outcome (2) | Candidate indicator, p |
| Partition (5) | Feedback entropy in bits, largest bucket mass, sum of squared masses, total mass in singleton buckets, number of occupied buckets divided by N |
| Letter evidence (2) | Mean posterior presence probability across distinct letters in g, mean posterior match probability at its five positions |

Fit feature scaling on training rows only. Keep all 12 values and scalers documented. Partition calculations can dominate runtime. Time them separately. Later remove the five partition features as a group to measure whether cheaper inputs suffice.

**Prediction head.** After the opener, at most five turns remain. Use five classes for a miss followed by a win in 1, 2, 3 or 4 additional guesses, or a loss. Mask classes requiring more than r − 1 extra guesses before softmax. For r = 1, a miss is a certain loss. When N = 1, play the sole candidate. Log these exact shortcuts and apply them to all comparable variants.

For a proposed move on turn t = 7 − r, let q be the predicted conditional probabilities averaged over sampled weights. Rank actions by the following expected final cost, with a tunable extra penalty λ for losing.

```text
P(loss) = (1 − p) × q(loss)
E[cost] = p × t + (1 − p) × [sum over valid j of q(j) × (t + j) + 7 × q(loss)]
decision score = E[cost] + λ × P(loss)       # lower is better
```

Try λ in {0, 1, 3, 10} on validation. Report the original cost with losses scored as seven regardless of λ. Use deterministic tie-breaking. Choose the lowest validation cost among policies meeting the win target. If none qualify, report the highest win rate and shortfall, breaking ties by cost.

**Decision test.** In a synthetic state with two turns and four equal answers LIGHT, MIGHT, NIGHT and RIGHT, LEMON distinguishes all four. A candidate-first strategy wins half the time. With two turns and only LIGHT and MIGHT, guessing a candidate guarantees a win in 1.5 turns on average, while the probe takes two. Check both decisions on the learned policy without hard-coding these words. Keep these as diagnostic fixtures outside the headline results.

## 6. Generate training labels without an expert solver

Start with 1,000 training episodes for debugging, then 10,000 for the first fit. Scale toward 100,000 only after timing the pipeline. Use a fixed policy for each round of data generation.

1. After the assigned opener, visit states using the current policy. In round zero use random surviving candidates, with a small fraction of random legal probes when more than one turn remains. Save the public history before each action.
2. At each nonterminal state sample up to eight distinct moves, split between survivors and legal non-candidates. Fill unused slots from the other group. Sample independently of the secret. Include the current policy’s preferred move once available. For the first pilot cap collection at two states per game, balancing early and late turns.
3. Fork the evaluator for each move against the same episode answer. For every miss, complete that branch with the frozen continuation policy, updating the belief after each guess. Record the additional guesses to win or the loss class. Keep immediate wins for scoring checks and exclude them from the conditional training loss. Never expose the answer through features or resample a held-out target for training.
4. Group all branches from a game together. Save compact shards containing features, outcome, legal class mask, game ID, turn and policy version. Use IDs for auditing only. Track the number of losses, pure probes and examples at each turn. Confirm every label respects the remaining budget.
5. Fit the model, freeze it, then use it as the next continuation policy. Collect fresh games including occasional exploratory moves for coverage. Refit on fresh labels or relabel old states under the new continuation. Keep versions separate because the predicted outcomes depend on who plays the remaining turns.

Run one improvement round first. Retain the previous checkpoint if complete-game validation deteriorates. Training-time random exploration serves data coverage. During evaluation, the assigned opener is the only mandatory random move.

**Cost control.** For initial training-policy replays, use all surviving candidates plus a reproducible sample of 64 unplayed non-candidates. Derive the sample from public history and a fixed policy seed. Score guesses in chunks. Compare with 256 probes and the full legal set on a smaller validation panel. Declare the shortlist in every result. A missed probe may reflect shortlist coverage. For the LEMON diagnostic, include that action explicitly when testing the ranker, then report separately whether the deployed shortlist finds a useful probe.

## 7. Fit a genuinely Bayesian model

Implement one shared PyTorch network with 12 inputs, 16 hidden units, a tanh activation and 5 output logits. Including biases, this gives **293 weights and biases**. For each scalar learn a Gaussian mean and a scale parameter, for **586 trainable scalars**. At float32 precision the two arrays require 2,344 bytes before serialization, scalers, vocabulary, code and working memory.

- Begin with independent zero-mean Gaussian priors, using a standard deviation of 1/√fan-in for layer weights and 1 for biases. Parameterize each posterior scale by softplus of a learned value plus a small positive floor. Draw weights using the reparameterization trick.
- Minimize mean masked categorical negative log likelihood over miss rows plus KL(q weights || prior) divided by the total number of training miss rows. Estimate the likelihood with one weight draw per minibatch initially. This is a mean-field variational approximation. Branches share games, so assess calibration empirically.
- Start with Adam, learning rate 0.001, batches of 1,024 rows and up to 30 epochs. Evaluate validation loss and full games after each epoch. Save the winning checkpoint by the validation rule in Step 5. Inspect gradients, finite losses and class masks on a tiny batch first.
- At inference compare posterior-mean weights with 8 and 32 sampled networks. For each draw share weights across all competing guesses and chunks. Average probabilities after softmax. Fix evaluation draws for reproducibility and count any stored samples. The mean-weight export is a compressed approximation.
- Fit the same network with point estimates as a control on identical data. Compare calibration, wins, cost, memory and latency. If Bayesian averaging adds no measurable benefit, document that finding. Sweep hidden widths 4, 8, 16 and 32 before trying deeper models.

**Done when** a saved checkpoint reloads on CPU, predicts normalized probabilities, respects impossible classes and can finish a validation panel without the trainer.

## 8. Run the project on paid Google Colab

The first implementation uses the [Jupytext script](notebooks/01_bayesian_policy.py) and a NumPy scorer in `src/wordle_bench/scorer.py`. It uses deterministic epoch-specific random streams and resumes at epoch boundaries. The newest valid epoch file is selected by checksum. Each checkpoint includes the best weights so far. A vectorized feedback calculation replaces the optional full table for validation. Loss penalty is zero for this pilot. Wider sweeps, device benchmarking and final evaluation are still pending.

Use one notebook with the following cell order. Develop and test modules in the repository first. Push the implementation branch before cloning it in Colab. Keep all secrets, checkpoints and private Drive paths out of committed notebook outputs.

| Session | Runtime | Work | Persist before disconnecting |
|---|---|---|---|
| A | Local CPU or Colab CPU | Tests, manifests, 1,000-game pilot and first shards | Corpus hashes, manifests, pilot trace, shards |
| B | Colab CPU, then GPU | Benchmark the same training workload and fit the 16-unit network and control | Environment, timings, best and latest checkpoints |
| C | Colab CPU or GPU according to profiling | One policy improvement round, width sweep, repeat finalists with three seeds | Validation summaries, selected configuration |
| D | Same named CPU host for all finalists | Sealed replay, resource measurements and error analysis | Final report, compact export and reproducibility record |

### Notebook cells

1. **Select the runtime.** In Colab use Runtime → Change runtime type. Select CPU for preparation and an available GPU for the training comparison. Paid availability and session duration vary. Save artifacts before switching runtimes. Expect to rerun setup on a fresh VM.
2. **Restore the code.** Clone to the VM’s local disk, then check out the exact implementation commit recorded for this run. The documentation snapshot linked above predates the proposed modules. Use this pattern on a fresh runtime after the package exists.

```python
from pathlib import Path
import subprocess, sys, torch

repo = Path("/content/objectively_smartest_wordle")
sha = input("Paste the pushed 40-character implementation commit SHA: ").strip()
assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)
if not repo.exists():
    subprocess.run(["git", "clone", "https://github.com/sdbhide/objectively_smartest_wordle.git", str(repo)], check=True)
subprocess.run(["git", "checkout", "--detach", sha], cwd=repo, check=True)
assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() == sha
subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(repo)], check=True)
print(sys.version, torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

3. **Set up persistence.** Mount Drive only in a trusted notebook. Create one folder per run, for example `MyDrive/wordle_runs/<run_id>/`. Store the commit, environment, config, seeds and manifest hashes there. Copy archives into `/content` and unpack locally. Avoid a Drive read for every example.
4. **Verify and stage.** Run tests and corpus checks, restore matching shards or generate them on CPU. For training only, an optional one-byte feedback table uses 30,030,180 bytes. Validate it against the reference scorer. Keep it out of the compact CPU export unless explicitly counted. Never use a secret index to build policy features.
5. **Measure before scaling.** Warm up both devices and time the same rows, batch sizes and weight draws. Synchronize CUDA before and after GPU timing. Record training rows/second, end-to-end games/second, peak GPU memory and elapsed time. A tiny network may be CPU-faster. If simulation dominates, batch feedback and feature operations across games or precompute training shards. Keep the GPU only if it saves wall time or enables a useful larger experiment.
6. **Train and checkpoint.** Save a local checkpoint at every epoch and after each rollout shard. Copy completed files to Drive under a versioned name, check size and hash, then update a small latest-run manifest. Retain the previous good copy and the best validation checkpoint separately. Include posterior parameters, optimizer, epoch, RNG states, sampler position, feature scaling, masks/configuration, policy version and data hashes.
7. **Prove recovery.** Start a fresh runtime, repeat setup, restore the last verified checkpoint and replay a fixed validation batch. Verify the next shard ID and compare predictions within floating-point tolerance. Run one resumed epoch before launching the large sweep. Disconnect the GPU when finished.
8. **Export for CPU.** Save only the data needed to play. Load it in a fresh CPU process without training caches. Compare a fixed replay against the notebook, record any action differences and rerun the benchmark on the actual export.

## 9. Decide what to keep

Use paired validation games to choose width, loss penalty, probe budget and posterior approximation. Freeze the winner and its controls before opening the final panels. Use the same deployment hardware, batch size one game, thread count and timing protocol for each solver.

| Question | Evidence to collect |
|---|---|
| Does it solve reliably? | Six-turn win rate, 95% interval, full turn histogram, average guesses on wins, mean cost with losses scored as seven, invalid and repeated guesses |
| Does it know when to probe? | Probe rates by turns left and survivor count, endgame fixtures, and paired games with probes enabled versus candidate-only play |
| Is Bayesian learning useful? | Compare point estimates, posterior-mean export and sampled prediction on identical games. Report held-out loss-probability calibration and Brier score under the specified continuation policy |
| Does it generalize? | Full uniform benchmark, each holdout panel, difficult repeated-letter families, fixed, restricted and weighted opening distributions |
| How small is the whole system? | Code, scalers, weights, dictionaries, tables and stored samples in bytes. Peak working memory and process RSS separately. Cold start, median and p95 turn latency, mean game latency and training costs |

Bootstrap paired game differences using the same sampled indices for each policy. For claims about unfamiliar openers, also resample opener groups. Report variability across training seeds separately. State whether 99% was reached as a point estimate and whether the lower confidence bound clears it. Keep 99.9% as a stretch goal.

Plot deployment bytes against win rate and mean cost, and report latency alongside each point. Mark the smallest tested export satisfying the win target within each reported latency budget. If none qualify, report the gap and inspect losses before enlarging the network. Compare 32, 64, 128 and 256 KiB footprint tiers where feasible.

**Phase 1 ends** with a CPU-replayable export, fixed benchmark manifests, one Bayesian-versus-point-estimate comparison, probe diagnostics and a resource report. Report any missed targets. Reserve the PRD’s 0.15 and 0.05 excess-guess targets for a later phase with a verified exact reference under identical openings, priors, budget and loss objective. Until then, use paired performance differences.

## 10. First implementation checklist

- [x] Verify the two existing raw lists and write the corpus manifest.
- [x] Freeze identity splits and implement the 1,000-game CPU replay with duplicate-letter tests.
- [x] Inspect one branching game by hand, including a probe and an immediate win.
- [x] Generate a small training shard and fit the 16-unit Bayesian scorer and point-estimate control.
- [ ] Resume a Colab run on a new VM and verify CPU export parity.
- [ ] Run one improvement round and the validation sweep, then evaluate the locked finalists.
- [ ] Update the README and roadmap with the actual run commands, measured results and any change in research direction.

### Technical references

- [Blundell et al., Weight Uncertainty in Neural Networks, ICML 2015](https://proceedings.mlr.press/v37/blundell15.html) — variational learning of weight distributions.
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — runtime availability, GPU selection, session limits and Drive I/O.
- [PyTorch saving and loading guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) — model state, recovery checkpoints and cross-device loading.

