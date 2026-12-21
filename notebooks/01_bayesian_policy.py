# %% [markdown]
# # Can Bayesian averaging help a small Wordle scorer?
#
# This notebook fits two models on the same completed branches. Both use
# **12 inputs → 16 tanh units → 5 logits**. We train on misses because the
# immediate win probability is already known from the remaining candidates.
#
# * **Bayes** learns 293 means and 293 Gaussian scales. We sample one network
#   per minibatch and add the analytic KL divergence divided by the number of
#   training misses. At inference we average probabilities from 8 fixed draws.
# * **Point** learns one value per parameter using the same initial means,
#   data order, masks, learning rate and batch size.
#
# ## 1. Choose a runtime
#
# **Start with CPU. If choosing between GPUs, use the T4.** This model and
# 118,832 training rows fit comfortably on a T4. Computing feedback and
# playing validation games run on CPU. An A100 is unlikely to help much
# unless you batch many experiments or train much larger models. Compare
# fit time with total epoch time below before spending more compute.
#
# Convert with `jupytext --to ipynb notebooks/01_bayesian_policy.py`.
# Run cells in order. In Colab, grant Drive access only in a trusted
# notebook. Locally, run from the repository root with the training and
# test extras installed. Keep the same RUN_ID to resume after a disconnect.

# %%
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

RUN_ID = "wordle-round0-v1"
REVISION = "6ca9c228907c05020790cc0937177001ee759b45"  # Pinned trainer
EPOCHS = 30                          # Total target, including restored epochs.
VALIDATION_GAMES = 1000              # Use a new RUN_ID if you change this.
DEVICE = "auto"                      # "auto", "cpu" or "cuda"

# %% [markdown]
# ## 2. Restore the exact code and connect persistent storage
#
# The first launch records the Git commit. Later launches use that commit
# even if the branch moves. A new run ID gives you an independent experiment.
# Keep all code and generated data local to the VM during computation.

# %%
try:
    from google.colab import drive
except ImportError:
    drive = None

if drive:
    drive.mount("/content/drive")
    run = Path("/content/drive/MyDrive/wordle_runs") / RUN_ID
    repo = Path("/content") / RUN_ID
else:
    repo = Path.cwd()
    run = repo / "checkpoints" / RUN_ID

run.mkdir(parents=True, exist_ok=True)
pin = run / "commit.txt"


def command(*args):
    subprocess.run(args, cwd=repo, check=True)


def python(*args):
    command(sys.executable, *args)


if drive:
    if not repo.exists():
        subprocess.run(["git", "clone", "https://github.com/sdbhide/objectively_smartest_wordle.git",
                        str(repo)], check=True)
    revision = pin.read_text().strip() if pin.exists() else REVISION
    command("git", "checkout", "--detach", revision)
    python("-m", "pip", "install", "-q", "-e", ".[train,test]")
    sys.path.insert(0, str(repo / "src"))

commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
if pin.exists() and pin.read_text().strip() != commit:
    raise RuntimeError("Restore the saved commit or choose a new RUN_ID.")
pin.write_text(commit)
print("Commit", commit)
print("Persistent output", run)

# %% [markdown]
# ## 3. Verify the environment and stage the examples
#
# The original CPU pilot stored checksums in Git. The shards themselves
# are generated on first use. We also need separate labels from the validation
# identities. Neither the headline panel nor any test panel is played here.
# On a fresh VM we copy cached files from Drive once before training.

# %%
import numpy as np
import torch

device = ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
env = dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
           cuda=torch.version.cuda, device=device,
           hardware=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
           commit=commit, epochs=EPOCHS, validation_games=VALIDATION_GAMES)
print(json.dumps(env, indent=2))
(run / f"environment-{device}.json").write_text(json.dumps(env, indent=2))
python("-m", "pytest", "-q")

# %%
local = repo / "artifacts"
cache = run / "data"
local.mkdir(exist_ok=True)
cache.mkdir(exist_ok=True)


def copy_checked(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".partial")
    shutil.copyfile(source, temp)
    if hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(temp.read_bytes()).digest():
        raise IOError(f"Incomplete copy of {source.name}")
    temp.replace(destination)


def stage(files, build):
    if not all((local / name).exists() for name in files):
        if all((cache / name).exists() for name in files):
            for name in files:
                copy_checked(cache / name, local / name)
        else:
            build()
    for name in files:
        if not (cache / name).exists():
            copy_checked(local / name, cache / name)


pilot = json.loads((repo / "reports/train.json").read_text())
training_files = [Path("train") / name for name in [*pilot["files"], "report.json"]]
stage(training_files, lambda: python("-c", "from wordle_bench.cli import main\nmain()", "generate"))
stage([Path("validation.npz")], lambda: python("scripts/validation_rows.py"))
python("scripts/audit.py")
print(f'{pilot["rows"] - pilot["immediate"]:,} training misses ready')

# %% [markdown]
# ## 4. Train one epoch and save a recovery point
#
# Each model gets a versioned checkpoint and checksum after every epoch.
# The checkpoint contains the optimizer, current and best weights, scaling,
# dataset fingerprints, validation predictions and training history. Shuffle
# and weight draws use a deterministic seed for each epoch. A disconnect
# during an epoch costs at most that epoch of work.
#
# **Optional Colab recovery drill** — after this cell finishes, disconnect
# and delete the runtime, reconnect and rerun from the top with the same
# RUN_ID. This cell will verify the saved predictions and skip finished work.

# %%
def train_until(epoch):
    python("-u", "-m", "wordle_bench.train", str(run),
           "--epochs", str(epoch), "--games", str(VALIDATION_GAMES),
           "--device", device, "--revision", commit)


train_until(1)

# %% [markdown]
# ## 5. Resume in a new Python process
#
# This cell starts a clean interpreter even within the same VM. It checks
# predictions on 128 validation rows before continuing. Watch the conditional
# negative log likelihood (NLL), complete-game win rate and cost. The policy
# considers every survivor and up to 64 unplayed probes. Losses cost seven.
# Selection favors reaching 99% wins, then lower cost, then lower NLL.
# Below 99%, the higher win rate wins. This is validation, not a final score.

# %%
train_until(EPOCHS)

# %% [markdown]
# ## 6. Verify the best exports without importing the trainer
#
# A separate NumPy process checks every validation miss against PyTorch
# with absolute and relative tolerances of 1e-5. It also checks normalization
# and zero probability for impossible classes, then replays the validation
# games and checks the win count and cost. The model can travel alone.
# The reference batch is only for verification.

# %%
python("scripts/check_export.py", str(run))
for name in ("bayes", "point"):
    folder = run / name
    report = json.loads((folder / "report.json").read_text())
    best = report["best"]
    print(f"{name} | epoch {best['epoch']} | win {best['win_rate']:.2%} | "
          f"cost {best['cost']:.3f} | NLL {best['nll']:.4f}")
    print("Reusable model", folder / "model.npz")
    print("Bytes", (folder / "model.npz").stat().st_size)
    print("SHA-256", report["model_sha256"])

# %% [markdown]
# ## 7. Reuse the scorer
#
# Load either `model.npz` with the repository package and NumPy. Pass raw
# features in the order in `wordle_bench.features.NAMES`. Each output row
# gives the probabilities of winning in 1, 2, 3 or 4 additional guesses, or
# losing, given a miss. For Bayes use `draws=0` for the mean approximation
# or `draws=32` for more posterior samples. For training recovery keep the
# whole run directory, including checkpoints and their SHA-256 files.

# %%
from wordle_bench.scorer import Scorer

scorer = Scorer.load(run / "bayes/model.npz")
with np.load(run / "bayes/reference.npz") as validation:
    example = validation["x"][:3]
print("Conditional probabilities")
print(scorer.predict(example).round(4))
