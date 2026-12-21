"""Fit matched variational and point-estimate scorers, one epoch at a time."""
import argparse
import io
import json
import math
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corpus import corpus, digest, games, prepare
from .evaluator import Game
from .features import NAMES
from .rollouts import VERSION
from .scorer import FORMAT, SIZE, Scorer, choose, noise, shortlist, unpack

SEED = 31415
BATCH = 1024
LR = 0.001
DRAWS = 8


def read_rows(paths, expected):
    """Only model inputs, conditional targets and legal masks enter the trainer."""
    blocks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if tuple(data["features"]) != NAMES or str(data["policy"]) != VERSION:
                raise ValueError(f"Unexpected shard schema or continuation in {path}")
            rows = data["rows"]
            if digest(rows.tobytes()) != expected[path.name]:
                raise ValueError(f"Unexpected row contents in {path}")
            blocks.append(rows[rows["outcome"] != 0])
    rows = np.concatenate(blocks)
    x = rows["x"].copy()
    y = rows["outcome"].astype(np.int64) - 1
    mask = rows["mask"].copy()
    if (not len(x) or not np.isfinite(x).all() or np.any((y < 0) | (y > 4))
            or not mask[np.arange(len(y)), y].all()
            or not np.array_equal(mask[:, :4], x[:, :1] > np.arange(1, 5))
            or not mask[:, 4].all()):
        raise ValueError("Invalid features, mask or conditional class")
    return x, y, mask


def datasets():
    index = prepare()
    root = Path("artifacts/train")
    report = json.loads((root / "report.json").read_text())
    reference = json.loads(Path("reports/train.json").read_text())
    # Compression can vary across Colab and local machines. Verify both the
    # local archive checksums and the portable, uncompressed row fingerprints.
    if (report["index_sha256"] != index or report["panel"] != "train"
            or report["files"].keys() != reference["files"].keys()):
        raise ValueError("Training report differs from frozen round zero")
    paths = [root / name for name in sorted(report["files"])]
    for path in paths:
        if digest(path.read_bytes()) != report["files"][path.name]:
            raise ValueError(f"Corrupt training shard {path}")
    validation = Path("artifacts/validation.npz")
    expected = json.loads(Path("reports/row_hashes.json").read_text())
    hashes = dict(index=index, rows=expected)
    return read_rows(paths, expected), read_rows([validation], expected), hashes


class Network(nn.Module):
    def __init__(self, bayesian):
        super().__init__()
        self.mean = nn.Parameter(torch.empty(SIZE))
        self.register_buffer("prior", torch.ones(SIZE))
        with torch.no_grad():
            for w, prior in zip(unpack(self.mean), unpack(self.prior)):
                if w.ndim == 2:
                    nn.init.xavier_uniform_(w)
                    prior.fill_(w.shape[1] ** -0.5)
                else:
                    w.zero_()
        self.rho = nn.Parameter(torch.full((SIZE,), -4.0)) if bayesian else None

    def std(self):
        return F.softplus(self.rho) + 1e-6

    def kl(self):
        ratio = self.std() / self.prior
        return 0.5 * ((self.mean / self.prior).square() + ratio.square()
                      - 1 - 2 * ratio.log()).sum()

    def forward(self, x, mask, epsilon=None):
        weights = self.mean if epsilon is None else self.mean + self.std() * epsilon
        w1, b1, w2, b2 = unpack(weights)
        hidden = torch.tanh(F.linear(x, w1, b1))
        return F.linear(hidden, w2, b2).masked_fill(~mask, -torch.inf)


@torch.no_grad()
def predict(model, z, mask, draws):
    """Use identical fixed Gaussian draws for PyTorch and the NumPy export."""
    if not draws:
        return model(z, mask).softmax(-1)
    eps = torch.as_tensor(noise(SEED, draws), device=z.device)
    return torch.stack([model(z, mask, e).softmax(-1) for e in eps]).mean(0)


def train_epoch(model, optimizer, data, epoch):
    x, y, mask = data
    # Epoch-specific streams make the next shuffle and samples independent of
    # interruptions, device changes and the order in which controls are run.
    rng = torch.Generator().manual_seed(SEED + epoch)
    order = torch.randperm(len(x), generator=rng).to(x.device)
    batches = order.split(BATCH)
    samples = torch.randn(len(batches), SIZE, generator=rng).to(x.device)
    total = torch.zeros((), device=x.device)
    for idx, eps in zip(batches, samples):
        optimizer.zero_grad(set_to_none=True)
        bayes = model.rho is not None
        logits = model(x[idx], mask[idx], eps if bayes else None)
        loss = F.cross_entropy(logits, y[idx])
        if bayes:
            loss = loss + model.kl() / len(x)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
        optimizer.step()
        total += loss.detach() * len(idx)
    return total.item() / len(x)


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)
    if digest(path.read_bytes()) != digest(data):
        raise OSError(f"Copy verification failed for {path}")


def save_checkpoint(root, state):
    buf = io.BytesIO()
    torch.save(state, buf)
    contents = buf.getvalue()
    path = root / f"epoch-{state['epoch']:04}.pt"
    atomic(path, contents)
    atomic(path.with_suffix(".sha256"), digest(contents).encode())


def restore(root, signature):
    for path in sorted(root.glob("epoch-*.pt"), reverse=True):
        checksum = path.with_suffix(".sha256")
        contents = path.read_bytes()
        if not checksum.exists() or digest(contents) != checksum.read_text():
            print(f"Skipping incomplete checkpoint {path}")
            continue
        state = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Run settings or data changed. Choose another run folder.")
        return state
    if any(root.glob("epoch-*.pt")):
        raise ValueError("No verified checkpoint available")
    return None


def bundle(model, center, scale, draws):
    result = dict(format=FORMAT, features=NAMES, mean=model.mean.detach().cpu().numpy(),
                  center=center, scale=scale, seed=SEED, draws=draws)
    if draws:
        result["std"] = model.std().detach().cpu().numpy()
    return result


def validate_games(panel, inputs, scorer):
    def policy(state):
        return choose(state, inputs, scorer.predict)

    ends = [game.finish(game.start, policy) for game in panel]
    return (sum(s.won for s in ends) / len(ends),
            sum(len(s.history) if s.won else 7 for s in ends) / len(ends))


def rank(metrics):
    win = metrics["win_rate"]
    return (max(0, 0.99 - win), metrics["cost"], metrics["nll"])


def fit(kind, args, train, valid, hashes, panel, inputs):
    root = args.output / kind
    root.mkdir(parents=True, exist_ok=True)
    draws = DRAWS if kind == "bayes" else 0
    signature = dict(format=FORMAT, kind=kind, seed=SEED, batch=BATCH, lr=LR,
                     policy=VERSION, draws=draws, data=hashes, games=len(panel),
                     revision=args.revision, probes=64, penalty=0)
    state = restore(root, signature)
    torch.manual_seed(SEED)
    model = Network(bool(draws)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        center, scale = state["center"].numpy(), state["scale"].numpy()
        history, best = state["history"], state["best"]
    else:
        center = train[0].mean(0, dtype=np.float64).astype("f4")
        scale = train[0].std(0, dtype=np.float64).astype("f4")
        scale[scale < 1e-6] = 1
        history, best = [], None

    def tensors(rows):
        x, y, mask = rows
        return tuple(torch.as_tensor(a, device=args.device) for a in ((x-center)/scale, y, mask))

    data = tensors(train)
    z, target, mask = tensors(valid)
    if state:
        check = predict(model, z[:128], mask[:128], draws).cpu()
        torch.testing.assert_close(check, state["check"], atol=1e-5, rtol=1e-5)
        print(f"{kind} restored and verified epoch {state['epoch']}", flush=True)

    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.perf_counter()
        objective = train_epoch(model, optimizer, data, epoch)
        seconds = time.perf_counter() - start
        q = predict(model, z, mask, draws)
        nll = F.nll_loss(q.log(), target).item()
        if not math.isfinite(objective + nll):
            raise FloatingPointError("Non-finite training or validation loss")
        cpu = Scorer(bundle(model, center, scale, draws))
        win, cost = validate_games(panel, inputs, cpu)
        metrics = dict(epoch=epoch, objective=objective, nll=nll, win_rate=win, cost=cost,
                       fit_seconds=seconds, elapsed=time.perf_counter() - start)
        history.append(metrics)
        if best is None or rank(metrics) < rank(best["metrics"]):
            best = dict(metrics=metrics, weights={k: v.detach().cpu().clone()
                                                  for k, v in model.state_dict().items()})
        save_checkpoint(root, dict(signature=signature, epoch=epoch, model=model.state_dict(),
                                    optimizer=optimizer.state_dict(), history=history, best=best,
                                    center=torch.from_numpy(center), scale=torch.from_numpy(scale),
                                    check=q[:128].cpu()))
        print(kind, metrics, flush=True)

    model.load_state_dict(best["weights"])
    output = io.BytesIO()
    np.savez(output, **bundle(model, center, scale, draws))
    atomic(root / "model.npz", output.getvalue())
    reference = predict(model, z, mask, draws).cpu().numpy()
    buf = io.BytesIO()
    np.savez(buf, x=valid[0], q=reference)
    atomic(root / "reference.npz", buf.getvalue())
    report = dict(signature=signature, best=best["metrics"], history=history,
                  model_sha256=digest(output.getvalue()), device=args.device,
                  torch=str(torch.__version__), numpy=np.__version__)
    atomic(root / "report.json", json.dumps(report, indent=2).encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision", default="local")
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.games <= 1000:
        parser.error("Expected positive epochs and 1..1000 validation games")
    torch.set_num_threads(1)
    train, valid, hashes = datasets()
    answers, guesses = corpus()
    legal = frozenset(guesses)
    panel = [Game(o, a, answers, legal) for o, a in islice(games("validation"), args.games)]
    inputs = shortlist(guesses, SEED)
    for kind in ("bayes", "point"):
        fit(kind, args, train, valid, hashes, panel, inputs)


if __name__ == "__main__":
    main()
