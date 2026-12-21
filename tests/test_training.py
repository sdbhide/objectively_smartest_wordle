import numpy as np
import pytest

from wordle_bench.batch_features import batch_features, feedback_matrix, letters
from wordle_bench.belief import State
from wordle_bench.corpus import corpus
from wordle_bench.features import features
from wordle_bench.feedback import score


def test_batch_features():
    answers, guesses = corpus()
    state = State(answers[::17])
    words = ["alley", "eerie", "sassy", *guesses[::45]]
    expected = [features(state, w) for w in words]
    np.testing.assert_allclose(batch_features(state, words), expected, atol=1e-6)
    a = letters(state.candidates)
    counts = (np.arange(26)[:, None, None] == a).sum(axis=2, dtype=np.int8)
    matrix = feedback_matrix(letters(words), a, counts)
    np.testing.assert_array_equal(matrix, [[score(g, w) for w in state.candidates] for g in words])


@pytest.mark.parametrize("draws", [0, 8])
def test_training_restore_and_export(tmp_path, draws):
    torch = pytest.importorskip("torch")
    from wordle_bench.scorer import Scorer
    from wordle_bench.train import Network, bundle, predict, restore, save_checkpoint, train_epoch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Network(bool(draws))
    assert sum(p.numel() for p in model.parameters()) == (586 if draws else 293)
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.randn(1050, 12)
    x[:, 0] = torch.arange(len(x)) % 5 + 1
    mask = x[:, :1] > torch.tensor([1, 2, 3, 4, 0])
    data = x, torch.full((len(x),), 4), mask
    train_epoch(model, optimizer, data, 1)
    save_checkpoint(tmp_path, dict(epoch=1, model=model.state_dict(),
                                   optimizer=optimizer.state_dict(), signature={}))
    train_epoch(model, optimizer, data, 2)
    # An interrupted copy must fall back to the previous verified epoch.
    (tmp_path / "epoch-0002.pt").write_bytes(b"incomplete")
    state = restore(tmp_path, {})
    restored = Network(bool(draws))
    restored.load_state_dict(state["model"])
    opt = torch.optim.Adam(restored.parameters())
    opt.load_state_dict(state["optimizer"])
    train_epoch(restored, opt, data, 2)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    with pytest.raises(ValueError):
        restore(tmp_path, {"seed": 1})

    path = tmp_path / "model.npz"
    np.savez(path, **bundle(model, np.zeros(12, "f4"), np.ones(12, "f4"), draws))
    scorer = Scorer.load(path)
    p = np.concatenate([scorer.predict(part) for part in np.array_split(x.numpy(), 5)])
    np.testing.assert_allclose(p, predict(model, x, mask, draws).numpy(), atol=1e-6)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    assert np.all(p[~mask.numpy()] == 0)
    if draws:
        assert model.rho.grad.abs().sum() > 0
        assert model.kl() > 0
