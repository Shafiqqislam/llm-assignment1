"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""
from contextlib import nullcontext
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT
from train import make_targets, train_step


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return GPT(Config(vocab_size=32, context=8, layers=2, heads=2, width=16))


def test_future_tokens_do_not_change_earlier_logits():
    """Causal mask: changing the last token must not change earlier outputs."""
    model = tiny_model().eval()
    ids = torch.randint(32, (1, 8))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 32
    with torch.no_grad():
        before = model(ids)[0]
        after = model(changed)[0]
    assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)
    assert not torch.allclose(before[:, -1], after[:, -1])


def test_loss_ignores_masked_targets_and_matches_manual_cross_entropy():
    """Loss: -100 targets are skipped, and the targets are not shifted again."""
    model = tiny_model().eval()
    ids = torch.randint(32, (2, 8))
    targets = torch.randint(32, (2, 8))
    targets[:, :5] = -100
    with torch.no_grad():
        logits, loss = model(ids, targets)
    expected = F.cross_entropy(logits[:, 5:].reshape(-1, 32), targets[:, 5:].reshape(-1))
    assert torch.allclose(loss, expected, atol=1e-6)


def test_train_step_changes_weights_and_lowers_loss_on_fixed_batch():
    """Update: weights move, and 30 updates on one batch reduce the loss."""
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    x, y = make_targets(torch.randint(32, (2, 9)))
    start = [p.detach().clone() for p in model.parameters()]
    first, _ = train_step(model, optimizer, x, y, nullcontext())
    assert any(not torch.equal(a, b) for a, b in zip(start, model.parameters()))
    for _ in range(29):
        last, _ = train_step(model, optimizer, x, y, nullcontext())
    assert last < first * 0.8