"""Test Bahdanau Attention (Member 1)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from masking import create_padding_mask
from models.bahdanau_attention import BahdanauAttention

B, S, DEC, ENC, ATTN = 3, 6, 16, 32, 8


@pytest.fixture
def setup():
    torch.manual_seed(0)
    attn = BahdanauAttention(DEC, ENC, ATTN)
    query = torch.randn(B, DEC)
    enc = torch.randn(B, S, ENC)
    src = torch.tensor([[2, 5, 6, 7, 8, 3],
                        [2, 5, 6, 3, 0, 0],
                        [2, 5, 3, 0, 0, 0]])
    return attn, query, enc, src


def test_shapes_and_sum_to_one(setup):
    attn, query, enc, _ = setup
    context, weights = attn(query, enc)
    assert context.shape == (B, ENC)
    assert weights.shape == (B, S)
    assert torch.allclose(weights.sum(-1), torch.ones(B))


def test_padding_mask(setup):
    attn, query, enc, src = setup
    _, weights = attn(query, enc, create_padding_mask(src))   # [B,1,1,S]
    assert torch.all(weights[src == 0] == 0)
    assert torch.all(weights[src != 0] > 0)
    assert torch.allclose(weights.sum(-1), torch.ones(B))
    _, weights_2d = attn(query, enc, src == 0)                # [B,S]
    assert torch.equal(weights, weights_2d)


def test_padding_does_not_change_context(setup):
    """Câu có padding phải cho kết quả giống hệt câu đã cắt padding."""
    attn, query, enc, src = setup
    context, _ = attn(query, enc, src == 0)
    short, _ = attn(query[2:], enc[2:, :3])
    assert torch.allclose(context[2:], short, atol=1e-6)


def test_matches_formula(setup):
    attn, query, enc, _ = setup
    context, weights = attn(query, enc)
    e = torch.stack([
        torch.tanh(query @ attn.W.weight.T + enc[:, i] @ attn.U.weight.T)
        @ attn.v.weight[0]
        for i in range(S)
    ], dim=1)
    alpha = e.softmax(-1)
    assert torch.allclose(weights, alpha, atol=1e-6)
    assert torch.allclose(context, (alpha.unsqueeze(-1) * enc).sum(1), atol=1e-6)


def test_cached_keys(setup):
    attn, query, enc, _ = setup
    a, _ = attn(query, enc)
    b, _ = attn(query, enc, keys=attn.project_keys(enc))
    assert torch.equal(a, b)


def test_gradients(setup):
    attn, query, enc, src = setup
    context, _ = attn(query, enc, src == 0)
    context.sum().backward()
    for name, p in attn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name