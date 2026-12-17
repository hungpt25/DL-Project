"""Test Seq2Seq + Bahdanau Attention."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn

from data.dataset import BOS_IDX, EOS_IDX, PAD_IDX
from models.seq2seq import Seq2Seq
from training.evaluate import greedy_decode

V_SRC, V_TGT = 30, 40
SRC = torch.tensor([[2, 5, 6, 7, 8, 3],
                    [2, 9, 10, 3, 0, 0],
                    [2, 11, 12, 13, 3, 0]])
TGT = torch.tensor([[2, 20, 21, 22, 23, 3],
                    [2, 24, 25, 3, 0, 0],
                    [2, 26, 27, 28, 3, 0]])


def make_model():
    torch.manual_seed(0)
    return Seq2Seq(V_SRC, V_TGT, emb_dim=32, hid_dim=64, attn_dim=32, dropout=0.0)


def test_shapes_and_attention():
    model = make_model()
    logits = model(SRC, TGT[:, :-1])
    assert logits.shape == (3, 5, V_TGT)
    alpha = model.last_attention
    assert alpha.shape == (3, 5, 6)
    assert torch.allclose(alpha.sum(-1), torch.ones(3, 5))
    pad = (SRC == PAD_IDX).unsqueeze(1).expand_as(alpha)
    assert torch.all(alpha[pad] == 0)


def test_source_padding_does_not_change_output():
    model = make_model().eval()
    batched = model(SRC, TGT[:, :-1])
    alone = model(SRC[1:2, :4], TGT[1:2, :-1])
    assert torch.allclose(batched[1], alone[0], atol=1e-5)


def test_no_future_leak():
    model = make_model().eval()
    changed = TGT[:, :-1].clone()
    changed[:, 3:] = 7
    assert torch.allclose(model(SRC, TGT[:, :-1])[:, :3], model(SRC, changed)[:, :3])


def test_all_parameters_get_gradients():
    model = make_model()
    model(SRC, TGT[:, :-1]).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_overfit_and_greedy_decode():
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    for _ in range(150):
        optimizer.zero_grad()
        loss = criterion(model(SRC, TGT[:, :-1]).flatten(0, 1), TGT[:, 1:].flatten())
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05

    out = model.greedy_decode(SRC, max_len=10)
    for ids, ref in zip(out, TGT.tolist()):
        expected = ref[1:ref.index(EOS_IDX) + 1]
        assert ids[:len(expected)] == expected
    assert BOS_IDX not in out[0]
    # cùng kết quả với hàm mà evaluate.py dùng
    assert greedy_decode(model, SRC, 10, torch.device("cpu")) == out