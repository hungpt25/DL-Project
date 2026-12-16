"""Test Transformer (Member 2)."""
from pathlib import Path

import pytest
import torch
import yaml

from data.dataset import BOS_IDX, EOS_IDX, PAD_IDX
from models.transformer import (
    Decoder,
    Encoder,
    MultiHeadAttention,
    PositionalEncoding,
    PositionwiseFeedForward,
    Transformer,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "transformer.yaml"


def test_positional_encoding_shape_and_bounds():
    for d_model in (16, 17):
        pe = PositionalEncoding(d_model=d_model, dropout=0.0, max_len=20)
        pe.eval()
        x = torch.zeros(2, 10, d_model)
        out = pe(x)
        assert out.shape == (2, 10, d_model)
        assert not pe.pe.requires_grad
        assert torch.allclose(out[0], out[1])

    with pytest.raises(ValueError):
        pe(torch.zeros(1, 21, 17))


def test_positionwise_feed_forward_shape():
    ffn = PositionwiseFeedForward(d_model=32, d_ff=64, dropout=0.0)
    x = torch.randn(3, 7, 32)
    out = ffn(x)
    assert out.shape == (3, 7, 32)


def test_multi_head_attention_shape_and_mask():
    with pytest.raises(ValueError):
        MultiHeadAttention(d_model=30, n_heads=8)

    mha = MultiHeadAttention(d_model=32, n_heads=4, dropout=0.0)
    mha.eval()
    q = torch.randn(2, 5, 32)
    k = torch.randn(2, 6, 32)
    v = torch.randn(2, 6, 32)
    mask = torch.zeros(2, 1, 1, 6, dtype=torch.bool)
    mask[:, :, :, -2:] = True  # True = bị che

    out, weights = mha(q, k, v, mask=mask)
    assert out.shape == (2, 5, 32)
    assert weights.shape == (2, 4, 5, 6)
    assert torch.allclose(weights[:, :, :, -2:], torch.zeros(2, 4, 5, 2))


def test_encoder_and_decoder_shapes():
    encoder = Encoder(vocab_size=40, d_model=32, n_layers=2, n_heads=4, d_ff=64)
    decoder = Decoder(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64)

    src = torch.randint(4, 40, (2, 8))
    tgt = torch.randint(4, 50, (2, 6))
    enc_out = encoder(src)
    dec_out = decoder(tgt, enc_out)

    assert enc_out.shape == (2, 8, 32)
    assert dec_out.shape == (2, 6, 32)


@pytest.mark.parametrize("norm_first", [False, True])
def test_transformer_forward_and_backward(norm_first):
    model = Transformer(
        src_vocab_size=50,
        tgt_vocab_size=60,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.1,
        max_len=32,
        norm_first=norm_first,
    )
    src = torch.tensor([[BOS_IDX, 5, 6, EOS_IDX, PAD_IDX], [BOS_IDX, 7, EOS_IDX, PAD_IDX, PAD_IDX]])
    tgt_input = torch.tensor([[BOS_IDX, 8, 9, EOS_IDX], [BOS_IDX, 10, EOS_IDX, PAD_IDX]])

    logits = model(src, tgt_input)
    assert logits.shape == (2, 4, 60)
    assert torch.isfinite(logits).all()

    loss = logits.sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_transformer_padding_mask_invariance():
    torch.manual_seed(0)
    model = Transformer(
        src_vocab_size=50,
        tgt_vocab_size=60,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model.eval()

    src_short = torch.tensor([[BOS_IDX, 5, 6, EOS_IDX]])
    src_padded = torch.tensor([[BOS_IDX, 5, 6, EOS_IDX, PAD_IDX, PAD_IDX]])
    tgt_input = torch.tensor([[BOS_IDX, 8, 9]])

    with torch.no_grad():
        logits_short = model(src_short, tgt_input)
        logits_padded = model(src_padded, tgt_input)

    assert torch.allclose(logits_short, logits_padded, atol=1e-5)


def test_transformer_causal_mask_no_future_leakage():
    torch.manual_seed(0)
    model = Transformer(
        src_vocab_size=50,
        tgt_vocab_size=60,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model.eval()

    src = torch.tensor([[BOS_IDX, 5, 6, 7, EOS_IDX]])
    tgt1 = torch.tensor([[BOS_IDX, 10, 11, 12]])
    tgt2 = torch.tensor([[BOS_IDX, 10, 40, PAD_IDX]])

    with torch.no_grad():
        logits1 = model(src, tgt1)
        logits2 = model(src, tgt2)

    assert torch.allclose(logits1[:, :2, :], logits2[:, :2, :], atol=1e-5)


def test_transformer_encode_decode_matches_forward():
    torch.manual_seed(0)
    model = Transformer(
        src_vocab_size=50,
        tgt_vocab_size=60,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model.eval()

    src = torch.tensor([[BOS_IDX, 5, 6, EOS_IDX, PAD_IDX]])
    tgt_input = torch.tensor([[BOS_IDX, 8, 9]])

    with torch.no_grad():
        src_mask = model.make_src_mask(src)
        enc_out = model.encode(src, src_mask=src_mask)
        logits_step = model.decode(tgt_input, enc_out, src_mask=src_mask)
        logits_full = model(src, tgt_input)

    assert torch.allclose(logits_step, logits_full, atol=1e-6)


def test_transformer_builds_from_yaml_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert {"data", "model", "training"}.issubset(cfg)
    assert 0 < cfg["training"]["warmup_steps"] <= 1500

    model = Transformer(
        src_vocab_size=50,
        tgt_vocab_size=60,
        pad_idx=PAD_IDX,
        **cfg["model"],
    )
    src = torch.tensor([[BOS_IDX, 5, 6, EOS_IDX]])
    tgt_input = torch.tensor([[BOS_IDX, 8, 9]])
    logits = model(src, tgt_input)
    assert logits.shape == (1, 3, 60)
