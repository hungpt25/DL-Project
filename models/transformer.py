"""Transformer (Member 2).

Gồm: Positional Encoding, Feed Forward, Encoder, Decoder, Transformer.
Không dùng nn.Transformer / nn.TransformerEncoder.

Mask: True = bị che (cùng quy ước với models/attention.py).
"""
import math

import torch
import torch.nn as nn

from data.dataset import PAD_IDX
from models.attention import ScaledDotProductAttention

try:
    from models.attention import MultiHeadAttention
except ImportError:

    class MultiHeadAttention(nn.Module):
        """Multi-Head Attention dùng ScaledDotProductAttention của Member 1."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) phải chia hết cho n_heads ({n_heads})"
                )
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_k = d_model // n_heads

            self.w_q = nn.Linear(d_model, d_model)
            self.w_k = nn.Linear(d_model, d_model)
            self.w_v = nn.Linear(d_model, d_model)
            self.w_o = nn.Linear(d_model, d_model)
            self.attention = ScaledDotProductAttention(dropout=dropout)

        def forward(
            self,
            Q: torch.Tensor,
            K: torch.Tensor,
            V: torch.Tensor,
            mask: torch.Tensor = None,
        ):
            """Q: [B, L_q, d_model], K/V: [B, L_k, d_model] -> (output, attn_weights)."""
            batch_size = Q.size(0)
            q = self.w_q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
            k = self.w_k(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
            v = self.w_v(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

            if mask is not None and mask.dim() == 3:
                mask = mask.unsqueeze(1)

            output, attn_weights = self.attention(q, k, v, mask=mask)
            output = (
                output.transpose(1, 2)
                .contiguous()
                .view(batch_size, -1, self.d_model)
            )
            return self.w_o(output), attn_weights


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding theo paper Attention Is All You Need."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, d_model] -> [B, L, d_model]."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Độ dài chuỗi ({seq_len}) vượt quá max_len ({self.pe.size(1)})"
            )
        return self.dropout(x + self.pe[:, :seq_len])


class PositionwiseFeedForward(nn.Module):
    """Position-wise Feed-Forward Network: Linear -> ReLU -> Dropout -> Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, d_model] -> [B, L, d_model]."""
        return self.net(x)


class ResidualConnection(nn.Module):
    """Residual connection kèm LayerNorm và Dropout (Post-LN hoặc Pre-LN)."""

    def __init__(
        self, d_model: int, dropout: float = 0.1, norm_first: bool = False
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """Một tầng Transformer Encoder: Self-Attention + Feed-Forward."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = False,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.sublayers = nn.ModuleList(
            [
                ResidualConnection(d_model, dropout=dropout, norm_first=norm_first)
                for _ in range(2)
            ]
        )

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        x = self.sublayers[0](
            x, lambda t: self.self_attn(t, t, t, mask=src_mask)[0]
        )
        return self.sublayers[1](x, self.ffn)


class Encoder(nn.Module):
    """Transformer Encoder gồm Token Embedding, Positional Encoding và N EncoderLayer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = PAD_IDX,
        norm_first: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(
            d_model, dropout=dropout, max_len=max_len
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model) if norm_first else None

    def forward(
        self, src: torch.Tensor, src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """src: [B, S] -> [B, S, d_model]."""
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, src_mask=src_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x


class DecoderLayer(nn.Module):
    """Một tầng Transformer Decoder: Masked Self-Attention, Cross-Attention, FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        norm_first: bool = False,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.sublayers = nn.ModuleList(
            [
                ResidualConnection(d_model, dropout=dropout, norm_first=norm_first)
                for _ in range(3)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        x = self.sublayers[0](
            x, lambda t: self.self_attn(t, t, t, mask=tgt_mask)[0]
        )
        x = self.sublayers[1](
            x, lambda t: self.cross_attn(t, enc_out, enc_out, mask=src_mask)[0]
        )
        return self.sublayers[2](x, self.ffn)


class Decoder(nn.Module):
    """Transformer Decoder gồm Token Embedding, Positional Encoding và N DecoderLayer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = PAD_IDX,
        norm_first: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(
            d_model, dropout=dropout, max_len=max_len
        )
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model) if norm_first else None

    def forward(
        self,
        tgt: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """tgt: [B, T], enc_out: [B, S, d_model] -> [B, T, d_model]."""
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, enc_out, src_mask=src_mask, tgt_mask=tgt_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x


class Transformer(nn.Module):
    """Mô hình Transformer hoàn chỉnh cho bài toán Seq2Seq (En-De)."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_layers: int = 3,
        n_heads: int = 8,
        d_ff: int = 512,
        dropout: float = 0.1,
        max_len: int = 512,
        pad_idx: int = PAD_IDX,
        norm_first: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) phải chia hết cho n_heads ({n_heads})"
            )
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
            pad_idx=pad_idx,
            norm_first=norm_first,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
            pad_idx=pad_idx,
            norm_first=norm_first,
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Khởi tạo trọng số giúp Transformer hội tụ ổn định."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.d_model**-0.5)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """[B, S] -> [B, 1, 1, S], True = bị che."""
        return (src == self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """[B, T] -> [B, 1, T, T], True = bị che (padding + causal)."""
        tgt_pad_mask = (tgt == self.pad_idx).unsqueeze(1).unsqueeze(2)
        seq_len = tgt.size(1)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=tgt.device),
            diagonal=1,
        )
        return tgt_pad_mask | causal_mask.unsqueeze(0).unsqueeze(1)

    def encode(
        self, src: torch.Tensor, src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Chạy Encoder (tiện dùng lại khi decode từng bước ở inference)."""
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        return self.encoder(src, src_mask=src_mask)

    def decode(
        self,
        tgt_input: torch.Tensor,
        enc_out: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Chạy Decoder + projection ra logits [B, T, tgt_vocab_size]."""
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt_input)
        dec_out = self.decoder(
            tgt_input, enc_out, src_mask=src_mask, tgt_mask=tgt_mask
        )
        return self.fc_out(dec_out)

    def forward(
        self, src: torch.Tensor, tgt_input: torch.Tensor
    ) -> torch.Tensor:
        """src: [B, S], tgt_input: [B, T] -> logits: [B, T, tgt_vocab_size]."""
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt_input)
        enc_out = self.encode(src, src_mask=src_mask)
        return self.decode(
            tgt_input, enc_out, src_mask=src_mask, tgt_mask=tgt_mask
        )
