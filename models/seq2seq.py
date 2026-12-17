"""Seq2Seq với Bahdanau Attention.

Encoder: BiGRU. Decoder: GRU một chiều + additive attention.
Giao diện giống Transformer: model(src, tgt_input) -> logits [B, T, V].
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data.dataset import BOS_IDX, EOS_IDX, PAD_IDX
from models.bahdanau_attention import BahdanauAttention


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout=0.3, pad_idx=PAD_IDX):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hid_dim, hid_dim)   # tạo s_0 cho decoder
        self.pad_idx = pad_idx

    def forward(self, src):
        """src: [B, S] -> outputs [B, S, 2*hid], s0 [B, hid]."""
        lengths = (src != self.pad_idx).sum(1).cpu()
        emb = self.dropout(self.embedding(src))
        # pack để GRU không đọc token PAD (nhất là chiều backward)
        packed = pack_padded_sequence(emb, lengths, batch_first=True,
                                      enforce_sorted=False)
        outputs, hidden = self.gru(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True,
                                         total_length=src.size(1))
        # hidden[0]: forward cuối câu, hidden[1]: backward đầu câu
        s0 = torch.tanh(self.bridge(torch.cat([hidden[0], hidden[1]], dim=-1)))
        return outputs, s0


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, attn_dim, dropout=0.3,
                 pad_idx=PAD_IDX):
        super().__init__()
        enc_dim = 2 * hid_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hid_dim, enc_dim, attn_dim)
        self.cell = nn.GRUCell(emb_dim + enc_dim, hid_dim)
        self.out = nn.Linear(hid_dim + enc_dim + emb_dim, vocab_size)

    def step(self, emb, s, enc_out, mask, keys):
        """Một bước decode.

        emb: [B, emb_dim] của y_{t-1}, s: s_{t-1} [B, hid]
        return: đặc trưng để dự đoán y_t, s_t, alpha [B, S]
        """
        context, alpha = self.attention(s, enc_out, mask, keys)
        s = self.cell(torch.cat([emb, context], dim=-1), s)
        return torch.cat([s, context, emb], dim=-1), s, alpha

    def project(self, features):
        return self.out(self.dropout(features))


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, emb_dim=256, hid_dim=256,
                 attn_dim=256, dropout=0.3, pad_idx=PAD_IDX):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = Encoder(src_vocab_size, emb_dim, hid_dim, dropout, pad_idx)
        self.decoder = Decoder(tgt_vocab_size, emb_dim, hid_dim, attn_dim,
                               dropout, pad_idx)
        self.last_attention = None     # [B, T, S], dùng cho plot_attention.py

    def _encode(self, src):
        enc_out, s = self.encoder(src)
        keys = self.decoder.attention.project_keys(enc_out)
        return enc_out, s, src == self.pad_idx, keys

    def forward(self, src, tgt_input):
        """src: [B, S], tgt_input: [B, T] -> logits [B, T, tgt_vocab_size].

        Luôn dùng teacher forcing (decoder nhận từ đúng ở bước trước).
        """
        enc_out, s, mask, keys = self._encode(src)
        emb = self.decoder.dropout(self.decoder.embedding(tgt_input))
        features, weights = [], []
        for t in range(tgt_input.size(1)):
            feat, s, alpha = self.decoder.step(emb[:, t], s, enc_out, mask, keys)
            features.append(feat)
            weights.append(alpha)
        self.last_attention = torch.stack(weights, dim=1).detach()
        return self.decoder.project(torch.stack(features, dim=1))

    @torch.no_grad()
    def greedy_decode(self, src, max_len=50):
        """src: [B, S] -> list B danh sách id (không gồm <bos>).

        Nhanh hơn training.evaluate.greedy_decode vì không chạy lại từ đầu.
        """
        was_training = self.training
        self.eval()
        enc_out, s, mask, keys = self._encode(src)
        tok = src.new_full((src.size(0),), BOS_IDX)
        finished = torch.zeros_like(tok, dtype=torch.bool)
        result = []
        for _ in range(max_len):
            feat, s, _ = self.decoder.step(self.decoder.embedding(tok), s,
                                           enc_out, mask, keys)
            tok = self.decoder.project(feat).argmax(-1)
            tok = tok.masked_fill(finished, self.pad_idx)
            result.append(tok)
            finished |= tok == EOS_IDX
            if finished.all():
                break
        self.train(was_training)
        return torch.stack(result, dim=1).tolist()