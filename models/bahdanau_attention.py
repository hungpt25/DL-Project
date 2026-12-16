import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    def __init__(self, dec_dim, enc_dim, attn_dim):
        """
        dec_dim : hidden size của decoder
        enc_dim : size output encoder (BiGRU thì = 2 * hidden)
        attn_dim: size không gian tính điểm
        """
        super().__init__()
        self.W = nn.Linear(dec_dim, attn_dim, bias=False)
        self.U = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, enc_outputs):
        """U h_i không đổi theo t: tính một lần trước vòng lặp decoder.

        [B, S, enc_dim] -> [B, S, attn_dim]
        """
        return self.U(enc_outputs)

    def forward(self, query, enc_outputs, mask=None, keys=None):
        """Tính attention cho MỘT bước decode.

        query      : [B, dec_dim], là s_{t-1}
        enc_outputs: [B, S, enc_dim]
        mask       : [B, S] hoặc [B, 1, 1, S] (từ create_padding_mask)
        keys       : kết quả project_keys(enc_outputs), có thể bỏ trống

        return: context [B, enc_dim], weights [B, S]
        """
        if keys is None:
            keys = self.project_keys(enc_outputs)

        # [B, 1, attn_dim] + [B, S, attn_dim] -> [B, S]
        energy = torch.tanh(self.W(query).unsqueeze(1) + keys)
        scores = self.v(energy).squeeze(-1)

        if mask is not None:
            mask = mask.reshape(scores.shape)
            scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, weights