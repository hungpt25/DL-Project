"""Seq2Seq với Bahdanau Attention (Member 3)."""
import torch.nn as nn


class Seq2Seq(nn.Module):
    def forward(self, src, tgt_input):
        """src: [B, S], tgt_input: [B, T] -> logits: [B, T, tgt_vocab_size]."""
        raise NotImplementedError
