"""Transformer (Member 2).

Gồm: Positional Encoding, Feed Forward, Encoder, Decoder, Transformer.
Không dùng nn.Transformer / nn.TransformerEncoder.

Mask: True = bị che (cùng quy ước với models/attention.py).
"""
import torch.nn as nn


class Transformer(nn.Module):
    def forward(self, src, tgt_input):
        """src: [B, S], tgt_input: [B, T] -> logits: [B, T, tgt_vocab_size]."""
        raise NotImplementedError
