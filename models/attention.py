import torch
import numpy as np
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        # 1. Calculate QK^T
        score = torch.matmul(Q, K.transpose(-2, -1))
        # 2. Scale scores
        scaled_score = score / math.sqrt(K.size(-1))
        # 3. Apply mask
        if mask is not None:
            scaled_score = scaled_score.masked_fill(mask, float('-inf'))
        # 4. Softmax
        attention_weights = torch.softmax(scaled_score, dim=-1)
        # 5. Apply dropout to weights
        dropped_weights = self.dropout(attention_weights)
        # 6. Multiply by V
        output = dropped_weights @ V

        return output, attention_weights