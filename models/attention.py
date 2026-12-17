import torch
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
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) phải chia hết cho n_heads ({n_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 1. Define Linear projections
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # 2. Scaled Dot-Product Attention
        self.attention = ScaledDotProductAttention(dropout)

        # 3. Final projection
        self.W_O = nn.Linear(d_model, d_model)
        
    def forward(self, Q, K, V, mask=None):
        B, Lq, _ = Q.shape
        _, Lk, _ = K.shape

        # 1. Linear projections
        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        # 2. Split heads
        Q = Q.reshape(B, Lq, self.n_heads, self.d_k)
        K = K.reshape(B, Lk, self.n_heads, self.d_k)
        V = V.reshape(B, Lk, self.n_heads, self.d_k)

        # 3. Transpose
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # 4. Scaled Dot-Product Attention
        output, attention_weights = self.attention(
            Q, K, V, mask
        )

        # 5. Concatenate heads
        output = output.transpose(1, 2).contiguous()
        output = output.reshape(B, Lq, self.d_model)

        # 6. Final projection
        output = self.W_O(output)

        return output, attention_weights
        
        
        
        
        
        
        