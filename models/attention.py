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
    
    
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 1. Define Linear projections
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        # 2. Scaled Dot-Product Attention
        self.attention = ScaledDotProductAttention(dropout)

        # 3. Final projection
        self.W_O = nn.Linear(d_model, d_model)
        
    def forward(self, X):
        B, L, _ = X.shape
        
        #Projection & Reshape & Transpose
        Q = self.W_Q(X).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_Q(X).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_Q(X).reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)
        
        #Scaled-dot Product 
        output, attention_weights = self.attention.forward(Q, K, V)
        
        #Concatenate
        output = output.transpose(1, 2).contiguous().reshape(B, L, self.d_model)
        
        #Final Linear transform
        output = self.W_O(output)
        
        return output, attention_weights
        
        
        
        
        
        
        