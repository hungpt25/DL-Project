import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import masking
from models.attention import ScaledDotProductAttention, MultiHeadAttention

def test_scaled_dot_product_attention():
    B, H, Lq, Lk, d_k = 2, 8, 5, 5, 64

    Q = torch.randn(B, H, Lq, d_k)
    K = torch.randn(B, H, Lk, d_k)
    V = torch.randn(B, H, Lk, d_k)

    attention = ScaledDotProductAttention(dropout=0.1)

    output, weights = attention(Q, K, V)

    assert output.shape == (B, H, Lq, d_k)
    assert weights.shape == (B, H, Lq, Lk)

    print("Scaled Dot-Product Attention: PASS")
    
    mask = torch.zeros(B, 1, 1, Lk, dtype=torch.bool)
    mask[:, :, :, -1] = True

    output, weights = attention(Q, K, V, mask)

    assert torch.all(weights[:, :, :, -1] == 0)
    print("Mask test: PASS")
    
def test_multi_head_attention():
    B, H, d_model = 2, 8, 512
    
    mha = MultiHeadAttention(d_model, H)
    
    src = torch.randn(B, 6, d_model)
    tgt = torch.randn(B, 4, d_model)
    
    output, weights = mha(tgt, src, src)
    
    assert output.shape == (B, 4, d_model)
    assert weights.shape == (B, H, 4, 6)
    
    output, weights = mha(src, src, src)
    
    assert output.shape == (B, 6, d_model)
    assert weights.shape == (B, H, 6, 6)
    print("Self-Attention: PASS")
    
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1)),
        atol=1e-6
    )
    

    loss = output.sum()
    loss.backward()

    for name, param in mha.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        
    print("Multi-Head Attention: PASS")
    
    mask = masking.create_causal_mask(4)
    output, weights = mha(tgt, tgt, tgt, mask)
    
    assert torch.allclose(
        weights.masked_select(mask),
        torch.zeros_like(weights.masked_select(mask)),
        atol=1e-6
    )
    print("Mask: PASS")
    
    

test_scaled_dot_product_attention()        
test_multi_head_attention()