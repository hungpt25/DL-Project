import torch

def create_padding_mask(tokens, pad_idx=0):
    """
    tokens: [B, L]
    return: [B, 1, 1, L]
    True = masked position
    """
    mask = (tokens == pad_idx)
    return mask.unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len, device=None):
    """
    return: [1, 1, L, L]
    True = future position
    """
    mask = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
        diagonal=1
    )

    return mask.unsqueeze(0).unsqueeze(0)
