import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from data.dataset import BOS_IDX, EOS_IDX, load_split
from data.preprocessing import Vocabulary, tokenize
from training.train import build_model
from training.utils import get_device, load_checkpoint

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def get_attention(model, src, tgt_in):
    """Attention giữa target và source của câu đầu tiên: [T, S]."""
    model.eval()
    if hasattr(model, "decoder") and hasattr(model.decoder, "layers"):
        # Transformer: cross-attention của layer cuối, trung bình các head
        saved = []
        hook = model.decoder.layers[-1].cross_attn.register_forward_hook(
            lambda module, inputs, output: saved.append(output[1]))
        try:
            model(src, tgt_in)
        finally:
            hook.remove()
        return saved[0][0].mean(0).cpu()
    model(src, tgt_in)
    return model.last_attention[0].cpu()


@torch.no_grad()
def greedy(model, src, max_len=50):
    model.eval()
    ys = torch.tensor([[BOS_IDX]], device=src.device)
    for _ in range(max_len):
        next_tok = model(src, ys)[:, -1].argmax(-1, keepdim=True)
        ys = torch.cat([ys, next_tok], dim=1)
        if next_tok.item() == EOS_IDX:
            break
    return ys


def plot(weights, src_tokens, tgt_tokens, path, title=""):
    """weights: [T, S]; hàng = từ sinh ra, cột = từ nguồn."""
    fig, ax = plt.subplots(figsize=(0.5 * len(src_tokens) + 2,
                                    0.4 * len(tgt_tokens) + 2))
    im = ax.imshow(weights, cmap="viridis", vmin=0, aspect="auto")
    ax.set_xticks(range(len(src_tokens)), src_tokens, rotation=60, ha="right")
    ax.set_yticks(range(len(tgt_tokens)), tgt_tokens)
    ax.set_xlabel("Source (en)")
    ax.set_ylabel("Output (de)")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["transformer", "seq2seq"])
    p.add_argument("--index", type=int, default=0, help="số thứ tự câu test")
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()

    cfg_path = ROOT / "configs" / f"{args.model}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    src_vocab = Vocabulary.load(ROOT / "data" / "vocab_en.json")
    tgt_vocab = Vocabulary.load(ROOT / "data" / "vocab_de.json")
    device = get_device()
    model = build_model(args.model, cfg, len(src_vocab), len(tgt_vocab)).to(device)
    ckpt = args.checkpoint or ROOT / "checkpoints" / args.model / "best.pt"
    load_checkpoint(ckpt, model, None, device)

    sentence = load_split("test")[args.index][0]
    src_ids = src_vocab.encode(tokenize(sentence))
    src = torch.tensor([src_ids], device=device)
    ys = greedy(model, src)
    # Hàng t là attention lúc dự đoán token t+1
    weights = get_attention(model, src, ys[:, :-1])
    out = ROOT / "results" / "figures" / f"attention_{args.model}_{args.index}.png"
    plot(weights.numpy(),
         [src_vocab.itos[i] for i in src_ids],
         [tgt_vocab.itos[i] for i in ys[0, 1:].tolist()],
         out, f"{args.model}: câu test {args.index}")
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()