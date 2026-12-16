"""Đánh giá và tính BLEU (Member 4).

Chạy:
    python -m training.evaluate --model transformer
    python -m training.evaluate --model seq2seq --checkpoint path/to/best.pt
"""

import argparse
import json
import logging
import time
from pathlib import Path

import sacrebleu
import torch
import yaml
from torch import nn

from data.dataset import BOS_IDX, EOS_IDX, PAD_IDX, get_dataloaders, load_split
from data.preprocessing import tokenize
from training.train import ROOT, build_model, run_epoch
from training.utils import get_device, load_checkpoint, set_seed

logging.getLogger("sacrebleu").setLevel(logging.ERROR)   # câu đã tách dấu câu có chủ ý


@torch.no_grad()
def greedy_decode(model, src, max_len, device):
    """src: [B, S] -> list B danh sách id (không gồm <bos>)."""
    model.eval()
    src = src.to(device)
    ys = torch.full((src.size(0), 1), BOS_IDX, dtype=torch.long, device=device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=device)
    for _ in range(max_len):
        logits = model(src, ys)                                   # [B, t, V]
        next_tok = logits[:, -1].argmax(-1)                       # [B]
        next_tok = next_tok.masked_fill(finished, PAD_IDX)        # câu đã xong thì điền PAD
        ys = torch.cat([ys, next_tok[:, None]], dim=1)
        finished |= next_tok == EOS_IDX
        if finished.all():
            break
    return ys[:, 1:].tolist()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def translate(model, loader, tgt_vocab, max_len, device):
    """Dịch toàn bộ loader. Trả về (list câu dịch, thời gian giây)."""
    hyps = []
    sync(device)
    start = time.time()
    for src, _ in loader:
        for ids in greedy_decode(model, src, max_len, device):
            hyps.append(" ".join(tgt_vocab.decode(ids)))
    sync(device)
    return hyps, time.time() - start


def compute_bleu(hyps, refs):
    """hyps, refs: list câu đã tokenize và nối bằng dấu cách."""
    return sacrebleu.corpus_bleu(hyps, [refs], tokenize="none", force=True).score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["dummy", "transformer", "seq2seq"])
    p.add_argument("--config", default=None, help="mặc định: configs/<model>.yaml")
    p.add_argument("--checkpoint", default=None, help="mặc định: checkpoints/<model>/best.pt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=50, help="số token tối đa khi dịch")
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--results-dir", default=str(ROOT / "results" / "metrics"))
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Cấu hình phải giống lúc train để vocabulary và model khớp checkpoint
    config_path = Path(args.config) if args.config else ROOT / "configs" / f"{args.model}.yaml"
    cfg = (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}) if config_path.exists() else {}
    data_cfg = {"src_lang": "en", "tgt_lang": "de", "min_freq": 2, **cfg.get("data", {})}
    seed = cfg.get("training", {}).get("seed", 42)
    checkpoint = Path(args.checkpoint) if args.checkpoint else ROOT / "checkpoints" / args.model / "best.pt"

    set_seed(seed)
    device = get_device()
    _, valid_loader, test_loader, src_vocab, tgt_vocab = get_dataloaders(
        args.batch_size, data_cfg["src_lang"], data_cfg["tgt_lang"], data_cfg["min_freq"], seed)
    loader = test_loader if args.split == "test" else valid_loader

    # 2. Nạp model
    model = build_model(args.model, cfg, len(src_vocab), len(tgt_vocab)).to(device)
    ckpt = load_checkpoint(checkpoint, model, None, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} epoch={ckpt['epoch']} params={n_params:,} "
          f"device={device} split={args.split}")

    # 3. Loss và perplexity (teacher forcing, không label smoothing)
    loss = run_epoch(model, loader, nn.CrossEntropyLoss(ignore_index=PAD_IDX), device)

    # 4. Dịch
    # Chạy một batch khởi động trước để lần đo không tính thời gian khởi tạo GPU
    greedy_decode(model, next(iter(loader))[0], 5, device)
    hyps, infer_time = translate(model, loader, tgt_vocab, args.max_len, device)

    # 5. BLEU
    # Loader không xáo trộn nên hyps[i] khớp pairs[i]
    pairs = load_split(args.split, data_cfg["src_lang"], data_cfg["tgt_lang"])
    assert len(pairs) == len(hyps), f"{len(pairs)} câu gốc nhưng {len(hyps)} câu dịch"
    refs = [" ".join(tokenize(t)) for _, t in pairs]
    bleu = compute_bleu(hyps, refs)

    # 6. Lưu kết quả
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": args.model, "split": args.split, "checkpoint": str(checkpoint),
        "epoch": ckpt["epoch"], "params": n_params, "bleu": bleu,
        "loss": loss, "ppl": float(torch.exp(torch.tensor(loss))),
        "num_sentences": len(hyps), "infer_seconds": infer_time,
        "infer_ms_per_sentence": 1000 * infer_time / len(hyps),
    }
    (results_dir / f"{args.model}_{args.split}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    # Từng câu kèm điểm, để chọn ví dụ dịch tốt và chưa tốt cho báo cáo
    lines = []
    for (src, _), ref, hyp in zip(pairs, refs, hyps):
        score = sacrebleu.sentence_bleu(hyp, [ref], tokenize="none").score
        lines.append((score, f"SRC: {src}\nREF: {ref}\nHYP: {hyp}\nBLEU: {score:.1f}\n"))
    lines.sort(key=lambda x: -x[0])
    (results_dir / f"{args.model}_{args.split}_translations.txt").write_text(
        "\n".join(text for _, text in lines), encoding="utf-8")

    print(f"BLEU={bleu:.2f} | loss={loss:.4f} | ppl={metrics['ppl']:.2f} | "
          f"{infer_time:.1f}s ({metrics['infer_ms_per_sentence']:.1f} ms/câu)")
    print(f"Đã lưu vào {results_dir}")


if __name__ == "__main__":
    main()
