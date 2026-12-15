"""Vòng lặp huấn luyện dùng chung cho cả hai model (Member 4)."""

import argparse
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from data.dataset import PAD_IDX, get_dataloaders
from training.utils import (get_device, load_checkpoint, save_checkpoint,
                            save_history, set_seed)

ROOT = Path(__file__).resolve().parents[1]

"""Model giả chạy thử khi chưa có model thật"""

class DummyModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d=64, **kw):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, d)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d)
        self.out = nn.Linear(d, tgt_vocab_size)

    def forward(self, src, tgt_in):
        ctx = self.src_embedding(src).mean(1, keepdim=True)
        return self.out(self.tgt_embedding(tgt_in) + ctx)


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0,
              scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, tgt in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            tgt_in = tgt[:,:-1]
            tgt_out = tgt[:,1:]
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            n =(tgt_out != PAD_IDX).sum().item()
            total_tokens += n
            total_loss += loss.item() * n
    return total_loss / total_tokens

def build_model(name, cfg, src_vocab_size, tgt_vocab_size):
    """Tạo model theo tên. Hyperparameter lấy từ cfg["model"] trong file YAML."""
    model_cfg = cfg.get("model", {})
    if name == "dummy":
        return DummyModel(src_vocab_size, tgt_vocab_size)
    if name == "transformer":
        from models.transformer import Transformer
        return Transformer(src_vocab_size, tgt_vocab_size, pad_idx=PAD_IDX, **model_cfg)
    if name == "seq2seq":
        from models.seq2seq import Seq2Seq
        return Seq2Seq(src_vocab_size, tgt_vocab_size, pad_idx=PAD_IDX, **model_cfg)
    raise ValueError(f"Model không hợp lệ: {name}")


def make_scheduler(optimizer, warmup_steps, step_offset=0):
    """Warmup tuyến tính rồi giảm theo 1/sqrt(step); đỉnh đúng bằng lr trong config.

    step_offset để khi resume, lịch lr tiếp tục đúng chỗ thay vì warmup lại.
    """
    if warmup_steps <= 0:
        return None

    def factor(step):
        step = step + step_offset + 1
        return min(step / warmup_steps, (warmup_steps / step) ** 0.5)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["dummy", "transformer", "seq2seq"])
    p.add_argument("--config", default=None, help="mặc định: configs/<model>.yaml")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--output-dir", default=None, help="nơi lưu checkpoint (mặc định: checkpoints/<model>)")
    p.add_argument("--results-dir", default=str(ROOT / "results" / "metrics"))
    p.add_argument("--resume", action="store_true", help="tiếp tục từ last.pt trong output-dir")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Cấu hình: file YAML, tham số dòng lệnh ghi đè
    config_path = Path(args.config) if args.config else ROOT / "configs" / f"{args.model}.yaml"
    cfg = (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}) if config_path.exists() else {}
    data_cfg = {"src_lang": "en", "tgt_lang": "de", "min_freq": 2, "batch_size": 64,
                **cfg.get("data", {})}
    train_cfg = {"epochs": 10, "lr": 3e-4, "betas": [0.9, 0.999], "eps": 1e-8,
                 "weight_decay": 0.0, "clip_grad": 1.0, "label_smoothing": 0.0,
                 "warmup_steps": 0, "seed": 42, **cfg.get("training", {})}
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size

    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "checkpoints" / args.model
    last_path, best_path = output_dir / "last.pt", output_dir / "best.pt"
    history_path = Path(args.results_dir) / f"{args.model}_history.json"

    # 2. Dữ liệu, thiết bị, model
    set_seed(train_cfg["seed"])
    device = get_device()
    train_loader, valid_loader, _, src_vocab, tgt_vocab = get_dataloaders(
        data_cfg["batch_size"], data_cfg["src_lang"], data_cfg["tgt_lang"],
        data_cfg["min_freq"], train_cfg["seed"])
    model = build_model(args.model, cfg, len(src_vocab), len(tgt_vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={n_params:,} device={device} "
          f"vocab={len(src_vocab)}/{len(tgt_vocab)}")

    # 3. Loss, optimizer. Val loss không dùng label smoothing để so sánh được giữa các model.
    train_criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX,
                                          label_smoothing=train_cfg["label_smoothing"])
    eval_criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"],
                                 betas=tuple(train_cfg["betas"]), eps=train_cfg["eps"],
                                 weight_decay=train_cfg["weight_decay"])

    # 4. Resume
    start_epoch, best_val_loss, history = 1, float("inf"), []
    if args.resume:
        ckpt = load_checkpoint(last_path, model, optimizer, device)
        start_epoch = ckpt["epoch"] + 1
        best_val_loss, history = ckpt["best_val_loss"], ckpt["history"]
        for group in optimizer.param_groups:      # LambdaLR cần initial_lr
            group["lr"] = train_cfg["lr"]
        print(f"Resume từ epoch {ckpt['epoch']}, best_val_loss={best_val_loss:.4f}")
    scheduler = make_scheduler(optimizer, train_cfg["warmup_steps"],
                               step_offset=(start_epoch - 1) * len(train_loader))

    # 5. Vòng lặp huấn luyện
    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, train_criterion, device,
                               optimizer, train_cfg["clip_grad"], scheduler)
        val_loss = run_epoch(model, valid_loader, eval_criterion, device)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  "val_ppl": float(torch.exp(torch.tensor(val_loss))),
                  "lr": optimizer.param_groups[0]["lr"], "time": time.time() - t0}
        history.append(record)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            save_checkpoint(best_path, model, optimizer, epoch, best_val_loss, history)
        save_checkpoint(last_path, model, optimizer, epoch, best_val_loss, history)
        save_history(history, history_path)
        print(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"ppl {record['val_ppl']:.2f} | lr {record['lr']:.2e} | "
              f"{record['time']:.1f}s{' *' if improved else ''}")

    print(f"Xong. best_val_loss={best_val_loss:.4f}, checkpoint: {best_path}")


if __name__ == "__main__":
    main()