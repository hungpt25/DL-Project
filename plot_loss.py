"""Vẽ training/validation loss của 3 lần train từ results/metrics.

    python plot_loss.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = {"Transformer": "transformer/transformer",
        "Seq2Seq + Bahdanau": "seq2seq/seq2seq",
        "Transformer without PE": "no_pe/transformer"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for label, run in RUNS.items():
    path = ROOT / "results" / "metrics" / f"{run}_history.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs, [r["train_loss"] for r in history], label=label)
    axes[1].plot(epochs, [r["val_loss"] for r in history], label=label)
for ax, title in zip(axes, ["Training loss (label smoothing 0.1)", "Validation loss"]):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.legend()
fig.tight_layout()
out = ROOT / "results" / "figures" / "loss_curves.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200)
print(f"Đã lưu {out}")