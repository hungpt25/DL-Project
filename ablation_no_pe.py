"""Ablation: Transformer không có Positional Encoding.

    python ablation_no_pe.py train --model transformer \
        --output-dir checkpoints/no_pe --results-dir results/metrics/no_pe
    python ablation_no_pe.py evaluate --model transformer \
        --checkpoint checkpoints/no_pe/best.pt --results-dir results/metrics/no_pe
"""
import sys

import models.transformer as tf

tf.PositionalEncoding.forward = lambda self, x: self.dropout(x)   # bỏ phần cộng PE

mode = sys.argv.pop(1)          # 'train' hoặc 'evaluate'
if mode == "train":
    from training.train import main
else:
    from training.evaluate import main
main()