# DL-Project

Reproducing Transformer from scratch và so sánh với Seq2Seq Bahdanau Attention trên Multi30k (En-De).

## Phân công (mỗi file chỉ một người sửa)

| Member | File |
|---|---|
| 1 | `models/attention.py`, `tests/test_attention.py` |
| 2 | `models/transformer.py`, `configs/transformer.yaml`, `tests/test_transformer.py` |
| 3 | `models/seq2seq.py`, `configs/seq2seq.yaml`, `tests/test_seq2seq.py` |
| 4 | `data/`, `training/`, `tests/test_dataset.py`, `requirements.txt`, `README.md`, `.gitignore` |

## Quy ước chung

- Batch: `[batch_size, seq_len]`
- `PAD=0, UNK=1, BOS=2, EOS=3` (import từ `data.dataset`)
- Model: `model(src, tgt_input)` trả về logits `[batch_size, tgt_len, vocab_size]`
- Mask: `True` = bị che
- Attention trả về `(output, attention_weights)`

## Cài đặt và chạy test

    pip install -r requirements.txt
    python -m pytest

## Git

Tạo nhánh riêng từ `main`. Trước khi mở PR: `git fetch` rồi `git merge origin/main`.
