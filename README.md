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
- Vocab size (đã gồm 4 token đặc biệt): `src_vocab_size = 5898` (Anh), `tgt_vocab_size = 7882` (Đức). Trong code dùng `len(src_vocab)`, `len(tgt_vocab)`, không ghi cứng
- Độ dài câu tối đa: 47 token (đã gồm `<bos>`, `<eos>`), nên Positional Encoding đặt `max_len=100`
- Model: `model(src, tgt_input)` trả về logits `[batch_size, tgt_len, vocab_size]`
- Mask: `True` = bị che
- Attention trả về `(output, attention_weights)`

## Vocabulary

`data/vocab_en.json` (5898 từ) và `data/vocab_de.json` (7882 từ) là bản vocabulary chuẩn của nhóm, gồm cả 4 token đặc biệt. Hướng dịch: Anh -> Đức.

- Xây từ tập train, `min_freq=2`, tokenize bằng chữ thường + regex (`data/preprocessing.py`).
- **Không tự tạo lại** hai file này, và không đổi cách tokenize hay `min_freq` khi chưa báo Member 4. Id lệch sẽ làm checkpoint đã train dùng sai.
- Đọc vocab: `Vocabulary.load("data/vocab_en.json")`. Lấy kích thước bằng `len(src_vocab)`, `len(tgt_vocab)`.
- Chi tiết các bước tiền xử lý: `dataPreprocessing.txt`.

## Cài đặt và chạy test

    pip install -r requirements.txt
    python -m pytest

## Git

Tạo nhánh riêng từ `main`. Trước khi mở PR: `git fetch` rồi `git merge origin/main`.
