"""Tokenization và vocabulary (Member 4).

Chỉ dùng thư viện chuẩn của Python (không cần spaCy).
"""
import re
from collections import Counter
import json
from pathlib import Path
from typing import Self

PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    """Chuyển về chữ thường, tách từ và dấu câu."""
    return _TOKEN_RE.findall(text.lower())


class Vocabulary:
    def __init__(self, tokenized_sentences, min_freq=2):
        counts = Counter(tok for sent in tokenized_sentences for tok in sent)
        # Sắp theo tần suất rồi theo chữ cái để id giống nhau ở mọi máy
        words = sorted(
            (w for w, c in counts.items() if c >= min_freq),
            key=lambda w: (-counts[w], w),
        )
        self.itos = SPECIAL_TOKENS + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens):
        """list token -> list id, có thêm <bos> và <eos>."""
        return [BOS_IDX] + [self.stoi.get(t, UNK_IDX) for t in tokens] + [EOS_IDX]

    def decode(self, ids):
        """list id -> list token; dừng ở <eos>, bỏ <pad> và <bos>."""
        tokens = []
        for i in ids:
            i = int(i)
            if i == EOS_IDX:
                break
            if i not in (PAD_IDX, BOS_IDX):
                tokens.append(self.itos[i])
        return tokens

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.itos, ensure_ascii = False, indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path):
        itos = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls.__new__(cls)
        vocab.itos = itos
        vocab.stoi = {w: i for i, w in enumerate(itos)}
        return vocab
