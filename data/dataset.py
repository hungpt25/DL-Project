"""Multi30k, vocabulary và DataLoader (Member 4).

Mỗi batch là (src, tgt), shape [batch_size, seq_len], đã padding.
Vocabulary chỉ xây từ tập train.
"""
import gzip
import urllib.request
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from data.preprocessing import (BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX,
                                Vocabulary, tokenize)

BASE_URL = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw"
DATA_DIR = Path(__file__).resolve().parent / "multi30k"
SPLITS = {"train": "train", "valid": "val", "test": "test_2016_flickr"}


def _read_lines(data_dir, name, lang):
    """Đọc một file .gz, tự tải nếu chưa có."""
    path = Path(data_dir) / f"{name}.{lang}.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        urllib.request.urlretrieve(f"{BASE_URL}/{path.name}", tmp)
        tmp.replace(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [line.strip() for line in f.read().rstrip("\n").split("\n")]


def load_split(split, src_lang="en", tgt_lang="de", data_dir=DATA_DIR):
    """Trả về list các cặp câu thô (src, tgt). split: train / valid / test."""
    src = _read_lines(data_dir, SPLITS[split], src_lang)
    tgt = _read_lines(data_dir, SPLITS[split], tgt_lang)
    if len(src) != len(tgt):
        raise ValueError(f"{split}: {len(src)} câu nguồn nhưng {len(tgt)} câu đích")
    return list(zip(src, tgt))


class TranslationDataset(Dataset):
    def __init__(self, tokenized_pairs, src_vocab, tgt_vocab):
        self.items = [
            (torch.tensor(src_vocab.encode(s)), torch.tensor(tgt_vocab.encode(t)))
            for s, t in tokenized_pairs
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_batch(batch):
    """Padding các câu trong batch về cùng độ dài."""
    src, tgt = zip(*batch)
    return (pad_sequence(src, batch_first=True, padding_value=PAD_IDX),
            pad_sequence(tgt, batch_first=True, padding_value=PAD_IDX))


def get_dataloaders(batch_size, src_lang="en", tgt_lang="de", min_freq=2,
                    seed=42, data_dir=DATA_DIR):
    """Trả về (train_loader, valid_loader, test_loader, src_vocab, tgt_vocab)."""
    tokenized = {
        split: [(tokenize(s), tokenize(t))
                for s, t in load_split(split, src_lang, tgt_lang, data_dir)]
        for split in SPLITS
    }
    src_vocab = Vocabulary((s for s, _ in tokenized["train"]), min_freq)
    tgt_vocab = Vocabulary((t for _, t in tokenized["train"]), min_freq)

    def make_loader(split, shuffle):
        return DataLoader(
            TranslationDataset(tokenized[split], src_vocab, tgt_vocab),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_batch,
            generator=torch.Generator().manual_seed(seed) if shuffle else None,
        )

    return (make_loader("train", True), make_loader("valid", False),
            make_loader("test", False), src_vocab, tgt_vocab)
