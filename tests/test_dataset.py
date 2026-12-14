"""Test dataset (Member 4). Dùng dữ liệu giả, không cần mạng."""
import gzip

import pytest

from data.dataset import (BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, get_dataloaders,
                          load_split)
from data.preprocessing import Vocabulary, tokenize


def write(path, lines):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


@pytest.fixture
def data_dir(tmp_path):
    for name in ("train", "val", "test_2016_flickr"):
        write(tmp_path / f"{name}.en.gz", ["A dog runs.", "A dog runs very fast."])
        write(tmp_path / f"{name}.de.gz", ["Ein Hund läuft.", "Ein Hund läuft sehr schnell."])
    return tmp_path


def test_tokenize():
    assert tokenize("Zwei Männer, draußen.") == ["zwei", "männer", ",", "draußen", "."]


def test_vocabulary():
    vocab = Vocabulary([["a", "dog"], ["a", "cat"]], min_freq=2)
    assert len(vocab) == 5
    ids = vocab.encode(["a", "cat"])
    assert ids == [BOS_IDX, 4, UNK_IDX, EOS_IDX]
    assert vocab.decode(ids + [PAD_IDX]) == ["a", "<unk>"]


def test_batch_is_padded(data_dir):
    train, _, _, src_vocab, tgt_vocab = get_dataloaders(2, data_dir=data_dir)
    src, tgt = next(iter(train))
    for batch in (src, tgt):
        assert batch.shape[0] == 2
        assert (batch[:, 0] == BOS_IDX).all()
        assert (batch == EOS_IDX).sum().item() == 2
        assert (batch == PAD_IDX).any()
    assert "hund" in tgt_vocab.stoi and "dog" in src_vocab.stoi


def test_mismatched_files_raise(data_dir):
    write(data_dir / "train.de.gz", ["Ein Hund."])
    with pytest.raises(ValueError):
        load_split("train", data_dir=data_dir)
