import os
import sys

import pytest

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data.dataset import TranslationDataset
from src.utils.helpers import read_lines


def test_read_lines_reads_non_empty_lines():
    lines = read_lines("dataset/train/train.zh")
    assert len(lines) > 0
    assert all(isinstance(line, str) for line in lines)


def test_translation_dataset_returns_tensor_pairs():
    src = ["你好"]
    tgt = ["Chào"]
    class DummyTokenizer:
        def EncodeAsIds(self, text):
            return [2, 3]
    dataset = TranslationDataset(src, tgt, DummyTokenizer(), DummyTokenizer(), 10)
    sample_src, sample_tgt = dataset[0]
    assert sample_src.ndim == 1
    assert sample_tgt.ndim == 1
