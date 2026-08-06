import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.models.my_model import EncoderRNN, DecoderRNN, Seq2Seq
from src.trainers.trainer import compute_rdrop_loss
from src.trainers.evaluator import beam_search_decode
from src.utils.helpers import read_lines


class DummyCriterion:
    def __call__(self, logits, targets):
        return logits.sum() * 0


def test_rdrop_loss_runs_without_error():
    encoder = EncoderRNN(vocab_size=50, emb_size=8, hidden_size=16)
    decoder = DecoderRNN(vocab_size=50, emb_size=8, hidden_size=16)
    model = Seq2Seq(encoder, decoder)

    src = torch.tensor([[1, 2, 3]])
    tgt = torch.tensor([[2, 4, 3]])
    loss = compute_rdrop_loss(model, src, tgt, teacher_forcing_ratio=1.0, criterion=DummyCriterion())
    assert loss.item() >= 0


def test_beam_search_decode_returns_sequence():
    encoder = EncoderRNN(vocab_size=50, emb_size=8, hidden_size=16)
    decoder = DecoderRNN(vocab_size=50, emb_size=8, hidden_size=16)
    model = Seq2Seq(encoder, decoder)

    src = torch.tensor([[1, 2, 3]])
    result = beam_search_decode(model, src, beam_width=2, max_len=4, bos_id=2, eos_id=3, device='cpu')
    assert isinstance(result, list)
    assert len(result) >= 0


def test_read_lines_for_test_data_exists():
    lines = read_lines("dataset/test/test.zh")
    assert len(lines) > 0
