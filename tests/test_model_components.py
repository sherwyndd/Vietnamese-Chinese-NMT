import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.models.my_model import EncoderRNN, DecoderRNN, Seq2Seq


def test_encoder_output_shapes():
    encoder = EncoderRNN(vocab_size=100, emb_size=16, hidden_size=32)
    src = torch.tensor([[1, 2, 3]])
    outputs, hidden = encoder(src)
    assert outputs.shape[0] == src.shape[0]
    assert hidden.shape[0] == 1


def test_decoder_output_shapes():
    decoder = DecoderRNN(vocab_size=100, emb_size=16, hidden_size=32)
    input_step = torch.tensor([[2]])
    hidden = torch.zeros(1, 1, 32)
    encoder_outputs = torch.randn(1, 3, 32)
    pred, hidden_out = decoder(input_step, hidden, encoder_outputs)
    assert pred.shape[0] == 1
    assert pred.shape[1] == 100
