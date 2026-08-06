import os
import torch

from src.config import *
from src.data.tokenizer import setup_tokenizers
from src.models.my_model import EncoderRNN, DecoderRNN, Seq2Seq
from src.trainers.evaluator import translate_test
from src.utils.helpers import read_lines


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    train_src = read_lines(TRAIN_SRC)
    train_tgt = read_lines(TRAIN_TGT)
    test_src = read_lines(TEST_SRC)

    sp_zh, sp_vi = setup_tokenizers(train_src, train_tgt, SPM_ZH_PREFIX, SPM_VI_PREFIX, VOCAB_SIZE, SAVE_DIR)

    encoder = EncoderRNN(sp_zh.GetPieceSize(), EMB_SIZE, HID_SIZE)
    decoder = DecoderRNN(sp_vi.GetPieceSize(), EMB_SIZE, HID_SIZE)
    model = Seq2Seq(encoder, decoder).to(DEVICE)

    checkpoint_path = os.path.join(SAVE_DIR, "best_model.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    translate_test(model, test_src, sp_zh, sp_vi, "submission.csv", MAX_LEN, DEVICE, beam_width=3)


if __name__ == "__main__":
    main()
