import torch

import os

from src.config import *
from src.data.tokenizer import setup_tokenizers
from src.models.my_model import EncoderRNN, DecoderRNN, Seq2Seq
from src.trainers.evaluator import beam_search_decode
from src.utils.helpers import read_lines


def predict(text, checkpoint_path=None):
    train_src = read_lines(TRAIN_SRC)
    train_tgt = read_lines(TRAIN_TGT)
    sp_zh, sp_vi = setup_tokenizers(train_src, train_tgt, SPM_ZH_PREFIX, SPM_VI_PREFIX, VOCAB_SIZE, SAVE_DIR)

    encoder = EncoderRNN(sp_zh.GetPieceSize(), EMB_SIZE, HID_SIZE)
    decoder = DecoderRNN(sp_vi.GetPieceSize(), EMB_SIZE, HID_SIZE)
    model = Seq2Seq(encoder, decoder).to(DEVICE)

    if checkpoint_path is None:
        checkpoint_path = os.path.join(SAVE_DIR, "best_model.pt")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    src_ids = [2] + sp_zh.EncodeAsIds(text)[: MAX_LEN - 2] + [3]
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)
    best_ids = beam_search_decode(model, src_tensor, beam_width=3, max_len=MAX_LEN, bos_id=2, eos_id=3, device=DEVICE)
    return sp_vi.DecodeIds(best_ids)


if __name__ == "__main__":
    import os
    sample = "你好"
    print(predict(sample))
