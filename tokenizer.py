import sentencepiece as spm
import os

def train_spm(input_file, model_prefix, vocab_size):
    args = (
        f"--input={input_file} --model_prefix={model_prefix} --vocab_size={vocab_size} "
        "--model_type=bpe --character_coverage=1.0 "
        "--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3"
    )
    spm.SentencePieceTrainer.Train(args)
    print(f"Trained SentencePiece model: {model_prefix}.model")

def load_sp(model_path):
    sp = spm.SentencePieceProcessor()
    sp.Load(model_path)
    return sp

def setup_tokenizers(train_src, train_tgt, spm_zh_prefix, spm_vi_prefix, vocab_size, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    tmp_zh = os.path.join(save_dir, "tmp_zh.txt")
    if not os.path.exists(spm_zh_prefix + ".model"):
        with open(tmp_zh, "w", encoding="utf-8") as f:
            for s in train_src:
                f.write(s + "\n")
        train_spm(tmp_zh, spm_zh_prefix, vocab_size)

    tmp_vi = os.path.join(save_dir, "tmp_vi.txt")
    if not os.path.exists(spm_vi_prefix + ".model"):
        with open(tmp_vi, "w", encoding="utf-8") as f:
            for s in train_tgt:
                f.write(s + "\n")
        train_spm(tmp_vi, spm_vi_prefix, vocab_size)

    sp_zh = load_sp(spm_zh_prefix + ".model")
    sp_vi = load_sp(spm_vi_prefix + ".model")
    return sp_zh, sp_vi
