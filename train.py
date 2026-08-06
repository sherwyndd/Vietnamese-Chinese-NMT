import os

import torch
import torch.nn as nn
import torch.optim as optim

from src.config import *
from src.data.dataset import get_dataloaders
from src.data.tokenizer import setup_tokenizers
from src.models.my_model import EncoderRNN, DecoderRNN, Seq2Seq
from src.trainers.trainer import train_epoch, evaluate_bleu
from src.trainers.evaluator import translate_test, create_submission_zip
from src.trainers.optimizer import SAM
from src.utils.helpers import read_lines, count_parameters, set_seed


def get_teacher_forcing_ratio(epoch):
    return max(0.25, 0.95 ** epoch)


def main():
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using device: {DEVICE}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    set_seed(SEED)

    train_src = read_lines(TRAIN_SRC)
    train_tgt = read_lines(TRAIN_TGT)
    test_src = read_lines(TEST_SRC)

    print(f"Training samples: {len(train_src)}")
    print(f"Test samples: {len(test_src)}")
    print(f"\nExample Chinese sentence: {train_src[0]}")
    print(f"Example Vietnamese sentence: {train_tgt[0]}")

    sp_zh, sp_vi = setup_tokenizers(train_src, train_tgt, SPM_ZH_PREFIX, SPM_VI_PREFIX, VOCAB_SIZE, SAVE_DIR)

    print(f"\nChinese vocab size: {sp_zh.GetPieceSize()}")
    print(f"Vietnamese vocab size: {sp_vi.GetPieceSize()}")

    dataloader, valid_loader = get_dataloaders(train_src, train_tgt, sp_zh, sp_vi, MAX_LEN, BATCH_SIZE)

    encoder = EncoderRNN(sp_zh.GetPieceSize(), EMB_SIZE, HID_SIZE)
    decoder = DecoderRNN(sp_vi.GetPieceSize(), EMB_SIZE, HID_SIZE)
    model = Seq2Seq(encoder, decoder).to(DEVICE)

    print(f"Model has {count_parameters(model):,} trainable parameters")

    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    optimizer = SAM(model.parameters(), base_optimizer=optim.AdamW, rho=0.05, lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    print("Starting training...\n")
    best_bleu = 0.0
    best_model_path = os.path.join(SAVE_DIR, "best_model.pt")

    for epoch in range(1, EPOCHS + 1):
        if epoch <= RLOSS_EPOCH:
            loss = train_epoch(model, dataloader, criterion, optimizer, teacher_forcing_ratio=1.0, is_train=True, device=DEVICE)
        else:
            current_ratio = get_teacher_forcing_ratio(epoch - RLOSS_EPOCH)
            loss = train_epoch(model, dataloader, criterion, optimizer, teacher_forcing_ratio=current_ratio, is_train=False, device=DEVICE)

        bleu = evaluate_bleu(model, valid_loader, sp_vi, MAX_LEN, DEVICE)
        scheduler.step()

        if bleu > best_bleu:
            best_bleu = bleu
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'bleu': bleu,
                'loss': loss
            }, best_model_path)
            print(f"Epoch {epoch:02d} | Loss={loss:.3f} | SacreBLEU={bleu:.2f} Best model saved!")
        else:
            print(f"Epoch {epoch:02d} | Loss={loss:.3f} | SacreBLEU={bleu:.2f}")

    print(f"\nTraining completed!")
    print(f"Best validation BLEU: {best_bleu:.2f}")

    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded best model from epoch {checkpoint['epoch']}")

    submission_path = "submission.csv"
    translate_test(model, test_src, sp_zh, sp_vi, submission_path, MAX_LEN, DEVICE, beam_width=3)
    print(f"Translation completed! Saved to: {submission_path}")

    create_submission_zip(submission_path)


if __name__ == "__main__":
    main()
