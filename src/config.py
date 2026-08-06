import os
import torch

TRAIN_SRC = "dataset/train/train.zh"
TRAIN_TGT = "dataset/train/train.vi"
TEST_SRC = "dataset/test/test.zh"
SAVE_DIR = "./checkpoints"
SPM_ZH_PREFIX = os.path.join(SAVE_DIR, "spm_zh")
SPM_VI_PREFIX = os.path.join(SAVE_DIR, "spm_vi")

VOCAB_SIZE = 3000
EMB_SIZE = 768
HID_SIZE = 1408
BATCH_SIZE = 128
EPOCHS = 50
LR = 5e-4
MAX_LEN = 40
SEED = 42
RLOSS_EPOCH = 15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
