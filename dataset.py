import torch
from torch.utils.data import Dataset, DataLoader

class TranslationDataset(Dataset):
    def __init__(self, src, tgt, sp_src, sp_tgt, max_len):
        self.src = src
        self.tgt = tgt
        self.sp_src = sp_src
        self.sp_tgt = sp_tgt
        self.max_len = max_len

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        src_ids = [2] + self.sp_src.EncodeAsIds(self.src[idx])[:self.max_len-2] + [3]
        tgt_ids = [2] + self.sp_tgt.EncodeAsIds(self.tgt[idx])[:self.max_len-2] + [3]
        return torch.tensor(src_ids), torch.tensor(tgt_ids)

def collate_fn(batch):
    srcs, tgts = zip(*batch)
    max_src = max(len(s) for s in srcs)
    max_tgt = max(len(t) for t in tgts)
    
    src_pad = torch.zeros(len(batch), max_src, dtype=torch.long)
    tgt_pad = torch.zeros(len(batch), max_tgt, dtype=torch.long)
    
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src_pad[i, :len(s)] = s
        tgt_pad[i, :len(t)] = t
    
    return src_pad, tgt_pad

def get_dataloaders(train_src, train_tgt, sp_zh, sp_vi, max_len, batch_size):
    total_samples = len(train_src)
    train_size = int(0.9 * total_samples)
    
    train_src_split = train_src[:train_size]
    train_tgt_split = train_tgt[:train_size]
    valid_src = train_src[train_size:]
    valid_tgt = train_tgt[train_size:]
    
    dataset = TranslationDataset(train_src_split, train_tgt_split, sp_zh, sp_vi, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    
    valid_dataset = TranslationDataset(valid_src, valid_tgt, sp_zh, sp_vi, max_len)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    
    return dataloader, valid_loader
