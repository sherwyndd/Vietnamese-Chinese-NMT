import torch
import torch.nn.functional as F
from tqdm import tqdm
import sacrebleu

def compute_rdrop_loss(model, src, tgt, teacher_forcing_ratio, criterion, alpha=5.0):
    out1 = model(src, tgt, teacher_forcing_ratio)
    out2 = model(src, tgt, teacher_forcing_ratio)

    loss_ce1 = criterion(out1[:, 1:].reshape(-1, out1.size(-1)), tgt[:, 1:].reshape(-1))
    loss_ce2 = criterion(out2[:, 1:].reshape(-1, out2.size(-1)), tgt[:, 1:].reshape(-1))
    ce_loss = 0.5 * (loss_ce1 + loss_ce2)

    p = F.log_softmax(out1[:, 1:], dim=-1)
    q = F.log_softmax(out2[:, 1:], dim=-1)

    kl_per_token = F.kl_div(p, F.softmax(out2[:, 1:], dim=-1), reduction='none').sum(-1) + \
                   F.kl_div(q, F.softmax(out1[:, 1:], dim=-1), reduction='none').sum(-1)
    non_pad = tgt[:, 1:].ne(0).float()
    kl_loss = (kl_per_token * non_pad).sum() / non_pad.sum().clamp_min(1.0)

    total_step_loss = ce_loss + alpha * (0.5 * kl_loss)
    return total_step_loss

def train_epoch(model, dataloader, criterion, optimizer, teacher_forcing_ratio, is_train, device):
    model.train()
    total_loss = 0
    current_lr = optimizer.param_groups[0]['lr']
    pbar = tqdm(dataloader, desc=f"Training (TF={teacher_forcing_ratio:.2f}) LR = {current_lr:.6f}", leave=False)
    
    for src, tgt in pbar:
        src, tgt = src.to(device), tgt.to(device)
        
        if is_train:
            loss = compute_rdrop_loss(model, src, tgt, teacher_forcing_ratio, criterion)
        else:
            output = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
            loss = criterion(output[:, 1:].reshape(-1, output.size(-1)), tgt[:, 1:].reshape(-1))
        
        loss.backward()
        optimizer.first_step(zero_grad=True) 

        if is_train:
            loss_second = compute_rdrop_loss(model, src, tgt, teacher_forcing_ratio, criterion)
        else:
            output_second = model(src, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
            loss_second = criterion(output_second[:, 1:].reshape(-1, output_second.size(-1)), tgt[:, 1:].reshape(-1))
            
        loss_second.backward()
        optimizer.second_step(zero_grad=True)

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(dataloader)

@torch.no_grad()
def evaluate_bleu(model, dataloader, sp_tgt, max_len, device):
    model.eval()
    hyps, refs = [], []
    pbar = tqdm(dataloader, desc="Evaluating", leave=False)
    for src, tgt in pbar:
        src = src.to(device)
        encoder_outputs, hidden = model.encoder(src)
        input_step = torch.full((src.size(0), 1), 2, dtype=torch.long, device=device)
        decoded = [[] for _ in range(src.size(0))]
        for _ in range(max_len):
            pred, hidden = model.decoder(input_step, hidden, encoder_outputs)
            next_token = pred.argmax(1).unsqueeze(1)
            for i in range(src.size(0)):
                decoded[i].append(next_token[i].item())
            input_step = next_token
        
        for i in range(src.size(0)):
            ids = decoded[i]
            if 3 in ids:
                ids = ids[:ids.index(3)]
            hyps.append(sp_tgt.DecodeIds(ids))
            
            ref_ids = tgt[i].tolist()[1:-1]
            refs.append(sp_tgt.DecodeIds([x for x in ref_ids if x not in [0, 1]]))
    
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize='intl')
    return bleu.score
