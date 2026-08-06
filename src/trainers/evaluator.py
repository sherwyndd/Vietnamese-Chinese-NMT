import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
import zipfile


def beam_search_decode(model, src_tensor, beam_width=5, max_len=80, bos_id=2, eos_id=3, device="cuda"):
    model.eval()
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src_tensor)
        beams = [(0.0, [bos_id], hidden, encoder_outputs)]

        for _ in range(max_len):
            new_beams = []
            for score, seq, h, enc_out in beams:
                if seq[-1] == eos_id:
                    new_beams.append((score, seq, h, enc_out))
                    continue

                input_step = torch.tensor([[seq[-1]]], dtype=torch.long, device=device)
                pred, next_h = model.decoder(input_step, h, enc_out)
                log_probs = F.log_softmax(pred, dim=-1)
                topk_log_probs, topk_indices = torch.topk(log_probs[0], beam_width)

                for i in range(beam_width):
                    new_score = score + topk_log_probs[i].item()
                    new_seq = seq + [topk_indices[i].item()]
                    new_beams.append((new_score, new_seq, next_h, enc_out))

            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            if all(beam[1][-1] == eos_id for beam in beams):
                break

        best_seq = beams[0][1]
        if best_seq[0] == bos_id:
            best_seq = best_seq[1:]
        if eos_id in best_seq:
            best_seq = best_seq[: best_seq.index(eos_id)]
        return best_seq


@torch.no_grad()
def translate_test(model, test_src, sp_src, sp_tgt, out_path, max_len, device, beam_width=3):
    model.eval()
    outputs = []
    for s in tqdm(test_src, desc="Translating (Beam Search)"):
        src_ids = [2] + sp_src.EncodeAsIds(s)[: max_len - 2] + [3]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
        best_ids = beam_search_decode(model, src_tensor, beam_width=beam_width, max_len=max_len, bos_id=2, eos_id=3, device=device)
        vi_sent = sp_tgt.DecodeIds(best_ids)
        outputs.append(vi_sent)

    df = pd.DataFrame({"tieng_trung": test_src, "tieng_viet": outputs})
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def create_submission_zip(submission_path, zip_path="submission.zip"):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(submission_path, arcname="submission.csv")
    print(f"Submission ZIP created: {zip_path}")
