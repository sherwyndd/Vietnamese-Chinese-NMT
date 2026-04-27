import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, emb_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.rnn = nn.GRU(emb_size, hidden_size, batch_first=True)
    def forward(self, src):
        emb = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(emb)   
        return outputs, hidden            

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)

    def forward(self, hidden, encoder_outputs):
        h_trans = hidden.transpose(0, 1)
        score = self.V(torch.tanh(self.W1(h_trans) + self.W2(encoder_outputs)))
        attn_weights = F.softmax(score.squeeze(-1), dim=1).unsqueeze(1)
        context = torch.bmm(attn_weights, encoder_outputs)
        return context, attn_weights

class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, emb_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.attn = Attention(hidden_size)
        self.rnn = nn.GRU(emb_size + hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_step, hidden, encoder_outputs):
        emb = self.dropout(self.embedding(input_step))
        context, attn_weights = self.attn(hidden, encoder_outputs)
        rnn_input = torch.cat([emb, context], dim=-1)
        output, hidden = self.rnn(rnn_input, hidden)
        pred = self.fc(output.squeeze(1))
        return pred, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, tgt, teacher_forcing_ratio):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        vocab_size = self.decoder.fc.out_features

        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(src.device)
        encoder_outputs, hidden = self.encoder(src)

        input_step = tgt[:, 0].unsqueeze(1)

        for t in range(1, tgt_len):
            pred, hidden = self.decoder(input_step, hidden, encoder_outputs)
            outputs[:, t] = pred
            teacher_force = random.random() < teacher_forcing_ratio
            input_step = tgt[:, t].unsqueeze(1) if teacher_force else pred.argmax(1).unsqueeze(1)

        return outputs
