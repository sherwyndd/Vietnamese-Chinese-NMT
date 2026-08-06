import torch
import torch.nn as nn
import torch.nn.functional as F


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
