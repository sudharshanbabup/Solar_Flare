"""
models.py
Backbones with an ordinal (cumulative-link) head that outputs nested probabilities
p_l = P(class >= l), l = C, M, X, monotone by construction: p_C >= p_M >= p_X.

SolarEdgeOrd keeps the conference architecture (two Conv1D blocks 32 -> 64, k = 3,
same padding, BN + ReLU; LSTM-128; Dense-64 + ReLU; dropout 0.3) and replaces the
sigmoid output with the ordinal head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalHead(nn.Module):
    """logit_l = z - b_l with b_1 < b_2 < b_3 (b_{l+1} = b_l + softplus(d_l))."""

    def __init__(self, d_in, L=3):
        super().__init__()
        self.lin = nn.Linear(d_in, 1)
        self.b0 = nn.Parameter(torch.tensor(1.0))
        self.d = nn.Parameter(torch.full((L - 1,), 1.0))

    def forward(self, h):
        z = self.lin(h)                                    # (B,1)
        b = torch.cat([self.b0.view(1), self.b0 + torch.cumsum(F.softplus(self.d), 0)])
        return z - b.view(1, -1)                            # (B,L) logits, decreasing in l


class SolarEdgeOrd(nn.Module):
    def __init__(self, C=25, L=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(C, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
        self.head = OrdinalHead(64, L)

    def forward(self, x):                                   # x: (B,T,C)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)    # (B,T,64)
        _, (hT, _) = self.lstm(h)
        return self.head(self.fc(hT[-1]))


class LSTMOrd(nn.Module):
    def __init__(self, C=25, L=3):
        super().__init__()
        self.lstm = nn.LSTM(C, 128, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
        self.head = OrdinalHead(64, L)

    def forward(self, x):
        _, (hT, _) = self.lstm(x)
        return self.head(self.fc(hT[-1]))


class CNNOrd(nn.Module):
    def __init__(self, C=25, L=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(C, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3))
        self.head = OrdinalHead(64, L)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).mean(-1)
        return self.head(self.fc(h))


class TransformerOrd(nn.Module):
    def __init__(self, C=25, L=3, d=64, T=24):
        super().__init__()
        self.inp = nn.Linear(C, d)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.fc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.3))
        self.head = OrdinalHead(64, L)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos)
        return self.head(self.fc(h.mean(1)))


MODELS = {"SolarEdge": SolarEdgeOrd, "LSTM": LSTMOrd, "CNN": CNNOrd, "Transformer": TransformerOrd}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
