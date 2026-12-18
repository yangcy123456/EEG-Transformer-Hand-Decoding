"""CNN–Transformer decoder and optional adaptive spectral/spatial front end."""

import math

import torch
from torch import nn


class Front(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.band = model != "S4"
        self.adapt = model not in ("S2", "S4")
        self.spatial = model not in ("S2", "S3")
        f = torch.fft.rfftfreq(750, 1 / 250)
        self.register_buffer(
            "mask", torch.stack([(f >= 2) & (f < 8), (f >= 8) & (f < 13), (f >= 13) & (f <= 30)]).float()
        )
        if self.adapt:
            self.freq = nn.Linear(3, 3)
            nn.init.zeros_(self.freq.weight)
            nn.init.zeros_(self.freq.bias)
        if self.spatial:
            self.qkv = nn.Linear(3, 24)
            self.out = nn.Linear(8, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        parts = torch.fft.irfft(torch.fft.rfft(x)[:, :, None, :] * self.mask, n=750)
        energy = (parts.square().mean(-1) + 1e-6).log()
        if self.band:
            if self.adapt:
                weight = 3 * self.freq(energy.mean(1)).softmax(-1)
                parts = parts * weight[:, None, :, None]
            x = parts.sum(2)
        if self.spatial:
            q, k, v = self.qkv(energy).chunk(3, -1)
            attn = (q @ k.transpose(1, 2) / math.sqrt(8)).softmax(-1)
            x = x * (1 + self.out(attn @ v).tanh())
        return x


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.factor = model == "S7"
        self.conv = nn.Sequential(
            nn.Conv1d(32, 32, 75, padding=37),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 1),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, 4)
        a = torch.arange(375)[:, None] * torch.exp(torch.arange(0, 64, 2) * (-math.log(10000.0) / 64))
        pe = torch.empty(375, 64)
        pe[:, 0::2] = a.sin()
        pe[:, 1::2] = a.cos()
        self.register_buffer("pe", pe)
        self.drop = nn.Dropout(0.1)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 2, 128, dropout=0.1, batch_first=True),
            num_layers=2,
            enable_nested_tensor=False,
        )
        with torch.random.fork_rng(devices=[]):
            self.front = nn.Identity() if model == "S1" else Front(model)
        if self.factor:
            self.hand = nn.Linear(64, 2)
            self.gesture = nn.Linear(64, 2)

    def forward(self, x):
        z = self.conv(self.front(x)).transpose(1, 2)
        z = self.enc(self.drop(z + self.pe)).mean(1)
        logits = self.head(z)
        if not self.factor:
            return logits, None, None
        hand, gesture = self.hand(z), self.gesture(z)
        joint = (hand[:, :, None] + gesture[:, None, :]).flatten(1)
        return (logits + joint) * 0.5, hand, gesture
