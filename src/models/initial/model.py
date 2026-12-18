"""Single-path 64 x 640 network from the project's original model0 script."""

import math

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    )


def _position_encoding(length: int, width: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
    encoding = torch.zeros(length, width)
    encoding[:, 0::2] = torch.sin(position * scale)
    encoding[:, 1::2] = torch.cos(position * scale)
    return encoding.unsqueeze(0)


class _ToChannelsFirst(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


class EEG_Weighted_Transformer(nn.Module):
    """Return raw scores in left, right order for (batch, 64, 640) input."""

    def __init__(self) -> None:
        super().__init__()
        # Four groups at initialization only. Each electrode learns its own scalar.
        raw = [0.30] * 3 + [0.18] * 6 + [0.096] * 6 + [0.012] * 49
        self.channel_weight = nn.Parameter(torch.tensor(raw).view(1, 64, 1))
        self.weight_act = nn.Softplus()
        self.channel_cnn = _conv_block(64, 64, 1)
        self.dim_mapping = _conv_block(64, 128, 1)
        self.time_cnn = _conv_block(128, 128, 3)
        # Follow device and dtype changes without adding a historical state-dict key.
        self.register_buffer("pos_encoding", _position_encoding(640, 128), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=8, dim_feedforward=512, dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.classifier = nn.Sequential(
            _ToChannelsFirst(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (64, 640) or x.shape[0] == 0:
            raise ValueError(f"Expected (batch, 64, 640) with batch > 0, got {tuple(x.shape)}")
        x = self.channel_cnn(x * self.weight_act(self.channel_weight))
        x = self.time_cnn(self.dim_mapping(x))
        tokens = x.transpose(1, 2) + self.pos_encoding
        return self.classifier(self.transformer_encoder(tokens))

    def get_learned_weight(self):
        """Return the 64 pre-Softplus values, as in the original script."""
        return self.channel_weight.detach().cpu().numpy().reshape(64).copy()
