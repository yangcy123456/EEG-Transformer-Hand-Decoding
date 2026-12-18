"""Research prototype: soft cue/MI evidence decomposition before a fixed classifier.

This code defines learnable components, not a validated physiological source separator.
The frozen ATCNet is supplied separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FrontConfig:
    sfreq: float = 250.0
    patch_samples: int = 25
    spectral_window_samples: int = 250
    n_subjects: int = 31
    rank: int = 4
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    center_hz: tuple[float, ...] = (3.0, 6.0, 9.5, 12.5, 19.0, 28.0)


class SubjectPart(nn.Module):
    """All individual parameters live here. -1 means unseen subject."""

    def __init__(self, n_subjects: int, n_bands: int, d_model: int, rank: int):
        super().__init__()
        self.n_subjects = n_subjects
        self.d_model = d_model
        self.rank = rank
        self.freq_delta = nn.Embedding(n_subjects + 1, n_bands, padding_idx=0)
        self.baseline_delta = nn.Embedding(n_subjects + 1, n_bands, padding_idx=0)
        self.lora_a = nn.Embedding(n_subjects + 1, d_model * rank, padding_idx=0)
        self.lora_b = nn.Embedding(n_subjects + 1, rank * d_model, padding_idx=0)
        nn.init.zeros_(self.freq_delta.weight)
        nn.init.zeros_(self.baseline_delta.weight)
        nn.init.normal_(self.lora_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_b.weight)
        with torch.no_grad():
            self.lora_a.weight[0].zero_()

    def _index(self, subject_id: Tensor) -> Tensor:
        if subject_id.ndim != 1:
            raise ValueError("subject_id must have shape [B]")
        if torch.any(subject_id < -1) or torch.any(subject_id >= self.n_subjects):
            raise ValueError("subject_id outside [-1, n_subjects-1]")
        return subject_id.long() + 1

    def frequency_and_baseline(self, subject_id: Tensor) -> tuple[Tensor, Tensor]:
        idx = self._index(subject_id)
        # Frequency shifts are bounded; the global filter-bank remains shared.
        return 2.5 * torch.tanh(self.freq_delta(idx)), self.baseline_delta(idx)

    def adapt_tokens(self, token: Tensor, subject_id: Tensor) -> Tensor:
        """token [B,P,C,D], rank-r update applied at the front end only."""
        idx = self._index(subject_id)
        bsz, _, _, dim = token.shape
        if dim != self.d_model or bsz != idx.numel():
            raise ValueError("token dimensions do not match the subject adapter")
        a = self.lora_a(idx).view(bsz, dim, self.rank)
        b = self.lora_b(idx).view(bsz, self.rank, dim)
        update = torch.einsum("bpcd,bdr,bre->bpce", token, a, b)
        return token + update / self.rank


class LearnableFrequencyBank(nn.Module):
    """Local STFT band energy; optional per-trial pre-cue spectral reference."""

    def __init__(self, cfg: FrontConfig):
        super().__init__()
        self.cfg = cfg
        init = torch.tensor(cfg.center_hz, dtype=torch.float32)
        if torch.any(init <= 1.0) or torch.any(init >= 40.0):
            raise ValueError("initial center frequencies must be between 1 and 40 Hz")
        fraction = (init - 1.0) / 39.0
        self.raw_center = nn.Parameter(torch.logit(fraction))
        self.raw_width = nn.Parameter(torch.full_like(init, 2.0))
        self.shared_baseline = nn.Parameter(torch.zeros_like(init))

    def _local_log_energy(
        self, signal: Tensor, gaussian: Tensor, window: Tensor
    ) -> Tensor:
        bsz, channels, n_time = signal.shape
        n_fft = window.numel()
        if n_time < n_fft:
            raise ValueError("signal shorter than the spectral window")
        spectrum = torch.stft(
            signal.reshape(bsz * channels, n_time),
            n_fft=n_fft,
            hop_length=self.cfg.patch_samples,
            win_length=n_fft,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spectrum.abs().square().reshape(bsz, channels, n_fft // 2 + 1, -1)
        power = power / window.square().sum().clamp_min(1e-6)
        weights = gaussian.square()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        energy = torch.einsum("bckp,bfk->bcfp", power, weights)
        expected_patches = (
            n_time + self.cfg.patch_samples - 1
        ) // self.cfg.patch_samples
        return torch.log1p(energy[..., :expected_patches])

    def forward(
        self,
        eeg: Tensor,
        center_delta: Tensor,
        baseline_delta: Tensor,
        reference: Tensor | None = None,
    ) -> Tensor:
        """Return local log-energy change [B,C,F,P] when a reference is given."""
        n_fft = self.cfg.spectral_window_samples
        frequencies = torch.fft.rfftfreq(n_fft, d=1.0 / self.cfg.sfreq).to(eeg.device)
        window = torch.hann_window(n_fft, device=eeg.device, dtype=eeg.dtype)
        center = 1.0 + 39.0 * torch.sigmoid(self.raw_center)
        center = center[None, :] + center_delta
        width = F.softplus(self.raw_width)[None, :] + 0.5
        gaussian = torch.exp(
            -0.5
            * ((frequencies[None, None, :] - center[:, :, None]) / width[:, :, None])
            ** 2
        )
        local = self._local_log_energy(eeg, gaussian, window)
        if reference is not None:
            if reference.shape[:2] != eeg.shape[:2]:
                raise ValueError("spectral reference must match batch and channels")
            local = local - self._local_log_energy(reference, gaussian, window).mean(
                dim=-1, keepdim=True
            )
        return (
            local
            - self.shared_baseline[None, None, :, None]
            - baseline_delta[:, None, :, None]
        )


class SoftSeparationFront(nn.Module):
    """Coordinate-aware spatial transformer producing visual/MI/other masks."""

    names = ("visual", "mi", "other")

    def __init__(self, cfg: FrontConfig):
        super().__init__()
        self.cfg = cfg
        nbands = len(cfg.center_hz)
        self.subject = SubjectPart(cfg.n_subjects, nbands, cfg.d_model, cfg.rank)
        self.frequency = LearnableFrequencyBank(cfg)
        self.feature_in = nn.Linear(nbands, cfg.d_model)
        self.coordinate_in = nn.Linear(3, cfg.d_model, bias=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.spatial = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)
        # A five-patch local mixer limits temporal context to ±0.2 s beyond
        # the centred 1 s spectral window. Global attention would make a
        # time-specific mask depend on the whole trial.
        self.temporal = nn.Sequential(
            nn.Conv1d(
                cfg.d_model, cfg.d_model, kernel_size=5, padding=2, groups=cfg.d_model
            ),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=1),
        )
        # Preserve the original random initialization sequence before replacing the
        # three-component output by separate MI and ocular projections.
        self.mask_head = nn.Linear(cfg.d_model, 3)

    @staticmethod
    def _time_encoding(
        npatch: int, dim: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        if dim % 2:
            raise ValueError("d_model must be even for sinusoidal time encoding")
        position = torch.arange(npatch, device=device, dtype=dtype)[:, None]
        frequency = torch.exp(
            -torch.arange(0, dim, 2, device=device, dtype=dtype)
            * (torch.log(torch.tensor(10000.0, device=device, dtype=dtype)) / dim)
        )
        phase = position * frequency[None, :]
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(start_dim=1)


@dataclass(frozen=True)
class FrontConfigV4(FrontConfig):
    stage: str = "decoupled"
    use_baseline: bool = True
    eye_initial_fraction: float = 0.1


class EyeModule(nn.Module):
    """Behavior probabilities and allocation logits have different meanings."""

    def __init__(self, cfg):
        super().__init__()
        self.allocation = nn.Linear(cfg.d_model, 1)
        self.behavior = nn.Sequential(
            nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 32), nn.GELU()
        )
        self.behavior_time = nn.Sequential(
            nn.Conv1d(32, 32, 3, padding=1), nn.GELU(), nn.Conv1d(32, 3, 1)
        )
        self.component_readout = nn.Sequential(
            nn.Conv1d(len(cfg.center_hz), 32, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 1, 1),
        )
        bias = math.log(
            max(0.001, cfg.eye_initial_fraction)
            / max(0.001, 1 - cfg.eye_initial_fraction)
        )
        with torch.no_grad():
            self.behavior_time[-1].bias.zero_()
            self.behavior_time[-1].bias[0] = bias
            self.component_readout[-1].bias.fill_(bias)
            self.allocation.weight.normal_(std=0.002)
            self.allocation.bias.fill_(math.log(0.025))

    def predict(self, encoded, valid):
        pooled = (encoded * valid[:, None, :, None]).sum(2) / valid.sum(1)[
            :, None, None
        ]
        value = self.behavior_time(self.behavior(pooled).transpose(1, 2)).transpose(
            1, 2
        )
        return torch.cat([value[..., :1].sigmoid(), value[..., 1:]], -1)


class BoundedBridge(nn.Module):
    def __init__(self, n_chans):
        super().__init__()
        initial = math.atanh(-math.log(0.925) / math.log(2))
        self.raw_gain = nn.Parameter(torch.full((n_chans,), initial))

    def gains(self):
        return (math.log(2) * self.raw_gain.tanh()).exp()

    def forward(self, x):
        return x * self.gains()[None, :, None]


class SoftSeparationFrontV4(SoftSeparationFront):
    names = ("visual", "mi", "ocular", "other")

    def __init__(self, cfg: FrontConfigV4):
        super().__init__(cfg)
        if cfg.stage != "decoupled":
            raise ValueError(cfg.stage)
        del self.mask_head
        self.component_head = nn.Linear(cfg.d_model, 3)  # visual, MI, remaining
        self.eye = EyeModule(cfg)
        with torch.no_grad():
            self.component_head.weight.normal_(std=0.002)
            self.component_head.bias.copy_(torch.tensor([0.025, 0.925, 0.025]).log())

    def encode(self, eeg, reference, coords, subject, valid):
        delta_f, delta_b = self.subject.frequency_and_baseline(subject)
        feature = self.frequency(eeg, delta_f, delta_b, reference=reference)
        token = (
            self.feature_in(feature.permute(0, 3, 1, 2))
            + self.coordinate_in(coords)[:, None]
        )
        token = self.subject.adapt_tokens(token, subject)
        b, p, c, d = token.shape
        encoded = self.spatial(
            token.reshape(b * p, c, d),
            src_key_padding_mask=(~valid)[:, None].expand(-1, p, -1).reshape(b * p, c),
        ).reshape(b, p, c, d)
        mean = (encoded * valid[:, None, :, None]).sum(2) / valid.sum(1)[:, None, None]
        temporal = self.temporal(
            (mean + self._time_encoding(p, d, eeg.device, eeg.dtype)[None]).transpose(
                1, 2
            )
        ).transpose(1, 2)
        encoded = encoded + temporal[:, :, None]
        return encoded, feature, delta_f, delta_b

    def forward(
        self,
        eeg: Tensor,
        coords: Tensor,
        subject_id: Tensor,
        valid_channels: Tensor | None = None,
        baseline: Tensor | None = None,
    ):
        # Reference implementation for full-model numerical parity checks.
        # The ablation-aware training path is forward_components().
        if eeg.ndim != 3 or baseline is None or baseline.shape[:2] != eeg.shape[:2]:
            raise ValueError("EEG and matching pre-cue baseline required")
        b, c, t = eeg.shape
        if coords.shape == (c, 3):
            coords = coords[None].expand(b, -1, -1)
        if coords.shape != (b, c, 3):
            raise ValueError("coordinates must match EEG channels")
        valid = (
            torch.ones((b, c), dtype=torch.bool, device=eeg.device)
            if valid_channels is None
            else valid_channels
        )
        if valid.shape != (b, c) or not valid.any(1).all():
            raise ValueError("each trial requires valid channels")
        mean, std = (
            baseline.mean(-1, keepdim=True),
            baseline.std(-1, keepdim=True).clamp_min(1e-6),
        )
        eeg = ((eeg - mean) / std) * valid[:, :, None]
        reference = ((baseline - mean) / std) * valid[:, :, None]
        encoded, feature, delta_f, delta_b = self.encode(
            eeg, reference, coords, subject_id, valid
        )
        p = encoded.shape[1]
        nonocular = self.component_head(encoded)
        logits = torch.cat(
            [nonocular[..., :2], self.eye.allocation(encoded), nonocular[..., 2:]], -1
        )
        displayed = logits.softmax(-1).permute(0, 3, 2, 1) * valid[:, None, :, None]
        time_mask = F.interpolate(
            displayed.reshape(b, 4 * c, p), size=t, mode="linear", align_corners=False
        ).reshape(b, 4, c, t)
        components = eeg[:, None] * time_mask
        tf_sum_error = (displayed.sum(1) - valid[:, :, None].to(eeg.dtype)).abs().max()
        heatmap = F.interpolate(
            displayed.reshape(b, 4 * c, p), size=t, mode="linear", align_corners=False
        ).reshape(b, 4, c, t)
        q = heatmap.sum(2) / valid.sum(1)[:, None, None]
        behavior = self.eye.predict(encoded, valid)
        ocular_features = self.frequency(
            components[:, 2], delta_f, delta_b, reference=None
        )
        ocular_features = (ocular_features * valid[:, :, None, None]).sum(
            1
        ) / valid.sum(1)[:, None, None]
        ocular_prediction = self.eye.component_readout(ocular_features).sigmoid()[:, 0]
        half = F.adaptive_avg_pool1d(behavior.transpose(1, 2), 8).transpose(1, 2)
        return dict(
            normalized_eeg=eeg,
            mask=heatmap,
            temporal_weight=q,
            frequency_feature=feature,
            visual_eeg=components[:, 0],
            mi_eeg=components[:, 1],
            ocular_eeg=components[:, 2],
            other_eeg=components[:, 3],
            components=components,
            eye_dense_prediction=behavior,
            eye_half_prediction=half,
            eye_segment_prediction=half[..., 0],
            eye_prediction=behavior[..., 0].mean(1),
            ocular_segment_prediction=ocular_prediction,
            allocation_sum_error=tf_sum_error,
            reconstruction_error=(components.sum(1) - eeg).abs().max(),
        )


class FrontWithATCNetV4(nn.Module):
    def __init__(self, cfg, n_chans, classifier):
        super().__init__()
        self.front = SoftSeparationFrontV4(cfg)
        self.bridge = BoundedBridge(n_chans)
        self.classifier = classifier

    def forward(self, eeg, coords, subject_id, valid_channels=None, baseline=None):
        out = self.front(eeg, coords, subject_id, valid_channels, baseline)
        out["classifier_input"] = self.bridge(out["mi_eeg"])
        out["logits"] = self.classifier(out["classifier_input"])
        return out
