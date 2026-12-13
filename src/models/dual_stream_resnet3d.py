"""
Dual-Stream 3D ResNet-18 for Volumetric Lung Cancer (NSCLC) Survival Prediction.

Processes paired 128x128x128 3D thoracic CT crops:
  - Stream 1 (Tumor Core): CT voxels masked by gross tumor volume (M_T)
  - Stream 2 (Peritumoral Shell): CT voxels masked by 5 mm 3D morphological ring
    M_ring = Dilation(M_T, k=5 voxels) - M_T

Backbone initialization adapts Kinetics-400 pretrained `r3d_18` RGB stem weights
to single-channel HU-normalized CT via channel averaging.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18


def _build_single_channel_r3d18(pretrained: bool = True) -> nn.Module:
    weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
    backbone = r3d_18(weights=weights)
    old_conv = backbone.stem[0]
    new_conv = nn.Conv3d(
        in_channels=1,
        out_channels=64,
        kernel_size=(3, 7, 7),
        stride=(1, 2, 2),
        padding=(1, 3, 3),
        bias=False,
    )
    if pretrained:
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
    backbone.stem[0] = new_conv
    backbone.fc = nn.Identity()
    return backbone


class DualStreamResNet3D(nn.Module):
    """Dual-stream 3D ResNet-18 encoding gross tumor and 5 mm peritumoral shell."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.5) -> None:
        super().__init__()
        self.tumor_backbone = _build_single_channel_r3d18(pretrained=pretrained)
        self.ring_backbone = _build_single_channel_r3d18(pretrained=pretrained)
        self.fc1 = nn.Linear(512 + 512, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, 1)

    def extract_features(
        self, tumor: torch.Tensor, ring: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tumor_backbone(tumor), self.ring_backbone(ring)

    def forward(self, tumor: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
        feat_t, feat_r = self.extract_features(tumor, ring)
        combined = torch.cat([feat_t, feat_r], dim=1)
        x = F.relu(self.fc1(combined))
        x = self.dropout(x)
        return self.fc2(x)


def cox_ph_loss(
    risk_scores: torch.Tensor, times: torch.Tensor, events: torch.Tensor
) -> torch.Tensor:
    """Negative Breslow partial log-likelihood for right-censored survival batches."""
    order = torch.argsort(times, descending=True)
    r = risk_scores[order].view(-1)
    e = events[order].view(-1)
    num_events = torch.sum(e)
    if num_events < 1:
        return r.sum() * 0.0
    log_cumsum = torch.logcumsumexp(r, dim=0)
    return -torch.sum((r - log_cumsum) * e) / (num_events + 1e-8)
