"""
Modality-Dropout Gated Multimodal 3D Survival Network.

Designed to prevent overfitting under small oncology cohorts and missing clinical
or genomic modalities by combining:
  1. Dual-stream 3D CT volumetric encoder (Tumor Core + 5 mm Peritumoral Ring)
  2. Tabular clinical/genomic MLP with a learnable missing-modality token
  3. Training-time modality dropout + sigmoid cross-modal feature gating
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .dual_stream_resnet3d import _build_single_channel_r3d18


class ModalityDropoutFusion3D(nn.Module):
    """3D CT + Missingness-Aware Gated Multimodal Survival Architecture."""

    def __init__(
        self,
        tab_dim: int,
        pretrained: bool = True,
        tab_hidden: int = 64,
        modality_dropout: float = 0.25,
        head_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.tum_enc = _build_single_channel_r3d18(pretrained=pretrained)
        self.rng_enc = _build_single_channel_r3d18(pretrained=pretrained)
        self.use_tab = tab_dim > 0
        self.modality_dropout = modality_dropout

        if self.use_tab:
            self.tab_mlp = nn.Sequential(
                nn.Linear(tab_dim, tab_hidden),
                nn.LayerNorm(tab_hidden),
                nn.GELU(),
                nn.Dropout(0.3),
            )
            self.missing_token = nn.Parameter(torch.zeros(1, tab_hidden))
            self.gate = nn.Sequential(
                nn.Linear(1024 + tab_hidden, tab_hidden),
                nn.Sigmoid(),
            )
            in_dim = 1024 + tab_hidden
        else:
            in_dim = 1024

        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        tumor: torch.Tensor,
        ring: torch.Tensor,
        tab: torch.Tensor | None = None,
        tab_missing_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vis = torch.cat([self.tum_enc(tumor), self.rng_enc(ring)], dim=1)
        if not self.use_tab:
            return self.head(vis)

        if tab is None:
            tfeat = self.missing_token.expand(vis.size(0), -1)
        else:
            tfeat = self.tab_mlp(tab)
            if tab_missing_mask is not None:
                m = tab_missing_mask.view(-1, 1).bool()
                tfeat = torch.where(m, self.missing_token.expand_as(tfeat), tfeat)
            elif self.training and self.modality_dropout > 0:
                drop = torch.rand(tfeat.size(0), 1, device=tfeat.device) < self.modality_dropout
                tfeat = torch.where(drop, self.missing_token.expand_as(tfeat), tfeat)

        g = self.gate(torch.cat([vis, tfeat], dim=1))
        fused = torch.cat([vis, g * tfeat], dim=1)
        return self.head(fused)
