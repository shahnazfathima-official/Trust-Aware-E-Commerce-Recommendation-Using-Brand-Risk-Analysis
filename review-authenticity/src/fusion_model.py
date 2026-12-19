# ============================================================
# review-authenticity/src/fusion_model.py
# Reliability-aware intermediate fusion network for Model 2.
# Four modality branches (text, rating, consistency, image) combined
# through reliability-weighted gates with explicit presence masks.
# ============================================================

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageBranch(nn.Module):
    """Weakly supervised image branch (EfficientNet-B0 PCA + image signals)."""

    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor):
        h = self.enc(x)
        z = self.head(h).squeeze(-1)
        return z, h


class ReliabilityAwareFusion(nn.Module):
    def __init__(
        self,
        t_dim: int,
        r_dim: int,
        c_dim: int,
        i_dim: int,
        zero_c_cols: list[int] | tuple[int, ...] = (),
        branch_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.branch_dim = branch_dim
        self.t_enc = nn.Sequential(
            nn.Linear(t_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, branch_dim), nn.ReLU()
        )
        self.r_enc = nn.Sequential(
            nn.Linear(r_dim, 16), nn.ReLU(), nn.Linear(16, branch_dim), nn.ReLU()
        )
        self.c_first = nn.Linear(c_dim, branch_dim)
        self.c_enc = nn.Sequential(nn.ReLU(), nn.Linear(branch_dim, branch_dim), nn.ReLU())
        self.image_branch = ImageBranch(i_dim, hidden=64, out_dim=branch_dim, dropout=dropout)

        self.t_head = nn.Linear(branch_dim, 1)
        self.r_head = nn.Linear(branch_dim, 1)
        self.c_head = nn.Linear(branch_dim, 1)

        # Reliability log-weights for text / rating / consistency.
        # Image reliability enters through q_image * 1.0 (pretrained branch).
        self.w = nn.Parameter(torch.zeros(3))

        # Fused head input: [ht, hr, hc, hi, zt, zr, zc, zi, alpha(4)]
        in_dim = branch_dim * 4 + 4 + 4
        self.head = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

        # Buffers for Platt calibration of the frozen image branch logit.
        self.register_buffer("img_platt_a", torch.tensor(1.0))
        self.register_buffer("img_platt_b", torch.tensor(0.0))

        # Zero-init weights for inputs that are always 0 in YelpCHI training.
        with torch.no_grad():
            if len(zero_c_cols) > 0:
                idx = torch.tensor(list(zero_c_cols), dtype=torch.long)
                self.c_first.weight[:, idx] = 0.0
                # Keep them exactly zero throughout training.
                mask = torch.ones_like(self.c_first.weight)
                mask[:, idx] = 0.0
                self.register_buffer("c_weight_mask", mask)
            else:
                self.register_buffer("c_weight_mask", torch.ones_like(self.c_first.weight))
            # Image hidden/zi/alpha_col are unseen in YelpCHI training -> zero-init
            # so they cannot inject untrained noise at inference.
            b = branch_dim
            unseen_cols = list(range(3 * b, 4 * b))  # hi
            unseen_cols += [4 * b + 3]  # zi
            unseen_cols += [4 * b + 4 + 3]  # alpha image
            idx = torch.tensor(unseen_cols, dtype=torch.long)
            self.head[0].weight[:, idx] = 0.0
            hmask = torch.ones_like(self.head[0].weight)
            hmask[:, idx] = 0.0
            self.register_buffer("head_weight_mask", hmask)

    def forward(
        self,
        xt: torch.Tensor,
        xr: torch.Tensor,
        xc: torch.Tensor,
        xi: torch.Tensor,
        masks: torch.Tensor,
        quality: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        ht = self.t_enc(xt)
        hr = self.r_enc(xr)
        hc = self.c_enc(F.linear(xc, self.c_first.weight * self.c_weight_mask, self.c_first.bias))

        zi_raw, hi = self.image_branch(xi)
        img_mask = masks[:, 2]
        hi = hi * img_mask.unsqueeze(1)
        zi = (self.img_platt_a * zi_raw + self.img_platt_b) * img_mask

        zt = self.t_head(ht).squeeze(-1)
        zr = self.r_head(hr).squeeze(-1)
        zc = self.c_head(hc).squeeze(-1)

        wmod = F.softplus(self.w)
        # q columns: [text, rating, image, consistency]; w covers text/rating/consistency.
        # Image gate uses fixed weight 1.0 because q_image already includes r_img.
        raw = torch.stack(
            [
                quality[:, 0] * wmod[0],
                quality[:, 1] * wmod[1],
                quality[:, 3] * wmod[2],
                quality[:, 2] * 1.0,
            ],
            dim=1,
        )
        alpha = raw / raw.sum(dim=1, keepdim=True).clamp(min=1e-6)

        h_fused = torch.cat(
            [ht, hr, hc, hi, torch.stack([zt, zr, zc, zi], dim=1), alpha], dim=1
        )
        head_in = F.linear(h_fused, self.head[0].weight * self.head_weight_mask, self.head[0].bias)
        head_in = self.head[1](head_in)
        head_in = self.head[2](head_in)
        logit = self.head[3](head_in).squeeze(-1)

        residual = alpha[:, 0] * zt + alpha[:, 1] * zr + alpha[:, 2] * zc + alpha[:, 3] * zi
        out = logit + residual
        return out, {"zt": zt, "zr": zr, "zc": zc, "zi": zi, "alpha": alpha}
