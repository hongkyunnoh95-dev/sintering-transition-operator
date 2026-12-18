"""Direct-density model variant used in the Table 1 comparison.

Identical architecture except that the density head predicts an unconstrained
increment instead of a flux, so total mass is not conserved by construction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import TransitionUNet
from dataset import C_MAX


class TransitionUNetDirect(TransitionUNet):
    def __init__(self, n_eta=C_MAX, feat=None, dt_scale=None):
        kw = {}
        if feat is not None:
            kw["feat"] = feat
        if dt_scale is not None:
            kw["dt_scale"] = dt_scale
        super().__init__(n_eta=n_eta, **kw)
        f = self.head_eta.in_channels
        del self.head_flux
        self.head_rho = nn.Conv2d(f, 1, 1)  # direct density increment

    def forward(self, x, dt):
        dtn = dt.to(dtype=x.dtype, device=x.device) / self.dt_scale
        cond = self.cond_embed(dtn)
        B, _, H, W = x.shape
        dt_map = dtn.view(B, 1, 1, 1).expand(B, 1, H, W)
        x = torch.cat([x, dt_map], 1)
        e1 = self.enc1(x, cond)
        e2 = self.enc2(self.pool(e1), cond)
        e3 = self.enc3(self.pool(e2), cond)
        m = self.mid(self.pool(e3), cond)
        d3 = self.dec3(torch.cat([F.interpolate(m, scale_factor=2), e3], 1), cond)
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2), e2], 1), cond)
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2), e1], 1), cond)
        rho = x[:, :1] + self.head_rho(d1)
        eta = x[:, 1:1 + C_MAX] + self.head_eta(d1)
        return torch.cat([rho, eta], 1)
