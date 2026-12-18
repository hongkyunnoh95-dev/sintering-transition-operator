"""Transition operator architecture, phase-field residuals, and training losses."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import C_MAX

FEAT = 48
N_FOURIER = 6
DT_SCALE = 20.0  # overridden by --gap-max-s at training and by the checkpoint at inference


def pconv(cin, cout, k=3):
    return nn.Conv2d(cin, cout, k, padding=0)


def periodic_pad(x, p=1):
    return F.pad(x, (p, p, p, p), mode="circular")


class FiLM(nn.Module):
    """Feature-wise linear modulation conditioned on the time increment."""

    def __init__(self, cond_dim, ch):
        super().__init__()
        self.fc = nn.Linear(cond_dim, 2 * ch)

    def forward(self, h, cond):
        gb = self.fc(cond)[:, :, None, None]
        g, b = gb.chunk(2, dim=1)
        return h * (1 + g) + b


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.c1 = pconv(cin, cout)
        self.c2 = pconv(cout, cout)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.film = FiLM(cond_dim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.c1(periodic_pad(x))
        h = F.silu(self.film(self.norm1(h), cond))
        h = self.c2(periodic_pad(h))
        h = self.norm2(h)
        return F.silu(h + self.skip(x))


class TransitionUNet(nn.Module):
    """Conditional residual U-Net.

    Input (B, 1 + C_MAX + 1, H, W): density, zero-padded order parameters,
    and the time increment broadcast over the grid. The density update is the
    discrete divergence of a predicted flux, so total mass is conserved under
    periodic boundary conditions. Order parameters are updated by predicted
    increments.
    """

    def __init__(self, n_eta=C_MAX, feat=FEAT, dt_scale=DT_SCALE):
        super().__init__()
        self.dt_scale = float(dt_scale)
        cond_dim = 2 * N_FOURIER + 1
        cin = 1 + n_eta + 1
        self.enc1 = ResBlock(cin, feat, cond_dim)
        self.enc2 = ResBlock(feat, feat * 2, cond_dim)
        self.enc3 = ResBlock(feat * 2, feat * 4, cond_dim)
        self.mid = ResBlock(feat * 4, feat * 4, cond_dim)
        self.dec3 = ResBlock(feat * 4 + feat * 4, feat * 2, cond_dim)
        self.dec2 = ResBlock(feat * 2 + feat * 2, feat, cond_dim)
        self.dec1 = ResBlock(feat + feat, feat, cond_dim)
        self.head_flux = nn.Conv2d(feat, 2, 1)
        self.head_eta = nn.Conv2d(feat, n_eta, 1)
        self.pool = nn.AvgPool2d(2)

    @staticmethod
    def cond_embed(dtn):
        k = 2.0 ** torch.arange(N_FOURIER, device=dtn.device)
        ang = dtn[:, None] * k[None, :]
        return torch.cat([dtn[:, None], torch.sin(ang), torch.cos(ang)], 1)

    @staticmethod
    def divergence(J):
        """Centered-difference divergence with periodic indices (unit grid spacing)."""
        Jx, Jy = J[:, 0], J[:, 1]
        dJx = (torch.roll(Jx, -1, -1) - torch.roll(Jx, 1, -1)) * 0.5
        dJy = (torch.roll(Jy, -1, -2) - torch.roll(Jy, 1, -2)) * 0.5
        return dJx + dJy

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
        rho = x[:, :1] + self.divergence(self.head_flux(d1)).unsqueeze(1)
        eta = x[:, 1:1 + C_MAX] + self.head_eta(d1)
        return torch.cat([rho, eta], 1)


# ---------------------------------------------------------------------------
# Phase-field residuals for the residual-regularized training stage.
# Constants follow Supplementary Table 1 of the paper.
# ---------------------------------------------------------------------------
P_A = 16.0
P_B = 1.0
P_KRHO = 10.0
P_KETA = 1.0
P_DVOL = 0.115
P_DGB = 40.0 * P_DVOL
P_DSURF = 400.0 * P_DVOL
P_DVAP = 0.05 * P_DVOL
P_L = 2.5 * P_DGB
P_DX = 0.5  # grid spacing (model length units)


def _lap(u):
    """Five-point Laplacian with periodic boundaries."""
    return (torch.roll(u, 1, -1) + torch.roll(u, -1, -1)
            + torch.roll(u, 1, -2) + torch.roll(u, -1, -2) - 4.0 * u) / (P_DX ** 2)


def _div_M_grad(mu, M):
    """Conservative face-centered discretization of div(M grad mu)."""
    Jx = 0.5 * (M + torch.roll(M, -1, -1)) * (torch.roll(mu, -1, -1) - mu) / P_DX
    Jy = 0.5 * (M + torch.roll(M, -1, -2)) * (torch.roll(mu, -1, -2) - mu) / P_DX
    return (Jx - torch.roll(Jx, 1, -1)) / P_DX + (Jy - torch.roll(Jy, 1, -2)) / P_DX


def _mobility(rho, S1, S2):
    """Effective mobility M, Eq. (9) of the paper, with the solver prefactor."""
    phi = rho ** 3 * (10.0 - 15.0 * rho + 6.0 * rho ** 2)
    gb = S1 * S1 - S2  # sum over pairs eta_a * eta_a'
    core = (P_DVOL * phi + P_DVAP * (1.0 - phi)
            + P_DSURF * rho ** 2 * (1.0 - rho) ** 2 + P_DGB * gb)
    return 3.0 * torch.clamp(core, min=P_DVAP)


def pde_residuals(x, pred, dt, chmask, dt_max):
    """Mean squared Cahn-Hilliard and Allen-Cahn residuals, Eq. (19) of the paper.

    Applied only to pairs with dt <= dt_max. Padded channels are excluded and
    the rigid-body advection terms are omitted. Spatial terms are evaluated at
    the midpoint state with centered differences and periodic boundaries.
    Returns (r2_ac, r2_ch, n_selected).
    """
    sel = dt <= dt_max
    n_sel = int(sel.sum())
    if n_sel == 0:
        z = x.sum() * 0.0
        return z, z, 0
    x, p = x[sel], pred[sel]
    dts = dt[sel].view(-1, 1, 1, 1)
    cm = chmask[sel][:, 1:1 + C_MAX, None, None]

    rho0, eta0 = x[:, 0], x[:, 1:1 + C_MAX] * cm
    rho1, eta1 = p[:, 0], p[:, 1:1 + C_MAX] * cm
    rho_m = 0.5 * (rho0 + rho1)
    eta_m = 0.5 * (eta0 + eta1)
    S1 = eta_m.sum(1)
    S2 = (eta_m ** 2).sum(1)
    S3 = (eta_m ** 3).sum(1)

    # Allen-Cahn: deta/dt = -L (df/deta - k_eta lap eta)
    dfdeta = 12.0 * P_B * ((1.0 - rho_m)[:, None] * eta_m
                           - (2.0 - rho_m)[:, None] * eta_m ** 2
                           + S2[:, None] * eta_m)
    rhs_ac = -P_L * (dfdeta - P_KETA * _lap(eta_m))
    r_ac = (eta1 - eta0) / dts - rhs_ac
    r_ac = r_ac * cm
    r2_ac = (r_ac ** 2).sum() / (cm.sum() * x.shape[-1] * x.shape[-2])

    # Cahn-Hilliard: drho/dt = div(M grad mu), mu = df/drho - k_rho lap rho
    dfdrho = (2.0 * P_A * rho_m * (1.0 - rho_m) * (1.0 - 2.0 * rho_m)
              + P_B * (2.0 * rho_m - 6.0 * S2 + 4.0 * S3))
    mu = dfdrho - P_KRHO * _lap(rho_m)
    M = _mobility(rho_m, S1, S2)
    r_ch = (rho1 - rho0) / dts[:, 0] - _div_M_grad(mu, M)
    r2_ch = (r_ch ** 2).mean()
    return r2_ac, r2_ch, n_sel


# --------------------------------------------------------------------- losses
def vacuum_penalty(pred, x, chmask):
    """Penalize predicted values far from material present in the input, Eq. (16)."""
    with torch.no_grad():
        far_vac = (F.max_pool2d(x[:, :1], 9, stride=1, padding=4) < 0.02)
    if not far_vac.any():
        return pred.sum() * 0.0
    w = chmask[:, :, None, None]
    dev2 = (pred * w) ** 2
    return dev2[far_vac.expand_as(dev2)].mean()


def bound_penalty(pred):
    """Penalize density values outside [0, 1], Eq. (17)."""
    rho = pred[:, 0]
    return (F.relu(-rho) ** 2 + F.relu(rho - 1.0) ** 2).mean()


def masked_mse(pred, target, chmask):
    err = (pred - target) ** 2
    w = chmask[:, :, None, None]
    return (err * w).sum() / (w.sum() * err.shape[-1] * err.shape[-2])
