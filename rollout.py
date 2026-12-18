"""Shared utilities for rollout, event extraction, and evaluation metrics."""
import hashlib
import platform

import numpy as np
import torch
from scipy.ndimage import label as _label

from model import TransitionUNet
from dataset import C_MAX

SOLID_THR = 0.5
ETA_THR = 0.5
A_MIN = 20     # minimum grain area for counting (grid cells)
A_DIS = 30     # per-grain consumption threshold (grid cells)
DX = 0.5       # grid spacing (model length units)

# Free-energy constants of the reference model, Eq. (4) of the paper.
FE_A, FE_B, FE_KC, FE_KE = 16.0, 1.0, 10.0, 1.0


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_info(args, ck, ckpt_path):
    """Metadata recorded with each evaluation run."""
    return dict(
        ckpt=ckpt_path,
        ckpt_md5=md5(ckpt_path),
        ckpt_ep=ck.get("ep"),
        dt_scale=float(ck.get("dt_scale", float("nan"))),
        args={k: str(v) for k, v in vars(args).items()},
        host=platform.node(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
    )


def load_model(ckpt_path, dev):
    mdl = TransitionUNet().to(dev)
    ck = torch.load(ckpt_path, map_location=dev)
    mdl.load_state_dict(ck["model"])
    mdl.dt_scale = float(ck.get("dt_scale", mdl.dt_scale))
    mdl.eval()
    return mdl, ck


def to_float01(frame):
    fr = np.asarray(frame, dtype=np.float32)
    if fr.max() > 1.5:
        fr = fr / 255.0
    return fr


def to_input(frame, dev):
    """Zero-pad a stored frame (C_stored, H, W) to (1, 1 + C_MAX, H, W)."""
    fr = to_float01(frame)
    full = np.zeros((1 + C_MAX, *fr.shape[1:]), np.float32)
    full[: fr.shape[0]] = fr
    return torch.from_numpy(full).unsqueeze(0).to(dev)


def plabel_count(mask, a_min=None):
    """Number of connected components with area >= a_min, with periodic boundaries."""
    if a_min is None:
        a_min = A_MIN
    lab, n = _label(mask)
    if n == 0:
        return 0
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in zip(lab[0, :], lab[-1, :]):
        if a and b:
            union(int(a), int(b))
    for a, b in zip(lab[:, 0], lab[:, -1]):
        if a and b:
            union(int(a), int(b))
    cnt = np.bincount(lab.ravel(), minlength=n + 1)
    area = {}
    for i in range(1, n + 1):
        r = find(i)
        area[r] = area.get(r, 0) + int(cnt[i])
    return int(sum(1 for v in area.values() if v >= a_min))


def grain_count(con, eta):
    """Grain count N_g: periodic connected components summed over order-parameter channels."""
    solid = con > SOLID_THR
    return sum(plabel_count(solid & (eta[i] > ETA_THR)) for i in range(eta.shape[0]))


def grain_count_state(state):
    """state: (C, H, W) with channel 0 the density field."""
    return grain_count(state[0], state[1:])


def free_energy(con, etas):
    """Discrete evaluation of the total free energy, Eq. (4) of the paper."""
    con = con.astype(np.float64)
    etas = etas.astype(np.float64)
    s2 = (etas ** 2).sum(0)
    s3 = (etas ** 3).sum(0)
    bulk = (FE_A * con ** 2 * (1 - con) ** 2
            + FE_B * (con ** 2 + 6 * (1 - con) * s2 - 4 * (2 - con) * s3 + 3 * s2 ** 2))

    def g2(f):
        gx = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * DX)
        gy = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * DX)
        return gx ** 2 + gy ** 2

    grad = 0.5 * FE_KC * g2(con) + 0.5 * FE_KE * sum(g2(etas[c]) for c in range(etas.shape[0]))
    return float((bulk + grad).sum()) * DX * DX


def first_time(times, ng, target):
    """First time at which ng <= target. Returns nan if not attained (right-censored)."""
    for t, n in zip(times, ng):
        if n <= target:
            return float(t)
    return float("nan")


def ref_events(arr, times, stride_t=2.5, t_max=None):
    """N_g(t) from stored reference frames, subsampled at stride_t with the final frame included."""
    times = np.asarray(times, dtype=float)
    sel = [0]
    t_next = times[0] + stride_t
    for i in range(1, len(times)):
        if times[i] >= t_next - 1e-9:
            sel.append(i)
            t_next = times[i] + stride_t
    if sel[-1] != len(times) - 1:
        sel.append(len(times) - 1)
    ts, ngs = [], []
    for i in sel:
        t = times[i]
        if t_max is not None and t > t_max + 1e-9:
            break
        fr = to_float01(arr[i])
        ts.append(float(t))
        ngs.append(grain_count(fr[0], fr[1:]))
    return np.asarray(ts), np.asarray(ngs, dtype=int)


def clamp_eta(u):
    """Clip order-parameter channels to [0, 1], leaving the density unchanged.

    Used by the model variants evaluated without the full post-processing P.
    """
    return torch.cat([u[:, :1], u[:, 1:].clamp(0, 1)], 1)


def project_state(u, m0):
    """Post-processing P, Eq. (20): clip all fields to [0, 1], then rescale the density to restore m0."""
    r = u[:, :1].clamp(0, 1)
    sm = r.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    r = r * (m0 / sm)
    return torch.cat([r, u[:, 1:].clamp(0, 1)], 1)


@torch.no_grad()
def rollout(mdl, u0, dt, t_end, dev, cb=None, t0=0.0, stop_fn=None, project=True):
    """Compose fixed-increment transitions from u0 up to t_end.

    Each transition is followed by project_state (clamp_eta if project=False).
    cb(t, state) is called after every step. stop_fn(t, state) -> True stops early.
    Returns (state, t, status) with status in {"ok", "nonfinite", "stopped"}.
    """
    u = u0
    m0 = u0[:, :1].sum(dim=(1, 2, 3), keepdim=True)
    t = float(t0)
    if cb:
        cb(t, u[0].detach().cpu().numpy())
    while t < t_end - 1e-9:
        step = min(dt, t_end - t)
        u = mdl(u, torch.tensor([step], device=dev))
        u = project_state(u, m0) if project else clamp_eta(u)
        t += step
        state = u[0].detach().cpu().numpy()
        if not np.isfinite(state).all():
            if cb:
                cb(t, state)
            return u, t, "nonfinite"
        if cb:
            cb(t, state)
        if stop_fn is not None and stop_fn(t, state):
            return u, t, "stopped"
    return u, t, "ok"
