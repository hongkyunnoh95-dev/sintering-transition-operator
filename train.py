"""Training entry point for the transition operator.

The same script runs both training stages. The main stage uses the data,
composition, vacuum, and bound losses (--w-ac 0 --w-ch 0). The final
residual-regularized stage warm-starts from the selected checkpoint and adds
the normalized Cahn-Hilliard and Allen-Cahn residual losses. See README for
the exact commands.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SinteringPairs, load_split, load_trajectory, C_MAX
from model import (TransitionUNet, pde_residuals, vacuum_penalty,
                   bound_penalty, masked_mse)


@torch.no_grad()
def rollout_metric(mdl, data_dir, tag, t_target=200.0, step=None):
    """Relative error of a composed rollout against the stored frame at t_target."""
    step = float(step if step is not None else mdl.dt_scale)
    arr, times, n_ch = load_trajectory(data_dir, tag)
    j = int(np.searchsorted(times, t_target))
    if j >= len(times):
        j = len(times) - 1
    f = np.asarray(arr[0]).astype(np.float32) / 255.0
    x = np.zeros((1, 1 + C_MAX, *f.shape[1:]), np.float32)
    x[0, :f.shape[0]] = f
    dev = next(mdl.parameters()).device
    state = torch.from_numpy(x).to(dev)
    t_cur = times[0]
    while times[j] - t_cur > 1e-6:
        d = min(step, times[j] - t_cur)
        state = mdl(state, torch.tensor([d], device=dev))
        state = torch.cat([state[:, :1], state[:, 1:].clamp(0, 1)], 1)
        t_cur += d
    gt = np.asarray(arr[j]).astype(np.float32) / 255.0
    st = state[0].float().cpu().numpy()
    rc = float(np.linalg.norm(st[0] - gt[0]) / max(np.linalg.norm(gt[0]), 1e-9))
    C = gt.shape[0] - 1
    re = float(np.linalg.norm(st[1:1 + C] - gt[1:])
               / max(np.linalg.norm(gt[1:]), 1e-9))
    return max(rc, re)


@torch.no_grad()
def pde_baseline(mdl, dl, dev, dt_max, n_batches=30):
    """Baseline residual magnitudes of the warm-start model on validation batches.

    The residual losses are normalized by these values, Eq. (19) of the paper.
    """
    mdl.eval()
    a, c, n = 0.0, 0.0, 0
    for k, (x, dt, y, chm) in enumerate(dl):
        if k >= n_batches:
            break
        x, dt, chm = x.to(dev), dt.to(dev), chm.to(dev)
        pred = mdl(x, dt)
        r2a, r2c, ns = pde_residuals(x.float(), pred.float(), dt.float(),
                                     chm.float(), dt_max)
        if ns > 0:
            a += float(r2a) * ns
            c += float(r2c) * ns
            n += ns
    if n == 0:
        raise RuntimeError("no pairs with dt <= dt_pde_max; "
                           "dt_pde_max must exceed the frame interval")
    return a / n, c / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gap-max-s", type=float, default=20.0)
    ap.add_argument("--w-semigroup", type=float, default=0.1)
    ap.add_argument("--w-vacuum", type=float, default=0.05)
    ap.add_argument("--w-bound", type=float, default=0.05)
    ap.add_argument("--w-ac", type=float, default=0.0,
                    help="Allen-Cahn residual weight (residual stage only)")
    ap.add_argument("--w-ch", type=float, default=0.0,
                    help="Cahn-Hilliard residual weight (residual stage only)")
    ap.add_argument("--r-ac0", type=float, default=None,
                    help="fixed residual normalization baseline")
    ap.add_argument("--r-ch0", type=float, default=None)
    ap.add_argument("--dt-pde-max", type=float, default=0.6,
                    help="maximum dt for residual pairs (frame interval 0.5)")
    ap.add_argument("--init", default=None, help="warm-start checkpoint")
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--rollout-every", type=int, default=10)
    ap.add_argument("--rollout-t", type=float, default=450.0)
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.ckpt, exist_ok=True)
    split = load_split(os.path.join(args.data, "split.json"))
    tr = SinteringPairs(args.data, split["train"], gap_max_s=args.gap_max_s,
                        seed=0, noise_std=args.noise_std)
    va = SinteringPairs(args.data, split["val"], gap_max_s=args.gap_max_s,
                        pairs_per_traj=64, seed=1)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True,
                       num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0)
    dl_va = DataLoader(va, batch_size=args.batch, num_workers=2)

    mdl = TransitionUNet(dt_scale=args.gap_max_s).to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location=dev)
        mdl.load_state_dict(ck0["model"])
        if "dt_scale" in ck0:
            mdl.dt_scale = float(ck0["dt_scale"])
        print(f"warm start: {args.init} (ep {ck0.get('ep', '?')}, "
              f"dt_scale {mdl.dt_scale})")
    n_par = sum(p.numel() for p in mdl.parameters())
    print(f"device {dev} | params {n_par / 1e6:.2f}M | "
          f"train {len(split['train'])} / val {len(split['val'])} traj")

    use_pde = (args.w_ac > 0 or args.w_ch > 0)
    r_ac0 = r_ch0 = 1.0
    if use_pde:
        if args.r_ac0 is not None and args.r_ch0 is not None:
            r_ac0, r_ch0 = args.r_ac0, args.r_ch0
        else:
            r_ac0, r_ch0 = pde_baseline(mdl, dl_va, dev, args.dt_pde_max)
        print(f"residual baseline: <r_AC^2> {r_ac0:.4e} | <r_CH^2> {r_ch0:.4e}")

    roll_tag = split["val"][0]
    rl0 = rollout_metric(mdl, args.data, roll_tag, args.rollout_t)
    print(f"rollout baseline: {rl0:.3f}", flush=True)
    torch.save(dict(model=mdl.state_dict(), ep=-1, roll=rl0,
                    dt_scale=mdl.dt_scale, r_ac0=r_ac0, r_ch0=r_ch0),
               os.path.join(args.ckpt, "best_roll.pt"))
    opt = torch.optim.Adam(mdl.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                     patience=40, min_lr=1e-5)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    best = math.inf
    best_roll = rl0
    hist = []

    for ep in range(args.epochs):
        mdl.train()
        tl = 0.0
        for x, dt, y, chm in dl_tr:
            x, dt, y, chm = x.to(dev), dt.to(dev), y.to(dev), chm.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev, enabled=(dev == "cuda")):
                pred = mdl(x, dt)
                loss = masked_mse(pred, y, chm)
                mid = mdl(x, dt * 0.5)
                comp = mdl(mid, dt * 0.5)
                loss = loss + args.w_semigroup * masked_mse(comp, y, chm)
                if args.w_vacuum > 0:
                    loss = loss + args.w_vacuum * (
                        vacuum_penalty(pred, x, chm)
                        + vacuum_penalty(comp, x, chm))
                if args.w_bound > 0:
                    loss = loss + args.w_bound * (
                        bound_penalty(pred) + bound_penalty(comp))
            if use_pde:
                # residuals in float32 outside autocast to avoid fp16 underflow
                r2a, r2c, ns = pde_residuals(x.float(), pred.float(),
                                             dt.float(), chm.float(),
                                             args.dt_pde_max)
                if ns > 0:
                    loss = loss + args.w_ac * r2a / r_ac0 \
                                + args.w_ch * r2c / r_ch0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tl += float(loss)
        tl /= len(dl_tr)

        mdl.eval()
        vl, va_a, va_c, va_n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for x, dt, y, chm in dl_va:
                x, dt, y, chm = (x.to(dev), dt.to(dev), y.to(dev), chm.to(dev))
                with torch.amp.autocast(dev, enabled=(dev == "cuda")):
                    pr = mdl(x, dt)
                    vl += float(masked_mse(pr, y, chm))
                if use_pde:
                    r2a, r2c, ns = pde_residuals(x.float(), pr.float(),
                                                 dt.float(), chm.float(),
                                                 args.dt_pde_max)
                    if ns > 0:
                        va_a += float(r2a) * ns
                        va_c += float(r2c) * ns
                        va_n += ns
        vl /= len(dl_va)
        rac = va_a / va_n if va_n else None
        rch = va_c / va_n if va_n else None
        sch.step(vl)
        if vl < best:
            best = vl
            torch.save(dict(model=mdl.state_dict(), ep=ep, val=vl,
                            dt_scale=mdl.dt_scale,
                            r_ac0=r_ac0, r_ch0=r_ch0),
                       os.path.join(args.ckpt, "best.pt"))
        rl = None
        if args.rollout_every > 0 and ep % args.rollout_every == 0:
            rl = rollout_metric(mdl, args.data, roll_tag, args.rollout_t)
            if rl < best_roll:
                best_roll = rl
                torch.save(dict(model=mdl.state_dict(), ep=ep, val=vl,
                                roll=rl, dt_scale=mdl.dt_scale,
                                r_ac0=r_ac0, r_ch0=r_ch0),
                           os.path.join(args.ckpt, "best_roll.pt"))
        hist.append(dict(ep=ep, train=tl, val=vl, roll=rl,
                         r_ac=rac, r_ch=rch,
                         lr=opt.param_groups[0]["lr"]))
        ptxt = ""
        if use_pde and rac is not None:
            ptxt = (f" | rAC {rac:.3e} ({rac / r_ac0:.2f}x)"
                    f" | rCH {rch:.3e} ({rch / r_ch0:.2f}x)")
        rtxt = f" | roll {rl:.3f}" if rl is not None else ""
        print(f"ep {ep:4d} | train {tl:.3e} | val {vl:.3e} | "
              f"lr {opt.param_groups[0]['lr']:.1e}{ptxt}{rtxt}", flush=True)
        json.dump(hist, open(os.path.join(args.ckpt, "hist.json"), "w"))


if __name__ == "__main__":
    main()
