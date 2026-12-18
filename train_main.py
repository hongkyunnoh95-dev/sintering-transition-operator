"""Main training stage: event-weighted pairs over the full-horizon trajectories.

Trains the operator from random initialization on transition pairs sampled
from the merged (base + extended) training trajectories, with grain-
consumption events over-represented at probability p_event. Every
tsc-every epochs the model is rolled out on the model-selection monitoring
set and scored by the median absolute single-crystallization-time offset,
with predictions that do not attain the single-crystal state assigned a
horizon-end offset. The checkpoint minimizing this score is saved as
best_sel.pt and initializes the residual-regularized stage (train.py).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import rollout as L
from dataset import (SinteringPairs, EventWeightedPairs, load_split,
                     load_trajectory, load_trajectory_merged, C_MAX)
from model import TransitionUNet, masked_mse, vacuum_penalty, bound_penalty


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--ext", default="dataset_ext")
    ap.add_argument("--train-tags", default="data/train_tags.json")
    ap.add_argument("--events", default="data/events.json")
    ap.add_argument("--monitor-tags", default="data/monitor_tags.json")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gap-max-s", type=float, default=50.0)
    ap.add_argument("--p-event", type=float, default=0.5)
    ap.add_argument("--pairs-per-traj", type=int, default=256)
    ap.add_argument("--w-semigroup", type=float, default=0.1)
    ap.add_argument("--w-vacuum", type=float, default=0.05)
    ap.add_argument("--w-bound", type=float, default=0.05)
    ap.add_argument("--noise-std", type=float, default=0.01)
    ap.add_argument("--tsc-every", type=int, default=15)
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--t-roll", type=float, default=1200.0)
    ap.add_argument("--ckpt", default="ckpt_main")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


@torch.no_grad()
def eval_tsc(mdl, tags, ref_sc, ext_dir, step, t_roll, dev):
    """Horizon-penalized |t_sc| offsets on the monitoring set."""
    out = {}
    mdl.eval()
    for tag in tags:
        arr, times, _ = load_trajectory(ext_dir, tag)
        f0 = np.asarray(arr[0]).astype(np.float32) / 255.0
        x = np.zeros((1, 1 + C_MAX, *f0.shape[1:]), np.float32)
        x[0, :f0.shape[0]] = f0
        s = torch.from_numpy(x).to(dev)
        m0 = s[:, :1].sum(dim=(1, 2, 3), keepdim=True)
        tsc = np.nan
        for tt in np.arange(step, t_roll + 1e-6, step):
            s = mdl(s, torch.tensor([step], device=dev))
            s = L.project_state(s, m0)
            sc = s[0].float().cpu().numpy()
            if L.grain_count(sc[0], sc[1:]) <= 1:
                tsc = float(tt)
                break
        out[tag] = (tsc - ref_sc[tag]) if np.isfinite(tsc) \
            else (t_roll + step - ref_sc[tag])
    return out


def tsc_stats(d):
    a = np.abs(list(d.values()))
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return dict(med=float(med), q1=float(q1), q3=float(q3), n=len(a))


def main():
    args = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.ckpt, exist_ok=True)

    tags_j = json.load(open(args.train_tags))
    train_tags = (tags_j if isinstance(tags_j, list)
                  else sum((v for v in tags_j.values()), []))
    events_j = json.load(open(args.events))
    events = {t: v["events"] if isinstance(v, dict) else v
              for t, v in events_j.items()}
    hold = sorted(json.load(open(args.monitor_tags)))
    split = load_split(os.path.join(args.data, "split.json"))

    cases = []
    for t in sorted(train_tags):
        arr, times = load_trajectory_merged(args.data, args.ext, t)
        cases.append((t, arr, times))
    tr = EventWeightedPairs(cases, events, gap_max_s=args.gap_max_s,
                            pairs_per_traj=args.pairs_per_traj,
                            p_event=args.p_event, seed=0,
                            noise_std=args.noise_std)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True,
                       num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0)
    va = SinteringPairs(args.data, sorted(split["val"]),
                        gap_max_s=args.gap_max_s, pairs_per_traj=64, seed=1)
    dl_va = DataLoader(va, batch_size=args.batch, num_workers=2)
    print(f"train {len(cases)} traj | hold {len(hold)} | gap {args.gap_max_s}"
          f" | p_event {args.p_event} | pairs/ep {len(tr)}", flush=True)

    # reference single-crystallization times of the monitoring set
    ref_sc = {}
    for tag in hold:
        arr, times, _ = load_trajectory(args.ext, tag)
        rts, rng = L.ref_events(arr, np.asarray(times, float),
                                t_max=min(args.t_roll, float(times[-1])))
        ref_sc[tag] = L.first_time(rts, rng, 1)
    assert all(np.isfinite(v) for v in ref_sc.values()), \
        "monitoring tags must have an observed reference t_sc"

    mdl = TransitionUNet(dt_scale=args.gap_max_s).to(dev)
    print(f"scratch init | dt_scale {mdl.dt_scale} | params "
          f"{sum(p.numel() for p in mdl.parameters()) / 1e6:.2f}M", flush=True)

    opt = torch.optim.Adam(mdl.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                     patience=20, min_lr=2e-5)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    best_v, best_sel, hist, ep0 = math.inf, math.inf, [], 0
    last_path = os.path.join(args.ckpt, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev)
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if "sch" in ck:
            sch.load_state_dict(ck["sch"])
        scaler.load_state_dict(ck["scaler"])
        best_v, best_sel, hist, ep0 = (ck["best_v"], ck["best_sel"],
                                       ck["hist"], ck["ep"] + 1)
        print(f"resume from ep {ep0}", flush=True)

    def save_last(ep):
        torch.save(dict(model=mdl.state_dict(), opt=opt.state_dict(),
                        sch=sch.state_dict(), scaler=scaler.state_dict(),
                        ep=ep, best_v=best_v, best_sel=best_sel, hist=hist),
                   last_path)

    for ep in range(ep0, args.epochs):
        mdl.train()
        tl = 0.0
        t_ep = time.time()
        for x, dt, y, chm in dl_tr:
            x, dt, y, chm = x.to(dev), dt.to(dev), y.to(dev), chm.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev, enabled=(dev == "cuda")):
                pred = mdl(x, dt)
                loss = masked_mse(pred, y, chm)
                mid = mdl(x, dt * 0.5)
                comp = mdl(mid, dt * 0.5)
                loss = loss + args.w_semigroup * masked_mse(comp, y, chm)
                loss = loss + args.w_vacuum * (vacuum_penalty(pred, x, chm)
                                               + vacuum_penalty(comp, x, chm))
                loss = loss + args.w_bound * (bound_penalty(pred)
                                              + bound_penalty(comp))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tl += float(loss)
        tl /= len(dl_tr)

        mdl.eval()
        vl = 0.0
        with torch.no_grad(), torch.amp.autocast(dev, enabled=(dev == "cuda")):
            for x, dt, y, chm in dl_va:
                x, dt, y, chm = x.to(dev), dt.to(dev), y.to(dev), chm.to(dev)
                vl += float(masked_mse(mdl(x, dt), y, chm))
        vl /= len(dl_va)
        sch.step(vl)
        if vl < best_v:
            best_v = vl
            torch.save(dict(model=mdl.state_dict(), ep=ep, val=vl,
                            dt_scale=mdl.dt_scale),
                       os.path.join(args.ckpt, "best_val.pt"))
        row = dict(ep=ep, train=tl, val=vl)

        if ep % args.tsc_every == 0 or ep == args.epochs - 1:
            d = eval_tsc(mdl, hold, ref_sc, args.ext, args.step,
                         args.t_roll, dev)
            st = tsc_stats(d)
            row.update(tsc=st)
            sel = ""
            if st["med"] < best_sel:
                best_sel = st["med"]
                sel = " *sel"
                torch.save(dict(model=mdl.state_dict(), ep=ep, val=vl,
                                tsc=st, dt_scale=mdl.dt_scale),
                           os.path.join(args.ckpt, "best_sel.pt"))
            print(f"ep {ep:4d} | train {tl:.3e} | val {vl:.3e} | "
                  f"|dt_sc| med {st['med']:.0f} IQR [{st['q1']:.0f}, {st['q3']:.0f}]"
                  f" | lr {opt.param_groups[0]['lr']:.1e}{sel}"
                  f" | {time.time() - t_ep:.0f}s", flush=True)
            save_last(ep)
        elif ep % 5 == 0:
            print(f"ep {ep:4d} | train {tl:.3e} | val {vl:.3e} | "
                  f"lr {opt.param_groups[0]['lr']:.1e}"
                  f" | {time.time() - t_ep:.0f}s", flush=True)
            save_last(ep)
        hist.append(row)
        json.dump(hist, open(os.path.join(args.ckpt, "hist.json"), "w"))


if __name__ == "__main__":
    main()
