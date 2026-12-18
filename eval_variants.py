"""Comparison of model variants on the model-selection monitoring set (Table 1).

Variants: the proposed conservative operator with the full post-processing P,
the direct-density model without P (order parameters clipped only), and the
direct-density model with P. Reference event times are computed from the
stored extended trajectories with the same conventions as the other
evaluation scripts. Censored predictions enter the timing median with a
conservative horizon-end offset.
"""
import csv
import json
import os
import time

import numpy as np
import torch

import rollout as L
from dataset import C_MAX, load_trajectory
from model_direct import TransitionUNetDirect

CKPT_PROPOSED = "checkpoints/operator.pt"
CKPT_DIRECT = "checkpoints/direct.pt"
MONITOR_TAGS = "data/monitor_tags.json"
EXT_DIR = "dataset_ext"
STEP, CAP = 10.0, 1200.0

dev = "cuda" if torch.cuda.is_available() else "cpu"
tags = sorted(json.load(open(MONITOR_TAGS)))
print(f"monitoring set n = {len(tags)}", flush=True)


def load_direct(path):
    m = TransitionUNetDirect().to(dev)
    ck = torch.load(path, map_location=dev)
    m.load_state_dict(ck["model"])
    m.dt_scale = float(ck.get("dt_scale", 50.0))
    m.eval()
    return m, ck


mdl_P, ck_P = L.load_model(CKPT_PROPOSED, dev)
mdl_D, ck_D = load_direct(CKPT_DIRECT)
print(f"proposed ep {ck_P.get('ep', '?')} | direct ep {ck_D.get('ep', '?')}",
      flush=True)


def post_eta_only(s, m0):
    """Order-parameter clipping only (no mass restoration)."""
    return torch.cat([s[:, :1], s[:, 1:].clamp(0, 1)], 1)


def post_full(s, m0):
    """Full post-processing P: clip to [0, 1], rescale density to restore m0."""
    r = s[:, :1].clamp(0, 1)
    r = r * (m0 / r.sum().clamp_min(1e-6))
    return torch.cat([r, s[:, 1:].clamp(0, 1)], 1)


VARIANTS = [("Proposed", mdl_P, post_full),
            ("Direct", mdl_D, post_eta_only),
            ("Direct+proj", mdl_D, post_full)]

# reference event times from the stored extended trajectories
REF_SC, REF_N3 = {}, {}
for tag in tags:
    arr, times, _ = load_trajectory(EXT_DIR, tag)
    rts, rng = L.ref_events(arr, np.asarray(times, float),
                            t_max=min(CAP, float(times[-1])))
    REF_SC[tag] = L.first_time(rts, rng, 1)
    REF_N3[tag] = L.first_time(rts, rng, 3)
n_ref = sum(np.isfinite(v) for v in REF_SC.values())
print(f"reference t_sc observed for {n_ref}/{len(tags)} configurations", flush=True)


def run_variant(mdl, post):
    rows = []
    for tag in tags:
        arr, times, _ = load_trajectory(EXT_DIR, tag)
        times = np.asarray(times, float)
        ridx = {round(float(t), 3): i for i, t in enumerate(times)}
        t_gt = float(times[-1])
        f0 = np.asarray(arr[0]).astype(np.float32) / 255.0
        x = np.zeros((1, 1 + C_MAX, *f0.shape[1:]), np.float32)
        x[0, :f0.shape[0]] = f0
        s = torch.from_numpy(x).to(dev)
        tsc = tn3 = np.nan
        m0 = float(f0[0].sum())
        m0_t = torch.tensor(m0, device=dev)
        mmax, rmin, rmax = 0.0, 1.0, 0.0
        er = []
        with torch.no_grad():
            for tt in np.arange(STEP, CAP + 1e-6, STEP):
                s = post(mdl(s, torch.tensor([STEP], device=dev)), m0_t)
                sc = s[0].float().cpu().numpy()
                ng = L.grain_count(sc[0], sc[1:])
                if np.isnan(tn3) and ng <= 3:
                    tn3 = float(tt)
                mmax = max(mmax, abs(float(sc[0].sum()) / m0 - 1.0))
                rmin = min(rmin, float(sc[0].min()))
                rmax = max(rmax, float(sc[0].max()))
                key = round(float(tt), 3)
                if key in ridx and tt <= t_gt + 1e-9:
                    g = np.asarray(arr[ridx[key]]).astype(np.float32) / 255.0
                    er.append(float(np.linalg.norm(sc[0] - g[0])
                                    / max(np.linalg.norm(g[0]), 1e-12)))
                if ng <= 1:
                    tsc = float(tt)
                    break
        ref_sc = REF_SC[tag]
        if np.isfinite(tsc):
            d_sc, cens = tsc - ref_sc, False
        else:
            d_sc, cens = CAP + STEP - ref_sc, True
        r3 = REF_N3[tag]
        d_n3 = None if not np.isfinite(r3) else \
            ((tn3 - r3) if np.isfinite(tn3) else (CAP + STEP - r3))
        rows.append(dict(tag=tag, d_sc=d_sc, cens=cens, d_n3=d_n3,
                         eps=np.mean(er) if er else np.nan,
                         mdrift=mmax, rmin=rmin, rmax=rmax))
    return rows


print(f"\n{'variant':>12} | {'|dt_sc| med':>10} {'cens':>4} | {'eps':>7} | "
      f"{'mass drift max':>14} | {'rho range':>16}", flush=True)
ALL = {}
for name, mdl, post in VARIANTS:
    t0 = time.time()
    R = run_variant(mdl, post)
    ALL[name] = R
    asc = np.abs([r["d_sc"] for r in R])
    md = np.array([r["mdrift"] for r in R])
    print(f"{name:>12} | {np.median(asc):10.0f} {sum(r['cens'] for r in R):4d} | "
          f"{np.nanmedian([r['eps'] for r in R]):7.3f} | "
          f"{md.max():14.2e} | "
          f"[{min(r['rmin'] for r in R):+.3f}, {max(r['rmax'] for r in R):.3f}]"
          f"  ({time.time() - t0:.0f}s)", flush=True)

with open("variants_percase.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "tag", "d_sc", "cens", "d_n3", "eps",
                "mdrift", "rmin", "rmax"])
    for name, _, _ in VARIANTS:
        for r in ALL[name]:
            w.writerow([name, r["tag"], r["d_sc"], int(r["cens"]), r["d_n3"],
                        r["eps"], r["mdrift"], r["rmin"], r["rmax"]])
print("saved: variants_percase.csv", flush=True)
