"""Evaluation on the independent held-out test set (Delta t = 10, horizon t = 1200).

Reproduces the held-out test statistics reported in the paper: attainment
classification, matched single-crystallization timing errors, field errors,
and physical-consistency checks.
"""
import csv
import json
import os
import time

import numpy as np
import torch

import rollout as L
from dataset import load_trajectory

CKPT = "checkpoints/operator.pt"
DATA, EXT = "dataset", "dataset_ext"
TEST_TAGS = "data/test_tags.json"
STEP, CAP = 10.0, 1200.0
OUT = "results_test"

# The stored reference extension of n14_s17 was found to be corrupted
# (spliced from a different configuration) and is excluded, leaving the
# 22 test configurations reported in the paper.
EXCLUDE = {"n14_s17"}

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "series"), exist_ok=True)

tags = sorted(t for t in json.load(open(TEST_TAGS)) if t not in EXCLUDE)
assert len(tags) == 22, f"expected 22 test configurations, got {len(tags)}"

mdl, ck = L.load_model(CKPT, dev)
print(f"ckpt {CKPT} (ep {ck.get('ep')}) | step {STEP} cap {CAP} | n {len(tags)}",
      flush=True)


def load_ref(tag):
    """Merge base and extended reference trajectories when both exist."""
    try:
        arr, times, _ = load_trajectory(DATA, tag)
    except FileNotFoundError:
        arr, times, _ = load_trajectory(EXT, tag)
        return arr, np.asarray(times, float), "ext-only"
    times = np.asarray(times, float)
    try:
        arr2, times2, _ = load_trajectory(EXT, tag)
        times2 = np.asarray(times2, float)
    except Exception:
        return arr, times, "no-ext"
    if times2[0] <= times[-1] + 1e-9 and times2[-1] >= times[-1] - 1e-9:
        return arr2, times2, "full-ext"
    return (np.concatenate([np.asarray(arr), np.asarray(arr2)]),
            np.concatenate([times, times2]), "concat")


rows = []
for tag in tags:
    t0 = time.time()
    ref, rtimes, note = load_ref(tag)
    ref_end = float(rtimes[-1])
    rts, rng = L.ref_events(ref, rtimes, t_max=min(CAP, ref_end))
    tsc_r = L.first_time(rts, rng, 1)
    tn3_r = L.first_time(rts, rng, 3)

    u0 = L.to_input(ref[0], dev)
    m0 = float(L.to_float01(ref[0])[0].sum())
    rec = dict(t=[], eps=[], ng=[], mass=[], rmin=[], rmax=[], fe=[])
    ridx = {round(float(t), 3): i for i, t in enumerate(rtimes)}

    def cb(t, st):
        rec["t"].append(t)
        rec["ng"].append(L.grain_count(st[0], st[1:]))
        rec["mass"].append(float(st[0].sum()))
        rec["rmin"].append(float(st[0].min()))
        rec["rmax"].append(float(st[0].max()))
        rec["fe"].append(L.free_energy(st[0], st[1:]))
        key = round(float(t), 3)
        if key in ridx and t <= ref_end + 1e-9:
            g = L.to_float01(ref[ridx[key]])[0]
            rec["eps"].append(float(np.linalg.norm(st[0] - g)
                                    / max(np.linalg.norm(g), 1e-12)))
        else:
            rec["eps"].append(np.nan)

    _, t_last, status = L.rollout(mdl, u0, STEP, CAP, dev, cb=cb)

    t = np.asarray(rec["t"])
    ng = np.asarray(rec["ng"])
    eps = np.asarray(rec["eps"])
    mass = np.asarray(rec["mass"])
    fe = np.asarray(rec["fe"])
    tsc_p = L.first_time(t, ng, 1)
    tn3_p = L.first_time(t, ng, 3)
    mle = (t <= 500 + 1e-9) & np.isfinite(eps)
    mgt = (t > 500 + 1e-9) & np.isfinite(eps)
    drift = float(np.nanmax(np.abs(mass - m0) / m0))
    dF = np.diff(fe)
    fe_inc = float(max(dF.max(), 0.0) / abs(fe[0])) if len(dF) else np.nan

    row = dict(tag=tag, ref_end=ref_end, note=note, status=status,
               tsc_ref=tsc_r, tsc_pred=tsc_p, tn3_ref=tn3_r, tn3_pred=tn3_p,
               eps_le500=float(np.nanmean(eps[mle])) if mle.any() else np.nan,
               eps_gt500=float(np.nanmean(eps[mgt])) if mgt.any() else np.nan,
               mass_drift_max=drift,
               rho_min=float(min(rec["rmin"])), rho_max=float(max(rec["rmax"])),
               fe_max_rel_increase=fe_inc)
    rows.append(row)
    np.savez(os.path.join(OUT, "series", f"{tag}.npz"),
             t=t, ng=ng, eps=eps, mass=mass, fe=fe,
             ref_t=rts, ref_ng=rng, ref_end=ref_end)
    print(f"[{tag}] ref_end {ref_end:.0f} ({note}) | tsc R/P {tsc_r:.0f}/{tsc_p:.0f}"
          .replace("nan", "--")
          + f" | eps<=500 {row['eps_le500']:.3f}"
          + f" | drift {drift:.1e} | {time.time() - t0:.0f}s", flush=True)

csv_path = os.path.join(OUT, "percase_test.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("saved:", csv_path, flush=True)

# ---- summary ----
fin = np.isfinite
tsr = np.array([r["tsc_ref"] for r in rows])
tsp = np.array([r["tsc_pred"] for r in rows])
both = fin(tsr) & fin(tsp)
ronly = fin(tsr) & ~fin(tsp)
ponly = ~fin(tsr) & fin(tsp)
print(f"\n==== held-out test summary (n={len(rows)}, cap={CAP:.0f}) ====")
print(f" attainment: both {both.sum()} | ref-only {ronly.sum()}"
      f" | pred-only {ponly.sum()} | neither {(~fin(tsr) & ~fin(tsp)).sum()}")
if ronly.any():
    print("  ref-only:", [r["tag"] for r, m in zip(rows, ronly) if m])
if ponly.any():
    print("  pred-only:", [r["tag"] for r, m in zip(rows, ponly) if m])
if both.any():
    d = tsp[both] - tsr[both]
    print(f" matched t_sc (n={both.sum()}): |err| median {np.median(np.abs(d)):.0f}"
          f" | signed median {np.median(d):+.0f}")
e1 = np.array([r["eps_le500"] for r in rows])
e2 = np.array([r["eps_gt500"] for r in rows])
print(f" eps_bar t<=500 median {np.nanmedian(e1):.3f}"
      f" | t>500 median {np.nanmedian(e2):.3f} (n={np.isfinite(e2).sum()})")
print(f" mass drift max {max(r['mass_drift_max'] for r in rows):.2e}"
      f" | rho min {min(r['rho_min'] for r in rows):.2f}"
      f" / max {max(r['rho_max'] for r in rows):.2f}")
fe_v = sorted(((r["fe_max_rel_increase"], r["tag"]) for r in rows), reverse=True)
print(f" largest local F increase {fe_v[0][0]:+.2e} ({fe_v[0][1]})"
      f" | second {fe_v[1][0]:+.2e} ({fe_v[1][1]})")
nf = [r["tag"] for r in rows if r["status"] != "ok"]
if nf:
    print(" non-finite rollouts:", nf)
