"""Long-horizon evaluation on the validation and training sets (Delta t = 10, t <= 1200).

Each trajectory is generated from its initial microstructure alone and
compared with the stored reference wherever reference frames are available.
"""
import csv
import json
import os
import time

import numpy as np
import torch

import rollout as L
from dataset import load_split, load_trajectory

CKPT = "checkpoints/operator.pt"
DATA, EXT = "dataset", "dataset_ext"
STEP, CAP = 10.0, 1200.0
OUT = "results_longhorizon"
SETS = ["val", "train"]

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "series"), exist_ok=True)

mdl, ck = L.load_model(CKPT, dev)
print(f"ckpt {CKPT} (ep {ck.get('ep')}) | step {STEP} cap {CAP}", flush=True)
split = load_split(os.path.join(DATA, "split.json"))


def load_ref_merged(tag):
    """Merge base and extended reference trajectories when both exist."""
    try:
        arr, times, _ = load_trajectory(DATA, tag)
    except FileNotFoundError:
        arr, times, _ = load_trajectory(EXT, tag)
        return arr, times, True, "ext-only"
    times = np.asarray(times, float)
    try:
        arr2, times2, _ = load_trajectory(EXT, tag)
        times2 = np.asarray(times2, float)
    except Exception:
        return arr, times, False, "no-ext"
    if times2[0] <= times[-1] + 1e-9:
        if times2[-1] >= times[-1] - 1e-9:
            i = int(np.argmin(np.abs(times2 - times[-1])))
            a = L.to_float01(arr[-1])[0]
            b = L.to_float01(arr2[i])[0]
            rd = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
            note = f"full-ext rel-diff {rd:.1e}" + (" [mismatch]" if rd > 1e-3 else "")
            return arr2, times2, True, note
        return arr, times, False, "ext-shorter"
    return (np.concatenate([np.asarray(arr), np.asarray(arr2)]),
            np.concatenate([times, times2]), True, "concat")


def eval_set(set_name):
    tags = sorted(split[set_name])
    print(f"\n==== set {set_name} (n={len(tags)}) ====", flush=True)
    rows = []
    for tag in tags:
        t_case0 = time.time()
        ref, rtimes, has_ext, note = load_ref_merged(tag)
        ref_end = float(rtimes[-1])
        rts, rng = L.ref_events(ref, rtimes, t_max=min(CAP, ref_end))
        tsc_r = L.first_time(rts, rng, 1)
        tn3_r = L.first_time(rts, rng, 3)

        u0 = L.to_input(ref[0], dev)
        m0 = float(L.to_float01(ref[0])[0].sum())
        rec = dict(t=[], eps=[], eps_eta=[], ng=[], mass=[], rmin=[], rmax=[],
                   fe=[], area_p=[], area_r=[])
        ridx = {round(float(t), 3): i for i, t in enumerate(rtimes)}

        def cb(t, st):
            rec["t"].append(t)
            rec["ng"].append(L.grain_count(st[0], st[1:]))
            rec["mass"].append(float(st[0].sum()))
            rec["rmin"].append(float(st[0].min()))
            rec["rmax"].append(float(st[0].max()))
            rec["fe"].append(L.free_energy(st[0], st[1:]))
            rec["area_p"].append(int((st[0] > L.SOLID_THR).sum()))
            key = round(float(t), 3)
            if key in ridx and t <= ref_end + 1e-9:
                gf = L.to_float01(ref[ridx[key]])
                g = gf[0]
                ge = gf[1:]
                rec["eps"].append(float(np.linalg.norm(st[0] - g)
                                        / max(np.linalg.norm(g), 1e-12)))
                pe = st[1:1 + ge.shape[0]]
                rec["eps_eta"].append(float(np.linalg.norm(pe - ge)
                                            / max(np.linalg.norm(ge), 1e-12)))
                rec["area_r"].append(int((g > L.SOLID_THR).sum()))
            else:
                rec["eps"].append(np.nan)
                rec["eps_eta"].append(np.nan)
                rec["area_r"].append(-1)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tw = time.time()
        _, t_last, status = L.rollout(mdl, u0, STEP, CAP, dev, cb=cb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = time.time() - tw

        t = np.asarray(rec["t"])
        ng = np.asarray(rec["ng"])
        eps = np.asarray(rec["eps"])
        mass = np.asarray(rec["mass"])
        rmin = np.asarray(rec["rmin"])
        rmax = np.asarray(rec["rmax"])
        fe = np.asarray(rec["fe"])
        tsc_p = L.first_time(t, ng, 1)
        tn3_p = L.first_time(t, ng, 3)
        mask_le = (t <= 500 + 1e-9) & np.isfinite(eps)
        mask_gt = (t > 500 + 1e-9) & np.isfinite(eps)
        drift = float(np.nanmax(np.abs(mass - m0) / m0))
        dF = np.diff(fe)
        fe_inc = float(max(dF.max(), 0.0) / abs(fe[0])) if len(dF) else np.nan

        row = dict(tag=tag, set=set_name, ref_end=ref_end, has_ext=has_ext,
                   join_note=note, status=status,
                   tsc_ref=tsc_r, tsc_pred=tsc_p, tn3_ref=tn3_r, tn3_pred=tn3_p,
                   eps_le500=float(np.nanmean(eps[mask_le])) if mask_le.any() else np.nan,
                   eps_gt500=float(np.nanmean(eps[mask_gt])) if mask_gt.any() else np.nan,
                   n_cmp_gt500=int(mask_gt.sum()),
                   mass_drift_max=drift, rho_min=float(rmin.min()),
                   rho_max=float(rmax.max()),
                   fe_max_rel_increase=fe_inc, wall_s=round(wall, 3))
        rows.append(row)
        np.savez(os.path.join(OUT, "series", f"{tag}.npz"),
                 t=t, ng=ng, eps=eps, mass=mass, rmin=rmin, rmax=rmax, fe=fe,
                 eps_eta=np.asarray(rec["eps_eta"], float),
                 area_p=np.asarray(rec["area_p"]), area_r=np.asarray(rec["area_r"]),
                 ref_t=rts, ref_ng=rng, ref_end=ref_end)
        e2s = f"{row['eps_gt500']:.3f}" if np.isfinite(row["eps_gt500"]) else "--"
        print(f"[{tag}] ref_end {ref_end:.0f} ({note}) | tsc R/P {tsc_r:.0f}/{tsc_p:.0f}"
              .replace("nan", "--")
              + f" | eps<=500 {row['eps_le500']:.3f} >500 {e2s}"
              + f" | drift {drift:.1e} | {status} | {time.time() - t_case0:.0f}s",
              flush=True)

    csv_path = os.path.join(OUT, f"percase_{set_name}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved:", csv_path, flush=True)
    return rows


def summarize(set_name, rows):
    fin = np.isfinite
    tsr = np.array([r["tsc_ref"] for r in rows])
    tsp = np.array([r["tsc_pred"] for r in rows])
    both = fin(tsr) & fin(tsp)
    ronly = fin(tsr) & ~fin(tsp)
    ponly = ~fin(tsr) & fin(tsp)
    neither = ~fin(tsr) & ~fin(tsp)
    print(f"\n==== summary (set={set_name}, n={len(rows)}, cap={CAP:.0f}) ====")
    print(f" attainment: both {both.sum()} | ref-only {ronly.sum()}"
          f" | pred-only {ponly.sum()} | neither {neither.sum()}")
    if ronly.any():
        print("  ref-only:", [r["tag"] for r, m in zip(rows, ronly) if m])
    if ponly.any():
        print("  pred-only:", [r["tag"] for r, m in zip(rows, ponly) if m])
    if both.any():
        d = tsp[both] - tsr[both]
        print(f" matched t_sc (n={both.sum()}): |err| median {np.median(np.abs(d)):.0f}"
              f" | signed median {np.median(d):+.0f}")
    t3r = np.array([r["tn3_ref"] for r in rows])
    t3p = np.array([r["tn3_pred"] for r in rows])
    b3 = fin(t3r) & fin(t3p) & (t3r <= 500) & (t3p <= 500)
    if b3.any():
        d3 = t3p[b3] - t3r[b3]
        print(f" matched t_N3<=500 (n={b3.sum()}): |err| median {np.median(np.abs(d3)):.0f}"
              f" | signed median {np.median(d3):+.0f} | max {np.abs(d3).max():.0f}")
    e1 = np.array([r["eps_le500"] for r in rows])
    e2 = np.array([r["eps_gt500"] for r in rows])
    print(f" eps_bar t<=500 median {np.nanmedian(e1):.3f}"
          f" | t>500 median {np.nanmedian(e2):.3f} (n={np.isfinite(e2).sum()})")
    print(f" mass drift max {max(r['mass_drift_max'] for r in rows):.2e}"
          f" | rho min {min(r['rho_min'] for r in rows):.2f}"
          f" / max {max(r['rho_max'] for r in rows):.2f}")
    fe_v = sorted((r["fe_max_rel_increase"] for r in rows), reverse=True)
    print(f" largest local F increase {fe_v[0]:+.2e} | second {fe_v[1]:+.2e} x|F0|")
    nf = [r["tag"] for r in rows if r["status"] != "ok"]
    if nf:
        print(" non-finite rollouts:", nf)


for s in SETS:
    rows = eval_set(s)
    summarize(s, rows)

with open(os.path.join(OUT, "run_info.json"), "w") as f:
    class _A:
        pass
    _a = _A()
    _a.__dict__.update(ckpt=CKPT, step=STEP, cap=CAP, sets=SETS, out=OUT)
    json.dump(L.run_info(_a, ck, CKPT), f, indent=1)
print("\ndone", flush=True)
