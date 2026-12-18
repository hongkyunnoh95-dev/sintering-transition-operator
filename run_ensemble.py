"""Ensemble screening of single-crystallization times (Delta t = 10, horizon t = 1200).

Initial configurations are generated deterministically from seeds
(seed = SEED0 + i, grain counts cycling over 13-19), so the ensemble is
reproducible from this script alone. Results are appended to screening.csv.
Set RESUME = True to continue an interrupted run (checkpoint md5 must match).
"""
import csv
import json
import os
import time

import numpy as np
import torch
from scipy.ndimage import binary_dilation

import rollout as L
from dataset import C_MAX
from generate_ic import generate

CKPT = "checkpoints/operator.pt"
N_ENS = 20000
SEED0 = 20000
STEP = 10.0
CAP = 1200.0
BATCH = 32
OUT = "results_ensemble"
RESUME = False

N_RANGE = list(range(13, 20))

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
mdl, ck = L.load_model(CKPT, dev)


class _A:
    pass


_a = _A()
_a.__dict__.update(ckpt=CKPT, n_ens=N_ENS, seed0=SEED0, step=STEP, cap=CAP,
                   batch=BATCH, out=OUT, resume=RESUME)
info = L.run_info(_a, ck, CKPT)
print(f"N={N_ENS} seed0={SEED0} cap={CAP} batch={BATCH} | ckpt ep {ck.get('ep')}",
      flush=True)


def assign_channels(lab, n, c_max=C_MAX):
    """Greedy coloring of the initial contact graph, ties resolved by distance."""
    cent = np.zeros((n, 2))
    for i in range(n):
        ys, xs = np.nonzero(lab == i)
        cent[i] = [xs.mean(), ys.mean()]
    adj = np.zeros((n, n), bool)
    for i in range(n):
        d = binary_dilation(lab == i, iterations=3)
        for j in set(lab[d & (lab >= 0)].ravel()) - {i}:
            adj[i, int(j)] = adj[int(j), i] = True
    order = np.argsort([-(lab == i).sum() for i in range(n)])
    ch = -np.ones(n, int)
    for i in order:
        used = {ch[j] for j in range(n) if adj[i, j] and ch[j] >= 0}
        cands = [c for c in range(c_max) if c not in used]
        if not cands:
            return None
        best, bscore = cands[0], -1.0
        for c in cands:
            same = [j for j in range(n) if ch[j] == c]
            score = min((np.hypot(*(cent[i] - cent[j])) for j in same), default=1e9)
            if score > bscore:
                bscore, best = score, c
        ch[i] = best
    return ch


def make_input(n, seed):
    con, etas, lab = generate(n, seed)
    ch = assign_channels(lab, n)
    if ch is None:
        return None
    x = np.zeros((1 + C_MAX, *con.shape), np.float32)
    x[0] = con
    for i in range(n):
        x[1 + ch[i]] = np.maximum(x[1 + ch[i]], etas[:, :, i])
    return x


plan = [(N_RANGE[i % len(N_RANGE)], SEED0 + i) for i in range(N_ENS)]

csv_path = os.path.join(OUT, "screening.csv")
done = set()
if RESUME and os.path.exists(csv_path):
    prev = json.load(open(os.path.join(OUT, "run_info.json")))
    if prev["ckpt_md5"] != info["ckpt_md5"]:
        raise RuntimeError("resume aborted: checkpoint md5 mismatch")
    with open(csv_path) as f:
        done = {r["tag"] for r in csv.DictReader(f)}
    print(f"resume: skipping {len(done)} completed cases", flush=True)
with open(os.path.join(OUT, "run_info.json"), "w") as f:
    json.dump(info, f, indent=1)

fields = ["tag", "n", "seed", "status", "ng0", "t_sc", "t_n3", "rho_min",
          "t_rho_min", "rho_max", "mass_drift_max", "wall_s_batch"]
fout = open(csv_path, "a" if done else "w", newline="")
W = csv.DictWriter(fout, fieldnames=fields)
if not done:
    W.writeheader()

t_eval = np.arange(STEP, CAP + 1e-6, STEP)
todo = [(n, s) for (n, s) in plan if f"n{n}_e{s}" not in done]
print(f"todo: {len(todo)}", flush=True)
t_total0 = time.time()
batch_walls = []

for b0 in range(0, len(todo), BATCH):
    chunk = todo[b0:b0 + BATCH]
    xs, metas = [], []
    for n, s in chunk:
        tag = f"n{n}_e{s}"
        try:
            x = make_input(n, s)
        except Exception as e:
            W.writerow(dict(tag=tag, n=n, seed=s, status=f"error:{type(e).__name__}",
                            ng0="", t_sc="", t_n3="", rho_min="", t_rho_min="",
                            rho_max="", mass_drift_max="", wall_s_batch=""))
            continue
        if x is None:
            W.writerow(dict(tag=tag, n=n, seed=s, status="coloring_fail",
                            ng0="", t_sc="", t_n3="", rho_min="", t_rho_min="",
                            rho_max="", mass_drift_max="", wall_s_batch=""))
            continue
        xs.append(x)
        metas.append(dict(tag=tag, n=n, seed=s,
                          ng0=L.grain_count(x[0], x[1:]), m0=float(x[0].sum())))
    fout.flush()
    if not xs:
        continue

    state = torch.from_numpy(np.stack(xs)).to(dev)
    B = len(xs)
    m0s = state[:, :1].sum(dim=(1, 2, 3), keepdim=True)
    st = [dict(tsc=np.nan, tn3=np.nan, rmin=np.inf, trmin=np.nan, rmax=-np.inf,
               drift=0.0, status="ok") for _ in range(B)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tw = time.time()
    with torch.no_grad():
        for tt in t_eval:
            state = mdl(state, torch.full((B,), STEP, device=dev))
            state = L.project_state(state, m0s)
            sc = state.float().cpu().numpy()
            for bi in range(B):
                si = st[bi]
                if si["status"] != "ok":
                    continue
                s_ = sc[bi]
                if not np.isfinite(s_).all():
                    si["status"] = "nonfinite"
                    continue
                rm = float(s_[0].min())
                if rm < si["rmin"]:
                    si["rmin"], si["trmin"] = rm, float(tt)
                si["rmax"] = max(si["rmax"], float(s_[0].max()))
                si["drift"] = max(si["drift"],
                                  abs(float(s_[0].sum()) - metas[bi]["m0"])
                                  / metas[bi]["m0"])
                if np.isnan(si["tsc"]):
                    ng = L.grain_count(s_[0], s_[1:])
                    if np.isnan(si["tn3"]) and ng <= 3:
                        si["tn3"] = float(tt)
                    if ng <= 1:
                        si["tsc"] = float(tt)
            if all(not np.isnan(s_["tsc"]) or s_["status"] != "ok" for s_ in st):
                break
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.time() - tw
    batch_walls.append((wall, B))

    for bi, m in enumerate(metas):
        si = st[bi]
        W.writerow(dict(tag=m["tag"], n=m["n"], seed=m["seed"], status=si["status"],
                        ng0=m["ng0"], t_sc=si["tsc"], t_n3=si["tn3"],
                        rho_min=si["rmin"], t_rho_min=si["trmin"],
                        rho_max=si["rmax"], mass_drift_max=si["drift"],
                        wall_s_batch=round(wall / B, 4)))
    fout.flush()
    ndone = len(done) + b0 + len(chunk)
    print(f"[{ndone}/{N_ENS}] batch {wall:.1f}s ({wall / B:.2f} s/case)", flush=True)
fout.close()
total_wall = time.time() - t_total0

# ---- summary ----
rows = list(csv.DictReader(open(csv_path)))
N = len(rows)
num = lambda r, k: float(r[k]) if r[k] not in ("", "nan", "inf") else np.nan
tsc = np.array([num(r, "t_sc") for r in rows])
status = np.array([r["status"] for r in rows])
ok = status == "ok"
colf = status == "coloring_fail"
numf = ~ok & ~colf
reached = ok & np.isfinite(tsc)
cens = ok & ~np.isfinite(tsc)

print(f"\n==== ensemble summary (total {N}, cap={CAP:.0f}) ====")
print(f" coloring failures {colf.sum()} | other failures {numf.sum()}")
print(f" evaluated {ok.sum()}")
print(f" reached {reached.sum()} ({100 * reached.sum() / max(ok.sum(), 1):.1f}%)"
      f" | censored {cens.sum()} ({100 * cens.sum() / max(ok.sum(), 1):.1f}%)")


def q_cens(arr, denom, q):
    """Quantile with censored configurations retained in the denominator."""
    v = np.sort(arr[np.isfinite(arr)])
    k = int(np.ceil(q * denom))
    return float(v[k - 1]) if k <= len(v) else None


for q, nm in [(0.25, "q25"), (0.5, "median"), (0.75, "q75"), (0.9, "q90")]:
    val = q_cens(tsc[ok], ok.sum(), q)
    print(f" t_sc {nm}: {val if val is not None else f'>{CAP:.0f}'}")
rmin = np.array([num(r, "rho_min") for r in rows])
print(f" rho min {np.nanmin(rmin):.3f} | rho max "
      f"{np.nanmax([num(r, 'rho_max') for r in rows]):.3f}")
md = np.array([num(r, "mass_drift_max") for r in rows])
print(f" mass drift max {np.nanmax(md):.2e} (median {np.nanmedian(md):.2e})")

for tt, lab in [(720.0, "t=720 (8 h)"), (1170.0, "t=1170 (13 h)")]:
    fr = (np.isfinite(tsc[ok]) & (tsc[ok] <= tt)).sum() / max(ok.sum(), 1)
    print(f" attainment @ {lab}: {100 * fr:.2f}%")

if batch_walls:
    per = [w / b for w, b in batch_walls]
    print(f" per-case median {np.median(per):.2f}s (batch {BATCH})"
          f" | total {total_wall / 60:.1f} min | {info['gpu']}")

tgrid = np.arange(0, CAP + STEP, STEP)
cum = np.array([(np.isfinite(tsc[ok]) & (tsc[ok] <= tt)).sum() / max(ok.sum(), 1)
                for tt in tgrid])
np.savez(os.path.join(OUT, "curves.npz"), tgrid=tgrid, cum=cum, tsc=tsc, status=status)
print("saved:", os.path.join(OUT, "curves.npz"))
