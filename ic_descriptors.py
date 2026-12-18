"""Initial-microstructure descriptors and formation-time correlations (Supplementary Table 3).

Regenerates the ensemble initial configurations deterministically from the
stored seeds, verifies them against the screening records by exact agreement
of the initial grain count, computes five descriptors on the sharp grain
label maps, and reports Spearman rank correlations with the predicted
single-crystallization time, overall and within each fixed initial grain count.
"""
import csv
import os
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

SCREEN = "results_ensemble/screening.csv"
OUT = "results_ensemble/ic_descriptors.csv"
NPROC = 16

FIELDS = ["tag", "n", "seed", "ng0_csv", "ng0_regen", "match",
          "f_max", "sigma_logA", "cv_area", "gb_density", "mean_contacts"]


def compute(job):
    tag, n, seed, ng0_csv = job
    try:
        from generate_ic import generate
        con, etas, lab = generate(n, seed)
        lab = np.asarray(lab)
        bg = lab[0, 0]  # corner pixel carries the pore (background) label
        grain = lab != bg
        ids, areas = np.unique(lab[grain], return_counts=True)
        ng = len(ids)
        f_max = float(areas.max() / areas.sum())
        logA = np.log(areas.astype(float))
        sigma = float(logA.std())
        cv = float(areas.std() / areas.mean())

        # grain-boundary length per solid area (4-neighbor boundary pixel pairs)
        gb = 0
        ga, gb_ = grain[:, :-1], grain[:, 1:]
        a, b = lab[:, :-1], lab[:, 1:]
        gb += int(((a != b) & ga & gb_).sum())
        ga, gb_ = grain[:-1, :], grain[1:, :]
        a, b = lab[:-1, :], lab[1:, :]
        gb += int(((a != b) & ga & gb_).sum())
        gb_density = float(gb / areas.sum())

        # mean number of contacting neighbors per grain (4-neighbor adjacency)
        pairs = set()
        a, b = lab[:, :-1], lab[:, 1:]
        m = (a != b) & grain[:, :-1] & grain[:, 1:]
        for p, q in zip(a[m].ravel(), b[m].ravel()):
            pairs.add((min(p, q), max(p, q)))
        a, b = lab[:-1, :], lab[1:, :]
        m = (a != b) & grain[:-1, :] & grain[1:, :]
        for p, q in zip(a[m].ravel(), b[m].ravel()):
            pairs.add((min(p, q), max(p, q)))
        deg = np.zeros(int(ids.max()) + 2)
        for p, q in pairs:
            deg[p] += 1
            deg[q] += 1
        mean_ct = float(deg[ids].mean())
        return dict(tag=tag, n=n, seed=seed, ng0_csv=ng0_csv, ng0_regen=ng,
                    match=int(ng == ng0_csv), f_max=f_max, sigma_logA=sigma,
                    cv_area=cv, gb_density=gb_density, mean_contacts=mean_ct)
    except Exception:
        return dict(tag=tag, n=n, seed=seed, ng0_csv=ng0_csv, ng0_regen=-1,
                    match=0, f_max=np.nan, sigma_logA=np.nan, cv_area=np.nan,
                    gb_density=np.nan, mean_contacts=np.nan)


def main():
    rows = [r for r in csv.DictReader(open(SCREEN)) if r["status"] == "ok"]
    jobs = [(r["tag"], int(r["n"]), int(r["seed"]), int(float(r["ng0"])))
            for r in rows]
    done = set()
    if os.path.exists(OUT):
        done = {r["tag"] for r in csv.DictReader(open(OUT))}
    jobs = [j for j in jobs if j[0] not in done]
    print(f"total {len(rows)} | remaining {len(jobs)}", flush=True)

    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        W = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            W.writeheader()
        with Pool(NPROC) as pool:
            for i, res in enumerate(pool.imap_unordered(compute, jobs, chunksize=16)):
                W.writerow(res)
                if (i + 1) % 500 == 0:
                    f.flush()
                    print(f"{i + 1}/{len(jobs)}", flush=True)

    # regeneration check: must be 100% for the ensemble to be reproducible
    allr = list(csv.DictReader(open(OUT)))
    match = sum(int(r["match"]) for r in allr)
    print(f"regeneration check: {match}/{len(allr)} initial grain counts match "
          f"({100 * match / len(allr):.2f}%)", flush=True)

    # Spearman correlations with the predicted single-crystallization time
    tsc = {r["tag"]: float(r["t_sc"]) for r in csv.DictReader(open(SCREEN))
           if r["status"] == "ok" and r["t_sc"] not in ("", "nan")}
    desc = {r["tag"]: r for r in allr if int(r["match"]) == 1}
    tags = [t for t in desc if t in tsc]
    y = np.array([tsc[t] for t in tags])
    nvals = np.array([int(desc[t]["n"]) for t in tags])
    print(f"\ncorrelations over {len(tags)} configurations that reach the "
          f"single-crystal state")
    for key in ["f_max", "sigma_logA", "cv_area", "gb_density", "mean_contacts"]:
        v = np.array([float(desc[t][key]) for t in tags])
        rho_all, p_all = spearmanr(v, y)
        within = []
        for n0 in sorted(set(nvals)):
            m = nvals == n0
            if m.sum() > 10:
                within.append(spearmanr(v[m], y[m])[0])
        print(f" {key:14s} rho {rho_all:+.3f} (p {p_all:.1e}) | "
              f"within-N0 range [{min(within):+.3f}, {max(within):+.3f}]")


if __name__ == "__main__":
    main()
