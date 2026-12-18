"""Stochastic initial-condition generator calibrated to experimental microstructures.

A smooth particle outline is built from a Fourier-perturbed contour and
partitioned into grains with a multiplicatively weighted tessellation.
Boundaries are warped with correlated noise, fragments are absorbed, and
sharp interfaces are relaxed into tanh profiles. Generation is deterministic
given (n, seed), which is how the ensemble configurations are reproduced.

Usage: python generate_ic.py <n_grain> <seed> [out.mat]
"""
import numpy as np
import scipy.io as sio
from scipy.ndimage import distance_transform_edt as edt, label as cc, gaussian_filter

NX = NY = 320
H = 0.5
TARGET_AREA = 48800
LN_MU = -3.091
SIG_IN = 1.5
GAMMA = 0.4
SPACING = 0.8
DELTA = 2.2
CMIN, CMAX = 0.001, 0.999
MIN_AREA = 100
WARP_AMP = 3.0
WARP_ELL = 10.0
CAP_FRAC = 0.25   # maximum area fraction of the largest grain
EDGE_BAND = 0.9   # edge-placement factor for the largest-grain seed


def make_blob(rng, n_modes=8, rough=0.07):
    ph = rng.uniform(0, 2 * np.pi, n_modes)
    amp = rough * rng.normal(size=n_modes) / np.arange(1, n_modes + 1) ** 0.7
    yy, xx = np.mgrid[0:NY, 0:NX]
    cx, cy = NX / 2 + rng.uniform(-8, 8), NY / 2 + rng.uniform(-8, 8)
    r = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    shape = 1 + sum(a * np.cos((k + 2) * th + p) for k, (a, p) in enumerate(zip(amp, ph)))
    lo, hi = 60.0, 160.0
    for _ in range(40):
        R0 = 0.5 * (lo + hi)
        if (r < R0 * shape).sum() > TARGET_AREA:
            hi = R0
        else:
            lo = R0
    return r < R0 * shape


def warp_labels(lab, rng, amp=None, ell=None):
    amp = WARP_AMP if amp is None else amp
    ell = WARP_ELL if ell is None else ell
    ux = gaussian_filter(rng.normal(size=(NY, NX)), ell)
    uy = gaussian_filter(rng.normal(size=(NY, NX)), ell)
    ux *= amp / max(ux.std(), 1e-9)
    uy *= amp / max(uy.std(), 1e-9)
    yy, xx = np.mgrid[0:NY, 0:NX]
    return lab[np.clip((yy + uy).round().astype(int), 0, NY - 1),
               np.clip((xx + ux).round().astype(int), 0, NX - 1)]


def generate(n, seed, out=None, max_retry=20):
    """Generate one configuration. Returns (density, order parameters, label map)."""
    for attempt in range(max_retry):
        rng = np.random.default_rng(seed + 1000 * attempt)
        blob = make_blob(rng)
        for _ in range(200):
            f = np.exp(rng.normal(LN_MU, SIG_IN, n))
            f = f / f.sum()
            if f.max() <= CAP_FRAC:
                break
        else:
            continue
        A_t = f * blob.sum()
        R = np.sqrt(A_t / np.pi)
        inner = edt(blob) > 5
        ys, xs = np.nonzero(inner)
        order = np.argsort(-A_t)
        n_big = max(3, n // 2)  # larger grains form the skeleton, the rest sit near boundaries
        S = np.zeros((n, 2))
        fail = False
        for oi, i in enumerate(order):
            cands = []
            for _ in range(3000):
                j = rng.integers(len(xs))
                p = np.array([xs[j], ys[j]], float)
                if all(np.hypot(*(p - S[k])) > SPACING * (R[i] + R[k]) for k in order[:oi]):
                    cands.append(p)
                    if oi == 0 and len(cands) >= 40:
                        break
                    if 0 < oi < n_big and len(cands) >= 1:
                        break
                    if len(cands) >= 60:
                        break
            if not cands:
                fail = True
                break
            if oi == 0:
                # place the largest grain near the particle boundary
                edge_ok = [p for p in cands
                           if edt(blob)[int(p[1]), int(p[0])] < R[i] * EDGE_BAND]
                S[i] = edge_ok[0] if edge_ok else cands[0]
            elif oi < n_big:
                S[i] = cands[0]
            else:
                # place near the weighted bisector of the two closest seeds
                best, bscore = None, 1e18
                for p in cands:
                    dw = sorted(np.hypot(*(p - S[k])) / R[k] ** GAMMA for k in order[:oi])
                    if dw[1] - dw[0] < bscore:
                        bscore, best = dw[1] - dw[0], p
                S[i] = best
        if fail:
            continue
        yy, xx = np.mgrid[0:NY, 0:NX]
        rr = np.stack([np.hypot(xx - s[0], yy - s[1]) for s in S])
        lab = np.argmin(rr / R[:, None, None] ** GAMMA, 0)
        lab[~blob] = -1
        lab = warp_labels(lab, rng)
        blob = lab >= 0
        for i in range(n):  # absorb detached fragments
            L, k = cc(lab == i)
            if k <= 1:
                continue
            keep = 1 + int(np.argmax(np.bincount(L.ravel())[1:]))
            for comp in range(1, k + 1):
                if comp == keep:
                    continue
                frag = L == comp
                ring = (np.roll(frag, 1, 0) | np.roll(frag, -1, 0)
                        | np.roll(frag, 1, 1) | np.roll(frag, -1, 1)) & ~frag
                nb = lab[ring]
                nb = nb[(nb != i) & (nb >= 0)]
                lab[frag] = np.bincount(nb).argmax() if len(nb) else -1
        if not all((lab == i).sum() >= MIN_AREA and cc(lab == i)[1] == 1
                   for i in range(n)):
            continue
        d_b = edt(blob) - edt(~blob)
        con = np.clip(0.5 * (1 + np.tanh(d_b / DELTA)), CMIN, CMAX)
        etas = np.empty((NY, NX, n))
        for i in range(n):
            m = lab == i
            d = edt(m) - edt(~m)
            etas[:, :, i] = np.clip(0.5 * (1 + np.tanh(d / DELTA)), CMIN, CMAX)
        if out:
            sio.savemat(out, {'con': con.T, 'etas': etas.transpose(1, 0, 2),
                              'h': np.array([[H]]), 'npart': np.array([[n]])},
                        do_compression=True)
        return con, etas, lab
    raise RuntimeError(f"generation failed (n={n}, seed={seed})")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    sd = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = sys.argv[3] if len(sys.argv) > 3 else f"sintering_gen_{n}_s{sd}.mat"
    con, etas, lab = generate(n, sd, out)
    sizes = sorted(int((lab == i).sum()) for i in range(n))
    print(f"n={n} seed={sd} -> {out}")
    print("solid fraction", round(float((con > 0.5).mean()), 4),
          "| grain sizes", sizes)
