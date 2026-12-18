"""Trajectory loading and transition-pair sampling.

Trajectories are stored as npz files with uint8-quantized fields
(fields_u8: (T, 1 + C, H, W)), snapshot times, and the channel count.
Files are read into RAM once and kept there; no disk cache is created.
"""
import json
import os

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    _HAS_TORCH = True
except (ImportError, OSError):
    _HAS_TORCH = False
    Dataset = object

C_MAX = 6  # number of order-parameter channels in the batched tensor

_RAM = {}  # (realpath(data_dir), tag) -> (arr_u8, times, n_ch)


def load_trajectory(data_dir, tag):
    """Return (array (T, 1+C, H, W) uint8, times, n_channel) for one trajectory."""
    key = (os.path.realpath(data_dir), tag)
    if key not in _RAM:
        d = np.load(os.path.join(data_dir, f"{tag}.npz"))
        _RAM[key] = (np.ascontiguousarray(d["fields_u8"]),
                     d["times"].astype(np.float64),
                     int(d["n_channel"]))
    return _RAM[key]


class SinteringPairs(Dataset):
    """Transition pairs (state_i, dt, state_j) sampled from stored trajectories."""

    def __init__(self, data_dir, tags, gap_max_s=20.0, small_gap_bias=2.0,
                 pairs_per_traj=256, seed=0, noise_std=0.0):
        self.data_dir = data_dir
        self.entries = []
        for t in tags:
            arr, times, n_ch = load_trajectory(data_dir, t)
            if n_ch > C_MAX:
                raise RuntimeError(f"{t}: n_channel {n_ch} > C_MAX {C_MAX}")
            self.entries.append((t, arr, times, n_ch))
        self.gap_max_s = float(gap_max_s)
        self.bias = float(small_gap_bias)
        self.ppt = int(pairs_per_traj)
        self.rng = np.random.default_rng(seed)
        self.noise_std = float(noise_std)

    def __len__(self):
        return len(self.entries) * self.ppt

    def _sample_pair_idx(self, times):
        T = len(times)
        i = int(self.rng.integers(0, T - 1))
        j_hi = int(np.searchsorted(times, times[i] + self.gap_max_s, "right"))
        j_hi = max(j_hi, i + 2)
        u = self.rng.random() ** self.bias
        j = i + 1 + int(u * (min(j_hi, T) - (i + 1) - 1) + 0.5) \
            if min(j_hi, T) - (i + 1) > 1 else i + 1
        return i, min(j, T - 1)

    def __getitem__(self, idx):
        tag, arr, times, n_ch = self.entries[idx % len(self.entries)]
        i, j = self._sample_pair_idx(times)
        x_u8 = np.asarray(arr[i])
        y_u8 = np.asarray(arr[j])
        C_here = x_u8.shape[0] - 1
        H, W = x_u8.shape[1:]
        x = np.zeros((1 + C_MAX, H, W), np.float32)
        y = np.zeros((1 + C_MAX, H, W), np.float32)
        x[:1 + C_here] = x_u8.astype(np.float32) / 255.0
        y[:1 + C_here] = y_u8.astype(np.float32) / 255.0
        if self.noise_std > 0:
            x[:1 + C_here] += self.rng.normal(
                0.0, self.noise_std, x[:1 + C_here].shape).astype(np.float32)
            np.clip(x, 0.0, 1.0, out=x)
        chmask = np.zeros(1 + C_MAX, np.float32)
        chmask[:1 + C_here] = 1.0
        dt = np.float32(times[j] - times[i])
        return (torch.from_numpy(x), torch.tensor(dt),
                torch.from_numpy(y), torch.from_numpy(chmask))


def load_split(path):
    return json.load(open(path))


def load_trajectory_merged(base_dir, ext_dir, tag):
    """Merge the base (t <= 500) and extended trajectories of one configuration.

    Returns (array, times). When the extended file covers the full horizon it
    is used alone; when it continues past the base file the two are
    concatenated; otherwise the base file is returned.
    """
    try:
        arr, times, _ = load_trajectory(base_dir, tag)
    except FileNotFoundError:
        arr, times, _ = load_trajectory(ext_dir, tag)
        return np.asarray(arr), np.asarray(times, float)
    times = np.asarray(times, float)
    try:
        arr2, times2, _ = load_trajectory(ext_dir, tag)
        times2 = np.asarray(times2, float)
    except Exception:
        return np.asarray(arr), times
    if times2[0] <= times[-1] + 1e-9 and times2[-1] >= times[-1] - 1e-9:
        return np.asarray(arr2), times2
    if times2[0] > times[-1]:
        return (np.concatenate([np.asarray(arr), np.asarray(arr2)]),
                np.concatenate([times, times2]))
    return np.asarray(arr), times


class EventWeightedPairs(Dataset):
    """Transition pairs with event-weighted sampling.

    With probability p_event a pair is drawn whose interval contains a
    grain-consumption event (the event placed toward the front of the
    window); otherwise the pair is drawn as in SinteringPairs. Used for the
    main training stage.
    """

    def __init__(self, cases, events, gap_max_s=50.0, small_gap_bias=2.0,
                 pairs_per_traj=256, p_event=0.5, seed=0, noise_std=0.01):
        # cases: list of (tag, arr (T, 1+C, H, W) uint8, times)
        self.cases = cases
        self.events = events  # {tag: [event times]}
        self.gap = float(gap_max_s)
        self.bias = float(small_gap_bias)
        self.ppt = int(pairs_per_traj)
        self.pe = float(p_event)
        self.rng = np.random.default_rng(seed)
        self.noise = float(noise_std)

    def __len__(self):
        return len(self.cases) * self.ppt

    def _pair_uniform(self, times):
        T = len(times)
        i = int(self.rng.integers(0, T - 1))
        j_hi = int(np.searchsorted(times, times[i] + self.gap, "right"))
        j_hi = max(j_hi, i + 2)
        u = self.rng.random() ** self.bias
        span = min(j_hi, T) - (i + 1)
        j = i + 1 + (int(u * (span - 1) + 0.5) if span > 1 else 0)
        return i, min(j, T - 1)

    def _pair_event(self, times, events):
        e = float(events[int(self.rng.integers(0, len(events)))])
        t_i = e - self.rng.random() * self.gap * 0.9
        t_i = max(times[0], min(t_i, times[-1] - 1.0))
        i = int(np.searchsorted(times, t_i, "right")) - 1
        i = max(0, min(i, len(times) - 2))
        j_lo = int(np.searchsorted(times, max(e, times[i + 1]), "left"))
        j_hi = int(np.searchsorted(times, times[i] + self.gap, "right")) - 1
        if j_lo > j_hi or j_lo >= len(times):
            return self._pair_uniform(times)
        u = self.rng.random() ** self.bias
        j = j_lo + int(u * (j_hi - j_lo) + 0.5)
        return i, min(j, len(times) - 1)

    def __getitem__(self, idx):
        tag, arr, times = self.cases[idx % len(self.cases)]
        ev = self.events.get(tag, [])
        if ev and self.rng.random() < self.pe:
            i, j = self._pair_event(times, ev)
        else:
            i, j = self._pair_uniform(times)
        x_u8 = np.asarray(arr[i])
        y_u8 = np.asarray(arr[j])
        C_here = x_u8.shape[0] - 1
        H, W = x_u8.shape[1:]
        x = np.zeros((1 + C_MAX, H, W), np.float32)
        y = np.zeros((1 + C_MAX, H, W), np.float32)
        x[:1 + C_here] = x_u8.astype(np.float32) / 255.0
        y[:1 + C_here] = y_u8.astype(np.float32) / 255.0
        if self.noise > 0:
            x[:1 + C_here] += self.rng.normal(
                0.0, self.noise, x[:1 + C_here].shape).astype(np.float32)
            np.clip(x, 0.0, 1.0, out=x)
        chm = np.zeros(1 + C_MAX, np.float32)
        chm[:1 + C_here] = 1.0
        dt = np.float32(times[j] - times[i])
        return (torch.from_numpy(x), torch.tensor(dt),
                torch.from_numpy(y), torch.from_numpy(chm))
