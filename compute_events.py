"""Extract grain-consumption event times from the reference trajectories.

Events are the midpoints of consecutive evaluated frames across which the
grain count decreases, following the reference event convention in Methods.
The output feeds the event-weighted pair sampler in train_main.py.
"""
import json
import sys

import numpy as np

import rollout as L
from dataset import load_trajectory_merged

DATA, EXT = "dataset", "dataset_ext"
TRAIN_TAGS = "data/train_tags.json"
OUT = "data/events.json"


def main():
    tags_j = json.load(open(TRAIN_TAGS))
    tags = (tags_j if isinstance(tags_j, list)
            else sum((v for v in tags_j.values()), []))
    out = {}
    for k, tag in enumerate(sorted(tags)):
        arr, times = load_trajectory_merged(DATA, EXT, tag)
        ts, ngs = L.ref_events(arr, times)
        ev = [float(0.5 * (ts[i] + ts[i + 1]))
              for i in range(len(ngs) - 1) if ngs[i + 1] < ngs[i]]
        out[tag] = {"events": ev}
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(tags)}", flush=True)
    json.dump(out, open(OUT, "w"))
    n_ev = sum(len(v["events"]) for v in out.values())
    print(f"saved {OUT}: {len(out)} trajectories, {n_ev} events")


if __name__ == "__main__":
    sys.exit(main())
