"""Shared configuration, paths and helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")
TABLES = os.path.join(ROOT, "tables")
for d in (RESULTS, FIGS, TABLES):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------- defaults
ALPHA = 0.05
MIN_EXPECTED = 5.0            # rule of five on expected counts (Algorithms 1-2 of the revision)
ADJACENCY = "substitution"    # N public, L1 sensitivity 2 (see dpbn/mechanisms.py)
GAMMA = 1.0                   # Euclidean post-processing
M_REPLICATES = 200            # Monte Carlo replicates in Algorithm 3
SEED = 20261029

GRIDS = {
    "full": dict(N=[250, 500, 1000, 5000, 10000], eps=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], trials=1000),
    "quick": dict(N=[1000, 5000], eps=[0.03, 0.3, 3.0], trials=200),
}
# Insurance has rare categories: its conditional CI tables need N ~ 5e4 for the rule of five
N_GRID = {"insurance": [1000, 5000, 10000, 50000, 100000], "survey": [250, 500, 1000, 5000, 10000]}


def parser(desc: str):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--network", default="insurance", choices=["insurance", "survey"])
    p.add_argument("--quick", action="store_true", help="small grid for a smoke test")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument("--seed", type=int, default=SEED)
    return p


def grid(args):
    g = dict(GRIDS["quick" if args.quick else "full"])
    if not args.quick:
        g["N"] = N_GRID[args.network]
    return g


def out_path(name: str, args) -> str:
    tag = "_quick" if getattr(args, "quick", False) else ""
    return os.path.join(RESULTS, f"{name}_{args.network}{tag}.csv")


def load_hypotheses(network: str):
    return json.load(open(os.path.join(RESULTS, f"hypotheses_{network}.json")))


def run_parallel(fn, jobs_list, n_jobs: int, label: str = ""):
    """Run fn(job) for every job; prints progress. Returns list of results (order kept)."""
    t0 = time.time()
    out = [None] * len(jobs_list)
    if n_jobs <= 1:
        for i, j in enumerate(jobs_list):
            out[i] = fn(j)
            if (i + 1) % max(1, len(jobs_list) // 20) == 0:
                print(f"  {label} {i+1}/{len(jobs_list)}  {time.time()-t0:.0f}s", flush=True)
        return out
    with ProcessPoolExecutor(n_jobs) as ex:
        futs = {ex.submit(fn, j): i for i, j in enumerate(jobs_list)}
        done = 0
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            out[futs[f]] = f.result()
            done += 1
            if done % max(1, len(jobs_list) // 20) == 0:
                print(f"  {label} {done}/{len(jobs_list)}  {time.time()-t0:.0f}s", flush=True)
    return out


def job_seed(base: int, *keys) -> int:
    """Deterministic per-job seed so results do not depend on scheduling."""
    import hashlib
    h = hashlib.sha256(("|".join(map(str, (base,) + keys))).encode()).hexdigest()
    return int(h[:12], 16)
