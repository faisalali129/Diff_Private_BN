"""E7: end-to-end PC-stable skeleton recovery from privately released tables under a fixed
total budget (basic composition over all released tables), compared with non-private PC on
the same data.

For each (N, replicate) one data set is forward-sampled from the network.  The publisher
releases all marginal tables of order 2..max_order+2 (see dpbn/pc.py), with the total
budget split uniformly or proportionally to sqrt(cells) (Corollary 1 allocation).  PC is
then run with (a) the naive test and (b) the noise-aware MC test on the same release.

Not included (remaining part of E7/E9): Priv-PC and CURATE baselines, CPDAG orientation.

Output: results/pc_<network>.csv
"""
import math
import time

import numpy as np

from common import ALPHA, job_seed, out_path, parser, run_parallel
from dpbn.bn import load
from dpbn.pc import DataTester, ReleasedTables, ReleasedTester, pc_skeleton, skeleton_metrics

CONFIG = {
    "insurance": dict(N=[10000, 100000], orders=[1, 2], eps_tot=[1, 10, 100, 1e3, 1e4, 1e5], reps=3),
    "survey": dict(N=[1000, 10000], orders=[2], eps_tot=[0.1, 0.3, 1, 3, 10, 30], reps=5),
}
RULES = {5.0: "rule of five", -10.0: "pcalg n<10df"}
M_PC = 100


def run(job):
    net = load(job["network"])
    true = net.skeleton()
    data = net.sample(job["N"], np.random.default_rng(job["data_seed"]))
    rng = np.random.default_rng(job["seed"])
    base = dict(network=job["network"], N=job["N"], rep=job["rep"], max_order=job["order"],
                min_expected=job["rule"], rule=RULES[job["rule"]])
    rows = []
    if job["eps_tot"] is None:          # non-private reference
        t = time.time()
        est, info = pc_skeleton(net.nodes, DataTester(data, net, ALPHA, job["rule"]), job["order"])
        rows.append(dict(base, method="non-private", alloc="-", eps_tot=math.inf, K=0, eps_per_table_min=math.inf,
                         n_tests=info["n_tests"], abstain_rate=info["n_abstain"] / max(info["n_tests"], 1),
                         seconds=time.time() - t, **skeleton_metrics(est, true, len(net.nodes))))
        return rows
    rel = ReleasedTables(net, data, job["order"], float(job["eps_tot"]), rng, alloc=job["alloc"])
    for test in ("naive", "mc"):
        t = time.time()
        tester = ReleasedTester(rel, test, ALPHA, M_PC, job["rule"], rng)
        est, info = pc_skeleton(net.nodes, tester, job["order"])
        rows.append(dict(base, method=f"release+{test}", alloc=job["alloc"], eps_tot=job["eps_tot"], K=rel.K,
                         eps_per_table_min=min(rel.eps_k.values()),
                         n_tests=info["n_tests"], abstain_rate=info["n_abstain"] / max(info["n_tests"], 1),
                         seconds=time.time() - t, **skeleton_metrics(est, true, len(net.nodes))))
    return rows


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--reps", type=int, default=None)
    args = p.parse_args()
    cfg = dict(CONFIG[args.network])
    if args.quick:
        cfg.update(N=cfg["N"][:1], orders=cfg["orders"][:1], eps_tot=cfg["eps_tot"][::2], reps=1)
    if args.reps:
        cfg["reps"] = args.reps
    jobs = []
    for N in cfg["N"]:
        for rep in range(cfg["reps"]):
            ds = job_seed(args.seed, "E7data", args.network, N, rep)
            for order in cfg["orders"]:
                for rule in RULES:
                    jobs.append(dict(network=args.network, N=N, rep=rep, order=order, rule=rule,
                                     eps_tot=None, alloc=None, data_seed=ds, seed=0))
                    for alloc in ("uniform", "sqrtcells"):
                        for e in cfg["eps_tot"]:
                            jobs.append(dict(network=args.network, N=N, rep=rep, order=order, rule=rule,
                                             eps_tot=e, alloc=alloc, data_seed=ds,
                                             seed=job_seed(args.seed, "E7", args.network, N, rep, order,
                                                           rule, alloc, e)))
    # heavy jobs first for better load balance
    jobs.sort(key=lambda j: -(j["order"] * 10 + (j["eps_tot"] or 0) ** 0))
    rows = run_parallel(run, jobs, args.jobs, "E7 PC")
    import pandas as pd
    pd.DataFrame([r for rs in rows for r in rs]).to_csv(out_path("pc", args), index=False)
    print("done")
