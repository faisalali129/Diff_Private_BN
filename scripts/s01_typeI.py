"""E1 + E2: Type I error of the naive and noise-aware MC tests under DAG-implied nulls,
with tables redrawn from the network in every trial (known ground truth), plus the
fixed-table decision-reversal rate that the submitted paper actually measured.

Output: results/typeI_<network>.csv, results/reversal_<network>.csv (+ .npz of noisy G^2
samples for the reversal histograms).
"""
import numpy as np

from common import grid, job_seed, load_hypotheses, out_path, parser, run_parallel
from worker import simulate, to_frame

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    g = grid(args)
    H0 = [h for h in load_hypotheses(args.network) if h["kind"] == "H0"]
    jobs = [dict(case=h, N=N, eps=e, trials=g["trials"], seed=job_seed(args.seed, "E1", h["id"], N, e))
            for h in H0 for N in g["N"] for e in g["eps"]]
    rows = run_parallel(simulate, jobs, args.jobs, "E1/E2 type I")
    to_frame(rows).to_csv(out_path("typeI", args), index=False)

    # decision reversal for one fixed table per case (N = 1000), naive test only
    Nfix = 1000
    # the seed does not depend on eps, so within a replicate the same fixed table is used for all eps
    rjobs = [dict(case=h, N=Nfix, eps=e, trials=g["trials"], fixed=True, tests=("naive",), rep=rep,
                  seed=job_seed(args.seed, "E2fixed", h["id"], rep))
             for h in H0 for rep in range(3) for e in g["eps"]]
    rrows = run_parallel(simulate, rjobs, args.jobs, "E2 reversal")
    for r, j in zip(rrows, rjobs):
        r["rep"] = j["rep"]
    to_frame(rrows).to_csv(out_path("reversal", args), index=False)
    np.savez_compressed(out_path("reversal", args).replace(".csv", ".npz"),
                        **{f"{r['id']}|{r['rep']}|{r['eps']}": r["_G_samples"] for r in rrows})
    print("done")
