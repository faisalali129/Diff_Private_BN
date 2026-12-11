"""E3: power of the naive and MC tests on real edges of the network (several effect sizes,
measured by the population conditional mutual information), over N and eps.

Note: the naive test's 'power' is not interpretable where its Type I error is inflated;
it is reported only for comparison.  Output: results/power_<network>.csv
"""
from common import grid, job_seed, load_hypotheses, out_path, parser, run_parallel
from worker import simulate, to_frame

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    g = grid(args)
    H1 = [h for h in load_hypotheses(args.network) if h["kind"] == "H1"]
    trials = max(200, g["trials"] // 2)
    jobs = [dict(case=h, N=N, eps=e, trials=trials, seed=job_seed(args.seed, "E3", h["id"], N, e))
            for h in H1 for N in g["N"] for e in g["eps"]]
    rows = run_parallel(simulate, jobs, args.jobs, "E3 power")
    to_frame(rows).to_csv(out_path("power", args), index=False)
    print("done")
