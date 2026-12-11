"""E6: N sweep and empirical check of Proposition 1 (scaling in eps*N), Proposition 2 (mean
inflation of the noisy G^2, generalised here to non-uniform margins and stratified tables
projected as a whole -- see dpbn/stats.predicted_noise_term) and Corollary 1 (budget for
bounded inflation).

Naive test only (cheap), no rule of five (min_expected = 0) so that the statistic matches the
theory.  Output: results/nsweep_<network>.csv
"""
import numpy as np

from common import job_seed, load_hypotheses, out_path, parser, run_parallel
from dpbn.mechanisms import Mechanism
from dpbn.stats import predicted_noise_term
from worker import simulate, to_frame

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    H0 = [h for h in load_hypotheses(args.network) if h["kind"] == "H0" and h["margins_positive"]]
    Ns = [250, 500, 1000, 2500, 5000, 10000, 25000] if not args.quick else [1000, 10000]
    eps = list(np.round(np.logspace(-2, 1, 13), 4)) if not args.quick else [0.03, 0.3, 3.0]
    trials = 2000 if not args.quick else 300
    jobs = [dict(case=h, N=N, eps=float(e), trials=trials, tests=("naive",), min_expected=0.0,
                 seed=job_seed(args.seed, "E6", h["id"], N, e))
            for h in H0 for N in Ns for e in eps]
    rows = run_parallel(simulate, jobs, args.jobs, "E6 N sweep")
    for r, j in zip(rows, jobs):
        P = np.asarray(j["case"]["P"])
        var = Mechanism(j["eps"]).variance
        r["pred_noise_term"] = predicted_noise_term(P, j["N"], var)
        r["sim_noise_term"] = r["mean_G2_noisy"] - r["mean_G2_true"]
        # first-order theory applies only when the noise is small next to the smallest cell
        r["noise_sd_over_min_cell"] = np.sqrt(var) / (j["N"] * j["case"]["min_cell_prob"])
        r["theory_valid"] = bool(r["noise_sd_over_min_cell"] < 0.3)
        r["eps_times_N"] = j["eps"] * j["N"]
        r["eps_sqrt_nbar"] = j["eps"] * np.sqrt(j["N"] / j["case"]["cells"])
        # Corollary 1 generalised: smallest eps with predicted noise term <= kappa * df
        k1 = predicted_noise_term(P, j["N"], 1.0)   # noise term per unit variance
        for kappa in (0.1, 0.5):
            var_max = kappa * j["case"]["df"] / k1
            r[f"eps_star_kappa{kappa}"] = Mechanism(1.0).l1 * np.sqrt(2.0 / var_max)
    to_frame(rows).to_csv(out_path("nsweep", args), index=False)
    print("done")
