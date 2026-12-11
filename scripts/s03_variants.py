"""E4, E5, E8 on a subset of cases (two H0 and two H1, small and large tables):

E4  post-processing gamma = 1 (Euclidean) vs gamma = 0.9 (the submitted setting)
E5  adjacency: substitution (N public, Delta1 = 2), add/remove (N noisy, Delta1 = 1),
    legacy (scale 1/eps with true N, as submitted; = 2 eps-DP under substitution)
E8  mechanism: Laplace vs two-sided geometric vs analytic Gaussian (delta = 1e-6);
    the Gaussian is (eps, delta)-DP, so it is not directly comparable to the pure-DP ones.

Output: results/variants_<network>.csv
"""
from common import grid, job_seed, load_hypotheses, out_path, parser, run_parallel
from worker import simulate, to_frame


def pick(cases):
    h0 = sorted([h for h in cases if h["kind"] == "H0"], key=lambda h: h["cells"])
    h1 = sorted([h for h in cases if h["kind"] == "H1"], key=lambda h: h["cmi"])
    return [h0[0], h0[-1], h1[len(h1) // 2], h1[-1]] if len(h0) > 1 else h0 + h1[-2:]


VARIANTS = (
    [("E4", dict(gamma=0.9)), ("E4", dict(gamma=1.0))]
    + [("E5", dict(adjacency=a)) for a in ("substitution", "addremove", "legacy")]
    + [("E8", dict(kind=k)) for k in ("laplace", "geometric", "gaussian")]
)

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    g = grid(args)
    cases = pick(load_hypotheses(args.network))
    Ns = [1000, 5000] if not args.quick else [1000]
    trials = max(200, g["trials"] // 2)
    jobs = []
    for exp, kw in VARIANTS:
        for h in cases:
            for N in Ns:
                for e in g["eps"]:
                    j = dict(case=h, N=N, eps=e, trials=trials, exp=exp, variant=str(kw),
                             seed=job_seed(args.seed, exp, str(kw), h["id"], N, e), **kw)
                    jobs.append(j)
    rows = run_parallel(simulate, jobs, args.jobs, "E4/E5/E8")
    for r, j in zip(rows, jobs):
        r["exp"], r["variant"] = j["exp"], j["variant"]
    to_frame(rows).to_csv(out_path("variants", args), index=False)
    print("done")
