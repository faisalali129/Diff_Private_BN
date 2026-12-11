# Experiments for the revision: Laplace noise and G² CI tests in Bayesian-network learning

This folder contains the code and results for the experiments that `critical_review.pdf`
(Section 6) and Appendix C of `revised_manuscript.tex` list as "must be (re)run before
submission". It replaces the pilot code with one pipeline. Two networks with known
ground truth are used:

| Network | Source | Nodes / arcs | Role |
|---|---|---|---|
| **Insurance** (`data/insurance.bif`) | Binder, Koller, Russell, Kanazawa (1997), *Machine Learning* 29:213–244; bnlearn repository version | 27 / 52, 2–5 states per node | Main data set: the larger benchmark asked for in E7, and a second network for E1–E6 |
| Survey (`data/survey.bif`) | Scutari & Denis (2021), *Bayesian Networks: With Examples in R*; bnlearn repository version | 6 / 6 | The network the manuscript is built on (E1 with DAG-implied nulls) |

Both `.bif` files come from the copies bundled with pgmpy 1.1.2 (`pgmpy/utils/example_models/`),
which are the bnlearn repository files. The code reads them with its own parser, so it does not
need pgmpy or bnlearn at run time.

All data are generated from the published CPTs, so the ground truth is known:
* For single-test experiments (E1–E6, E8), the exact population table P(S, X, Y) is computed
  by variable elimination. Each trial draws its table as Multinomial(N, P). This has the same
  distribution as forward-sampling N records and tabulating them, but costs nothing per record.
* For PC (E7), whole data sets are forward-sampled from the network.

## What maps to what

| Review item | Script | Output |
|---|---|---|
| E1 setup: DAG-implied nulls and real edges, known ground truth | `s00_select_hypotheses.py` | `results/hypotheses_<net>.json`, `tables/hypotheses_<net>.tex` |
| E1, E2: Type I error (tables redrawn under H0) and fixed-table decision reversal | `s01_typeI.py` | `results/typeI_*.csv`, `results/reversal_*.csv/.npz`, `figs/typeI_*.pdf`, `figs/abstain_*.pdf`, `figs/reversal*_*.pdf`, `tables/typeI_*.tex` |
| E3: power on real edges, effect size = conditional mutual information | `s02_power.py` | `results/power_*.csv`, `figs/power_*.pdf`, `tables/power_*.tex` |
| E4 (γ = 0.9 vs 1), E5 (adjacency), E8 (Laplace / geometric / Gaussian) | `s03_variants.py` | `results/variants_*.csv`, `figs/variants_*.pdf` |
| E6: N sweep; checks of Prop. 1, Prop. 2 and Cor. 1 | `s04_nsweep_theory.py` | `results/nsweep_*.csv`, `results/corollary_check_*.csv`, `figs/theory_*.pdf` |
| E7: end-to-end PC under a fixed total budget | `s05_pc_structure.py` | `results/pc_*.csv`, `figs/pc_*_{pcalg,rule5}.pdf`, `tables/pc_*.tex` |
| E10: figures, tables, summary | `s06_figures.py`, `s07_tables.py` | `figs/`, `tables/`, `results/SUMMARY.md` |

The library is in `dpbn/`:

* `bn.py`: BIF parser, exact marginals (variable elimination), forward sampling, d-separation.
* `mechanisms.py`: Laplace, two-sided geometric and analytic Gaussian mechanisms, with three adjacency conventions.
* `postprocess.py`: Equation (pp). γ = 1 uses the closed-form Euclidean simplex projection; 0 < γ < 1 is solved exactly by dual bisection.
* `citests.py`: stratified G², the naive test, the noise-aware Monte Carlo test (Algorithm 3), and the rule of five / abstention.
* `pc.py`: PC-stable skeleton, the table-release model with budget allocation, and skeleton metrics.
* `stats.py`: Wilson intervals, CMI, Cramér's V, and Prop. 2 generalised to non-uniform margins and stratified tables.

## Design decisions (state them in the paper)

1. **Adjacency (E5).** The default is substitution (bounded DP): N is public and the L1 sensitivity of a table is 2, so the Laplace scale is 2/ε.
   * `addremove` uses scale 1/ε and post-processes to the noisy total.
   * `legacy` reproduces the submitted setting (scale 1/ε with the true N). Under substitution adjacency that setting is 2ε-DP.
2. **Post-processing.** The default is γ = 1, where Prop. 1 holds exactly. γ = 0.9 is compared in E4.
3. **Rule of five.** Following Algorithms 1–2 of the revision, a stratum is used only if all its *expected* counts are ≥ 5. When no stratum is left, the test **abstains**, and the PC learner treats an abstention as "fail to reject". `g2_stratified(min_expected=...)` also supports two alternatives:
   * `0`: no rule; df counts only non-empty rows and columns.
   * `-10`: pcalg's heuristic; abstain if n < 10·df.
4. **Release model for PC (E7).** The publisher releases every marginal table the learner could need, before learning starts: all 2-way tables, plus all (2+l)-way tables for l = 1..max_order. On Insurance that is 3,276 tables for max order 1 and 20,826 tables for max order 2. The total budget is split by basic composition, in one of two ways:
   * `uniform`
   * `sqrtcells`: ε_k ∝ √cells_k. This equalises the inflation level κ of Corollary 1 across tables, and is the allocation suggested in the revised guidance section.
5. **MC test.** m = 200 replicates (100 inside PC). The threshold is the ⌈(m+1)(1−α)⌉-th order statistic, and α = 0.05.

## How to run

```bash
pip install -r requirements.txt
./run_all.sh --quick          # smoke test, a few minutes
./run_all.sh --jobs 8         # full grids; ~1.5 h on 2 cores, scales with --jobs
python3 -m pytest -q tests    # 14 unit tests (projection optimality, d-separation, sampler, PC with a d-sep oracle, ...)
```

Every setting has its own deterministic seed (`common.job_seed`), so results do not depend on
how jobs are scheduled. The base seed is 20261029 (`--seed`).

## Not done here (still needed for the paper)

* **E9 baselines.** Priv-PC (Wang et al. 2020) and CURATE (Bhattacharjee & Tandon 2024) at the same total ε are not implemented. Run their reference code against `s05_pc_structure.py`'s data seeds.
* **E7 orientation.** Only skeleton metrics are reported (precision, recall, F1, skeleton SHD). CPDAG orientation is not done.
* **Pilot numbers.** The numbers in the manuscript that came from the pilot (Section 6.4, Fig. 7–8) should be replaced by these results. The fixed-table survey figures (Figs. 2–4) can be replaced by `figs/reversal_hist_survey.pdf` (DAG-implied null).
* **Higher-order tables.** Max order > 2 for Insurance means releasing all 5-way tables (C(27,5) = 80,730). Under basic composition that is hopeless, which is a finding in itself (see `results/SUMMARY.md`).
