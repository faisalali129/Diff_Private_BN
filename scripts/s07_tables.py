"""E10: LaTeX tables (booktabs) and a plain-text summary of the key numbers.

Writes tables/*.tex (\\input{} them in the manuscript) and results/SUMMARY.md.
"""
import json
import math
import os

import numpy as np
import pandas as pd

from common import RESULTS, TABLES, load_hypotheses, parser


def read(name, net):
    p = os.path.join(RESULTS, f"{name}_{net}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def tex_escape(s):
    return (str(s).replace("⊥", r"$\perp$").replace("—", "--").replace("_", r"\_")
            .replace("|", r"$\mid$"))


def write(name, body):
    with open(os.path.join(TABLES, name), "w") as f:
        f.write(body)
    print("wrote", name)


def tab_hypotheses(net):
    H = load_hypotheses(net)
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r"ID & Hypothesis & Table ($s\times r\times c$) & df & CMI (nats) & min.\ cell prob.\\\midrule"]
    for h in H:
        s, r, c = h["shape"]
        rows.append(f"{h['id']} & {tex_escape(h['label'])} & ${s}\\times{r}\\times{c}$ & {h['df']} & "
                    f"{max(h['cmi'], 0):.4f} & {h['min_cell_prob']:.1e}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    write(f"hypotheses_{net}.tex", "\n".join(rows) + "\n")


def tab_typeI(net):
    d = read("typeI", net)
    if d is None:
        return None
    eps = sorted(d["eps"].unique())
    Ns = sorted(d["N"].unique())
    Nsel = [Ns[0], Ns[len(Ns) // 2], Ns[-1]]
    head = " & ".join(f"{e:g}" for e in eps)
    rows = [r"\begin{tabular}{ll" + "c" * len(eps) + "}", r"\toprule",
            f"Case & $N$ & \\multicolumn{{{len(eps)}}}{{c}}{{$\\epsilon$ per table: naive / MC}}\\\\",
            f" & & {head}\\\\\\midrule"]
    for i in dict.fromkeys(d["id"]):
        for N in Nsel:
            s = d[(d["id"] == i) & (d["N"] == N)].set_index("eps")
            cells = " & ".join(f"{s.loc[e, 'naive_reject']:.2f}/{s.loc[e, 'mc_reject']:.3f}" for e in eps)
            rows.append(f"{i} & {N:,} & {cells}\\\\".replace(",", "{,}"))
        rows.append(r"\addlinespace")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    write(f"typeI_{net}.tex", "\n".join(rows) + "\n")
    return d


def tab_power(net):
    d = read("power", net)
    if d is None:
        return None
    eps = sorted(d["eps"].unique())
    Ns = sorted(d["N"].unique())
    Nsel = [Ns[0], Ns[len(Ns) // 2], Ns[-1]]
    rows = [r"\begin{tabular}{lr" + "c" * len(eps) + "c}", r"\toprule",
            f"Case (CMI) & $N$ & \\multicolumn{{{len(eps)}}}{{c}}{{MC power at $\\epsilon$ per table}} & non-private\\\\",
            " & & " + " & ".join(f"{e:g}" for e in eps) + r" & \\\midrule"]
    for i in d.sort_values("cmi")["id"].drop_duplicates():
        for N in Nsel:
            s = d[(d["id"] == i) & (d["N"] == N)].set_index("eps")
            cmi = s["cmi"].iloc[0]
            cells = " & ".join(f"{s.loc[e, 'mc_reject']:.2f}" for e in eps)
            rows.append(f"{i} ({cmi:.3g}) & {N:,} & {cells} & {s['nonprivate_reject'].mean():.2f}\\\\".replace(",", "{,}", 1)
                        .replace(f"{N:,}", f"{N:,}".replace(",", "{,}")))
        rows.append(r"\addlinespace")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    write(f"power_{net}.tex", "\n".join(rows) + "\n")
    return d


def tab_pc(net):
    d = read("pc", net)
    if d is None:
        return None
    out = []
    for rule in dict.fromkeys(d["rule"]):
        s0 = d[d["rule"] == rule]
        rows = [r"\begin{tabular}{rrlrcccc}", r"\toprule",
                r"$N$ & order & method & $\epsilon_{\mathrm{tot}}$ & precision & recall & F1 & SHD\\\midrule"]
        for (N, o), s in s0.groupby(["N", "max_order"]):
            npv = s[s["method"] == "non-private"]
            f = lambda q, m: f"{q[m].mean():.2f}" + (f"\\,$\\pm$\\,{q[m].std():.2f}" if len(q) > 1 else "")
            rows.append(f"{N:,}".replace(",", "{,}") + f" & {o} & non-private & -- & {f(npv,'precision')} & "
                        f"{f(npv,'recall')} & {f(npv,'f1')} & {npv['shd'].mean():.1f}\\\\")
            for meth in ("release+naive", "release+mc"):
                q0 = s[(s["method"] == meth) & (s["alloc"] == "sqrtcells")]
                for e, q in q0.groupby("eps_tot"):
                    rows.append(f" & & {meth.split('+')[1]} & {e:g} & {f(q,'precision')} & {f(q,'recall')} & "
                                f"{f(q,'f1')} & {q['shd'].mean():.1f}\\\\")
            rows.append(r"\addlinespace")
        rows[-1] = r"\bottomrule"
        rows.append(r"\end{tabular}")
        tag = "pcalg" if "pcalg" in rule else "rule5"
        write(f"pc_{net}_{tag}.tex", "\n".join(rows) + "\n")
    return d


def summary(net, lines):
    t, p, v, n, pc = (read(x, net) for x in ("typeI", "power", "variants", "nsweep", "pc"))
    lines.append(f"\n## {net}\n")
    if t is not None:
        lines.append(f"- E1/E2 Type I (rule of five; {t['trials'].iloc[0]} trials/setting, {len(t)} settings): "
                     f"MC test rejection rate {t['mc_reject'].min():.3f}–{t['mc_reject'].max():.3f} "
                     f"(median {t['mc_reject'].median():.3f}); naive test {t['naive_reject'].min():.2f}–{t['naive_reject'].max():.2f}.")
        for e in sorted(t["eps"].unique()):
            s = t[t["eps"] == e]
            lines.append(f"  - eps={e:g}: naive median {s['naive_reject'].median():.2f} (max {s['naive_reject'].max():.2f}); "
                         f"MC max {s['mc_reject'].max():.3f}; max abstention {s['naive_abstain'].max():.2f}")
        bad = t[t["mc_hi"] < 0.05] if "mc_hi" in t else []
        hi = t[t["mc_lo"] > 0.05]
        lines.append(f"  - settings whose MC Wilson 95% interval lies entirely above 0.05: {len(hi)} of {len(t)}"
                     + (": " + "; ".join(f"{r.id} N={r.N} eps={r.eps:g} ({r.mc_reject:.3f})" for r in hi.itertuples()) if len(hi) else ""))
    r = read("reversal", net)
    if r is not None:
        from scipy.stats import chi2
        r = r.assign(ratio=r["fixed_G2_true"] / chi2.ppf(.95, r["df_pop"]))
        s = r[r["eps"] == 0.3]
        if len(s):
            lines.append(f"- E2 fixed-table reversal at eps=0.3, N=1000: range {s['naive_reversal_strict'].min():.3f}–"
                         f"{s['naive_reversal_strict'].max():.3f}; correlation with G2(T)/critical = "
                         f"{np.corrcoef(s['ratio'], s['naive_reversal_strict'])[0,1]:.2f}")
    if p is not None:
        lines.append(f"- E3 power (MC), by case at the largest N / eps=0.1 / eps=1:")
        Nmax = p["N"].max(); N1 = 1000
        for i, s in p.sort_values("cmi").groupby("id", sort=False):
            g = s.set_index(["N", "eps"])["mc_reject"]
            lines.append(f"  - {i} {s['label'].iloc[0]} (CMI {s['cmi'].iloc[0]:.3g}): "
                         f"N={N1}: eps=0.1 {g.get((N1,0.1),np.nan):.2f}, eps=1 {g.get((N1,1.0),np.nan):.2f}; "
                         f"N={Nmax}: eps=0.1 {g.get((Nmax,0.1),np.nan):.2f}, eps=1 {g.get((Nmax,1.0),np.nan):.2f}")
    if v is not None:
        for e, s in v.groupby("exp"):
            h0 = s[s["kind_h"] == "H0"]; h1 = s[s["kind_h"] == "H1"]
            parts = []
            for var, q in h0.groupby("variant"):
                q1 = h1[h1["variant"] == var]
                parts.append(f"{var}: H0 MC max {q['mc_reject'].max():.3f}, naive mean {q['naive_reject'].mean():.2f}; "
                             f"H1 MC mean power {q1['mc_reject'].mean():.2f}")
            lines.append(f"- {e}: " + " | ".join(parts))
    if n is not None:
        ok = n[n["theory_valid"] & (n["pred_noise_term"] > 0.5)]
        if len(ok):
            ratio = ok["sim_noise_term"] / ok["pred_noise_term"]
            lines.append(f"- E6 Prop. 2 (generalised) check: {len(ok)} settings where valid and noise term > 0.5 (smaller terms are within Monte Carlo error); "
                         f"simulated/predicted ratio median {ratio.median():.2f}, IQR {ratio.quantile(.25):.2f}–{ratio.quantile(.75):.2f}, "
                         f"range {ratio.min():.2f}–{ratio.max():.2f}")
        # empirical eps where naive TIE first <= 0.10 vs eps* (kappa=0.5)
        rows = []
        for (i, N), s in n.groupby(["id", "N"]):
            s = s.sort_values("eps")
            okk = s[s["naive_reject"] <= 0.10]
            if len(okk):
                rows.append((i, N, okk["eps"].iloc[0], s["eps_star_kappa0.5"].iloc[0], s["eps_star_kappa0.1"].iloc[0]))
        if rows:
            df = pd.DataFrame(rows, columns=["id", "N", "eps_emp", "eps_k05", "eps_k01"])
            df.to_csv(os.path.join(RESULTS, f"corollary_check_{net}.csv"), index=False)
            r1 = df["eps_emp"] / df["eps_k01"]
            lines.append(f"- E6 Corollary 1 (kappa=0.1): empirical smallest eps with naive TIE<=0.10 divided by predicted eps*: "
                         f"median {r1.median():.2f}, IQR {r1.quantile(.25):.2f}-{r1.quantile(.75):.2f}, range {r1.min():.2f}-{r1.max():.2f} "
                         f"(eps grid step is a factor 1.78)")
            rr = df["eps_emp"] / df["eps_k05"]
            lines.append(f"- E6 Corollary 1: empirical smallest eps with naive TIE<=0.10 divided by predicted eps*(kappa=0.5): "
                         f"median {rr.median():.2f}, range {rr.min():.2f}–{rr.max():.2f} over {len(df)} (case, N) pairs; "
                         f"see results/corollary_check_{net}.csv")
    if pc is not None:
        for rule, s0 in pc.groupby("rule"):
            lines.append(f"- E7 PC skeleton ({rule}), mean over reps:")
            for (N, o), s in s0.groupby(["N", "max_order"]):
                npv = s[s["method"] == "non-private"]
                lines.append(f"  - N={N}, max order {o}: non-private P={npv['precision'].mean():.2f} R={npv['recall'].mean():.2f} "
                             f"F1={npv['f1'].mean():.2f}; K={int(s['K'].max())} released tables")
                for meth in ("release+naive", "release+mc"):
                    for alloc in ("uniform", "sqrtcells"):
                        q = s[(s["method"] == meth) & (s["alloc"] == alloc)].groupby("eps_tot")[["precision", "recall", "f1", "abstain_rate"]].mean()
                        txt = ", ".join(f"ε={e:g}: P={r.precision:.2f}/R={r.recall:.2f}/F1={r.f1:.2f}" for e, r in q.iterrows())
                        lines.append(f"    - {meth} {alloc}: {txt}")


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    lines = ["# Summary of results (auto-generated by scripts/s07_tables.py)"]
    for net in ("insurance", "survey"):
        if not os.path.exists(os.path.join(RESULTS, f"hypotheses_{net}.json")):
            continue
        tab_hypotheses(net)
        tab_typeI(net)
        tab_power(net)
        tab_pc(net)
        summary(net, lines)
    open(os.path.join(RESULTS, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
