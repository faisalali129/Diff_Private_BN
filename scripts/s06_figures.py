"""E10: figures for the paper (PDF, vector).  Reads results/*.csv, writes figs/*.pdf.

Colour code used throughout: naive test = orange, noise-aware MC test = blue (as in the
pilot figures of the revision); sample size N = lightness (darker = larger N) plus marker.
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from common import FIGS, RESULTS, parser

plt.rcParams.update({
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555",
    "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444", "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": .6, "lines.linewidth": 1.6, "legend.frameon": False,
    "pdf.fonttype": 42, "axes.titlesize": 8.5,
})
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7a7a7a"
MARKERS = ["o", "s", "^", "D", "v", "P"]
BLUES = LinearSegmentedColormap.from_list("b", ["#9ec5f4", "#104281"])
ORANGES = LinearSegmentedColormap.from_list("o", ["#f6b99c", "#8f2f08"])


def shade(cmap, i, n):
    return cmap(0.0 if n == 1 else i / (n - 1))


def read(name, net):
    p = os.path.join(RESULTS, f"{name}_{net}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def alpha_line(ax, y=0.05, txt="α = 0.05"):
    ax.axhline(y, color=GRAY, lw=.9, ls=":")


def panel_grid(n, ncol=3, w=2.35, h=1.9):
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), sharey=True, squeeze=False)
    for ax in axs.flat[n:]:
        ax.axis("off")
    return fig, axs.ravel()


# --------------------------------------------------------------------- E1/E2
def fig_typeI(net):
    d = read("typeI", net)
    if d is None:
        return
    ids = list(dict.fromkeys(d["id"]))
    Ns = sorted(d["N"].unique())
    fig, axs = panel_grid(len(ids))
    for ax, i in zip(axs, ids):
        s = d[d["id"] == i]
        for k, N in enumerate(Ns):
            r = s[s["N"] == N].sort_values("eps")
            ax.plot(r["eps"], r["naive_reject"], "-", color=shade(ORANGES, k, len(Ns)), marker=MARKERS[k], ms=3.2,
                    label=f"naive, N={N:,}")
            ax.plot(r["eps"], r["mc_reject"], "-", color=shade(BLUES, k, len(Ns)), marker=MARKERS[k], ms=3.2,
                    label=f"MC, N={N:,}")
        alpha_line(ax)
        lab = s["label"].iloc[0]
        ax.set_title(f"{i}: {lab}\n{int(s['cells'].iloc[0])} cells", fontsize=7.5)
        ax.set_xscale("log"); ax.set_ylim(-.02, 1.02); ax.set_xlabel("ε per table")
    for ax in list(axs)[:: 3]:
        ax.set_ylabel("Type I error")
    h, l = list(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.06), fontsize=6.5)
    fig.tight_layout()
    save(fig, f"typeI_{net}.pdf")

    # abstention under the rule of five
    fig, axs = panel_grid(len(ids))
    for ax, i in zip(axs, ids):
        s = d[d["id"] == i]
        for k, N in enumerate(Ns):
            r = s[s["N"] == N].sort_values("eps")
            ax.plot(r["eps"], r["naive_abstain"], color=shade(BLUES, k, len(Ns)), marker=MARKERS[k], ms=3.2,
                    label=f"N={N:,}")
        ax.set_title(f"{i}: {s['label'].iloc[0]}", fontsize=7.5)
        ax.set_xscale("log"); ax.set_ylim(-.02, 1.02); ax.set_xlabel("ε per table")
    for ax in list(axs)[:: 3]:
        ax.set_ylabel("Abstention rate (rule of five)")
    h, l = list(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.04), fontsize=6.5)
    fig.tight_layout()
    save(fig, f"abstain_{net}.pdf")


def fig_reversal(net):
    d = read("reversal", net)
    if d is None:
        return
    # (a) reversal rate vs eps for fixed tables, coloured by distance of G2(T) to the critical value
    from scipy.stats import chi2
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    d = d.copy()
    d["crit"] = chi2.ppf(.95, d["df_pop"])
    d["ratio"] = d["fixed_G2_true"] / d["crit"]
    for (i, rep), s in d.groupby(["id", "rep"]):
        s = s.sort_values("eps")
        rr = s["ratio"].iloc[0]
        col = ORANGE if rr > 0.6 else BLUE
        ax.plot(s["eps"], s["naive_reversal_strict"], color=col, alpha=.75, lw=1.1, marker="o", ms=2.5)
    ax.plot([], [], color=ORANGE, label="G²(T) > 0.6 × critical value")
    ax.plot([], [], color=BLUE, label="G²(T) ≤ 0.6 × critical value")
    ax.set_xscale("log"); ax.set_ylim(-.02, 1.02); ax.set_xlabel("ε"); ax.set_ylabel("Decision-reversal rate (naive)")
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    save(fig, f"reversal_{net}.pdf")

    # (b) regenerated 'Figure 2' style histograms for the first H0 case, first replicate
    z = np.load(os.path.join(RESULTS, f"reversal_{net}.npz"))
    i0 = d["id"].iloc[0]
    s = d[(d["id"] == i0) & (d["rep"] == 0)].sort_values("eps")
    eps_show = list(s["eps"])[:4]
    fig, axs = plt.subplots(1, len(eps_show), figsize=(1.9 * len(eps_show), 1.9), sharey=False)
    crit = chi2.ppf(.95, s["df_pop"].iloc[0])
    for ax, e in zip(np.atleast_1d(axs), eps_show):
        G = z[f"{i0}|0|{e}"]
        hi = np.quantile(G, .99) * 1.05 + 1
        bins = np.linspace(0, max(hi, crit * 1.5), 40)
        ax.hist(G[G < crit], bins=bins, color=BLUE, alpha=.85, label="fail to reject")
        ax.hist(G[G >= crit], bins=bins, color=ORANGE, alpha=.85, label="reject")
        ax.axvline(crit, color="#222", ls="--", lw=.9)
        ax.axvline(s["fixed_G2_true"].iloc[0], color=GRAY, lw=.9)
        rate = (G >= crit).mean()
        ax.set_title(f"ε = {e:g}: reject {rate:.1%}", fontsize=7.5)
        ax.set_xlabel("noisy G²"); ax.grid(False)
    np.atleast_1d(axs)[0].set_ylabel("releases")
    np.atleast_1d(axs)[0].legend(fontsize=6)
    fig.suptitle(f"{s['label'].iloc[0]} (fixed table, N=1000); dashed: χ² critical value {crit:.3f}; "
                 f"gray: non-private G² = {s['fixed_G2_true'].iloc[0]:.2f}", fontsize=7.5, y=1.04)
    fig.tight_layout()
    save(fig, f"reversal_hist_{net}.pdf")


# ------------------------------------------------------------------------ E3
def fig_power(net):
    d = read("power", net)
    if d is None:
        return
    d = d.sort_values("cmi")
    ids = list(dict.fromkeys(d["id"]))
    Ns = sorted(d["N"].unique())
    fig, axs = panel_grid(len(ids), ncol=4, w=2.0)
    for ax, i in zip(axs, ids):
        s = d[d["id"] == i]
        for k, N in enumerate(Ns):
            r = s[s["N"] == N].sort_values("eps")
            ax.plot(r["eps"], r["mc_reject"], color=shade(BLUES, k, len(Ns)), marker=MARKERS[k], ms=3,
                    label=f"MC, N={N:,}")
            ax.plot(r["eps"], r["nonprivate_reject"], color=shade(BLUES, k, len(Ns)), lw=.8, ls=":")
        ax.axhline(.8, color=GRAY, lw=.8, ls=":")
        ax.set_title(f"{i}: {s['label'].iloc[0]}\nCMI = {s['cmi'].iloc[0]:.3g}", fontsize=7)
        ax.set_xscale("log"); ax.set_ylim(-.02, 1.02); ax.set_xlabel("ε per table")
    for ax in list(axs)[:: 4]:
        ax.set_ylabel("Power (MC test)")
    h, l = list(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.05), fontsize=6.5)
    fig.text(.5, -.01, "dotted: non-private G² test on the same tables; gray dotted: power 0.8", ha="center", fontsize=6.5)
    fig.tight_layout()
    save(fig, f"power_{net}.pdf")


# ---------------------------------------------------------------- E4, E5, E8
def fig_variants(net):
    d = read("variants", net)
    if d is None:
        return
    exps = [("E4", "post-processing γ"), ("E5", "adjacency"), ("E8", "mechanism")]
    ids = list(dict.fromkeys(d["id"]))
    N0 = d["N"].min()
    fig, axs = plt.subplots(len(exps), len(ids), figsize=(1.9 * len(ids), 1.75 * len(exps)), sharey=True, squeeze=False)
    cols = [BLUE, ORANGE, AQUA]
    for r, (e, title) in enumerate(exps):
        s = d[(d["exp"] == e) & (d["N"] == N0)]
        vs = list(dict.fromkeys(s["variant"]))
        for c, i in enumerate(ids):
            ax = axs[r, c]
            for k, v in enumerate(vs):
                q = s[(s["variant"] == v) & (s["id"] == i)].sort_values("eps")
                lab = v.split(":")[1].strip(" '}")
                ax.plot(q["eps"], q["mc_reject"], color=cols[k], marker=MARKERS[k], ms=3, label=f"MC, {lab}")
                ax.plot(q["eps"], q["naive_reject"], color=cols[k], ls="--", lw=1, label=f"naive, {lab}")
            if q["kind_h"].iloc[0] == "H0":
                alpha_line(ax)
            ax.set_xscale("log"); ax.set_ylim(-.02, 1.02)
            if r == 0:
                ax.set_title(f"{i}: " + q["label"].iloc[0].replace(" | ", "\n| "), fontsize=6.5)
            if r == len(exps) - 1:
                ax.set_xlabel("ε per table")
            if c == 0:
                ax.set_ylabel(f"{e}: {title}\nrejection rate")
        axs[r, -1].legend(fontsize=5.8, loc="center left", bbox_to_anchor=(1.02, .5))
    fig.suptitle(f"N = {N0:,}. Solid: MC test; dashed: naive test. H0 panels: Type I error; H1 panels: power.",
                 fontsize=7.5, y=1.01)
    fig.tight_layout()
    save(fig, f"variants_{net}.pdf")


# ------------------------------------------------------------------------ E6
def fig_theory(net):
    d = read("nsweep", net)
    if d is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
    ax = axs[0]
    ids = list(dict.fromkeys(d["id"]))
    for k, i in enumerate(ids):
        s = d[(d["id"] == i) & d["theory_valid"] & (d["pred_noise_term"] > 0.5)]
        if len(s):
            ax.scatter(s["pred_noise_term"], s["sim_noise_term"].clip(lower=1e-4), s=14, marker=MARKERS[k % 6],
                       color=[BLUE, ORANGE, AQUA, YELLOW, "#e87ba4", "#008300"][k % 6], edgecolor="white", lw=.5,
                       label=f"{i} ({s['label'].iloc[0]})", zorder=3)
    lim = [0.3, 3e3]
    ax.plot(lim, lim, color=GRAY, ls=":", lw=.9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted noise term (Prop. 2, general margins)"); ax.set_ylabel(r"simulated $E[\tilde G^2]-E[G^2]$")
    ax.legend(fontsize=5.5, loc="upper left")
    ax.set_title("(a) first-order theory, where it applies", fontsize=8)
    ax = axs[1]
    for k, i in enumerate(ids):
        s = d[d["id"] == i]
        ax.scatter(s["eps_sqrt_nbar"], s["naive_reject"], s=7, alpha=.7, marker=MARKERS[k % 6],
                   color=[BLUE, ORANGE, AQUA, YELLOW, "#e87ba4", "#008300"][k % 6], label=i, lw=0)
    alpha_line(ax)
    ax.set_xscale("log"); ax.set_ylim(-.02, 1.02)
    ax.set_xlabel(r"$\epsilon\sqrt{\bar n}$   ($\bar n$ = N / cells)"); ax.set_ylabel("naive Type I error")
    ax.set_title(r"(b) naive Type I error vs $\epsilon\sqrt{\bar n}$, all N (Cor. 1)", fontsize=8)
    ax.legend(fontsize=6, markerscale=1.5)
    fig.tight_layout()
    save(fig, f"theory_{net}.pdf")


# ------------------------------------------------------------------------ E7
def fig_pc(net):
    d = read("pc", net)
    if d is None:
        return
    rules = list(dict.fromkeys(d["rule"]))
    Ns = sorted(d["N"].unique()); orders = sorted(d["max_order"].unique())
    combos = [(N, o) for o in orders for N in Ns]
    for rule in rules:
        fig, axs = plt.subplots(3, len(combos), figsize=(2.2 * len(combos), 5.4), sharey="row", squeeze=False)
        for c, (N, o) in enumerate(combos):
            s = d[(d["N"] == N) & (d["max_order"] == o) & (d["rule"] == rule)]
            npv = s[s["method"] == "non-private"]
            for r, metric in enumerate(["precision", "recall", "f1"]):
                ax = axs[r, c]
                for k, (meth, alloc, col, ls) in enumerate([("release+naive", "uniform", ORANGE, "--"),
                                                            ("release+naive", "sqrtcells", ORANGE, "-"),
                                                            ("release+mc", "uniform", BLUE, "--"),
                                                            ("release+mc", "sqrtcells", BLUE, "-")]):
                    q = s[(s["method"] == meth) & (s["alloc"] == alloc)].groupby("eps_tot")[metric].agg(["mean", "std"])
                    ax.errorbar(q.index, q["mean"], yerr=q["std"], color=col, ls=ls, marker="o" if "mc" in meth else "s",
                                ms=3, capsize=1.5, lw=1.2, label=f"{'MC' if 'mc' in meth else 'naive'} test, {alloc}")
                ax.axhline(npv[metric].mean(), color="#222", lw=.9, ls=":", label="non-private PC")
                ax.set_xscale("log"); ax.set_ylim(-.02, 1.02)
                if r == 0:
                    ax.set_title(f"N = {N:,}, max order {o}", fontsize=7.5)
                if r == 2:
                    ax.set_xlabel("total ε (all released tables)")
                if c == 0:
                    ax.set_ylabel({"precision": "edge precision", "recall": "edge recall", "f1": "F1"}[metric])
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.04), fontsize=6.5)
        fig.tight_layout()
        tag = "pcalg" if "pcalg" in rule else "rule5"
        save(fig, f"pc_{net}_{tag}.pdf")


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    nets = ["insurance", "survey"]
    for net in nets:
        for f in (fig_typeI, fig_reversal, fig_power, fig_variants, fig_theory, fig_pc):
            try:
                f(net)
            except Exception as ex:   # keep going so one missing result does not block the rest
                print(f"[skip] {f.__name__}({net}): {ex}")
