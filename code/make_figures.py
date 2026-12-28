# -*- coding: utf-8 -*-
"""Generate manuscript figures (vector PDF) from the frozen confirmatory analysis outputs.
Final figure numbering matches the manuscript order: Fig.1 forest, Fig.2 eta curves,
Fig.3 delta-vs-S3 heatmaps, Fig.4 two-part, Fig.5 diagnostics; Fig.A1 absolute heatmaps (appendix).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from config import ROOT, RESULTS

FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

A = json.load(open(os.path.join(RESULTS, "confirmatory_analysis.json"), encoding="utf-8"))
S = json.load(open(os.path.join(RESULTS, "confirmatory_supportive.json"), encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 9.2, "axes.labelsize": 8.8,
    "legend.fontsize": 7.6, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

SCEN = ["N0", "N1_0.1", "N1_0.2", "N1_0.3", "N2_0.1", "N2_0.2", "N2_0.3",
        "N3_0.1", "N3_0.2", "N3_0.3", "N3b_0.2", "N3b_0.3"]
SCEN_SHORT = ["N0", "N1\n0.1", "N1\n0.2", "N1\n0.3", "N2\n0.1", "N2\n0.2", "N2\n0.3",
              "N3\n0.1", "N3\n0.2", "N3\n0.3", "N3b\n0.2", "N3b\n0.3"]
SELS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S9b", "S10", "S11", "S12", "S13a", "S13b"]
MECH_COL = {"N1": "#1f77b4", "N2": "#d62728", "N3": "#2ca02c", "N3b": "#9467bd"}


def fig1_forest():
    C = A["contrasts"]
    p1 = ["H1a_P1", "H1b_P1", "H1c_P1", "H2_P1", "H3a_P1", "H3b_P1", "H3d_P1", "H4a_P1", "H4b_P1"]
    p2 = ["H1a_P2", "H1b_P2", "H1c_P2", "H2_P2", "H3a_P2", "H3b_P2", "H3d_P2", "H4a_P2", "H4b_P2"]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.9))
    for ax, keys, title, xlab in (
            (axes[0], p1, "(a) P1: paired regret difference", "Mean paired difference (BCa 95% CI)"),
            (axes[1], p2, "(b) P2: paired MisSel difference", "Mean paired difference (BCa 95% CI)")):
        y = np.arange(len(keys))[::-1]
        for yy, k in zip(y, keys):
            r = C[k]
            col = "#b2182b" if r["reject_holm"] else "#4d4d4d"
            ax.plot(r["bca_ci95"], [yy, yy], color=col, lw=1.4)
            if k in ("H1b_P1", "H4a_P1", "H1b_P2", "H4a_P2"):
                ax.plot(r["mean"], yy, marker="o", mfc="white", mec="#2166ac", mew=1.3, ms=4.2)
            else:
                ax.plot(r["mean"], yy, marker="o", color=col, ms=4.2)
        ax.axvline(0, color="0.3", ls=":", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(keys)
        ax.set_xlabel(xlab, fontsize=7.0)
        ax.set_title(title, fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=6.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles = [Line2D([0], [0], color="#b2182b", marker="o", lw=1.2, ms=4, label="Holm-significant"),
               Line2D([0], [0], color="#4d4d4d", marker="o", lw=1.2, ms=4, label="Not significant"),
               Line2D([0], [0], color="#2166ac", marker="o", mfc="white", mew=1.2, lw=0, ms=4.5, label="TOST equivalence")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.5, -0.045), handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIG, "fig1_forest.pdf"))
    plt.close(fig)


def fig2_eta():
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.45))
    styles = {"N1": ("o", "#1f77b4", "Symmetric (N1)"),
              "N2": ("s", "#d62728", "Asymmetric (N2)"),
              "N3": ("^", "#2ca02c", "Instance-dependent (N3)")}
    for metric, ax, ylab, title in (
            ("regret", axes[0], "Mean selection regret (P1)", "(a) Selection regret"),
            ("mis", axes[1], "Mis-selection rate at $\\varepsilon^*=0.01$ (P2)", "(b) Mis-selection")):
        table = A["table_" + ("regret" if metric == "regret" else "mis")]
        base = table["N0"]["S3"]
        ax.axhline(base, color="0.45", ls="--", lw=1, label="S3 clean (N0)")
        for fam, (mk, col, lab) in styles.items():
            xs = [0.1, 0.2, 0.3]
            ys = [table[f"{fam}_{x}"]["S3"] for x in xs]
            ax.plot(xs, ys, marker=mk, color=col, lw=1.6, ms=4.5, label=f"S3, {lab}")
        # S12 under instance-dependent N3 only (explicitly labelled; N3 is the crossover regime)
        ys12 = [table[f"N3_{x}"]["S12"] for x in [0.1, 0.2, 0.3]]
        ax.plot([0.1, 0.2, 0.3], ys12, color="0.25", ls=":", lw=1.3, marker="D", ms=3.4,
                mfc="white", mew=1.1, label="S12, N3 (5% clean ref.)")
        ax.set_xlabel("Nominal noise rate $\\eta$")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.set_xticks([0.1, 0.2, 0.3])
        ax.set_xlim(0.07, 0.33)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7.0, handlelength=1.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_eta_curves.pdf"))
    plt.close(fig)


def _heatmap(M, ax, cmap, norm, title, fmt):
    # vector QuadMesh (no embedded raster image)
    rows, cols = M.shape
    xedges = np.arange(cols + 1) - 0.5
    yedges = np.arange(rows + 1) - 0.5
    im = ax.pcolormesh(xedges, yedges, M, cmap=cmap, norm=norm, shading="flat",
                       edgecolors="none", antialiased=False)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_yticks(range(rows))
    ax.set_yticklabels(SELS, fontsize=7.6)
    ax.set_xticks(range(cols))
    ax.set_xticklabels(SCEN_SHORT, fontsize=7.2)
    ax.axhline(2.5, color="white", lw=2)
    ax.axvline(0.5, color="white", lw=2)
    ax.axvline(3.5, color="white", lw=1)
    ax.axvline(6.5, color="white", lw=1)
    ax.axvline(9.5, color="white", lw=1)
    ax.set_title(title, loc="left", fontsize=8.8)
    return im


def fig3_heatmap_delta():
    tr = A["table_regret"]; tm = A["table_mis"]
    M1 = np.array([[tr[sc][s] - tr[sc]["S3"] for sc in SCEN] for s in SELS], float)
    M2 = np.array([[tm[sc][s] - tm[sc]["S3"] for sc in SCEN] for s in SELS], float)
    fig, axes = plt.subplots(2, 1, figsize=(5.3, 5.5), sharex=True)
    for ax, M, title, lim, fmt, cmap in (
            (axes[0], M1, "(a) Regret difference vs S3 (blue = better, red = worse)", 0.045, "{:.3f}", "RdBu_r"),
            (axes[1], M2, "(b) MisSel difference vs S3 (blue = better, red = worse)", 0.35, "{:.2f}", "RdBu_r")):
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        im = _heatmap(M, ax, cmap, norm, title, fmt)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, extend="both", drawedges=True)
        cb.dividers.set_linewidth(0.0)
        cb.ax.tick_params(labelsize=7.2)
    fig.text(0.5, 0.005, "Columns: N0; N1/N2/N3 at nominal $\\eta$ = 0.1/0.2/0.3; N3b at $\\eta$ = 0.2/0.3. "
             "White lines separate N0 and noise-mechanism blocks.", ha="center", fontsize=7.0, color="0.3")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(os.path.join(FIG, "fig3_heatmap_delta.pdf"))
    plt.close(fig)

    # Absolute-value heatmaps for the appendix
    M1a = np.array([[tr[sc][s] for sc in SCEN] for s in SELS], float)
    M2a = np.array([[tm[sc][s] for sc in SCEN] for s in SELS], float)
    fig, axes = plt.subplots(2, 1, figsize=(5.3, 5.5), sharex=True)
    for ax, M, cmap, title in (
            (axes[0], M1a, "viridis_r", "(a) Mean clean-test regret (absolute)"),
            (axes[1], M2a, "magma_r", "(b) Mis-selection rate at $\\varepsilon^*=0.01$ (absolute)")):
        im = _heatmap(M, ax, cmap, None, title, "")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, drawedges=True)
        cb.dividers.set_linewidth(0.0)
        cb.ax.tick_params(labelsize=7.2)
    fig.text(0.5, 0.005, "Columns as in Fig. 3. White lines separate N0 and noise-mechanism blocks.",
             ha="center", fontsize=7.0, color="0.3")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(os.path.join(FIG, "figH1_heatmap_absolute.pdf"))
    plt.close(fig)


def fig4_twopart():
    TP = S["two_part"]
    names = ["H1a_P2", "H1b_P2", "H1c_P2", "H2_P2", "H3a_P2", "H3b_P2", "H3d_P2", "H4a_P2", "H4b_P2"]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.4))
    y = np.arange(len(names))[::-1]
    ax = axes[0]
    for yy, n in zip(y, names):
        lg = TP[n]["logistic"]
        orv, lo, hi = lg["or"], lg["or_ci95"][0], lg["or_ci95"][1]
        col = "#b2182b" if lg["p"] < 0.05 else "#4d4d4d"
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.4)
        ax.plot(orv, yy, marker="s", color=col, ms=4.2)
        ax.text(hi * 1.12, yy, f"{orv:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=6.0, color=col)
    ax.axvline(1, color="0.3", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.8)
    ax.set_xlim(0.45, 160)
    ax.set_xlabel("Odds ratio for MisSel (log scale)", fontsize=7.2)
    ax.set_title("(a) Logistic model: odds of mis-selection", fontsize=8, loc="left")
    ax.tick_params(axis="x", labelsize=6.2)
    ax = axes[1]
    for yy, n in zip(y, names):
        cr = TP[n]["conditional_regret"]
        if cr is None:
            continue
        m, lo, hi = cr["mean_diff"], cr["boot_ci95"][0], cr["boot_ci95"][1]
        sig = (lo > 0) or (hi < 0)
        col = "#b2182b" if sig else "#4d4d4d"
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.4)
        ax.plot(m, yy, marker="o", color=col, ms=4.2)
        ax.text(hi + 0.0018, yy, f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=6.0, color=col)
    ax.axvline(0, color="0.3", ls=":", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.8)
    ax.set_xlim(-0.014, 0.105)
    ax.set_xlabel("Conditional regret difference among MisSel=1 (bootstrap 95% CI)", fontsize=7.2)
    ax.set_title("(b) Conditional regret among mis-selected cases", fontsize=8, loc="left")
    ax.tick_params(axis="x", labelsize=6.2)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig4_two_part.pdf"))
    plt.close(fig)


def fig5_diagnostics():
    em = A["em"]
    fig, axes = plt.subplots(2, 2, figsize=(5.35, 5.55))
    SC_TICK = ["N0", "1.1", "1.2", "1.3", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "b.2", "b.3"]
    scs = SCEN
    x = np.arange(len(scs))

    # (a) macro class flip rate: true T vs estimated T / symmetric estimator, coloured by mechanism
    ax = axes[0, 0]
    ax.plot([0, 0.40], [0, 0.40], color="0.55", ls="--", lw=0.9, label="$y=x$")
    for sc in scs:
        fam = "N0" if sc == "N0" else sc.split("_")[0]
        col = "0.55" if fam == "N0" else MECH_COL[fam]
        xt = em[sc]["eta_true"]; xh = em[sc]["eta_hat"]; xs = em[sc]["eta_sym"]
        ax.plot(xt, xh, "o", color=col, ms=4.8, mec="white", mew=0.5)
        ax.plot(xt, xs, "^", color=col, ms=4.4, mfc="white", mew=1.1)
        if sc in ("N0", "N1_0.3", "N2_0.3", "N3_0.3", "N3b_0.3"):
            ax.annotate({"N0": "N0", "N1_0.3": "N1 .3", "N2_0.3": "N2 .3", "N3_0.3": "N3 .3", "N3b_0.3": "N3b .3"}[sc],
                        (xt, xh), textcoords="offset points", xytext=(4, 3), fontsize=7.0, color=col)
    ax.set_xlabel("Macro class flip rate of true $T$")
    ax.set_ylabel("Estimated macro flip rate")
    ax.set_xlim(0, 0.41); ax.set_ylim(0, 0.41)
    ax.set_title("(a) Transition-matrix noise scale", loc="left")
    h = [Line2D([0], [0], marker="o", color=MECH_COL[k], lw=0, ms=4.8, label=k) for k in ("N1", "N2", "N3", "N3b")]
    h += [Line2D([0], [0], marker="o", color="0.3", lw=0, ms=4.8, label="$\\hat{\\eta}$ (full $T$)"),
          Line2D([0], [0], marker="^", color="0.3", mfc="white", lw=0, ms=4.8, label="$\\eta_{\\mathrm{sym}}$")]
    ax.legend(handles=h, frameon=False, fontsize=7.0, loc="upper left", ncol=2, handletextpad=0.25, columnspacing=0.8)

    # (b) diag MAE and NegRate (S9, T-hat); legend outside the axes
    ax = axes[0, 1]
    ax.bar(x - 0.2, [em[s]["diag_mae"] for s in scs], width=0.38, color="#7570b3", label="diag. MAE")
    ax.bar(x + 0.2, [em[s]["neg_rate"] for s in scs], width=0.38, color="#d95f02", label="NegRate ($\\hat{T}$, S9)")
    ax.set_xticks(x); ax.set_xticklabels(SC_TICK, fontsize=7.2, rotation=90)
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) $\\hat{T}$ error and negative losses", loc="left", pad=21)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right", bbox_to_anchor=(1.0, 1.015), ncol=2,
              handletextpad=0.3, columnspacing=0.8)

    # (c) memoriser share; legend outside the axes
    ax = axes[1, 0]
    for sel, col, mk in (("S3", "#1b9e77", "o"), ("S5", "#d95f02", "s"), ("S9", "#7570b3", "^"), ("S13b", "#e7298a", "v")):
        ax.plot(x, [A["memoriser_share"][s][sel] for s in scs], marker=mk, color=col, lw=1.2, ms=3.6, label=sel)
    ax.set_xticks(x); ax.set_xticklabels(SC_TICK, fontsize=7.2, rotation=90)
    ax.set_ylabel("Memoriser share"); ax.set_ylim(-0.02, 0.84)
    ax.set_title("(c) Memoriser share of selections", loc="left", pad=19)
    ax.legend(frameon=False, fontsize=7.2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.015),
              handletextpad=0.3, columnspacing=0.8)

    # (d) family share at key scenarios
    ax = axes[1, 1]
    fams = ["HGB", "XGB", "RF", "LR", "MLP", "kNN"]
    cols = {"HGB": "#66c2a5", "XGB": "#fc8d62", "RF": "#8da0cb", "LR": "#e78ac3", "MLP": "#a6d854", "kNN": "#ffd92f"}
    key = ["N0", "N2_0.3", "N3_0.3"]
    labels, data = [], []
    for sel in ("S3", "S5"):
        for sc in key:
            cnt = A["family_share"][sc][sel]
            tot = sum(cnt.values())
            labels.append(f"{sel}\n" + sc.replace("_", " "))
            data.append({f: cnt.get(f, 0) / tot for f in fams})
    xb = np.arange(len(labels)); bot = np.zeros(len(labels))
    for f in fams:
        vals = np.array([d[f] for d in data])
        ax.bar(xb, vals, bottom=bot, color=cols[f], label=f, width=0.70)
        bot += vals
    ax.set_xticks(xb); ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("Family share"); ax.set_ylim(0, 1.0)
    ax.set_title("(d) Selected family share", loc="left")
    ax.legend(frameon=False, fontsize=7.0, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.20),
              handlelength=1.2, columnspacing=0.7, handletextpad=0.3)
    fig.tight_layout(h_pad=1.8, w_pad=1.3)
    fig.savefig(os.path.join(FIG, "fig5_diagnostics.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig1_forest()
    fig2_eta()
    fig3_heatmap_delta()
    fig4_twopart()
    fig5_diagnostics()
    print("figures written to", FIG)
