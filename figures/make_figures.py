#!/usr/bin/env python
"""Figures 1 to 3 of the Self-RAG reproducibility paper.

    python -I figures/make_figures.py                      # reads outputs/tables/final, writes figures/
    TABLES_DIR=... FIG_DIR=... python -I figures/make_figures.py

Reads three saved tables of analysis/selfrag_final_tables.py (CSV): reproduction.csv, ablation.csv and
rule_curve.csv, and the four published points of the original Figure 3c as read by analysis/selfrag_fig3c_read.py
(../fig3c/selfrag_fig3c_published.json beside the tables folder). Nothing is typed in here except labels and the
tolerances of Section 3.4 and Appendix J.

  fig1_reproduction      Figure 1. Our accuracy minus the published one for every run of Table 2, in points, with
                         three bands: 0.25, 0.5 and 1.0 points (Appendix J). Section 3.4 calls a published number
                         reproduced inside the 0.5 band; the marker is filled inside that band and open outside
                         it. A cross marks PubHealth 7B measured from the count of correct claims that the
                         published value implies (the nearest count to published x n / 100).
  fig2_selection_rules   Figure 2. Each selection rule against the released rule on the open-domain sets, with 95%
                         intervals; linear axes, the five rules with large differences in a block of their own.
  fig3_retrieval_rule    Figure 3. Share of questions that retrieve under the rule in the code and the rule in the
                         paper, as a function of the threshold, for every run; black squares on the PubHealth and
                         PopQA panels are the four published points of the original Figure 3c.

Colours: blue #257de0 and orange #f47230 (separable under colour-vision deficiency); every colour distinction is
doubled by marker shape, fill or line style.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))


def _default_tables():
    p = os.path.join(os.path.dirname(HERE), "outputs", "tables", "final")
    if os.path.exists(os.path.join(p, "reproduction.csv")):
        return p
    raise SystemExit("set TABLES_DIR to the folder with reproduction.csv, ablation.csv and rule_curve.csv")


TABLES = os.environ.get("TABLES_DIR") or _default_tables()
FIG_DIR = os.environ.get("FIG_DIR", HERE)
PREFIX = os.environ.get("FIG_PREFIX", "")
TOLERANCE = 0.5                       # Section 3.4: |ours - published| <= 0.5 points
BANDS = (1.0, 0.5, 0.25)              # Appendix J: the three tolerances drawn, widest first
FIG3C = os.environ.get("FIG3C_JSON") or os.path.join(os.path.dirname(TABLES), "fig3c", "selfrag_fig3c_published.json")

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e4e4e4", "#e9eef5"
BAND_SHADES = {1.0: "#f1f4f9", 0.5: "#dfe7f2", 0.25: "#c9d6ea"}
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False,
})
DS_SHORT = {"popqa": "PopQA", "tqa_wgs": "TriviaQA (7,313)", "tqa_full": "TriviaQA (11,313)",
            "pubhealth": "PubHealth", "arc": "ARC-Challenge"}
ORDER = ["popqa", "tqa_wgs", "tqa_full", "pubhealth", "arc"]
MINUS = "\u2212"


def table(name):
    with open(os.path.join(TABLES, name + ".csv"), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    return float(x) if x not in ("", None) else None


def signed(v, nd=1):
    return ("+" if v > 0 else MINUS if v < 0 else "") + ("%.*f" % (nd, abs(v)))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, PREFIX + name + "." + ext), dpi=400, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print("wrote", PREFIX + name)


# ------------------------------------------------------------------ Figure 1: reproduction
def fig1():
    rows = [r for r in table("reproduction") if r["model"] in ("7B", "13B") and r["published"] != ""]
    # the row order of Table 2: PopQA 7B, 13B; TriviaQA 7B on both files, then 13B on both files; PubHealth; ARC-Challenge
    rows.sort(key=lambda r: (0, r["model"] != "7B") if r["dataset"] == "popqa" else
              (1, r["model"] != "7B", ORDER.index(r["dataset"])) if r["dataset"].startswith("tqa") else
              (2 + ORDER.index(r["dataset"]), r["model"] != "7B"))
    fig, ax = plt.subplots(figsize=(4.4, 0.245 * len(rows) + 0.95))
    for b in BANDS:
        ax.axvspan(-b, b, color=BAND_SHADES[b], lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    labels = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        gap = num(r["acc"]) - num(r["published"])
        inside = abs(gap) <= TOLERANCE
        ax.plot(gap, y, "o", color=BLUE, mfc=BLUE if inside else "white", ms=4.6, mec=BLUE, mew=1.1, zorder=3)
        if r["dataset"] == "pubhealth" and r["model"] == "7B":       # the same gap measured from the implied count
            n = int(num(r["n"]))
            ours, implied = round(num(r["acc"]) * n / 100), round(num(r["published"]) * n / 100)
            gap_count = 100.0 * (ours - implied) / n
            # drawn a third of a row above the marker, so that the two can be told apart (0.46 and 0.51 points)
            ax.plot(gap_count, y + 0.33, "x", color=INK, ms=4.4, mew=1.1, zorder=4)
            print("  PubHealth 7B from the implied count: ours %d, implied %d of %d, gap %+.3f" % (ours, implied, n, gap_count))
        ax.text(2.62, y, signed(gap, 2), ha="right", va="center", fontsize=6.5, color=INK)
        labels.append("%s, %s" % (DS_SHORT[r["dataset"]], r["model"]))
        print("  %-28s ours %.3f  published %.1f  gap %+.3f  %s" % (labels[-1], num(r["acc"]), num(r["published"]), gap,
                                                                    "inside the band" if inside else "OUTSIDE the band"))
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels(labels, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-2.25, 2.7)
    ax.set_xticks([-2, -1, -0.5, 0, 0.5, 1, 2])
    ax.set_xticks([-0.25, 0.25], minor=True)                 # the edge of the narrowest band
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.5, color=INK2)
    ax.set_xticklabels([MINUS + "2", MINUS + "1", MINUS + "0.5", "0", "+0.5", "+1", "+2"])
    ax.set_xlabel("Our accuracy minus the published accuracy (points)")
    ax.set_axisbelow(True)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color=BLUE, lw=0, ms=4.6, mec=BLUE, mew=1.1, label="within 0.5 points"),
        Line2D([0], [0], marker="o", color=BLUE, mfc="white", lw=0, ms=4.6, mec=BLUE, mew=1.1, label="outside"),
        Line2D([0], [0], marker="x", color=INK, lw=0, ms=4.2, mew=1.0, label="from implied count"),
        plt.Rectangle((0, 0), 1, 1, fc=BAND_SHADES[0.25], ec="none", label="0.25"),
        plt.Rectangle((0, 0), 1, 1, fc=BAND_SHADES[0.5], ec="none", label="0.5"),
        plt.Rectangle((0, 0), 1, 1, fc=BAND_SHADES[1.0], ec="none", label="1.0")],
        loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=6, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
    fig.subplots_adjust(left=0.30, right=0.975, top=1 - 0.30 / fig.get_figheight(), bottom=0.42 / fig.get_figheight())
    save(fig, "fig1_reproduction")


# ------------------------------------------------------------------ Figure 2: selection rules, open-domain sets
SMALL = [("First passage", "First passage"), ("Relevance only", "Relevance only"), ("Support only", "Support only"),
         ("Drop relevance", "Drop relevance"), ("Drop support", "Drop support"), ("Drop utility", "Drop utility"),
         ("Critique signals only (drop sequence score)", "Drop sequence score"), ("Utility weight 0.5", "Utility weight 0.5")]
LARGE = [("Sequence score only", "Sequence score only"), ("Utility only", "Utility only"),
         ("Random passage (expected)", "Random passage"), ("Pre-retrieval answer", "Pre-retrieval answer"),
         ("Oracle passage", "Oracle passage")]
OPEN_SETS = ["popqa", "tqa_wgs", "tqa_full"]


def fig2():
    abl = {(r["dataset"], r["model"], r["rule"]): r for r in table("ablation")}
    fig, axes = plt.subplots(2, 3, figsize=(5.4, 3.55), sharey="row",
                             gridspec_kw={"height_ratios": [len(SMALL), len(LARGE)]})
    for row, (rules, lim, ticks) in enumerate(((SMALL, (-7.2, 3.2), [-6, -4, -2, 0, 2]), (LARGE, (-36, 21), [-30, -20, -10, 0, 10]))):
        n = len(rules)
        for k, ds in enumerate(OPEN_SETS):
            ax = axes[row][k]
            ax.axvline(0, color=INK2, lw=0.6, zorder=1)
            for j, (rule, _) in enumerate(rules):
                y = n - 1 - j
                if j % 2 == 0:
                    ax.axhspan(y - 0.5, y + 0.5, color="#f6f6f6", lw=0, zorder=0)
                for model, col, mk, dy, ms, fill in (("7B", BLUE, "o", 0.17, 2.8, BLUE), ("13B", ORANGE, "D", -0.2, 2.5, "white")):
                    r = abl.get((ds, model, rule))
                    if r is None:
                        continue
                    lo, hi, d = num(r["dlo"]), num(r["dhi"]), num(r["diff"])
                    assert lim[0] < lo and hi < lim[1], (ds, model, rule, lo, hi)
                    ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
                    ax.plot(d, y + dy, mk, color=col, mfc=fill, ms=ms, mec=col, mew=0.6, zorder=3)
            if row == 0:
                ax.set_title(DS_SHORT[ds], loc="left", pad=3, color=INK)
            ax.set_xlim(*lim)
            ax.set_xticks(ticks)
            ax.set_xticklabels([signed(t, 0) if t else "0" for t in ticks])
            ax.set_ylim(-0.7, n - 0.3)
            ax.set_yticks(range(n - 1, -1, -1))
            ax.set_yticklabels([lab for _, lab in rules], color=INK, fontsize=6.3)
            ax.set_axisbelow(True)
            ax.grid(axis="x")
            ax.tick_params(axis="y", length=0)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color=BLUE, lw=1.0, ms=2.8, label="7B"),
        Line2D([0], [0], marker="D", color=ORANGE, mfc="white", lw=1.0, ms=2.5, mew=0.6, label="13B")],
        loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)
    fig.supxlabel("Difference in accuracy from the released rule (points), with 95% interval", fontsize=7, x=0.6, y=0.004)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.94, bottom=0.115, wspace=0.10, hspace=0.24)
    save(fig, "fig2_selection_rules")


# ------------------------------------------------------------------ Figure 3: retrieval rule
def fig3():
    cur = {}
    for r in table("rule_curve"):
        cur.setdefault((r["dataset"], r["model"]), []).append((num(r["threshold"]), num(r["code_rule"]), num(r["paper_rule"])))
    fig, axes = plt.subplots(2, 3, figsize=(5.4, 3.25), sharex=True, sharey=True)
    axes = axes.ravel()
    pub = json.load(open(FIG3C, encoding="utf-8"))
    published = {"pubhealth": pub["panels"]["PubHealth"]["frequency"], "popqa": pub["panels"]["PopQA"]["frequency"]}
    for k, ds in enumerate(ORDER):
        ax = axes[k]
        ax.axvline(0.2, color=INK2, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
        for model, ls, lw in (("7B", "-", 1.4), ("13B", (0, (1.2, 1.2)), 1.2)):
            if (ds, model) not in cur:
                continue
            pts = sorted(cur[(ds, model)])
            x = [p[0] for p in pts]
            ax.plot(x, [p[1] for p in pts], color=BLUE, lw=lw, ls=ls, zorder=3, solid_capstyle="round")
            ax.plot(x, [p[2] for p in pts], color=ORANGE, lw=lw, ls=ls, zorder=3, solid_capstyle="round")
        if ds in published:
            ax.plot(pub["thresholds"], [100 * v for v in published[ds]], "s", color=INK, mfc=INK, ms=3.0, mew=0, zorder=5, clip_on=False)
            print("  published Figure 3c points,", ds, [round(100 * v, 1) for v in published[ds]])
        ax.set_title(DS_SHORT[ds], loc="left", pad=3, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(-3, 103)
        ax.set_xticks([0, 0.2, 0.5, 0.7, 1.0])
        ax.set_xticklabels(["0", "0.2", "0.5", "0.7", "1"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="both")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelbottom=True)
    axes[5].axis("off")
    fig.legend(handles=[
        Line2D([0], [0], color=BLUE, lw=1.4, label="Rule in the code"),
        Line2D([0], [0], color=ORANGE, lw=1.4, label="Rule in the paper"),
        Line2D([0], [0], color=INK2, lw=1.4, ls="-", label="7B"),
        Line2D([0], [0], color=INK2, lw=1.2, ls=(0, (1.2, 1.2)), label="13B"),
        Line2D([0], [0], color=INK2, lw=0.8, ls=(0, (4, 2.5)), label="Threshold used (0.2)"),
        Line2D([0], [0], marker="s", color=INK, lw=0, ms=3.0, mew=0, label="Original Figure 3c")],
        loc="upper left", bbox_to_anchor=(0.71, 0.445), handlelength=2.2, labelspacing=0.45)
    fig.supxlabel("Retrieval threshold", fontsize=7, x=0.40, y=0.008)
    fig.supylabel("Questions for which passages are retrieved (%)", fontsize=7, x=0.012)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.115, wspace=0.10, hspace=0.36)
    save(fig, "fig3_retrieval_rule")
    print("  curves drawn:", sorted(cur))


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
