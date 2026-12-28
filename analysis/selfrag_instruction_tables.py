"""Tables G2 and L16 of the paper, from the released per-question files.

    python -I analysis/selfrag_instruction_tables.py        (from the repository root; needs numpy)

Reads outputs/instruction_runs/ (written by analysis/export_instruction_runs.py), the README-configuration ARC-Challenge
cells of the baselines and the closed-set Self-RAG runs of Table 2. Writes to outputs/tables/instruction_runs/:

  selfrag_instructions.csv     Table G2: accuracy with the released and with the original paper's instruction, the paired
                               difference, questions gained and lost, exact two-sided McNemar p; on ARC-Challenge also with
                               digit answer keys mapped to letters
  baselines_older_script.csv   Table L16: accuracy per seed and mean of the script of commit 082a201, the mean of the
                               README configuration (Table L1), the difference, and Self-RAG's lead

Intervals: as in analysis/selfrag_baseline_tables.py (95% bootstrap over questions, 10,000 resamples, the same draws).
"""
import gzip, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import selfrag_baseline_tables as BT

SRC = os.path.join("outputs", "instruction_runs")
BT.DEST = os.path.join("outputs", "tables", "instruction_runs")
G2 = [("pubhealth", "7B", "A3_7b_pubhealth_paper"), ("pubhealth", "13B", "A1_13b_pubhealth_paper"),
      ("arc", "7B", "A4_7b_arc_paper"), ("arc", "13B", "A2_13b_arc_paper")]


def mcnemar(gained, lost):
    m = gained + lost
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(gained, lost) + 1)) / 2 ** m) if m else 1.0


def put(row, name, r):
    row[name], row[name + "_lo"], row[name + "_hi"] = r


def main():
    rows = []
    for f, size, run in G2:
        d = json.load(open(os.path.join(SRC, "selfrag", run + ".json"), encoding="utf-8"))
        for scoring in ("script",) + (("mapped",) if f == "arc" else ()):
            new = np.array(d["metric_results"] if scoring == "script" else d["derived"][scoring], float)
            old = BT.selfrag(size, f, scoring)
            R = BT.ci_many([old, new, new - old])
            row = dict(file=f, selfrag=size, run=run, scoring=scoring, n=len(new), published=BT.PUBLISHED_SELFRAG[size][BT.COLUMN[f]],
                       gained=int((new > old).sum()), lost=int((new < old).sum()))
            for name, r in zip(("released", "paper", "difference"), R):
                put(row, name, r)
            row["mcnemar_p"] = mcnemar(row["gained"], row["lost"])
            rows.append(row)
    tri = lambda *names: [x for n in names for x in (n, n + "_lo", n + "_hi")]
    BT.write("selfrag_instructions.csv", ["file", "selfrag", "run", "scoring", "n", "published"] + tri("released", "paper", "difference")
             + ["gained", "lost", "mcnemar_p"], rows)
    rows = []
    for mode in BT.MODES:
        for m in BT.MODELS:
            c = json.load(gzip.open(os.path.join(SRC, "baselines", "%s_%s_arc.json.gz" % (m, mode)), "rt", encoding="utf-8"))
            cur = BT.cell("readme_configuration", "%s_%s_arc" % (m, mode))
            for scoring in ("script", "mapped"):
                V, W = BT.vectors(c, scoring), BT.vectors(cur, scoring)
                v, w = V.mean(axis=0), W.mean(axis=0)
                R = BT.ci_many([v, w, v - w, BT.selfrag("7B", "arc", scoring) - v, BT.selfrag("13B", "arc", scoring) - v])
                row = dict(model=m, mode=mode, scoring=scoring, n=V.shape[1], published=BT.PUBLISHED[(m, mode)][BT.COLUMN["arc"]],
                           empty_answers_share=100 * float(np.mean([p.strip() == "" for s in BT.seeds(c) for p in c["runs"][s]["preds"]])))
                for k, s in enumerate(BT.seeds(c)):
                    row["acc_" + s] = 100 * float(V[k].mean())
                for name, r in zip(("mean", "current_script", "difference", "lead_7b", "lead_13b"), R):
                    put(row, name, r)
                rows.append(row)
    BT.write("baselines_older_script.csv", ["model", "mode", "scoring", "n", "published", "acc_seed0", "acc_seed1", "acc_seed2"]
             + tri("mean", "current_script", "difference", "lead_7b", "lead_13b") + ["empty_answers_share"], rows)


if __name__ == "__main__":
    main()
