#!/usr/bin/env python3
"""Compare the retrieval-frequency curves of the original paper's Figure 3c with the two retrieval rules on the
released checkpoints (and, for contrast, on the other group's checkpoint).

    python -I analysis/selfrag_fig3c_compare.py [per_question_dir] [published.json] [out_prefix]

Defaults in the release: outputs/per_question, outputs/tables/fig3c/selfrag_fig3c_published.json (written by
selfrag_fig3c_read.py) and outputs/tables/fig3c/selfrag_fig3c_compare (.json and .md are written).

For PubHealth and PopQA and for thresholds 0, 0.1, 0.5 and 0.7 (the four points of the published figure) it gives

  frequency   share of questions that retrieve under
                code rule   log p_R / (log p_R + log p_N) > threshold   (run_short_form.py at the pinned commit)
                paper rule  p_R / (p_R + p_N) > threshold               (Appendix A.3 of the paper)
              from the logged first-position log-probabilities (<run>.json_decisions.json);
  normalised  accuracy at the threshold divided by accuracy at threshold 0, where a question that does not
  accuracy    retrieve is scored by its fallback answer: the separate no-retrieval run where one exists (7B),
              otherwise the pre-retrieval answer of the same run. This is an estimate: the fallback is not what
              the script would have generated in every case (Section 7.2 and Appendix E of our paper).

Nothing is generated; no number is typed in except the published values, which come from the JSON file.
"""
import gzip, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_PQ = os.path.join(ROOT, "outputs", "per_question")
_OUT = os.path.join(ROOT, "outputs", "tables", "fig3c")
PQ = sys.argv[1] if len(sys.argv) > 1 else _PQ
PUBLISHED = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_OUT, "selfrag_fig3c_published.json")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(_OUT, "selfrag_fig3c_compare")
THR = [0.0, 0.1, 0.5, 0.7]

# dataset -> [(label, run, separate no-retrieval run or None)]
RUNS = {
    "PubHealth": [("released 7B", "pc_run/out2/pubhealth", "pod_run/out/pubhealth_noret"),
                  ("released 13B", "pod_run/out/pubhealth_13b", None),
                  ("other checkpoint (Llama-3 8B)", "pod_run/replication/arm3/out/pubhealth_llama3", None)],
    "PopQA": [("released 7B", "pc_run/out2/popqa_adaptive", "pc_run/out2/popqa_noret"),
              ("released 13B", "pod_run/out/popqa_13b", None),
              ("other checkpoint (Llama-3 8B)", "pod_run/replication/arm3/out/popqa_wgs_llama3", None)],
}


def load(run):
    p = os.path.join(PQ, *run.split("/")) + ".json"
    d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else json.load(gzip.open(p + ".gz", "rt", encoding="utf-8"))
    dec = p + "_decisions.json"
    d["decisions"] = json.load(open(dec)) if os.path.exists(dec) else []
    return d


def ratios(d):
    lr = np.array([x["logp"]["[Retrieval]"] for x in d["decisions"]])
    ln = np.array([x["logp"]["[No Retrieval]"] for x in d["decisions"]])
    return lr / (lr + ln), np.exp(lr) / (np.exp(lr) + np.exp(ln))


def main():
    pub = json.load(open(PUBLISHED, encoding="utf-8"))
    assert pub["thresholds"] == THR
    res = {"thresholds": THR, "published": {k: {"frequency": v["frequency"], "normalised_accuracy": v["normalised_accuracy"]}
                                             for k, v in pub["panels"].items()}, "runs": {}}
    md = ["# Original Figure 3c against the two retrieval rules", "",
          "Written by `selfrag_fig3c_compare.py`. Published values: `selfrag_fig3c_published.json` "
          "(read from the vector drawing in the arXiv PDF by `selfrag_fig3c_read.py`).", "",
          "## Share of questions that retrieve (%)", "",
          "| Dataset | Source | 0 | 0.1 | 0.5 | 0.7 |", "|---|---|---|---|---|---|"]
    acc_rows = []
    for ds, runs in RUNS.items():
        f = pub["panels"][ds]["frequency"]
        md.append(f"| {ds} | Published figure | " + " | ".join(f"{100 * x:.1f}" for x in f) + " |")
        for lab, run, nr in runs:
            d = load(run)
            code, paper = ratios(d)
            n = len(d["preds"])
            assert len(code) == n
            ret_ok = np.array(d["metric_results"], float)             # the run's own score (it retrieved at 0.2 where do_retrieve)
            did = np.array([bool(x["do_retrieve"]) for x in d["decisions"]])
            fb = np.array(load(nr)["metric_results"], float) if nr else np.array(d["derived"]["noret_match"], float)
            entry = {"n": n, "run": run, "fallback": nr or "pre-retrieval answer of the same run",
                     "retrieved_at_0.2_in_the_run": int(did.sum())}
            for rule, r in (("code", code), ("paper", paper)):
                share = [100 * float((r > t).mean()) for t in THR]
                entry[rule + "_rule_share"] = [round(x, 2) for x in share]
                entry[rule + "_rule_count"] = [int((r > t).sum()) for t in THR]
                md.append(f"| {ds} | {rule} rule, {lab} | " + " | ".join(f"{x:.1f}" for x in share) + " |")
                # largest absolute gap to the published curve over the four points, in points
                entry[rule + "_rule_max_gap_to_published"] = round(max(abs(a - 100 * b) for a, b in zip(share, f)), 2)
                if did.all():                                          # accuracy estimate needs an answer with retrieval for every question
                    acc = [float(np.where(r > t, ret_ok, fb).mean()) for t in THR]
                    entry[rule + "_rule_accuracy"] = [round(100 * a, 2) for a in acc]
                    entry[rule + "_rule_normalised_accuracy"] = [round(a / acc[0], 4) for a in acc]
                    acc_rows.append(f"| {ds} | {rule} rule, {lab} | " + " | ".join(f"{a / acc[0]:.3f}" for a in acc) + " |")
            res["runs"].setdefault(ds, {})[lab] = entry
    md += ["", "## Accuracy relative to threshold 0 (estimate; see the script's docstring)", "",
           "| Dataset | Source | 0 | 0.1 | 0.5 | 0.7 |", "|---|---|---|---|---|---|"]
    for ds in RUNS:
        for k, v in pub["panels"][ds]["normalised_accuracy"].items():
            md.append(f"| {ds} | Published figure ({k.replace('_', ' ')}) | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        md += [r for r in acc_rows if r.startswith(f"| {ds} ")]
    md += ["", "The other checkpoint does not retrieve for every question at 0.2, so its saved run has no answer with "
           "retrieval for the rest and no accuracy estimate is made for it.", ""]
    json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
    open(OUT + ".md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
