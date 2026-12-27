#!/usr/bin/env python
"""Tables of Section 9 and Appendix I (replication beyond the released setup), with the functions, the seed and
the resampling stream of analysis/selfrag_final_tables.py.

Run from the repository root:
    DATA_DIR=data python -I analysis/selfrag_replication_tables.py
Environment: RUN_OUTPUTS, DATA_DIR as for selfrag_final_tables.py; OUT_DIR (default outputs/tables/replication).

Writes
    ablation.csv             every selection rule against the released rule, for each replication run (same columns
                             as outputs/tables/final/ablation.csv)
    contrasts.csv            paired differences between two runs on the same questions (other passage list, other
                             stack, other GPU type, retrieval forced)
    passage_list_split.csv   accuracy of the two passage lists where the _w_gs run selected a passage without a
                             retriever identifier, and elsewhere
    retrieval.csv            questions each run retrieved for, and the share each rule retrieves for at five thresholds

Subsets: "TriviaQA, plain list, shared questions" is the 11,313-question run restricted to the 7,313 questions of
the _w_gs file, in that file's order; "where it retrieved" is the README-command run of the other checkpoint
restricted to the questions it retrieved for.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selfrag_final_tables as F  # noqa: E402  (functions only; its main() is not run)

OUT = os.environ.get("OUT_DIR", os.path.join("outputs", "tables", "replication"))
REP = F.RUNS + "/pod_run/replication/"
EV = F.EV
POP_W, POP_P = EV + "popqa_longtail_w_gs.jsonl", EV + "popqa_longtail.jsonl"
TQ_W, TQ_P = EV + "triviaqa_test_w_gs.jsonl", EV + "triviaqa_test.jsonl"
PUB = F.PC + "health_claims_processed.jsonl"
THRESHOLDS = (0.0, 0.1, 0.2, 0.5, 0.7)


def gold(path):
    """(reference lists, identifiers, per question which of the first ten passages has no retriever identifier).
    Reads the unpacked file, or the member of eval_data.zip when the file is not unpacked."""
    import io, json, zipfile
    if os.path.exists(path):
        fh = open(path, encoding="utf-8")
    else:
        z = os.path.join(os.path.dirname(os.path.dirname(path.rstrip("/"))), "eval_data.zip")
        fh = io.TextIOWrapper(zipfile.ZipFile(z).open("eval_data/" + os.path.basename(path)), encoding="utf-8")
    golds, ids, noid = [], [], []
    with fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            golds.append(r["answers"] if "answers" in r else [r["answerKey"]])
            ids.append(r.get("id"))
            c = r["ctxs"][:10]
            noid.append(["id" not in x for x in c] + [False] * (10 - len(c)))
    return golds, ids, np.array(noid)


def subset(run, idx):
    idx = list(idx)
    out = dict(run)
    out["n"] = len(idx)
    for k in ("preds", "P", "noret_text"):
        out[k] = [run[k][i] for i in idx]
    out["prompts"] = None
    for k in ("saved_metric", "npass", "score", "rel", "sup", "use", "seq", "has_sup", "has_use"):
        out[k] = run[k][idx]
    if run["dec"] is not None:
        out["dec"] = {k: v[idx] for k, v in run["dec"].items()}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    F.OUT = OUT
    G = {p: gold(p) for p in (POP_W, POP_P, TQ_W, TQ_P, PUB)}
    load = lambda rel: F.load_run(rel)
    pop7 = load(F.RUNS + "/pc_run/out2/popqa_adaptive.json")
    pub7 = load(F.RUNS + "/pc_run/out2/pubhealth.json")
    tqw = load(F.RUNS + "/pod_run/out/triviaqa_adaptive.json")
    tqf = load(F.RUNS + "/pod_run/out/triviaqa_full_adaptive.json")
    pos = {q: i for i, q in enumerate(G[TQ_P][1])}
    shared = [pos[q] for q in G[TQ_W][1]]
    tqf_sh = subset(tqf, shared)
    gold_tq_sh = [G[TQ_P][0][i] for i in shared]
    assert gold_tq_sh == G[TQ_W][0]
    a3 = load(REP + "arm3/out/popqa_wgs_llama3.json")
    a3_ret = [i for i in range(a3["n"]) if a3["npass"][i] > 0]
    runs = [  # label, run, gold answers, closed
        ("PopQA, 7B, pinned stack on the H100", load(REP + "control_pinned/out/popqa_wgs_7b_pinned.json"), G[POP_W][0], False),
        ("PubHealth, 7B, pinned stack on the H100", load(REP + "control_pinned/out/pubhealth_7b_pinned.json"), G[PUB][0], True),
        ("PopQA, 7B, plain list", load(REP + "arm1/out/popqa_longtail_7b.json"), G[POP_P][0], False),
        ("TriviaQA, 7B, plain list, shared questions", tqf_sh, gold_tq_sh, False),
        ("PopQA, 7B, current stack", load(REP + "arm2/out/popqa_wgs_7b_new.json"), G[POP_W][0], False),
        ("PubHealth, 7B, current stack", load(REP + "arm2/out/pubhealth_7b_new.json"), G[PUB][0], True),
        ("PopQA, 7B, current stack, one space after the passage marker", load(REP + "arm2/out/popqa_wgs_7b_new_paraspace.json"), G[POP_W][0], False),
        ("PopQA, other checkpoint, README command, where it retrieved", subset(a3, a3_ret), [G[POP_W][0][i] for i in a3_ret], False),
        ("PopQA, other checkpoint, retrieval forced", load(REP + "arm3/out/popqa_wgs_llama3_always.json"), G[POP_W][0], False),
        ("PubHealth, other checkpoint, retrieval forced", load(REP + "arm3/out/pubhealth_llama3_always.json"), G[PUB][0], True),
    ]
    vec, abl, ret = {}, [], []
    for label, run, golds, closed in runs:
        assert run["n"] == len(golds), label
        sc = F.Scorer(run, golds, closed)
        has_pre = run["noret_text"][0] is not None
        if not has_pre:                               # --mode always_retrieve: no pre-retrieval answer exists
            run = dict(run, noret_text=[""] * run["n"])
            sc.run = run
        cols, _ = F.ablation_columns(run, sc, golds)
        if not has_pre:
            del cols["Pre-retrieval answer"]
        assert np.array_equal(cols["Released rule"], run["saved_metric"]), label     # the rule returns the run's own score
        vec[label] = cols["Released rule"]
        rows = F.summarise(cols, base="Released rule")
        fam = [r for r in rows if r["rule"] != "Released rule"]
        for r, a in zip(fam, F.holm([r["p"] for r in fam])):
            r["holm_p"], r["survives_holm"] = float(a), bool(a < 0.05)
        for r in rows:
            r.update(run=label)
            abl.append(r)
        F.log("%-62s n=%d released %.2f" % (label, run["n"], 100 * cols["Released rule"].mean()))
    # the two runs of the paper's own setup that the contrasts need
    vec["PopQA, 7B, _w_gs list (pinned stack, PC)"] = pop7["saved_metric"]
    vec["PubHealth, 7B (pinned stack, PC)"] = pub7["saved_metric"]
    vec["TriviaQA (7,313), 7B, _w_gs list"] = tqw["saved_metric"]
    vec["PopQA, other checkpoint, README command"] = a3["saved_metric"]
    a3p = load(REP + "arm3/out/pubhealth_llama3.json")
    vec["PubHealth, other checkpoint, README command"] = a3p["saved_metric"]
    con = []
    for a, b in (("PopQA, 7B, plain list", "PopQA, 7B, _w_gs list (pinned stack, PC)"),
                 ("TriviaQA, 7B, plain list, shared questions", "TriviaQA (7,313), 7B, _w_gs list"),
                 ("PopQA, 7B, pinned stack on the H100", "PopQA, 7B, _w_gs list (pinned stack, PC)"),
                 ("PubHealth, 7B, pinned stack on the H100", "PubHealth, 7B (pinned stack, PC)"),
                 ("PopQA, 7B, current stack", "PopQA, 7B, _w_gs list (pinned stack, PC)"),
                 ("PubHealth, 7B, current stack", "PubHealth, 7B (pinned stack, PC)"),
                 ("PopQA, other checkpoint, retrieval forced", "PopQA, other checkpoint, README command"),
                 ("PubHealth, other checkpoint, retrieval forced", "PubHealth, other checkpoint, README command")):
        c = F.contrast(vec[a], vec[b])
        c.update(a_run=a, b_run=b)
        con.append(c)
    # where the _w_gs run selected a passage without a retriever identifier
    split = []
    for ds, wrun, prun_vec, rows in (("PopQA", pop7, vec["PopQA, 7B, plain list"], G[POP_W][2]),
                                     ("TriviaQA (7,313 shared questions)", tqw, vec["TriviaQA, 7B, plain list, shared questions"], G[TQ_W][2])):
        sel = np.argmax(np.where(np.isnan(wrun["score"]), -np.inf, wrun["score"]), axis=1)
        m = rows[np.arange(wrun["n"]), sel]
        for name, mask in (("selected passage has no retriever identifier", m), ("elsewhere", ~m)):
            split.append(dict(dataset=ds, subset=name, n=int(mask.sum()), wgs_list=100 * float(wrun["saved_metric"][mask].mean()),
                              plain_list=100 * float(prun_vec[mask].mean())))
    # retrieval decisions
    for label, run in [(r[0], r[1]) for r in runs] + [("PopQA, other checkpoint, README command", a3),
                                                        ("PubHealth, other checkpoint, README command", a3p)]:
        d = run["dec"]
        if d is None:
            continue
        code = d["R"] / (d["R"] + d["NR"])
        paper = np.exp(d["R"]) / (np.exp(d["R"]) + np.exp(d["NR"]))
        row = dict(run=label, n=run["n"], retrieved=int(d["did"].sum()), retrieved_share=100 * float(d["did"].mean()))
        for t in THRESHOLDS:
            row["code_rule_%g" % t] = 100 * float((code > t).mean())
            row["paper_rule_%g" % t] = 100 * float((paper > t).mean())
        row["pearson"] = float(np.corrcoef(code, paper)[0, 1])
        ret.append(row)
    F.write_csv("ablation.csv", abl, ["run", "rule", "n", "acc", "lo", "hi", "diff", "dlo", "dhi", "se", "mdd", "p", "test",
                                      "gained", "lost", "holm_p", "survives_holm"])
    F.write_csv("contrasts.csv", con, ["a_run", "b_run", "n", "a", "b", "diff", "dlo", "dhi", "se", "mdd", "p", "test", "gained", "lost"])
    F.write_csv("passage_list_split.csv", split)
    F.write_csv("retrieval.csv", ret)
    F.log("wrote %s" % OUT)


if __name__ == "__main__":
    main()
