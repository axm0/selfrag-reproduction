#!/usr/bin/env python3
"""List the Wikipedia articles behind passages that released answers quote and that have no title field beside them.

    DATA_DIR=data python -I analysis/quoted_passage_titles.py

The passages without a retriever identifier in the two *_w_gs files carry no title in the released outputs. An
answer that contains 60 or more consecutive characters of such a passage quotes it, so its article has to be named.
This script finds those passages in every short-form Self-RAG run and every baseline run with retrieval and writes
outputs/quoted_passage_titles.csv (OUT_DIR to write elsewhere):

  evaluation_file, row (from zero), id, passage (position in the row's list, from zero), title

A passage is listed once, however many answers quote it. Needs the evaluation files (docs/reproducing.md, "Data").
Standard library only.
"""
import csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content_counts as cc

SPAN = 60
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(cc.ROOT, "outputs"))


def quotes(answer, passage):
    """True if `answer` contains SPAN consecutive characters of `passage`."""
    third = SPAN // 3
    if len(answer) < SPAN:
        return False
    for i in range(0, len(answer) - third + 1, third):          # every window of SPAN characters holds one of these
        if answer[i:i + third] in passage:
            for start in range(max(0, i - SPAN + third), min(i, len(answer) - SPAN) + 1):
                if answer[start:start + SPAN] in passage:
                    return True
    return False


def main():
    found, answers = {}, {"self-rag": 0, "baselines": 0}
    for dp, _, names in sorted(os.walk(cc.PQ)):
        for name in sorted(names):
            path = os.path.join(dp, name)
            if "baselines" in path or "decisions" in name or not name.endswith((".json", ".json.gz")):
                continue
            d = cc.load(path)
            if not isinstance(d, dict) or "all_results" not in d or not d["_export"]["evaluation_file"].endswith("_w_gs.jsonl"):
                continue
            ev = d["_export"]["evaluation_file"]
            rows = cc.eval_rows(ev)
            index = {str(r.get("id", r.get("question_id"))): i for i, r in enumerate(rows)}
            for qid, res in zip(d["ids"], d["all_results"], strict=True):
                i = index[str(qid)]
                for key, v in res.items():
                    if key.startswith("retrieval_") and isinstance(v, dict):
                        k = int(key.split("_")[1])
                        c = rows[i]["ctxs"][k]
                        if "id" not in c and quotes(v["pred"], c["text"]):
                            found[(ev, i, k)] = (qid, c["title"])
                            answers["self-rag"] += 1
    for path in sorted(glob.glob(os.path.join(cc.PQ, "baselines", "*", "*_ret_*.gz"))):
        d = cc.load(path)
        if not d["file"].endswith("_w_gs.jsonl"):
            continue
        rows, n = cc.eval_rows(d["file"]), int(d["passages_in_prompt"])
        for run in d["runs"].values():
            for i, (a, row) in enumerate(zip(run.get("preds") or run["generations"], rows, strict=True)):
                if a.startswith("[withheld"):
                    continue
                hit = [k for k, c in enumerate(row["ctxs"][:n]) if "id" not in c and quotes(a, c["text"])]
                for k in hit:
                    found[(d["file"], i, k)] = (d["ids"][i], row["ctxs"][k]["title"])
                answers["baselines"] += bool(hit)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "quoted_passage_titles.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["evaluation_file", "row", "id", "passage", "title"])
        for (ev, i, k), (qid, title) in sorted(found.items()):
            w.writerow([ev, i, qid, k, title])
    print("answers that quote a passage without an identifier: %d (Self-RAG %d, baselines %d)"
          % (sum(answers.values()), answers["self-rag"], answers["baselines"]))
    print("passages: %d, questions: %d, empty titles: %d; wrote %s"
          % (len(found), len({x[:2] for x in found}), sum(not t for _, t in found.values()), out))


if __name__ == "__main__":
    main()
