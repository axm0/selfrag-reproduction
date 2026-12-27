#!/usr/bin/env python3
"""How much text of the evaluation files is inside the released model outputs (outputs/README.md, "Data card").

    DATA_DIR=data python -I analysis/content_counts.py

No question, reference answer or passage is released as such, but a model can repeat its question and copy from a
passage. This script counts both, by stated rules, in the released short-form files:

  question   a generated text contains the whole question (or PubHealth claim) of its row verbatim; questions of
             fewer than 20 characters are not counted
  span       a passage answer of a Self-RAG run contains 60 or more consecutive characters of the text of the
             passage it was written from; counted separately for passages with a retriever identifier (Wikipedia)
             and without one (the web-search passages of the two *_w_gs files, whose source is not stated)

Texts counted: for a Self-RAG run every passage answer and the pre-retrieval answer of every question (the final
answer is one of these); for a baseline run every released answer. An answer that is withheld for identifier-like
text is not counted: its text is not here. The baseline counts are also saved in each cell file
(`answers_with_question`, `answers_with_passage_span`), where analysis/export_baselines.py counted them on the raw
outputs; this script recounts the first from the released text.

Needs the evaluation files under DATA_DIR (docs/reproducing.md, "Data"). Writes outputs/tables/content_counts.json and .txt
(OUT_DIR to write elsewhere). Standard library only.
"""
import gzip, io, json, os, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import identifier_patterns as ip

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs", "tables"))
PQ = os.path.join(ROOT, "outputs", "per_question")
MAIN = ["pc_run/out2/popqa_adaptive.json", "pod_run/out/popqa_13b.json", "pod_run/out/triviaqa_adaptive.json.gz", "pod_run/out/triviaqa_full_adaptive.json.gz",
        "pod_run/out/triviaqa_13b.json.gz", "pod_run/out/triviaqa_full_13b.json.gz", "pc_run/out2/pubhealth.json", "pod_run/out/pubhealth_13b.json",
        "pc_run/out2/arc_c.json", "pod_run/out/arc_c_13b.json"]          # the ten runs of Table 2
_rows = {}


def eval_rows(name):
    if name not in _rows:
        for z in (os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")):
            if os.path.exists(z):
                with zipfile.ZipFile(z) as zf:
                    _rows[name] = [json.loads(l) for l in io.TextIOWrapper(zf.open("eval_data/" + name), encoding="utf-8") if l.strip()]
                break
        else:
            for sub in ("selfrag_eval_mirror/eval_data", "eval_data", ""):
                p = os.path.join(DATA_DIR, sub, name)
                if os.path.exists(p):
                    _rows[name] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
                    break
            else:
                sys.exit("evaluation file not found under DATA_DIR: " + name)
    return _rows[name]


def load(path):
    return json.load(gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8"))


def question(row):
    return row.get("question") or row.get("claim") or ""


def span(answer, text, n=60):
    return len(answer) >= n and any(answer[i:i + n] in text for i in range(len(answer) - n + 1))


def selfrag_run(rel):
    d = load(os.path.join(PQ, *rel.split("/")))
    rows = eval_rows(d["_export"]["evaluation_file"])
    if len(d["all_results"]) != len(rows):                       # a run on a subset: rows by identifier
        pos = {str(r.get("id", r.get("question_id"))): r for r in rows}
        rows = [pos[str(i)] for i in d["ids"]] if d.get("ids") and all(str(i) in pos for i in d["ids"]) else rows[:len(d["all_results"])]
    out = dict(file=rel, evaluation_file=d["_export"]["evaluation_file"], questions=len(rows), texts=0, texts_with_question=0, withheld=0,
               passage_answers=0, span_from_passage_with_identifier=0, span_from_passage_without_identifier=0)
    for res, row in zip(d["all_results"], rows):
        q = question(row)
        for k, v in res.items():
            t = v.get("pred") if isinstance(v, dict) else v
            if not isinstance(t, str):
                continue
            if ip.withheld(t) is not None:
                out["withheld"] += 1
                continue
            out["texts"] += 1
            out["texts_with_question"] += len(q) >= 20 and q in t
            if k.startswith("retrieval_"):
                c = row["ctxs"][int(k.split("_")[1])]
                out["passage_answers"] += 1
                if span(t, c["text"]):
                    out["span_from_passage_with_identifier" if "id" in c else "span_from_passage_without_identifier"] += 1
    return out


def main():
    res = {"rules": {"question": "the whole question or claim, 20 or more characters, verbatim in the text",
                     "span": "60 or more consecutive characters of the passage the answer was written from"},
           "selfrag_runs": [], "baseline_cells": []}
    for dp, dirs, files in os.walk(PQ):
        dirs.sort()
        for fn in sorted(files):
            rel = os.path.relpath(os.path.join(dp, fn), PQ).replace(os.sep, "/")
            if rel.startswith("baselines/") or not fn.endswith((".json", ".json.gz")) or fn.endswith("_decisions.json"):
                continue
            head = load(os.path.join(dp, fn))
            if isinstance(head, dict) and "all_results" in head and "_export" in head:
                res["selfrag_runs"].append(selfrag_run(rel))
    for dp, dirs, files in os.walk(os.path.join(PQ, "baselines")):
        dirs.sort()
        for fn in sorted(files):
            d = load(os.path.join(dp, fn))
            if "runs" not in d:
                continue
            rows = eval_rows(d["file"])
            n = hit = held = 0
            for r in d["runs"].values():
                for p, row in zip(r["preds"] if "preds" in r else r["generations"], rows):   # third configuration: the uncut generation
                    if ip.withheld(p) is not None:
                        held += 1
                        continue
                    n += 1
                    q = question(row)
                    hit += len(q) >= 20 and q in p
                assert hit <= n
            saved = sum(int(r["answers_with_question"]) for r in d["runs"].values())
            assert saved == hit, (fn, saved, hit)                 # the count saved at export is the count in the released text
            res["baseline_cells"].append(dict(file=os.path.relpath(os.path.join(dp, fn), PQ).replace(os.sep, "/"), evaluation_file=d["file"], answers=n,
                                              withheld=held, answers_with_question=hit, answers_with_passage_span=sum(int(r["answers_with_passage_span"]) for r in d["runs"].values())))
    S, B = res["selfrag_runs"], res["baseline_cells"]
    main10 = [r for r in S if r["file"] in MAIN]
    res["totals"] = dict(
        baseline_answers=sum(b["answers"] for b in B), baseline_answers_with_question=sum(b["answers_with_question"] for b in B),
        baseline_answers_with_question_by_file={f: sum(b["answers_with_question"] for b in B if b["evaluation_file"] == f) for f in sorted({b["evaluation_file"] for b in B})},
        selfrag_runs=len(S), selfrag_texts=sum(r["texts"] for r in S), selfrag_texts_with_question=sum(r["texts_with_question"] for r in S),
        main_runs=len(main10), main_runs_texts=sum(r["texts"] for r in main10), main_runs_texts_with_question=sum(r["texts_with_question"] for r in main10),
        main_runs_passage_answers=sum(r["passage_answers"] for r in main10),
        main_runs_span_with_identifier=sum(r["span_from_passage_with_identifier"] for r in main10),
        main_runs_span_without_identifier=sum(r["span_from_passage_without_identifier"] for r in main10))
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(res, open(os.path.join(OUT_DIR, "content_counts.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)
    T = res["totals"]
    lines = ["Text of the evaluation files inside the released model outputs (analysis/content_counts.py)", "",
             "Rules: question = %s; span = %s." % (res["rules"]["question"], res["rules"]["span"]), "",
             "Baseline answers (released text only): %d of %d repeat their question; by evaluation file: %s" % (
                 T["baseline_answers_with_question"], T["baseline_answers"], ", ".join("%s %d" % kv for kv in T["baseline_answers_with_question_by_file"].items())),
             "Self-RAG, the ten runs of Table 2: %d of %d texts repeat their question; %d of %d passage answers hold a span of their passage (%d from passages with a retriever identifier, %d from passages without)" % (
                 T["main_runs_texts_with_question"], T["main_runs_texts"], T["main_runs_span_with_identifier"] + T["main_runs_span_without_identifier"],
                 T["main_runs_passage_answers"], T["main_runs_span_with_identifier"], T["main_runs_span_without_identifier"]),
             "Self-RAG, all %d short-form run files: %d of %d texts repeat their question" % (T["selfrag_runs"], T["selfrag_texts_with_question"], T["selfrag_texts"]), "",
             "%-78s %9s %9s %9s %9s %9s" % ("Self-RAG run file", "texts", "question", "passage", "span id", "span none")]
    for r in S:
        lines.append("%-78s %9d %9d %9d %9d %9d" % (r["file"], r["texts"], r["texts_with_question"], r["passage_answers"], r["span_from_passage_with_identifier"], r["span_from_passage_without_identifier"]))
    open(os.path.join(OUT_DIR, "content_counts.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))


if __name__ == "__main__":
    main()
