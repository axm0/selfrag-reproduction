#!/usr/bin/env python3
"""Where the released 7B checkpoint writes its reflection tokens when it answers without a passage.

    python -I analysis/selfrag_token_position.py [per_question_dir] [out_prefix]

Defaults in the release: outputs/per_question and outputs/tables/token_position/selfrag_token_position (.json,
.md).

The short-form script generates once from the prompt without a passage before it decides whether to retrieve (the
pre-retrieval answer, field `no_retrieval` of every question). On the pinned 2023 libraries the returned text has
no reflection tokens, because the inference library strips special tokens. On the current libraries (the runs
under pod_run/replication/arm2) the tokens stay in the text, so the position of each token in the generated text
can be read. This script counts, per run,

  - pre-retrieval answers whose text begins with a retrieval token, or with any reflection token;
  - answers that contain `[Retrieval]` anywhere, and where the first one stands (characters and sentences of
    answer text before it);
  - the first reflection token of each answer;
  - the share of questions for which the script's test without a threshold (the original paper's "hard
    constraints" setting) would retrieve, and the accuracy that test would give when the run's answer with
    retrieval is used where it retrieves and the pre-retrieval answer elsewhere (an estimate from saved outputs,
    not a run). At the pinned commit that test reads `"[Retrieval]" in pred`, and `pred` is not assigned at that
    point, so the branch stops with an error (official issue 40). The counts here assume the one-word correction
    that issue proposes, `"[Retrieval]" in pred_text`: the test then reads the whole generated text, which the
    short-form script does not cut.

It also reports how many pre-retrieval answers are the same text as on the pinned stack once the token text is
removed (so that the positions read here can be carried over to the pinned-stack runs), and the same counts for
the pinned-stack run of the same file (to show that the text there carries no
token) and for the other group's checkpoint (whose text carries none either on the current stack).
The text read is the generation up to 100 (PopQA) or 50 (PubHealth) new tokens. The long-form script cuts its
generations at the first blank line; the short-form script does not. The counts for the text before the first
blank line are kept beside the others (scope "first_paragraph", and `hard_constraint_count_with_blank_line_cut`):
with that cut, which the short-form script does not make, the count would be 395 PopQA questions instead of 397.
"""
import gzip, json, os, re, sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PQ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "per_question")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "outputs", "tables", "token_position", "selfrag_token_position")

RET = ["[Retrieval]", "[No Retrieval]", "[Continue to Use Evidence]"]
OTHER = ["[Relevant]", "[Irrelevant]", "[Fully supported]", "[Partially supported]", "[No support / Contradictory]",
         "[Utility:1]", "[Utility:2]", "[Utility:3]", "[Utility:4]", "[Utility:5]"]
TOK = re.compile("|".join(re.escape(t) for t in RET + OTHER))
REP = "pod_run/replication/"
RUNS = [("PopQA, released 7B, current stack", REP + "arm2/out/popqa_wgs_7b_new"),
        ("PubHealth, released 7B, current stack", REP + "arm2/out/pubhealth_7b_new"),
        ("PopQA, released 7B, pinned stack", "pc_run/out2/popqa_adaptive"),
        ("PubHealth, released 7B, pinned stack", "pc_run/out2/pubhealth"),
        ("PopQA, other checkpoint (Llama-3 8B), current stack", REP + "arm3/out/popqa_wgs_llama3"),
        ("PubHealth, other checkpoint (Llama-3 8B), current stack", REP + "arm3/out/pubhealth_llama3")]


def load(run):
    p = os.path.join(PQ, *run.split("/")) + ".json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else json.load(gzip.open(p + ".gz", "rt", encoding="utf-8"))


def analyse(d):
    texts = [q["no_retrieval"] for q in d["all_results"]]
    n = len(texts)
    r = {"n": n}
    for scope, T in (("full_text", texts), ("first_paragraph", [t.split("\n\n")[0] for t in texts])):
        first = [TOK.search(t) for t in T]
        pos = [t.find("[Retrieval]") for t in T]
        has = [p >= 0 for p in pos]
        before = [t[:p] for t, p in zip(T, pos) if p >= 0]
        s = {"answers_with_any_reflection_token": sum(m is not None for m in first),
             "begin_with_a_retrieval_token": sum(t.lstrip().startswith(tuple(RET)) for t in T),
             "begin_with_any_reflection_token": sum(m is not None and t[:m.start()].strip() == "" for t, m in zip(T, first)),
             "contain_[Retrieval]": sum(has),
             "contain_[Retrieval]_after_answer_text": sum(b.strip() != "" for b in before),
             "contain_[No Retrieval]": sum("[No Retrieval]" in t for t in T),
             "contain_[Continue to Use Evidence]": sum("[Continue to Use Evidence]" in t for t in T),
             "first_reflection_token": dict(Counter(m.group(0) if m else "(none)" for m in first).most_common()),
             "token_before_first_[Retrieval]": dict(Counter((TOK.findall(b) or ["(none)"])[-1] for b in before).most_common())}
        if before:
            chars = np.array([len(b) for b in before])
            sents = np.array([len(re.findall(r"[.!?](?:\s|$|\[)", TOK.sub("", b) + " ")) for b in before])
            s["characters_before_first_[Retrieval]"] = {"min": int(chars.min()), "median": float(np.median(chars)), "max": int(chars.max())}
            s["sentence_ends_before_first_[Retrieval]"] = dict(sorted(Counter(int(x) for x in sents).items()))
        r[scope] = s
    # the script's test without a threshold, with the correction of issue 40: "[Retrieval]" in pred_text (the whole text)
    hard = np.array(["[Retrieval]" in t for t in texts])
    r["hard_constraint_share_percent"] = round(100 * float(hard.mean()), 2)
    r["hard_constraint_count"] = int(hard.sum())
    r["hard_constraint_count_with_blank_line_cut"] = int(sum("[Retrieval]" in t.split("\n\n")[0] for t in texts))
    if all("retrieval_0" in q for q in d["all_results"]) and d["derived"]["noret_match"][0] is not None:
        ret, pre = np.array(d["metric_results"], float), np.array(d["derived"]["noret_match"], float)
        r["accuracy_percent"] = {"always_retrieve_(the run)": round(100 * float(ret.mean()), 2),
                                 "pre_retrieval_answer_only": round(100 * float(pre.mean()), 2),
                                 "hard_constraint_estimate": round(100 * float(np.where(hard, ret, pre).mean()), 2),
                                 "retrieval_answer_correct_where_hard_constraint_retrieves": round(100 * float(ret[hard].mean()), 2) if hard.any() else None,
                                 "pre_retrieval_answer_correct_where_it_does_not": round(100 * float(pre[~hard].mean()), 2)}
    return r


def plain(t):                      # the text without reflection-token strings and end markers, white space collapsed
    return " ".join(TOK.sub("", t).replace("<paragraph>", "").replace("</paragraph>", "").replace("</s>", "").split())


def same_as_pinned(new, pinned):   # pre-retrieval answers that are the same text on both stacks once tokens are removed
    A, B = load(new)["all_results"], load(pinned)["all_results"]
    assert len(A) == len(B)
    return sum(plain(a["no_retrieval"]) == plain(b["no_retrieval"]) for a, b in zip(A, B))


def main():
    res, md = {}, ["# Position of the reflection tokens in the pre-retrieval answer", "",
                   "Written by `selfrag_token_position.py` from the field `no_retrieval` of each question.", "",
                   "| Run | Questions | Answers with any reflection token in the text | Begin with a retrieval token | Contain `[Retrieval]` | of which after answer text | Most frequent first reflection token | Corrected test without a threshold would retrieve (share) |",
                   "|---|---|---|---|---|---|---|---|"]
    for lab, run in RUNS:
        r = analyse(load(run))
        res[lab] = dict(run=run, **r)
        f = r["full_text"]
        top = next(iter(f["first_reflection_token"].items()))
        md.append(f"| {lab} | {r['n']:,} | {f['answers_with_any_reflection_token']:,} | {f['begin_with_a_retrieval_token']} | {f['contain_[Retrieval]']} | "
                  f"{f['contain_[Retrieval]_after_answer_text']} | `{top[0]}` ({top[1]:,}) | {r['hard_constraint_count']} ({r['hard_constraint_share_percent']:.1f}%) |")
    for lab, new, pinned in (("PopQA", RUNS[0][1], RUNS[2][1]), ("PubHealth", RUNS[1][1], RUNS[3][1])):
        k = same_as_pinned(new, pinned)
        res[RUNS[0][0] if lab == "PopQA" else RUNS[1][0]]["pre_retrieval_answers_same_text_as_pinned_stack"] = k
        md += ["", f"{lab}: {k:,} of {res[RUNS[0][0] if lab == 'PopQA' else RUNS[1][0]]['n']:,} pre-retrieval answers are the same text as on the pinned stack once token text is removed."]
    md += ["", "## Accuracy (%), released 7B on the current stack", "",
           "| Run | Always retrieve (the run) | Pre-retrieval answer only | Retrieve only where the text has `[Retrieval]` (estimate) |", "|---|---|---|---|"]
    for lab, r in res.items():
        if "accuracy_percent" in r and "current stack" in lab and "released" in lab:
            a = r["accuracy_percent"]
            md.append(f"| {lab} | {a['always_retrieve_(the run)']:.1f} | {a['pre_retrieval_answer_only']:.1f} | {a['hard_constraint_estimate']:.1f} |")
    md.append("")
    json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
    open(OUT + ".md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    for lab in list(res)[:2]:
        print(lab, json.dumps({k: v for k, v in res[lab].items() if k != "run"}, indent=1))


if __name__ == "__main__":
    main()
