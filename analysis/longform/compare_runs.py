"""Compare the long-form ASQA runs. Reads, for each run name, out/<name>.json (the script's output file),
out/<name>.json_log.jsonl (the added per-question log), eval/<name>.json.alce_items.json (ALCE metrics per question)
and, if present, eval/<name>.json.alce_nli_items.json. Prints markdown tables.
usage: compare_runs.py <dir with out/ and eval/> <baseline name> <other name> [...]"""
import sys, json, re, os
import numpy as np

root, names = sys.argv[1], sys.argv[2:]
B = 10000
rng = np.random.default_rng(0)
REFL = r"\[(Relevant|Irrelevant|Utility:\d|Fully supported|Partially supported|No support / Contradictory|Retrieval|No Retrieval|Continue to Use Evidence)\]"


def remove_citations(sent):  # ALCE utils.remove_citations, copied
    return re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", sent)).replace(" |", "").replace("]", "")


def strip(t):
    return re.sub(REFL + r"|</?paragraph>|</s>|<s>|<unk>|<pad>", "", t)


def load(name):
    data = json.load(open(f"{root}/out/{name}.json"))["data"]
    log = [json.loads(l) for l in open(f"{root}/out/{name}.json_log.jsonl")]
    alce = json.load(open(f"{root}/eval/{name}.json.alce_items.json"))
    nli_p = f"{root}/eval/{name}.json.alce_nli_items.json"
    nli = json.load(open(nli_p)) if os.path.exists(nli_p) else None
    assert len(data) == len(log) == len(alce["items"]), (name, len(data), len(log))
    rows = []
    for i, (d, l, a) in enumerate(zip(data, log, alce["items"])):
        assert d.get("question") == l.get("question") and d["sample_id"] == a["sample_id"]  # released copies: no question text
        nodes = {n["node"]: n for n in l["nodes"]}
        path = [n for n in l["best_selections"]["0"] if n not in (None, 0)]
        cands = [n for n in l["nodes"] if n["node"] != 0]
        sel = nodes[path[0]]
        toks = [t for _, t in sel["reflection_token_ids"]]
        n_cont = toks.count("[Continue to Use Evidence]")
        n_ret = toks.count("[Retrieval]")
        n_noret = toks.count("[No Retrieval]")
        r = {
            "output": d["output"], "chars": len(d["output"]),
            "n_citations": len(re.findall(r"\[\d+\]", d["output"])),
            "n_cited_docs": len(d["docs"]),
            "n_segments": len(path),                       # tree nodes on the chosen path = the script's segments
            "max_depth": max(n.get("depth", 0) for n in l["nodes"]),
            "n_expanded_below_root": sum(1 for n in cands if n["expanded"]),
            "sel_rank": sel["ctx_rank"], "sel_ctx": sel["ctx_id"],
            "sel_tokens": sel["n_tokens"], "sel_truncated": float(sel["finish_reason"] == "length"),
            "sel_units": 1 + n_cont + n_ret + n_noret,     # sentence groups the model wrote in the chosen candidate
            "sel_continue": n_cont,
            "any_ret_tok": sum(1 for n in cands for _, t in n["reflection_token_ids"] if t == "[Retrieval]"),
            "any_noret_tok": sum(1 for n in cands for _, t in n["reflection_token_ids"] if t == "[No Retrieval]"),
            "noret_text_branch": sum(1 for n in cands if n["noret_text_branch"]),
            "text_has_reflection": sum(1 for n in cands if re.search(REFL, n["raw_text"])),
            "n_cands": len(cands),
            "sel_utility": sel["utility_score"], "ut_dict_len": float(np.mean([len(n["ut_dict"]) for n in cands])),
            "cand_utility": [n["utility_score"] for n in cands], "cand_score": [n["final_score"] for n in cands],
            "cand_text": [n["raw_text"] for n in cands],
            "cand_tokens": [n["reflection_token_ids"] for n in cands],
            "has_utility_tok": float(np.mean([any(t.startswith("[Utility") for _, t in n["reflection_token_ids"]) for n in cands])),
            "leftover_token_text": float(bool(re.search(REFL, d["output"])) or "</s>" in d["output"]),
            "length": a["length"], "str_em": a["str_em"], "str_hit": a["str_hit"], "rougeLsum": a["rougeLsum"],
        }
        if nli is not None:
            x = nli["items"][i]
            assert x["sample_id"] == d["sample_id"]
            r["citation_rec"], r["citation_prec"] = x["citation_rec"], x["citation_prec"]
        rows.append(r)
    return rows, alce["aggregate_alce"], (nli["aggregate"] if nli else None)


def ci(v):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(v, d=2):
    m, lo, hi = ci(v)
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def fmtd(v, d=2):
    m, lo, hi = ci(v)
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


runs = {n: load(n) for n in names}
base = names[0]
b = runs[base][0]
n = len(b)
others = [nm for nm in names[1:] if len(runs[nm][0]) == n]
print(f"Baseline: {base}. Questions: {n}. Intervals: 95% percentile bootstrap, {B} resamples of questions, seed 0; "
      f"differences are paired (run minus baseline).\n")

print("### ALCE aggregates from ALCE's functions on the whole file\n")
print("| Run | n | length | str_em | str_hit | rougeLsum | citation_rec | citation_prec |\n|---|---|---|---|---|---|---|---|")
for nm in names:
    _, a, g = runs[nm]
    print(f"| {nm} | {a['n']} | {a['length']:.2f} | {a['str_em']:.2f} | {a['str_hit']:.2f} | {a['rougeLsum']:.2f} | "
          + (f"{g['citation_rec']:.2f} | {g['citation_prec']:.2f} |" if g else "not run | not run |"))

metrics = [("length", "Answer length, words (ALCE)", 2), ("chars", "Answer length, characters", 1),
           ("str_em", "str_em", 2), ("str_hit", "str_hit", 2), ("rougeLsum", "ROUGE-L (rougeLsum F1)", 2),
           ("n_citations", "Citation marks per answer", 3), ("n_cited_docs", "Passages in the answer's docs list", 3),
           ("n_segments", "Segments (tree nodes on chosen path)", 3),
           ("sel_units", "Sentence groups in the chosen candidate", 3),
           ("sel_tokens", "Tokens generated for the chosen candidate", 1),
           ("sel_truncated", "Chosen candidate cut at 300 tokens (share)", 3),
           ("sel_rank", "Rank of chosen passage (0 = top retrieved)", 3),
           ("sel_utility", "Utility score of chosen candidate", 4),
           ("leftover_token_text", "Answers containing reflection-token text (share)", 3),
           ("citation_rec", "Citation recall (ALCE NLI)", 2), ("citation_prec", "Citation precision (ALCE NLI)", 2)]

print("\n### Per-run means with bootstrap intervals\n")
print("| Metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
for k, label, d in metrics:
    cells = []
    for nm in names:
        rows = runs[nm][0]
        if k not in rows[0]:
            cells.append("not run"); continue
        v = [r[k] for r in rows if r[k] is not None]
        cells.append(fmt(v, d) + (f" (n={len(v)})" if len(v) != len(rows) else ""))
    if any(c != "not run" for c in cells):
        print(f"| {label} | " + " | ".join(cells) + " |")

if others:
    print("\n### Paired differences from the baseline (run minus baseline)\n")
    print("| Metric | " + " | ".join(others) + " |\n|---|" + "---|" * len(others))
    for k, label, d in metrics:
        cells = []
        for nm in others:
            rows = runs[nm][0]
            if k not in rows[0] or k not in b[0]:
                cells.append("not run"); continue
            pairs = [(r[k], q[k]) for r, q in zip(rows, b) if r[k] is not None and q[k] is not None]
            cells.append(fmtd([x - y for x, y in pairs], d))
        if any(c != "not run" for c in cells):
            print(f"| {label} | " + " | ".join(cells) + " |")

    def cnt(f):
        return " | ".join(str(sum(1 for r, q in zip(runs[nm][0], b) if f(r, q))) for nm in others)
    print("\n### Counts against the baseline\n")
    print("| Count (of %d questions) | " % n + " | ".join(others) + " |\n|---|" + "---|" * len(others))
    print("| Final output differs at all | " + cnt(lambda r, q: r["output"] != q["output"]) + " |")
    print("| Final output differs after removing citation marks (ALCE remove_citations) | " + cnt(lambda r, q: remove_citations(r["output"]) != remove_citations(q["output"])) + " |")
    print("| Chosen passage differs | " + cnt(lambda r, q: r["sel_ctx"] != q["sel_ctx"]) + " |")
    print("| Number of citation marks differs | " + cnt(lambda r, q: r["n_citations"] != q["n_citations"]) + " |")
    print("| str_em differs | " + cnt(lambda r, q: r["str_em"] != q["str_em"]) + " |")
    print("| ROUGE-L differs | " + cnt(lambda r, q: r["rougeLsum"] != q["rougeLsum"]) + " |")
    print("| Any candidate's reflection-token id sequence (with positions) differs | " + cnt(lambda r, q: r["cand_tokens"] != q["cand_tokens"]) + " |")
    print("| Any candidate's text differs after deleting special-token strings | " + cnt(lambda r, q: [strip(t) for t in r["cand_text"]] != [strip(t) for t in q["cand_text"]]) + " |")
    print("| Any candidate's relevance+support part of the score differs by more than 1e-6 | " + cnt(lambda r, q: any(abs((x - 0.5 * u) - (y - 0.5 * v)) > 1e-6 for x, u, y, v in zip(r["cand_score"], r["cand_utility"], q["cand_score"], q["cand_utility"]))) + " |")

print("\n### Retrieval and tree search, per run\n")
print("| Quantity | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))


def tot(f):
    return " | ".join(str(f(runs[nm][0])) for nm in names)


print("| Questions | " + tot(len) + " |")
print("| Candidate generations (questions x passages) | " + tot(lambda R: sum(r["n_cands"] for r in R)) + " |")
print("| Candidates whose TEXT contains any reflection token | " + tot(lambda R: sum(r["text_has_reflection"] for r in R)) + " |")
print("| `[Retrieval]` tokens generated (token ids, all candidates) | " + tot(lambda R: sum(r["any_ret_tok"] for r in R)) + " |")
print("| `[No Retrieval]` tokens generated (token ids, all candidates) | " + tot(lambda R: sum(r["any_noret_tok"] for r in R)) + " |")
print("| Candidates entering the `[No Retrieval]` text branch (line 106) | " + tot(lambda R: sum(r["noret_text_branch"] for r in R)) + " |")
print("| Nodes expanded below the root (a second retrieval step) | " + tot(lambda R: sum(r["n_expanded_below_root"] for r in R)) + " |")
print("| Questions with tree depth above 1 | " + tot(lambda R: sum(1 for r in R if r["max_depth"] > 1)) + " |")
print("| Segments in final answers (tree nodes on the chosen path) | " + tot(lambda R: sum(r["n_segments"] for r in R)) + " |")
print("| Share of those segments produced by a retrieval step | " + tot(lambda R: "100%") + " |")
print("| Sentence groups in chosen candidates (1 + continuation tokens) | " + tot(lambda R: sum(r["sel_units"] for r in R)) + " |")
print("| of which follow `[Continue to Use Evidence]` (no new retrieval) | " + tot(lambda R: "%d (%.1f%%)" % (sum(r["sel_continue"] for r in R), 100 * sum(r["sel_continue"] for r in R) / sum(r["sel_units"] for r in R))) + " |")
print("| Share of sentence groups that start from a retrieval step | " + tot(lambda R: "%.1f%%" % (100 * len(R) / sum(r["sel_units"] for r in R))) + " |")
print("| Candidates with a utility token generated (share) | " + tot(lambda R: "%.4f" % np.mean([r["has_utility_tok"] for r in R])) + " |")
print("| Mean number of keys in the utility dictionary | " + tot(lambda R: "%.3f" % np.mean([r["ut_dict_len"] for r in R])) + " |")
print("| Mean utility score over all candidates | " + tot(lambda R: "%.4f" % np.mean([u for r in R for u in r["cand_utility"]])) + " |")
print("| Std of utility score across a question's candidates (mean over questions) | " + tot(lambda R: "%.4f" % np.mean([np.std(r["cand_utility"]) for r in R])) + " |")
print("| Chosen-passage rank (rank: count) | " + tot(lambda R: ", ".join(f"{k}: {sum(1 for r in R if r['sel_rank'] == k)}" for k in range(5))) + " |")
