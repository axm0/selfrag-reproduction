#!/usr/bin/env python3
"""The public files linked in official issue 4 (ASQA, 7B) beside our own long-form runs.

    DATA_DIR=... python -I analysis/selfrag_issue4_diff.py --extract    # once: writes the two sides from the saved page
    DATA_DIR=... python -I analysis/selfrag_issue4_diff.py [issue4_dir] [longform_out_dir] [out_prefix]

With --extract the script only writes author_side.json and reproduction_side.json beside the saved page, prints what
the page says about itself and stops: it does not touch the saved table. Without it, it reads the three files and
writes the table. The saved page itself is not recorded in the table, so that the table is the same whether or not
the page is still in the folder.

The defaults are DATA_DIR/issue4_diff (the
three downloaded files are not redistributed), outputs/per_question/pod_run/longform/out and
outputs/tables/issue4/selfrag_issue4_diff.

What the files are (data/ISSUE4_FILES.sha256 has the URLs and the SHA-256 of the three that the table reads):

  diffchecker_HLAGTddk.html          the page https://www.diffchecker.com/HLAGTddk/ , titled "author_vs_reproduction",
                                     linked in a comment of 2024-04-23 on issue 4 of AkariAsai/self-rag by a user who
                                     calls it "the diff between the author output and reproduced output". The page
                                     embeds both sides in full. It is a third party's upload: nothing on the page
                                     proves that its left side is the file the authors shared on 2023-11-08 (that
                                     link is dead). This script tests the one thing that can be tested: whether the
                                     left side reproduces the evaluation output the maintainers posted that day.
  author_side.json                   the left side of that page, written by this script (--extract)
  reproduction_side.json             the right side, written by this script (--extract)
  first_reporter_output_20231025.json  the output file the opener of issue 4 attached on 2023-10-25 (Google Drive,
                                     still live), made with the README's ASQA command two months before the version
                                     pins entered the repository

The script computes, with its own copy of the three text metrics of the ALCE toolkit's eval.py (length, str_em,
str_hit; no model is needed for them):
  - the three metrics of each file, beside the values posted in issue 4;
  - reflection-token text in the `intermediate` field and citation marks per answer in each file;
  - on how many of the 948 questions each of our runs returns the same output string, and the same intermediate
    text, as each file.
It reads the downloaded files as data only.
"""
import hashlib, json, os, re, string, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
D_ISSUE = ARGS[0] if ARGS else os.path.join(os.environ.get("DATA_DIR", "data"), "issue4_diff")
D_OURS = ARGS[1] if len(ARGS) > 1 else os.path.join(ROOT, "outputs", "per_question", "pod_run", "longform", "out")
OUT = ARGS[2] if len(ARGS) > 2 else os.path.join(ROOT, "outputs", "tables", "issue4", "selfrag_issue4_diff")

PAGE = "diffchecker_HLAGTddk.html"
PAGE_URL = "https://www.diffchecker.com/HLAGTddk/"
REFL = re.compile(r"\[(Relevant|Irrelevant|Utility:\d|Fully supported|Partially supported|No support / Contradictory|"
                  r"Retrieval|No Retrieval|Continue to Use Evidence)\]")
# evaluation output posted by the maintainers in issue 4 on 2023-11-08 for "our 7B prediction results" (typed in)
POSTED_7B = {"length": 29.829113924050635, "str_em": 29.957805907172997, "str_hit": 8.544303797468354,
             "rougeLsum": 35.7030296755528, "citation_rec": 66.96554149085794, "citation_prec": 67.81821378340366}
# values the opener of issue 4 reported for the attached file on 2023-10-25 (typed in; length and str_hit not given)
POSTED_REPORTER = {"str_em": 30.05098452883263, "citation_rec": 50.0210970464135, "citation_prec": 63.60759493670886}
OURS = [("released behaviour", "asqa948_base"), ("special tokens kept", "asqa948_fixb"),
        ("utility loop corrected", "asqa948_fixa"), ("both", "asqa948_fixab")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract():
    """Write the two sides of the saved page as files. The page carries them as two strings of its embedded state."""
    html = open(os.path.join(D_ISSUE, PAGE), encoding="utf-8").read()
    m = re.search(r'<script id="__NEXT_DATA__" type="application/json"[^>]*>(.*?)</script>', html, re.S)
    diff = json.loads(m.group(1))["props"]["pageProps"]["initialReduxState"]["diff"]["diffs"]["HLAGTddk"]
    for side, name in (("left", "author_side.json"), ("right", "reproduction_side.json")):
        with open(os.path.join(D_ISSUE, name), "w", encoding="utf-8", newline="") as f:
            f.write(diff[side])
    return {k: diff[k] for k in ("title", "createdAt", "isPrivate", "diffType")}


# ---- the three text metrics of ALCE's eval.py (commit 246c476), written again
def normalize_answer(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def remove_citations(s):
    return re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", s)).replace(" |", "").replace("]", "")


def text_metrics(data):
    length, em, hit = [], [], []
    for it in data:
        out = remove_citations(it["output"].strip().split("\n")[0].replace("<|im_end|>", ""))
        length.append(len(out.split()))
        ctx = normalize_answer(out)
        loc = [any(normalize_answer(a) in ctx for a in qa["short_answers"]) for qa in it["qa_pairs"]]
        em.append(sum(loc) / len(loc))
        hit.append(int(all(loc)))
    n = len(data)
    return {"length": sum(length) / n, "str_em": 100 * sum(em) / n, "str_hit": 100 * sum(hit) / n}


def marks(out):
    return len(re.findall(r"\[\d+\]", out))


def inter(it):
    """The `intermediate` field as one string. The released script saves a list of strings; the files of the page
    hold the list itself, our exported files hold it too."""
    v = it.get("intermediate")
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def passage_texts(it):
    """The generated passage answers saved in `intermediate`: every element but the bare retrieval marker with which
    the released script starts the list ("[Retrieval]" when retrieval was forced)."""
    v = it.get("intermediate")
    v = v if isinstance(v, list) else [v]
    return [t for t in v if isinstance(t, str) and t.strip() not in ("[Retrieval]", "[No Retrieval]")]


def describe(data):
    m = [marks(it["output"]) for it in data]
    # our exported files carry no questions or reference answers, so the text metrics are computed for the downloaded files only
    r = text_metrics(data) if "qa_pairs" in data[0] else {"length": None, "str_em": None, "str_hit": None}
    r.update(n=len(data),
             intermediate_with_reflection_token_text=sum(any(REFL.search(t) for t in passage_texts(it)) for it in data),
             items_with_more_than_one_generated_segment=sum(len(passage_texts(it)) > 1 for it in data),
             outputs_with_reflection_token_text=sum(bool(REFL.search(it["output"])) for it in data),
             citation_marks_per_answer=sum(m) / len(m),
             answers_with_exactly_one_mark=sum(x == 1 for x in m),
             answers_with_no_mark=sum(x == 0 for x in m),
             answers_with_more_than_one_mark=sum(x > 1 for x in m))
    return r


def compare(a, b):
    """a, b: lists of items with the same sample_id order."""
    assert [x["sample_id"] for x in a] == [x["sample_id"] for x in b]
    same_out = [x["output"] == y["output"] for x, y in zip(a, b)]
    same_int = [inter(x) == inter(y) for x, y in zip(a, b)]
    same_text = [remove_citations(x["output"]) == remove_citations(y["output"]) for x, y in zip(a, b)]
    same_marks = [marks(x["output"]) == marks(y["output"]) for x, y in zip(a, b)]
    tail = [x["output"] != y["output"] and (x["output"].endswith(y["output"]) or y["output"].endswith(x["output"])) for x, y in zip(a, b)]
    return {"n": len(a), "same_output": sum(same_out), "same_intermediate": sum(same_int),
            "one_output_is_the_other_plus_a_leading_fragment": sum(tail),
            "same_output_without_citation_marks": sum(same_text), "same_number_of_marks": sum(same_marks),
            "different_output_sample_ids": [x["sample_id"] for x, s in zip(a, same_out) if not s]}


def main():
    if "--extract" in sys.argv:
        print("extracted %s and %s from %s: %s" % ("author_side.json", "reproduction_side.json", PAGE, json.dumps(extract(), sort_keys=True)))
        return
    res = {"sources": {}, "ours_read_from": "exported per-question files"}
    files = {"author_side": "author_side.json", "reproduction_side": "reproduction_side.json",
             "first_reporter": "first_reporter_output_20231025.json"}
    side = {}
    for k, name in files.items():
        p = os.path.join(D_ISSUE, name)
        side[k] = json.load(open(p, encoding="utf-8"))["data"]
        res["sources"][name] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
        res[k] = describe(side[k])
    res["posted_7b_2023-11-08"] = POSTED_7B
    res["author_side_minus_posted"] = {k: res["author_side"][k] - POSTED_7B[k] for k in ("length", "str_em", "str_hit")}
    res["first_reporter_str_em_minus_reported"] = res["first_reporter"]["str_em"] - POSTED_REPORTER["str_em"]
    ours = {}
    for lab, cfg in OURS:
        p = os.path.join(D_OURS, cfg + ".json")
        if not os.path.exists(p):
            continue
        ours[lab] = json.load(open(p, encoding="utf-8"))["data"]
        res["ours: " + lab] = describe(ours[lab])
    res["same_questions_in_same_order"] = {k: [x["sample_id"] for x in v] == [x["sample_id"] for x in side["author_side"]] for k, v in list(side.items()) + list(ours.items())}
    res["comparisons"] = {}
    for lab, d in ours.items():
        for k in files:
            if res["same_questions_in_same_order"][k] and res["same_questions_in_same_order"][lab]:
                res["comparisons"]["ours (%s) vs %s" % (lab, k)] = compare(d, side[k])
    # where our tokens-kept run and the "author" side differ: is the other side's passage answer one of our candidates?
    logp = os.path.join(D_OURS, "asqa948_fixb.json_log.jsonl")
    if "special tokens kept" in ours and os.path.exists(logp):
        logs = [json.loads(l) for l in open(logp, encoding="utf-8")]
        assert [str(l["sample_id"]) for l in logs] == [str(x["sample_id"]) for x in ours["special tokens kept"]]
        diff = [i for i, (x, y) in enumerate(zip(ours["special tokens kept"], side["author_side"])) if x["output"] != y["output"]]
        other = sum(passage_texts(side["author_side"][i])[0] in [n.get("raw_text") for n in logs[i]["nodes"] if n["node"] != 0] for i in diff)
        res["tokens_kept_vs_author_side_differences"] = {"questions": len(diff), "author_text_is_another_candidate_of_ours": other,
                                                         "author_text_is_none_of_our_candidates": len(diff) - other}
    for a, b in (("author_side", "reproduction_side"), ("first_reporter", "reproduction_side"), ("first_reporter", "author_side")):
        if res["same_questions_in_same_order"][a] and res["same_questions_in_same_order"][b]:
            res["comparisons"]["%s vs %s" % (a, b)] = compare(side[a], side[b])

    md = ["# The public files of official issue 4 beside our ASQA runs (7B, 948 questions)", "",
          "Written by `selfrag_issue4_diff.py`. The \"author\" and \"reproduction\" sides are the two sides of the public page",
          "`%s` (title \"author_vs_reproduction\"), a third party's upload; the first reporter's file is the" % PAGE_URL,
          "attachment of the issue's opening post.", "",
          "| File | Items | length | str_em | str_hit | Items whose saved passage answer holds reflection-token text | Citation marks per answer | Answers with exactly one mark |",
          "|---|---|---|---|---|---|---|---|"]
    rows = [("Posted by the maintainers, 2023-11-08", None)] + [(k, res[k]) for k in files] + [("ours: " + lab, res["ours: " + lab]) for lab in ours]
    for lab, r in rows:
        if r is None:
            md.append("| %s | | %.6f | %.6f | %.6f | | | |" % (lab, POSTED_7B["length"], POSTED_7B["str_em"], POSTED_7B["str_hit"]))
        else:
            m3 = ("%.6f | %.6f | %.6f" % (r["length"], r["str_em"], r["str_hit"])) if r["length"] is not None else "not computed | not computed | not computed"
            md.append("| %s | %d | %s | %d | %.3f | %d |" % (lab, r["n"], m3, r["intermediate_with_reflection_token_text"],
                                                             r["citation_marks_per_answer"], r["answers_with_exactly_one_mark"]))
    md += ["", "| Comparison | Same output string | Same intermediate text | Same output once citation marks are removed | Same number of marks | One output is the other with a leading fragment |", "|---|---|---|---|---|---|"]
    for k, c in res["comparisons"].items():
        md.append("| %s | %d of %d | %d | %d | %d | %d |" % (k, c["same_output"], c["n"], c["same_intermediate"], c["same_output_without_citation_marks"], c["same_number_of_marks"],
                                                             c["one_output_is_the_other_plus_a_leading_fragment"]))
    if "tokens_kept_vs_author_side_differences" in res:
        d = res["tokens_kept_vs_author_side_differences"]
        md += ["", "Our run with special tokens kept differs from the \"author\" side on %d questions: on %d the other side's passage answer is another of our candidates "
               "(a different passage was chosen), on %d it is none of them (the generated text differs)." % (d["questions"], d["author_text_is_another_candidate_of_ours"], d["author_text_is_none_of_our_candidates"])]
    md.append("")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
    open(OUT + ".md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print(json.dumps({k: res[k] for k in ("author_side_minus_posted", "first_reporter_str_em_minus_reported", "same_questions_in_same_order")}, indent=1))


if __name__ == "__main__":
    main()
