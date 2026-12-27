#!/usr/bin/env python3
"""Where the empty reference strings of the two TriviaQA evaluation files come from, and what else the same
flattening step turns into a reference (Section 5.1 and Appendix F of the paper).

    TRIVIAQA_TAR=/path/triviaqa-unfiltered.tar.gz DATA_DIR=data python -I analysis/triviaqa_reference_trace.py

Inputs (none is redistributed here)
    TRIVIAQA_TAR   the original TriviaQA release (Joshi et al., 2017), file triviaqa-unfiltered.tar.gz from the
                   dataset's home page; member triviaqa-unfiltered/unfiltered-web-dev.json is read in place
    DATA_DIR       the evaluation archive (docs/reproducing.md, "Data"): triviaqa_test.jsonl, triviaqa_test_w_gs.jsonl
    outputs/per_question/pod_run/out/triviaqa_*.json.gz   the released answers of the TriviaQA runs
    OTHER_COPIES   optional, "label=path,label=path": other public copies of TriviaQA questions, each .jsonl,
                   .jsonl with KILT's "output" field, or DPR's .csv.gz; the script counts rows that carry an
                   empty reference string in each

Output: outputs/tables/triviaqa_reference_trace.json and .txt (OUT_DIR to write elsewhere). The JSON lists, for
every row with an empty reference, its question identifier, the type of its original answer object and the
fields that are empty there. No question text and no reference string is written.

What it establishes
  1. every reference list equals the set of all string values of the original answer object except "Type";
  2. which rows carry an empty string, by answer type, and which field it comes from;
  3. which non-empty strings of the fields Unit, Multiplier, Number, From and To are references although they are
     not aliases of the answer, and how the accuracy of each run changes when (a) empty strings, (b) also Unit and
     Multiplier strings, (c) also every string that is not an alias or a value of the answer, are removed.
"""
import collections, csv, gzip, hashlib, io, json, os, sys, tarfile, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.environ.get("DATA_DIR", "data")
TAR = os.environ.get("TRIVIAQA_TAR")
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs", "tables"))
PQ = os.path.join(ROOT, "outputs", "per_question")
RUNS = [("TriviaQA (7,313), 7B", "pod_run/out/triviaqa_adaptive", "triviaqa_test_w_gs.jsonl"),
        ("TriviaQA (11,313), 7B", "pod_run/out/triviaqa_full_adaptive", "triviaqa_test.jsonl"),
        ("TriviaQA (7,313), 13B", "pod_run/out/triviaqa_13b", "triviaqa_test_w_gs.jsonl"),
        ("TriviaQA (11,313), 13B", "pod_run/out/triviaqa_full_13b", "triviaqa_test.jsonl")]
ALIAS_FIELDS = ("Aliases", "NormalizedAliases", "Value", "NormalizedValue", "MatchedWikiEntityName", "NormalizedMatchedWikiEntityName")
SIDE_FIELDS = ("Unit", "Multiplier", "Number", "From", "To")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def eval_rows(name):
    for sub in (os.path.join("selfrag_eval_mirror", "eval_data"), "eval_data", ""):
        p = os.path.join(DATA_DIR, sub, name)
        if os.path.exists(p):
            return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for z in (os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")):
        if os.path.exists(z):
            with zipfile.ZipFile(z).open("eval_data/" + name) as f:
                return [json.loads(l) for l in io.TextIOWrapper(f, encoding="utf-8") if l.strip()]
    sys.exit(f"{name} not found under DATA_DIR={DATA_DIR}")


def strings(ans, fields=None):
    out = []
    for k, v in ans.items():
        if k == "Type" or (fields is not None and k not in fields):
            continue
        out += [(k, x) for x in (v if isinstance(v, list) else [v])]
    return out


def lead(pred):                       # what the released main() does to a prediction before matching
    if pred and pred[0] in "#:":
        pred = pred[1:]
    return pred


def match(pred, refs):
    return int(any(g in pred for g in refs))


def load_run(run):
    p = os.path.join(PQ, *run.split("/")) + ".json"
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    if os.path.exists(p + ".gz"):
        return json.load(gzip.open(p + ".gz", "rt", encoding="utf-8"))
    return None


def other_copy(path):
    """(rows, rows with an empty reference string) of another public copy of TriviaQA questions."""
    n = bad = 0
    if path.endswith(".csv.gz"):       # DPR: question <tab> python list of answers
        import ast
        for row in csv.reader(gzip.open(path, "rt", encoding="utf-8"), delimiter="\t"):
            n += 1
            bad += any(a.strip() == "" for a in ast.literal_eval(row[1]))
        return n, bad
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        if "golden_answers" in r:      # FlashRAG
            refs = r["golden_answers"]
        elif "output" in r:            # KILT
            refs = [o["answer"] for o in r["output"] if "answer" in o]
        else:
            refs = r.get("answers") or r.get("answer") or []
        bad += any(isinstance(a, str) and a.strip() == "" for a in (refs if isinstance(refs, list) else [refs]))
    return n, bad


def main():
    if not TAR or not os.path.exists(TAR):
        sys.exit("set TRIVIAQA_TAR to triviaqa-unfiltered.tar.gz (the original TriviaQA release)")
    res = {"inputs": {"triviaqa-unfiltered.tar.gz": {"sha256": sha256(TAR), "bytes": os.path.getsize(TAR)}}}
    with tarfile.open(TAR, "r:gz") as t:
        for m in t:
            if m.isfile() and m.name.endswith("unfiltered-web-dev.json"):
                raw = t.extractfile(m).read()
                res["inputs"][m.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                orig = json.loads(raw)
                break
    by_id = {d["QuestionId"]: d["Answer"] for d in orig["Data"]}
    res["original"] = {"questions": len(by_id), "answer_types": dict(collections.Counter(a["Type"] for a in by_id.values())),
                       "answer_fields": dict(collections.Counter(k for a in by_id.values() for k in a))}
    files = {}
    for name in ("triviaqa_test.jsonl", "triviaqa_test_w_gs.jsonl"):
        rows = eval_rows(name)
        f = {"rows": len(rows), "identifiers_found_in_original": sum(r["id"] in by_id for r in rows),
             "reference_list_equals_all_strings_of_answer_object_except_Type": sum(set(r["answers"]) == {v for _, v in strings(by_id[r["id"]])} for r in rows)}
        empty, by_type, by_field, side_only = {}, collections.Counter(), collections.Counter(), collections.Counter()
        rows_side = collections.Counter()
        for r in rows:
            a = by_id[r["id"]]
            if any(x.strip() == "" for x in r["answers"]):
                fields = sorted({k for k, v in strings(a) if v.strip() == ""})
                empty[r["id"]] = {"type": a["Type"], "empty_fields": fields}
                by_type[a["Type"]] += 1
                by_field["+".join(fields)] += 1
            alias = {v for _, v in strings(a, ALIAS_FIELDS)}
            hit = set()
            for k, v in strings(a, SIDE_FIELDS):
                if v.strip() != "" and v not in alias:
                    side_only[k] += 1
                    hit.add(k)
            for k in hit:
                rows_side[k] += 1
            rows_side["any of Unit, Multiplier"] += bool(hit & {"Unit", "Multiplier"})
            rows_side["any of the five fields"] += bool(hit)
        types = collections.Counter(by_id[r["id"]]["Type"] for r in rows)
        f.update(rows_with_empty_reference=len(empty), empty_by_answer_type=dict(by_type), empty_by_source_field=dict(by_field),
                 rows_by_answer_type=dict(types), share_of_type_with_empty_reference={k: f"{by_type.get(k, 0)} of {v}" for k, v in types.items()},
                 rows_with_empty_reference_not_Numerical_or_Range=sorted(k for k, v in empty.items() if v["type"] not in ("Numerical", "Range")),
                 rows_with_a_reference_that_is_only_a_side_field=dict(rows_side), rows_with_empty_reference_detail=empty)
        files[name] = f
        files[name]["_rows"] = rows
    res["files"] = {k: {kk: vv for kk, vv in v.items() if kk != "_rows"} for k, v in files.items()}

    # rescoring of the released answers
    res["rescoring"] = {}
    for label, run, name in RUNS:
        d = load_run(run)
        if d is None:
            continue
        rows = files[name]["_rows"]
        assert [r["id"] for r in rows] == d["ids"], run
        base, a_, b_, c_ = [], [], [], []
        for r, pred, saved in zip(rows, d["preds"], d["metric_results"]):
            p, ans = lead(pred), by_id[r["id"]]
            refs = r["answers"]
            assert match(p, refs) == saved
            no_empty = [x for x in refs if x.strip() != ""]
            um = {v for _, v in strings(ans, ("Unit", "Multiplier"))}
            alias = {v for _, v in strings(ans, ALIAS_FIELDS)}
            base.append(saved)
            a_.append(match(p, no_empty))
            b_.append(match(p, [x for x in no_empty if x not in um or x in alias]))
            c_.append(match(p, [x for x in no_empty if x in alias]))
        n = len(base)
        num = [by_id[r["id"]]["Type"] in ("Numerical", "Range") for r in rows]
        pc = lambda v: round(100 * sum(v) / n, 3)
        res["rescoring"][label] = {
            "questions": n, "accuracy_released": pc(base), "accuracy_empty_removed": pc(a_),
            "accuracy_empty_and_unit_multiplier_removed": pc(b_), "accuracy_only_aliases_and_values": pc(c_),
            "questions_changed_by_removing_empty": sum(x != y for x, y in zip(base, a_)),
            "further_questions_changed_by_removing_unit_and_multiplier": sum(x != y for x, y in zip(a_, b_)),
            "further_questions_changed_by_keeping_only_aliases_and_values": sum(x != y for x, y in zip(a_, c_)),
            "numeric_questions": sum(num),
            "numeric_questions_correct": {"released": sum(x for x, m in zip(base, num) if m), "empty_removed": sum(x for x, m in zip(a_, num) if m),
                                          "only_aliases_and_values": sum(x for x, m in zip(c_, num) if m)}}

    res["other_copies"] = {}
    for item in filter(None, os.environ.get("OTHER_COPIES", "").split(",")):
        label, path = item.split("=", 1)
        n, bad = other_copy(path)
        res["other_copies"][label] = {"file": os.path.basename(path), "sha256": sha256(path), "rows": n, "rows_with_an_empty_reference": bad}

    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(res, open(os.path.join(OUT_DIR, "triviaqa_reference_trace.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)
    lines = ["TriviaQA reference lists traced to the original release (analysis/triviaqa_reference_trace.py)", ""]
    lines.append(f"original unfiltered dev set: {res['original']['questions']:,} questions; answer types {res['original']['answer_types']}")
    for name, f in res["files"].items():
        lines += ["", name, f"  rows {f['rows']:,}; identifiers found in the original {f['identifiers_found_in_original']:,}; reference list = all strings of the answer object except Type: {f['reference_list_equals_all_strings_of_answer_object_except_Type']:,}",
                  f"  rows with an empty reference: {f['rows_with_empty_reference']} = {f['empty_by_answer_type']}; by empty field: {f['empty_by_source_field']}",
                  f"  share of each type: {f['share_of_type_with_empty_reference']}",
                  f"  rows with an empty reference whose type is neither Numerical nor Range: {f['rows_with_empty_reference_not_Numerical_or_Range']}",
                  f"  rows with a non-empty reference that is only a side field (not an alias or value): {dict(sorted(f['rows_with_a_reference_that_is_only_a_side_field'].items()))}"]
    for label, r in res["rescoring"].items():
        lines += ["", label, f"  accuracy: released {r['accuracy_released']:.2f}; empty strings removed {r['accuracy_empty_removed']:.2f} ({r['questions_changed_by_removing_empty']} questions change); "
                  f"also Unit and Multiplier strings removed {r['accuracy_empty_and_unit_multiplier_removed']:.2f} ({r['further_questions_changed_by_removing_unit_and_multiplier']} more); "
                  f"only aliases and values kept {r['accuracy_only_aliases_and_values']:.2f} ({r['further_questions_changed_by_keeping_only_aliases_and_values']} more than empty-removed)",
                  f"  numeric questions (Numerical or Range): {r['numeric_questions']}; correct: {r['numeric_questions_correct']}"]
    for label, r in res["other_copies"].items():
        lines += ["", f"{label}: {r['file']} (sha256 {r['sha256']}): {r['rows']:,} rows, {r['rows_with_an_empty_reference']} with an empty reference"]
    open(os.path.join(OUT_DIR, "triviaqa_reference_trace.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
