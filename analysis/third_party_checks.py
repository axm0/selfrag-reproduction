#!/usr/bin/env python3
"""Checks on other projects' public files that the paper's Appendix A and Appendix H rely on.

    DATA_DIR=data RAGLAB_DATA=/path/to/eval_datasets RAGLAB_RESULTS=/path/to/raglab-eval_results \\
        python -I analysis/third_party_checks.py

Nothing from another project is executed, and none of its files is redistributed here. Inputs:

    outputs/tables/third_party/hf_listing_*.json   file listings of four Hugging Face dataset repositories, as the
                     Hub's API returned them (https://huggingface.co/api/datasets/<repository>?blobs=true), reduced
                     to repository, revision, date and, per file, path, size, git blob id and LFS SHA-256. The
                     listing identifies a file's content without a download: an LFS file by its SHA-256, a small
                     file by its git blob id (SHA-1 of "blob <size>\\0" + content).
    DATA_DIR         the evaluation archive of this study (docs/reproducing.md, "Data"); needed for parts 1 and 2
    RAGLAB_DATA      a local copy of the folder eval_datasets of the dataset repository RAGLAB/data (only
                     the four "first_500_samples" files are read); needed for part 2
    RAGLAB_RESULTS   a local copy of the dataset repository RAGLAB/raglab-eval_results (per-question
                     outputs and released metrics of RAGLAB's runs); needed for part 3. File names may have "|"
                     written as "__".

Parts
    1  which files of RAGLAB/data, jesse-tong/selfrag-eval-data and awinml/crag_self_rag_datasets have the same
       content as a member of the mirror archive this study used
    2  whether RAGLAB's "first 500 samples" evaluation files hold the first 500 rows of the mirror's files
    3  RAGLAB's released per-question outputs: its released accuracy, exact match and F1 recomputed; then accuracy
       rescored with empty references removed (TriviaQA) and digit keys mapped to letters (ARC-Challenge). The
       three metrics are re-implemented here from a reading of RAGLAB's metrics file at commit a1b655e.

Output: outputs/tables/third_party/third_party_checks.json and .txt (OUT_DIR to write elsewhere;
needed when one of the three inputs is missing, so that the saved results are not replaced by incomplete ones).
"""
import collections, glob, hashlib, io, itertools, json, os, re, string, sys, unicodedata, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TP = os.path.join(ROOT, "outputs", "tables", "third_party")
OUT_DIR = os.environ.get("OUT_DIR", TP)
DATA_DIR = os.environ.get("DATA_DIR")
RAGLAB_RESULTS = os.environ.get("RAGLAB_RESULTS")
RAGLAB_DATA = os.environ.get("RAGLAB_DATA")
MIRRORS = ("RAGLAB/data", "jesse-tong/selfrag-eval-data", "awinml/crag_self_rag_datasets")
FIRST500 = {"triviaqa_test_w_gs.jsonl": "eval_datasets/TriviaQA/triviaqa_test_w_gs_first_500_samples.jsonl",
            "arc_challenge_processed.jsonl": "eval_datasets/Arc_Challenge/arc_challenge_processed_first_500_samples.jsonl",
            "popqa_longtail_w_gs.jsonl": "eval_datasets/PopQA/popqa_longtail_w_gs_first_500_samples.jsonl",
            "health_claims_processed.jsonl": "eval_datasets/PubHealth/health_claims_processed_first_500_samples.jsonl"}


def listing(repo):
    return json.load(open(os.path.join(TP, "hf_listing_%s.json" % repo.replace("/", "_")), encoding="utf-8"))


def ids(b):                       # (SHA-256, git blob id) of a byte string
    return hashlib.sha256(b).hexdigest(), hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def same(entry, sha256, blob):    # does a listing entry have this content?
    return entry["lfs_sha256"] == sha256 if entry.get("lfs_sha256") else entry["blob_id"] == blob


def archive():
    for z in (os.path.join(DATA_DIR or "", "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR or "", "eval_data.zip")):
        if DATA_DIR and os.path.exists(z):
            return zipfile.ZipFile(z)
    return None


# ---- RAGLAB's three metrics, re-implemented
def norm(s):
    s = unicodedata.normalize("NFD", s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def m_match(pred, golds):
    return int(any(g in pred for g in golds))


def m_em(pred, golds):
    return max(int(norm(pred) == norm(g)) for g in golds)


def m_f1(pred, golds):
    best = 0.0
    for g in golds:
        p, q = norm(pred).split(), norm(g).split()
        c = sum((collections.Counter(p) & collections.Counter(q)).values())
        if c:
            best = max(best, 2 * (c / len(p)) * (c / len(q)) / (c / len(p) + c / len(q)))
    return best


def golds_of(row, field):
    a = row[field]
    return [a] if isinstance(a, str) else [str(a)] if isinstance(a, bool) else list(a)


def mean(x):
    return sum(x) / len(x)


def main():
    if os.path.abspath(OUT_DIR) == os.path.abspath(TP) and (
            archive() is None or not all(d and os.path.isdir(d) for d in (RAGLAB_DATA, RAGLAB_RESULTS))):
        sys.exit("Without DATA_DIR, RAGLAB_DATA and RAGLAB_RESULTS this would overwrite the saved results with "
                 "incomplete ones. Set all three, or set OUT_DIR to write somewhere else.")
    res, lines = {}, ["Checks on other projects' public files (analysis/third_party_checks.py)", ""]
    z = archive()
    # ---- 1. copies of the evaluation files
    members = {}
    if z is not None:
        for info in z.infolist():
            if not info.filename.endswith("/"):
                members[info.filename] = ids(z.read(info.filename))
    res["mirror_copies"] = {}
    lines.append("1. Files with the same content as a member of the mirror archive (JIM-Zhangxw/eval_self_rag, eval_data.zip)")
    for repo in MIRRORS:
        L = listing(repo)
        hits = sorted((e["path"], m) for e in L["files"] for m, (sha, blob) in members.items() if same(e, sha, blob)) if members else None
        res["mirror_copies"][repo] = dict(revision=L["revision"], last_modified=L["last_modified"], created=L["created"], files_listed=len(L["files"]),
                                          same_content=None if hits is None else [{"file": a, "member": b} for a, b in hits])
        lines.append("   %s (revision %s, created %s, last modified %s): %s" % (
            repo, L["revision"][:7], L["created"][:10], L["last_modified"][:10],
            "needs DATA_DIR" if hits is None else "%d files: %s" % (len(hits), ", ".join(os.path.basename(a) for a, _ in hits))))
    # ---- 2. RAGLAB's first-500 files
    res["raglab_first_500"] = {}
    lines += ["", "2. RAGLAB's first-500 evaluation files against the first 500 rows of the mirror's files"]
    Lr = {e["path"]: e for e in listing("RAGLAB/data")["files"]}
    key = lambda r: (r.get("id"), r["answers"] if "answers" in r else r.get("answerKey"), r.get("question") or r.get("claim"))
    for name, path in FIRST500.items():
        e = Lr.get(path)
        local = os.path.join(RAGLAB_DATA or "", path.split("/", 1)[1]) if RAGLAB_DATA else None
        if z is None or e is None or not (local and os.path.exists(local)):
            res["raglab_first_500"][name] = None
            lines.append("   %s: needs DATA_DIR and RAGLAB_DATA" % name)
            continue
        raw = open(local, "rb").read()
        mine = [json.loads(l) for l in z.read("eval_data/" + name).decode("utf-8").splitlines()[:500]]
        theirs = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        first = b"".join(z.read("eval_data/" + name).splitlines(keepends=True)[:500])
        r = dict(raglab_file=path, local_copy_identical_to_listing=same(e, *ids(raw)), rows=len(theirs),
                 rows_equal_in_identifier_question_and_references=sum(key(a) == key(b) for a, b in zip(theirs, mine)),
                 rows_equal_as_parsed_objects=sum(a == b for a, b in zip(theirs, mine)),
                 byte_identical_to_first_500_rows=bool(raw == first or raw.rstrip(b"\n") == first.rstrip(b"\n")))
        if "triviaqa" in name:
            r["rows_with_empty_reference"] = sum(any(a.strip() == "" for a in x["answers"]) for x in theirs)
        if "arc" in name:
            r["rows_with_digit_key"] = sum(x["answerKey"] in "1234" for x in theirs)
        res["raglab_first_500"][name] = r
        lines.append("   %s: RAGLAB's %s (local copy identical to the listing: %s) has %d rows; identifier, question and references equal those of the mirror's first 500 rows in %d; whole parsed row equal in %d; byte-identical: %s%s" % (
            name, os.path.basename(path), r["local_copy_identical_to_listing"], r["rows"], r["rows_equal_in_identifier_question_and_references"],
            r["rows_equal_as_parsed_objects"], r["byte_identical_to_first_500_rows"],
            ("; rows with an empty reference: %d" % r["rows_with_empty_reference"]) if "rows_with_empty_reference" in r else
            ("; rows with a digit key: %d" % r["rows_with_digit_key"]) if "rows_with_digit_key" in r else ""))
    # ---- 3. RAGLAB's released outputs
    lines += ["", "3. RAGLAB's released per-question outputs (RAGLAB/raglab-eval_results, revision %s)" % listing("RAGLAB/raglab-eval_results")["revision"][:7]]
    if not RAGLAB_RESULTS or not os.path.isdir(RAGLAB_RESULTS):
        res["raglab_rescoring"] = None
        lines.append("   needs RAGLAB_RESULTS")
    else:
        Ls = {e["path"]: e for e in listing("RAGLAB/raglab-eval_results")["files"]}
        base = RAGLAB_RESULTS.rstrip("/") + "/"
        tot = ok = 0
        for p in glob.glob(base + "**/*", recursive=True):
            if os.path.isfile(p):
                tot += 1
                e = Ls.get(p[len(base):].replace("__", "|"))
                ok += bool(e) and same(e, *ids(open(p, "rb").read()))
        field = {"TriviaQA": "answers", "PopQA": "answers", "ArcChallenge": "answerKey", "MMLU": "answerKey"}
        MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}
        rep, runs = {}, {}
        for task, fld in field.items():
            files = sorted(glob.glob(base + task + "/*/*.jsonl"))
            exact = 0
            for fp in files:
                rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
                ev = json.loads(open(fp + ".evaluation", encoding="utf-8").read())
                acc = mean([m_match(r["generation"], golds_of(r, fld)) for r in rows])
                em = mean([m_em(r["generation"], golds_of(r, fld)) for r in rows])
                f1 = mean([m_f1(r["generation"], golds_of(r, fld)) for r in rows])
                exact += max(abs(acc - ev["Accuracy"]), abs(em - ev["Exact match"]), abs(f1 - ev["F1 score"])) < 1e-9
                info = dict(n=len(rows), acc=acc)
                if task == "TriviaQA":
                    info["rows_with_empty_reference"] = sum("" in golds_of(r, fld) for r in rows)
                    info["acc_fixed"] = mean([m_match(r["generation"], [g for g in golds_of(r, fld) if g != ""]) for r in rows])
                if task == "ArcChallenge":
                    info["rows_with_digit_key"] = sum(golds_of(r, fld)[0] in MAP for r in rows)
                    info["acc_fixed"] = mean([m_match(r["generation"], [MAP.get(g, g) for g in golds_of(r, fld)]) for r in rows])
                runs.setdefault(task, {})[os.path.basename(os.path.dirname(fp))] = info
            rep[task] = dict(runs=len(files), all_three_metrics_reproduced=exact, rows_per_run=sorted({v["n"] for v in runs[task].values()}))
        T, A = runs["TriviaQA"], runs["ArcChallenge"]
        drop = [100 * (v["acc"] - v["acc_fixed"]) for v in T.values()]
        rise = [100 * (v["acc_fixed"] - v["acc"]) for v in A.values()]
        flips = sum(1 for a, b in itertools.combinations(sorted(T), 2)
                    if round(500 * (T[a]["acc"] - T[b]["acc"])) * round(500 * (T[a]["acc_fixed"] - T[b]["acc_fixed"])) < 0)
        res["raglab_rescoring"] = dict(
            local_files=tot, local_files_identical_to_listing=ok, reproduction=rep,
            runs_reproduced=sum(r["all_three_metrics_reproduced"] for r in rep.values()), runs=sum(r["runs"] for r in rep.values()),
            triviaqa=dict(runs=len(T), rows_with_empty_reference=sorted({v["rows_with_empty_reference"] for v in T.values()}),
                          accuracy_drop_min=round(min(drop), 3), accuracy_drop_max=round(max(drop), 3),
                          pairs=len(T) * (len(T) - 1) // 2, pairs_whose_order_changes=flips),
            arc_challenge=dict(runs=len(A), rows_with_digit_key=sorted({v["rows_with_digit_key"] for v in A.values()}),
                               accuracy_rise_min=round(min(rise), 3), accuracy_rise_max=round(max(rise), 3)))
        r = res["raglab_rescoring"]
        lines += ["   local files identical to the listed files: %d of %d" % (ok, tot),
                  "   runs whose released accuracy, exact match and F1 are all reproduced: %d of %d (%s)" % (
                      r["runs_reproduced"], r["runs"], ", ".join("%s %d/%d" % (k, v["all_three_metrics_reproduced"], v["runs"]) for k, v in rep.items())),
                  "   TriviaQA, %d runs of %s rows, %s rows with an empty reference: accuracy falls by %.1f to %.1f points when they are removed; %d of %d pairs of runs change order" % (
                      len(T), rep["TriviaQA"]["rows_per_run"], r["triviaqa"]["rows_with_empty_reference"], min(drop), max(drop), flips, r["triviaqa"]["pairs"]),
                  "   ARC-Challenge, %d runs, %s rows with a digit key: accuracy rises by %.1f to %.1f points when keys are mapped" % (
                      len(A), r["arc_challenge"]["rows_with_digit_key"], min(rise), max(rise))]
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(res, open(os.path.join(OUT_DIR, "third_party_checks.json"), "w", encoding="utf-8"), indent=1, sort_keys=True)
    open(os.path.join(OUT_DIR, "third_party_checks.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
