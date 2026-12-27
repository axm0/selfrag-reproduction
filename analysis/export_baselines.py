"""Export the per-question outputs of the Llama-2 baseline runs (Section 8 and Appendix L) to releasable files.

The baseline runs used the repository's baseline script, retrieval_lm/run_baseline_lm.py, unedited. Its result file
holds, for every question, the question, the reference answers, the prompt and the text of the passages. None of
these is redistributed (THIRD_PARTY.md). This script writes one file per table cell (a model, with or without
retrieval, on one evaluation file, in one configuration) that holds, for every run of the cell,

  kept      the text the script saved as the answer (`preds`) and the 0/1 score it saved (`metric_results`).
            An answer whose text matches a pattern of analysis/identifier_patterns.py (an e-mail address, an IP
            address, a link to a profile or account, an @handle, a terminal prompt with a user name, a
            telephone-like number) is not released: its text is replaced by that module's marker, which keeps the
            number of characters and words and the SHA-256 of the original text. Its saved score and every flag
            under `derived` are computed from the original text and stay in the file, and `withheld` lists, for
            each such answer, the patterns it matched (and on PubHealth whether the text held a capitalised label,
            which one column of Table L1 needs)
  added     `ids`      question identifiers from the evaluation file (null where the file has none)
            `derived`  0/1 flags computed here from the reference answers, so that the tables can be recomputed
                       without the evaluation files: see FLAGS below
            `info`     the command, seed, hashes and times the run recorded (text of the run's info.txt, with
                       the rented machine's folders written as $BL and $TOOLS and the serial identifiers of its
                       four GPUs written as GPU-A to GPU-D: see scrub_info below)
            `answers_with_question`  how many released answers repeat their own question verbatim (questions of
                       20 or more characters)
            `passage_titles`  retrieval cells: for every question the titles of the passages its prompt held, where
                       the passage has a retriever identifier (null for the web-search passages of the *_w_gs files)

and one file with the flags of our ten main Self-RAG runs that the comparison needs and the earlier export does not
hold (`case_ignored`: the released test with both sides lower-cased).

Usage (from the repository root):
    python -I analysis/export_baselines.py
Environment:
    RAW_OUTPUTS  folder holding baselines/runs/<run>/output.jsonl.gz and info.txt, and the raw Self-RAG outputs
                 (default: raw_outputs; never committed)
    DATA_DIR     folder holding selfrag_eval_mirror/eval_data.zip or the extracted files (default: data)
Writes outputs/per_question/baselines/<configuration>/<model>_<mode>_<file>.json.gz,
outputs/per_question/baselines/selfrag_case_ignored.json.gz and outputs/logs/baseline_runs_info.txt.
"""
import csv, gzip, hashlib, io, json, os, re, sys, zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identifier_patterns as ip

RAW = os.environ.get("RAW_OUTPUTS", "raw_outputs")
DATA_DIR = os.environ.get("DATA_DIR", "data")
DEST = os.path.join("outputs", "per_question", "baselines")

FILES = {"popqa": "popqa_longtail_w_gs.jsonl", "tqa7313": "triviaqa_test_w_gs.jsonl", "tqa11313": "triviaqa_test.jsonl",
         "pubhealth": "health_claims_processed.jsonl", "arc": "arc_challenge_processed.jsonl"}
ROWS = {"popqa": 1399, "tqa7313": 7313, "tqa11313": 11313, "pubhealth": 987, "arc": 1172}
OPEN = ("popqa", "tqa7313", "tqa11313")
MODELS = ("llama2-7b", "llama2-13b", "llama2-13b-chat")
MODES = ("noret", "ret")
DIGIT2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}
# configuration folder -> (suffix of the run folders on the small files, suffix on the two TriviaQA files)
#   readme_configuration   the README's flags, every other setting at the script's default (TriviaQA: --batch_size 100)
#   second_configuration   the settings the paper describes where an argument can set them (Appendix L)
#   batch_size_check       PopQA at --batch_size 100 and the 7,313-question TriviaQA file at the default batch size
CONFIGS = {"readme_configuration": ("", "_bs100"), "second_configuration": ("_paper", "_paper_bs100")}
BATCH_CHECK = [("%s_%s_popqa_bs100" % (m, mode), "popqa") for m in MODELS for mode in MODES] + \
              [("llama2-7b_noret_tqa7313", "tqa7313"), ("llama2-7b_ret_tqa7313", "tqa7313")]
SELFRAG = {  # our ten main Self-RAG runs: label -> (raw output under RAW, evaluation file key)
    "7B|popqa": ("pc_run/out2/popqa_adaptive.json", "popqa"), "13B|popqa": ("pod_run/out/popqa_13b.json", "popqa"),
    "7B|tqa7313": ("pod_run/out/triviaqa_adaptive.json", "tqa7313"), "13B|tqa7313": ("pod_run/out/triviaqa_13b.json", "tqa7313"),
    "7B|tqa11313": ("pod_run/out/triviaqa_full_adaptive.json", "tqa11313"), "13B|tqa11313": ("pod_run/out/triviaqa_full_13b.json", "tqa11313")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_eval = {}


def eval_rows(key):
    if key not in _eval:
        name, rows = FILES[key], []
        fh = None
        for sub in (os.path.join("selfrag_eval_mirror", "eval_data"), "eval_data", ""):
            p = os.path.join(DATA_DIR, sub, name)
            if os.path.exists(p):
                fh = open(p, encoding="utf-8")
                break
        if fh is None:
            for z in (os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")):
                if os.path.exists(z):
                    fh = io.TextIOWrapper(zipfile.ZipFile(z).open("eval_data/" + name), encoding="utf-8")
                    break
        if fh is None:
            raise FileNotFoundError("%s not found under %s" % (name, DATA_DIR))
        with fh:
            for line in fh:
                r = json.loads(line)
                rows.append({"id": r.get("id"), "gold": [r["answerKey"]] if "answerKey" in r else r["answers"],
                             "titles": [c["title"] if "id" in c else None for c in r["ctxs"][:10]]})   # no title where the passage has no retriever id
        assert len(rows) == ROWS[key], (key, len(rows))
        _eval[key] = rows
    return _eval[key]


# FLAGS written under `derived` for every run (one entry per question, in file order). "script" is the score the
# baseline script computes: with --metric match (PopQA, TriviaQA) 1 if any reference is a substring of the saved
# text, with --metric accuracy (PubHealth, ARC-Challenge) 1 if the first reference is; both case-sensitive.
#   every file
#     selfrag_path    the scoring path of the Self-RAG short-form script applied to the same text: SUPPORTS / REFUTES
#                     mapped to true / false, then 1 if any reference is a substring
#   PopQA, TriviaQA
#     case_ignored    "script" with the text and the references lower-cased
#     empty_removed   "script" with empty reference strings removed (Section 5)
#   PubHealth
#     lowercased      "script" with the text lower-cased (the post-processing the original paper describes)
#   ARC-Challenge
#     mapped          "script" with digit answer keys mapped to letters (Section 5)
def script_score(o, G, closed):
    return int(G[0] in o) if closed else int(any(g in o for g in G))


def selfrag_path(o, G):
    o = "true" if "SUPPORTS" in o else "false" if "REFUTES" in o else o
    return int(any(g in o for g in G))


def derive(texts, golds, key):
    closed = key not in OPEN
    d = {"selfrag_path": [selfrag_path(o, G) for o, G in zip(texts, golds)]}
    if not closed:
        d["case_ignored"] = [script_score(o.lower(), [g.lower() for g in G], False) for o, G in zip(texts, golds)]
        d["empty_removed"] = [script_score(o, [g for g in G if g != ""], False) for o, G in zip(texts, golds)]
    if key == "pubhealth":
        d["lowercased"] = [script_score(o.lower(), G, True) for o, G in zip(texts, golds)]
    if key == "arc":
        d["mapped"] = [script_score(o, [DIGIT2LETTER.get(g, g) for g in G], True) for o, G in zip(texts, golds)]
    return d


INFO = []
COPIED = []
WITHHELD = []
GPU_IDS = {}


def scrub_info(text):
    """The run record without what identifies the rented machine: its two working folders become $BL and $TOOLS,
    and the serial identifier of each GPU becomes GPU-A, GPU-B, ... in the order in which the identifiers are first
    met (runs are read in a fixed order, so the letters are the same on every export). Nothing else is changed."""
    text = text.replace("/root/bl", "$BL").replace("/root/x", "$TOOLS")
    for u in re.findall(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text):
        GPU_IDS.setdefault(u, "GPU-" + "ABCDEFGH"[len(GPU_IDS)])
        text = text.replace(u, GPU_IDS[u])
    assert "/root/" not in text and not re.search(r"GPU-[0-9a-f]{8}-", text)
    return text


def read_run(run, key):
    folder = os.path.join(RAW, "baselines", "runs", run)
    p = os.path.join(folder, "output.jsonl.gz")
    texts, saved, released, withheld = [], [], [], {}
    golds = [r["gold"] for r in eval_rows(key)]
    copied = echoed = 0
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            r = json.loads(line)
            assert r["golds"] == golds[i], (run, i)              # the questions of the evaluation file, in its order
            texts.append(r["output"])
            o, par = r["output"], r.get("paragraph")
            out, kinds = ip.apply(o)                             # identifier-like text is withheld (identifier_patterns.py)
            released.append(out)
            if kinds:
                withheld[str(i)] = {"patterns": kinds}
                if key == "pubhealth":
                    withheld[str(i)]["capital_label"] = int("True" in o or "False" in o)
            # counted on the text that is released: a verbatim span of 60 or more characters of the passages in the
            # prompt, and the question itself (20 or more characters) repeated in the answer
            elif par and len(o) >= 60:
                copied += any(o[k:k + 60] in par for k in range(len(o) - 59))
            q = r.get("question") or r.get("claim") or ""
            echoed += (not kinds) and len(q) >= 20 and q in o
            saved.append(int(float(r["metric_result"])))
            assert saved[-1] == float(r["metric_result"])
    assert len(texts) == ROWS[key], (run, len(texts))
    closed = key not in OPEN
    assert saved == [script_score(o, G, closed) for o, G in zip(texts, golds)], run   # the saved score is the script's
    info = scrub_info(open(os.path.join(folder, "info.txt"), encoding="utf-8").read())
    INFO.append("===== %s\n%s" % (run, info.rstrip("\n")))
    derived = derive(texts, golds, key)                           # scores and flags come from the original text
    assert all(ip.withheld(o) == (len(t), len(t.split()), hashlib.sha256(t.encode("utf-8")).hexdigest()) for o, t in zip(released, texts) if o != t)
    assert sum(o != t for o, t in zip(released, texts)) == len(withheld) and not any(ip.kinds(o) for o in released if ip.withheld(o) is None)
    COPIED.append((run, copied, len(texts) - len(withheld)))
    WITHHELD.append((run, key, len(texts), withheld))
    return {"run": run, "preds": released, "metric_results": saved, "derived": derived, "withheld": withheld,
            "raw_sha256": sha256(p), "answers_with_passage_span": str(copied), "answers_with_question": str(echoed), "info": info}


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as g:                 # mtime 0: the same bytes on every export
        g.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    return os.path.getsize(path)


def export_cell(folder, name, key, runs):
    """runs: {label: run folder}. One file for the cell."""
    obj = {"cell": name, "file": FILES[key], "n": str(ROWS[key]), "ids": [r["id"] for r in eval_rows(key)], "runs": {}}
    if "_ret_" in name:                                           # titles of the passages the prompt held, where they have a retriever id
        top = 1 if folder != "second_configuration" else 10 if key in OPEN else 5
        obj["passages_in_prompt"] = str(top)
        obj["passage_titles"] = [r["titles"][:top] for r in eval_rows(key)]
    for label, run in runs.items():
        obj["runs"][label] = read_run(run, key)
    size = write(os.path.join(DEST, folder, name + ".json.gz"), obj)
    print("export %s/%s: %d runs of %d questions, %.1f MB" % (folder, name, len(runs), ROWS[key], size / 1e6), flush=True)


def main():
    runs_dir = os.path.join(RAW, "baselines", "runs")
    have = set(os.listdir(runs_dir))
    used = set()
    for folder, (small, tq) in CONFIGS.items():
        for m in MODELS:
            for mode in MODES:
                for key in FILES:
                    stem = "%s_%s_%s%s" % (m, mode, key, tq if key.startswith("tqa") else small)
                    runs = {"seed%d" % k: "%s_seed%d" % (stem, k) for k in range(3) if "%s_seed%d" % (stem, k) in have}
                    if not runs:
                        continue                                   # a cell that the configuration does not have
                    for extra in ("repeat", "launcher"):           # the two checks of the plain command
                        if "%s_seed0_%s" % (stem, extra) in have:
                            runs["seed0_" + extra] = "%s_seed0_%s" % (stem, extra)
                    used |= set(runs.values())
                    export_cell(folder, "%s_%s_%s" % (m, mode, key), key, runs)
    for stem, key in BATCH_CHECK:
        runs = {"seed%d" % k: "%s_seed%d" % (stem, k) for k in range(3) if "%s_seed%d" % (stem, k) in have}
        used |= set(runs.values())
        export_cell("batch_size_check", stem, key, runs)
    assert used == have, sorted(have - used)[:5]                    # every run folder is in exactly one cell file
    print("runs exported:", len(used))
    ret = [(c, n) for run, c, n in COPIED if "_ret_" in run]
    print("released answers that contain a verbatim span of 60 or more characters of the passages in their prompt: %d of %d in %d runs with retrieval (%.2f%%); largest share in one run %.2f%%"
          % (sum(c for c, _ in ret), sum(n for _, n in ret), len(ret), 100.0 * sum(c for c, _ in ret) / sum(n for _, n in ret), max(100.0 * c / n for c, n in ret)))
    # the Self-RAG runs under the case-ignored variant
    out = {}
    for label, (raw, key) in SELFRAG.items():
        d = json.load(open(os.path.join(RAW, raw), encoding="utf-8"))
        golds = [r["gold"] for r in eval_rows(key)]
        assert len(d["preds"]) == len(golds)
        out[label] = {"run": raw[:-5], "case_ignored": [selfrag_path(p.lower(), [g.lower() for g in G]) for p, G in zip(d["preds"], golds)]}
    write(os.path.join(DEST, "selfrag_case_ignored.json.gz"), out)
    os.makedirs(os.path.join("outputs", "logs"), exist_ok=True)
    open(os.path.join("outputs", "logs", "baseline_runs_info.txt"), "w", encoding="utf-8").write("\n\n".join(sorted(INFO)) + "\n")
    print("wrote outputs/logs/baseline_runs_info.txt (%d runs)" % len(INFO))
    # how many answers are withheld: one row per cell file and pattern, and the totals
    os.makedirs(os.path.join("outputs", "tables", "withheld"), exist_ok=True)
    names = list(ip.PATTERNS)
    cellof = {}
    for root, _, files in sorted(os.walk(DEST)):
        if os.path.basename(root) == "third_configuration":      # written by export_baselines_config3.py
            continue
        for fn in sorted(files):
            d = json.loads(gzip.open(os.path.join(root, fn), "rt", encoding="utf-8").read())
            for r in d.get("runs", {}).values():
                cellof[r["run"]] = os.path.relpath(os.path.join(root, fn), DEST).replace(os.sep, "/")
    per = {}
    for run, key, n, w in WITHHELD:
        row = per.setdefault(cellof[run], dict(answers=0, withheld=0, **{k: 0 for k in names}))
        row["answers"] += n
        row["withheld"] += len(w)
        for v in w.values():
            for k in v["patterns"]:
                row[k] += 1
    with open(os.path.join("outputs", "tables", "withheld", "baseline_withheld.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["file", "answers", "withheld"] + names)
        for f in sorted(per):
            wr.writerow([f, per[f]["answers"], per[f]["withheld"]] + [per[f][k] for k in names])
        wr.writerow(["all"] + [sum(v[c] for v in per.values()) for c in ["answers", "withheld"] + names])
    print("answers withheld for identifier-like text: %d of %d in %d of %d cell files; by pattern (an answer can match several): %s"
          % (sum(v["withheld"] for v in per.values()), sum(v["answers"] for v in per.values()), sum(v["withheld"] > 0 for v in per.values()), len(per),
             ", ".join("%s %d" % (k, sum(v[k] for v in per.values())) for k in names)))
    print("released answers that repeat their own question (20 or more characters): %d" % sum(
        int(r["answers_with_question"]) for root, _, files in sorted(os.walk(DEST)) if os.path.basename(root) != "third_configuration" for fn in sorted(files)
        for r in json.loads(gzip.open(os.path.join(root, fn), "rt", encoding="utf-8").read()).get("runs", {}).values()))
    # the exported baseline files hold no text that matches a pattern, no folder or identifier of the rented machine
    # and none of the fields that are not redistributed
    left = 0
    for root, _, files in sorted(os.walk(DEST)):
        if os.path.basename(root) == "third_configuration":      # written by export_baselines_config3.py
            continue
        for fn in sorted(files):
            t = gzip.open(os.path.join(root, fn), "rt", encoding="utf-8").read()
            d = json.loads(t)
            if "runs" in d:
                left += sum(1 for r in d["runs"].values() for o in r["preds"] if ip.withheld(o) is None and ip.kinds(o))
            assert "/root/" not in t and not re.search(r"GPU-[0-9a-f]{8}-", t), fn
            for key in ("question", "golds", "answers", "paragraph", "instruction", "ctxs", "claim"):
                assert '"%s":' % key not in t, (fn, key)
    print("released baseline answers that match a pattern: %d" % left)
    assert left == 0
    # outputs/MANIFEST.sha256 as analysis/export_outputs.py writes it: every file under outputs/per_question
    lines = []
    for root, _, files in sorted(os.walk(os.path.join("outputs", "per_question"))):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            lines.append("%s  %s" % (sha256(p), os.path.relpath(p, "outputs").replace(os.sep, "/")))
    open(os.path.join("outputs", "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
    print("wrote outputs/MANIFEST.sha256 (%d files)" % len(lines))


if __name__ == "__main__":
    main()
