"""Export the raw run outputs to releasable per-question files: passage text and prompts removed.

The raw output of run_short_form.py / run_short_form_logged.py holds, for every question, the full prompt and
the full text of every retrieved passage. Neither may be redistributed (see THIRD_PARTY.md), so this script
writes a copy of each finished run with

  removed   `prompts` (question text), and `ctx.text` of every passage; `ctx.title` where the passage has no
            retriever id (the web-search passages of the *_w_gs files; the articles of those that an answer
            quotes are listed by quoted_passage_titles.py)
  kept      everything the model generated or the script computed: final answers, per-passage answers, saved
            scores, relevance / support / utility / sequence signals and their token probabilities, the
            pre-retrieval answer, the saved 0/1 metric, and each passage's position, retriever id, title and
            retriever score where the passage has an id
  added     `ids`      question identifiers from the evaluation file (null where the file has none)
            `derived`  0/1 flags computed here from the gold answers, so that the tables can be recomputed
                       without the evaluation files (which are not redistributed): see FLAGS below
            `_export`  provenance: SHA-256 of the raw output and of the evaluation file

The key layout of the raw file is otherwise unchanged, so the analysis scripts run on either copy.

The long-form (ASQA) outputs get the same treatment (LONGFORM below): the question, the gold answers and the
passage text are removed from the output file, and the question and the stored-prompt field from the
per-candidate log; generated text, reflection tokens, scores, passage ids and titles and the per-question metric values stay.

Usage (from the repository root):
    python -I analysis/export_outputs.py            # every run in RUNS / LONGFORM whose raw file exists
    python -I analysis/export_outputs.py NAME ...   # only the named runs ("shards": only the shard sizes)
Environment:
    RAW_OUTPUTS  folder holding pc_run/out, pc_run/out2, pod_run/out, pod_run/longform and pod_run/replication as
                 copied from the run machines (default: raw_outputs; never committed)
    DATA_DIR     folder holding selfrag_eval_mirror/eval_data/*.jsonl (default: data)
Writes outputs/per_question/<same relative path> (<path>.gz above 45 MB), pod_run/out/shard_sizes.json, and
rewrites outputs/MANIFEST.sha256.
"""
import gzip, hashlib, json, os, re, string, sys

RAW = os.environ.get("RAW_OUTPUTS", "raw_outputs")
DATA_DIR = os.environ.get("DATA_DIR", "data")
DEST = os.path.join("outputs", "per_question")
GZIP_ABOVE = 45_000_000  # characters; larger exports are written as <name>.gz

# name (relative path under RAW and under DEST)   evaluation file              task     rows
# To add a finished run later: one line here, then one line in verify/verify_paper.py.
RUNS = [
    ("pc_run/out/popqa_adaptive.json",   "popqa_longtail_w_gs.jsonl",     "open",  1399),  # 7B, unlogged, Table 2
    ("pc_run/out/arc_c.json",            "arc_challenge_processed.jsonl", "arc_c", 1172),
    ("pc_run/out/pubhealth.json",        "health_claims_processed.jsonl", "fever",  987),
    ("pc_run/out2/popqa_adaptive.json",  "popqa_longtail_w_gs.jsonl",     "open",  1399),  # 7B, logged, Tables 4-11
    ("pc_run/out2/arc_c.json",           "arc_challenge_processed.jsonl", "arc_c", 1172),
    ("pc_run/out2/pubhealth.json",       "health_claims_processed.jsonl", "fever",  987),
    ("pc_run/out2/popqa_noret.json",     "popqa_longtail_w_gs.jsonl",     "open",  1399),  # --mode no_retrieval
    ("pod_run/out/arc_c_noret.json",     "arc_challenge_processed.jsonl", "arc_c", 1172),  # rented H100
    ("pod_run/out/pubhealth_noret.json", "health_claims_processed.jsonl", "fever",  987),
    ("pod_run/out/popqa_13b.json",       "popqa_longtail_w_gs.jsonl",     "open",  1399),  # 13B checkpoint
    ("pod_run/out/arc_c_13b.json",       "arc_challenge_processed.jsonl", "arc_c", 1172),
    ("pod_run/out/pubhealth_13b.json",   "health_claims_processed.jsonl", "fever",  987),
    ("pod_run/out/smoke_popqa40.json",   "popqa_longtail_w_gs.jsonl",     "open",    40),  # cross-hardware check
    ("pod_run/out/triviaqa_adaptive.json",    "triviaqa_test_w_gs.jsonl",  "open", 7313),  # 7B, five shards merged
    ("pod_run/out/triviaqa_full_adaptive.json", "triviaqa_test.jsonl",     "open", 11313), # 7B, the 11,313-row file
    ("pod_run/out/triviaqa_13b.json",         "triviaqa_test_w_gs.jsonl",  "open", 7313),  # 13B, five shards merged
    ("pod_run/out/triviaqa_full_13b.json",    "triviaqa_test.jsonl",       "open", 11313), # 13B, the 11,313-row file (2026-12-25)
    ("pod_run/pod13b_records/smoke/smoke13b_wgs40.json", "triviaqa_test_w_gs.jsonl", "open", 40),  # 13B, first 40 questions again on the machines of 2026-12-25
    # Section 9 and Appendix H (one rented H100). R = pod_run/replication
    ("pod_run/replication/control_pinned/out/popqa_wgs_7b_pinned.json", "popqa_longtail_w_gs.jsonl", "open", 1399),  # pinned stack, second GPU type
    ("pod_run/replication/control_pinned/out/pubhealth_7b_pinned.json", "health_claims_processed.jsonl", "fever", 987),
    ("pod_run/replication/arm1/out/popqa_longtail_7b.json",        "popqa_longtail.jsonl",       "open", 1399),  # arm 1: the plain passage list
    ("pod_run/replication/arm2/out/popqa_wgs_7b_new.json",         "popqa_longtail_w_gs.jsonl",  "open", 1399),  # arm 2: current stack
    ("pod_run/replication/arm2/out/pubhealth_7b_new.json",         "health_claims_processed.jsonl", "fever", 987),
    ("pod_run/replication/arm2/out/popqa_wgs_7b_new_paraspace.json", "popqa_longtail_w_gs.jsonl", "open", 1399), # diagnostic: one space after the passage marker
    ("pod_run/replication/arm2/out/popqa_wgs_7b_new_rep2.json",    "popqa_longtail_w_gs.jsonl",  "open", 1399),  # arm 2 again: the same command on the same machine (Section 3.3)
    ("pod_run/replication/arm2/out/pubhealth_7b_new_rep2.json",    "health_claims_processed.jsonl", "fever", 987),
    ("pod_run/replication/arm2/out/smoke_popqa40_new.json",        "popqa_longtail_w_gs.jsonl",  "open",   40),  # all log-probabilities requested
    ("pod_run/replication/arm2/out/smoke_popqa40_new_ids.json",    "popqa_longtail_w_gs.jsonl",  "open",   40),  # reflection-token ids only
    ("pod_run/replication/arm3/out/popqa_wgs_llama3.json",         "popqa_longtail_w_gs.jsonl",  "open", 1399),  # arm 3: RAGLAB/selfrag_llama3-8B
    ("pod_run/replication/arm3/out/pubhealth_llama3.json",         "health_claims_processed.jsonl", "fever", 987),
    ("pod_run/replication/arm3/out/popqa_wgs_llama3_always.json",  "popqa_longtail_w_gs.jsonl",  "open", 1399),  # --mode always_retrieve
    ("pod_run/replication/arm3/out/pubhealth_llama3_always.json",  "health_claims_processed.jsonl", "fever", 987),
    # 13B on PubHealth: hardware, run-to-run and library controls and a no-retrieval run (2026-12-25). R13 = pod_run/replication13b
    ("pod_run/replication13b/control_pinned_h100/out/pubhealth_13b_pinned.json", "health_claims_processed.jsonl", "fever", 987),  # pinned stack, another H100
    ("pod_run/replication13b/control_pinned_a100/out/pubhealth_13b_pinned.json", "health_claims_processed.jsonl", "fever", 987),  # pinned stack, A100 80 GB
    ("pod_run/replication13b/control_pinned_l40s/out/pubhealth_13b_pinned.json", "health_claims_processed.jsonl", "fever", 987),  # pinned stack, L40S 48 GB
    ("pod_run/replication13b/arm2/out/pubhealth_13b_new.json",                   "health_claims_processed.jsonl", "fever", 987),  # current stack, H100
    ("pod_run/replication13b/noret/out/pubhealth_13b_noret.json",                "health_claims_processed.jsonl", "fever", 987),  # pinned stack, --mode no_retrieval
    # Extra controls (pinned stack, one rented machine with two H100s, one process per GPU). EX = pod_run/extra_controls
    ("pod_run/extra_controls/run1_tqa_7b_noret/triviaqa_full_7b_noret.json",   "triviaqa_test.jsonl",           "open", 11313),  # 7B, --mode no_retrieval, five shards merged
    ("pod_run/extra_controls/run2_popqa_13b_noret/popqa_13b_noret.json",       "popqa_longtail_w_gs.jsonl",     "open",  1399),  # 13B, --mode no_retrieval
    ("pod_run/extra_controls/run3_tqa_13b_noret/triviaqa_full_13b_noret.json", "triviaqa_test.jsonl",           "open", 11313),  # 13B, --mode no_retrieval, five shards merged
    ("pod_run/extra_controls/run4_arc_13b_noret/arc_13b_noret.json",           "arc_challenge_processed.jsonl", "arc_c", 1172),  # 13B, --mode no_retrieval
    ("pod_run/extra_controls/run6_pubhealth_13b_defaultmem/pubhealth_13b_defaultmem.json", "health_claims_processed.jsonl", "fever", 987),  # 13B, memory fraction not set (3,733 cache blocks)
    # run 5c: three packages at the versions of the repository's environment.yml (ray 2.9.0, setuptools 68.2.2, pyarrow 14.0.2)
    ("pod_run/extra_controls/run5c_pubhealth_13b_ws2_envyml/pubhealth_13b_ws2_envyml.json",  "health_claims_processed.jsonl", "fever", 987),  # 13B, two H100s, --world_size 2
    ("pod_run/extra_controls/run5c_pubhealth_13b_ws2_envyml/pubhealth_13b_1gpu_envyml.json", "health_claims_processed.jsonl", "fever", 987),  # 13B, the same environment on one H100
]
# merged file -> pattern of its five shard outputs (sizes are recorded in pod_run/out/shard_sizes.json)
SHARDS = {"pod_run/out/triviaqa_adaptive.json": "pod_run/out/trivia_%d.json",
          "pod_run/out/triviaqa_full_adaptive.json": "pod_run/out/tqfull_%d.json",
          "pod_run/out/triviaqa_13b.json": "pod_run/out/tq13b_%d.json",
          "pod_run/out/triviaqa_full_13b.json": "pod_run/out/tqfull13b_%d.json",
          "pod_run/extra_controls/run1_tqa_7b_noret/triviaqa_full_7b_noret.json": "pod_run/extra_controls/run1_tqa_7b_noret/tq7b_noret_%d.json",
          "pod_run/extra_controls/run3_tqa_13b_noret/triviaqa_full_13b_noret.json": "pod_run/extra_controls/run3_tqa_13b_noret/tq13b_noret_%d.json"}
# long-form (ASQA) runs, under RAW_OUTPUTS/pod_run/longform/{out,eval}; one line per configuration
LONGFORM = ["asqa948_base", "asqa948_fixa", "asqa948_fixb", "asqa948_fixab", "asqa948_new_base",
            "asqa948_13b_base", "asqa948_13b_fixb",       # 13B, released behaviour and special tokens kept (2026-12-25)
            "asqa100_7b_unmodified"]                      # the released run_long_form_static.py, unchanged, on the first 100 questions (output file only: that script writes no log)
LF = "pod_run/longform"
# name -> (folder of the output file and its log, folder of the per-question metric files); default: LF/out, LF/eval
LF_DIRS = {"asqa948_new_base": ("pod_run/replication/arm2/longform_out", "pod_run/replication/arm2/longform_eval"),  # current stack
           "asqa948_13b_base": ("pod_run/longform13b/out", "pod_run/longform13b/eval"),
           "asqa948_13b_fixb": ("pod_run/longform13b/out", "pod_run/longform13b/eval"),
           "asqa100_7b_unmodified": ("pod_run/extra_controls/run7_asqa100_7b_unmodified", "pod_run/extra_controls/run7_asqa100_7b_unmodified")}

CONTROL = ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]", "[No Retrieval]", "[Retrieval]",
           "[Irrelevant]", "[Relevant]", "<paragraph>", "</paragraph>", "[Utility:1]", "[Utility:2]", "[Utility:3]",
           "[Utility:4]", "[Utility:5]"]


def post_closed(a):  # postprocess_answer_option_conditioned in the released script
    for t in CONTROL:
        a = a.replace(t, "")
    return a.replace("</s>", "").replace("\n", "").replace("<|endoftext|>", "")


def released_match(pred, answers):  # what main() of the released script does before metrics.match
    if isinstance(pred, str) and pred and (pred[0] == "#" or pred[0] == ":"):
        pred = pred[1:]
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    return int(any(gt in pred for gt in answers))


_PUNCT = set(string.punctuation)
DIGIT2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


def norm(s, articles=True):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    if articles:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def strict_match(pred, answers):
    """Normalised word-boundary match, as in analysis/selfrag_final_tables.py: lower-case, punctuation and
    articles removed, white space collapsed; the alias must occur as a run of whole words. An alias that
    normalises to nothing never matches, except that an alias consisting only of an article (the ARC key "A")
    is compared without article removal on both sides."""
    if pred and pred[0] in "#:":
        pred = pred[1:]
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    p1, p0 = " " + norm(pred) + " ", None
    for g in answers:
        n = norm(g)
        if n:
            if " " + n + " " in p1:
                return 1
        else:
            n0 = norm(g, articles=False)
            if n0:
                if p0 is None:
                    p0 = " " + norm(pred, articles=False) + " "
                if " " + n0 + " " in p0:
                    return 1
    return 0


def exact_norm(pred, answers):
    """Normalised exact match without article removal (closed tasks), as in analysis/selfrag_final_tables.py."""
    if pred and pred[0] in "#:":
        pred = pred[1:]
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    p = norm(pred, articles=False)
    return int(any(p == norm(g, articles=False) and p != "" for g in answers))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_UNZIPPED = {}


def eval_file(name):
    for sub in (os.path.join("selfrag_eval_mirror", "eval_data"), "eval_data"):
        p = os.path.join(DATA_DIR, sub, name)
        if os.path.exists(p):
            return p
    z = os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip")
    if os.path.exists(z):   # a member that was never unpacked: read it from the archive into a temporary folder
        if name not in _UNZIPPED:
            import tempfile, zipfile
            _UNZIPPED[name] = zipfile.ZipFile(z).extract("eval_data/" + name, tempfile.mkdtemp(prefix="eval_member_"))
        return _UNZIPPED[name]
    raise FileNotFoundError(f"{name} not found under {DATA_DIR} (see docs/reproducing.md, 'Data')")


def golds_for(row, task):
    if task == "arc_c":
        return [row["answerKey"]]
    if "answers" in row:
        return row["answers"]
    a = row["answer"]
    return [a] if isinstance(a, str) else a


# FLAGS written under `derived` (one entry per question, in file order). "released" is the scoring path of the
# released script for --metric match: strip one leading "#" or ":", map SUPPORTS / REFUTES, case-sensitive
# substring test. Answers of single passages are post-processed first on the closed tasks, the pre-retrieval answer
# on every task, as the script does. Definitions follow analysis/selfrag_final_tables.py.
#   every task
#     passage_match        list: released metric on each passage's answer
#     passage_strict       list: normalised word-boundary match on each passage's answer (ARC: digit keys mapped)
#     noret_match          released metric on the pre-retrieval answer (`no_retrieval`); noret_strict likewise
#     strict               normalised word-boundary match on the final answer (gold list as released)
#     strict_mapped        the same with ARC digit keys mapped to letters (equal to `strict` on the other tasks)
#     gold_has_empty       the gold list holds an empty (or blank) string
#     empty_removed        released metric with those strings removed from the gold list
#   open tasks and PubHealth
#     gold_has_short_alias the gold list holds an alias of one or two characters
#     short_removed        released metric with the one- and two-character aliases removed (empty strings stay)
#   ARC-Challenge
#     key_is_digit, has_fifth_option, mapped (released metric against the key with digits mapped to letters),
#     exact_mapped (normalised exact match against the mapped key)
#   closed tasks
#     exact                normalised exact match against the gold list as released
#   PubHealth
#     gold_true            the gold label is "true"
def derive(d, gold, task):
    closed = task in ("arc_c", "fever")
    A = [golds_for(g, task) for g in gold]
    M = [[DIGIT2LETTER.get(x, x) for x in a] for a in A] if task == "arc_c" else A   # digit keys mapped
    out = {"passage_match": [], "passage_strict": [], "noret_match": [], "noret_strict": []}
    for r, a, m in zip(d["all_results"], A, M):
        keys = sorted((k for k in r if k.startswith("retrieval_")), key=lambda k: int(k.split("_")[1]))
        ans = [post_closed(r[k]["pred"]) if closed else r[k]["pred"] for k in keys]
        out["passage_match"].append([released_match(x, a) for x in ans])
        out["passage_strict"].append([strict_match(x, m) for x in ans])
        nr = r.get("no_retrieval")
        out["noret_match"].append(None if nr is None else released_match(post_closed(nr), a))
        out["noret_strict"].append(None if nr is None else strict_match(post_closed(nr), m))
    P = d["preds"]
    out["strict"] = [strict_match(p, a) for p, a in zip(P, A)]
    out["strict_mapped"] = [strict_match(p, m) for p, m in zip(P, M)]
    out["gold_has_empty"] = [int(any(x.strip() == "" for x in a)) for a in A]
    out["empty_removed"] = [released_match(p, [x for x in a if x.strip() != ""]) for p, a in zip(P, A)]
    if task != "arc_c":
        out["gold_has_short_alias"] = [int(any(0 < len(x.strip()) <= 2 for x in a)) for a in A]
        out["short_removed"] = [released_match(p, [x for x in a if not (0 < len(x.strip()) <= 2)]) for p, a in zip(P, A)]
    if task == "arc_c":
        out["key_is_digit"] = [int(g["answerKey"] in DIGIT2LETTER) for g in gold]
        out["has_fifth_option"] = [int(len(g["choices"]["label"]) == 5) for g in gold]
        out["mapped"] = [released_match(p, m) for p, m in zip(P, M)]
        out["exact_mapped"] = [exact_norm(p, m) for p, m in zip(P, M)]
    if closed:
        out["exact"] = [exact_norm(p, a) for p, a in zip(P, A)]
    if task == "fever":
        out["gold_true"] = [int(g["answers"][0] == "true") for g in gold]
    return out


def string_fields(o, path=""):
    """Paths of all string-valued leaves, with list indices and retrieval numbers collapsed."""
    if isinstance(o, str):
        yield path
    elif isinstance(o, list):
        for v in o:
            yield from string_fields(v, path + "[]")
    elif isinstance(o, dict):
        for k, v in o.items():
            if path.startswith("derived") or path.startswith("_export") or k in ("derived", "_export"):
                continue
            k = "retrieval_k" if k.startswith("retrieval_") else k
            yield from string_fields(v, (path + "." if path else "") + k)


def strip(d):
    """Remove prompts and passage text in place; return the removed strings (used only for the leak check)."""
    removed = list(d.pop("prompts", []))
    for r in d["all_results"]:
        for k, v in r.items():
            if not k.startswith("retrieval_"):
                continue
            ctx = v["ctx"]
            removed.append(ctx.get("text", ""))
            keep = {}
            if "id" in ctx:
                keep = {x: ctx[x] for x in ("id", "title", "score") if x in ctx}
            v["ctx"] = keep
    return removed


def export(name, evalname, task, nrows):
    src = os.path.join(RAW, name)
    if not os.path.exists(src):
        print(f"skip   {name}: raw file absent (run not finished or not copied)")
        return None
    d = json.load(open(src))
    n = len(d["preds"])
    if not (n == nrows == len(d["metric_results"]) == len(d["all_results"])):
        print(f"skip   {name}: {n} predictions for {nrows} expected rows (incomplete run)")
        return None
    ep = eval_file(evalname)
    gold = []
    with open(ep, encoding="utf-8", newline="\n") as f:  # newline="\n": rows contain other Unicode line separators
        for line in f:
            gold.append(json.loads(line))
            if len(gold) == n:
                break
    if task == "open":  # the raw file keeps the prompt; check that file order and evaluation-file order agree
        assert all(g["question"] in p for g, p in zip(gold, d["prompts"])), name
    derived = derive(d, gold, task)
    removed = strip(d)
    d["ids"] = [g.get("id") for g in gold]
    d["derived"] = derived
    d["_export"] = {"run": name, "task": task, "evaluation_file": evalname, "evaluation_file_sha256": sha256(ep),
                    "raw_output_sha256": sha256(src), "removed": ["prompts", "all_results[*].retrieval_*.ctx.text",
                                                                    "ctx.title where the passage has no id"]}
    dst = os.path.join(DEST, name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    text = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    # check 1 (structure): the only free-text fields left are answers the model generated and passage titles
    allowed = {"preds[]", "all_results[].no_retrieval", "all_results[].retrieval_k.pred", "all_results[].retrieval_k.ctx.id",
               "all_results[].retrieval_k.ctx.title", "all_results[].retrieval_k.ctx.score", "metric", "ids[]"}
    found = set(string_fields(d)) - allowed
    assert not found, (name, found)
    # check 2 (content): no removed passage or prompt of 40+ characters survives as a substring of the export.
    # Every prompt and every 25th passage is tested.
    long = [s for s in removed if len(s) >= 40]
    probe = long[:n] + long[n::25]
    leaks = sum(1 for s in probe if json.dumps(s, ensure_ascii=False)[1:-1] in text)
    for stale in (dst, dst + ".gz"):
        if os.path.exists(stale):
            os.remove(stale)
    if len(text) > GZIP_ABOVE:  # one file per run; large ones are gzip-compressed to stay well under hosting limits
        with open(dst + ".gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(text.encode("utf-8"))
    else:
        with open(dst, "w", encoding="utf-8") as f:
            f.write(text)
    dec = src + "_decisions.json"
    if os.path.exists(dec):
        rows = json.load(open(dec))
        assert all(set(x) == {"logp", "do_retrieve"} for x in rows), dec
        json.dump(rows, open(dst + "_decisions.json", "w"), separators=(",", ":"))
    print(f"export {name}: {n} questions, {sum(len(x) for x in derived['passage_match'])} passages, "
          f"{len(removed)} strings removed, {len(probe)} tested, {leaks} still present as a substring")
    return leaks


def shard_sizes():
    """Record the sizes of the five shard outputs behind each merged TriviaQA file, after checking on the raw
    outputs that the merged file is their concatenation row for row (answers, prompts, passage results)."""
    dst = os.path.join(DEST, "pod_run", "out", "shard_sizes.json")
    sizes = json.load(open(dst)) if os.path.exists(dst) else {}
    only = set(sys.argv[1:]) - {"shards"}
    for merged, pattern in SHARDS.items():
        if only and merged not in only:            # with run names on the command line: only their shards
            continue
        if not all(os.path.exists(os.path.join(RAW, pattern % k)) for k in range(5)) or not os.path.exists(os.path.join(RAW, merged)):
            print(f"skip   shards of {merged}: raw files absent")
            continue
        M = json.load(open(os.path.join(RAW, merged)))
        pos, sz = 0, []
        for k in range(5):
            S = json.load(open(os.path.join(RAW, pattern % k)))
            m = len(S["preds"])
            assert S["preds"] == M["preds"][pos:pos + m] and S["prompts"] == M["prompts"][pos:pos + m] \
                and S["all_results"] == M["all_results"][pos:pos + m], (merged, k)
            sz.append(m)
            pos += m
            del S
        assert pos == len(M["preds"]), merged
        sizes[os.path.basename(merged)] = sz
        print(f"shards {merged}: sizes {sz}, concatenation equals the merged file on {pos} rows")
        del M
    if sizes:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump(sizes, open(dst, "w"), indent=1, sort_keys=True)


DATA_KEEP = ("sample_id", "output", "docs", "intermediate")          # of each row of the long-form output file
DOC_KEEP = ("id", "title", "score")                                  # of each cited passage
LOG_KEEP = ("idx", "sample_id", "retrieval_triggered", "output", "cited_docs", "final_pred", "nodes", "best_selections",
            "splitted_sentences", "path_ctx_ids", "shard", "idx_in_shard")
NODE_DROP = ("prompt_after_response",)                               # the stored prompt field of the logging copy


def export_longform(name):
    """One long-form run: out/<name>.json, out/<name>.json_log.jsonl and the per-question metric files of eval/."""
    d_out, d_eval = LF_DIRS.get(name, (LF + "/out", LF + "/eval"))
    src = os.path.join(RAW, d_out, name + ".json")
    if not os.path.exists(src):
        print(f"skip   {d_out}/{name}.json: raw file absent")
        return None
    raw = json.load(open(src))
    removed, data = [], []
    for r in raw["data"]:
        removed += [r["question"], r.get("answer", "")] + [d.get(k, "") for d in r["docs"] for k in ("text", "summary", "extraction")]
        removed += [a.get("long_answer", "") for a in r.get("annotations", [])] + [q.get("question", "") for q in r.get("qa_pairs", [])]
        row = {k: r[k] for k in DATA_KEEP}
        row["docs"] = [{k: d[k] for k in DOC_KEEP if k in d} for d in r["docs"]]
        data.append(row)
    logs = []
    has_log = os.path.exists(src + "_log.jsonl")          # the unmodified released script writes no per-candidate log
    with open(src + "_log.jsonl" if has_log else os.devnull, encoding="utf-8") as f:
        for line in f:
            l = json.loads(line)
            assert set(l) - set(LOG_KEEP) == {"question"}, set(l) - set(LOG_KEEP)
            row = {k: l[k] for k in LOG_KEEP if k in l}
            row["nodes"] = [{k: v for k, v in n.items() if k not in NODE_DROP} for n in l["nodes"]]
            logs.append(row)
    assert not has_log or (len(data) == len(logs) and all(a["sample_id"] == b["sample_id"] for a, b in zip(data, logs))), name
    out = {"data": data, "args": raw.get("args", []),
           "_export": {"run": f"{d_out}/{name}.json", "raw_output_sha256": sha256(src), "raw_log_sha256": sha256(src + "_log.jsonl") if has_log else None,
                       "removed": ["data[*].question, qa_pairs, wikipages, annotations, answer", "data[*].docs[*].text, summary, extraction",
                                   "log: question, nodes[*].prompt_after_response"]}}
    os.makedirs(os.path.join(DEST, d_out), exist_ok=True)
    os.makedirs(os.path.join(DEST, d_eval), exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    logtext = "".join(json.dumps(l, ensure_ascii=False, separators=(",", ":")) + "\n" for l in logs)
    open(os.path.join(DEST, d_out, name + ".json"), "w", encoding="utf-8").write(text)
    if has_log:
        open(os.path.join(DEST, d_out, name + ".json_log.jsonl"), "w", encoding="utf-8").write(logtext)
    for ext in (".json.alce_items.json", ".json.alce_nli_items.json", ".json.score"):   # sample ids and numbers only
        e = os.path.join(RAW, d_eval, name + ext)
        if os.path.exists(e):
            v = json.load(open(e))
            assert ext.endswith(".score") or all(set(i) <= {"sample_id", "length", "str_em", "str_hit", "rougeLsum", "citation_rec", "citation_prec"} for i in v["items"]), e
            json.dump(v, open(os.path.join(DEST, d_eval, name + ext), "w"), separators=(",", ":"))
    # Leak check. (1) Outside the fields that hold generated text, no removed string of 40+ characters survives.
    # (2) Inside generated text a removed string can occur only if the model wrote it; those are counted and
    # reported, not treated as a failure (a short passage summary can equal a generated sentence word for word).
    # The removed `prompt_after_response` strings are themselves generated text (a sibling candidate's answer).
    GEN = ("output", "final_pred", "splitted_sentences", "pred", "processed_pred", "raw_text", "intermediate")

    def blank(o):
        if isinstance(o, dict):
            return {k: ("" if k in GEN else blank(v)) for k, v in o.items()}
        return [blank(v) for v in o] if isinstance(o, list) else o

    rest = json.dumps(blank(out), ensure_ascii=False) + json.dumps(blank(logs), ensure_ascii=False)
    probe = [x for x in removed if len(x) >= 40]
    leaks = sum(1 for x in probe if json.dumps(x, ensure_ascii=False)[1:-1] in rest)
    both = text + logtext
    echoed = sum(1 for x in probe if json.dumps(x, ensure_ascii=False)[1:-1] in both)
    print(f"export {d_out}/{name}: {len(data)} questions, {sum(len(l['nodes']) - 1 for l in logs)} candidates, "
          f"{len(removed)} strings removed, {len(probe)} tested, {leaks} still present outside generated text, "
          f"{echoed} equal to a span of generated text")
    return leaks


def main():
    only = set(sys.argv[1:])
    bad = 0
    for name, evalname, task, nrows in RUNS:
        if only and name not in only:
            continue
        bad += export(name, evalname, task, nrows) or 0
    for name in LONGFORM:
        if only and name not in only:
            continue
        bad += export_longform(name) or 0
    if not only or "shards" in only:
        shard_sizes()
    # no e-mail address anywhere in the exported tree (the raw PubHealth passages contain four)
    mail = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
    nmail = 0
    for root, _, files in sorted(os.walk(DEST)):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            t = gzip.open(p, "rt", encoding="utf-8").read() if fn.endswith(".gz") else open(p, encoding="utf-8").read()
            found = mail.findall(t)
            nmail += len(found)
            for key in ("prompts", "text", "prompt_after_response", "question", "long_answer", "short_answers", "summary", "extraction"):
                assert '"%s":' % key not in t, (p, key)             # no removed field survives as a key
            assert t.count('"golds":') == t.count('"golds":[]'), p   # the run script's own, never-filled field
    print(f"e-mail addresses in the exported tree: {nmail}")
    bad += nmail
    lines = []
    for root, _, files in sorted(os.walk(DEST)):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            lines.append(f"{sha256(p)}  {os.path.relpath(p, 'outputs').replace(os.sep, '/')}")
    open(os.path.join("outputs", "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
    print(f"wrote outputs/MANIFEST.sha256 ({len(lines)} files)")
    if bad:
        sys.exit(f"{bad} removed strings survive in the export; inspect before releasing")


if __name__ == "__main__":
    main()
