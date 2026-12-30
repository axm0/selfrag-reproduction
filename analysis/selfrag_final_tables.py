#!/usr/bin/env python
"""Independent re-derivation of every results table of the Self-RAG reproducibility paper.

Written from `run_short_form_logged.py` (the script as run: the official file plus
patches/run_short_form_logged.diff) and the official `metrics.match` / `utils.control_tokens` only. It shares no
code with `verify/verify_paper.py`, which recomputes every cell of the tables this script saves.

Run from the repository root:
    python -I analysis/selfrag_final_tables.py
Environment:
    RUN_OUTPUTS  folder holding pc_run/out, pc_run/out2 and pod_run/out (default: outputs/per_question, the
                 released copies without prompts and passage text; with the raw outputs the prompt checks, the
                 shard-by-shard comparison and the partial logged run are included as well)
    DATA_DIR     folder holding selfrag_eval_mirror/eval_data/*.jsonl (default: data); needed for the gold answers
    OUT_DIR      where to write (default: outputs/tables/final)

Outputs: CSV and JSON under OUT_DIR.

One method everywhere
---------------------
* Metric: the released one, exactly as `main()` applies it (strip one leading '#' or ':', map
  SUPPORTS/REFUTES, case-sensitive substring `match`).
* Intervals: 10,000 bootstrap resamples of questions, percentile 95%, seed 20261224. The generator is
  re-seeded for every dataset, so every table for a given set of questions uses the SAME resamples,
  and the interval of an accuracy and of a paired difference beside it come from the same draws.
* Tests: exact two-sided McNemar (binomial on discordant questions) for 0/1 outcomes; for the one
  fractional row (expected accuracy of a random passage) the sign-flip normal approximation
  z = sum(d) / sqrt(sum(d^2)).
* Detectable difference: 2.80 x bootstrap standard error of the paired difference
  (two-sided 5%, 80% power).
"""
import csv
import gzip
import json
import math
import os
import re
import string
import sys
import time
from collections import Counter

import numpy as np
from scipy import stats

ROOT = ""          # every path is relative to the working directory (the repository root)
RUNS = os.environ.get("RUN_OUTPUTS", "outputs/per_question").rstrip("/")
DATA_DIR = os.environ.get("DATA_DIR", "data").rstrip("/")
OUT = os.environ.get("OUT_DIR", os.path.join("outputs", "tables", "final"))
SEED = 20261224
B = 10000
TOLS = (0.0, 0.001, 0.01)
THRESHOLDS = (0.1, 0.2, 0.3, 0.5, 0.7)

# utils.control_tokens of the official repository, copied verbatim (MIT, Copyright (c) 2023 Akari Asai; the
# notice is in patches/LICENSE.self-rag)
CONTROL_TOKENS = ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]",
                  "[No Retrieval]", "[Retrieval]", "[Irrelevant]", "[Relevant]", "<paragraph>",
                  "</paragraph>", "[Utility:1]", "[Utility:2]", "[Utility:3]", "[Utility:4]",
                  "[Utility:5]"]

EV = DATA_DIR + "/selfrag_eval_mirror/eval_data/"
PC = EV   # the two closed-task files of the runs made on the PC: members of the same archive
EXTRA = RUNS + "/pod_run/extra_controls"   # the separate no-retrieval runs added last
ROWS_WGS = "#rows4000-"                    # suffix of a run path: use rows 4000 to the end of that output file
DATASETS = {
    "popqa": dict(label="PopQA", gold=EV + "popqa_longtail_w_gs.jsonl", closed=False, runs={
        "7B": RUNS + "/pc_run/out2/popqa_adaptive.json",
        "7B-noret": RUNS + "/pc_run/out2/popqa_noret.json",
        "13B": RUNS + "/pod_run/out/popqa_13b.json",
        "13B-noret": EXTRA + "/run2_popqa_13b_noret/popqa_13b_noret.json"}),
    # The no-retrieval runs of TriviaQA were made on the 11,313-question file only. A no-retrieval run reads no
    # passage, and the 7,313 questions of the _w_gs file are rows 4000 to 11312 of that file (same identifiers and
    # reference answers, asserted in load_run), so for the _w_gs file those rows of the same run are used.
    "tqa_wgs": dict(label="TriviaQA (7,313)", gold=EV + "triviaqa_test_w_gs.jsonl", closed=False, runs={
        "7B": RUNS + "/pod_run/out/triviaqa_adaptive.json",
        "7B-noret": EXTRA + "/run1_tqa_7b_noret/triviaqa_full_7b_noret.json" + ROWS_WGS,
        "13B": RUNS + "/pod_run/out/triviaqa_13b.json",
        "13B-noret": EXTRA + "/run3_tqa_13b_noret/triviaqa_full_13b_noret.json" + ROWS_WGS}),
    "tqa_full": dict(label="TriviaQA (11,313)", gold=EV + "triviaqa_test.jsonl", closed=False, runs={
        "7B": RUNS + "/pod_run/out/triviaqa_full_adaptive.json",
        "7B-noret": EXTRA + "/run1_tqa_7b_noret/triviaqa_full_7b_noret.json",
        "13B": RUNS + "/pod_run/out/triviaqa_full_13b.json",
        "13B-noret": EXTRA + "/run3_tqa_13b_noret/triviaqa_full_13b_noret.json"}),
    "pubhealth": dict(label="PubHealth", gold=PC + "health_claims_processed.jsonl", closed=True, runs={
        "7B": RUNS + "/pc_run/out2/pubhealth.json",
        "7B-noret": RUNS + "/pod_run/out/pubhealth_noret.json",
        "13B": RUNS + "/pod_run/out/pubhealth_13b.json",
        "13B-noret": RUNS + "/pod_run/replication13b/noret/out/pubhealth_13b_noret.json"}),
    "arc": dict(label="ARC-Challenge", gold=PC + "arc_challenge_processed.jsonl", closed=True, runs={
        "7B": RUNS + "/pc_run/out2/arc_c.json",
        "7B-noret": RUNS + "/pod_run/out/arc_c_noret.json",
        "13B": RUNS + "/pod_run/out/arc_c_13b.json",
        "13B-noret": EXTRA + "/run4_arc_13b_noret/arc_13b_noret.json"}),
}
# published values (Self-RAG paper, Table 2)
PUBLISHED = {("popqa", "7B"): 54.9, ("tqa_wgs", "7B"): 66.4, ("tqa_full", "7B"): 66.4,
             ("pubhealth", "7B"): 72.4, ("arc", "7B"): 67.3,
             ("popqa", "13B"): 55.8, ("pubhealth", "13B"): 74.5, ("arc", "13B"): 73.1,
             ("tqa_wgs", "13B"): 69.3, ("tqa_full", "13B"): 69.3}
# The saved tables that the paper uses and that verify/verify_paper.py recomputes cell by cell. The script computes
# more (contrasts, defect_contrasts, reconstruction, closed_structure, signal_stats, results.json, further metric
# variants in defects.csv, and the noise test for the closed-set runs); set ALL_TABLES=1 to write those too.
KEEP_TABLES = ("reproduction", "defects", "ablation", "ablation_strict", "multiplicity", "signal_flatness", "near_ties",
               "noise", "rule_share", "rule_curve", "rule_accuracy", "model_size", "retrieval_effect", "by_index",
               "determinism")
KEEP_VARIANTS = ("Released metric", "Empty gold strings removed", "One- and two-character aliases removed",
                 "Normalised word-boundary match", "Digit answer keys mapped to letters")
ALL_TABLES = os.environ.get("ALL_TABLES") == "1"
DIGIT2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


# ----------------------------------------------------------------------------- released code
def postprocess(answer):
    """postprocess_answer_option_conditioned of the released script."""
    for tok in CONTROL_TOKENS:
        answer = answer.replace(tok, "")
    answer = answer.replace("</s>", "").replace("\n", "").replace("<|endoftext|>", "")
    return answer


def strip_lead(pred):
    """main(): `if type(pred) is str and pred[0] == "#" or pred[0] == ":": pred = pred[1:]`."""
    if pred and pred[0] in "#:":
        return pred[1:]
    return pred


def match(pred, golds):
    """metrics.match."""
    for g in golds:
        if g in pred:
            return 1
    return 0


def released_metric(pred, golds):
    """The scoring path of main() for --metric match, applied to an answer BEFORE strip_lead."""
    pred = strip_lead(pred)
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    return match(pred, golds)


# ----------------------------------------------------------------------------- stricter metrics
_PUNCT = set(string.punctuation)


def _norm(s, articles=True):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    if articles:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def wordboundary_match(pred, golds):
    """Normalised word-boundary match: SQuAD normalisation (lower-case, punctuation removed, articles
    removed, white space collapsed) of prediction and alias; the alias must occur as a contiguous run of
    whole words. An alias that normalises to nothing never matches, except that an alias consisting only
    of an article (the ARC key "A") is compared without article removal on both sides."""
    pred = strip_lead(pred)
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    p1 = " " + _norm(pred) + " "
    p0 = None
    for g in golds:
        n = _norm(g)
        if n:
            if " " + n + " " in p1:
                return 1
        else:
            n0 = _norm(g, articles=False)
            if n0:
                if p0 is None:
                    p0 = " " + _norm(pred, articles=False) + " "
                if " " + n0 + " " in p0:
                    return 1
    return 0


def exact_match(pred, golds):
    """Normalised exact match without article removal (for the closed tasks)."""
    pred = strip_lead(pred)
    if "SUPPORTS" in pred:
        pred = "true"
    elif "REFUTES" in pred:
        pred = "false"
    p = _norm(pred, articles=False)
    return int(any(p == _norm(g, articles=False) and p != "" for g in golds))


# ----------------------------------------------------------------------------- loading
def read_jsonl(path):
    """Rows of a .jsonl file. An evaluation file that is not in the extracted folder is read from eval_data.zip beside
    that folder (the archive holds all of them), so a partly extracted archive works too."""
    p = os.path.join(ROOT, path)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
    elif path.startswith(EV):
        import zipfile
        z = os.path.join(ROOT, DATA_DIR, "selfrag_eval_mirror", "eval_data.zip")
        if not os.path.exists(z):
            raise FileNotFoundError("evaluation file %s not found, and no archive at %s. Download eval_data.zip as docs/reproducing.md "
                                    "describes and set DATA_DIR to the folder that holds selfrag_eval_mirror/." % (p, z))
        with zipfile.ZipFile(z) as zf:
            text = zf.read("eval_data/" + path[len(EV):]).decode("utf-8")
    else:
        raise FileNotFoundError(p)
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def load_gold(ds):
    rows = read_jsonl(DATASETS[ds]["gold"])
    golds, questions, raw = [], [], []
    for r in rows:
        if ds == "arc":
            golds.append([r["answerKey"]])           # preprocess_input_data: item["answers"] = [answerKey]
        else:
            a = r["answers"] if "answers" in r else ([r["answer"]] if isinstance(r["answer"], str) else r["answer"])
            golds.append(list(a))
        questions.append(r["question"])
        raw.append({k: v for k, v in r.items() if k != "ctxs"})
    return golds, questions, raw


def _exists(path):
    p = os.path.join(ROOT, path.split("#")[0])
    return os.path.exists(p) or os.path.exists(p + ".gz")


def _open(path):
    """Open a run output. The released copies of the largest runs are gzip-compressed (<name>.gz)."""
    p = os.path.join(ROOT, path)
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        return gzip.open(p + ".gz", "rt", encoding="utf-8")
    return open(p)


def _same_prompts(A, Bq, n):
    if "prompts" not in A or "prompts" not in Bq:   # released copies: prompts removed, so not checked
        return None
    return sum(1 for i in range(n) if A["prompts"][i] == Bq["prompts"][i])


def load_run(path):
    with _open(path.split("#")[0]) as fh:
        d = json.load(fh)
    if path.endswith(ROWS_WGS):               # the TriviaQA no-retrieval run on the questions of the _w_gs file
        small = [r["id"] for r in read_jsonl(DATASETS["tqa_wgs"]["gold"])]
        big = [r["id"] for r in read_jsonl(DATASETS["tqa_full"]["gold"])]
        assert big[4000:] == small and len(d["preds"]) == len(big), path
        for k in ("preds", "all_results", "metric_results", "prompts"):
            if k in d:
                d[k] = d[k][4000:]
        d["metric_mean"] = float(np.mean(d["metric_results"]))
    n = len(d["preds"])
    assert len(d["all_results"]) == n and len(d["metric_results"]) == n and len(d.get("prompts", d["preds"])) == n
    run = dict(path=path, n=n, preds=d["preds"], saved_metric=np.array(d["metric_results"], dtype=float),
               prompts=d.get("prompts"), metric_mean=float(d["metric_mean"]))
    P, nor, cols = [], [], {k: [] for k in ("score", "rel", "sup", "use", "seq", "has_sup", "has_use")}
    logged = True
    for r in d["all_results"]:
        nor.append(r.get("no_retrieval"))
        keys = [k for k in r if k != "no_retrieval"]
        assert keys == ["retrieval_%d" % j for j in range(len(keys))], keys[:3]
        P.append([r[k]["pred"] for k in keys])
        for c in cols:
            if c == "score":
                cols[c].append([float(r[k]["score"]) for k in keys])
            elif keys and c in r[keys[0]]:
                cols[c].append([float(r[k][c]) for k in keys])
            else:
                logged = logged and not keys
                cols[c].append([float("nan")] * len(keys))
    K = max((len(p) for p in P), default=0)
    run["P"], run["noret_text"], run["K"] = P, nor, K
    run["npass"] = np.array([len(p) for p in P])
    run["logged"] = logged and K > 0
    for c, v in cols.items():
        a = np.full((n, max(K, 1)), np.nan)
        for i, row in enumerate(v):
            a[i, :len(row)] = row
        run[c] = a
    dpath = os.path.join(ROOT, path + "_decisions.json")
    run["dec"] = None
    if os.path.exists(dpath):
        with open(dpath) as fh:
            dec = json.load(fh)
        if len(dec) == n:
            run["dec"] = dict(
                R=np.array([x["logp"]["[Retrieval]"] for x in dec]),
                NR=np.array([x["logp"]["[No Retrieval]"] for x in dec]),
                CU=np.array([x["logp"].get("[Continue to Use Evidence]", np.nan) for x in dec]),
                did=np.array([bool(x["do_retrieve"]) for x in dec]))
    del d
    return run


# ----------------------------------------------------------------------------- statistics
_COUNT_CACHE = {}


def boot_counts(n):
    """B x n matrix of resample counts; same seed for every call, so identical for identical n."""
    if n not in _COUNT_CACHE:
        rng = np.random.default_rng(SEED)
        out = np.empty((B, n), dtype=np.int8)
        step = 250
        for s in range(0, B, step):
            idx = rng.integers(0, n, size=(step, n))
            idx += (np.arange(step) * n)[:, None]
            out[s:s + step] = np.bincount(idx.ravel(), minlength=step * n).reshape(step, n)
        _COUNT_CACHE.clear()          # keep one matrix in memory at a time
        _COUNT_CACHE[n] = out
    return _COUNT_CACHE[n]


def boot_means(X):
    """X: n x R matrix. Returns B x R matrix of resampled means (in percent)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n = X.shape[0]
    C = boot_counts(n)
    out = np.empty((B, X.shape[1]))
    step = 500
    for s in range(0, B, step):
        out[s:s + step] = C[s:s + step].astype(np.float64) @ X
    return 100.0 * out / n


def ci(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def paired_test(d):
    """Two-sided p for a vector of paired differences."""
    d = np.asarray(d, dtype=float)
    if np.all(np.isin(d, (-1.0, 0.0, 1.0))):
        up, down = int((d > 0).sum()), int((d < 0).sum())
        p = 1.0 if up + down == 0 else float(stats.binomtest(up, up + down, 0.5).pvalue)
        return p, "McNemar exact", up, down
    ss = float((d ** 2).sum())
    if ss == 0:
        return 1.0, "sign-flip z", 0, 0
    z = float(d.sum()) / math.sqrt(ss)
    return float(2 * stats.norm.sf(abs(z))), "sign-flip z", int((d > 0).sum()), int((d < 0).sum())


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarise(cols, base=None):
    """cols: ordered dict name -> per-question vector. Returns rows with accuracy, CI, and (if base)
    the paired difference from cols[base] with CI, test and detectable difference."""
    names = list(cols)
    X = np.column_stack([np.asarray(cols[k], dtype=float) for k in names])
    Bm = boot_means(X)
    rows = []
    for j, k in enumerate(names):
        lo, hi = ci(Bm[:, j])
        row = dict(rule=k, n=int(X.shape[0]), acc=100.0 * X[:, j].mean(), lo=lo, hi=hi,
                   acc_se=float(Bm[:, j].std(ddof=1)))
        if base is not None:
            jb = names.index(base)
            d = X[:, j] - X[:, jb]
            bd = Bm[:, j] - Bm[:, jb]
            dlo, dhi = ci(bd)
            p, test, up, down = paired_test(d)
            row.update(diff=100.0 * d.mean(), dlo=dlo, dhi=dhi, se=float(bd.std(ddof=1)),
                       mdd=2.80 * float(bd.std(ddof=1)), p=p, test=test, gained=up, lost=down)
        rows.append(row)
    return rows


def contrast(a, b):
    """Paired a - b (per-question vectors), in points."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    Bm = boot_means(np.column_stack([a, b]))
    bd = Bm[:, 0] - Bm[:, 1]
    lo, hi = ci(bd)
    p, test, up, down = paired_test(a - b)
    alo, ahi = ci(Bm[:, 0])
    blo, bhi = ci(Bm[:, 1])
    return dict(n=len(a), a=100 * a.mean(), a_lo=alo, a_hi=ahi, b=100 * b.mean(), b_lo=blo, b_hi=bhi,
                diff=100 * (a - b).mean(), dlo=lo, dhi=hi, se=float(bd.std(ddof=1)),
                mdd=2.80 * float(bd.std(ddof=1)), p=p, test=test, gained=up, lost=down)


# ----------------------------------------------------------------------------- selection rules
class Scorer:
    """Correctness of passage answers and selection rules for one with-retrieval run."""

    def __init__(self, run, golds, closed, metric=released_metric):
        self.run, self.golds, self.closed, self.metric = run, golds, closed, metric
        self.n, self.K = run["n"], run["K"]
        self.valid = ~np.isnan(run["score"])
        # the answer string a passage contributes: post-processed on closed tasks, raw on open ones
        self.ans = [[postprocess(p) if closed else p for p in row] for row in run["P"]]
        self._cache = [dict() for _ in range(self.n)]
        C = np.full((self.n, self.K), np.nan)
        for i, row in enumerate(self.ans):
            for k, a in enumerate(row):
                C[i, k] = self.correct(i, a)
        self.C = C

    def correct(self, i, a):
        c = self._cache[i]
        if a not in c:
            c[a] = self.metric(a, self.golds[i])
        return c[a]

    # -- single-passage selection (the open-task rule; also "argmax" variants on closed tasks)
    def pick_passage(self, s, tol=0.0, mode="first"):
        s = np.where(self.valid, s, -np.inf)
        m = s.max(axis=1, keepdims=True)
        T = (s >= m - tol) & self.valid
        if mode == "first":
            idx = T.argmax(axis=1)
            return self.C[np.arange(self.n), idx], idx
        if mode == "last":
            idx = self.K - 1 - T[:, ::-1].argmax(axis=1)
            return self.C[np.arange(self.n), idx], idx
        Cz = np.where(T, self.C, 0.0)
        return Cz.sum(axis=1) / T.sum(axis=1), None

    # -- summed vote over distinct answers (the closed-task rule)
    def pick_vote(self, s, tol=0.0, mode="first"):
        out = np.empty(self.n)
        chosen = []
        for i in range(self.n):
            tot = {}
            for k, a in enumerate(self.ans[i]):
                tot.setdefault(a, 0)
                tot[a] += float(s[i, k])
            keys = list(tot)
            best = max(tot.values())
            tied = [a for a in keys if tot[a] >= best - tol]
            if mode == "first":
                a = tied[0]
                out[i] = self.correct(i, a)
            elif mode == "last":
                a = tied[-1]
                out[i] = self.correct(i, a)
            else:
                a = None
                out[i] = float(np.mean([self.correct(i, x) for x in tied]))
            chosen.append(a)
        return out, chosen

    def pick(self, s, tol=0.0, mode="first"):
        return self.pick_vote(s, tol, mode) if self.closed else self.pick_passage(s, tol, mode)

    def released_answer(self):
        """The answer text the released rule returns (before main()'s strip of '#'/':')."""
        s = self.run["score"]
        if self.closed:
            _, chosen = self.pick_vote(s)
            return chosen
        _, idx = self.pick_passage(s)
        return [self.ans[i][idx[i]] for i in range(self.n)]


def signal_scores(run):
    """Per-passage scores of every rule, built from the logged signals. E = exp(sequence score) is
    the form in which the sequence score enters the released formula."""
    rel, sup, use, seq = run["rel"], run["sup"], run["use"], run["seq"]
    E = np.exp(seq)
    return {
        "Released rule": run["score"],
        "Relevance only": rel,
        "Support only": sup,
        "Utility only": use,
        "Sequence score only": E,
        "Drop relevance": E + sup + use,
        "Drop support": E + rel + use,
        "Drop utility": E + rel + sup,
        "Critique signals only (drop sequence score)": rel + sup + use,
        "Utility weight 0.5": ((E + rel) + sup) + 0.5 * use,
    }, ((E + 1.0 * rel) + 1.0 * sup) + 1.0 * use


def pre_retrieval_vector(run, golds, metric=released_metric, post=True):
    """Correctness of the pre-retrieval answer (generated from the bare prompt before the decision),
    post-processed as the no-retrieval code path would."""
    return np.array([metric(postprocess(t) if post else t, g) for t, g in zip(run["noret_text"], golds)], float)


def ablation_columns(run, sc, golds):
    cols = {}
    scores, recomputed = signal_scores(run)
    sc.empty_selected = {}
    for name, s in scores.items():
        cols[name], sel = sc.pick(s)
        if sc.closed:
            sc.empty_selected[name] = sum(1 for a in sel if a.strip() == "")
        else:
            sc.empty_selected[name] = sum(1 for i in range(sc.n) if sc.ans[i][sel[i]].strip() == "")
    cols["First passage"] = sc.C[:, 0].copy()
    cols["Random passage (expected)"] = np.nansum(sc.C, axis=1) / sc.valid.sum(axis=1)
    cols["Oracle passage"] = np.nanmax(sc.C, axis=1)
    cols["Pre-retrieval answer"] = pre_retrieval_vector(run, golds, sc.metric)
    if sc.closed:
        cols["Plain plurality vote"], _ = sc.pick_vote(np.ones_like(run["score"]))
        cols["Released score, single best passage"], _ = sc.pick_passage(run["score"])
    return cols, recomputed


# ----------------------------------------------------------------------------- output helpers
def write_csv(name, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    path = os.path.join(OUT, name)
    if "OUT_DIR" not in os.environ and os.path.exists(path):
        with open(path, newline="") as fh:
            saved = sum(1 for _ in csv.DictReader(fh))
        if len(rows) < saved:                    # a run or a log is missing: do not replace the complete table
            sys.exit("%s would have %d rows and the saved table has %d: an input file is missing. Nothing was written "
                     "for it. Set OUT_DIR to write somewhere else." % (name, len(rows), saved))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()})


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- main analysis
def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    R = dict(meta=dict(seed=SEED, resamples=B, interval="percentile 95%",
                       tests="exact McNemar; sign-flip z for the random-passage row",
                       detectable="2.80 x bootstrap SE of the paired difference"))
    T = {k: [] for k in ("reproduction", "reconstruction", "ablation", "ablation_strict", "near_ties",
                         "signal_flatness", "closed_structure", "by_index", "contrasts", "retrieval_effect",
                         "model_size", "rule_share", "rule_accuracy", "defects", "multiplicity", "noise", "signal_stats", "rule_curve", "defect_contrasts")}
    vec = {}          # (dataset, model) -> released correctness vector, kept for cross-file comparisons
    keep = {}         # small per-run objects needed later

    for ds, cfg in DATASETS.items():
        golds, questions, raw = load_gold(ds)
        closed = cfg["closed"]
        log("== %s: %d questions (%.0fs)" % (ds, len(golds), time.time() - t0))
        for model, path in cfg["runs"].items():
            if not _exists(path):                 # a run that is not among the files (the script names every run of the paper)
                log("  %s %s: %s not found, skipped" % (ds, model, path))
                continue
            run = load_run(path)
            n = run["n"]
            assert n == len(golds), (path, n, len(golds))
            misaligned = (None if run["prompts"] is None else
                          sum(1 for q, p in zip(questions, run["prompts"]) if q not in p))
            final = np.array([released_metric(p, g) for p, g in zip(run["preds"], golds)], float)
            vec[(ds, model)] = final
            s = summarise({"final": final})[0]
            nretr = int((run["npass"] > 0).sum())
            T["reproduction"].append(dict(
                dataset=ds, model=model, file=path, n=n, acc=s["acc"], lo=s["lo"], hi=s["hi"],
                published=PUBLISHED.get((ds, model), ""), saved_metric_mean=100 * run["metric_mean"],
                rescored_equals_saved=int((final == run["saved_metric"]).sum()),
                prompts_not_containing_question=misaligned, questions_with_retrieval=nretr,
                passages_per_question=int(run["K"]),
                published_inside_interval=("" if (ds, model) not in PUBLISHED else
                                           bool(s["lo"] <= PUBLISHED[(ds, model)] <= s["hi"]))))
            log("  %-9s n=%d acc=%.2f [%.2f, %.2f] saved=%.2f rescored==saved on %d; misaligned prompts %s"
                % (model, n, s["acc"], s["lo"], s["hi"], 100 * run["metric_mean"],
                   int((final == run["saved_metric"]).sum()), misaligned))
            defects_for_file(T, ds, model, path, run["preds"], golds, final)
            keep[(ds, model)] = dict(preds=run["preds"], noret_text=run["noret_text"], dec=run["dec"],
                                     path=path)

            if run["K"] == 0:      # a --mode no_retrieval run: nothing more to do here
                continue
            assert run["logged"], path
            assert int(run["npass"].min()) == run["K"], "variable passage count in " + path
            sc = Scorer(run, golds, closed)

            # ---- reconstruction of the run's own answer, metric and score
            ans = sc.released_answer()
            same_text = sum(1 for a, p in zip(ans, run["preds"]) if strip_lead(a) == p)
            cols, recomputed = ablation_columns(run, sc, golds)
            # the other aggregation mode, as a check that the task flag is the one assumed
            if closed:
                idx = sc.pick_passage(run["score"])[1]
                alt = [sc.ans[i][idx[i]] for i in range(n)]
            else:
                alt = sc.pick_vote(run["score"])[1]
            alt_same = sum(1 for a, p in zip(alt, run["preds"]) if strip_lead(a) == p)
            formula = {}
            E = np.exp(run["seq"])
            for nm, v in {"rel+sup+1.0*use+exp(seq)": recomputed,
                          "rel+sup+0.5*use+exp(seq)": ((E + run["rel"]) + run["sup"]) + 0.5 * run["use"],
                          "rel+sup+1.0*use": run["rel"] + run["sup"] + run["use"],
                          "rel+sup+0.5*use": run["rel"] + run["sup"] + 0.5 * run["use"]}.items():
                formula[nm] = float(np.nanmax(np.abs(v - run["score"])))
            rec_sel = sc.pick(recomputed)[0]
            T["reconstruction"].append(dict(
                dataset=ds, model=model, file=path, n=n, aggregation="summed vote" if closed else "best passage",
                answer_text_identical=same_text, metric_identical=int((cols["Released rule"] == run["saved_metric"]).sum()),
                other_aggregation_answer_identical=alt_same,
                max_abs_score_error_full_formula=formula["rel+sup+1.0*use+exp(seq)"],
                max_abs_score_error_w_use_0_5=formula["rel+sup+0.5*use+exp(seq)"],
                max_abs_score_error_no_seq=formula["rel+sup+1.0*use"],
                max_abs_score_error_no_seq_w_use_0_5=formula["rel+sup+0.5*use"],
                recomputed_formula_same_correctness=int((rec_sel == cols["Released rule"]).sum()),
                passages=int(sc.valid.sum()),
                support_token_share=100 * float(np.nanmean(np.where(sc.valid, run["has_sup"], np.nan))),
                utility_token_share=100 * float(np.nanmean(np.where(sc.valid, run["has_use"], np.nan))),
                leading_hash_or_colon_in_passage_answers=sum(1 for r_ in sc.ans for a in r_ if a[:1] in ("#", ":")),
                supports_refutes_in_passage_answers=sum(1 for r_ in sc.ans for a in r_ if "SUPPORTS" in a or "REFUTES" in a),
                empty_passage_answers=sum(1 for r_ in sc.ans for a in r_ if a == ""),
                passage_answers_changed_by_postprocess=sum(1 for r_ in run["P"] for a in r_ if postprocess(a) != a),
                passage_scores_changed_by_postprocess=sum(
                    1 for i, r_ in enumerate(run["P"]) for a in r_
                    if released_metric(postprocess(a), golds[i]) != released_metric(a, golds[i])),
                pre_retrieval_scores_changed_by_postprocess=int(
                    (pre_retrieval_vector(run, golds, post=True) != pre_retrieval_vector(run, golds, post=False)).sum()),
            ))
            for sig in ("rel", "sup", "use", "seq"):
                v = run[sig][sc.valid]
                T["signal_stats"].append(dict(dataset=ds, model=model, signal=sig, mean=float(v.mean()),
                                              sd=float(v.std()), min=float(v.min()), max=float(v.max())))
            log("    reconstruction: answer text %d/%d, metric %d/%d, other aggregation %d; score err %.1e"
                % (same_text, n, int((cols["Released rule"] == run["saved_metric"]).sum()), n, alt_same,
                   formula["rel+sup+1.0*use+exp(seq)"]))
            assert same_text == n and np.array_equal(cols["Released rule"], final)

            # ---- ablation table
            rows = summarise(cols, base="Released rule")
            fam = [r for r in rows if r["rule"] != "Released rule"]
            adj = holm([r["p"] for r in fam])
            for r, a in zip(fam, adj):
                r["holm_p"] = float(a)
                r["survives_holm"] = bool(a < 0.05)
            for r in rows:
                r.update(dataset=ds, model=model, file=path, selects_empty_answer=sc.empty_selected.get(r["rule"], ""))
                T["ablation"].append(r)
            T["multiplicity"].append(dict(
                dataset=ds, model=model, family="ablation table (each rule against the released rule)",
                comparisons=len(fam), nominal_p_below_0_05=sum(1 for r in fam if r["p"] < 0.05),
                intervals_excluding_zero=sum(1 for r in fam if r["dlo"] > 0 or r["dhi"] < 0),
                survive_holm=sum(1 for r in fam if r["survives_holm"]),
                surviving="; ".join("%s (%+.1f)" % (r["rule"], r["diff"]) for r in fam if r["survives_holm"]),
                nominal_only="; ".join("%s (%+.1f, p=%.3g)" % (r["rule"], r["diff"], r["p"])
                                       for r in fam if r["p"] < 0.05 and not r["survives_holm"])))
            keep[(ds, model)].update(cols=cols, fam=fam)

            # ---- the same table under the stricter metric (robustness)
            strict_golds = [[DIGIT2LETTER.get(g, g) for g in gl] if ds == "arc" else gl for gl in golds]
            sc2 = Scorer(run, strict_golds, closed, metric=wordboundary_match)
            cols2, _ = ablation_columns(run, sc2, strict_golds)
            for r in summarise(cols2, base="Released rule"):
                r.update(dataset=ds, model=model, metric="normalised word-boundary" + (", digit keys mapped" if ds == "arc" else ""))
                T["ablation_strict"].append(r)

            # ---- near-ties in the single signals
            scores, _ = signal_scores(run)
            for sig in ("Relevance only", "Support only", "Utility only", "Sequence score only", "Released rule",
                        "Critique signals only (drop sequence score)"):
                s_ = scores[sig]
                srt = np.sort(np.where(sc.valid, s_, -np.inf), axis=1)
                gap = srt[:, -1] - srt[:, -2]
                T["signal_flatness"].append(dict(
                    dataset=ds, model=model, signal=sig, n=n,
                    mean_within_question_sd=float(np.nanstd(s_, axis=1).mean()),
                    top2_exact_tie=int((gap == 0).sum()),
                    top2_within_0_001=int((gap < 0.001).sum()), top2_within_0_01=int((gap < 0.01).sum()),
                    share_within_0_001=100 * float((gap < 0.001).mean()),
                    share_within_0_01=100 * float((gap < 0.01).mean())))
                modes = [("summed vote", sc.pick_vote), ("single best passage", sc.pick_passage)] if closed \
                    else [("single best passage", sc.pick_passage)]
                for mname, fn in modes:
                    for tol in TOLS:
                        c3 = {m: fn(s_, tol, m)[0] for m in ("first", "random", "last")}
                        rr = summarise(c3)
                        T["near_ties"].append(dict(
                            dataset=ds, model=model, signal=sig, aggregation=mname, tolerance=tol,
                            earlier=rr[0]["acc"], earlier_lo=rr[0]["lo"], earlier_hi=rr[0]["hi"],
                            random=rr[1]["acc"], random_lo=rr[1]["lo"], random_hi=rr[1]["hi"],
                            later=rr[2]["acc"], later_lo=rr[2]["lo"], later_hi=rr[2]["hi"],
                            spread=rr[0]["acc"] - rr[2]["acc"],
                            questions_where_tie_rule_changes_correctness=int((c3["first"] != c3["last"]).sum())))
            # how the sequence score is used for selection: exp(seq) against seq
            keep[(ds, model)]["seq_argmax_differs"] = int(
                (np.where(sc.valid, np.exp(run["seq"]), -np.inf).argmax(1)
                 != np.where(sc.valid, run["seq"], -np.inf).argmax(1)).sum())

            # ---- structure of the answers across passages
            distinct = np.array([len(set(a)) for a in sc.ans])
            cmix = (np.nanmax(sc.C, 1) != np.nanmin(sc.C, 1))
            plur = sc.pick_vote(np.ones_like(run["score"]))
            rel_vote = sc.pick_vote(run["score"])
            st = dict(dataset=ds, model=model, n=n, passages=int(run["K"]),
                      one_answer_across_passages=int((distinct == 1).sum()),
                      share_one_answer=100 * float((distinct == 1).mean()),
                      correctness_differs_across_passages=int(cmix.sum()),
                      share_correctness_differs=100 * float(cmix.mean()))
            if closed:
                st["released_answer_equals_plurality"] = sum(1 for a, b in zip(rel_vote[1], plur[1]) if a == b)
                among = tied_top = 0
                for i in range(n):
                    cnt = Counter(sc.ans[i])
                    top = max(cnt.values())
                    tops = [a for a, c in cnt.items() if c == top]
                    tied_top += int(len(tops) > 1)
                    among += int(rel_vote[1][i] in tops)
                st["released_answer_is_a_most_frequent_answer"] = among
                st["questions_with_tied_most_frequent_answers"] = tied_top
                ones = np.ones_like(run["score"])
                c3 = {m: sc.pick_vote(ones, 0.0, m)[0] for m in ("first", "random", "last")}
                rr = summarise(c3)
                T["near_ties"].append(dict(
                    dataset=ds, model=model, signal="Plain plurality vote", aggregation="summed vote", tolerance=0.0,
                    earlier=rr[0]["acc"], earlier_lo=rr[0]["lo"], earlier_hi=rr[0]["hi"],
                    random=rr[1]["acc"], random_lo=rr[1]["lo"], random_hi=rr[1]["hi"],
                    later=rr[2]["acc"], later_lo=rr[2]["lo"], later_hi=rr[2]["hi"],
                    spread=rr[0]["acc"] - rr[2]["acc"],
                    questions_where_tie_rule_changes_correctness=int((c3["first"] != c3["last"]).sum())))
                for sig in ("Relevance only", "Support only", "Utility only", "Sequence score only"):
                    v = sc.pick_vote(scores[sig])[1]
                    st["differs_from_plurality: " + sig] = sum(1 for a, b in zip(v, plur[1]) if a != b)
                st["final_answer_counts"] = json.dumps(Counter(run["preds"]).most_common(6))
                st["non_option_final_answers"] = sum(
                    1 for p in run["preds"] if _norm(p, False) not in ("a", "b", "c", "d", "e", "true", "false"))
                # within-question relation between released score and correctness, where the choice matters
                cs = []
                for i in np.where(cmix)[0]:
                    x, y = run["score"][i, :len(sc.ans[i])], sc.C[i, :len(sc.ans[i])]
                    if np.std(x) > 0 and np.std(y) > 0:
                        cs.append(np.corrcoef(x, y)[0, 1])
                st["mean_within_question_corr_score_correct"] = float(np.mean(cs)) if cs else float("nan")
            T["closed_structure"].append(st)
            T["by_index"].append(dict(dataset=ds, model=model,
                                      **{"passage_%d" % k: 100 * float(np.nanmean(sc.C[:, k])) for k in range(run["K"])}))

            # ---- secondary contrasts (not against the released rule)
            pairs = [("Released rule", "First passage"),
                     ("Critique signals only (drop sequence score)", "First passage"),
                     ("Sequence score only", "First passage"),
                     ("Relevance only", "First passage"),
                     ("Utility only", "First passage"),
                     ("Utility only", "Random passage (expected)"),
                     ("Relevance only", "Critique signals only (drop sequence score)"),
                     ("Released rule", "Random passage (expected)"),
                     ("Oracle passage", "First passage")]
            if closed:
                pairs += [("First passage", "Released score, single best passage"),
                          ("Random passage (expected)", "Released score, single best passage"),
                          ("Released rule", "Plain plurality vote")]
            for a, b in pairs:
                c = contrast(cols[a], cols[b])
                c.update(dataset=ds, model=model, a_rule=a, b_rule=b)
                T["contrasts"].append(c)

            # ---- sensitivity to cross-hardware-sized noise in the logged signals (the paper uses the open-domain runs)
            if ALL_TABLES or not closed:
                noise_test(T, ds, model, run, sc, cols)

            # ---- adaptive-retrieval rule
            if run["dec"] is not None:
                retrieval_rule(T, R, ds, model, run, cols, keep, golds)
            del run, sc, sc2
        del golds

    # ---------------------------------------------------------------- cross-file comparisons
    for ds in ("popqa", "pubhealth", "arc"):
        golds, _, _ = load_gold(ds)
        k7, kn, k13 = keep[(ds, "7B")], keep[(ds, "7B-noret")], keep[(ds, "13B")]
        ret, nor = vec[(ds, "7B")], vec[(ds, "7B-noret")]
        c = contrast(ret, nor)
        pre = k7["cols"]["Pre-retrieval answer"]
        c2 = contrast(pre, nor)
        same_final = sum(1 for a, b in zip(k7["preds"], kn["preds"]) if a == b)
        pre_txt = [strip_lead(postprocess(t)) for t in k7["noret_text"]]
        same_pre = sum(1 for a, b in zip(pre_txt, kn["preds"]) if a == b)
        same_pre_raw = sum(1 for a, b in zip(k7["noret_text"], kn["preds"]) if a == b)
        bare_same = sum(1 for a, b in zip(k7["noret_text"], kn["noret_text"]) if a == b)
        c.update(dataset=ds, comparison="with retrieval (released rule) minus separate no-retrieval run",
                 with_file=k7["path"], without_file=kn["path"])
        c3 = contrast(ret, pre)
        T["retrieval_effect"].append(c)
        c2.update(dataset=ds, comparison="pre-retrieval answer minus separate no-retrieval run",
                  same_answer_text=same_pre, same_answer_text_without_postprocessing=same_pre_raw, bare_prompt_text_identical_across_the_two_files=bare_same)
        T["retrieval_effect"].append(c2)
        c3.update(dataset=ds, comparison="with retrieval (released rule) minus pre-retrieval answer")
        T["retrieval_effect"].append(c3)
        c4 = contrast(k7["cols"]["First passage"], nor)
        c4.update(dataset=ds, comparison="first passage minus separate no-retrieval run")
        T["retrieval_effect"].append(c4)
        c5 = contrast(k7["cols"]["Random passage (expected)"], nor)
        c5.update(dataset=ds, comparison="random passage (expected) minus separate no-retrieval run")
        T["retrieval_effect"].append(c5)
        c6 = contrast(k7["cols"]["Oracle passage"], nor)
        c6.update(dataset=ds, comparison="oracle passage minus separate no-retrieval run")
        T["retrieval_effect"].append(c6)
        # 13B against 7B
        m = contrast(vec[(ds, "13B")], vec[(ds, "7B")])
        m.update(dataset=ds, comparison="13B minus 7B, released rule", file_13b=k13["path"], file_7b=k7["path"],
                 same_final_answer=sum(1 for a, b in zip(k13["preds"], k7["preds"]) if a == b))
        T["model_size"].append(m)
        for rule in ("First passage", "Oracle passage", "Pre-retrieval answer", "Random passage (expected)"):
            m2 = contrast(k13["cols"][rule], k7["cols"][rule])
            m2.update(dataset=ds, comparison="13B minus 7B, " + rule)
            T["model_size"].append(m2)

    # the other separate no-retrieval runs (13B on every dataset, both checkpoints on the TriviaQA files): the effect
    # of retrieval, and the pre-retrieval answer of the retrieval run against the answer of the no-retrieval run
    for ds in DATASETS:
        for model in ("7B", "13B"):
            if (ds, model + "-noret") not in vec or (model == "7B" and ds in ("popqa", "pubhealth", "arc")):
                continue
            kk, kn = keep[(ds, model)], keep[(ds, model + "-noret")]
            c = contrast(vec[(ds, model)], vec[(ds, model + "-noret")])
            c.update(dataset=ds, comparison=model + ": with retrieval (released rule) minus separate no-retrieval run",
                     with_file=kk["path"], without_file=kn["path"])
            T["retrieval_effect"].append(c)
            c2 = contrast(kk["cols"]["Pre-retrieval answer"], vec[(ds, model + "-noret")])
            pre_txt = [strip_lead(postprocess(t)) for t in kk["noret_text"]]
            c2.update(dataset=ds, comparison=model + ": pre-retrieval answer minus separate no-retrieval run",
                      same_answer_text=sum(1 for a, b in zip(pre_txt, kn["preds"]) if a == b),
                      same_answer_text_without_postprocessing=sum(1 for a, b in zip(kk["noret_text"], kn["preds"]) if a == b),
                      bare_prompt_text_identical_across_the_two_files=sum(1 for a, b in zip(kk["noret_text"], kn["noret_text"]) if a == b))
            T["retrieval_effect"].append(c2)

    # 13B against 7B on the TriviaQA files
    for ds in ("tqa_wgs", "tqa_full"):
        if (ds, "13B") not in vec:
            continue
        k7, k13 = keep[(ds, "7B")], keep[(ds, "13B")]
        m = contrast(vec[(ds, "13B")], vec[(ds, "7B")])
        m.update(dataset=ds, comparison="13B minus 7B, released rule", file_13b=k13["path"], file_7b=k7["path"],
                 same_final_answer=sum(1 for a, b in zip(k13["preds"], k7["preds"]) if a == b))
        T["model_size"].append(m)
        for rule in ("First passage", "Oracle passage", "Pre-retrieval answer", "Random passage (expected)"):
            m2 = contrast(k13["cols"][rule], k7["cols"][rule])
            m2.update(dataset=ds, comparison="13B minus 7B, " + rule)
            T["model_size"].append(m2)

    # the two cross-file comparisons again under each corrected metric
    for ds in ("popqa", "pubhealth", "arc"):
        for variant in _VARIANT_VECTORS[(ds, "7B")]:
            for name, a, b in (("13B minus 7B", "13B", "7B"), ("with retrieval minus separate no-retrieval run", "7B", "7B-noret")):
                c = contrast(_VARIANT_VECTORS[(ds, a)][variant], _VARIANT_VECTORS[(ds, b)][variant])
                c.update(dataset=ds, comparison=name, metric=variant)
                T["defect_contrasts"].append(c)

    # the pre-retrieval answers of the two TriviaQA files on the questions they share (determinism)
    R["tqa_overlap"] = tqa_overlap(keep)

    # ---------------------------------------------------------------- multiplicity, wider families
    for ds in DATASETS:
        fam = []
        for model in ("7B", "13B"):
            if (ds, model) in keep and "fam" in keep[(ds, model)]:
                fam += [(model + ": " + r["rule"], r["p"], r["diff"]) for r in keep[(ds, model)]["fam"]]
        for r in T["retrieval_effect"]:
            if r["dataset"] == ds and r["comparison"].startswith("with retrieval (released rule) minus separate"):
                fam.append(("retrieval effect", r["p"], r["diff"]))
        for r in T["model_size"]:
            if r["dataset"] == ds and r["comparison"] == "13B minus 7B, released rule":
                fam.append(("13B minus 7B", r["p"], r["diff"]))
        adj = holm([f[1] for f in fam])
        sub = {}
        for f, a in zip(fam, adj):
            sub[f[0]] = dict(p=f[1], holm_p=float(a), diff=f[2], survives=bool(a < 0.05))
        R.setdefault("multiplicity_pooled", {})[ds] = dict(comparisons=len(fam), results=sub)
        T["multiplicity"].append(dict(
            dataset=ds, model="all", family="every comparison on the dataset (both models' tables, retrieval effect, model size)",
            comparisons=len(fam), nominal_p_below_0_05=sum(1 for f in fam if f[1] < 0.05),
            survive_holm=sum(1 for v in sub.values() if v["survives"]),
            surviving="; ".join("%s (%+.1f)" % (k, v["diff"]) for k, v in sub.items() if v["survives"]),
            nominal_only="; ".join("%s (%+.1f, p=%.3g)" % (k, v["diff"], v["p"]) for k, v in sub.items()
                                   if v["p"] < 0.05 and not v["survives"])))

    # ---------------------------------------------------------------- files: shards and gold files
    R["shards"] = shard_check()
    R["gold_files"] = gold_file_facts()

    # ---------------------------------------------------------------- determinism and hardware
    R["determinism"] = determinism()
    R["cross_gpu"] = cross_gpu()

    for k, rows in T.items():
        if ALL_TABLES or k in KEEP_TABLES:
            write_csv(k + ".csv", rows)
    if not ALL_TABLES:                    # determinism() writes its table itself; nothing else is written by default
        pass
    R["tables"] = T
    if ALL_TABLES:
        with open(os.path.join(OUT, "results.json"), "w") as fh:
            json.dump(jsonable(R), fh, indent=1)
    log("done in %.0fs; wrote %s" % (time.time() - t0, OUT))


# ----------------------------------------------------------------------------- noise sensitivity
_NOISE = {}
NOISE_REPS = 200


def _logit(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def _shift(p, d):
    """Move a probability-like value by d on the logit scale; values at exactly 0 or 1 stay."""
    inner = (p > 0) & (p < 1)
    q = 1.0 / (1.0 + np.exp(-(_logit(np.where(inner, p, 0.5)) + d)))
    return np.where(inner, q, p)


def noise_pool():
    """Cross-GPU differences (H100 minus RTX 4060 Ti) of the four logged signals on the passages of the
    40-question sample whose generated text is identical on both machines. The three critique signals are
    compared on the logit scale (utility after mapping [-1, 1] to [0, 1]), because that is where the
    differences are homogeneous: relevance differs by exactly 0, 1/128 or 2/128 in logit, the spacing of
    half-precision logits. The sequence score is compared as logged (a mean log-probability)."""
    if not _NOISE:
        A = _light(RUNS + "/pod_run/out/smoke_popqa40.json")
        Bq = _light(RUNS + "/pc_run/out2/popqa_adaptive.json")
        rows = []
        for i in range(len(A["preds"])):
            ra, rb = A["all_results"][i], Bq["all_results"][i]
            for k in ra:
                if k != "no_retrieval" and ra[k]["pred"] == rb[k]["pred"]:
                    a, b = ra[k], rb[k]
                    ok = lambda x: 0 < x < 1
                    rows.append([
                        float(_logit(a["rel"]) - _logit(b["rel"])) if ok(a["rel"]) and ok(b["rel"]) else 0.0,
                        float(_logit(a["sup"]) - _logit(b["sup"])) if ok(a["sup"]) and ok(b["sup"]) else 0.0,
                        float(_logit((a["use"] + 1) / 2) - _logit((b["use"] + 1) / 2))
                        if ok((a["use"] + 1) / 2) and ok((b["use"] + 1) / 2) else 0.0,
                        a["seq"] - b["seq"]])
        _NOISE["pool"] = np.array(rows)
    return _NOISE["pool"]


def noise_test(T, ds, model, run, sc, cols):
    """Perturb every passage's (rel, sup, use, seq) by a difference vector drawn (with replacement, the four
    components jointly) from the cross-GPU sample and recompute every score-based rule; NOISE_REPS draws,
    seed SEED + 1. Signals that are zero because the token was not generated stay zero."""
    pool = noise_pool()
    rng = np.random.default_rng(SEED + 1)
    names = ["Released rule", "Relevance only", "Support only", "Utility only", "Sequence score only",
             "Drop relevance", "Drop support", "Drop utility", "Critique signals only (drop sequence score)",
             "Utility weight 0.5"]
    acc = {k: [] for k in names}
    hs, hu = run["has_sup"] > 0, run["has_use"] > 0
    for _ in range(NOISE_REPS):
        d = pool[rng.integers(0, len(pool), size=run["score"].shape)]
        pr = dict(run)
        pr["rel"] = _shift(run["rel"], d[..., 0])
        pr["sup"] = np.where(hs, _shift(run["sup"], d[..., 1]), run["sup"])
        pr["use"] = np.where(hu, 2 * _shift((run["use"] + 1) / 2, d[..., 2]) - 1, run["use"])
        pr["seq"] = run["seq"] + d[..., 3]
        scores, full = signal_scores(pr)
        scores["Released rule"] = full
        for k in names:
            acc[k].append(100 * float(sc.pick(scores[k])[0].mean()))
    base = np.array(acc["Released rule"])
    for k in names:
        a = np.array(acc[k])
        T["noise"].append(dict(
            dataset=ds, model=model, rule=k, reps=NOISE_REPS, pool=len(pool),
            acc_as_logged=100 * float(np.mean(cols[k])), acc_mean=float(a.mean()), acc_min=float(a.min()),
            acc_max=float(a.max()), acc_sd=float(a.std(ddof=1)),
            diff_as_logged=100 * float(np.mean(cols[k]) - np.mean(cols["Released rule"])),
            diff_mean=float((a - base).mean()), diff_min=float((a - base).min()), diff_max=float((a - base).max())))


# ----------------------------------------------------------------------------- item 7
_VARIANT_VECTORS = {}


def defects_for_file(T, ds, model, path, preds, golds, final):
    n = len(preds)
    variants = {"Released metric": final}
    notes = {}
    has_empty = np.array([any(g.strip() == "" for g in gl) for gl in golds])
    has_short = np.array([any(0 < len(g.strip()) <= 2 for g in gl) for gl in golds])
    notes["Empty gold strings removed"] = "%d questions have an empty gold string" % int(has_empty.sum())
    g1 = [[g for g in gl if g.strip() != ""] for gl in golds]
    variants["Empty gold strings removed"] = np.array([released_metric(p, g) for p, g in zip(preds, g1)], float)
    if ds != "arc":
        g2 = [[g for g in gl if not (0 < len(g.strip()) <= 2)] for gl in golds]
        g3 = [[g for g in gl if len(g.strip()) > 2] for gl in golds]
        left0 = sum(1 for g in g3 if not g)
        variants["One- and two-character aliases removed"] = np.array(
            [released_metric(p, g) for p, g in zip(preds, g2)], float)
        variants["Empty, one- and two-character aliases removed"] = np.array(
            [released_metric(p, g) for p, g in zip(preds, g3)], float)
        notes["One- and two-character aliases removed"] = "%d questions have such an alias" % int(has_short.sum())
        notes["Empty, one- and two-character aliases removed"] = (
            "%d questions have such an alias; %d are left with no alias and score 0"
            % (int((has_short | has_empty).sum()), left0))
    else:
        notes["One- and two-character aliases removed"] = "not applicable: every gold is a one-character key"
    variants["Normalised word-boundary match"] = np.array(
        [wordboundary_match(p, g) for p, g in zip(preds, golds)], float)
    variants["Normalised word-boundary match, articles kept"] = np.array(
        [int(any((" " + _norm(g, False) + " ") in (" " + _norm(
            ("true" if "SUPPORTS" in strip_lead(p) else "false" if "REFUTES" in strip_lead(p) else strip_lead(p)), False) + " ")
            for g in gl if _norm(g, False))) for p, gl in zip(preds, golds)], float)
    variants["Normalised word-boundary match, article-only aliases dropped"] = np.array(
        [int(any((" " + _norm(g) + " ") in (" " + _norm(p) + " ") for g in gl if _norm(g)))
         for p, gl in zip(preds, golds)], float)
    if ds in ("arc", "pubhealth"):
        variants["Normalised exact match"] = np.array([exact_match(p, g) for p, g in zip(preds, golds)], float)
    if ds == "arc":
        gm = [[DIGIT2LETTER.get(g, g) for g in gl] for gl in golds]
        ndig = sum(1 for gl in golds if gl[0] in DIGIT2LETTER)
        notes["Digit answer keys mapped to letters"] = "%d questions have a digit key" % ndig
        variants["Digit answer keys mapped to letters"] = np.array(
            [released_metric(p, g) for p, g in zip(preds, gm)], float)
        variants["Digit keys mapped and normalised exact match"] = np.array(
            [exact_match(p, g) for p, g in zip(preds, gm)], float)
        notes["Digit-keyed questions"] = ndig
    _VARIANT_VECTORS[(ds, model)] = variants
    rows = summarise(variants, base="Released metric")
    for r in rows:
        r.update(dataset=ds, model=model, file=path, note=notes.get(r["rule"], ""),
                 questions_changed=r["gained"] + r["lost"])
        r["variant"] = r.pop("rule")
        if ALL_TABLES or r["variant"] in KEEP_VARIANTS:
            T["defects"].append(r)


# ----------------------------------------------------------------------------- item 6
def retrieval_rule(T, R, ds, model, run, cols, keep, golds):
    d = run["dec"]
    Rl, NR, CU = d["R"], d["NR"], d["CU"]
    code = Rl / (Rl + NR)                                   # the released code: a ratio of log-probabilities
    pR, pN, pC = np.exp(Rl), np.exp(NR), np.exp(CU)
    paper = pR / (pR + pN)                                  # the paper: probability normalised over the Retrieve tokens
    paper3 = pR / (pR + pN + pC)
    released = cols["Released rule"]
    pre = cols["Pre-retrieval answer"]
    fallbacks = {"pre-retrieval answer": pre}
    if model + "-noret" in DATASETS[ds]["runs"] and _exists(DATASETS[ds]["runs"][model + "-noret"]):
        nor_run = load_run(DATASETS[ds]["runs"][model + "-noret"])
        fallbacks = {"separate no-retrieval run": np.array(
            [released_metric(p, g) for p, g in zip(nor_run["preds"], golds)], float),
            "pre-retrieval answer": pre}
    info = dict(dataset=ds, model=model, n=int(run["n"]),
                pearson=float(np.corrcoef(code, paper)[0, 1]),
                spearman=float(stats.spearmanr(code, paper)[0]),
                pearson_three_token=float(np.corrcoef(code, paper3)[0, 1]),
                min_code_ratio=float(code.min()), max_code_ratio=float(code.max()),
                saved_decision_true=int(d["did"].sum()),
                saved_decision_equals_code_rule_at_0_2=int(((code > 0.2) == d["did"]).sum()),
                both_logp_negative=int(((Rl < 0) & (NR < 0)).sum()),
                max_prob_retrieval=float(pR.max()), max_prob_no_retrieval=float(pN.max()),
                median_prob_retrieval=float(np.median(pR)), median_prob_no_retrieval=float(np.median(pN)),
                share_logp_retrieval_higher=100 * float((Rl > NR).mean()))
    R.setdefault("retrieval_rule_info", []).append(info)
    for t in np.round(np.arange(0.0, 1.0001, 0.01), 2):      # full curves, for the figure
        T["rule_curve"].append(dict(dataset=ds, model=model, threshold=float(t),
                                    code_rule=100 * float((code > t).mean()),
                                    paper_rule=100 * float((paper > t).mean())))
    for t in THRESHOLDS:
        c, p, p3 = code > t, paper > t, paper3 > t
        T["rule_share"].append(dict(dataset=ds, model=model, threshold=t, n=int(run["n"]),
                                    code_rule=100 * float(c.mean()), paper_rule=100 * float(p.mean()),
                                    paper_rule_three_tokens=100 * float(p3.mean()),
                                    agreement=100 * float((c == p).mean())))
        for fname, fb in fallbacks.items():
            for rname, dec in (("paper", p), ("code", c)):
                v = np.where(dec, released, fb)
                cc = contrast(v, released)
                T["rule_accuracy"].append(dict(
                    dataset=ds, model=model, threshold=t, rule=rname, fallback=fname,
                    retrieve_share=100 * float(dec.mean()), acc=cc["a"], lo=cc["a_lo"], hi=cc["a_hi"],
                    diff=cc["diff"], dlo=cc["dlo"], dhi=cc["dhi"], p=cc["p"], gained=cc["gained"], lost=cc["lost"]))


# ----------------------------------------------------------------------------- item 8
def _light(path):
    with _open(path) as fh:
        d = json.load(fh)
    return d


def determinism():
    out = []
    for name, a, b in (("PopQA", RUNS + "/pc_run/out/popqa_adaptive.json", RUNS + "/pc_run/out2/popqa_adaptive.json"),
                       ("ARC-Challenge", RUNS + "/pc_run/out/arc_c.json", RUNS + "/pc_run/out2/arc_c.json"),
                       ("PubHealth", RUNS + "/pc_run/out/pubhealth.json", RUNS + "/pc_run/out2/pubhealth.json"),
                       ):
        if not (_exists(a) and _exists(b)):
            log("  determinism %s: skipped, %s is absent" % (name, a))
            continue
        A, Bq = _light(a), _light(b)
        n = min(len(A["preds"]), len(Bq["preds"]))
        row = dict(dataset=name, unlogged=a, logged=b, n_unlogged=len(A["preds"]), n_logged=len(Bq["preds"]),
                   compared=n,
                   prompts_identical=_same_prompts(A, Bq, n),
                   final_answers_identical=sum(1 for i in range(n) if A["preds"][i] == Bq["preds"][i]),
                   metric_identical=sum(1 for i in range(n) if A["metric_results"][i] == Bq["metric_results"][i]))
        pt = ps = tot = pn = 0
        maxd = 0.0
        for i in range(n):
            ra, rb = A["all_results"][i], Bq["all_results"][i]
            pn += int(ra.get("no_retrieval") == rb.get("no_retrieval"))
            assert [k for k in ra] == [k for k in rb]
            for k in ra:
                if k == "no_retrieval":
                    continue
                tot += 1
                pt += int(ra[k]["pred"] == rb[k]["pred"])
                ps += int(ra[k]["score"] == rb[k]["score"])
                maxd = max(maxd, abs(ra[k]["score"] - rb[k]["score"]))
        row.update(passages=tot, passage_answers_identical=pt, passage_scores_identical=ps,
                   max_abs_score_difference=maxd, pre_retrieval_answers_identical=pn)
        out.append(row)
        log("  determinism %s: final %d/%d, passage answers %d/%d, scores %d/%d"
            % (name, row["final_answers_identical"], n, pt, tot, ps, tot))
    write_csv("determinism.csv", out)
    return out


def cross_gpu():
    A = _light(RUNS + "/pod_run/out/smoke_popqa40.json")         # H100
    Bq = _light(RUNS + "/pc_run/out2/popqa_adaptive.json")       # RTX 4060 Ti
    n = len(A["preds"])
    res = dict(file_a=RUNS + "/pod_run/out/smoke_popqa40.json", file_b=RUNS + "/pc_run/out2/popqa_adaptive.json",
               questions=n,
               prompts_identical=_same_prompts(A, Bq, n),
               final_answers_identical=sum(1 for i in range(n) if A["preds"][i] == Bq["preds"][i]),
               metric_identical=sum(1 for i in range(n) if A["metric_results"][i] == Bq["metric_results"][i]),
               pre_retrieval_answers_identical=sum(
                   1 for i in range(n) if A["all_results"][i]["no_retrieval"] == Bq["all_results"][i]["no_retrieval"]))
    diffs = {k: [] for k in ("score", "rel", "sup", "use", "seq")}
    same_text = []
    sel_same = 0
    margins = []
    qmax = []
    for i in range(n):
        ra, rb = A["all_results"][i], Bq["all_results"][i]
        keys = [k for k in ra if k != "no_retrieval"]
        assert keys == [k for k in rb if k != "no_retrieval"]
        sa = [ra[k]["score"] for k in keys]
        sb = [rb[k]["score"] for k in keys]
        sel_same += int(int(np.argmax(sa)) == int(np.argmax(sb)))
        srt = sorted(sb, reverse=True)
        margins.append(srt[0] - srt[1])
        qd = []
        for k in keys:
            same_text.append(ra[k]["pred"] == rb[k]["pred"])
            for c in diffs:
                diffs[c].append(abs(ra[k][c] - rb[k][c]))
            qd.append(abs(ra[k]["score"] - rb[k]["score"]))
        qmax.append(max(qd))
    same_text = np.array(same_text)
    res.update(passages=int(len(same_text)), passage_answers_identical=int(same_text.sum()),
               selected_passage_identical=sel_same)
    qs = (0, 25, 50, 75, 90, 95, 99, 100)
    for c, v in diffs.items():
        v = np.array(v)
        res["abs_diff_" + c] = {("p%d" % q): float(np.percentile(v, q)) for q in qs}
        res["abs_diff_" + c]["mean"] = float(v.mean())
        res["abs_diff_" + c]["exactly_zero"] = int((v == 0).sum())
    sd = np.array(diffs["score"])
    res["score_diff_counts"] = {"above_1e-4": int((sd > 1e-4).sum()), "above_1e-3": int((sd > 1e-3).sum()),
                                "above_1e-2": int((sd > 1e-2).sum()), "above_1e-1": int((sd > 1e-1).sum())}
    res["score_diff_same_text"] = {"n": int(same_text.sum()), "median": float(np.median(sd[same_text])),
                                   "max": float(sd[same_text].max())}
    if (~same_text).any():
        res["score_diff_different_text"] = {"n": int((~same_text).sum()), "median": float(np.median(sd[~same_text])),
                                            "min": float(sd[~same_text].min()), "max": float(sd[~same_text].max())}
    margins, qmax = np.array(margins), np.array(qmax)
    res["top2_margin_on_pc"] = {"min": float(margins.min()), "median": float(np.median(margins))}
    res["questions_where_max_score_diff_exceeds_top2_margin"] = int((qmax > margins).sum())
    # how often would differences of the observed size flip the selection on the full PopQA run?
    full = load_run(RUNS + "/pc_run/out2/popqa_adaptive.json")
    srt = np.sort(full["score"], axis=1)
    gap = srt[:, -1] - srt[:, -2]
    res["full_popqa_top2_margin_below"] = {
        "median_abs_diff": int((gap < 2 * res["abs_diff_score"]["p50"]).sum()),
        "p95_abs_diff": int((gap < 2 * res["abs_diff_score"]["p95"]).sum()),
        "0.01": int((gap < 0.01).sum()), "n": int(len(gap))}
    log("  cross-GPU: final %d/%d, passage answers %d/%d, median |dscore| %.2e, max %.3f"
        % (res["final_answers_identical"], n, res["passage_answers_identical"], res["passages"],
           res["abs_diff_score"]["p50"], res["abs_diff_score"]["p100"]))
    return res


def shard_check():
    """The two TriviaQA outputs are concatenations of five shard outputs: verify and score each shard."""
    out = []
    for name, ds, pattern, merged in (
            ("TriviaQA (7,313)", "tqa_wgs", RUNS + "/pod_run/out/trivia_%d.json", RUNS + "/pod_run/out/triviaqa_adaptive.json"),
            ("TriviaQA (11,313)", "tqa_full", RUNS + "/pod_run/out/tqfull_%d.json", RUNS + "/pod_run/out/triviaqa_full_adaptive.json")):
        golds, _, _ = load_gold(ds)
        M = _light(merged)
        pos = 0
        accs, sizes, same_pred, same_res = [], [], 0, 0
        if not _exists(pattern % 0):
            # Released files: the five shard outputs are not duplicated beside the merged file. Their sizes were
            # recorded by analysis/export_outputs.py, which also checked the concatenation on the raw outputs.
            with open(os.path.join(ROOT, RUNS, "pod_run", "out", "shard_sizes.json")) as fh:
                sizes = json.load(fh)[os.path.basename(merged)]
            for m in sizes:
                accs.append(100 * float(np.mean([released_metric(p, g)
                                                 for p, g in zip(M["preds"][pos:pos + m], golds[pos:pos + m])])))
                pos += m
            out.append(dict(dataset=name, merged=merged, shard_sizes=sizes, shard_accuracy=accs, total=pos,
                            merged_rows=len(M["preds"]), rows_with_identical_prompt_and_answer=None,
                            rows_with_identical_passage_results=None))
            log("  shards %s: sizes %s acc %s (shard files absent: concatenation not re-checked)"
                % (name, sizes, ["%.1f" % a for a in accs]))
            del M
            continue
        for k in range(5):
            S = _light(pattern % k)
            m = len(S["preds"])
            sizes.append(m)
            accs.append(100 * float(np.mean([released_metric(p, g) for p, g in zip(S["preds"], golds[pos:pos + m])])))
            same_pred += sum(1 for i in range(m) if S["preds"][i] == M["preds"][pos + i]
                             and S["prompts"][i] == M["prompts"][pos + i])
            same_res += sum(1 for i in range(m) if S["all_results"][i] == M["all_results"][pos + i])
            pos += m
            del S
        out.append(dict(dataset=name, merged=merged, shard_sizes=sizes, shard_accuracy=accs, total=pos,
                        merged_rows=len(M["preds"]), rows_with_identical_prompt_and_answer=same_pred,
                        rows_with_identical_passage_results=same_res))
        log("  shards %s: sizes %s acc %s identical %d/%d" % (name, sizes, ["%.1f" % a for a in accs], same_res, pos))
        del M
    return out


def gold_file_facts():
    out = {}
    ctx = {}
    for ds, cfg in DATASETS.items():
        rows = read_jsonl(cfg["gold"])
        key = "ctxs" if "ctxs" in rows[0] else "top_contexts"
        cnt = Counter(len(r[key]) for r in rows)
        golds = [[r["answerKey"]] if ds == "arc" else r["answers"] for r in rows]
        out[ds] = dict(file=cfg["gold"], rows=len(rows), passages_per_row=dict(cnt),
                       rows_with_empty_gold=sum(1 for g in golds if any(a.strip() == "" for a in g)),
                       rows_with_one_or_two_character_alias=sum(1 for g in golds if any(0 < len(a.strip()) <= 2 for a in g)),
                       rows_with_alias_of_at_most_two_characters=sum(1 for g in golds if any(len(a.strip()) <= 2 for a in g)),
                       distinct_questions=len(set(r["question"] for r in rows)))
        if ds == "arc":
            out[ds]["digit_keys"] = sum(1 for g in golds if g[0] in DIGIT2LETTER)
            out[ds]["answer_key_counts"] = dict(Counter(g[0] for g in golds))
            out[ds]["rows_with_five_options"] = sum(1 for r in rows if len(r["choices"]["label"]) == 5)
        if ds == "pubhealth":
            out[ds]["gold_counts"] = dict(Counter(g[0] for g in golds))
        if ds.startswith("tqa"):
            ctx[ds] = {r["id"]: [(c["title"], c["text"][:80]) for c in r[key][:10]] for r in rows}
        out[ds]["rows_whose_passages_5_to_9_lack_a_retriever_id"] = sum(
            1 for r in rows if any("id" not in c for c in r[key][5:10]))
        del rows
    a, b = ctx["tqa_wgs"], ctx["tqa_full"]
    out["tqa_wgs"]["questions_in_full_file"] = sum(1 for k in a if k in b)
    out["tqa_wgs"]["same_first_ten_passages_as_full_file"] = sum(1 for k in a if k in b and a[k] == b[k])
    out["tqa_wgs"]["same_first_passage_as_full_file"] = sum(1 for k in a if k in b and a[k][:1] == b[k][:1])
    out["tqa_wgs"]["mean_overlap_of_first_ten_passages"] = float(np.mean(
        [len(set(a[k]) & set(b[k])) for k in a if k in b]))
    return out


def tqa_overlap(keep):
    """The 7,313 questions of the `_w_gs` file are all in the 11,313-row file. The pre-retrieval answer does
    not depend on the passages, so the two runs (different machines) should give the same text."""
    g1, q1, r1 = load_gold("tqa_wgs")
    g2, q2, r2 = load_gold("tqa_full")
    pos = {}
    for i, r in enumerate(r2):
        pos.setdefault(r["id"], i)
    a, b = keep[("tqa_wgs", "7B")], keep[("tqa_full", "7B")]
    found = same_q = same_pre = same_final = same_gold = 0
    for i, r in enumerate(r1):
        j = pos.get(r["id"])
        if j is None:
            continue
        found += 1
        same_q += int(q1[i] == q2[j])
        same_gold += int(g1[i] == g2[j])
        same_pre += int(a["noret_text"][i] == b["noret_text"][j])
        same_final += int(a["preds"][i] == b["preds"][j])
    out = dict(wgs_questions=len(r1), found_in_full_file=found, same_question_text=same_q, same_gold_list=same_gold,
               pre_retrieval_answer_identical=same_pre, final_answer_identical=same_final)
    log("  TriviaQA overlap:", out)
    return out


if __name__ == "__main__":
    main()
