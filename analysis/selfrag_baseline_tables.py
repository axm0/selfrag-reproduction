"""Tables of the Llama-2 baseline runs (Section 8 and Appendix L), from the released per-question files.

    python -I analysis/selfrag_baseline_tables.py            (from the repository root; needs numpy)

Reads outputs/per_question/baselines/ (written by analysis/export_baselines.py) and the per-question files of our
ten main Self-RAG runs. Writes four files to outputs/tables/baselines/:

  runs.csv          one row per baseline run: questions, answers scored correct by the script and under each
                    rescoring, empty answers, words, answers with a capitalised label (PubHealth), single letters (ARC)
  cells.csv         one row per cell (configuration, model, with or without retrieval, evaluation file): accuracy per
                    seed, mean over seeds with a 95% interval over questions, the published value and the gap
  leads.csv         Self-RAG minus baseline, paired on the questions, per cell and scoring, with a 95% interval
  batch_check.csv   the same cells at two batch sizes

Scoring names: script (what the baseline script saved; Self-RAG: what the short-form script saved),
empty_removed (empty reference strings removed, TriviaQA), mapped (digit answer keys mapped to letters,
ARC-Challenge), case_ignored (text and references lower-cased, PopQA and TriviaQA), lowercased (text lower-cased,
PubHealth). Intervals: percentile bootstrap over questions, 10,000 resamples, seed 20261224, the resample stream of
analysis/selfrag_final_tables.py. For a cell with several seeds the per-question value is the mean over the seeds, so
the interval describes the sampling of questions and not of seeds.
"""
import csv, gzip, json, os, re, sys

import numpy as np

SEED, B = 20261224, 10000
PQ = os.path.join("outputs", "per_question")
SRC = os.path.join(PQ, "baselines")
DEST = os.path.join("outputs", "tables", "baselines")
FILES = ("popqa", "tqa7313", "tqa11313", "pubhealth", "arc")
FILE_LABEL = {"popqa": "PopQA", "tqa7313": "TriviaQA (7,313)", "tqa11313": "TriviaQA (11,313)", "pubhealth": "PubHealth", "arc": "ARC-Challenge"}
OPEN = ("popqa", "tqa7313", "tqa11313")
MODELS = ("llama2-7b", "llama2-13b", "llama2-13b-chat")
MODES = ("noret", "ret")
CONFIGS = ("readme_configuration", "second_configuration")
# Table 2 of the original paper (arXiv 2310.11511v1 and the ICLR 2024 proceedings print the same rows): PopQA,
# TriviaQA (one column), PubHealth, ARC-Challenge
PUBLISHED = {("llama2-7b", "noret"): (14.7, 30.5, 34.2, 21.8), ("llama2-13b", "noret"): (14.7, 38.5, 29.4, 29.4),
             ("llama2-13b-chat", "noret"): (20.0, 59.3, 49.4, 38.4), ("llama2-7b", "ret"): (38.2, 42.5, 30.0, 48.0),
             ("llama2-13b", "ret"): (45.7, 47.0, 30.2, 26.0), ("llama2-13b-chat", "ret"): (51.8, 59.8, 52.1, 37.9)}
PUBLISHED_SELFRAG = {"7B": (54.9, 66.4, 72.4, 67.3), "13B": (55.8, 69.3, 74.5, 73.1)}
COLUMN = {"popqa": 0, "tqa7313": 1, "tqa11313": 1, "pubhealth": 2, "arc": 3}
SELFRAG = {("7B", "popqa"): "pc_run/out2/popqa_adaptive", ("13B", "popqa"): "pod_run/out/popqa_13b",
           ("7B", "tqa7313"): "pod_run/out/triviaqa_adaptive", ("13B", "tqa7313"): "pod_run/out/triviaqa_13b",
           ("7B", "tqa11313"): "pod_run/out/triviaqa_full_adaptive", ("13B", "tqa11313"): "pod_run/out/triviaqa_full_13b",
           ("7B", "pubhealth"): "pc_run/out2/pubhealth", ("13B", "pubhealth"): "pod_run/out/pubhealth_13b",
           ("7B", "arc"): "pc_run/out2/arc_c", ("13B", "arc"): "pod_run/out/arc_c_13b"}
VARIANTS = {"popqa": ("case_ignored",), "tqa7313": ("empty_removed", "case_ignored"), "tqa11313": ("empty_removed", "case_ignored"),
            "pubhealth": ("lowercased",), "arc": ("mapped",)}

_counts = {}


def counts(n):
    if n not in _counts:
        rng = np.random.default_rng(SEED)
        out = np.empty((B, n), dtype=np.int8)
        for s in range(0, B, 250):
            idx = rng.integers(0, n, size=(250, n))
            idx += (np.arange(250) * n)[:, None]
            out[s:s + 250] = np.bincount(idx.ravel(), minlength=250 * n).reshape(250, n)
        _counts.clear()                      # one size in memory at a time
        _counts[n] = out
    return _counts[n]


def ci_many(X):
    """(mean, lower, upper) in percent for each row of X (rows: per-question vectors of the same length)."""
    X = np.asarray(X, float)
    n = X.shape[1]
    C = counts(n)
    tot = np.empty((B, X.shape[0]))
    for s in range(0, B, 250):
        tot[s:s + 250] = C[s:s + 250].astype(np.float64) @ X.T
    m = 100.0 * tot / n
    return [(100 * float(X[k].mean()), float(np.percentile(m[:, k], 2.5)), float(np.percentile(m[:, k], 97.5))) for k in range(X.shape[0])]


def load_json(path):
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return json.load(gzip.open(path + ".gz", "rt", encoding="utf-8"))


_cell = {}


def cell(config, name):
    k = (config, name)
    if k not in _cell:
        p = os.path.join(SRC, config, name + ".json.gz")
        _cell[k] = json.load(gzip.open(p, "rt", encoding="utf-8")) if os.path.exists(p) else None
    return _cell[k]


def seeds(c):
    return [k for k in ("seed0", "seed1", "seed2") if k in c["runs"]]


def vectors(c, scoring):
    return np.array([c["runs"][s]["metric_results"] if scoring == "script" else c["runs"][s]["derived"][scoring] for s in seeds(c)], float)


_sr = {}


def selfrag(size, f, scoring):
    k = (size, f, scoring)
    if k not in _sr:
        d = load_json(os.path.join(PQ, *SELFRAG[(size, f)].split("/")) + ".json")
        if scoring == "script":
            v = d["metric_results"]
        elif scoring in ("empty_removed", "mapped"):
            v = d["derived"][scoring]
        elif scoring == "case_ignored":
            v = load_json(os.path.join(SRC, "selfrag_case_ignored.json"))["%s|%s" % (size, f)]["case_ignored"]
        else:                                  # lowercased: every PubHealth answer of Self-RAG is a lower-case label already
            assert all(p == p.lower() for p in d["preds"])
            v = d["metric_results"]
        _sr[k] = np.array(v, float)
    return _sr[k]


def fmt(x):
    return "" if x is None else ("%.6f" % x if isinstance(x, float) else str(x))


def write(name, header, rows):
    os.makedirs(DEST, exist_ok=True)
    path = os.path.join(DEST, name)
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            saved = sum(1 for _ in csv.DictReader(fh))
        if len(rows) < saved:                    # a cell file is missing: do not replace the complete table
            sys.exit("%s would have %d rows and the saved table has %d: an input file is missing. Nothing was written "
                     "for it." % (name, len(rows), saved))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(r.get(h)) for h in header])
    print("wrote %s: %d rows" % (name, len(rows)))


MARK_RE = re.compile(r"^\[withheld: identifier-like text; (\d+) characters; (\d+) words; sha256 ([0-9a-f]{64})\]$")


def words(p):
    """Words of an answer. An answer that is withheld for identifier-like text (analysis/identifier_patterns.py) is a
    marker that states the number of words of the original text."""
    m = MARK_RE.match(p)
    return int(m.group(2)) if m else len(p.split())


def capital(r):
    """Per answer of a PubHealth run: does the text hold a capitalised label? For a withheld answer the flag was
    saved at export."""
    return [r["withheld"][str(i)]["capital_label"] if str(i) in r["withheld"] else int("True" in p or "False" in p) for i, p in enumerate(r["preds"])]


def run_row(config, name, label, r, f):
    P = r["preds"]
    row = dict(configuration=config, cell=name, run_label=label, run=r["run"], n=len(P), correct=int(sum(r["metric_results"])),
               accuracy=100 * float(np.mean(r["metric_results"])), empty_answers=sum(p.strip() == "" for p in P), words=sum(words(p) for p in P))
    for k, v in r["derived"].items():
        row[k] = int(sum(v))
    if f == "pubhealth":
        row["capital_label"] = sum(capital(r))
    if f == "arc":
        row["single_letter"] = sum(p.strip() in ("A", "B", "C", "D") for p in P)
    return row


def main():
    runs, cells, leads, batch = [], [], [], []
    for config in CONFIGS + ("batch_size_check",):
        folder = os.path.join(SRC, config)
        for fn in sorted(os.listdir(folder)):
            name = fn[:-len(".json.gz")]
            c = cell(config, name)
            f = next(x for x in FILES if name.endswith("_" + x) or ("_%s_" % x) in name)
            for label, r in c["runs"].items():
                assert len(r["preds"]) == len(r["metric_results"]) == int(c["n"]) == len(c["ids"])
                runs.append(run_row(config, name, label, r, f))
    for f in FILES:                                         # by file, so that one resample matrix is in memory at a time
        for config in CONFIGS:
            for m in MODELS:
                for mode in MODES:
                    c = cell(config, "%s_%s_%s" % (m, mode, f))
                    if c is None:
                        continue
                    S = seeds(c)
                    V = vectors(c, "script")
                    acc = [100 * float(v.mean()) for v in V]
                    pub = PUBLISHED[(m, mode)][COLUMN[f]]
                    scorings = ("script",) + VARIANTS[f]
                    X = [vectors(c, s).mean(axis=0) for s in scorings]
                    lead_keys = []
                    for size in ("7B", "13B"):
                        for s in scorings:
                            X.append(selfrag(size, f, s) - vectors(c, s).mean(axis=0))
                            lead_keys.append((size, s))
                    R = ci_many(X)
                    row = dict(configuration=config, model=m, mode=mode, file=f, n=V.shape[1], seeds=len(S), mean=R[0][0], lo=R[0][1], hi=R[0][2],
                               min=min(acc), max=max(acc), published=pub, published_minus_ours=pub - R[0][0],
                               empty_answers_share=100 * float(np.mean([[p.strip() == "" for p in c["runs"][s]["preds"]] for s in S])),
                               words_mean=float(np.mean([[words(p) for p in c["runs"][s]["preds"]] for s in S])))
                    for k, s in enumerate(S):
                        row["acc_" + s] = acc[k]
                    for k, s in enumerate(scorings[1:], 1):
                        row[s + "_mean"], row[s + "_lo"], row[s + "_hi"] = R[k]
                    if f == "pubhealth":
                        row["capital_label_share"] = 100 * float(np.mean([capital(c["runs"][s]) for s in S]))
                    cells.append(row)
                    for k, (size, s) in enumerate(lead_keys, len(scorings)):
                        L = dict(configuration=config, selfrag=size, model=m, mode=mode, file=f, scoring=s, seeds=len(S), lead=R[k][0], lo=R[k][1], hi=R[k][2],
                                 published_lead=PUBLISHED_SELFRAG[size][COLUMN[f]] - pub)
                        for j, sd in enumerate(S):
                            L["lead_" + sd] = 100 * float((selfrag(size, f, s) - vectors(c, s)[j]).mean())
                        leads.append(L)
        # batch-size check on this file
        X, keys = [], []
        for m in MODELS:
            for mode in MODES:
                if f == "popqa":
                    a, b = cell("readme_configuration", "%s_%s_popqa" % (m, mode)), cell("batch_size_check", "%s_%s_popqa_bs100" % (m, mode))
                elif f == "tqa7313":
                    a, b = cell("batch_size_check", "%s_%s_tqa7313" % (m, mode)), cell("readme_configuration", "%s_%s_tqa7313" % (m, mode))
                    if a is None:
                        continue
                    b = {"runs": {"seed0": b["runs"]["seed0"]}}          # the default batch size was run with seed 0 only
                else:
                    continue
                va, vb = vectors(a, "script"), vectors(b, "script")
                X.append(vb.mean(axis=0) - va.mean(axis=0))
                keys.append((m, mode, va, vb, a, b))
        if X:
            for (m, mode, va, vb, a, b), r in zip(keys, ci_many(X)):
                row = dict(file=f, model=m, mode=mode, seeds=va.shape[0], batch5_mean=100 * float(va.mean()), batch100_mean=100 * float(vb.mean()),
                           difference=r[0], lo=r[1], hi=r[2])
                for j, sd in enumerate(seeds(a)):
                    row["batch5_" + sd], row["batch100_" + sd] = 100 * float(va[j].mean()), 100 * float(vb[j].mean())
                    row["same_text_" + sd] = sum(x == y for x, y in zip(a["runs"][sd]["preds"], b["runs"][sd]["preds"]))
                batch.append(row)
    write("runs.csv", ["configuration", "cell", "run_label", "run", "n", "correct", "accuracy", "selfrag_path", "case_ignored", "empty_removed",
                       "lowercased", "mapped", "empty_answers", "words", "capital_label", "single_letter"], runs)
    write("cells.csv", ["configuration", "model", "mode", "file", "n", "seeds", "acc_seed0", "acc_seed1", "acc_seed2", "mean", "lo", "hi", "min", "max",
                        "published", "published_minus_ours", "case_ignored_mean", "case_ignored_lo", "case_ignored_hi", "empty_removed_mean",
                        "empty_removed_lo", "empty_removed_hi", "lowercased_mean", "lowercased_lo", "lowercased_hi", "mapped_mean", "mapped_lo",
                        "mapped_hi", "empty_answers_share", "words_mean", "capital_label_share"], cells)
    write("leads.csv", ["configuration", "selfrag", "model", "mode", "file", "scoring", "seeds", "lead", "lo", "hi", "lead_seed0", "lead_seed1",
                        "lead_seed2", "published_lead"], leads)
    write("batch_check.csv", ["file", "model", "mode", "seeds", "batch5_seed0", "batch5_seed1", "batch5_seed2", "batch5_mean", "batch100_seed0",
                              "batch100_seed1", "batch100_seed2", "batch100_mean", "difference", "lo", "hi", "same_text_seed0", "same_text_seed1",
                              "same_text_seed2"], batch)


if __name__ == "__main__":
    main()
