#!/usr/bin/env python3
"""Verification kit: recompute the paper's numbers from the released result files and print them beside the paper.

    python verify/verify_paper.py                          # from anywhere; about one minute on a laptop, no GPU
    DATA_DIR=/path/to/data python verify/verify_paper.py   # also runs the checks that need the evaluation files
    python verify/verify_paper.py --headline               # only prints Table 2 of the paper, recomputed; seconds

Every entry of CHECKS is one number (or one table cell) of the paper ("A Reproducibility Study of
Self-RAG"): where it is stated, the stated value, and an expression that recomputes it. The script prints both,
with PASS or FAIL, and exits with status 1 if any check fails. It needs Python 3.9+ and numpy, reads only
outputs/, fixes/ and data/*.sha256 (and, for the last group, the evaluation files under DATA_DIR; two checks also
read the library versions in two package lists under env/ and test that seven named files exist), and repeats
no analysis of analysis/: the selection rules, the two retrieval rules, the tests, the bootstrap and the noise test
are implemented again here. One file of analysis/ is loaded as data: identifier_patterns.py, the list of patterns
by which answers are withheld, which the kit must share with the export.

Besides the manuscript's numbers the kit checks the released files themselves:
    saved tables   every file under outputs/tables is compared with this kit's own recomputation, cell by cell for
                   the CSV tables (group "Saved tables"); the saved outputs of the analyses that need files which
                   are not redistributed (the original TriviaQA release, other projects' files, the token ids of
                   the tokenizer comparison) are compared with the manuscript and, where the released runs allow,
                   recomputed in part
    decisions      every <run>.json_decisions.json is read: by the retrieval-rule checks, and by a fingerprint
                   (entries, retrievals, sums of the logged log-probabilities)
    fixes          fixes/affected_question_ids.json against the rows flagged in the released runs
    manifest       MANIFEST.sha256 lists every file under outputs/, fixes/ and data/; the last check of that group
                   compares each file's SHA-256 with it. It is a check of file integrity, not a recomputation.
                   VERIFY_SKIP_MANIFEST=1 leaves it out (used to measure what the
                   recomputations alone notice).
One group near the end holds further checks of the released files: values that the paper does not print.

Statuses
    PASS     recomputed value agrees with the paper within the stated tolerance
    FAIL     it does not (exit status 1)
    PENDING  the paper does not report the result yet; never counted as a failure (no such entry at present)
    SKIPPED  the check needs the evaluation files, which are not redistributed, and DATA_DIR does not hold them

Tolerances
    0.05     values and interval ends the paper prints to one decimal (agreement at the printed rounding);
             0.005 / 0.0005 for two / three decimals. All short-form intervals, those of Section 9 and Appendix I
             included, use the resampling stream of the paper's tables script (numpy default_rng(20261224),
             10,000 resamples of questions, the same draws for every vector of one dataset), so their ends are
             expected to agree to the printed digit. With a numpy version whose integer stream differs they can
             move by 0.1 to 0.2 and show as FAIL: use the pinned version (env/requirements.txt).
    0.20     interval ends of the long-form (ASQA) tables, which the paper took from the long-form comparison
             script: it draws from its own generator (seed 0), so this kit's resamples are independent of the
             paper's. The value beside such an interval is still held to its printed digit.
    saved    a cell of a saved CSV table agrees when it equals the recomputed value at the six significant digits
             the table is written with
    0        counts and yes/no statements

Adding a result later: one line. A run exported to outputs/per_question/ is addressed by its relative path
without ".json".
"""
import gzip, hashlib, io, json, math, os, re, sys, time, zipfile
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "per_question")
DATA_DIR = os.environ.get("DATA_DIR")
SEED, B = 20261224, 10000
T1, T2, T3, TLF = 0.05, 0.005, 0.0005, 0.20

# ------------------------------------------------------------------------------------------------ run names
U_POP, U_ARC, U_PUB = "pc_run/out/popqa_adaptive", "pc_run/out/arc_c", "pc_run/out/pubhealth"        # unlogged, PC
POP7, ARC7, PUB7 = "pc_run/out2/popqa_adaptive", "pc_run/out2/arc_c", "pc_run/out2/pubhealth"       # logged, PC
NR_POP, NR_ARC, NR_PUB = "pc_run/out2/popqa_noret", "pod_run/out/arc_c_noret", "pod_run/out/pubhealth_noret"
POP13, ARC13, PUB13 = "pod_run/out/popqa_13b", "pod_run/out/arc_c_13b", "pod_run/out/pubhealth_13b"
TQW, TQF = "pod_run/out/triviaqa_adaptive", "pod_run/out/triviaqa_full_adaptive"                    # 7,313 / 11,313
TQW13 = "pod_run/out/triviaqa_13b"       # 13B on the 7,313-row file
TQF13 = "pod_run/out/triviaqa_full_13b"  # 13B on the 11,313-row file (run on 2026-12-25)
SMOKE = "pod_run/out/smoke_popqa40"
SMOKE13 = "pod_run/pod13b_records/smoke/smoke13b_wgs40"   # 13B, first 40 questions of the 7,313-row TriviaQA file, on the machines of 2026-12-25
OPEN = [POP7, POP13, TQW, TQF, TQW13, TQF13]   # column order of Table C1
OPEN4 = [POP7, POP13, TQW, TQF]           # the open-domain runs of the 7B model and of PopQA (used by one check of the released files)
CLOSED = [PUB7, PUB13, ARC7, ARC13]       # column order of Table C1
TEN = [POP7, POP13, TQW, TQF, TQW13, TQF13, PUB7, PUB13, ARC7, ARC13]   # row order of Tables 2, C2, E1 and E2
# Section 9 and Appendix H (one rented H100). A run name with "#" is a subset of the run before the "#":
#   #shared     rows of the 11,313-row TriviaQA run whose question is in the 7,313-row file, in that file's order
#   #only       rows of the 11,313-row TriviaQA run whose question is not in the 7,313-row file
#   #retrieved  rows for which the run retrieved (the other checkpoint does not always retrieve)
REP = "pod_run/replication/"
H_POP, H_PUB = REP + "control_pinned/out/popqa_wgs_7b_pinned", REP + "control_pinned/out/pubhealth_7b_pinned"  # pinned stack, second GPU type
A1_POP = REP + "arm1/out/popqa_longtail_7b"                                    # arm 1: the plain PopQA passage list
TQF13_SH = TQF13 + "#shared"                                                  # the 13B run of the 11,313-row file on the shared questions
TQF_SH, TQF_ONLY = TQF + "#shared", TQF + "#only"                              # arm 1 for TriviaQA: the plain list on the shared questions
A2_POP, A2_PUB = REP + "arm2/out/popqa_wgs_7b_new", REP + "arm2/out/pubhealth_7b_new"            # arm 2: current stack
A2_SPACE = REP + "arm2/out/popqa_wgs_7b_new_paraspace"                         # diagnostic: one space after the passage marker
A2_POP_R2, A2_PUB_R2 = REP + "arm2/out/popqa_wgs_7b_new_rep2", REP + "arm2/out/pubhealth_7b_new_rep2"   # arm 2 again: the same command on the same machine
A2_S40, A2_S40IDS = REP + "arm2/out/smoke_popqa40_new", REP + "arm2/out/smoke_popqa40_new_ids"   # all log-probabilities / reflection ids only
A3_POP, A3_PUB = REP + "arm3/out/popqa_wgs_llama3", REP + "arm3/out/pubhealth_llama3"            # arm 3: the other checkpoint, README command
A3_POPF, A3_PUBF = REP + "arm3/out/popqa_wgs_llama3_always", REP + "arm3/out/pubhealth_llama3_always"   # retrieval forced
R13 = "pod_run/replication13b/"          # 13B on PubHealth, controls of 2026-12-25
C13_H, C13_A, C13_L = (R13 + "control_pinned_%s/out/pubhealth_13b_pinned" % g for g in ("h100", "a100", "l40s"))   # pinned stack on three GPU types
A2_PUB13 = R13 + "arm2/out/pubhealth_13b_new"        # current stack
NR_PUB13 = R13 + "noret/out/pubhealth_13b_noret"     # pinned stack, --mode no_retrieval
A3_POP_RET = A3_POP + "#retrieved"
NAME = {POP7: "PopQA 7B", POP13: "PopQA 13B", TQW: "TriviaQA (7,313) 7B", TQF: "TriviaQA (11,313) 7B",
        PUB7: "PubHealth 7B", PUB13: "PubHealth 13B", ARC7: "ARC-Challenge 7B", ARC13: "ARC-Challenge 13B",
        TQW13: "TriviaQA (7,313) 13B", TQF13: "TriviaQA (11,313) 13B", NR_POP: "PopQA 7B no retrieval", NR_PUB: "PubHealth 7B no retrieval", NR_ARC: "ARC-Challenge 7B no retrieval",
        H_POP: "PopQA 7B, pinned stack on the H100", H_PUB: "PubHealth 7B, pinned stack on the H100", A1_POP: "PopQA 7B, plain passage list",
        A2_POP: "PopQA 7B, current stack", A2_PUB: "PubHealth 7B, current stack", A2_SPACE: "PopQA 7B, current stack, one-space diagnostic",
        A3_POP: "PopQA, other checkpoint", A3_PUB: "PubHealth, other checkpoint", A3_POPF: "PopQA, other checkpoint, retrieval forced",
        A3_PUBF: "PubHealth, other checkpoint, retrieval forced",
        A2_POP_R2: "PopQA 7B, current stack, repeat run", A2_PUB_R2: "PubHealth 7B, current stack, repeat run"}
NORET = {POP7: NR_POP, PUB7: NR_PUB, ARC7: NR_ARC}   # the three separate --mode no_retrieval runs of the 7B checkpoint made on the PC and the first rented machine
EXC = "pod_run/extra_controls/"          # the extra controls: one rented machine with two H100s, pinned stack, one process per GPU
NR_TQ7, NR_TQ13 = EXC + "run1_tqa_7b_noret/triviaqa_full_7b_noret", EXC + "run3_tqa_13b_noret/triviaqa_full_13b_noret"   # --mode no_retrieval on the 11,313-row file
NR_POP13, NR_ARC13 = EXC + "run2_popqa_13b_noret/popqa_13b_noret", EXC + "run4_arc_13b_noret/arc_13b_noret"
C13_DEF = EXC + "run6_pubhealth_13b_defaultmem/pubhealth_13b_defaultmem"     # 13B PubHealth, memory fraction not set (3,733 cache blocks)
C13_WS2 = EXC + "run5c_pubhealth_13b_ws2_envyml/pubhealth_13b_ws2_envyml"     # 13B PubHealth on two H100s (--world_size 2); ray, setuptools and pyarrow at the versions of environment.yml
C13_ENV1 = EXC + "run5c_pubhealth_13b_ws2_envyml/pubhealth_13b_1gpu_envyml"   # the same three-package environment on one H100
LF_UNMOD = "asqa100_7b_unmodified"       # the released long-form script, unchanged, on the first 100 ASQA questions (output file only)
# Every run with retrieval and its separate no-retrieval run (Table E1, all rows marked (a)). The TriviaQA no-retrieval
# runs were made on the 11,313-row file; for the 7,313-row file the rows of the same run with its question identifiers
# are taken ("#shared"): a no-retrieval run reads no passage.
OPEN_BY_NAME = [r for r in TEN if NAME[r].startswith(("PopQA", "TriviaQA"))]   # the runs a sentence about "PopQA and TriviaQA" covers
NORET_ALL = {POP7: NR_POP, PUB7: NR_PUB, ARC7: NR_ARC, POP13: NR_POP13, PUB13: NR_PUB13, ARC13: NR_ARC13,
             TQF: NR_TQ7, TQW: NR_TQ7 + "#shared", TQF13: NR_TQ13, TQW13: NR_TQ13 + "#shared"}
NAME.update({NR_TQ7: "TriviaQA (11,313) 7B no retrieval", NR_TQ13: "TriviaQA (11,313) 13B no retrieval", NR_POP13: "PopQA 13B no retrieval",
             NR_ARC13: "ARC-Challenge 13B no retrieval", C13_DEF: "PubHealth 13B, pinned stack, default memory fraction",
             C13_WS2: "PubHealth 13B, two GPUs, three packages from environment.yml", C13_ENV1: "PubHealth 13B, one GPU, three packages from environment.yml"})
LF = "pod_run/longform"
BASE, FIXA, FIXB, FIXAB = "asqa948_base", "asqa948_fixa", "asqa948_fixb", "asqa948_fixab"
NEW = "asqa948_new_base"                 # released behaviour on the current stack (Table 3, last row)
B13, B13K = "asqa948_13b_base", "asqa948_13b_fixb"   # 13B: released behaviour, special tokens kept (run on 2026-12-25)
LF_DIRS = {NEW: (REP + "arm2/longform_out", REP + "arm2/longform_eval"),    # configuration -> (outputs, metric files)
           B13: ("pod_run/longform13b/out", "pod_run/longform13b/eval"), B13K: ("pod_run/longform13b/out", "pod_run/longform13b/eval")}


class Missing(Exception):    # result file not in the repository yet
    pass


class NeedsData(Exception):  # evaluation files not available
    pass


_cache = {}


def memo(f):
    def g(*a):
        k = (f.__name__,) + a
        if k not in _cache:
            _cache[k] = f(*a)
        return _cache[k]
    return g


def _subset(d, keep):
    out = {k: [d[k][i] for i in keep] for k in ("preds", "metric_results", "all_results", "ids")}
    out["derived"] = {k: [v[i] for i in keep] for k, v in d["derived"].items()}
    out["decisions"] = [d["decisions"][i] for i in keep] if d["decisions"] else []
    out["_export"] = d["_export"]
    return out


@memo
def load(run):
    """One exported run: the raw output of the run script minus prompts and passage text (outputs/README.md)."""
    if "#" in run:
        base, how = run.split("#")
        d = load(base)
        if how == "retrieved":
            return _subset(d, [i for i, q in enumerate(d["all_results"]) if "retrieval_0" in q])
        small = load(TQW)["ids"]
        pos = {x: i for i, x in enumerate(d["ids"])}
        assert len(pos) == len(d["ids"]) and len(set(small)) == len(small)       # identifiers are unique in both files
        return _subset(d, [pos[x] for x in small] if how == "shared" else [i for i, x in enumerate(d["ids"]) if x not in set(small)])
    p = os.path.join(OUT, *run.split("/")) + ".json"
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
    elif os.path.exists(p + ".gz"):
        d = json.load(gzip.open(p + ".gz", "rt", encoding="utf-8"))
    else:
        raise Missing(run)
    dec = p + "_decisions.json"
    d["decisions"] = json.load(open(dec)) if os.path.exists(dec) else []
    return d


# ------------------------------------------------------------------------------------------------ statistics
@memo
def counts(n):
    """B x n resample counts: the stream of the tables script (same seed for every n, 250 resamples per draw)."""
    rng = np.random.default_rng(SEED)
    out = np.empty((B, n), dtype=np.int8)
    for s in range(0, B, 250):
        idx = rng.integers(0, n, size=(250, n))
        idx += (np.arange(250) * n)[:, None]
        out[s:s + 250] = np.bincount(idx.ravel(), minlength=250 * n).reshape(250, n)
    return out


_boot_done = {}


def boot(x):
    """B resampled means of x, in percent. The result for a vector is kept: the saved-table checks and the keyed
    checks ask for the same vectors again (more than half of the calls of one run)."""
    x = np.asarray(x, float)
    key = (len(x), hashlib.blake2b(x.tobytes(), digest_size=16).digest())
    if key in _boot_done:
        return _boot_done[key]
    nz = np.flatnonzero(x)
    C = counts(len(x))
    out = np.empty(B)
    for s in range(0, B, 500):
        out[s:s + 500] = C[s:s + 500][:, nz].astype(np.float64) @ x[nz]
    out = 100.0 * out / len(x)
    out.setflags(write=False)
    _boot_done[key] = out
    return out


def ci(x):          # (100 * mean, lower end, upper end) of a per-question vector
    m = boot(x)
    return (100 * float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def dci(a, b):      # paired difference a - b in points, with interval
    return ci(np.asarray(a, float) - np.asarray(b, float))


def mdd(a, b=None):  # detectable difference: 2.80 x bootstrap standard error (two-sided 5%, 80% power)
    d = np.asarray(a, float) - (0 if b is None else np.asarray(b, float))
    return 2.80 * float(boot(d).std(ddof=1))


def pvalue(d):
    """Two-sided p for paired differences: exact McNemar (binomial on the discordant questions) for 0/1 outcomes,
    the sign-flip normal approximation z = sum(d) / sqrt(sum(d^2)) for fractional ones (the random-passage row)."""
    d = np.asarray(d, float)
    if np.all(np.isin(d, (-1.0, 0.0, 1.0))):
        up, down = int((d > 0).sum()), int((d < 0).sum())
        m, k = up + down, min(up, down)
        if m == 0 or up == down:
            return 1.0
        return min(1.0, float(Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 2 ** m)))
    ss = float((d ** 2).sum())
    return 1.0 if ss == 0 else math.erfc(abs(float(d.sum()) / math.sqrt(ss)) / math.sqrt(2))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def spearman(a, b):
    def rank(v):
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


# ------------------------------------------------------------------------------------------------ short form
def saved(run):       # the run's own 0/1 metric per question
    return np.array(load(run)["metric_results"], float)


def flag(run, name):  # a 0/1 flag written by analysis/export_outputs.py from the gold answers
    return np.array(load(run)["derived"][name], float)


CONTROL = ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]", "[No Retrieval]", "[Retrieval]",
           "[Irrelevant]", "[Relevant]", "<paragraph>", "</paragraph>", "[Utility:1]", "[Utility:2]", "[Utility:3]",
           "[Utility:4]", "[Utility:5]"]


def clean(a):         # what the released script does to a closed-set answer before voting
    for t in CONTROL:
        a = a.replace(t, "")
    return a.replace("</s>", "").replace("\n", "").replace("<|endoftext|>", "")


def passages(q):
    return [q["retrieval_%d" % k] for k in range(sum(k.startswith("retrieval_") for k in q))]


def is_closed(run):
    return load(run)["_export"]["task"] in ("arc_c", "fever")


@memo
def arrays(run):
    """Per-passage matrices of one logged run (questions x passages)."""
    d = load(run)
    P = [passages(q) for q in d["all_results"]]
    A = {k: np.array([[p[k] for p in ps] for ps in P], float) for k in ("score", "rel", "sup", "use", "seq")}
    A["C"] = np.array(d["derived"]["passage_match"], float)      # released metric on each passage's answer
    A["S"] = np.array(d["derived"]["passage_strict"], float)     # normalised word-boundary match
    A["ans"] = [[clean(p["pred"]) if is_closed(run) else p["pred"] for p in ps] for ps in P]
    return A


def signal(run, name):
    """Per-passage score of a rule; E = exp(sequence score) is the form in which it enters the released formula."""
    a = arrays(run)
    rel, sup, use, E = a["rel"], a["sup"], a["use"], np.exp(a["seq"])
    return {"released": lambda: a["score"], "rel": lambda: rel, "sup": lambda: sup, "use": lambda: use, "seq": lambda: E,
            "drop_rel": lambda: E + sup + use, "drop_sup": lambda: E + rel + use, "drop_use": lambda: E + rel + sup,
            "drop_seq": lambda: rel + sup + use, "w05": lambda: ((E + rel) + sup) + 0.5 * use,
            "formula": lambda: ((E + rel) + sup) + use, "ones": lambda: np.ones_like(rel)}[name]()


def best(s, tol=0.0, mode="first"):
    """Open rule: index of the highest-scoring passage; passages within tol of it are tied."""
    tied = s >= s.max(axis=1, keepdims=True) - tol
    if mode == "first":
        return tied.argmax(axis=1)
    if mode == "last":
        return s.shape[1] - 1 - tied[:, ::-1].argmax(axis=1)
    return tied


def vote(run, s):
    """Closed rule: scores summed per distinct answer, largest total wins, first-seen answer on a tie.
    Returns the index of the first passage that gives the winning answer."""
    out = []
    for row, sc in zip(arrays(run)["ans"], s):
        tot = {}
        for a, v in zip(row, sc):
            tot[a] = tot.get(a, 0) + float(v)
        top = max(tot.values())
        out.append(row.index(next(a for a in tot if tot[a] >= top)))
    return np.array(out)


@memo
def rule(run, name, strict=False):
    """0/1 (or expected value) per question when the final answer is chosen by a rule."""
    a = arrays(run)
    C = a["S"] if strict else a["C"]
    rows = np.arange(len(C))
    if name == "first":
        return C[:, 0].copy()
    if name == "random":
        return C.mean(axis=1)
    if name == "oracle":
        return C.max(axis=1)
    if name == "pre":            # the answer written from the bare prompt before the retrieval decision
        return flag(run, "noret_strict" if strict else "noret_match")
    if name == "best_single":    # closed tasks: the passage with the highest released score, no vote
        return C[rows, best(a["score"])]
    if name == "plurality":
        return C[rows, vote(run, signal(run, "ones"))]
    s = signal(run, name)
    return C[rows, vote(run, s) if is_closed(run) else best(s)]


def rules_of(run):
    base = ["rel", "sup", "use", "seq", "drop_rel", "drop_sup", "drop_use", "drop_seq", "w05", "first", "random", "oracle", "pre"]
    if load(run)["derived"]["noret_match"][0] is None:       # --mode always_retrieve: no pre-retrieval answer exists
        base.remove("pre")
    return base + (["plurality", "best_single"] if is_closed(run) else [])


@memo
def family(run, strict=False):
    """Every rule against the released rule: difference, interval, test, Holm within the table."""
    ref = rule(run, "released", strict)
    names = rules_of(run)
    p = [pvalue(rule(run, n, strict) - ref) for n in names]
    adj = holm(p)
    return {n: dict(zip(("diff", "lo", "hi"), dci(rule(run, n, strict), ref)), p=p[i], holm=float(adj[i]))
            for i, n in enumerate(names)}


def cell(run, name, strict=False):       # (difference, lower, upper, survives Holm) as in Table C1
    f = family(run, strict)[name]
    return (f["diff"], f["lo"], f["hi"], f["holm"] < 0.05)


def multiplicity(run):                   # (comparisons, p < 0.05 uncorrected, survive Holm)
    f = family(run).values()
    return (len(f), sum(x["p"] < 0.05 for x in f), sum(x["holm"] < 0.05 for x in f))


@memo
def holm_all():
    """One Holm correction over every comparison with the released rule in the ten columns of Tables C1 and C2."""
    items = [(r, n) for r in TEN for n in rules_of(r)]
    adj = holm([family(r)[n]["p"] for r, n in items])
    return {it: float(a) for it, a in zip(items, adj)}


def gain(run, name="first"):             # released rule minus another rule: (difference, lower end, upper end)
    f = family(run)[name]
    return (-f["diff"], -f["hi"], -f["lo"])


def utility_inert(run):                  # neither "drop utility" nor "utility weight 0.5" survives Holm within the column
    return not any(family(run)[k]["holm"] < 0.05 for k in ("drop_use", "w05"))


TOKTXT = CONTROL + ["[Continue to Use Evidence]", "</s>", "<|end_of_text|>", "<|eot_id|>"]


def plain(t):                            # an answer without reflection-token text, white space collapsed
    for k in TOKTXT:
        t = t.replace(k, "")
    return " ".join(t.split())


def n_differ(a, b):                      # questions whose final answer differs between two runs of the same file
    A, Bq = load(a)["preds"], load(b)["preds"]
    assert len(A) == len(Bq)
    return sum(plain(x) != plain(y) for x, y in zip(A, Bq))


def flips(a, b):                         # (correct in a only, correct in b only), the runs' own saved scores
    x, y = saved(a), saved(b)
    return (int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum()))


def gap(run):                            # ours minus published, before rounding
    return 100 * float(saved(run).mean()) - PUBLISHED[run]


def ids_of(run, lo, hi):                 # retriever identifiers of passages lo..hi-1 per question (None where the passage has none)
    return [[p["ctx"].get("id") for p in passages(q)[lo:hi]] for q in load(run)["all_results"]]


def same_ten(a, b):                      # questions for which both runs read the same ten passages, as a mask
    return np.array([None not in x and x == y for x, y in zip(ids_of(a, 0, 10), ids_of(b, 0, 10))])


def picked_without_id(run):              # mask: the released rule selected a passage that has no retriever identifier
    sel = best(arrays(run)["score"])
    return np.array([not passages(q)[k]["ctx"] for q, k in zip(load(run)["all_results"], sel)])


def printed_frequency(log):              # the "Retrieval Frequencies" line of a condensed console log
    for line in open(os.path.join(ROOT, "outputs", "logs", log), encoding="utf-8"):
        if line.startswith("Retrieval Frequencies:"):
            return float(line.split(":")[1])
    raise Missing(log)


def csv_rows(name):                      # a saved table of analysis/selfrag_final_tables.py
    import csv
    with open(os.path.join(ROOT, "outputs", "tables", "final", name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def formula_gap(run, name="formula"):    # largest |saved score - recomputed score| over all passages
    return float(np.abs(signal(run, name) - arrays(run)["score"]).max())


@memo
def probs_gap(run):
    """The logged relevance, support and utility of every passage against the values the released formulas give from
    the logged token probabilities: relevance = p(Relevant) / (p(Relevant) + p(Irrelevant)); support = (p(Fully) +
    0.5 p(Partially)) / the sum of the three; utility = the sum of (-1, -0.5, 0, 0.5, 1) x p(Utility:k) / the sum
    of the five; support and utility are 0 where the model generated no such token. Returns (passages with logged
    probabilities, largest absolute difference, passages whose has_sup or has_use flag disagrees with the presence
    of the probabilities)."""
    U = (-1.0, -0.5, 0.0, 0.5, 1.0)
    n = bad = 0
    gap = 0.0
    for q in load(run)["all_results"]:
        for x in passages(q):
            if "rel_probs" not in x:
                continue
            n += 1
            rp, sp, up = x["rel_probs"], x.get("sup_probs") or {}, x.get("use_probs") or {}
            rel = rp["[Relevant]"] / sum(rp.values())
            sup = (sp["[Fully supported]"] + 0.5 * sp["[Partially supported]"]) / sum(sp.values()) if len(sp) == 3 else 0.0
            use = sum(u * up["[Utility:%d]" % (k + 1)] for k, u in enumerate(U)) / sum(up.values()) if len(up) == 5 else 0.0
            gap = max(gap, abs(rel - x["rel"]), abs(sup - x["sup"]), abs(use - x["use"]))
            bad += (bool(x["has_sup"]) != (len(sp) == 3)) or (bool(x["has_use"]) != (len(up) == 5))
    return (n, gap, bad)


def n_same(a, b, what):
    A, Bq = load(a), load(b)
    n = min(len(A["preds"]), len(Bq["preds"]))
    if what == "final":
        return sum(A["preds"][i] == Bq["preds"][i] for i in range(n))
    if what == "pre":
        return sum(A["all_results"][i]["no_retrieval"] == Bq["all_results"][i]["no_retrieval"] for i in range(n))
    pa = [(p, q) for i in range(n) for p, q in zip(passages(A["all_results"][i]), passages(Bq["all_results"][i]))]
    if what == "passage answers":
        return sum(p["pred"] == q["pred"] for p, q in pa)
    if what == "passages":            # answer and saved score both identical (bit for bit)
        return sum(p["pred"] == q["pred"] and p["score"] == q["score"] for p, q in pa)
    if what == "selected":
        return sum(int(np.argmax([p["score"] for p in passages(A["all_results"][i])]))
                   == int(np.argmax([p["score"] for p in passages(Bq["all_results"][i])])) for i in range(n))
    if what == "median score gap, same text":
        return float(np.median([abs(p["score"] - q["score"]) for p, q in pa if p["pred"] == q["pred"]]))


def bare_prompt_equal(run):   # the bare-prompt generation saved in the with-retrieval run and in the separate no-retrieval run
    return sum(a["no_retrieval"] == b["no_retrieval"] for a, b in zip(load(run)["all_results"], load(NORET_ALL[run])["all_results"]))


def gap_detectable(run):      # against a fixed number: 2.80 x the half-width-based standard error, (upper - lower) / 3.92
    _, lo, hi = ci(saved(run))
    return 2.80 * (hi - lo) / 3.92


def shard_accuracy(run):
    sizes = json.load(open(os.path.join(OUT, "pod_run", "out", "shard_sizes.json")))[os.path.basename(run) + ".json"]
    s, pos, out = saved(run), 0, []
    for m in sizes:
        out.append(100 * float(s[pos:pos + m].mean()))
        pos += m
    return out


def by_position(run, lo, hi):
    return tuple(100 * arrays(run)["C"][:, lo:hi].mean(axis=0))


def no_id_rows(run):          # rows whose passages 5 to 9 include one without a retriever id (the web-search list)
    return sum(any(not p["ctx"] for p in passages(q)[5:10]) for q in load(run)["all_results"])


def one_answer_share(run):    # questions on which every passage gives the same (post-processed) answer
    return 100 * float(np.mean([len(set(r)) == 1 for r in arrays(run)["ans"]]))


def differs_from_plurality(run):
    a = arrays(run)
    v1, v2 = vote(run, a["score"]), vote(run, signal(run, "ones"))
    return sum(a["ans"][i][v1[i]] != a["ans"][i][v2[i]] for i in range(len(v1)))


def top2_within(run, name, eps=0.01):
    s = np.sort(signal(run, name), axis=1)
    return 100 * float((s[:, -1] - s[:, -2] < eps).mean())


def near_tie(run, name, eps=0.01):   # Table D1: (share within eps, exact order, ties: earlier, random, later)
    a, s = arrays(run), signal(run, name)
    rows = np.arange(len(s))
    tied = best(s, eps, "all")
    return (top2_within(run, name, eps), 100 * a["C"][rows, best(s)].mean(), 100 * a["C"][rows, best(s, eps)].mean(),
            100 * float((np.where(tied, a["C"], 0).sum(1) / tied.sum(1)).mean()), 100 * a["C"][rows, best(s, eps, "last")].mean())


def vote_tied(run, s, tol, mode):
    """Closed rule with near-ties: answers whose summed score is within tol of the best are tied; the earlier
    (mode "first") or the later ("last") of them wins. Returns the 0/1 vector."""
    a = arrays(run)
    out = []
    for i, (row, sc) in enumerate(zip(a["ans"], s)):
        tot = {}
        for x, v in zip(row, sc):
            tot[x] = tot.get(x, 0) + float(v)
        top = max(tot.values())
        tied = [x for x in tot if tot[x] >= top - tol]
        out.append(a["C"][i, row.index(tied[0] if mode == "first" else tied[-1])])
    return np.array(out)


def noret_minus_pre(runs):   # accuracy of the separate no-retrieval run minus that of the pre-retrieval answer, in points
    return [100 * float(saved(NORET_ALL[r]).mean() - rule(r, "pre").mean()) for r in runs]


def closed_tie_spread(run, name, tol=0.01):   # earlier minus later tie rule, in points, under the summed vote
    s = signal(run, name)
    return 100 * float(vote_tied(run, s, tol, "first").mean() - vote_tied(run, s, tol, "last").mean())


def _logit(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def _shift(p, d):                    # move a probability-like value by d on the logit scale; exact 0 and 1 stay
    inner = (p > 0) & (p < 1)
    return np.where(inner, 1.0 / (1.0 + np.exp(-(_logit(np.where(inner, p, 0.5)) + d))), p)


@memo
def noise_pool():
    """Differences of the four logged signals between the two GPU types, on the passages of the 40-question sample
    whose generated text is the same on both (critique signals on the logit scale, the sequence score as logged)."""
    A, Bq = load(SMOKE), load(POP7)
    ok = lambda x: 0 < x < 1
    rows = []
    for ra, rb in zip(A["all_results"], Bq["all_results"]):
        for k in ra:
            if k != "no_retrieval" and ra[k]["pred"] == rb[k]["pred"]:
                a, b = ra[k], rb[k]
                rows.append([float(_logit(a["rel"]) - _logit(b["rel"])) if ok(a["rel"]) and ok(b["rel"]) else 0.0,
                             float(_logit(a["sup"]) - _logit(b["sup"])) if ok(a["sup"]) and ok(b["sup"]) else 0.0,
                             float(_logit((a["use"] + 1) / 2) - _logit((b["use"] + 1) / 2)) if ok((a["use"] + 1) / 2) and ok((b["use"] + 1) / 2) else 0.0,
                             a["seq"] - b["seq"]])
    return np.array(rows)


@memo
def noise_range(run, reps=200):
    """Table D1, last column: every passage's signals are perturbed by a difference vector drawn from noise_pool()
    and the rule is applied again; 200 draws with numpy default_rng(SEED + 1), as in the tables script.
    Returns {rule: (lowest accuracy, highest accuracy)} for relevance only, utility only and the released score."""
    a, pool = arrays(run), noise_pool()
    P = [passages(q) for q in load(run)["all_results"]]
    hs = np.array([[bool(p["has_sup"]) for p in ps] for ps in P])
    hu = np.array([[bool(p["has_use"]) for p in ps] for ps in P])
    rng = np.random.default_rng(SEED + 1)
    rows = np.arange(len(P))
    acc = {"rel": [], "use": [], "released": []}
    for _ in range(reps):
        d = pool[rng.integers(0, len(pool), size=a["score"].shape)]
        rel = _shift(a["rel"], d[..., 0])
        sup = np.where(hs, _shift(a["sup"], d[..., 1]), a["sup"])
        use = np.where(hu, 2 * _shift((a["use"] + 1) / 2, d[..., 2]) - 1, a["use"])
        E = np.exp(a["seq"] + d[..., 3])
        for k, s in (("rel", rel), ("use", use), ("released", ((E + rel) + sup) + use)):
            acc[k].append(100 * float(a["C"][rows, best(s)].mean()))
    return {k: (min(v), max(v)) for k, v in acc.items()}


def noise_saved(run, name):          # the same two numbers as saved in outputs/tables/final/noise.csv
    ds, model = {POP7: ("popqa", "7B"), POP13: ("popqa", "13B"), TQW: ("tqa_wgs", "7B"), TQF: ("tqa_full", "7B"),
                 TQW13: ("tqa_wgs", "13B"), TQF13: ("tqa_full", "13B")}[run]
    rule_name = {"rel": "Relevance only", "use": "Utility only", "released": "Released rule"}[name]
    r = [x for x in csv_rows("noise.csv") if (x["dataset"], x["model"], x["rule"]) == (ds, model, rule_name)]
    assert len(r) == 1 and (r[0]["reps"], r[0]["pool"]) == ("200", str(len(noise_pool())))
    return (float(r[0]["acc_min"]), float(r[0]["acc_max"]))


def empty_answers(run):       # (passage answers that are empty strings, questions on which "sequence score only" picks one)
    a = arrays(run)
    pick = best(signal(run, "seq"))
    return (sum(x == "" for r in a["ans"] for x in r), sum(a["ans"][i][pick[i]].strip() == "" for i in range(len(pick))))


# retrieval decision: rule in the code (ratio of log-probabilities) against rule in the paper (ratio of probabilities)
@memo
def ratios(run):
    dec = load(run)["decisions"]
    if not dec:
        raise Missing(run + " decisions")
    lr = np.array([x["logp"]["[Retrieval]"] for x in dec])
    ln = np.array([x["logp"]["[No Retrieval]"] for x in dec])
    lc = np.array([x["logp"].get("[Continue to Use Evidence]", np.nan) for x in dec])
    pr, pn, pc = np.exp(lr), np.exp(ln), np.exp(lc)
    return dict(code=lr / (lr + ln), paper=pr / (pr + pn), paper3=pr / (pr + pn + pc), pr=pr, pn=pn,
                did=np.array([bool(x["do_retrieve"]) for x in dec]))


def shares(run, t):           # (% retrieving under the code rule, under the paper rule, % of questions on which they agree)
    r = ratios(run)
    c, p = r["code"] > t, r["paper"] > t
    return (100 * float(c.mean()), 100 * float(p.mean()), 100 * float((c == p).mean()))


def paper_rule_change(run, t=0.2):
    """Paired change in accuracy if the paper's rule had decided: the run's answer where it retrieves, otherwise
    the answer of the separate no-retrieval run (every run of Table E1 has one); for a run without one, the
    pre-retrieval answer."""
    fb = saved(NORET_ALL[run]) if run in NORET_ALL else rule(run, "pre")
    ref = rule(run, "released")
    return dci(np.where(ratios(run)["paper"] > t, ref, fb), ref)


def table_e1(run):
    r = ratios(run)
    return (shares(run, 0.2)[0], shares(run, 0.2)[1], shares(run, 0.5)[0], shares(run, 0.5)[1],
            100 * float(r["pr"].max()), 100 * float(r["pn"].max()), float(r["code"].min())) + paper_rule_change(run)


def rank_corr(run):
    return spearman(ratios(run)["code"], ratios(run)["paper"])


def pearson(run):
    return float(np.corrcoef(ratios(run)["code"], ratios(run)["paper"])[0, 1])


def top_prob(run):                   # largest probability (%) of either retrieval token on any question
    return 100 * float(max(ratios(run)["pr"].max(), ratios(run)["pn"].max()))


def defect(run, name, base=None):    # (questions whose score changes, change, lower, upper)
    ref = saved(run) if base is None else base
    v = flag(run, name)
    return (int((v != ref).sum()),) + dci(v, ref)


def inside(interval, value):
    return bool(interval[1] <= value <= interval[2])


def touches_zero(x):                 # the interval includes zero, or ends at it at the printed precision
    return bool(x[1] < 0.05 and x[2] > -0.05)


# ------------------------------------------------------------------------------------------------ long form (ASQA)
REFL = r"\[(Relevant|Irrelevant|Utility:\d|Fully supported|Partially supported|No support / Contradictory|Retrieval|No Retrieval|Continue to Use Evidence)\]"


@memo
def lf(cfg):
    """One long-form configuration: per-question vectors from the output file, the per-candidate log and the
    per-question metric files (outputs/README.md)."""
    d_out, d_eval = (os.path.join(OUT, *x.split("/")) for x in LF_DIRS.get(cfg, (LF + "/out", LF + "/eval")))
    try:
        data = json.load(open(os.path.join(d_out, cfg + ".json"), encoding="utf-8"))["data"]
        logs = [json.loads(l) for l in open(os.path.join(d_out, cfg + ".json_log.jsonl"), encoding="utf-8")]
        alce = json.load(open(os.path.join(d_eval, cfg + ".json.alce_items.json")))
        nli = json.load(open(os.path.join(d_eval, cfg + ".json.alce_nli_items.json")))
        score = json.load(open(os.path.join(d_eval, cfg + ".json.score")))
    except FileNotFoundError:
        raise Missing(cfg)
    assert [x["sample_id"] for x in data] == [x["sample_id"] for x in alce["items"]] == [x["sample_id"] for x in nli["items"]]
    r = dict(n=len(data), output=[x["output"] for x in data], toolkit_rouge=score["rougeLsum"],
             str_em=np.array([x["str_em"] for x in alce["items"]]), rouge=np.array([x["rougeLsum"] for x in alce["items"]]),
             rec=np.array([x["citation_rec"] for x in nli["items"]]), prec=np.array([x["citation_prec"] for x in nli["items"]]),
             marks=np.array([len(re.findall(r"\[\d+\]", x["output"])) for x in data], float))
    cands, sel, groups, segments = [], [], [], 0
    for l in logs:
        nodes = {n["node"]: n for n in l["nodes"]}
        path = [n for n in l["best_selections"]["0"] if n not in (None, 0)]
        segments += len(path)
        chosen = nodes[path[0]]
        toks = [t for _, t in chosen["reflection_token_ids"]]
        groups.append(1 + sum(toks.count(t) for t in ("[Continue to Use Evidence]", "[Retrieval]", "[No Retrieval]")))
        sel.append(chosen["ctx_id"])
        cands.append([n for n in l["nodes"] if n["node"] != 0])
    flat = [n for c in cands for n in c]
    r.update(sel=sel, groups=np.array(groups), segments=segments, n_cands=len(flat),
             retrieval_tokens=sum(t == "[Retrieval]" for n in flat for _, t in n["reflection_token_ids"]),
             text_with_token=sum(bool(re.search(REFL, n["raw_text"])) for n in flat),
             utility=np.array([n["utility_score"] for n in flat]),
             score_gap=max(abs(n["final_score"] - (n["relevance_score"] + n["ground_score"] + 0.5 * n["utility_score"])) for n in flat),
             tokens=[[n["reflection_token_ids"] for n in c] for c in cands],
             leftover=sum(bool(re.search(REFL, o)) or "</s>" in o for o in r["output"]))
    return r


@memo
def lf_consistency(cfg):
    """Internal consistency of the files of one long-form configuration, as four largest absolute differences:
    (saved aggregates against the means of the per-question values: length, str_em, str_hit, citation recall and
    precision; the toolkit's .score file against the saved aggregate: length, str_em, str_hit; final score against
    relevance + support + 0.5 x utility over every passage answer of the per-candidate log; relevance and support
    against the released formulas applied to the logged token probabilities)."""
    d_out, d_eval = (os.path.join(OUT, *x.split("/")) for x in LF_DIRS.get(cfg, (LF + "/out", LF + "/eval")))
    try:
        logs = [json.loads(l) for l in open(os.path.join(d_out, cfg + ".json_log.jsonl"), encoding="utf-8")]
        alce = json.load(open(os.path.join(d_eval, cfg + ".json.alce_items.json")))
        nli = json.load(open(os.path.join(d_eval, cfg + ".json.alce_nli_items.json")))
        score = json.load(open(os.path.join(d_eval, cfg + ".json.score")))
    except FileNotFoundError:
        raise Missing(cfg)
    a = max(abs(float(np.mean([x[k] for x in alce["items"]])) - alce["aggregate_alce"][k]) for k in ("length", "str_em", "str_hit"))
    a = max(a, max(abs(float(np.mean([x[k] for x in nli["items"]])) - nli["aggregate"][k]) for k in ("citation_rec", "citation_prec")))
    b = max(abs(score[k] - alce["aggregate_alce"][k]) for k in ("length", "str_em", "str_hit"))
    flat = [n for l in logs for n in l["nodes"] if n["node"] != 0]
    c = max(abs(n["final_score"] - (n["relevance_score"] + n["ground_score"] + 0.5 * n["utility_score"])) for n in flat)
    d = 0.0
    for n in flat:
        rp, sp = n.get("rel_probs") or {}, n.get("grd_probs") or {}
        if rp:
            d = max(d, abs(rp["[Relevant]"] / sum(rp.values()) - n["relevance_score"]))
        if len(sp) == 3:
            d = max(d, abs((sp["[Fully supported]"] + 0.5 * sp["[Partially supported]"]) / sum(sp.values()) - n["ground_score"]))
    return (a, b, c, d)


def lf_ci(cfg, key):
    return ci(lf(cfg)[key] / 100.0)


def lf_d(cfg, key, base=BASE):
    return dci(lf(cfg)[key] / 100.0, lf(base)[key] / 100.0)


def lf_count(cfg, what, base=BASE):
    a, b = lf(cfg), lf(base)
    if what == "output":
        return sum(x != y for x, y in zip(a["output"], b["output"]))
    if what == "passage":
        return sum(x != y for x, y in zip(a["sel"], b["sel"]))
    if what == "tokens":
        return sum(x != y for x, y in zip(a["tokens"], b["tokens"]))
    if what == "str_em":
        return int((a["str_em"] != b["str_em"]).sum())


# ------------------------------------------------------------------------------------------------ evaluation files
def _data_file(name):
    if not DATA_DIR:
        raise NeedsData(name)
    for sub in (os.path.join("selfrag_eval_mirror", "eval_data"), "eval_data", ""):
        p = os.path.join(DATA_DIR, sub, name)
        if os.path.exists(p):
            return open(p, encoding="utf-8", newline="\n")
    for z in (os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")):
        if os.path.exists(z):
            return io.TextIOWrapper(zipfile.ZipFile(z).open("eval_data/" + name), encoding="utf-8", newline="\n")
    raise NeedsData(name)


@memo
def eval_rows(name):
    """Rows of an evaluation file without the passages (ids, gold answers, choice labels)."""
    rows = []
    with _data_file(name) as fh:
        if name.endswith(".json"):
            return [{"id": r.get("sample_id")} for r in json.load(fh)]
        for line in fh:
            r = json.loads(line)
            rows.append({"id": r.get("id"), "gold": [r["answerKey"]] if "answerKey" in r else r["answers"],
                         "labels": r["choices"]["label"] if "choices" in r else None, "n_ctx": len(r["ctxs"])})
    return rows


def content_counts_saved():
    """outputs/tables/content_counts.json, totals: (released baseline answers, of them repeating their question,
    generated texts of the ten runs of Table 2 that repeat their question, passage answers of those runs, of them
    with 60 or more characters of their passage, of those from passages without a retriever identifier, Self-RAG
    run files counted, their texts that repeat their question)."""
    T = json.load(open(os.path.join(ROOT, "outputs", "tables", "content_counts.json"), encoding="utf-8"))["totals"]
    return (T["baseline_answers"], T["baseline_answers_with_question"], T["main_runs_texts_with_question"], T["main_runs_passage_answers"],
            T["main_runs_span_with_identifier"] + T["main_runs_span_without_identifier"], T["main_runs_span_without_identifier"],
            T["selfrag_runs"], T["selfrag_texts_with_question"])


def content_counts_recomputed():
    """With the evaluation files, for the ten runs of Table 2: (generated texts that contain their own question of
    20 or more characters, passage answers, passage answers with 60 or more consecutive characters of their
    passage, of those from a passage without a retriever identifier; the last two for the 7B PopQA run alone)."""
    echo = pa = span = noid = p_span = p_noid = 0
    for run in TEN:
        d = load(run)
        name = d["_export"]["evaluation_file"]
        with _data_file(name) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        if len(rows) != len(d["all_results"]):
            raise Missing("row count of %s" % name)
        for res, row in zip(d["all_results"], rows):
            q = row.get("question") or row.get("claim") or ""
            for k, v in res.items():
                x = v.get("pred") if isinstance(v, dict) else v
                if not isinstance(x, str) or is_withheld(x):
                    continue
                echo += len(q) >= 20 and q in x
                if k.startswith("retrieval_"):
                    c = row["ctxs"][int(k.split("_")[1])]
                    pa += 1
                    if len(x) >= 60 and any(x[i:i + 60] in c["text"] for i in range(len(x) - 59)):
                        span += 1
                        noid += "id" not in c
                        if run == POP7:
                            p_span += 1
                            p_noid += "id" not in c
    return (echo, pa, span, noid, p_span, p_noid)


def _archive():
    for z in ([os.path.join(DATA_DIR, "selfrag_eval_mirror", "eval_data.zip"), os.path.join(DATA_DIR, "eval_data.zip")] if DATA_DIR else []):
        if os.path.exists(z):
            return z
    raise NeedsData("eval_data.zip")


def archive_times():
    """(members, members last modified on 2023-10-18 in universal time, distinct UTC offsets of the machine that
    built the zip in hours, earliest and latest universal time of the data files as HH:MM). The offset is the
    stored local time minus the universal-time extra field (0x5455) of each member."""
    import datetime, struct
    info, day, offs, uts = zipfile.ZipFile(_archive()).infolist(), 0, set(), []
    for i in info:
        ex, p, ut = i.extra, 0, None
        while p + 4 <= len(ex):
            hid, sz = struct.unpack("<HH", ex[p:p + 4])
            if hid == 0x5455 and sz >= 5:
                ut = struct.unpack("<I", ex[p + 5:p + 9])[0]
            p += 4 + sz
        u = datetime.datetime.fromtimestamp(ut, datetime.timezone.utc).replace(tzinfo=None)
        day += u.date() == datetime.date(2023, 10, 18)
        offs.add(round((datetime.datetime(*i.date_time) - u).total_seconds() / 3600))
        if not i.filename.endswith("/"):
            uts.append(u)
    return (len(info), day, tuple(sorted(offs)), min(uts).strftime("%H:%M"), max(uts).strftime("%H:%M"))


def archive_sha256():
    h = hashlib.sha256()
    with open(_archive(), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def golds(name):
    return [r["gold"] for r in eval_rows(name)]


_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
DIGIT = {"1": "A", "2": "B", "3": "C", "4": "D"}


def _norm(s, articles=True):
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    if articles:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _lead(pred):                  # what the released main() does to a prediction before matching
    if pred and pred[0] in "#:":
        pred = pred[1:]
    return "true" if "SUPPORTS" in pred else "false" if "REFUTES" in pred else pred


def m_released(pred, gold):       # case-sensitive substring test
    pred = _lead(pred)
    return int(any(g in pred for g in gold))


def m_strict(pred, gold):         # normalised word-boundary match (an article-only alias is compared with articles kept)
    pred = _lead(pred)
    for g in gold:
        n, art = _norm(g), True
        if not n:
            n, art = _norm(g, False), False
        if n and " " + n + " " in " " + _norm(pred, art) + " ":
            return 1
    return 0


def flags_wrong(run):
    """Recompute from the evaluation file every flag the short-form checks above rely on, and the run's own saved
    metric; return the number of entries that differ from the released file."""
    d = load(run)
    ex, der = d["_export"], d["derived"]
    G = golds(ex["evaluation_file"])
    assert len(G) == len(d["preds"])
    closed, arc = ex["task"] in ("arc_c", "fever"), ex["task"] == "arc_c"
    bad = 0
    for i, (g, pred, q) in enumerate(zip(G, d["preds"], d["all_results"])):
        gm = [DIGIT.get(x, x) for x in g] if arc else g
        bad += m_released(pred, g) != d["metric_results"][i]
        bad += m_strict(pred, g) != der["strict"][i]
        bad += int(any(x.strip() == "" for x in g)) != der["gold_has_empty"][i]
        bad += m_released(pred, [x for x in g if x.strip() != ""]) != der["empty_removed"][i]
        if not arc:
            bad += int(any(0 < len(x.strip()) <= 2 for x in g)) != der["gold_has_short_alias"][i]
            bad += m_released(pred, [x for x in g if not 0 < len(x.strip()) <= 2]) != der["short_removed"][i]
        else:
            bad += int(g[0] in DIGIT) != der["key_is_digit"][i]
            bad += m_released(pred, gm) != der["mapped"][i]
        ans = [clean(p["pred"]) if closed else p["pred"] for p in passages(q)]
        bad += [m_released(a, g) for a in ans] != der["passage_match"][i]
        bad += [m_strict(a, gm) for a in ans] != der["passage_strict"][i]
        if q.get("no_retrieval") is not None:
            bad += m_released(clean(q["no_retrieval"]), g) != der["noret_match"][i]
            bad += m_strict(clean(q["no_retrieval"]), gm) != der["noret_strict"][i]
    return bad


def tqa_subset():   # (7,313-row questions found in the 11,313-row file, of which with the same reference list)
    big = {r["id"]: r["gold"] for r in reversed(eval_rows("triviaqa_test.jsonl"))}
    small = eval_rows("triviaqa_test_w_gs.jsonl")
    return (sum(r["id"] in big for r in small), sum(big.get(r["id"]) == r["gold"] for r in small))


# ------------------------------------------------------------------------------------------------ published counts
def published_counts(run):
    """(smallest, largest) number of correct answers that prints as the published accuracy at one decimal."""
    n, pub = len(saved(run)), PUBLISHED[run]
    ok = [c for c in range(n + 1) if round(100 * c / n + 1e-9, 1) == pub]
    return min(ok), max(ok)


def gap_questions(run):       # our count minus the published count: (the end nearer zero, the end farther from zero)
    ours = int(saved(run).sum())
    lo, hi = published_counts(run)
    return tuple(sorted((ours - hi, ours - lo), key=abs))


def acc(run):
    return 100 * float(saved(run).mean())


# ------------------------------------------------------------------------------------------------ saved tables
TABLES = os.path.join(ROOT, "outputs", "tables")
DSRUN = {("popqa", "7B"): POP7, ("popqa", "7B-noret"): NR_POP, ("popqa", "13B"): POP13, ("tqa_wgs", "7B"): TQW, ("tqa_wgs", "13B"): TQW13,
         ("tqa_full", "7B"): TQF, ("tqa_full", "13B"): TQF13, ("pubhealth", "7B"): PUB7, ("pubhealth", "7B-noret"): NR_PUB, ("pubhealth", "13B"): PUB13,
         ("arc", "7B"): ARC7, ("arc", "7B-noret"): NR_ARC, ("arc", "13B"): ARC13,
         ("popqa", "13B-noret"): NR_POP13, ("pubhealth", "13B-noret"): NR_PUB13, ("arc", "13B-noret"): NR_ARC13,
         ("tqa_full", "7B-noret"): NR_TQ7, ("tqa_full", "13B-noret"): NR_TQ13,
         ("tqa_wgs", "7B-noret"): NR_TQ7 + "#shared", ("tqa_wgs", "13B-noret"): NR_TQ13 + "#shared"}
RULE_OF = {"Released rule": "released", "Relevance only": "rel", "Support only": "sup", "Utility only": "use", "Sequence score only": "seq",
           "Drop relevance": "drop_rel", "Drop support": "drop_sup", "Drop utility": "drop_use",
           "Critique signals only (drop sequence score)": "drop_seq", "Utility weight 0.5": "w05", "First passage": "first",
           "Random passage (expected)": "random", "Oracle passage": "oracle", "Pre-retrieval answer": "pre",
           "Plain plurality vote": "plurality", "Released score, single best passage": "best_single"}
SIGNALS = ("released", "rel", "sup", "use", "seq", "drop_rel", "drop_sup", "drop_use", "drop_seq", "w05")
REPRUN = {"PopQA, 7B, pinned stack on the H100": H_POP, "PubHealth, 7B, pinned stack on the H100": H_PUB, "PopQA, 7B, plain list": A1_POP,
          "TriviaQA, 7B, plain list, shared questions": TQF_SH, "PopQA, 7B, current stack": A2_POP, "PubHealth, 7B, current stack": A2_PUB,
          "PopQA, 7B, current stack, one space after the passage marker": A2_SPACE,
          "PopQA, other checkpoint, README command, where it retrieved": A3_POP_RET, "PopQA, other checkpoint, retrieval forced": A3_POPF,
          "PubHealth, other checkpoint, retrieval forced": A3_PUBF, "PopQA, 7B, _w_gs list (pinned stack, PC)": POP7,
          "PubHealth, 7B (pinned stack, PC)": PUB7, "TriviaQA (7,313), 7B, _w_gs list": TQW,
          "PopQA, other checkpoint, README command": A3_POP, "PubHealth, other checkpoint, README command": A3_PUB}


def table_rows(*path):
    import csv
    p = os.path.join(TABLES, *path)
    if not os.path.exists(p):
        raise Missing("/".join(path))
    with open(p, newline="", encoding="utf-8") as fh:
        return no_repeats(list(csv.DictReader(fh)), "/".join(path))


def no_repeats(rows, name):
    """No saved table has two identical rows, so a repeated row means that another one was lost."""
    if len({tuple(r.items()) for r in rows}) != len(rows):
        raise ValueError("a row occurs twice in " + name)
    return rows


def same_cell(saved_text, value):
    """A cell of a saved table (text, written with six significant digits) against a recomputed value."""
    if value is None:
        return saved_text == ""
    if isinstance(value, (bool, np.bool_)):
        return saved_text == str(bool(value))
    if isinstance(value, str):
        return saved_text == value
    try:
        x = float(saved_text)
    except ValueError:
        return False
    v = float(value)
    if math.isnan(v):
        return math.isnan(x)
    if v == 0 or abs(v) < 1e-300:
        return abs(x) <= 1e-9
    return abs(x - v) <= 0.51 * 10.0 ** (math.floor(math.log10(abs(v))) - 5) + 1e-12      # six significant digits


def compare_table(path, expected):
    """(rows of the saved table, cells compared, cells that differ from the kit's recomputation). `expected` maps a
    row (dict of text cells) to {column: recomputed value}; a row it cannot place counts as one differing cell."""
    rows = table_rows(*path)
    cells = bad = 0
    for r in rows:
        try:
            exp = expected(r)
        except (KeyError, IndexError, ValueError):
            exp = None
        if exp is None:
            cells += 1
            bad += 1
            continue
        for col, v in exp.items():
            cells += 1
            if col not in r or not same_cell(r[col], v):
                bad += 1
                if os.environ.get("VERIFY_DEBUG"):
                    print("    differs: %s | %s | saved %r | recomputed %r" % ("/".join(path), col, r.get(col), v), {k: r[k] for k in list(r)[:3]})
    return (len(rows), cells, bad)


def single(v):
    b = boot(v)
    return dict(n=len(v), acc=100 * float(np.mean(v)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), acc_se=float(b.std(ddof=1)))


def paired(a, b, names=("diff", "dlo", "dhi")):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    bd = boot(d)
    return {names[0]: 100 * float(d.mean()), names[1]: float(np.percentile(bd, 2.5)), names[2]: float(np.percentile(bd, 97.5)),
            "se": float(bd.std(ddof=1)), "mdd": 2.80 * float(bd.std(ddof=1)), "p": pvalue(d), "gained": int((d > 0).sum()), "lost": int((d < 0).sum())}


def contrast_row(a, b):       # the columns of a "contrast" of the tables script
    sa, sb = single(a), single(b)
    out = dict(n=len(a), a=sa["acc"], a_lo=sa["lo"], a_hi=sa["hi"], b=sb["acc"], b_lo=sb["lo"], b_hi=sb["hi"])
    out.update(paired(a, b))
    return out


def selected_empty(run, name):   # questions on which a score-based rule selects an empty answer
    a, s = arrays(run), signal(run, name)
    idx = vote(run, s) if is_closed(run) else best(s)
    return sum(a["ans"][i][idx[i]].strip() == "" for i in range(len(idx)))


def exp_ablation(strict=False, replication=False):
    def f(r):
        run = REPRUN[r["run"]] if replication else DSRUN[(r["dataset"], r["model"])]
        k = RULE_OF[r["rule"]]
        v, ref = rule(run, k, strict), rule(run, "released", strict)
        out = single(v)
        out.update(paired(v, ref))
        if not strict:
            fam = family(run).get(k)
            out["holm_p"] = None if fam is None else fam["holm"]
            out["survives_holm"] = None if fam is None else bool(fam["holm"] < 0.05)
            if replication:
                del out["acc_se"]               # the replication table has no such column
            else:
                out["selects_empty_answer"] = selected_empty(run, k) if k in SIGNALS else None
        return out
    return f


def exp_defects(r):
    run = DSRUN[(r["dataset"], r["model"])]
    key = {"Released metric": None, "Empty gold strings removed": "empty_removed", "One- and two-character aliases removed": "short_removed",
           "Normalised word-boundary match": "strict", "Digit answer keys mapped to letters": "mapped"}[r["variant"]]
    v = saved(run) if key is None else flag(run, key)
    out = single(v)
    out.update(paired(v, saved(run)))
    out["questions_changed"] = int((v != saved(run)).sum())
    return out


def exp_reproduction(r):
    run = DSRUN[(r["dataset"], r["model"])]
    d = load(run)
    out = single(saved(run))
    del out["acc_se"]
    npass = [sum(k.startswith("retrieval_") for k in q) for q in d["all_results"]]
    pub = PUBLISHED.get(run) if not r["model"].endswith("-noret") else None
    out.update(published=pub, saved_metric_mean=100 * float(d["metric_mean"] if "metric_mean" in d else np.mean(d["metric_results"])),
               rescored_equals_saved=len(d["preds"]),      # the rescoring itself is in the checks that need DATA_DIR
               questions_with_retrieval=sum(x > 0 for x in npass), passages_per_question=max(npass),
               published_inside_interval=None if pub is None else bool(out["lo"] <= pub <= out["hi"]))
    return out


def exp_by_index(r):
    run = DSRUN[(r["dataset"], r["model"])]
    C = arrays(run)["C"]
    return {"passage_%d" % k: 100 * float(C[:, k].mean()) for k in range(C.shape[1])}


def exp_determinism(r):
    u, l = {"PopQA": (U_POP, POP7), "ARC-Challenge": (U_ARC, ARC7), "PubHealth": (U_PUB, PUB7)}[r["dataset"]]
    A, Bq = load(u), load(l)
    n = len(A["preds"])
    pa = [(p, q) for i in range(n) for p, q in zip(passages(A["all_results"][i]), passages(Bq["all_results"][i]))]
    return dict(n_unlogged=n, n_logged=len(Bq["preds"]), compared=n, prompts_identical=None, final_answers_identical=n_same(u, l, "final"),
                metric_identical=int((saved(u) == saved(l)).sum()), passages=len(pa), passage_answers_identical=sum(p["pred"] == q["pred"] for p, q in pa),
                passage_scores_identical=sum(p["score"] == q["score"] for p, q in pa), max_abs_score_difference=max(abs(p["score"] - q["score"]) for p, q in pa),
                pre_retrieval_answers_identical=n_same(u, l, "pre"))


def exp_model_size(r):
    a, b = DSRUN[(r["dataset"], "13B")], DSRUN[(r["dataset"], "7B")]
    what = r["comparison"].split(", ", 1)[1]
    if what == "released rule":
        out = contrast_row(saved(a), saved(b))
        out["same_final_answer"] = sum(x == y for x, y in zip(load(a)["preds"], load(b)["preds"]))
        return out
    return contrast_row(rule(a, RULE_OF[what]), rule(b, RULE_OF[what]))


def _lead_clean(t):           # strip_lead(postprocess(text)) of the tables script
    t = clean(t)
    return t[1:] if t and t[0] in "#:" else t


def exp_retrieval_effect(r):
    c = r["comparison"]
    model = "7B"
    if c[:4] in ("7B: ", "13B:"):            # the rows of the other separate no-retrieval runs carry the checkpoint
        model, c = c.split(": ", 1)
    run = DSRUN[(r["dataset"], model)]
    nr = NORET_ALL[run]
    if c.startswith("with retrieval (released rule) minus separate"):
        return contrast_row(saved(run), saved(nr))
    if c.startswith("with retrieval (released rule) minus pre"):
        return contrast_row(saved(run), rule(run, "pre"))
    if c.startswith("pre-retrieval answer minus"):
        out = contrast_row(rule(run, "pre"), saved(nr))
        texts = [q["no_retrieval"] for q in load(run)["all_results"]]
        out["same_answer_text"] = sum(_lead_clean(t) == p for t, p in zip(texts, load(nr)["preds"]))
        out["same_answer_text_without_postprocessing"] = sum(t == p for t, p in zip(texts, load(nr)["preds"]))
        out["bare_prompt_text_identical_across_the_two_files"] = bare_prompt_equal(run)
        return out
    k = {"first passage": "first", "random passage (expected)": "random", "oracle passage": "oracle"}[c.split(" minus ")[0]]
    return contrast_row(rule(run, k), saved(nr))


def pooled_family(ds):
    """The wider family of one dataset: both models' tables, the retrieval effect and the model-size contrast."""
    fam = []
    for model in ("7B", "13B"):
        run = DSRUN.get((ds, model))
        if run is not None:
            fam += [(model + ": " + n, family(run)[n]["p"]) for n in rules_of(run)]
    if ds in ("popqa", "pubhealth", "arc"):       # the 7B retrieval effect of the three datasets, as the tables script defines the family
        fam.append(("retrieval effect", pvalue(saved(DSRUN[(ds, "7B")]) - saved(DSRUN[(ds, "7B-noret")]))))
    if (ds, "13B") in DSRUN:
        fam.append(("13B minus 7B", pvalue(saved(DSRUN[(ds, "13B")]) - saved(DSRUN[(ds, "7B")]))))
    adj = holm([p for _, p in fam])
    return {n: (p, float(a)) for (n, p), a in zip(fam, adj)}


def exp_multiplicity(r):
    if r["model"] == "all":
        f = pooled_family(r["dataset"])
        return dict(comparisons=len(f), nominal_p_below_0_05=sum(p < 0.05 for p, _ in f.values()), survive_holm=sum(a < 0.05 for _, a in f.values()))
    run = DSRUN[(r["dataset"], r["model"])]
    f = family(run)
    return dict(comparisons=len(f), nominal_p_below_0_05=sum(x["p"] < 0.05 for x in f.values()),
                intervals_excluding_zero=sum(x["lo"] > 0 or x["hi"] < 0 for x in f.values()), survive_holm=sum(x["holm"] < 0.05 for x in f.values()))


def tie_vectors(run, s, tol, vote_mode):
    """Correctness under the earlier, the random (expected) and the later tie rule, passages (or answers) within tol tied."""
    a = arrays(run)
    C = a["C"]
    rows = np.arange(len(C))
    if not vote_mode:
        tied = best(s, tol, "all")
        return C[rows, best(s, tol)], np.where(tied, C, 0).sum(1) / tied.sum(1), C[rows, best(s, tol, "last")]
    out = ([], [], [])
    for i, (row, sc) in enumerate(zip(a["ans"], s)):
        tot = {}
        for x, v in zip(row, sc):
            tot[x] = tot.get(x, 0) + float(v)
        top = max(tot.values())
        tied = [x for x in tot if tot[x] >= top - tol]
        c = [C[i, row.index(x)] for x in tied]
        out[0].append(c[0]); out[1].append(float(np.mean(c))); out[2].append(c[-1])
    return tuple(np.array(v) for v in out)


def exp_near_ties(r):
    run = DSRUN[(r["dataset"], r["model"])]
    s = signal(run, "ones" if r["signal"] == "Plain plurality vote" else RULE_OF[r["signal"]])
    e, m, l = tie_vectors(run, s, float(r["tolerance"]), r["aggregation"] == "summed vote")
    out = {}
    for name, v in (("earlier", e), ("random", m), ("later", l)):
        x = single(v)
        out.update({name: x["acc"], name + "_lo": x["lo"], name + "_hi": x["hi"]})
    out["spread"] = out["earlier"] - out["later"]
    out["questions_where_tie_rule_changes_correctness"] = int((e != l).sum())
    return out


def exp_flatness(r):
    run = DSRUN[(r["dataset"], r["model"])]
    s = signal(run, RULE_OF[r["signal"]])
    srt = np.sort(s, axis=1)
    gap = srt[:, -1] - srt[:, -2]
    return dict(n=len(s), mean_within_question_sd=float(np.std(s, axis=1).mean()), top2_exact_tie=int((gap == 0).sum()),
                top2_within_0_001=int((gap < 0.001).sum()), top2_within_0_01=int((gap < 0.01).sum()),
                share_within_0_001=100 * float((gap < 0.001).mean()), share_within_0_01=100 * float((gap < 0.01).mean()))


@memo
def noise_all(run, reps=200):
    """The noise test of the tables script for every score-based rule (open-domain runs): 200 draws, generator
    numpy default_rng(SEED + 1). Returns {rule: accuracies over the draws}."""
    a, pool = arrays(run), noise_pool()
    P = [passages(q) for q in load(run)["all_results"]]
    hs = np.array([[bool(p["has_sup"]) for p in ps] for ps in P])
    hu = np.array([[bool(p["has_use"]) for p in ps] for ps in P])
    rng = np.random.default_rng(SEED + 1)
    rows = np.arange(len(P))
    out = {k: [] for k in SIGNALS}
    for _ in range(reps):
        d = pool[rng.integers(0, len(pool), size=a["score"].shape)]
        rel = _shift(a["rel"], d[..., 0])
        sup = np.where(hs, _shift(a["sup"], d[..., 1]), a["sup"])
        use = np.where(hu, 2 * _shift((a["use"] + 1) / 2, d[..., 2]) - 1, a["use"])
        E = np.exp(a["seq"] + d[..., 3])
        sc = {"released": ((E + rel) + sup) + use, "rel": rel, "sup": sup, "use": use, "seq": E, "drop_rel": E + sup + use,
              "drop_sup": E + rel + use, "drop_use": E + rel + sup, "drop_seq": rel + sup + use, "w05": ((E + rel) + sup) + 0.5 * use}
        for k in SIGNALS:
            out[k].append(100 * float(a["C"][rows, best(sc[k])].mean()))
    return {k: np.array(v) for k, v in out.items()}


def exp_noise(r):
    run = DSRUN[(r["dataset"], r["model"])]
    k = RULE_OF[r["rule"]]
    x, base = noise_all(run)[k], noise_all(run)["released"]
    logged, ref = float(rule(run, k).mean()), float(rule(run, "released").mean())
    return dict(reps=200, pool=len(noise_pool()), acc_as_logged=100 * logged, acc_mean=float(x.mean()), acc_min=float(x.min()), acc_max=float(x.max()),
                acc_sd=float(x.std(ddof=1)), diff_as_logged=100 * (logged - ref), diff_mean=float((x - base).mean()),
                diff_min=float((x - base).min()), diff_max=float((x - base).max()))


def exp_rule_share(r):
    run = DSRUN[(r["dataset"], r["model"])]
    q, t = ratios(run), float(r["threshold"])
    c, p = q["code"] > t, q["paper"] > t
    return dict(n=len(c), code_rule=100 * float(c.mean()), paper_rule=100 * float(p.mean()),
                paper_rule_three_tokens=100 * float((q["paper3"] > t).mean()), agreement=100 * float((c == p).mean()))


def exp_rule_curve(r):
    run = DSRUN[(r["dataset"], r["model"])]
    q, t = ratios(run), float(r["threshold"])
    return dict(code_rule=100 * float((q["code"] > t).mean()), paper_rule=100 * float((q["paper"] > t).mean()))


def exp_rule_accuracy(r):
    run = DSRUN[(r["dataset"], r["model"])]
    dec = ratios(run)[r["rule"]] > float(r["threshold"])
    fb = saved(NORET_ALL[run]) if r["fallback"] == "separate no-retrieval run" else rule(run, "pre")
    ref = rule(run, "released")
    v = np.where(dec, ref, fb)
    s = single(v)
    out = dict(retrieve_share=100 * float(dec.mean()), acc=s["acc"], lo=s["lo"], hi=s["hi"])
    out.update({k: x for k, x in paired(v, ref).items() if k not in ("se", "mdd")})
    return out


def exp_rep_contrast(r):
    out = contrast_row(saved(REPRUN[r["a_run"]]), saved(REPRUN[r["b_run"]]))
    return {k: v for k, v in out.items() if k in ("n", "a", "b", "diff", "dlo", "dhi", "se", "mdd", "p", "gained", "lost")}


def exp_rep_split(r):
    wgs, plainrun = (POP7, A1_POP) if r["dataset"] == "PopQA" else (TQW, TQF_SH)
    m = picked_without_id(wgs)
    if r["subset"] == "elsewhere":
        m = ~m
    return dict(n=int(m.sum()), wgs_list=100 * float(saved(wgs)[m].mean()), plain_list=100 * float(saved(plainrun)[m].mean()))


def exp_rep_retrieval(r):
    q = ratios(REPRUN[r["run"]])
    out = dict(n=len(q["did"]), retrieved=int(q["did"].sum()), retrieved_share=100 * float(q["did"].mean()),
               pearson=float(np.corrcoef(q["code"], q["paper"])[0, 1]))
    for t in (0.0, 0.1, 0.2, 0.5, 0.7):
        out["code_rule_%g" % t] = 100 * float((q["code"] > t).mean())
        out["paper_rule_%g" % t] = 100 * float((q["paper"] > t).mean())
    return out


SAVED_TABLES = [  # file under outputs/tables, rows in the released file, how each row is recomputed
    (("final", "reproduction.csv"), 20, exp_reproduction), (("final", "defects.csv"), 80, exp_defects),
    (("final", "ablation.csv"), 148, exp_ablation()), (("final", "ablation_strict.csv"), 148, exp_ablation(strict=True)),
    (("final", "multiplicity.csv"), 15, exp_multiplicity), (("final", "signal_flatness.csv"), 50, exp_flatness),
    (("final", "near_ties.csv"), 214, exp_near_ties), (("final", "noise.csv"), 60, exp_noise),
    (("final", "rule_share.csv"), 50, exp_rule_share), (("final", "rule_curve.csv"), 1010, exp_rule_curve),
    (("final", "rule_accuracy.csv"), 200, exp_rule_accuracy), (("final", "model_size.csv"), 25, exp_model_size),
    (("final", "retrieval_effect.csv"), 32, exp_retrieval_effect), (("final", "by_index.csv"), 10, exp_by_index),
    (("final", "determinism.csv"), 3, exp_determinism),
    (("replication", "ablation.csv"), 144, exp_ablation(replication=True)), (("replication", "contrasts.csv"), 8, exp_rep_contrast),
    (("replication", "passage_list_split.csv"), 4, exp_rep_split), (("replication", "retrieval.csv"), 10, exp_rep_retrieval)]
N_COLS = {"reproduction.csv": 10, "defects.csv": 14, "final/ablation.csv": 16, "ablation_strict.csv": 13, "multiplicity.csv": None,
          "signal_flatness.csv": 7, "near_ties.csv": 11, "noise.csv": 11, "rule_share.csv": 5, "rule_curve.csv": 2, "rule_accuracy.csv": 10,
          "model_size.csv": None, "retrieval_effect.csv": None, "by_index.csv": None, "determinism.csv": 11,
          "replication/ablation.csv": 15, "contrasts.csv": 11, "passage_list_split.csv": 3, "retrieval.csv": 14}


def saved_table_check(path, rows, fn):
    def run():
        n, cells, bad = compare_table(path, fn)
        return (n, bad)
    return C("saved", "outputs/tables/%s: rows / cells that differ from this kit's recomputation" % "/".join(path), (rows, 0), run)


# ---- the long-form comparison table (Markdown)
def md_tables(*path):
    """{section heading: [row dicts]} of a Markdown file made of '### heading' lines and pipe tables."""
    p = os.path.join(TABLES, *path)
    if not os.path.exists(p):
        raise Missing("/".join(path))
    out, head, cols = {}, None, None
    for line in open(p, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("### "):
            head, cols = line[4:], None
        elif line.startswith("|") and head:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cols is None:
                cols = cells
            elif not set(line) <= set("|-: "):
                out.setdefault(head, []).append(dict(zip(cols, cells)))
    return out


def _nums(text):
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]


def behaviour_rows():
    """Rows of the first table of docs/code_behaviours.md: all, those whose first cell ends with a dagger (established
    by reading fixed text), the others (executed against a stub model), and those whose first cell starts BL."""
    rows = []
    for line in open(os.path.join(ROOT, "docs", "code_behaviours.md"), encoding="utf-8"):
        if line.startswith("## History"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if cells and cells[0] not in ("Where", "") and not set(cells[0]) <= set("-: "):
            rows.append(cells[0])
    dag = sum(c.endswith("\u2020") for c in rows)
    return len(rows), dag, len(rows) - dag, sum(c.startswith("BL") for c in rows)


def rouge_two_calls():
    """(configurations, largest difference) between the ROUGE-L aggregate in the toolkit's saved .score file and
    the one in the saved comparison tables, over the 7B and the 13B table."""
    d = []
    for name in ("compare_full948.md", "compare_full948_13b.md"):
        for r in md_tables("longform", name)["ALCE aggregates from ALCE's functions on the whole file"]:
            c = r["Run"]
            sc = json.load(open(os.path.join(OUT, *LF_DIRS.get(c, (None, LF + "/eval"))[1].split("/"), c + ".json.score")))
            d.append(abs(float(r["rougeLsum"]) - sc["rougeLsum"]))
    return len(d), max(d)


def longform_table(name="compare_full948.md", cfgs=None):
    """(cells compared, cells whose value differs, cells whose interval end differs by more than 0.20) between
    outputs/tables/longform/<name> and this kit: the toolkit's aggregates, the per-run means and the paired
    differences of str_em, ROUGE-L, citation recall and precision and citation marks, and the counts. The first
    configuration is the baseline of the table."""
    T = md_tables("longform", name)
    cfgs = cfgs or (BASE, FIXA, FIXB, FIXAB)
    BASE_ = cfgs[0]
    n = bad = badci = 0
    for r in T["ALCE aggregates from ALCE's functions on the whole file"]:
        c = r["Run"]
        sc = json.load(open(os.path.join(OUT, *LF_DIRS.get(c, (None, LF + "/eval"))[1].split("/"), c + ".json.score")))
        for col, v in (("n", lf(c)["n"]), ("length", sc["length"]), ("str_em", sc["str_em"]), ("str_hit", sc["str_hit"]), ("rougeLsum", sc["rougeLsum"]),
                       ("citation_rec", float(lf(c)["rec"].mean())), ("citation_prec", float(lf(c)["prec"].mean()))):
            n += 1
            # the toolkit's ROUGE-L aggregate has no seed: the saved table (a seeded call) and the saved .score file
            # (the toolkit's own call) differ by up to 0.05 (Appendix E of the paper; the check "two calls" below
            # holds that number); every other aggregate is deterministic
            bad += abs(float(r[col]) - v) > (0.085 if col == "rougeLsum" else 0.00501)
    keymap = {"str_em": ("str_em", 100.0, 0.00501), "ROUGE-L (rougeLsum F1)": ("rouge", 100.0, 0.00501), "Citation recall (ALCE NLI)": ("rec", 100.0, 0.00501),
              "Citation precision (ALCE NLI)": ("prec", 100.0, 0.00501), "Citation marks per answer": ("marks", 1.0, 0.000501)}
    for head, base in (("Per-run means with bootstrap intervals", None), ("Paired differences from the baseline (run minus baseline)", BASE_)):
        for r in T[head]:
            if r["Metric"] not in keymap:
                continue
            k, div, tol = keymap[r["Metric"]]
            for c in cfgs:
                if c not in r:
                    continue
                x = lf(c)[k] / div if base is None else (lf(c)[k] - lf(base)[k]) / div
                m, lo, hi = ci(x) if div == 100.0 else tuple(v / 100 for v in ci(x))
                val, slo, shi = _nums(r[c])[:3]
                n += 3
                bad += abs(val - m) > tol
                badci += (abs(slo - lo) > TLF) + (abs(shi - hi) > TLF)
    for r in T["Counts against the baseline"]:
        what = {"Final output differs at all": "output", "Chosen passage differs": "passage", "str_em differs": "str_em",
                "Any candidate's reflection-token id sequence (with positions) differs": "tokens"}.get(r["Count (of 948 questions)"])
        if what:
            for c in cfgs[1:]:
                n += 1
                bad += int(r[c]) != lf_count(c, what, BASE_)
    for r in T["Retrieval and tree search, per run"]:
        what = {"Questions": "n", "Candidate generations (questions x passages)": "n_cands", "Candidates whose TEXT contains any reflection token": "text_with_token",
                "`[Retrieval]` tokens generated (token ids, all candidates)": "retrieval_tokens",
                "Segments in final answers (tree nodes on the chosen path)": "segments"}.get(r["Quantity"])
        if what:
            for c in cfgs:
                n += 1
                bad += int(r[c]) != lf(c)[what]
    return (n, bad, badci)


def archive_table():
    """Lines of outputs/tables/archive_timestamps.txt that differ from the archive itself (needs DATA_DIR)."""
    import datetime, struct
    p = os.path.join(TABLES, "archive_timestamps.txt")
    lines = [l.rstrip("\n") for l in open(p, encoding="utf-8")]
    want = []
    for i in zipfile.ZipFile(_archive()).infolist():
        ex, q, ut = i.extra, 0, None
        while q + 4 <= len(ex):
            hid, sz = struct.unpack("<HH", ex[q:q + 4])
            if hid == 0x5455 and sz >= 5:
                ut = struct.unpack("<I", ex[q + 5:q + 9])[0]
            q += 4 + sz
        u = datetime.datetime.fromtimestamp(ut, datetime.timezone.utc).replace(tzinfo=None)
        loc = datetime.datetime(*i.date_time)
        want.append("%s | %s | %s | %.1f | %d" % (i.filename, loc.strftime("%Y-%m-%d %H:%M:%S"), u.strftime("%Y-%m-%d %H:%M:%S"),
                                                   (loc - u).total_seconds() / 3600, i.create_system))
    body = lines[1:1 + len(want)]
    # stored local times have a two-second resolution, so the implied offset is compared after rounding to the hour
    norm = lambda l: re.sub(r"\| (-?\d+)\.\d \|", lambda m: "| %s |" % m.group(1), l)
    return (len(body), sum(norm(a) != norm(b) for a, b in zip(body, want)) + abs(len(lines) - 2 - len(want)))


# ---- fixes, decisions, manifest
def fixes_ids():
    """Identifiers in fixes/affected_question_ids.json against the rows flagged in the released runs:
    (TriviaQA 7,313 / TriviaQA 11,313 / ARC-Challenge: identifiers listed, and of them not equal to the flagged rows)."""
    d = json.load(open(os.path.join(ROOT, "fixes", "affected_question_ids.json")))
    out = []
    for name, run, key in (("triviaqa_test_w_gs.jsonl", TQW, "gold_has_empty"), ("triviaqa_test.jsonl", TQF, "gold_has_empty"),
                           ("arc_challenge_processed.jsonl", ARC7, "key_is_digit")):
        want = [i for i, f in zip(load(run)["ids"], load(run)["derived"][key]) if f]
        out += [len(d[name]), int(d[name] != want)]
    return tuple(out) + (len(d),)


def decisions_sum(run):       # a fingerprint of one decisions file: entries, retrieved, sums of the three log-probabilities
    dec = load(run)["decisions"]
    s = [sum(x["logp"].get(k, 0.0) for x in dec) for k in ("[Retrieval]", "[No Retrieval]", "[Continue to Use Evidence]")]
    return (len(dec), sum(bool(x["do_retrieve"]) for x in dec)) + tuple(round(v, 6) for v in s)


def decisions_equal(a, b):    # entries of two decisions files that are identical (log-probabilities and decision)
    A, Bq = load(a)["decisions"], load(b)["decisions"]
    return sum(x == y for x, y in zip(A, Bq)) if len(A) == len(Bq) else -1


def manifest():
    """(files listed in MANIFEST.sha256, listed files that are missing or whose SHA-256 differs, files under
    outputs/ and fixes/ and directly in data/ that are not listed)."""
    listed = {}
    for line in open(os.path.join(ROOT, "MANIFEST.sha256"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            h, name = line.split(None, 1)
            listed[name.strip()] = h
    bad = 0
    for name, h in listed.items():
        p = os.path.join(ROOT, *name.split("/"))
        if not os.path.exists(p):
            bad += 1
            continue
        s = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                s.update(b)
        bad += s.hexdigest() != h
    extra = 0
    for top in ("outputs", "fixes", "data"):
        for dp, ds, fs in os.walk(os.path.join(ROOT, top)):
            if top == "data":
                ds[:] = []     # data/ holds checksum files only; a download made under it (docs/reproducing.md, "Data") is not ours
            for f in fs:
                rel = os.path.relpath(os.path.join(dp, f), ROOT).replace(os.sep, "/")
                extra += rel not in listed and not f.startswith(".")
    return (len(listed), bad, extra)


# ------------------------------------------------------------------------------------------------ further analyses, part 1
def jload(*path):
    p = os.path.join(TABLES, *path)
    if not os.path.exists(p):
        raise Missing("/".join(path))
    return json.load(open(p, encoding="utf-8"))


F3_RUNS = {"PubHealth": {"released 7B": (PUB7, NR_PUB), "released 13B": (PUB13, None), "other checkpoint (Llama-3 8B)": (A3_PUB, None)},
           "PopQA": {"released 7B": (POP7, NR_POP), "released 13B": (POP13, None), "other checkpoint (Llama-3 8B)": (A3_POP, None)}}
F3_THR = (0.0, 0.1, 0.5, 0.7)


def fig3c_from_coordinates():
    """The saved reading of the original Figure 3c against a recomputation from the tick and vertex coordinates saved
    beside it (linear axes; the tick labels are those printed in the figure): largest difference in retrieval
    frequency, largest difference in normalised accuracy (every reading of the left axis), and the largest
    unevenness of the spacing of any axis's ticks, in drawing units (the ticks are about 33 to 55 units apart)."""
    panels = jload("fig3c", "selfrag_fig3c_published.json")["panels"]
    labels = {"PubHealth": ((0.0, 1.0), {"step_0.005": (0.985, 1.0), "step_0.00667": (0.98, 1.0)}), "PopQA": ((0.25, 1.0), {"as_printed": (0.6, 1.0)})}
    at = lambda y, ticks, ends: ends[0] + (y - ticks[0]) / (ticks[-1] - ticks[0]) * (ends[1] - ends[0])
    gf = ga = gt = 0.0
    for name, q in panels.items():
        fl, al = labels[name]
        gf = max(gf, max(abs(round(at(y, q["right_ticks"], fl), 4) - v) for y, v in zip(q["frequency_vertices_y"], q["frequency"])))
        for k, ends in al.items():
            ga = max(ga, max(abs(round(at(y, q["left_ticks"], ends), 4) - v) for y, v in zip(q["accuracy_vertices_y"], q["normalised_accuracy"][k])))
        for ticks in (q["x_ticks"], q["left_ticks"], q["right_ticks"]):
            steps = [b - a for a, b in zip(ticks, ticks[1:])]
            gt = max(gt, max(steps) - min(steps))
    return (gf, ga, gt)


def fig3c_share(run, which):  # % of questions that retrieve at thresholds 0, 0.1, 0.5 and 0.7
    return tuple(100 * float((ratios(run)[which] > t).mean()) for t in F3_THR)


def fig3c_accuracy(run, nr, which):   # accuracy relative to threshold 0, with the fallback answer where a rule does not retrieve
    fb = saved(nr) if nr else rule(run, "pre")
    a = [float(np.where(ratios(run)[which] > t, saved(run), fb).mean()) for t in F3_THR]
    return tuple(x / a[0] for x in a)


def fig3c_table():
    """Numbers of outputs/tables/fig3c/selfrag_fig3c_compare.json (shares, counts, largest gap to the published
    curve, accuracy estimates) that differ from this kit's recomputation: (numbers compared, numbers that differ)."""
    J = jload("fig3c", "selfrag_fig3c_compare.json")
    pub = jload("fig3c", "selfrag_fig3c_published.json")["panels"]
    n = bad = 0
    for ds, runs in F3_RUNS.items():
        for lab, (run, nr) in runs.items():
            e = J["runs"][ds][lab]
            exp = {"n": len(saved(run)), "retrieved_at_0.2_in_the_run": int(ratios(run)["did"].sum())}
            for which in ("code", "paper"):
                sh = fig3c_share(run, which)
                exp[which + "_rule_share"] = [round(x, 2) for x in sh]
                exp[which + "_rule_count"] = [int((ratios(run)[which] > t).sum()) for t in F3_THR]
                exp[which + "_rule_max_gap_to_published"] = round(max(abs(a - 100 * b) for a, b in zip(sh, pub[ds]["frequency"])), 2)
                if ratios(run)["did"].all():
                    fb = saved(nr) if nr else rule(run, "pre")
                    a = [float(np.where(ratios(run)[which] > t, saved(run), fb).mean()) for t in F3_THR]
                    exp[which + "_rule_accuracy"] = [round(100 * x, 2) for x in a]
                    exp[which + "_rule_normalised_accuracy"] = [round(x / a[0], 4) for x in a]
            keys = set(exp) | {k for k in e if k not in ("run", "fallback")}
            for k in keys:
                got, want = e.get(k), exp.get(k)
                got, want = (got if isinstance(got, list) else [got]), (want if isinstance(want, list) else [want])
                n += max(len(got), len(want))
                bad += sum(1 for x, y in zip(got, want) if x is None or y is None or abs(x - y) > 1e-9) + abs(len(got) - len(want))
    for ds in F3_RUNS:
        for k in ("frequency", "normalised_accuracy"):
            n += 1
            bad += J["published"][ds][k] != pub[ds][k]
    return (n, bad)


RET3 = ["[Retrieval]", "[No Retrieval]", "[Continue to Use Evidence]"]
REFL_ALL = RET3 + ["[Relevant]", "[Irrelevant]", "[Fully supported]", "[Partially supported]", "[No support / Contradictory]",
                   "[Utility:1]", "[Utility:2]", "[Utility:3]", "[Utility:4]", "[Utility:5]"]
REFL_RE = re.compile("|".join(re.escape(t) for t in REFL_ALL))
TP_RUNS = {"PopQA, released 7B, current stack": A2_POP, "PubHealth, released 7B, current stack": A2_PUB,
           "PopQA, released 7B, pinned stack": POP7, "PubHealth, released 7B, pinned stack": PUB7,
           "PopQA, other checkpoint (Llama-3 8B), current stack": A3_POP, "PubHealth, other checkpoint (Llama-3 8B), current stack": A3_PUB}


@memo
def token_position(run):
    """Counts on the pre-retrieval answers of one run (the whole generated text unless stated)."""
    T = [q["no_retrieval"] for q in load(run)["all_results"]]
    first = [REFL_RE.search(t) for t in T]
    pos = [t.find("[Retrieval]") for t in T]
    hard = np.array(["[Retrieval]" in t for t in T])                     # the test of issue 40's correction: the whole generated text
    cut = np.array(["[Retrieval]" in t.split("\n\n")[0] for t in T])     # the same after a cut at the first blank line (not what the script does; kept as a check of the saved table)
    r = dict(n=len(T), hard_cut=int(cut.sum()), hard_cut_share=100 * float(cut.mean()), any_token=sum(m is not None for m in first), begin_retrieval=sum(t.lstrip().startswith(tuple(RET3)) for t in T),
             begin_any=sum(m is not None and t[:m.start()].strip() == "" for t, m in zip(T, first)), contain=sum(p >= 0 for p in pos),
             contain_after_text=sum(p >= 0 and t[:p].strip() != "" for t, p in zip(T, pos)),
             retrieval_is_first_token=sum(m is not None and m.group(0) == "[Retrieval]" for m in first),
             utility5_is_first_token=sum(m is not None and m.group(0) == "[Utility:5]" for m in first),
             hard=int(hard.sum()), hard_share=100 * float(hard.mean()))
    d = load(run)
    if all("retrieval_0" in q for q in d["all_results"]) and d["derived"]["noret_match"][0] is not None:
        ret, pre = saved(run), flag(run, "noret_match")
        r.update(acc_always=100 * float(ret.mean()), acc_pre=100 * float(pre.mean()), acc_hard=100 * float(np.where(hard, ret, pre).mean()),
                 acc_hard_cut=100 * float(np.where(cut, ret, pre).mean()))
    return r


def _plain_pre(t):
    return " ".join(REFL_RE.sub("", t).replace("<paragraph>", "").replace("</paragraph>", "").replace("</s>", "").split())


def pre_same_as_pinned(new, pinned):
    return sum(_plain_pre(a["no_retrieval"]) == _plain_pre(b["no_retrieval"]) for a, b in zip(load(new)["all_results"], load(pinned)["all_results"]))


def token_position_table():
    """Numbers of outputs/tables/token_position/selfrag_token_position.json that this kit recomputes and that differ:
    (numbers compared, numbers that differ)."""
    J = jload("token_position", "selfrag_token_position.json")
    n = bad = 0
    for lab, run in TP_RUNS.items():
        e, r = J[lab], token_position(run)
        f = e["full_text"]
        pairs = [(e["n"], r["n"]), (f["answers_with_any_reflection_token"], r["any_token"]), (f["begin_with_a_retrieval_token"], r["begin_retrieval"]),
                 (f["begin_with_any_reflection_token"], r["begin_any"]), (f["contain_[Retrieval]"], r["contain"]),
                 (f["contain_[Retrieval]_after_answer_text"], r["contain_after_text"]),
                 (f["first_reflection_token"].get("[Retrieval]", 0), r["retrieval_is_first_token"]),
                 (f["first_reflection_token"].get("[Utility:5]", 0), r["utility5_is_first_token"]),
                 (sum(f["first_reflection_token"].values()), r["n"]), (e["first_paragraph"]["contain_[Retrieval]"], r["hard_cut"]),
                 (e["hard_constraint_count_with_blank_line_cut"], r["hard_cut"]),
                 (e["hard_constraint_count"], r["hard"]), (e["hard_constraint_share_percent"], round(r["hard_share"], 2))]
        if "acc_hard" in r:
            a = e["accuracy_percent"]
            pairs += [(a["always_retrieve_(the run)"], round(r["acc_always"], 2)), (a["pre_retrieval_answer_only"], round(r["acc_pre"], 2)),
                      (a["hard_constraint_estimate"], round(r["acc_hard"], 2))]
        if "pre_retrieval_answers_same_text_as_pinned_stack" in e:
            pairs.append((e["pre_retrieval_answers_same_text_as_pinned_stack"], pre_same_as_pinned(run, POP7 if "PopQA" in lab else PUB7)))
        n += len(pairs)
        bad += sum(abs(x - y) > 1e-9 for x, y in pairs)
    return (n, bad)


def trace():
    return jload("triviaqa_reference_trace.json")


TRACE_RUN = {"TriviaQA (7,313), 7B": TQW, "TriviaQA (11,313), 7B": TQF, "TriviaQA (7,313), 13B": TQW13, "TriviaQA (11,313), 13B": TQF13}


def trace_against_runs():
    """Numbers of outputs/tables/triviaqa_reference_trace.json that this kit can recompute from the released runs and
    that differ: the rows with an empty reference (identifiers, both files), and per run the released accuracy, the
    accuracy with empty references removed and the questions that change."""
    J = trace()
    n = bad = 0
    for name, run in (("triviaqa_test.jsonl", TQF), ("triviaqa_test_w_gs.jsonl", TQW)):
        want = sorted(i for i, f in zip(load(run)["ids"], load(run)["derived"]["gold_has_empty"]) if f)
        f = J["files"][name]
        n += 4
        bad += (sorted(f["rows_with_empty_reference_detail"]) != want) + (f["rows_with_empty_reference"] != len(want)) + (f["rows"] != len(load(run)["ids"]))
        bad += sum(f["empty_by_answer_type"].values()) != len(want)
    for lab, run in TRACE_RUN.items():
        e = J["rescoring"][lab]
        pairs = [(e["questions"], len(saved(run))), (e["accuracy_released"], round(acc(run), 3)),
                 (e["accuracy_empty_removed"], round(100 * float(flag(run, "empty_removed").mean()), 3)),
                 (e["questions_changed_by_removing_empty"], defect(run, "empty_removed")[0])]
        n += len(pairs)
        bad += sum(abs(x - y) > 1e-9 for x, y in pairs)
    return (n, bad)


def third_party():
    return jload("third_party", "third_party_checks.json")


def listing_lfs_matches(repo):
    """Files of a saved Hugging Face listing whose LFS SHA-256 equals a member of the evaluation archive
    (data/EVAL_FILES.sha256). Small files, which the listing identifies by git blob id only, need DATA_DIR."""
    want = set()
    for line in open(os.path.join(ROOT, "data", "EVAL_FILES.sha256"), encoding="utf-8"):
        m = re.match(r"([0-9a-f]{64})\s+eval_data/", line)
        if m:
            want.add(m.group(1))
    L = jload("third_party", "hf_listing_%s.json" % repo.replace("/", "_"))
    return sum(f.get("lfs_sha256") in want for f in L["files"])


def listing_all_matches(repo):   # the same with DATA_DIR: also the small files, by git blob id of the archive's members
    z = zipfile.ZipFile(_archive())
    ids_ = set()
    for i in z.infolist():
        if not i.filename.endswith("/"):
            b = z.read(i.filename)
            ids_.add(hashlib.sha256(b).hexdigest())
            ids_.add(hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest())
    L = jload("third_party", "hf_listing_%s.json" % repo.replace("/", "_"))
    return sum((f.get("lfs_sha256") or f.get("blob_id")) in ids_ for f in L["files"])


def release_files(names):      # how many of the named files exist in this repository
    return sum(os.path.isfile(os.path.join(ROOT, *n.split("/"))) for n in names)


def frozen(name, package):     # the version of a package in a released package list (env/<name>)
    for line in open(os.path.join(ROOT, "env", name), encoding="utf-8"):
        if line.strip().lower().startswith(package.lower() + "=="):
            return line.strip().split("==", 1)[1].split("+")[0]
    return None


def tokenizer_records():
    """outputs/tables/tokenizer/tokenizer_comparison.json: the two tokenizer records of Section 9 without token ids
    (written by analysis/selfrag_tokenizer_records.py from records that are not redistributed)."""
    return jload("tokenizer", "tokenizer_comparison.json")



# ------------------------------------------------------------------------------------------------ further analyses, part 2


def paper_rule_change_with(run, fallback, t=0.2):
    ref = rule(run, "released")
    return dci(np.where(ratios(run)["paper"] > t, ref, fallback), ref)


def implied_gap(run):         # ours minus the count the printed value implies (the end nearer zero), in points
    return 100.0 * gap_questions(run)[0] / len(saved(run))


def tolerance_row(run, implied=False):   # Table J1: (gap, within 0.25, within 0.5, within 1.0), from the unrounded accuracy
    g = implied_gap(run) if implied else gap(run)
    return (g,) + tuple(bool(abs(g) <= t) for t in (0.25, 0.5, 1.0))


def reproduced_count(runs, tol, implied=()):
    return sum(abs(implied_gap(r) if r in implied else gap(r)) <= tol for r in runs)


def asqa_gap(cfg, key, swapped=False):   # ours minus published; swapped: our precision against the published recall and the reverse
    pub = PUB_ASQA_13B if cfg in (B13, B13K) else PUB_ASQA
    return lf_ci(cfg, key)[0] - pub[{"prec": "rec", "rec": "prec"}[key] if swapped else key]


J2_CELLS = (("str_em", False), ("rouge", False), ("prec", False), ("rec", False), ("prec", True), ("rec", True))


def asqa_row(cfg):            # Table J2: six cells, each (difference, within 0.5, within 1.0, within 2.0)
    out = ()
    for key, sw in J2_CELLS:
        d = asqa_gap(cfg, key, sw)
        out += (d, bool(abs(d) <= 0.5), bool(abs(d) <= 1.0), bool(abs(d) <= 2.0))
    return out


def run_diff(a, b):
    """Two runs of the same file, raw strings: (final answers that differ, passage answers that differ, passage scores
    that are not exactly equal, passage answers in all, questions whose saved score differs)."""
    A, Bq = load(a), load(b)
    pa = [(p, q) for x, y in zip(A["all_results"], Bq["all_results"]) for p, q in zip(passages(x), passages(y))]
    return (sum(x != y for x, y in zip(A["preds"], Bq["preds"])), sum(p["pred"] != q["pred"] for p, q in pa),
            sum(p["score"] != q["score"] for p, q in pa), len(pa), int((saved(a) != saved(b)).sum()))


def log_text(name):
    p = os.path.join(ROOT, "outputs", "logs", name)
    if not os.path.exists(p):
        raise Missing(name)
    return open(p, encoding="utf-8", errors="replace").read()


def log_blocks(name):         # the cache size the engine reports at start
    return int(re.search(r"# GPU blocks: (\d+)", log_text(name)).group(1))


def log_minutes(name):        # elapsed time of the last progress line of a condensed short-form log, in minutes
    m = re.findall(r"\d+it \[(?:(\d+):)?(\d+):(\d+)", log_text(name))
    h, mi, sec = m[-1]
    return (int(h or 0) * 3600 + int(mi) * 60 + int(sec)) / 60.0


SHORT_LOGS = (["arc_c_13b.log", "arc_c_noret.log", "popqa_13b.log", "pubhealth_13b.log", "pubhealth_noret.log",
               "replication13b_arm2_pubhealth_13b_new.log", "replication13b_noret_pubhealth_13b_noret.log"]
              + ["replication13b_control_pinned_%s_pubhealth_13b_pinned.log" % g for g in ("h100", "a100", "l40s")]
              + ["%s_%d.log" % (p, k) for p in ("trivia", "tqfull", "tq13b", "tqfull13b") for k in range(5)]
              + ["extra_controls_%s.log" % n for n in ("popqa_13b_noret", "arc_13b_noret", "pubhealth_13b_defaultmem", "pubhealth_13b_ws2_envyml", "pubhealth_13b_1gpu_envyml")]
              + ["extra_controls_%s_%d.log" % (p, k) for p in ("tq7b_noret", "tq13b_noret") for k in range(5)])


def status_minutes(name, run):   # minutes between the last "start" line and the "exit=0" line of one run in a status file
    t = log_text(name)
    a = re.findall(r"(?m)^%s start (\d+):(\d+):(\d+)" % re.escape(run), t)[-1]
    b = re.search(r"(?m)^%s exit=0 (\d+):(\d+):(\d+)" % re.escape(run), t).groups()
    sec = lambda x: int(x[0]) * 3600 + int(x[1]) * 60 + int(x[2])
    return (sec(b) - sec(a)) / 60.0


def answers_differ(run):      # (questions whose pre-retrieval answer, cleaned as the script cleans a no-retrieval answer, is not the answer of the separate no-retrieval run, questions)
    A, Bq = load(run), load(NORET_ALL[run])
    return (sum(_lead_clean(q["no_retrieval"]) != p for q, p in zip(A["all_results"], Bq["preds"])), len(Bq["preds"]))


def lf_noret_text(cfg):       # long-form log: (passage answers in which the model generated [No Retrieval], of them the script took its text branch, of them it rewrote the text to [Retrieval])
    d_out = os.path.join(OUT, *LF_DIRS.get(cfg, (LF + "/out", LF + "/eval"))[0].split("/"))
    nodes = [n for l in open(os.path.join(d_out, cfg + ".json_log.jsonl"), encoding="utf-8") for n in json.loads(l)["nodes"][1:]]
    return (sum(any(t == "[No Retrieval]" for _, t in n["reflection_token_ids"]) for n in nodes), sum(bool(n.get("noret_text_branch")) for n in nodes),
            sum(any(v is True for v in (n.get("noret_remap") or {}).values()) for n in nodes))


def rhs_over_pr(run):         # code's rule at 0.2 retrieves when p_R < p_N ** 0.25: that bound divided by p_R, per question
    r = ratios(run)
    return r["pn"] ** 0.25 / r["pr"]


def lf_unmodified():          # rows of the unmodified script's output file against the first rows of the logging copy's released-behaviour output
    u = json.load(open(os.path.join(OUT, *EXC.split("/")[:-1], "run7_asqa100_7b_unmodified", LF_UNMOD + ".json"), encoding="utf-8"))["data"]
    b = json.load(open(os.path.join(OUT, *LF.split("/"), "out", BASE + ".json"), encoding="utf-8"))["data"][:len(u)]
    return (len(u), sum(x["sample_id"] == y["sample_id"] for x, y in zip(u, b)), sum(x["output"] == y["output"] for x, y in zip(u, b)),
            sum(x["intermediate"] == y["intermediate"] for x, y in zip(u, b)),
            sum([d.get("id") for d in x["docs"]] == [d.get("id") for d in y["docs"]] for x, y in zip(u, b)))


# ---- the public files of official issue 4 (Section 4.2, Appendix E); the files themselves are not redistributed
I4_FILES = {"author_side": "author_side.json", "reproduction_side": "reproduction_side.json", "first_reporter": "first_reporter_output_20231025.json"}
I4_OURS = {"released behaviour": BASE, "special tokens kept": FIXB, "utility loop corrected": FIXA, "both": FIXAB}
I4_POSTED = dict(length=29.829113924050635, str_em=29.957805907172997, str_hit=8.544303797468354)   # issue 4, 2023-11-08 (typed in)
I4_REPORTED_STR_EM = 30.05098452883263                                                               # issue 4, opening post (typed in)


def issue4():
    return jload("issue4", "selfrag_issue4_diff.json")


@memo
def issue4_side(k):
    p = os.path.join(DATA_DIR or "", "issue4_diff", I4_FILES[k])
    if not DATA_DIR or not os.path.exists(p):
        raise NeedsData("issue4_diff/" + I4_FILES[k])
    return json.load(open(p, encoding="utf-8"))["data"]


@memo
def issue4_ours(cfg):
    return json.load(open(os.path.join(OUT, *LF.split("/"), "out", cfg + ".json"), encoding="utf-8"))["data"]


def _i4_norm(t):              # normalize_answer of the scoring toolkit
    t = "".join(ch for ch in t.lower() if ch not in _PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", t).split())


def _i4_nocite(t):            # remove_citations of the scoring toolkit
    return re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", t)).replace(" |", "").replace("]", "")


def _i4_metrics(data):        # length, str_em, str_hit as the toolkit's eval.py computes them
    L, em, hit = [], [], []
    for it in data:
        out = _i4_nocite(it["output"].strip().split("\n")[0].replace("<|im_end|>", ""))
        ctx = _i4_norm(out)
        loc = [any(_i4_norm(a) in ctx for a in qa["short_answers"]) for qa in it["qa_pairs"]]
        L.append(len(out.split()))
        em.append(sum(loc) / len(loc))
        hit.append(int(all(loc)))
    n = len(data)
    return (sum(L) / n, 100 * sum(em) / n, 100 * sum(hit) / n)


def _i4_ptexts(it):           # the saved passage answers: the intermediate list without its bare retrieval marker
    v = it.get("intermediate")
    v = v if isinstance(v, list) else [v]
    return [t for t in v if isinstance(t, str) and t.strip() not in ("[Retrieval]", "[No Retrieval]")]


def _i4_marks(t):
    return len(re.findall(r"\[\d+\]", t))


def _i4_inter(it):
    v = it.get("intermediate")
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def issue4_recompute():
    """With the three downloaded files under DATA_DIR/issue4_diff: (numbers of the saved table recomputed here,
    numbers that differ, downloaded files whose SHA-256 equals data/ISSUE4_FILES.sha256)."""
    J, pairs = issue4(), []
    want = {l.split()[1].split("/")[-1]: l.split()[0] for l in open(os.path.join(ROOT, "data", "ISSUE4_FILES.sha256"), encoding="utf-8")
            if l.strip() and not l.startswith("#")}
    ok = 0
    for k, name in I4_FILES.items():
        d, e = issue4_side(k), J[k]
        m, marks = _i4_metrics(d), [_i4_marks(it["output"]) for it in d]
        pairs += [(e["length"], m[0]), (e["str_em"], m[1]), (e["str_hit"], m[2]), (e["n"], len(d)),
                  (e["intermediate_with_reflection_token_text"], sum(any(re.search(REFL, t) for t in _i4_ptexts(it)) for it in d)),
                  (e["citation_marks_per_answer"], sum(marks) / len(marks)), (e["answers_with_exactly_one_mark"], sum(x == 1 for x in marks))]
        h = hashlib.sha256(open(os.path.join(DATA_DIR, "issue4_diff", name), "rb").read()).hexdigest()
        ok += h == want[name] == J["sources"][name]["sha256"]
    for lab, cfg in I4_OURS.items():
        a = issue4_ours(cfg)
        for k in I4_FILES:
            b, c = issue4_side(k), J["comparisons"]["ours (%s) vs %s" % (lab, k)]
            assert [str(x["sample_id"]) for x in a] == [str(x["sample_id"]) for x in b]
            pairs += [(c["same_output"], sum(x["output"] == y["output"] for x, y in zip(a, b))),
                      (c["same_intermediate"], sum(_i4_inter(x) == _i4_inter(y) for x, y in zip(a, b))),
                      (c["same_number_of_marks"], sum(_i4_marks(x["output"]) == _i4_marks(y["output"]) for x, y in zip(a, b))),
                      (c["one_output_is_the_other_plus_a_leading_fragment"],
                       sum(x["output"] != y["output"] and (x["output"].endswith(y["output"]) or y["output"].endswith(x["output"])) for x, y in zip(a, b)))]
    # where our tokens-kept run differs from the "author" side: is that side's passage answer one of our candidates?
    a, b = issue4_ours(FIXB), issue4_side("author_side")
    logs = [json.loads(l) for l in open(os.path.join(OUT, *LF.split("/"), "out", FIXB + ".json_log.jsonl"), encoding="utf-8")]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x["output"] != y["output"]]
    other = sum(_i4_ptexts(b[i])[0] in [n.get("raw_text") for n in logs[i]["nodes"] if n["node"] != 0] for i in diff)
    e = J["tokens_kept_vs_author_side_differences"]
    pairs += [(e["questions"], len(diff)), (e["author_text_is_another_candidate_of_ours"], other), (e["author_text_is_none_of_our_candidates"], len(diff) - other)]
    return (len(pairs), sum(abs(x - y) > 1e-9 for x, y in pairs), ok)


# ------------------------------------------------------------------------------------------------ the checks
class PENDING:
    """Stated value of a check for a result the paper does not report yet."""


# ------------------------------------------------------------------------------------------------ Llama-2 baselines
# Section 8 and Appendix L. The baseline runs are released one file per cell (a model, with or without retrieval,
# on one evaluation file, in one configuration), with every seed of the cell inside (analysis/export_baselines.py).
BL_DIR = os.path.join(OUT, "baselines")
BL_FILES = ("popqa", "tqa7313", "tqa11313", "pubhealth", "arc")
BL_EVAL = {"popqa": "popqa_longtail_w_gs.jsonl", "tqa7313": "triviaqa_test_w_gs.jsonl", "tqa11313": "triviaqa_test.jsonl",
           "pubhealth": "health_claims_processed.jsonl", "arc": "arc_challenge_processed.jsonl"}
BL_OPEN = ("popqa", "tqa7313", "tqa11313")
BL_MODELS, BL_MODES = ("llama2-7b", "llama2-13b", "llama2-13b-chat"), ("noret", "ret")
BL_ROWS = [(m, mode) for mode in BL_MODES for m in BL_MODELS]          # without retrieval, then with
README_CFG, SECOND_CFG, BATCH_CFG = "readme_configuration", "second_configuration", "batch_size_check"
# Table 2 of the original paper: PopQA, TriviaQA (one column), PubHealth, ARC-Challenge (typed in)
BL_PUBLISHED = {("llama2-7b", "noret"): (14.7, 30.5, 34.2, 21.8), ("llama2-13b", "noret"): (14.7, 38.5, 29.4, 29.4),
                ("llama2-13b-chat", "noret"): (20.0, 59.3, 49.4, 38.4), ("llama2-7b", "ret"): (38.2, 42.5, 30.0, 48.0),
                ("llama2-13b", "ret"): (45.7, 47.0, 30.2, 26.0), ("llama2-13b-chat", "ret"): (51.8, 59.8, 52.1, 37.9)}
BL_PUBLISHED_SR = {"7B": (54.9, 66.4, 72.4, 67.3), "13B": (55.8, 69.3, 74.5, 73.1)}
BL_COLUMN = {"popqa": 0, "tqa7313": 1, "tqa11313": 1, "pubhealth": 2, "arc": 3}
BL_SR = {("7B", "popqa"): POP7, ("13B", "popqa"): POP13, ("7B", "tqa7313"): TQW, ("13B", "tqa7313"): TQW13, ("7B", "tqa11313"): TQF,
         ("13B", "tqa11313"): TQF13, ("7B", "pubhealth"): PUB7, ("13B", "pubhealth"): PUB13, ("7B", "arc"): ARC7, ("13B", "arc"): ARC13}
BL_VARIANTS = {"popqa": ("case_ignored",), "tqa7313": ("empty_removed", "case_ignored"), "tqa11313": ("empty_removed", "case_ignored"),
               "pubhealth": ("lowercased",), "arc": ("mapped",)}


@memo
def bl_cell(config, name):
    p = os.path.join(BL_DIR, config, name + ".json.gz")
    if not os.path.exists(p):
        raise Missing("baselines/%s/%s" % (config, name))
    return json.load(gzip.open(p, "rt", encoding="utf-8"))


def bl_has(config, m, mode, f):
    return os.path.exists(os.path.join(BL_DIR, config, "%s_%s_%s.json.gz" % (m, mode, f)))


def bl_seeds(c):
    return [k for k in ("seed0", "seed1", "seed2") if k in c["runs"]]


def bl_vec(c, scoring="script"):
    """(seeds, questions) array of 0/1 scores of one cell: the script's saved score, or one of the derived flags."""
    return np.array([c["runs"][s]["metric_results"] if scoring == "script" else c["runs"][s]["derived"][scoring] for s in bl_seeds(c)], float)


@memo
def bl_sr(size, f, scoring):
    """Per-question score of our Self-RAG run under the same scoring."""
    run = BL_SR[(size, f)]
    if scoring == "script":
        return saved(run)
    if scoring in ("empty_removed", "mapped"):
        return flag(run, scoring)
    if scoring == "case_ignored":
        p = os.path.join(BL_DIR, "selfrag_case_ignored.json.gz")
        if not os.path.exists(p):
            raise Missing("baselines/selfrag_case_ignored")
        return np.array(json.load(gzip.open(p, "rt", encoding="utf-8"))["%s|%s" % (size, f)]["case_ignored"], float)
    assert all(p == p.lower() for p in load(run)["preds"])          # lowercased: Self-RAG's PubHealth answers are lower-case labels
    return saved(run)


def ci_many(X):
    """(mean, lower, upper) in percent for each row of X; the resamples of ci(), one matrix product for all rows."""
    X = np.asarray(X, float)
    n = X.shape[1]
    Cn = counts(n)
    tot = np.empty((B, X.shape[0]))
    for s in range(0, B, 250):
        tot[s:s + 250] = Cn[s:s + 250].astype(np.float64) @ X.T
    m = 100.0 * tot / n
    return [(100 * float(X[k].mean()), float(np.percentile(m[:, k], 2.5)), float(np.percentile(m[:, k], 97.5))) for k in range(X.shape[0])]


@memo
def bl_file(f):
    """Every cell and every lead on one evaluation file, the two sampled configurations.
    cells[(config, model, mode)]  dict(seeds, n, acc (per seed), stat[scoring] = (mean, lo, hi), empty, words, capital)
    leads[(config, size, model, mode, scoring)] = dict(lead=(mean, lo, hi), per_seed, published)"""
    X, keys, cells, leads = [], [], {}, {}
    for config in (README_CFG, SECOND_CFG):
        for m, mode in BL_ROWS:
            if not bl_has(config, m, mode, f):
                continue
            c = bl_cell(config, "%s_%s_%s" % (m, mode, f))
            S = bl_seeds(c)
            P = [c["runs"][s]["preds"] for s in S]
            cells[(config, m, mode)] = dict(
                seeds=len(S), n=len(P[0]), acc=[100 * float(v.mean()) for v in bl_vec(c)], stat={},
                empty=100 * float(np.mean([[p.strip() == "" for p in ps] for ps in P])), words=float(np.mean([[bl_words(p) for p in ps] for ps in P])),
                capital=100 * float(np.mean([bl_capital(c["runs"][s]) for s in S])))
            for s in ("script",) + BL_VARIANTS[f]:
                X.append(bl_vec(c, s).mean(axis=0))
                keys.append(("cell", config, m, mode, s))
                for size in ("7B", "13B"):
                    d = bl_sr(size, f, s) - bl_vec(c, s)
                    X.append(d.mean(axis=0))
                    keys.append(("lead", config, size, m, mode, s))
                    leads[(config, size, m, mode, s)] = dict(per_seed=[100 * float(v.mean()) for v in d],
                                                             published=BL_PUBLISHED_SR[size][BL_COLUMN[f]] - BL_PUBLISHED[(m, mode)][BL_COLUMN[f]])
    for k, r in zip(keys, ci_many(X)):
        if k[0] == "cell":
            cells[k[1:4]]["stat"][k[4]] = r
        else:
            leads[k[1:]]["lead"] = r
    return dict(cells=cells, leads=leads)


MARK_RE = re.compile(r"^\[withheld: identifier-like text; (\d+) characters; (\d+) words; sha256 ([0-9a-f]{64})\]$")


def is_withheld(p):
    """An answer whose text matched a pattern of analysis/identifier_patterns.py is released as a marker that states
    the number of characters and words and the SHA-256 of the original text."""
    return isinstance(p, str) and p.startswith("[withheld: ") and MARK_RE.match(p) is not None


def bl_words(p):                       # words of an answer: counted in the text, or read from the marker
    m = MARK_RE.match(p) if p.startswith("[withheld: ") else None
    return int(m.group(2)) if m else len(p.split())


def bl_capital(r):                     # capitalised label in the text; for a withheld answer the flag saved at export (PubHealth only)
    return [r["withheld"][str(i)].get("capital_label", 0) if str(i) in r["withheld"] else int("True" in p or "False" in p) for i, p in enumerate(r["preds"])]


_patterns = []


def identifier_patterns():
    """The pattern module of the release (analysis/identifier_patterns.py), loaded by path: the list of patterns is
    data that this kit must share with the export, not an analysis that it should repeat."""
    if not _patterns:
        import importlib.util
        spec = importlib.util.spec_from_file_location("identifier_patterns", os.path.join(ROOT, "analysis", "identifier_patterns.py"))
        mod = importlib.util.module_from_spec(spec)
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # leave no cache folder under analysis/
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = keep
        _patterns.append(mod)
    return _patterns[0]


_QUICK = re.compile(r"[@/+\\]|[0-9]{2,3}[.) -]")     # no pattern can match a text without one of these


def _texts(o, key=None):
    if isinstance(o, str):
        if key not in ("title", "ctx_title", "passage_titles", "info", "run", "file", "cell", "ids", "id", "sample_id", "evaluation_file"):
            yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in ("title", "ctx_title", "passage_titles", "info", "run", "file", "cell", "ids", "id", "sample_id", "evaluation_file"):
                yield from _texts(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from _texts(v, key)


def released_text_scan():
    """Every generated text in the files under outputs/per_question: (files read, markers of withheld answers,
    texts that match a pattern of analysis/identifier_patterns.py, markers whose form is wrong)."""
    ip = identifier_patterns()
    files = texts = marks = hits = bad = 0
    for dp, ds, fs in os.walk(os.path.join(OUT)):
        ds.sort()
        for fn in sorted(fs):
            p = os.path.join(dp, fn)
            if not fn.endswith((".json", ".json.gz", ".jsonl")):
                continue
            raw = (gzip.open(p, "rb") if fn.endswith(".gz") else open(p, "rb")).read().decode("utf-8")
            objs = [json.loads(l) for l in raw.splitlines() if l.strip()] if fn.endswith(".jsonl") else [json.loads(raw)]
            files += 1
            for s in (s for o in objs for s in _texts(o)):
                texts += 1
                if s.startswith("[withheld: "):
                    marks += 1
                    bad += MARK_RE.match(s) is None
                elif _QUICK.search(s) and ip.kinds(s):
                    hits += 1
    return (files, marks, hits, bad)


def bl_withheld():
    """Baseline files: (answers, answers withheld, cell files with at least one, answers by pattern in the order of
    the pattern module, runs whose list of withheld answers is not exactly the list of its markers)."""
    ip = identifier_patterns()
    R = bl_all_runs()
    by = {k: 0 for k in ip.PATTERNS}
    n = w = bad = 0
    cells = set()
    for a, b, _, r, _, _ in R:
        marked = {str(i) for i, p in enumerate(r["preds"]) if is_withheld(p)}
        bad += marked != set(r["withheld"])
        n += len(r["preds"])
        w += len(marked)
        if marked:
            cells.add((a, b))
        for v in r["withheld"].values():
            for k in v["patterns"]:
                by[k] += 1
    return (n, w, len(cells)) + tuple(by[k] for k in ip.PATTERNS) + (bad,)


def bl_withheld_csv():
    """outputs/tables/withheld/baseline_withheld.csv against the files: (rows, cells that differ)."""
    ip = identifier_patterns()
    rows = list(_csv_dicts(os.path.join(ROOT, "outputs", "tables", "withheld", "baseline_withheld.csv")))
    per = {}
    for a, b, _, r, _, _ in bl_all_runs():
        row = per.setdefault("%s/%s.json.gz" % (a, b), dict(answers=0, withheld=0, **{k: 0 for k in ip.PATTERNS}))
        row["answers"] += len(r["preds"])
        row["withheld"] += len(r["withheld"])
        for v in r["withheld"].values():
            for k in v["patterns"]:
                row[k] += 1
    per["all"] = {c: sum(v[c] for v in per.values()) for c in ["answers", "withheld"] + list(ip.PATTERNS)}
    bad = sum(str(per.get(x["file"], {}).get(c)) != x[c] for x in rows for c in x if c != "file")
    return (len(rows), bad + (len(rows) != len(per)))


def _csv_dicts(path):
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


def bl_c(config, m, mode, f):
    return bl_file(f)["cells"][(config, m, mode)]


def bl_l(config, size, m, mode, f, scoring="script"):
    return bl_file(f)["leads"][(config, size, m, mode, scoring)]


def bl_pub(m, mode, f):
    return BL_PUBLISHED[(m, mode)][BL_COLUMN[f]]


def bl_gap(config, m, mode, f):
    """Published minus ours, from the unrounded mean of the seeds."""
    return bl_pub(m, mode, f) - bl_c(config, m, mode, f)["stat"]["script"][0]


def bl_gaps(config, files):
    return [bl_gap(config, m, mode, f) for m, mode in BL_ROWS for f in files if bl_has(config, m, mode, f)]


def bl_within(config, files, tol):
    return sum(abs(g) <= tol + 1e-9 for g in bl_gaps(config, files))


def bl_lead_list(config, scoring="script", files=BL_FILES):
    return [bl_l(config, size, m, mode, f, scoring) for size in ("7B", "13B") for m, mode in BL_ROWS for f in files
            if bl_has(config, m, mode, f) and (scoring == "script" or scoring in BL_VARIANTS[f])]


def bl_lead_shift(config, scoring, files):
    """Smallest and largest change of a lead when both systems are rescored (rescored lead minus released lead)."""
    d = [bl_l(config, size, m, mode, f, scoring)["lead"][0] - bl_l(config, size, m, mode, f)["lead"][0]
         for size in ("7B", "13B") for m, mode in BL_ROWS for f in files if bl_has(config, m, mode, f)]
    return (min(d), max(d))


def bl_sign_changes(config, scoring, files):
    return sum((bl_l(config, size, m, mode, f, scoring)["lead"][0] > 0) != (bl_l(config, size, m, mode, f)["lead"][0] > 0)
               for size in ("7B", "13B") for m, mode in BL_ROWS for f in files if bl_has(config, m, mode, f))


def bl_sampled_configs():
    """The folders of the sampled configurations (README, second, batch-size check), read from the folder names:
    every folder of cell files under baselines/ except the third configuration's, which has its own functions."""
    if not os.path.isdir(BL_DIR):
        raise Missing("baselines")
    found = [d for d in sorted(os.listdir(BL_DIR)) if os.path.isdir(os.path.join(BL_DIR, d)) and d != "third_configuration"]
    for need in (README_CFG, SECOND_CFG, BATCH_CFG):
        if need not in found:
            raise Missing("baselines/" + need)
    return found


def bl_all_runs():
    """(configuration, cell name, run label, run dict, evaluation-file key, cell file) for every released run of the
    sampled configurations. The configurations and the cells come from the folder and file names."""
    out = []
    for config in bl_sampled_configs():
        d = os.path.join(BL_DIR, config)
        for fn in sorted(os.listdir(d)):
            name = fn[:-len(".json.gz")]
            f = next(x for x in BL_FILES if name.endswith("_" + x) or ("_%s_" % x) in name)
            c = bl_cell(config, name)
            for label, r in c["runs"].items():
                out.append((config, name, label, r, f, c))
    return out


def bl_inventory():
    """(cell files, runs, runs whose lists do not all have the cell's number of questions,
    questions whose score differs between the script's saved value and the Self-RAG scoring path)."""
    R = bl_all_runs()
    bad = sum(not (len(r["preds"]) == len(r["metric_results"]) == int(c["n"]) == len(c["ids"]) and all(len(v) == int(c["n"]) for v in r["derived"].values()))
              for _, _, _, r, _, c in R)
    differ = sum(int((np.array(r["metric_results"]) != np.array(r["derived"]["selfrag_path"])).sum()) for _, _, _, r, _, _ in R)
    return (len({(a, b) for a, b, *_ in R}), len(R), bad, differ)


def bl_same_text(config, name, a, b):
    c = bl_cell(config, name)
    x, y = c["runs"][a]["preds"], c["runs"][b]["preds"]
    return (sum(p == q for p, q in zip(x, y)), len(x))


def bl_batch(f, m, mode):
    """Batch size 100 minus batch size 5 (the default), paired on the questions: (per seed at 5, per seed at 100, (difference, lo, hi))."""
    if f == "popqa":
        a, b = bl_cell(README_CFG, "%s_%s_popqa" % (m, mode)), bl_cell(BATCH_CFG, "%s_%s_popqa_bs100" % (m, mode))
        va, vb = bl_vec(a), bl_vec(b)
    else:
        a, b = bl_cell(BATCH_CFG, "%s_%s_tqa7313" % (m, mode)), bl_cell(README_CFG, "%s_%s_tqa7313" % (m, mode))
        va, vb = bl_vec(a), bl_vec(b)[:1]                           # the default batch size was run with seed 0 only
    return ([100 * float(v.mean()) for v in va], [100 * float(v.mean()) for v in vb], ci_many([vb.mean(axis=0) - va.mean(axis=0)])[0])


def bl_recomputed():
    """With the evaluation files: (runs, answers whose text is released and whose score is recomputed from it,
    answers that are withheld and keep the score saved at export, questions whose saved score differs from the
    script's test recomputed from the released text and the reference answers, derived flags that differ from
    their recomputation). A withheld answer is skipped in both comparisons: its text is not here."""
    R = bl_all_runs()
    bad_score = bad_flag = from_text = stored = 0
    for _, _, _, r, f, _ in R:
        keep = [i for i, p in enumerate(r["preds"]) if not is_withheld(p)]
        from_text += len(keep)
        stored += len(r["preds"]) - len(keep)
        G = [golds(BL_EVAL[f])[i] for i in keep]
        closed = f not in BL_OPEN
        P = [r["preds"][i] for i in keep]
        r = dict(r, metric_results=[r["metric_results"][i] for i in keep], derived={k: [v[i] for i in keep] for k, v in r["derived"].items()})
        sc = [int(g[0] in p) if closed else int(any(x in p for x in g)) for p, g in zip(P, G)]
        bad_score += sum(a != b for a, b in zip(sc, r["metric_results"]))
        want = {"selfrag_path": [int(any(x in ("true" if "SUPPORTS" in p else "false" if "REFUTES" in p else p) for x in g)) for p, g in zip(P, G)]}
        if not closed:
            want["case_ignored"] = [int(any(x.lower() in p.lower() for x in g)) for p, g in zip(P, G)]
            want["empty_removed"] = [int(any(x in p for x in g if x != "")) for p, g in zip(P, G)]
        if f == "pubhealth":
            want["lowercased"] = [int(g[0] in p.lower()) for p, g in zip(P, G)]
        if f == "arc":
            want["mapped"] = [int(DIGIT.get(g[0], g[0]) in p) for p, g in zip(P, G)]
        assert set(want) == set(r["derived"])
        bad_flag += sum(a != b for k in want for a, b in zip(want[k], r["derived"][k]))
    return (len(R), from_text, stored, bad_score, bad_flag)


def bl_sr_case_recomputed():
    """With the evaluation files: questions whose case-ignored flag of a Self-RAG run differs from its recomputation."""
    bad = 0
    for (size, f), run in BL_SR.items():
        if f in BL_OPEN:
            G = golds(BL_EVAL[f])
            want = [int(any(x.lower() in p.lower() for x in g)) for p, g in zip(load(run)["preds"], G)]
            bad += int((np.array(want, float) != bl_sr(size, f, "case_ignored")).sum())
    return bad


def bl_csv(name):
    p = os.path.join(TABLES, "baselines", name)
    if not os.path.exists(p):
        raise Missing("tables/baselines/" + name)
    import csv
    return no_repeats(list(csv.DictReader(open(p, encoding="utf-8", newline=""))), name)


def _bl_same(saved_cell, got):
    if got is None:
        return saved_cell == ""
    if saved_cell == "":
        return False
    if isinstance(got, str):
        return saved_cell == got
    return abs(float(saved_cell) - float(got)) <= 2e-6 * max(1.0, abs(float(got)))


def bl_csv_runs():
    rows, bad = bl_csv("runs.csv"), 0
    R = {(a, b, l): (r, f) for a, b, l, r, f, _ in bl_all_runs()}
    for row in rows:
        r, f = R[(row["configuration"], row["cell"], row["run_label"])]
        P = r["preds"]
        want = dict(run=r["run"], n=len(P), correct=int(sum(r["metric_results"])), accuracy=100 * float(np.mean(r["metric_results"])),
                    empty_answers=sum(p.strip() == "" for p in P), words=sum(bl_words(p) for p in P),
                    capital_label=sum(bl_capital(r)) if f == "pubhealth" else None,
                    single_letter=sum(p.strip() in ("A", "B", "C", "D") for p in P) if f == "arc" else None)
        for k in ("selfrag_path", "case_ignored", "empty_removed", "lowercased", "mapped"):
            want[k] = int(sum(r["derived"][k])) if k in r["derived"] else None
        bad += sum(not _bl_same(row[k], v) for k, v in want.items())
    return (len(rows), len(R), bad)


def bl_csv_cells():
    rows, bad = bl_csv("cells.csv"), 0
    for row in rows:
        config, m, mode, f = row["configuration"], row["model"], row["mode"], row["file"]
        c = bl_c(config, m, mode, f)
        st = c["stat"]
        want = dict(n=c["n"], seeds=c["seeds"], mean=st["script"][0], lo=st["script"][1], hi=st["script"][2], min=min(c["acc"]), max=max(c["acc"]),
                    published=bl_pub(m, mode, f), published_minus_ours=bl_pub(m, mode, f) - st["script"][0],
                    empty_answers_share=c["empty"], words_mean=c["words"], capital_label_share=c["capital"] if f == "pubhealth" else None)
        for k in range(3):
            want["acc_seed%d" % k] = c["acc"][k] if k < len(c["acc"]) else None
        for s in ("case_ignored", "empty_removed", "lowercased", "mapped"):
            for j, e in enumerate(("mean", "lo", "hi")):
                want["%s_%s" % (s, e)] = st[s][j] if s in st else None
        bad += sum(not _bl_same(row[k], v) for k, v in want.items())
    return (len(rows), bad)


def bl_csv_leads():
    rows, bad = bl_csv("leads.csv"), 0
    for row in rows:
        L = bl_l(row["configuration"], row["selfrag"], row["model"], row["mode"], row["file"], row["scoring"])
        want = dict(seeds=len(L["per_seed"]), lead=L["lead"][0], lo=L["lead"][1], hi=L["lead"][2], published_lead=L["published"])
        for k in range(3):
            want["lead_seed%d" % k] = L["per_seed"][k] if k < len(L["per_seed"]) else None
        bad += sum(not _bl_same(row[k], v) for k, v in want.items())
    return (len(rows), bad)


def bl_csv_batch():
    rows, bad = bl_csv("batch_check.csv"), 0
    for row in rows:
        f, m, mode = row["file"], row["model"], row["mode"]
        a, b, d = bl_batch(f, m, mode)
        want = dict(seeds=len(a), batch5_mean=float(np.mean(a)), batch100_mean=float(np.mean(b)), difference=d[0], lo=d[1], hi=d[2])
        for k in range(3):
            want["batch5_seed%d" % k] = a[k] if k < len(a) else None
            want["batch100_seed%d" % k] = b[k] if k < len(b) else None
            if k < len(a):
                if f == "popqa":
                    want["same_text_seed%d" % k] = bl_same_text_between(README_CFG, "%s_%s_popqa" % (m, mode), BATCH_CFG, "%s_%s_popqa_bs100" % (m, mode), "seed%d" % k)
                else:
                    want["same_text_seed%d" % k] = bl_same_text_between(BATCH_CFG, "%s_%s_tqa7313" % (m, mode), README_CFG, "%s_%s_tqa7313" % (m, mode), "seed%d" % k)
            else:
                want["same_text_seed%d" % k] = None
        bad += sum(not _bl_same(row[k], v) for k, v in want.items())
    return (len(rows), bad)


def bl_same_text_between(ca, na, cb, nb, seed):
    x, y = bl_cell(ca, na)["runs"][seed]["preds"], bl_cell(cb, nb)["runs"][seed]["preds"]
    return sum(p == q for p, q in zip(x, y))


def C(where, what, stated, compute, tol=0):
    return dict(where=where, what=what, stated=stated, compute=compute, tol=tol)


def missing(what):
    raise Missing(what)


CI3 = (T1, T1, T1)                 # value, lower end, upper end, printed to one decimal
CELL = (T1, T1, T1, 0)             # difference, lower, upper, survives Holm
LF3 = (T2, TLF, TLF)               # long form: value to two decimals, ends from independent resamples
PUBLISHED = {POP7: 54.9, POP13: 55.8, TQW: 66.4, TQF: 66.4, TQW13: 69.3, TQF13: 69.3, PUB7: 72.4, PUB13: 74.5, ARC7: 67.3, ARC13: 73.1}
PUB_ASQA = dict(str_em=30.0, rouge=35.7, prec=66.9, rec=67.8)
# evaluation output of the authors' own 7B predictions, posted by the maintainers in official issue 4 on 2023-11-08 (typed in)
POSTED_ASQA = dict(str_em=29.957805907172997, rouge=35.7030296755528, prec=67.81821378340366, rec=66.96554149085794)
# the same for the authors' 13B predictions, posted in issue 4 on 2023-12-01 (typed in)
POSTED_ASQA_13B = dict(str_em=31.66139240506329, rouge=36.0146483715914, prec=71.26280892103678, rec=70.35387783805504)
PUB_ASQA_13B = dict(str_em=31.7, rouge=37.0, prec=70.3, rec=71.3)   # original paper, Table 2, row "Our Self-RAG 13B" (typed in)
OPENRAG_13B = {PUB13: 76.3, TQW13: 67.5}      # Open-RAG, Table 1, row "Self-RAG 13B" (typed in)
RULE = {"first": "First passage", "rel": "Relevance only", "sup": "Support only", "use": "Utility only",
        "seq": "Sequence score only", "drop_rel": "Drop relevance", "drop_sup": "Drop support", "drop_use": "Drop utility",
        "drop_seq": "Drop sequence score", "w05": "Utility weight 0.5", "random": "Random passage", "oracle": "Oracle passage",
        "pre": "Pre-retrieval answer", "plurality": "Plurality vote", "best_single": "Best single passage"}
F, Tr = False, True
Y3, N3 = (Tr, Tr, Tr), (F, F, F)
TABLEJ2 = {  # configuration: str_em, ROUGE-L, precision and recall as labelled, precision and recall in the posted order; each (ours - published, within 0.5, 1.0, 2.0)
    "asqa948_base": (0.09,) + Y3 + (0.06,) + Y3 + (-2.87,) + N3 + (-17.56,) + N3 + (-3.77,) + N3 + (-16.66,) + N3,
    "asqa948_fixb": (0.09,) + Y3 + (0.07,) + Y3 + (0.94, F, Tr, Tr) + (-0.92, F, Tr, Tr) + (0.04,) + Y3 + (-0.02,) + Y3,
    "asqa948_13b_base": (-0.05,) + Y3 + (-1.06, F, F, Tr) + (-1.63, F, F, Tr) + (-12.74,) + N3 + (-2.63,) + N3 + (-11.74,) + N3,
    "asqa948_13b_fixb": (0.08,) + Y3 + (-1.01, F, F, Tr) + (1.01, F, F, Tr) + (-0.87, F, Tr, Tr) + (0.01,) + Y3 + (0.13,) + Y3}
SCORE_RULES = ("rel", "sup", "use", "seq", "drop_rel", "drop_sup", "drop_use", "drop_seq", "w05", "best_single")

# The tables below are the paper's cells, typed in row by row. A cell of Table C1 is
# (difference from the released rule, lower end, upper end, printed in bold = survives the Holm correction).
TABLE2 = {  # run: (accuracy, lower, upper), ours - published in points, in questions (nearer end, farther end)
    POP7: ((55.0, 52.5, 57.7), 0.1, (2, 2)), POP13: ((55.9, 53.3, 58.5), 0.1, (1, 2)), TQW: ((66.2, 65.1, 67.3), -0.2, (-14, -20)),
    TQF: ((65.6, 64.7, 66.5), -0.8, (-90, -100)), TQW13: ((67.5, 66.5, 68.6), -1.8, (-126, -132)),
    TQF13: ((67.9, 67.1, 68.8), -1.4, (-149, -159)), PUB7: ((71.9, 69.2, 74.7), -0.5, (-5, -5)),
    PUB13: ((76.4, 73.7, 78.9), 1.9, (19, 19)), ARC7: ((67.2, 64.5, 69.8), -0.1, (-2, -2)), ARC13: ((73.2, 70.6, 75.8), 0.1, (1, 1))}
TABLE3 = {  # configuration: str_em, ROUGE-L, citation precision, citation recall (FIXA and FIXAB are printed under Table E3)
    BASE: [(30.09, 28.12, 32.08), (35.76, 34.81, 36.71), (64.03, 60.97, 66.98), (50.24, 47.41, 53.03)],
    FIXB: [(30.09, 28.12, 32.12), (35.77, 34.83, 36.75), (67.84, 65.06, 70.53), (66.88, 64.0, 69.68)],
    FIXA: [(30.41, 28.45, 32.44), (35.82, 34.85, 36.8), (63.61, 60.55, 66.56), (49.8, 46.99, 52.53)],
    FIXAB: [(30.41, 28.44, 32.38), (35.83, 34.89, 36.82), (67.43, 64.61, 70.24), (66.49, 63.68, 69.25)],
    NEW: [(29.92, 27.94, 31.95), (35.58, 34.64, 36.55), (68.19, 65.39, 70.98), (67.46, 64.74, 70.26)],
    B13: [(31.65, 29.73, 33.65), (35.94, 34.94, 36.96), (68.67, 65.72, 71.62), (58.56, 55.69, 61.36)],
    B13K: [(31.78, 29.79, 33.73), (35.99, 34.96, 37.01), (71.31, 68.55, 74.07), (70.43, 67.72, 73.13)]}
TABLE4 = [  # table, correction, run, flag of the rescored answers, flag of the rows with the feature, rows, (changed, change, lo, hi)
    ("Table 4", "Empty reference strings removed", TQW, "empty_removed", "gold_has_empty", 243, (75, -1.0, -1.3, -0.8)),
    ("Table 4", "Empty reference strings removed", TQF, "empty_removed", "gold_has_empty", 437, (143, -1.3, -1.5, -1.1)),
    ("Table 4", "Empty reference strings removed", TQW13, "empty_removed", "gold_has_empty", 243, (71, -1.0, -1.2, -0.8)),
    ("Table 4", "Empty reference strings removed", TQF13, "empty_removed", "gold_has_empty", 437, (132, -1.2, -1.4, -1.0)),
    ("Table 4", "Digit answer keys mapped to letters", ARC7, "mapped", "key_is_digit", 22, (18, 1.5, 0.9, 2.3)),
    ("Table 4", "Digit answer keys mapped to letters", ARC13, "mapped", "key_is_digit", 22, (17, 1.5, 0.9, 2.1)),
    ("Table F1", "One- and two-character aliases removed", POP7, "short_removed", "gold_has_short_alias", 305, (7, -0.5, -0.9, -0.1)),
    ("Table F1", "One- and two-character aliases removed", POP13, "short_removed", "gold_has_short_alias", 305, (6, -0.4, -0.8, -0.1)),
    ("Table F1", "One- and two-character aliases removed", TQW, "short_removed", "gold_has_short_alias", 445, (9, -0.1, -0.2, -0.1)),
    ("Table F1", "One- and two-character aliases removed", TQF, "short_removed", "gold_has_short_alias", 843, (25, -0.2, -0.3, -0.1)),
    ("Table F1", "One- and two-character aliases removed", TQW13, "short_removed", "gold_has_short_alias", 445, (10, -0.1, -0.2, -0.1)),
    ("Table F1", "One- and two-character aliases removed", TQF13, "short_removed", "gold_has_short_alias", 843, (23, -0.2, -0.3, -0.1)),
    ("Table F1", "Normalised word-boundary matching", POP7, "strict", None, None, (61, -3.1, -4.1, -2.0)),
    ("Table F1", "Normalised word-boundary matching", POP13, "strict", None, None, (27, -1.2, -1.9, -0.5)),
    ("Table F1", "Normalised word-boundary matching", NR_POP, "strict", None, None, (118, -8.1, -9.6, -6.7)),
    ("Table F1", "Normalised word-boundary matching", TQW, "strict", None, None, (367, -0.1, -0.6, 0.4)),
    ("Table F1", "Normalised word-boundary matching", TQF, "strict", None, None, (575, -0.4, -0.8, 0.0)),
    ("Table F1", "Normalised word-boundary matching", TQW13, "strict", None, None, (323, 0.8, 0.3, 1.3)),
    ("Table F1", "Normalised word-boundary matching", TQF13, "strict", None, None, (519, 0.5, 0.1, 0.9))]
TABLE5 = {  # rule: PopQA 7B, PopQA 13B, TriviaQA (7,313) 7B, TriviaQA (11,313) 7B, TriviaQA (7,313) 13B, TriviaQA (11,313) 13B
    "first": [(-4.1, -6.1, -2.1, Tr), (-4.6, -6.8, -2.5, Tr), (-5.3, -6.2, -4.4, Tr), (-4.2, -4.9, -3.5, Tr), (-4.1, -4.9, -3.2, Tr), (-3.6, -4.3, -3.0, Tr)],
    "random": [(-21.3, -23.3, -19.4, Tr), (-23.3, -25.3, -21.3, Tr), (-13.6, -14.4, -12.9, Tr), (-12.9, -13.6, -12.3, Tr), (-13.8, -14.5, -13.1, Tr), (-10.3, -10.9, -9.7, Tr)],
    "rel": [(-1.1, -2.5, 0.4, F), (-2.8, -4.4, -1.1, Tr), (1.7, 0.9, 2.4, Tr), (0.9, 0.4, 1.4, Tr), (-0.6, -1.3, 0.2, F), (0.4, -0.1, 0.9, F)],
    "sup": [(-1.6, -2.9, -0.3, F), (-0.6, -1.8, 0.5, F), (0.2, -0.4, 0.9, F), (0.0, -0.5, 0.5, F), (-1.2, -1.8, -0.6, Tr), (-1.0, -1.5, -0.6, Tr)],
    "use": [(-13.3, -15.7, -11.0, Tr), (-15.7, -18.0, -13.4, Tr), (-9.7, -10.7, -8.7, Tr), (-7.9, -8.7, -7.2, Tr), (-5.4, -6.2, -4.5, Tr), (-4.8, -5.5, -4.2, Tr)],
    "seq": [(-2.9, -4.2, -1.5, Tr), (-10.9, -12.9, -8.9, Tr), (-3.7, -4.3, -3.0, Tr), (-2.9, -3.5, -2.4, Tr), (-11.8, -12.7, -10.9, Tr), (-3.1, -3.6, -2.6, Tr)],
    "drop_rel": [(-0.1, -0.6, 0.4, F), (0.1, -0.5, 0.9, F), (-0.5, -0.8, -0.3, Tr), (-0.3, -0.5, -0.1, Tr), (-0.6, -0.8, -0.3, Tr), (-0.5, -0.7, -0.3, Tr)],
    "drop_sup": [(-0.2, -1.3, 0.9, F), (-0.4, -1.6, 0.7, F), (-0.7, -1.2, -0.3, Tr), (-0.9, -1.2, -0.5, Tr), (-1.3, -1.8, -0.8, Tr), (-0.5, -0.8, -0.2, Tr)],
    "drop_use": [(0.0, -0.5, 0.5, F), (-0.2, -0.7, 0.2, F), (0.1, -0.3, 0.4, F), (0.1, -0.2, 0.4, F), (-0.3, -0.6, 0.0, F), (-0.3, -0.5, -0.1, Tr)],
    "drop_seq": [(-0.9, -2.1, 0.3, F), (-0.7, -1.7, 0.2, F), (1.1, 0.5, 1.7, Tr), (0.6, 0.2, 1.0, Tr), (0.3, -0.2, 0.8, F), (0.3, 0.0, 0.7, F)],
    "w05": [(0.1, -0.2, 0.4, F), (0.2, 0.0, 0.5, F), (-0.1, -0.3, 0.1, F), (0.1, -0.1, 0.2, F), (-0.1, -0.3, 0.1, F), (-0.1, -0.3, 0.0, F)],
    "oracle": [(15.1, 13.2, 17.0, Tr), (14.9, 13.0, 16.8, Tr), (13.7, 12.9, 14.5, Tr), (12.4, 11.7, 13.0, Tr), (12.3, 11.6, 13.1, Tr), (10.7, 10.1, 11.3, Tr)],
    "pre": [(-27.2, -29.9, -24.7, Tr), (-30.7, -33.5, -28.1, Tr), (-18.6, -19.7, -17.4, Tr), (-17.6, -18.6, -16.7, Tr), (-12.0, -13.1, -10.9, Tr), (-11.5, -12.3, -10.6, Tr)]}
TABLEC1 = {  # rule: PubHealth 7B, PubHealth 13B, ARC-Challenge 7B, ARC-Challenge 13B
    "rel": [(-0.1, -1.0, 0.8, F), (-0.2, -0.7, 0.3, F), (-0.1, -0.4, 0.2, F), (0.1, -0.2, 0.4, F)],
    "sup": [(-0.5, -1.6, 0.6, F), (-0.7, -1.6, 0.1, F), (-0.3, -1.0, 0.3, F), (0.1, -0.4, 0.7, F)],
    "use": [(0.0, -0.4, 0.4, F), (0.1, -0.3, 0.5, F), (0.1, 0.0, 0.3, F), (-0.1, -0.3, 0.0, F)],
    "seq": [(0.2, 0.0, 0.5, F), (0.1, -0.3, 0.5, F), (0.1, 0.0, 0.3, F), (0.0, 0.0, 0.0, F)],
    "drop_rel": [(0.1, 0.0, 0.3, F), (0.1, 0.0, 0.3, F), (0.0, 0.0, 0.0, F), (0.0, 0.0, 0.0, F)],
    "drop_sup": [(0.2, 0.0, 0.5, F), (0.1, -0.3, 0.5, F), (0.1, 0.0, 0.3, F), (0.0, 0.0, 0.0, F)],
    "drop_use": [(0.0, -0.6, 0.5, F), (-0.3, -0.7, 0.0, F), (-0.2, -0.4, 0.0, F), (0.1, 0.0, 0.3, F)],
    "drop_seq": [(-0.1, -0.6, 0.4, F), (-0.3, -0.7, 0.0, F), (-0.1, -0.3, 0.0, F), (0.0, 0.0, 0.0, F)],
    "w05": [(0.1, -0.2, 0.5, F), (-0.1, -0.3, 0.0, F), (0.0, 0.0, 0.0, F), (0.0, 0.0, 0.0, F)],
    "first": [(-0.9, -2.1, 0.3, F), (-0.9, -2.1, 0.2, F), (0.4, -0.3, 1.2, F), (-0.5, -1.5, 0.4, F)],
    "random": [(-0.2, -0.8, 0.5, F), (-0.3, -0.9, 0.3, F), (-0.1, -0.5, 0.4, F), (-0.5, -1.1, 0.1, F)],
    "oracle": [(5.2, 3.9, 6.6, Tr), (4.5, 3.2, 5.8, Tr), (3.5, 2.5, 4.6, Tr), (4.0, 3.0, 5.1, Tr)],
    "pre": [(-1.9, -4.9, 0.8, F), (-4.1, -6.7, -1.5, Tr), (-0.9, -2.2, 0.5, F), (0.8, -0.6, 2.0, F)],
    "plurality": [(0.2, 0.0, 0.5, F), (0.1, -0.3, 0.5, F), (0.0, -0.3, 0.3, F), (0.0, 0.0, 0.0, F)],
    "best_single": [(-0.2, -1.6, 1.2, F), (-0.7, -2.0, 0.6, F), (-0.3, -1.1, 0.6, F), (-0.2, -1.2, 0.9, F)]}
TABLEC2 = {POP7: (13, 7, 6), POP13: (13, 7, 7), TQW: (13, 10, 10), TQF: (13, 10, 10), TQW13: (13, 10, 9), TQF13: (13, 10, 10),
           PUB7: (15, 1, 1), PUB13: (15, 2, 2), ARC7: (15, 1, 1), ARC13: (15, 1, 1)}
TABLED1 = {  # run: relevance, utility, released score; each (% within 0.01, exact order, ties earlier / random / later)
    POP7: [(72.2, 54.0, 56.5, 51.8, 50.3), (98.4, 41.7, 49.1, 37.6, 33.5), (19.4, 55.0, 55.6, 55.0, 54.3)],
    POP13: [(58.8, 53.1, 55.2, 52.3, 50.3), (96.5, 40.2, 50.7, 37.1, 34.0), (12.0, 55.9, 56.1, 56.0, 55.8)],
    TQW: [(83.8, 67.8, 65.4, 62.7, 57.6), (93.3, 56.5, 60.3, 55.3, 49.1), (26.8, 66.2, 66.5, 66.3, 65.9)],
    TQF: [(80.4, 66.4, 64.6, 62.0, 59.6), (93.3, 57.7, 60.9, 55.3, 52.3), (27.7, 65.6, 65.9, 65.6, 65.3)],
    TQW13: [(80.2, 67.0, 67.6, 63.6, 57.6), (89.6, 62.1, 63.6, 60.2, 55.6), (24.0, 67.5, 67.7, 67.4, 67.1)],
    TQF13: [(72.7, 68.3, 67.7, 66.4, 65.4), (91.4, 63.1, 64.4, 60.8, 59.0), (25.4, 67.9, 68.1, 67.9, 67.7)]}
TABLED1_NOISE = {  # run: relevance, utility, released score; each (lowest, highest accuracy under cross-GPU-sized noise)
    POP7: [(54.0, 54.1), (41.5, 41.9), (54.9, 55.2)], POP13: [(53.0, 53.5), (39.9, 40.5), (55.8, 56.0)],
    TQW: [(67.8, 67.9), (56.4, 56.5), (66.1, 66.3)], TQF: [(66.4, 66.5), (57.6, 57.7), (65.5, 65.6)],
    TQW13: [(66.9, 67.0), (62.0, 62.2), (67.5, 67.6)], TQF13: [(68.3, 68.4), (63.0, 63.1), (67.9, 68.0)]}
D1SIG = (("rel", "relevance"), ("use", "utility"), ("released", "released score"))
TABLEE1 = {  # run: code / paper rule at 0.2, code / paper rule at 0.5, largest probability (%) of [Retrieval] / [No Retrieval],
             #      lowest code ratio, accuracy change under the paper's rule, lower end, upper end
    POP7: (100.0, 89.6, 23.7, 76.3, 0.13, 0.02, 0.323, -0.9, -1.7, -0.1), POP13: (100.0, 97.3, 18.1, 81.8, 0.50, 0.20, 0.336, -0.6, -1.1, -0.1),
    TQW: (100.0, 95.1, 11.9, 88.1, 1.09, 0.26, 0.229, -0.6, -0.8, -0.4), TQF: (100.0, 94.6, 12.4, 87.6, 1.91, 0.26, 0.203, -0.5, -0.7, -0.4),
    TQW13: (100.0, 94.8, 16.6, 83.4, 3.87, 0.86, 0.228, -0.6, -0.9, -0.4),
    TQF13: (100.0, 94.5, 17.4, 82.5, 3.87, 1.49, 0.228, -0.4, -0.6, -0.2),
    PUB7: (100.0, 98.1, 9.2, 90.8, 0.54, 0.05, 0.321, -0.3, -0.7, 0.0), PUB13: (100.0, 98.7, 7.3, 92.4, 1.02, 0.09, 0.321, 0.0, 0.0, 0.0),
    ARC7: (100.0, 12.2, 95.8, 4.2, 0.02, 0.15, 0.423, -0.2, -1.4, 1.1), ARC13: (100.0, 17.3, 98.4, 1.6, 0.03, 0.20, 0.469, -0.1, -1.4, 1.2)}
TABLEE1_STAND_IN = {POP13: (-0.6, -1.1, -0.1), TQW: (-0.7, -1.0, -0.5), TQF: (-0.7, -0.9, -0.5), TQW13: (-0.7, -0.9, -0.4),   # six rows of Table E1 computed with the
                    TQF13: (-0.5, -0.7, -0.3), ARC13: (0.1, -1.2, 1.4)}                                                       # pre-retrieval answer as fallback (not printed in the paper)
TABLEC4 = {  # questions, no-retrieval accuracy [95%], retrieval minus no-retrieval [95%], questions whose no-retrieval answer is not the pre-retrieval answer
    POP7: (1399, 28.7, 26.2, 31.0, 26.4, 23.8, 29.1, 606), POP13: (1399, 26.2, 23.9, 28.5, 29.7, 27.0, 32.3, 658),
    TQW: (7313, 50.2, 49.1, 51.4, 16.0, 14.8, 17.1, 5068), TQF: (11313, 50.3, 49.4, 51.3, 15.2, 14.3, 16.1, 7828),
    TQW13: (7313, 57.2, 56.1, 58.4, 10.3, 9.2, 11.3, 3621), TQF13: (11313, 58.1, 57.2, 59.0, 9.9, 9.0, 10.7, 5598),
    PUB7: (987, 70.1, 67.2, 72.9, 1.8, -0.6, 4.4, 54), PUB13: (987, 74.9, 72.2, 77.5, 1.5, -0.5, 3.6, 67),
    ARC7: (1172, 67.3, 64.6, 70.1, -0.2, -1.5, 1.1, 99), ARC13: (1172, 73.5, 71.0, 76.0, -0.3, -1.6, 1.1, 64)}
NORET_NEW = {  # (run with retrieval): no-retrieval accuracy with interval, retrieval minus no-retrieval with interval
    TQW: ((50.2, 49.1, 51.4), (16.0, 14.8, 17.1)), TQF: ((50.3, 49.4, 51.3), (15.2, 14.3, 16.1)), POP13: ((26.2, 23.9, 28.5), (29.7, 27.0, 32.3)),
    TQW13: ((57.2, 56.1, 58.4), (10.3, 9.2, 11.3)), TQF13: ((58.1, 57.2, 59.0), (9.9, 9.0, 10.7)), ARC13: ((73.5, 71.0, 76.0), (-0.3, -1.6, 1.1))}
TABLEE2 = {  # run: at 0.1, 0.2, 0.3, 0.5, 0.7: code rule / paper rule / agreement
    POP7: [(100.0, 94.3, 94.3), (100.0, 89.6, 89.6), (100.0, 85.2, 85.2), (23.7, 76.3, 0.0), (0.0, 62.5, 37.5)],
    POP13: [(100.0, 99.6, 99.6), (100.0, 97.3, 97.3), (100.0, 91.5, 91.5), (18.1, 81.8, 0.1), (0.0, 66.2, 33.8)],
    TQW: [(100.0, 97.0, 97.0), (100.0, 95.1, 95.1), (98.7, 93.2, 91.8), (11.9, 88.1, 0.0), (0.0, 81.7, 18.3)],
    TQF: [(100.0, 96.6, 96.6), (100.0, 94.6, 94.6), (98.6, 92.6, 91.2), (12.4, 87.6, 0.0), (0.0, 80.8, 19.2)],
    TQW13: [(100.0, 97.8, 97.8), (100.0, 94.8, 94.8), (99.0, 91.8, 90.8), (16.6, 83.4, 0.1), (0.0, 71.6, 28.4)],
    TQF13: [(100.0, 97.5, 97.5), (100.0, 94.5, 94.5), (99.2, 91.2, 90.3), (17.4, 82.5, 0.1), (0.0, 69.9, 30.1)],
    PUB7: [(100.0, 99.2, 99.2), (100.0, 98.1, 98.1), (100.0, 96.3, 96.3), (9.2, 90.8, 0.0), (0.0, 82.4, 17.6)],
    PUB13: [(100.0, 99.6, 99.6), (100.0, 98.7, 98.7), (100.0, 97.8, 97.8), (7.3, 92.4, 0.3), (0.0, 85.4, 14.6)],
    ARC7: [(100.0, 21.4, 21.4), (100.0, 12.2, 12.2), (100.0, 8.0, 8.0), (95.8, 4.2, 0.0), (0.1, 1.8, 98.1)],
    ARC13: [(100.0, 38.1, 38.1), (100.0, 17.3, 17.3), (100.0, 8.8, 8.8), (98.4, 1.6, 0.0), (0.0, 0.2, 99.8)]}
TABLEE3 = {  # configuration: outputs that differ, chosen passages that differ, then differences from the released behaviour
    FIXA: dict(output=24, passage=25, str_em=(0.32, 0.0, 0.69), rouge=(0.06, -0.09, 0.22), marks=(0.0, 0.0, 0.0),
               rec=(-0.44, -1.05, 0.14), prec=(-0.42, -1.05, 0.21)),
    FIXB: dict(output=337, passage=0, str_em=(0.0, 0.0, 0.0), rouge=(0.01, -0.02, 0.04), marks=(0.522, 0.469, 0.576),
               rec=(16.64, 15.0, 18.27), prec=(3.81, 2.77, 4.87)),
    FIXAB: dict(output=349, passage=25, str_em=(0.32, 0.02, 0.69), rouge=(0.07, -0.07, 0.23), marks=(0.531, 0.477, 0.585),
                rec=(16.25, 14.51, 17.98), prec=(3.4, 2.24, 4.57))}
TABLE6 = {  # Section 7.2 and Appendix E (Table E3): dataset -> source -> share retrieving at thresholds 0, 0.1, 0.5 and 0.7
    "PubHealth": {"published": (100.0, 100.0, 16.0, 0.0), ("code", PUB7): (100.0, 100.0, 9.2, 0.0), ("code", PUB13): (100.0, 100.0, 7.3, 0.0),
                  ("paper", PUB7): (100.0, 99.2, 90.8, 82.4), ("paper", PUB13): (100.0, 99.6, 92.4, 85.4)},
    "PopQA": {"published": (100.0, 100.0, 60.0, 20.0), ("code", POP7): (100.0, 100.0, 23.7, 0.0), ("code", POP13): (100.0, 100.0, 18.1, 0.0),
              ("paper", POP7): (100.0, 94.3, 76.3, 62.5), ("paper", POP13): (100.0, 99.6, 81.8, 66.2)}}
TABLEJ1 = {  # run: ours minus published from the unrounded accuracy, within 0.25 / 0.5 / 1.0
    POP7: (0.14, Tr, Tr, Tr), POP13: (0.10, Tr, Tr, Tr), TQW: (-0.23, Tr, Tr, Tr), TQF: (-0.84, F, F, Tr), TQW13: (-1.76, F, F, F),
    TQF13: (-1.36, F, F, F), PUB7: (-0.46, F, Tr, Tr), PUB13: (1.89, F, F, F), ARC7: (-0.15, Tr, Tr, Tr), ARC13: (0.11, Tr, Tr, Tr)}
LFNAME = {BASE: "released behaviour", FIXA: "utility loop corrected", FIXB: "special tokens kept", FIXAB: "both",
          NEW: "current stack, released behaviour", B13: "13B, released behaviour", B13K: "13B, special tokens kept"}
LFKEY = [("str_em", "str_em"), ("rouge", "ROUGE-L"), ("prec", "citation precision"), ("rec", "citation recall")]
FLAG_RUNS = (POP7, POP13, NR_POP, TQW, TQF, TQW13, TQF13, PUB7, PUB13, NR_PUB, ARC7, ARC13, NR_ARC,
             H_POP, H_PUB, A1_POP, A2_POP, A2_PUB, A2_SPACE, A3_POP, A3_PUB, A3_POPF, A3_PUBF,
             C13_H, C13_A, C13_L, A2_PUB13, NR_PUB13, A2_POP_R2, A2_PUB_R2, NR_TQ7, NR_TQ13, NR_POP13, NR_ARC13, C13_DEF, C13_WS2, C13_ENV1)
DECISION_SUMS = {  # run: entries, questions retrieved for, sum of the logged log-probabilities of [Retrieval], [No Retrieval], [Continue to Use Evidence]
    POP7: (1399, 1399, -14890.900696, -16979.452454, -18460.260069),
    POP13: (1399, 1399, -11432.925805, -13283.716825, -14724.48831),
    TQW: (7313, 7313, -70013.61285, -93965.940297, -85270.894609),
    TQF: (11313, 11313, -109098.981852, -144911.081889, -132093.24121),
    TQW13: (7313, 7313, -55347.331592, -69879.769091, -74630.815975),
    TQF13: (11313, 11313, -85824.186439, -107301.123922, -115405.532135),
    SMOKE13: (40, 40, -306.637113, -374.89102, -406.215239),
    PUB7: (987, 987, -9735.189219, -11940.296642, -13753.371841),
    PUB13: (987, 987, -7641.579618, -9666.53273, -13132.714369),
    ARC7: (1172, 1172, -16720.966394, -12353.835525, -17300.152586),
    ARC13: (1172, 1172, -14499.020201, -11569.569031, -16510.590511),
    H_POP: (1399, 1399, -14890.18818, -16978.914742, -18459.754583),
    H_PUB: (987, 987, -9734.578144, -11939.48244, -13751.678727),
    A1_POP: (1399, 1399, -14890.18818, -16978.914742, -18459.754583),
    A2_POP: (1399, 1399, -14897.285896, -16985.398203, -18468.793709),
    A2_PUB: (987, 987, -9736.058039, -11941.126402, -13755.441833),
    A2_SPACE: (1399, 1399, -14897.285896, -16985.398203, -18468.793709),
    A2_S40: (40, 40, -442.378231, -477.315731, -550.510067),
    A2_S40IDS: (40, 40, -442.378231, -477.315731, -550.510067),
    A3_POP: (1399, 884, -1385.796467, -1612.390217, -11556.67147),
    A3_PUB: (987, 200, -277.31893, -2658.701745, -9654.311131),
    C13_H: (987, 987, -7641.579618, -9666.53273, -13132.714369),
    C13_A: (987, 987, -7644.070533, -9668.551009, -13135.218978),
    C13_L: (987, 987, -7643.442262, -9668.200068, -13134.647332),
    A2_PUB13: (987, 987, -7643.345036, -9668.235651, -13134.460261),
    A2_POP_R2: (1399, 1399, -14897.285896, -16985.398203, -18468.793709),   # the repeat runs: the same sums as the first runs
    A2_PUB_R2: (987, 987, -9736.058039, -11941.126402, -13755.441833),
    C13_DEF: (987, 987, -7641.579618, -9666.53273, -13132.714369),          # the run at 3,733 cache blocks: the sums of the original run
    C13_WS2: (987, 987, -7642.613573, -9667.179972, -13133.953409),         # two GPUs: other low digits
    C13_ENV1: (987, 987, -7641.579618, -9666.53273, -13132.714369),         # three packages changed, one GPU: the sums of the original run
}
MANIFEST_COUNT = (383,)     # files listed in MANIFEST.sha256 when this kit was last keyed (verify/make_manifest.py)
EIGHT = [r for r in TEN if r not in (TQF, TQF13)]     # the eight published numbers, the two TriviaQA ones on the _w_gs file
EIGHT_F = [TQF if r == TQW else TQF13 if r == TQW13 else r for r in EIGHT]   # the same with TriviaQA on the 11,313-row file

# sum of the per-question ROUGE-L values of each ASQA configuration (fingerprints of the released metric files)
LF_ROUGE_SUMS = {BASE: 33899.075923907425, FIXA: 33953.22167042383, FIXB: 33908.74007351103, FIXAB: 33968.347487804254,
                 NEW: 33734.459693761506, B13: 34075.79189191203, B13K: 34119.519701846}
# ---- Llama-2 baselines: the cells of Table 5 (README and second configuration) and L1 to L8 as printed (typed in from the manuscript)
BL_T7 = {('7B', 'popqa'): (3.1, 3.6, 1.4, 5.9, -0.9, -2.8, 1.1),
 ('7B', 'tqa7313'): (6.6, 7.9, 6.9, 8.9, 4.2, 3.2, 5.1),
 ('7B', 'tqa11313'): (6.6, 5.7, 4.9, 6.5, -0.8, -1.5, -0.1),
 ('13B', 'popqa'): (4.0, 4.5, 2.3, 6.8, 0.0, -1.9, 2.0),
 ('13B', 'tqa7313'): (9.5, 9.3, 8.3, 10.2, 5.5, 4.6, 6.5),
 ('13B', 'tqa11313'): (9.5, 8.1, 7.3, 8.8, 1.6, 0.9, 2.2)}
BL_L1 = {('llama2-7b', 'noret', 'popqa'): (9.7, 10.5, 11.3, 10.5, 9.3, 11.7, 14.7, 4.2, 1.7, 5.8),
 ('llama2-7b', 'noret', 'tqa7313'): (28.0, 27.4, 27.1, 27.5, 26.7, 28.3, 30.5, 3.0, 1.6, 6.8),
 ('llama2-7b', 'noret', 'tqa11313'): (28.2, 28.5, 27.9, 28.2, 27.6, 28.8, 30.5, 2.3, 1.7, 6.6),
 ('llama2-7b', 'noret', 'pubhealth'): (17.0, 15.7, 17.8, 16.9, 15.5, 18.2, 34.2, 17.3, 0.3, 1.4),
 ('llama2-7b', 'noret', 'arc'): (28.5, 26.3, 23.1, 26.0, 24.4, 27.5, 21.8, -4.2, 0.4, 5.5),
 ('llama2-13b', 'noret', 'popqa'): (15.7, 14.8, 16.2, 15.5, 13.9, 17.2, 14.7, -0.8, 2.5, 4.5),
 ('llama2-13b', 'noret', 'tqa7313'): (46.6, 46.2, 46.6, 46.5, 45.5, 47.4, 38.5, -8.0, 1.6, 4.8),
 ('llama2-13b', 'noret', 'tqa11313'): (47.9, 47.3, 46.7, 47.3, 46.5, 48.1, 38.5, -8.8, 1.4, 4.9),
 ('llama2-13b', 'noret', 'pubhealth'): (18.6, 16.9, 20.4, 18.6, 17.2, 20.1, 29.4, 10.8, 2.3, 2.5),
 ('llama2-13b', 'noret', 'arc'): (28.6, 27.1, 28.8, 28.2, 26.4, 29.9, 29.4, 1.2, 1.7, 7.4),
 ('llama2-13b-chat', 'noret', 'popqa'): (20.9, 21.0, 20.4, 20.8, 18.8, 22.8, 20.0, -0.8, 0.0, 14.7),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (61.1, 61.3, 60.8, 61.1, 60.0, 62.1, 59.3, -1.8, 0.0, 25.1),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (61.7, 61.9, 62.1, 61.9, 61.0, 62.7, 59.3, -2.6, 0.0, 24.6),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (0.4, 0.5, 0.6, 0.5, 0.2, 0.8, 49.4, 48.9, 0.0, 2.9),
 ('llama2-13b-chat', 'noret', 'arc'): (34.4, 34.1, 34.1, 34.2, 32.2, 36.2, 38.4, 4.2, 0.0, 11.2),
 ('llama2-7b', 'ret', 'popqa'): (35.7, 36.8, 37.0, 36.5, 34.4, 38.6, 38.2, 1.7, 8.4, 8.2),
 ('llama2-7b', 'ret', 'tqa7313'): (42.5, 41.7, 42.0, 42.1, 41.2, 43.0, 42.5, 0.4, 10.7, 14.3),
 ('llama2-7b', 'ret', 'tqa11313'): (43.5, 43.0, 42.9, 43.1, 42.4, 43.9, 42.5, -0.6, 10.5, 13.8),
 ('llama2-7b', 'ret', 'pubhealth'): (12.2, 13.1, 14.0, 13.1, 11.9, 14.3, 30.0, 16.9, 13.5, 4.7),
 ('llama2-7b', 'ret', 'arc'): (19.5, 19.7, 20.8, 20.0, 18.6, 21.5, 48.0, 28.0, 10.0, 7.1),
 ('llama2-13b', 'ret', 'popqa'): (40.2, 38.5, 39.4, 39.3, 37.1, 41.6, 45.7, 6.4, 14.3, 6.6),
 ('llama2-13b', 'ret', 'tqa7313'): (45.5, 46.0, 46.1, 45.9, 45.0, 46.8, 47.0, 1.1, 15.1, 10.9),
 ('llama2-13b', 'ret', 'tqa11313'): (46.5, 46.7, 46.1, 46.4, 45.7, 47.2, 47.0, 0.6, 15.2, 10.5),
 ('llama2-13b', 'ret', 'pubhealth'): (14.2, 14.2, 14.8, 14.4, 13.1, 15.7, 30.2, 15.8, 16.3, 2.0),
 ('llama2-13b', 'ret', 'arc'): (24.3, 22.4, 21.5, 22.7, 21.2, 24.3, 26.0, 3.3, 22.5, 5.9),
 ('llama2-13b-chat', 'ret', 'popqa'): (51.2, 51.8, 51.3, 51.4, 48.9, 53.9, 51.8, 0.4, 4.1, 13.1),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (58.1, 58.4, 58.4, 58.3, 57.2, 59.4, 59.8, 1.5, 4.9, 25.2),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (60.0, 60.1, 59.5, 59.9, 59.0, 60.7, 59.8, -0.1, 4.4, 24.8),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (1.0, 0.9, 0.4, 0.8, 0.5, 1.1, 52.1, 51.3, 36.6, 5.7),
 ('llama2-13b-chat', 'ret', 'arc'): (14.9, 16.8, 15.4, 15.7, 14.4, 17.1, 37.9, 22.2, 32.8, 7.8)}
BL_L2 = {('llama2-7b', 'noret', 'pubhealth'): (16.6, 16.1, 17.8, 16.9, 15.4, 18.3, 34.2, 17.3, 0.2, 1.5),
 ('llama2-7b', 'noret', 'arc'): (27.5, 28.7, 29.2, 28.4, 26.9, 30.1, 21.8, -6.6, 0.3, 8.3),
 ('llama2-13b', 'noret', 'pubhealth'): (17.8, 18.1, 20.1, 18.7, 17.3, 20.1, 29.4, 10.7, 2.2, 3.1),
 ('llama2-13b', 'noret', 'arc'): (34.0, 34.0, 33.2, 33.8, 32.0, 35.5, 29.4, -4.4, 1.3, 10.7),
 ('llama2-13b-chat', 'noret', 'popqa'): (16.3, 16.7, 16.6, 16.5, 14.7, 18.4, 20.0, 3.5, 0.0, 46.2),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (54.3, 54.1, 54.2, 53.1, 55.3, 59.3, 5.1, 0.0, 43.3),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (54.9, 54.6, 54.8, 53.9, 55.6, 59.3, 4.5, 0.0, 43.1),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (5.9, 5.8, 5.8, 5.8, 4.8, 6.8, 49.4, 43.6, 0.0, 23.5),
 ('llama2-13b-chat', 'noret', 'arc'): (20.6, 22.4, 21.0, 21.4, 19.2, 23.5, 38.4, 17.0, 0.0, 12.2),
 ('llama2-7b', 'ret', 'popqa'): (34.4, 32.2, 33.0, 33.2, 31.3, 35.1, 38.2, 5.0, 24.4, 8.5),
 ('llama2-7b', 'ret', 'tqa7313'): (39.5, 39.0, 39.2, 38.3, 40.1, 42.5, 3.3, 24.7, 11.4),
 ('llama2-7b', 'ret', 'tqa11313'): (41.0, 41.0, 41.0, 40.2, 41.7, 42.5, 1.5, 19.5, 12.2),
 ('llama2-7b', 'ret', 'pubhealth'): (12.0, 9.9, 11.2, 11.0, 9.9, 12.2, 30.0, 19.0, 18.0, 8.4),
 ('llama2-7b', 'ret', 'arc'): (25.9, 25.7, 28.0, 26.5, 25.0, 28.1, 48.0, 21.5, 15.4, 12.6),
 ('llama2-13b', 'ret', 'popqa'): (33.5, 33.4, 35.0, 34.0, 32.1, 35.9, 45.7, 11.7, 29.3, 7.3),
 ('llama2-13b', 'ret', 'tqa7313'): (38.9, 39.8, 39.4, 38.4, 40.3, 47.0, 7.6, 34.6, 7.9),
 ('llama2-13b', 'ret', 'tqa11313'): (45.6, 44.4, 45.0, 44.2, 45.7, 47.0, 2.0, 21.8, 9.9),
 ('llama2-13b', 'ret', 'pubhealth'): (13.7, 14.5, 14.9, 14.4, 13.1, 15.7, 30.2, 15.8, 24.5, 2.8),
 ('llama2-13b', 'ret', 'arc'): (31.5, 32.8, 30.4, 31.6, 30.0, 33.2, 26.0, -5.6, 30.1, 9.5),
 ('llama2-13b-chat', 'ret', 'popqa'): (55.8, 55.8, 56.0, 55.9, 53.3, 58.4, 51.8, -4.1, 0.0, 15.6),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (62.1, 61.9, 62.0, 61.0, 63.0, 59.8, -2.2, 0.1, 22.4),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (66.5, 66.3, 66.4, 65.5, 67.2, 59.8, -6.6, 0.0, 23.8),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (12.8, 12.9, 11.3, 12.3, 10.9, 13.8, 52.1, 39.8, 0.0, 17.6),
 ('llama2-13b-chat', 'ret', 'arc'): (27.6, 26.5, 27.8, 27.3, 24.9, 29.7, 37.9, 10.6, 0.0, 14.6)}
BL_L3 = {('readme_configuration', 'llama2-7b', 'noret'): (16.9, 51.7, 49.8, 53.7, 34.2, -17.5, 61.1),
 ('readme_configuration', 'llama2-13b', 'noret'): (18.6, 40.8, 39.0, 42.6, 29.4, -11.4, 42.2),
 ('readme_configuration', 'llama2-13b-chat', 'noret'): (0.5, 68.2, 66.0, 70.4, 49.4, -18.8, 99.6),
 ('readme_configuration', 'llama2-7b', 'ret'): (13.1, 28.8, 27.1, 30.5, 30.0, 1.2, 25.0),
 ('readme_configuration', 'llama2-13b', 'ret'): (14.4, 37.0, 35.2, 38.8, 30.2, -6.8, 40.9),
 ('readme_configuration', 'llama2-13b-chat', 'ret'): (0.8, 42.9, 40.7, 45.1, 52.1, 9.2, 62.5),
 ('second_configuration', 'llama2-7b', 'noret'): (16.9, 50.9, 48.9, 52.9, 34.2, -16.7, 60.2),
 ('second_configuration', 'llama2-13b', 'noret'): (18.7, 41.4, 39.6, 43.2, 29.4, -12.0, 40.7),
 ('second_configuration', 'llama2-13b-chat', 'noret'): (5.8, 60.7, 58.0, 63.4, 49.4, -11.3, 83.3),
 ('second_configuration', 'llama2-7b', 'ret'): (11.0, 19.4, 17.9, 20.9, 30.0, 10.6, 11.9),
 ('second_configuration', 'llama2-13b', 'ret'): (14.4, 34.3, 32.5, 36.2, 30.2, -4.1, 34.3),
 ('second_configuration', 'llama2-13b-chat', 'ret'): (12.3, 63.1, 60.4, 65.7, 52.1, -11.0, 76.6)}
BL_L4 = {('llama2-7b', 'noret', 'popqa'): (40.2, 44.5, 42.1, 47.0, 41.1, 45.4, 42.9, 47.8),
 ('llama2-7b', 'noret', 'tqa7313'): (35.9, 38.7, 37.6, 39.8, 38.8, 40.1, 39.0, 41.1),
 ('llama2-7b', 'noret', 'tqa11313'): (35.9, 37.4, 36.5, 38.2, 38.8, 39.7, 38.9, 40.6),
 ('llama2-7b', 'noret', 'pubhealth'): (38.2, 55.1, 52.1, 58.0, 40.3, 59.5, 56.7, 62.3),
 ('llama2-7b', 'noret', 'arc'): (45.5, 41.2, 38.1, 44.3, 51.3, 47.2, 44.3, 50.3),
 ('llama2-13b', 'noret', 'popqa'): (40.2, 39.5, 37.0, 42.0, 41.1, 40.4, 37.9, 42.9),
 ('llama2-13b', 'noret', 'tqa7313'): (27.9, 19.7, 18.7, 20.7, 30.8, 21.1, 20.1, 22.1),
 ('llama2-13b', 'noret', 'tqa11313'): (27.9, 18.3, 17.5, 19.1, 30.8, 20.7, 19.8, 21.5),
 ('llama2-13b', 'noret', 'pubhealth'): (43.0, 53.3, 50.2, 56.3, 45.1, 57.8, 54.7, 60.8),
 ('llama2-13b', 'noret', 'arc'): (37.9, 39.0, 35.8, 42.3, 43.7, 45.1, 42.0, 48.2),
 ('llama2-13b-chat', 'noret', 'popqa'): (34.9, 34.3, 31.8, 36.9, 35.8, 35.1, 32.6, 37.7),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (7.1, 5.1, 4.1, 6.1, 10.0, 6.5, 5.5, 7.4),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (7.1, 3.7, 2.9, 4.5, 10.0, 6.0, 5.3, 6.8),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (23.0, 71.4, 68.6, 74.2, 25.1, 75.9, 73.2, 78.5),
 ('llama2-13b-chat', 'noret', 'arc'): (28.9, 32.9, 29.6, 36.3, 34.7, 39.0, 35.8, 42.3),
 ('llama2-7b', 'ret', 'popqa'): (16.7, 18.6, 16.3, 20.8, 17.6, 19.4, 17.1, 21.8),
 ('llama2-7b', 'ret', 'tqa7313'): (23.9, 24.1, 23.1, 25.1, 26.8, 25.5, 24.5, 26.4),
 ('llama2-7b', 'ret', 'tqa11313'): (23.9, 22.4, 21.7, 23.2, 26.8, 24.8, 24.0, 25.6),
 ('llama2-7b', 'ret', 'pubhealth'): (42.4, 58.9, 55.8, 61.9, 44.5, 63.3, 60.4, 66.2),
 ('llama2-7b', 'ret', 'arc'): (19.3, 47.1, 44.1, 50.2, 25.1, 53.2, 50.3, 56.2),
 ('llama2-13b', 'ret', 'popqa'): (9.2, 15.7, 13.5, 18.0, 10.1, 16.6, 14.3, 18.9),
 ('llama2-13b', 'ret', 'tqa7313'): (19.4, 20.3, 19.3, 21.3, 22.3, 21.7, 20.7, 22.6),
 ('llama2-13b', 'ret', 'tqa11313'): (19.4, 19.1, 18.3, 19.9, 22.3, 21.5, 20.7, 22.2),
 ('llama2-13b', 'ret', 'pubhealth'): (42.2, 57.5, 54.5, 60.6, 44.3, 62.0, 59.0, 64.9),
 ('llama2-13b', 'ret', 'arc'): (41.3, 44.4, 41.4, 47.6, 47.1, 50.5, 47.6, 53.5),
 ('llama2-13b-chat', 'ret', 'popqa'): (3.1, 3.6, 1.4, 5.9, 4.0, 4.5, 2.3, 6.8),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (6.6, 7.9, 6.9, 8.9, 9.5, 9.3, 8.3, 10.2),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (6.6, 5.7, 4.9, 6.5, 9.5, 8.1, 7.3, 8.8),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (20.3, 71.2, 68.4, 73.9, 22.4, 75.6, 72.9, 78.2),
 ('llama2-13b-chat', 'ret', 'arc'): (29.4, 51.4, 48.5, 54.4, 35.2, 57.5, 54.7, 60.3)}
BL_L5 = {('llama2-7b', 'noret', 'pubhealth'): (38.2, 55.1, 52.1, 58.1, 40.3, 59.5, 56.7, 62.4),
 ('llama2-7b', 'noret', 'arc'): (45.5, 38.7, 35.6, 41.8, 51.3, 44.8, 41.9, 47.7),
 ('llama2-13b', 'noret', 'pubhealth'): (43.0, 53.3, 50.2, 56.3, 45.1, 57.7, 54.7, 60.6),
 ('llama2-13b', 'noret', 'arc'): (37.9, 33.4, 30.1, 36.7, 43.7, 39.4, 36.4, 42.6),
 ('llama2-13b-chat', 'noret', 'popqa'): (34.9, 38.5, 35.7, 41.3, 35.8, 39.4, 36.7, 42.1),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (7.1, 12.0, 10.8, 13.1, 10.0, 13.3, 12.2, 14.4),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (7.1, 10.8, 9.9, 11.7, 10.0, 13.2, 12.3, 14.1),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (23.0, 66.1, 63.2, 69.0, 25.1, 70.6, 67.7, 73.4),
 ('llama2-13b-chat', 'noret', 'arc'): (28.9, 45.8, 42.4, 49.3, 34.7, 51.8, 48.5, 55.3),
 ('llama2-7b', 'ret', 'popqa'): (16.7, 21.8, 19.7, 24.0, 17.6, 22.7, 20.4, 25.0),
 ('llama2-7b', 'ret', 'tqa7313'): (23.9, 26.9, 25.9, 28.0, 26.8, 28.3, 27.3, 29.3),
 ('llama2-7b', 'ret', 'tqa11313'): (23.9, 24.6, 23.8, 25.4, 26.8, 27.0, 26.2, 27.8),
 ('llama2-7b', 'ret', 'pubhealth'): (42.4, 60.9, 57.9, 63.9, 44.5, 65.3, 62.4, 68.2),
 ('llama2-7b', 'ret', 'arc'): (19.3, 40.6, 37.5, 43.8, 25.1, 46.7, 43.8, 49.6),
 ('llama2-13b', 'ret', 'popqa'): (9.2, 21.1, 19.0, 23.2, 10.1, 21.9, 19.8, 24.1),
 ('llama2-13b', 'ret', 'tqa7313'): (19.4, 26.8, 25.8, 27.9, 22.3, 28.2, 27.2, 29.2),
 ('llama2-13b', 'ret', 'tqa11313'): (19.4, 20.6, 19.8, 21.4, 22.3, 23.0, 22.2, 23.7),
 ('llama2-13b', 'ret', 'pubhealth'): (42.2, 57.6, 54.6, 60.6, 44.3, 62.0, 59.1, 64.9),
 ('llama2-13b', 'ret', 'arc'): (41.3, 35.6, 32.5, 38.7, 47.1, 41.6, 38.7, 44.7),
 ('llama2-13b-chat', 'ret', 'popqa'): (3.1, -0.9, -2.8, 1.1, 4.0, 0.0, -1.9, 2.0),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (6.6, 4.2, 3.2, 5.1, 9.5, 5.5, 4.6, 6.5),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (6.6, -0.8, -1.5, -0.1, 9.5, 1.6, 0.9, 2.2),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (20.3, 59.6, 56.6, 62.5, 22.4, 64.1, 61.2, 66.9),
 ('llama2-13b-chat', 'ret', 'arc'): (29.4, 39.8, 36.3, 43.5, 35.2, 45.9, 42.4, 49.5)}
BL_L6 = {('llama2-7b', 'noret', 'tqa7313'): (25.3, 39.8, 38.8, 40.9, 41.3, 40.2, 42.3),
 ('llama2-13b', 'noret', 'tqa7313'): (44.7, 20.5, 19.4, 21.5, 21.9, 20.9, 22.9),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (59.8, 5.3, 4.3, 6.4, 6.8, 5.7, 7.8),
 ('llama2-7b', 'ret', 'tqa7313'): (40.3, 24.9, 23.9, 25.9, 26.3, 25.3, 27.2),
 ('llama2-13b', 'ret', 'tqa7313'): (44.2, 20.9, 20.0, 21.9, 22.4, 21.4, 23.3),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (56.9, 8.3, 7.3, 9.3, 9.7, 8.7, 10.7),
 ('llama2-7b', 'noret', 'tqa11313'): (25.6, 38.7, 37.8, 39.5, 41.1, 40.3, 42.0),
 ('llama2-13b', 'noret', 'tqa11313'): (45.1, 19.2, 18.3, 20.0, 21.6, 20.8, 22.5),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (60.3, 3.9, 3.1, 4.8, 6.4, 5.6, 7.2),
 ('llama2-7b', 'ret', 'tqa11313'): (41.0, 23.3, 22.6, 24.1, 25.8, 25.0, 26.6),
 ('llama2-13b', 'ret', 'tqa11313'): (44.5, 19.8, 19.1, 20.6, 22.3, 21.6, 23.1),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (58.3, 6.0, 5.2, 6.8, 8.5, 7.7, 9.3),
 ('llama2-7b', 'noret', 'pubhealth'): (51.7, 20.2, 17.3, 23.1, 24.7, 21.8, 27.5),
 ('llama2-13b', 'noret', 'pubhealth'): (40.8, 31.1, 27.9, 34.2, 35.6, 32.4, 38.6),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (68.2, 3.7, 1.0, 6.4, 8.2, 5.7, 10.6),
 ('llama2-7b', 'ret', 'pubhealth'): (28.8, 43.1, 39.9, 46.4, 47.6, 44.5, 50.7),
 ('llama2-13b', 'ret', 'pubhealth'): (37.0, 34.9, 31.7, 38.1, 39.4, 36.3, 42.4),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (42.9, 29.0, 26.0, 32.2, 33.5, 30.6, 36.5),
 ('llama2-7b', 'noret', 'arc'): (26.3, 42.4, 39.4, 45.6, 48.4, 45.5, 51.4),
 ('llama2-13b', 'noret', 'arc'): (28.5, 40.2, 36.9, 43.4, 46.1, 43.1, 49.2),
 ('llama2-13b-chat', 'noret', 'arc'): (35.0, 33.7, 30.3, 37.1, 39.7, 36.5, 43.0),
 ('llama2-7b', 'ret', 'arc'): (20.4, 48.3, 45.3, 51.4, 54.3, 51.4, 57.2),
 ('llama2-13b', 'ret', 'arc'): (22.8, 45.8, 42.7, 49.0, 51.8, 48.9, 54.8),
 ('llama2-13b-chat', 'ret', 'arc'): (16.0, 52.7, 49.8, 55.7, 58.7, 55.9, 61.6)}
BL_L7 = {('readme_configuration', 'llama2-7b', 'noret', 'popqa'): (10.5, 13.8, 42.1, 39.7, 44.5, 42.9, 40.4, 45.3),
 ('readme_configuration', 'llama2-7b', 'noret', 'tqa7313'): (27.5, 28.6, 39.8, 38.7, 40.9, 41.2, 40.1, 42.3),
 ('readme_configuration', 'llama2-7b', 'noret', 'tqa11313'): (28.2, 29.3, 38.3, 37.5, 39.2, 40.8, 40.0, 41.6),
 ('readme_configuration', 'llama2-13b', 'noret', 'popqa'): (15.5, 17.5, 38.4, 36.0, 40.9, 39.2, 36.7, 41.7),
 ('readme_configuration', 'llama2-13b', 'noret', 'tqa7313'): (46.5, 48.6, 19.9, 18.8, 20.9, 21.3, 20.3, 22.3),
 ('readme_configuration', 'llama2-13b', 'noret', 'tqa11313'): (47.3, 49.2, 18.5, 17.7, 19.3, 20.9, 20.1, 21.8),
 ('readme_configuration', 'llama2-13b-chat', 'noret', 'popqa'): (20.8, 22.3, 33.6, 31.1, 36.1, 34.4, 31.8, 36.9),
 ('readme_configuration', 'llama2-13b-chat', 'noret', 'tqa7313'): (61.1, 63.3, 5.1, 4.1, 6.1, 6.5, 5.5, 7.5),
 ('readme_configuration', 'llama2-13b-chat', 'noret', 'tqa11313'): (61.9, 63.9, 3.7, 2.9, 4.6, 6.2, 5.4, 7.0),
 ('readme_configuration', 'llama2-7b', 'ret', 'popqa'): (36.5, 41.2, 14.7, 12.5, 16.9, 15.5, 13.3, 17.7),
 ('readme_configuration', 'llama2-7b', 'ret', 'tqa7313'): (42.1, 43.7, 24.8, 23.8, 25.8, 26.2, 25.2, 27.1),
 ('readme_configuration', 'llama2-7b', 'ret', 'tqa11313'): (43.1, 44.7, 23.0, 22.2, 23.8, 25.4, 24.7, 26.2),
 ('readme_configuration', 'llama2-13b', 'ret', 'popqa'): (39.3, 41.8, 14.1, 11.9, 16.3, 14.9, 12.7, 17.1),
 ('readme_configuration', 'llama2-13b', 'ret', 'tqa7313'): (45.9, 47.6, 20.9, 19.9, 21.8, 22.2, 21.3, 23.2),
 ('readme_configuration', 'llama2-13b', 'ret', 'tqa11313'): (46.4, 48.0, 19.7, 18.9, 20.4, 22.1, 21.4, 22.9),
 ('readme_configuration', 'llama2-13b-chat', 'ret', 'popqa'): (51.4, 52.1, 3.8, 1.6, 6.0, 4.6, 2.4, 6.9),
 ('readme_configuration', 'llama2-13b-chat', 'ret', 'tqa7313'): (58.3, 60.5, 8.0, 7.0, 9.0, 9.4, 8.4, 10.4),
 ('readme_configuration', 'llama2-13b-chat', 'ret', 'tqa11313'): (59.9, 61.8, 5.9, 5.1, 6.7, 8.3, 7.6, 9.1),
 ('second_configuration', 'llama2-13b-chat', 'noret', 'popqa'): (16.5, 19.4, 36.5, 33.7, 39.2, 37.2, 34.6, 40.0),
 ('second_configuration', 'llama2-13b-chat', 'noret', 'tqa7313'): (54.2, 56.0, 12.5, 11.3, 13.6, 13.9, 12.8, 14.9),
 ('second_configuration', 'llama2-13b-chat', 'noret', 'tqa11313'): (54.8, 56.4, 11.3, 10.4, 12.2, 13.7, 12.8, 14.6),
 ('second_configuration', 'llama2-7b', 'ret', 'popqa'): (33.2, 35.5, 20.4, 18.3, 22.4, 21.2, 19.0, 23.4),
 ('second_configuration', 'llama2-7b', 'ret', 'tqa7313'): (39.2, 40.5, 28.0, 27.0, 29.0, 29.4, 28.3, 30.4),
 ('second_configuration', 'llama2-7b', 'ret', 'tqa11313'): (41.0, 42.3, 25.3, 24.5, 26.1, 27.8, 27.0, 28.6),
 ('second_configuration', 'llama2-13b', 'ret', 'popqa'): (34.0, 36.1, 19.8, 17.7, 21.8, 20.6, 18.5, 22.7),
 ('second_configuration', 'llama2-13b', 'ret', 'tqa7313'): (39.4, 40.7, 27.7, 26.7, 28.8, 29.1, 28.1, 30.1),
 ('second_configuration', 'llama2-13b', 'ret', 'tqa11313'): (45.0, 46.4, 21.2, 20.4, 22.1, 23.7, 22.9, 24.5),
 ('second_configuration', 'llama2-13b-chat', 'ret', 'popqa'): (55.9, 56.3, -0.5, -2.4, 1.5, 0.3, -1.6, 2.3),
 ('second_configuration', 'llama2-13b-chat', 'ret', 'tqa7313'): (62.0, 64.2, 4.2, 3.3, 5.2, 5.6, 4.7, 6.5),
 ('second_configuration', 'llama2-13b-chat', 'ret', 'tqa11313'): (66.4, 68.5, -0.8, -1.6, -0.1, 1.6, 0.9, 2.3)}
BL_L8 = {('popqa', 'llama2-7b', 'noret'): (9.7, 10.5, 11.3, 11.2, 11.1, 10.6, 0.4, -0.7, 1.5, 3, 7, 3),
 ('popqa', 'llama2-13b', 'noret'): (15.7, 14.8, 16.2, 15.2, 15.9, 14.7, -0.3, -1.4, 0.8, 37, 37, 35),
 ('popqa', 'llama2-13b-chat', 'noret'): (20.9, 21.0, 20.4, 20.8, 20.3, 19.9, -0.5, -1.2, 0.4, 210, 201, 202),
 ('popqa', 'llama2-7b', 'ret'): (35.7, 36.8, 37.0, 35.7, 35.2, 35.0, -1.2, -2.7, 0.2, 42, 44, 46),
 ('popqa', 'llama2-13b', 'ret'): (40.2, 38.5, 39.4, 39.0, 39.9, 39.4, 0.1, -1.3, 1.4, 94, 113, 97),
 ('popqa', 'llama2-13b-chat', 'ret'): (51.2, 51.8, 51.3, 50.9, 50.5, 51.2, -0.6, -1.3, 0.1, 461, 502, 451),
 ('tqa7313', 'llama2-7b', 'noret'): (27.6, 28.0, 0.4, -0.8, 1.5, 72),
 ('tqa7313', 'llama2-7b', 'ret'): (42.7, 42.5, -0.2, -1.4, 1.0, 233)}

BL_LABEL = {"llama2-7b": "Llama-2 7B", "llama2-13b": "Llama-2 13B", "llama2-13b-chat": "Llama-2-chat 13B"}
BL_FLABEL = {"popqa": "PopQA", "tqa7313": "TriviaQA (7,313)", "tqa11313": "TriviaQA (11,313)", "pubhealth": "PubHealth", "arc": "ARC-Challenge"}
BL_ROWORDER = [("llama2-7b", "noret"), ("llama2-13b", "noret"), ("llama2-13b-chat", "noret"), ("llama2-7b", "ret"), ("llama2-13b", "ret"), ("llama2-13b-chat", "ret")]
CHAT_RET = ("llama2-13b-chat", "ret")
# values posted by users in the official tracker (issue 44, opening post and comment of 2024-04-24; typed in)
TRACKER_POSTED = {"popqa_ret": 0.3566833452466047, "arc": 0.28498293515358364, "pubhealth": 0.1702127659574468, "popqa_noret": 0.09578270192994996}


def bl_name(m, mode):
    return BL_LABEL[m] + (" + retrieval" if mode == "ret" else "")


def bl_t6(size, f):
    a, b = bl_l(README_CFG, size, *CHAT_RET, f), bl_l(SECOND_CFG, size, *CHAT_RET, f)
    return (a["published"],) + a["lead"] + b["lead"]


def bl_l12(config, m, mode, f):
    c = bl_c(config, m, mode, f)
    return tuple(c["acc"]) + c["stat"]["script"] + (bl_pub(m, mode, f), bl_gap(config, m, mode, f), c["empty"], c["words"])


def bl_l3(config, m, mode):
    c = bl_c(config, m, mode, "pubhealth")
    low = c["stat"]["lowercased"]
    return (c["stat"]["script"][0],) + low + (bl_pub(m, mode, "pubhealth"), bl_pub(m, mode, "pubhealth") - low[0], c["capital"])


def bl_l45(config, m, mode, f):
    a, b = bl_l(config, "7B", m, mode, f), bl_l(config, "13B", m, mode, f)
    return (a["published"],) + a["lead"] + (b["published"],) + b["lead"]


BL_L6_SCORING = {"tqa7313": "empty_removed", "tqa11313": "empty_removed", "pubhealth": "lowercased", "arc": "mapped"}


def bl_l6(m, mode, f):
    v = BL_L6_SCORING[f]
    return (bl_c(README_CFG, m, mode, f)["stat"][v][0],) + bl_l(README_CFG, "7B", m, mode, f, v)["lead"] + bl_l(README_CFG, "13B", m, mode, f, v)["lead"]


def bl_l7(config, m, mode, f):
    st = bl_c(config, m, mode, f)["stat"]
    return (st["script"][0], st["case_ignored"][0]) + bl_l(config, "7B", m, mode, f, "case_ignored")["lead"] + bl_l(config, "13B", m, mode, f, "case_ignored")["lead"]


def bl_l8(f, m, mode):
    a, b, d = bl_batch(f, m, mode)
    if f == "popqa":
        same = [bl_same_text_between(README_CFG, "%s_%s_popqa" % (m, mode), BATCH_CFG, "%s_%s_popqa_bs100" % (m, mode), "seed%d" % k) for k in range(len(a))]
    else:
        same = [bl_same_text_between(BATCH_CFG, "%s_%s_tqa7313" % (m, mode), README_CFG, "%s_%s_tqa7313" % (m, mode), "seed0")]
    return tuple(a) + tuple(b) + d + tuple(same)


def bl_cells(config, files, key=None):
    """The cells of a configuration on the given files, in row order: list of ((model, mode, file), cell)."""
    return [((m, mode, f), bl_c(config, m, mode, f)) for m, mode in BL_ROWORDER for f in files if bl_has(config, m, mode, f)]


def bl_range(values):
    v = list(values)
    return (min(v), max(v))


def bl_count_within(config, files, tol):
    return sum(abs(bl_gap(config, m, mode, f)) <= tol + 1e-9 for (m, mode, f), _ in bl_cells(config, files))


def bl_not_above_zero(config, scoring="script"):
    """Comparisons whose interval is not wholly above zero, as (Self-RAG size, model, mode, file)."""
    out = []
    for size in ("7B", "13B"):
        for m, mode in BL_ROWORDER:
            for f in BL_FILES:
                if bl_has(config, m, mode, f) and (scoring == "script" or scoring in BL_VARIANTS[f]) and bl_l(config, size, m, mode, f, scoring)["lead"][1] <= 0:
                    out.append((size, m, mode, f))
    return out


BL_THREE = [("7B", "llama2-13b-chat", "ret", "popqa"), ("7B", "llama2-13b-chat", "ret", "tqa11313"), ("13B", "llama2-13b-chat", "ret", "popqa")]


def bl_pubhealth_tokens():
    """From outputs/logs/baseline_runs_info.txt, the PubHealth runs: (README configuration runs, of them with
    --max_new_tokens 20, second configuration runs, of them with --max_new_tokens 50). The second configuration's
    runs carry "_paper" in their name."""
    runs = re.findall(r"(?m)^name: (\S+)\ncommand: (.*)$", log_text("baseline_runs_info.txt"))
    pub = [(n, c) for n, c in runs if "health_claims_processed" in c]
    second = [c for n, c in pub if "_paper" in n]
    readme = [c for n, c in pub if "_paper" not in n]
    return (len(readme), sum("--max_new_tokens 20 " in c + " " for c in readme), len(second), sum("--max_new_tokens 50 " in c + " " for c in second))


def bl_info():
    """From outputs/logs/baseline_runs_info.txt: (runs, runs with exit code 0, hours of run time in all, shortest and
    longest run in minutes, distinct GPU models, runs at memory share 0.45, distinct model revisions)."""
    import datetime
    t = log_text("baseline_runs_info.txt")
    st = re.findall(r"start_utc: (\S+)\nend_utc: (\S+)", t)
    p = lambda x: datetime.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ")
    d = [(p(b) - p(a)).total_seconds() for a, b in st]
    return (len(re.findall(r"^===== ", t, flags=re.M)), len(re.findall(r"^exit_code: 0$", t, flags=re.M)), sum(d) / 3600.0, min(d) / 60.0, max(d) / 60.0,
            len(set(re.findall(r"^gpu \(index.*?\): \d, ([^,]+),", t, flags=re.M))), len(re.findall(r"^launcher_env: .*BL_GPU_UTIL=0\.45", t, flags=re.M)),
            tuple(sorted(set(re.findall(r"^model_revision: (\S+)", t, flags=re.M)))))


def bl_seed0_counts():
    """Correct answers of the plain command (seed 0), Llama-2 7B: PopQA with retrieval, ARC-Challenge, PubHealth, PopQA without retrieval."""
    g = lambda name: (int(sum(bl_cell(README_CFG, name)["runs"]["seed0"]["metric_results"])), len(bl_cell(README_CFG, name)["runs"]["seed0"]["metric_results"]))
    return g("llama2-7b_ret_popqa") + g("llama2-7b_noret_arc") + g("llama2-7b_noret_pubhealth") + g("llama2-7b_noret_popqa")


def bl_sr_case():
    out = []
    for f in BL_OPEN:
        for size in ("7B", "13B"):
            out += [100 * float(bl_sr(size, f, "script").mean()), 100 * float(bl_sr(size, f, "case_ignored").mean())]
    return tuple(out)


def bl_lead_changes_sign(config, scoring):
    """Leads that are positive under one scoring and negative under the other. In the second configuration the lead
    of the 13B checkpoint over Llama-2-chat with retrieval on PopQA is exactly zero under the released test."""
    n = 0
    for size in ("7B", "13B"):
        for m, mode in BL_ROWORDER:
            for f in BL_FILES:
                if bl_has(config, m, mode, f) and scoring in BL_VARIANTS[f]:
                    a, b = bl_l(config, size, m, mode, f)["lead"][0], bl_l(config, size, m, mode, f, scoring)["lead"][0]
                    e = 1e-9                                   # a lead of exactly zero (equal counts) is neither positive nor negative
                    n += (a > e and b < -e) or (a < -e and b > e)
    return n


def bl_seed_counts():
    d = lambda config, files: tuple(sorted({c["seeds"] for _, c in bl_cells(config, files)}))
    return (d(README_CFG, BL_FILES), d(SECOND_CFG, ("tqa7313", "tqa11313")), d(SECOND_CFG, ("popqa", "pubhealth", "arc")),
            len(bl_cells(README_CFG, BL_FILES)), len(bl_cells(SECOND_CFG, BL_FILES)))


def _tol(stated, ints=0):
    return (T1,) * (len(stated) - ints) + (0,) * ints


BL_CHECKS = [
    "Section 8, Table 5: the Llama-2 baselines run with the released baseline script, README and second configuration (outputs/per_question/baselines)",
    C("Sec 8, Sec 11", "published Llama-2 open-domain accuracies within 2 points of the README configuration, of 12: TriviaQA read from the 7,313-question file / from the 11,313-question file; PubHealth cells within 2 points, of 6",
      (8, 7, 0), lambda: (bl_count_within(README_CFG, ("popqa", "tqa7313"), 2.0), bl_count_within(README_CFG, ("popqa", "tqa11313"), 2.0), bl_count_within(README_CFG, ("pubhealth",), 2.0))),
    C("Abstract, Sec 11", "ASQA citation recall, points below the published value: 7B with special tokens kept / 13B with special tokens kept / 7B on current libraries as released; all three within one point", (0.92, 0.87, 0.34, True),
      lambda: (lambda d: d + (all(abs(x) < 1.0 for x in d),))(
          (PUB_ASQA["rec"] - lf_ci(FIXB, "rec")[0], PUB_ASQA_13B["rec"] - lf_ci(B13K, "rec")[0], PUB_ASQA["rec"] - lf_ci(NEW, "rec")[0])), (T2, T2, T2, 0)),
    C("Sec 8", "README configuration: comparisons / of them on the three open-domain files / of those, with an interval above zero", (60, 36, 36),
      lambda: (len(bl_lead_list(README_CFG)), len(bl_lead_list(README_CFG, files=BL_OPEN)), sum(x["lead"][1] > 0 for x in bl_lead_list(README_CFG, files=BL_OPEN)))),
    C("Table 5, App L", "second configuration, Self-RAG minus Llama-2-chat with retrieval: PopQA interval includes zero, 7B / 13B; 7B on TriviaQA (11,313): lead / interval wholly below zero; the same with empty references removed: lead, interval / interval includes zero",
      (True, True, -0.8, True, -0.6, -1.4, 0.1, True),
      lambda: (lambda p7, p13, a, b: (p7[1] < 0 < p7[2], p13[1] < 0 < p13[2], a[0], a[2] < 0, b[0], b[1], b[2], b[1] < 0 < b[2]))(
          bl_l(SECOND_CFG, "7B", *CHAT_RET, "popqa")["lead"], bl_l(SECOND_CFG, "13B", *CHAT_RET, "popqa")["lead"],
          bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313")["lead"], bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313", "empty_removed")["lead"]), (0, 0, T1, 0, T1, T1, T1, 0)),
    C("App L", "new tokens allowed on PubHealth, from the command of every baseline run: README configuration, runs / of them with 20; second configuration, runs / of them with 50", (20, 20, 18, 18),
      lambda: bl_pubhealth_tokens()),
    C("Abstract", "Self-RAG ahead of every Llama-2 row with the README command: comparisons / with an interval above zero", (60, 60),
      lambda: (len(bl_lead_list(README_CFG)), sum(x["lead"][1] > 0 for x in bl_lead_list(README_CFG)))),
    C("Sec 5", "the corrections on the baselines (README configuration): empty references removed, loss in TriviaQA accuracy, smallest and largest / digit keys mapped, gain in ARC-Challenge accuracy, smallest and largest",
      (1.3, 2.6, 0.1, 0.7), lambda: bl_range(c["stat"]["script"][0] - c["stat"]["empty_removed"][0] for _, c in bl_cells(README_CFG, ("tqa7313", "tqa11313")))
      + bl_range(c["stat"]["mapped"][0] - c["stat"]["script"][0] for _, c in bl_cells(README_CFG, ("arc",))), (T1,) * 4),
    *[C("Table 5", f"Self-RAG {size} minus Llama-2-chat 13B with retrieval, {BL_FLABEL[f]}: published / README configuration (lead, lower, upper) / second configuration (lead, lower, upper)", BL_T7[(size, f)],
        (lambda size=size, f=f: bl_t6(size, f)), (T2,) + (T1,) * 6) for size in ("7B", "13B") for f in BL_OPEN],
    C("Sec 8, App L", "seeds per cell: README configuration, every cell / second configuration, the TriviaQA cells / its other cells; cells: README / second configuration", ((3,), (2,), (3,), 30, 24), bl_seed_counts),
    C("App L", "open-domain cells, README configuration: ours minus published, largest (Llama-2 13B without retrieval, TriviaQA 11,313) / published minus ours, largest (Llama-2 13B with retrieval, PopQA) / these are the extremes of the 18 cells", (8.8, 6.4, True),
      lambda: (-bl_gap(README_CFG, "llama2-13b", "noret", "tqa11313"), bl_gap(README_CFG, "llama2-13b", "ret", "popqa"),
               bl_range(bl_gaps(README_CFG, BL_OPEN)) == (bl_gap(README_CFG, "llama2-13b", "noret", "tqa11313"), bl_gap(README_CFG, "llama2-13b", "ret", "popqa"))), (T1, T1, 0)),
    C("Sec 8, App L", "published open-domain values within 1.0 / 2.0 points, of 12: TriviaQA read from the 7,313-question file; from the 11,313-question file", (4, 8, 6, 7),
      lambda: (bl_count_within(README_CFG, ("popqa", "tqa7313"), 1.0), bl_count_within(README_CFG, ("popqa", "tqa7313"), 2.0),
               bl_count_within(README_CFG, ("popqa", "tqa11313"), 1.0), bl_count_within(README_CFG, ("popqa", "tqa11313"), 2.0))),
    C("App L", "open-domain cells, README configuration: largest difference between the seeds of a cell, points", 1.7,
      lambda: max(max(c["acc"]) - min(c["acc"]) for _, c in bl_cells(README_CFG, BL_OPEN)), T1),
    C("App L", "PubHealth, README configuration: lowest and highest accuracy as scripted / lowest and highest published value (typed in)", (0.5, 18.6, 29.4, 52.1),
      lambda: bl_range(c["stat"]["script"][0] for _, c in bl_cells(README_CFG, ("pubhealth",))) + bl_range(bl_pub(m, mode, "pubhealth") for m, mode in BL_ROWORDER), (T1, T1, 0, 0)),
    C("App L", "the corrections of Section 5 applied to both systems (README configuration): change of the lead, smallest and largest, over empty references removed (24 comparisons) and digit keys mapped (12) / comparisons / leads that grow", (0.2, 1.4, 36, 36),
      lambda: (lambda v: (min(v), max(v), len(v), sum(x > 0 for x in v)))(
          [bl_l(README_CFG, s_, m, mode, f, BL_L6_SCORING[f])["lead"][0] - bl_l(README_CFG, s_, m, mode, f)["lead"][0]
           for s_ in ("7B", "13B") for m, mode in BL_ROWORDER for f in ("tqa7313", "tqa11313", "arc")]), (T1, T1, 0, 0)),
    C("Sec 8, App L", "PubHealth, README configuration, predictions lower-cased: the 7B checkpoint's five leads other than that over Llama-2-chat without retrieval, lowest and highest / the same as scripted, lowest and highest / leads of both checkpoints with an interval above zero, of 12", (20.2, 43.1, 53.3, 71.2, 12),
      lambda: (lambda K: bl_range(bl_l(README_CFG, "7B", m, mode, "pubhealth", "lowercased")["lead"][0] for m, mode in K) + bl_range(bl_l(README_CFG, "7B", m, mode, "pubhealth")["lead"][0] for m, mode in K)
               + (sum(bl_l(README_CFG, s_, m, mode, "pubhealth", "lowercased")["lead"][1] > 0 for s_ in ("7B", "13B") for m, mode in BL_ROWORDER),))(
          [k for k in BL_ROWORDER if k != ("llama2-13b-chat", "noret")]), (T1, T1, T1, T1, 0)),
    C("Sec 8, App L", "Self-RAG 7B over Llama-2-chat without retrieval on PubHealth: lead as scripted / with predictions lower-cased / in the published table", (71.4, 3.7, 23.0),
      lambda: (bl_l(README_CFG, "7B", "llama2-13b-chat", "noret", "pubhealth")["lead"][0], bl_l(README_CFG, "7B", "llama2-13b-chat", "noret", "pubhealth", "lowercased")["lead"][0],
               bl_l(README_CFG, "7B", "llama2-13b-chat", "noret", "pubhealth")["published"]), (T1, T1, T2)),
    C("Sec 8, App L", "second configuration: comparisons / with an interval above zero / the others are 7B on PopQA, 7B on TriviaQA (11,313) and 13B on PopQA, against Llama-2-chat with retrieval / 7B on TriviaQA (11,313): points behind, interval wholly below zero",
      (48, 45, True, 0.8, True), lambda: (len(bl_lead_list(SECOND_CFG)), sum(x["lead"][1] > 0 for x in bl_lead_list(SECOND_CFG)), bl_not_above_zero(SECOND_CFG) == BL_THREE,
                                           -bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313")["lead"][0], bool(bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313")["lead"][2] < 0)), (0, 0, 0, T1, 0)),
    C("Sec 8", "the published numbers of Llama-2-chat with retrieval on the open-domain files are within 2 points of the README configuration: largest distance below 2", True,
      lambda: bool(max(abs(bl_gap(README_CFG, *CHAT_RET, f)) for f in BL_OPEN) < 2.0)),
    C("Sec 8, App L", "numbers posted in the official tracker equal our seed-0 results (Llama-2 7B): correct answers and questions, PopQA with retrieval / ARC-Challenge / PubHealth; PopQA without retrieval: ours, where the posted value corresponds to 134",
      (499, 1399, 334, 1172, 168, 987, 136, 1399), bl_seed0_counts),
    C("Sec 8, App L", "the three posted values equal our seed-0 accuracies to the last posted digit / the posted PopQA value without retrieval corresponds to 134 correct answers", (True, True, True, 134),
      lambda: (lambda g: (abs(g[0] / g[1] - TRACKER_POSTED["popqa_ret"]) < 1e-15, abs(g[2] / g[3] - TRACKER_POSTED["arc"]) < 1e-15,
                          abs(g[4] / g[5] - TRACKER_POSTED["pubhealth"]) < 1e-15, round(TRACKER_POSTED["popqa_noret"] * g[7])))(bl_seed0_counts())),

    "Appendix L: every cell of the first two configurations, the leads under each scoring, seeds and batch size",
    C("App L", "the last, partial batch at the default batch size of 5: PubHealth claims that keep the post-processed answer", 2, lambda: 987 % 5),
    C("App L", "released baseline cell files / runs / runs whose lists do not all have the cell's number of questions / questions whose score differs between the script's test and the Self-RAG scoring path", (62, 178, 0, 0), bl_inventory),
    C("App L, Table A1", "baseline runs of the first two configurations in the released run records / with exit code 0 / hours of run time in all / shortest and longest run, minutes / GPU models / runs at memory share 0.45 / model revisions (Table A1)",
      (178, 178, 25.1, 0.9, 70.5, 1, 5, ("01c7f73d771dfac7d292323805ebc428287df4f9", "5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1", "a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8")), bl_info, (0, 0, T1, T1, T1, 0, 0, 0)),
    C("App L", "Self-RAG's closed-set answers: PubHealth answers that are exactly true or false, 7B / 13B, of 987; ARC-Challenge answers that are a single letter A to D, 7B / 13B, of 1,172", (987, 987, 1168, 1172),
      lambda: tuple(sum(p in ("true", "false") for p in load(r)["preds"]) for r in (PUB7, PUB13)) + tuple(sum(p in ("A", "B", "C", "D") for p in load(r)["preds"]) for r in (ARC7, ARC13))),
    C("App L", "jobs of the first attempt at seeds 1 and 2 that stopped at start-up (released list)", 31, lambda: len([x for x in log_text("baseline_first_attempt_stopped_jobs.txt").split("\n") if x.strip()])),
    C("App L", "the plain command repeated on another GPU, and the launcher with seed 0: questions with the same answer text, of all (PubHealth without retrieval; PopQA with retrieval), Llama-2 7B", ((987, 987), (987, 987), (1399, 1399), (1399, 1399)),
      lambda: (bl_same_text(README_CFG, "llama2-7b_noret_pubhealth", "seed0", "seed0_repeat"), bl_same_text(README_CFG, "llama2-7b_noret_pubhealth", "seed0", "seed0_launcher"),
               bl_same_text(README_CFG, "llama2-7b_ret_popqa", "seed0", "seed0_repeat"), bl_same_text(README_CFG, "llama2-7b_ret_popqa", "seed0", "seed0_launcher"))),
    *[C("Table L1", f"{bl_name(m, mode)}, {BL_FLABEL[f]}: accuracy per seed / mean, lower, upper / published / published minus ours / empty answers % / words per answer", BL_L1[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: bl_l12(README_CFG, m, mode, f)), T1) for (m, mode, f) in BL_L1],
    C("App L", "open-domain cells of Table L1 within 0.5 / 1.0 / 2.0 points of the published value, of 18", (3, 7, 11),
      lambda: tuple(bl_count_within(README_CFG, BL_OPEN, t) for t in (0.5, 1.0, 2.0))),
    C("App L", "empty answers, README configuration: with retrieval, lowest and highest share over the 15 cells / without retrieval, highest share", (4.1, 36.6, 2.5),
      lambda: bl_range(c["empty"] for k, c in bl_cells(README_CFG, BL_FILES) if k[1] == "ret") + (max(c["empty"] for k, c in bl_cells(README_CFG, BL_FILES) if k[1] == "noret"),), (T1,) * 3),
    *[C("Table L2", f"{bl_name(m, mode)}, {BL_FLABEL[f]}: accuracy per seed / mean, lower, upper / published / published minus ours / empty answers % / words per answer", BL_L2[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: bl_l12(SECOND_CFG, m, mode, f)), T1) for (m, mode, f) in BL_L2],
    C("App L", "second configuration: cells within 1.0 point of the published value, of 24 / PubHealth, lowest and highest accuracy / ARC-Challenge, lowest and highest", (0, 5.8, 18.7, 21.4, 33.8),
      lambda: (bl_count_within(SECOND_CFG, BL_FILES, 1.0),) + bl_range(c["stat"]["script"][0] for _, c in bl_cells(SECOND_CFG, ("pubhealth",)))
      + bl_range(c["stat"]["script"][0] for _, c in bl_cells(SECOND_CFG, ("arc",))), (0, T1, T1, T1, T1)),
    C("App L", "second against README configuration on the open-domain files: cells of the two pre-trained models with retrieval that are lower, of 6 / Llama-2-chat without retrieval lower, of 3 / with retrieval higher, of 3", (6, 3, 3),
      lambda: (sum(bl_c(SECOND_CFG, m, "ret", f)["stat"]["script"][0] < bl_c(README_CFG, m, "ret", f)["stat"]["script"][0] for m in ("llama2-7b", "llama2-13b") for f in BL_OPEN),
               sum(bl_c(SECOND_CFG, "llama2-13b-chat", "noret", f)["stat"]["script"][0] < bl_c(README_CFG, "llama2-13b-chat", "noret", f)["stat"]["script"][0] for f in BL_OPEN),
               sum(bl_c(SECOND_CFG, *CHAT_RET, f)["stat"]["script"][0] > bl_c(README_CFG, *CHAT_RET, f)["stat"]["script"][0] for f in BL_OPEN))),
    *[C("Table L3", f"PubHealth, {bl_name(m, mode)}, {'README' if cfg == README_CFG else 'second'} configuration: as scripted / lower-cased (mean, lower, upper) / published / published minus lower-cased / answers with a capitalised label %",
        BL_L3[(cfg, m, mode)], (lambda cfg=cfg, m=m, mode=mode: bl_l3(cfg, m, mode)), T1) for (cfg, m, mode) in BL_L3],
    C("App L", "lower-casing the prediction, README configuration: rise of the baselines' PubHealth accuracy, smallest and largest / published minus lower-cased, lowest and highest / every PubHealth answer of Self-RAG is lower-case already, 7B and 13B",
      (15.7, 67.7, -18.8, 9.2, True, True),
      lambda: bl_range(c["stat"]["lowercased"][0] - c["stat"]["script"][0] for _, c in bl_cells(README_CFG, ("pubhealth",)))
      + bl_range(bl_pub(k[0], k[1], "pubhealth") - c["stat"]["lowercased"][0] for k, c in bl_cells(README_CFG, ("pubhealth",)))
      + tuple(all(p == p.lower() for p in load(r)["preds"]) for r in (PUB7, PUB13)), (T1, T1, T1, T1, 0, 0)),
    *[C("Table L4", f"Self-RAG minus {bl_name(m, mode)}, {BL_FLABEL[f]}, README configuration: 7B published / ours, lower, upper; 13B published / ours, lower, upper", BL_L4[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: bl_l45(README_CFG, m, mode, f)), (T2, T1, T1, T1) * 2) for (m, mode, f) in BL_L4],
    C("App L", "Table L4: intervals above zero, of 60 / single seeds with a lead of zero or less / the two smallest leads are 7B over Llama-2-chat with retrieval on PopQA and over Llama-2-chat without retrieval on TriviaQA (11,313)", (60, 0, True),
      lambda: (sum(x["lead"][1] > 0 for x in bl_lead_list(README_CFG)), sum(min(x["per_seed"]) <= 0 for x in bl_lead_list(README_CFG)),
               sorted(bl_lead_list(README_CFG), key=lambda x: x["lead"][0])[:2] == [bl_l(README_CFG, "7B", *CHAT_RET, "popqa"), bl_l(README_CFG, "7B", "llama2-13b-chat", "noret", "tqa11313")])),
    *[C("Table L5", f"Self-RAG minus {bl_name(m, mode)}, {BL_FLABEL[f]}, second configuration: 7B published / ours, lower, upper; 13B published / ours, lower, upper", BL_L5[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: bl_l45(SECOND_CFG, m, mode, f)), (T2, T1, T1, T1) * 2) for (m, mode, f) in BL_L5],
    C("App L", "Table L5: intervals above zero, of 48 / on the 7,313-question TriviaQA file both checkpoints stay ahead of Llama-2-chat with retrieval / the chat prompt and ten passages raise that baseline by, points: 7,313-question file, 11,313-question file",
      (45, True, True, 3.7, 6.5),
      lambda: (sum(x["lead"][1] > 0 for x in bl_lead_list(SECOND_CFG)),) + tuple(bool(bl_l(SECOND_CFG, s_, *CHAT_RET, "tqa7313")["lead"][1] > 0) for s_ in ("7B", "13B"))
      + tuple(bl_c(SECOND_CFG, *CHAT_RET, f)["stat"]["script"][0] - bl_c(README_CFG, *CHAT_RET, f)["stat"]["script"][0] for f in ("tqa7313", "tqa11313")), (0, 0, 0, T1, T1)),
    C("App L", "second configuration, 7B over Llama-2-chat with retrieval on TriviaQA (11,313): lead with seed 0 / with seed 1", (-0.9, -0.7),
      lambda: tuple(bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313")["per_seed"]), (T1, T1)),
    *[C("Table L6", f"{bl_name(m, mode)}, {BL_FLABEL[f]}, both systems rescored ({BL_L6_SCORING[f].replace('_', ' ')}): baseline accuracy / 7B lead, lower, upper / 13B lead, lower, upper", BL_L6[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: bl_l6(m, mode, f)), T1) for (m, mode, f) in BL_L6],
    C("App L", "empty references removed, TriviaQA: loss of the baselines, smallest and largest / of Self-RAG, smallest and largest; digit keys mapped, ARC-Challenge: gain of the baselines, smallest and largest / of Self-RAG 7B and 13B",
      (1.3, 2.6, 1.0, 1.3, 0.1, 0.7, 1.5, 1.5),
      lambda: bl_range(c["stat"]["script"][0] - c["stat"]["empty_removed"][0] for _, c in bl_cells(README_CFG, ("tqa7313", "tqa11313")))
      + bl_range(-defect(r, "empty_removed")[1] for r in (TQW, TQF, TQW13, TQF13)) + bl_range(c["stat"]["mapped"][0] - c["stat"]["script"][0] for _, c in bl_cells(README_CFG, ("arc",)))
      + (defect(ARC7, "mapped")[1], defect(ARC13, "mapped")[1]), (T1,) * 8),
    C("App L", "second configuration, the same corrections: change of the lead, smallest and largest / 7B over Llama-2-chat with retrieval on TriviaQA (11,313) with empty references removed: lead, lower, upper", (0.2, 1.3, -0.6, -1.4, 0.1),
      lambda: bl_range(bl_l(SECOND_CFG, s_, m, mode, f, BL_L6_SCORING[f])["lead"][0] - bl_l(SECOND_CFG, s_, m, mode, f)["lead"][0]
                       for s_ in ("7B", "13B") for m, mode in BL_ROWORDER for f in ("tqa7313", "tqa11313", "arc") if bl_has(SECOND_CFG, m, mode, f))
      + bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313", "empty_removed")["lead"], (T1,) * 5),
    *[C("Table L7", f"{bl_name(m, mode)}, {'README' if cfg == README_CFG else 'second'} configuration, {BL_FLABEL[f]}: released test / case ignored / 7B lead with case ignored, lower, upper / 13B lead, lower, upper", BL_L7[(cfg, m, mode, f)],
        (lambda cfg=cfg, m=m, mode=mode, f=f: bl_l7(cfg, m, mode, f)), T1) for (cfg, m, mode, f) in BL_L7],
    C("App L", "case ignored, README configuration: rise of the baselines' open-domain accuracy, smallest and largest / of Self-RAG, smallest and largest / change of the lead, lowest and highest / leads with an interval above zero, of 36",
      (0.6, 4.7, 0.8, 2.3, -3.9, 1.1, 36),
      lambda: bl_range(c["stat"]["case_ignored"][0] - c["stat"]["script"][0] for _, c in bl_cells(README_CFG, BL_OPEN))
      + bl_range(100 * float((bl_sr(s_, f, "case_ignored") - bl_sr(s_, f, "script")).mean()) for s_ in ("7B", "13B") for f in BL_OPEN)
      + bl_lead_shift(README_CFG, "case_ignored", BL_OPEN) + (sum(x["lead"][1] > 0 for x in bl_lead_list(README_CFG, "case_ignored", BL_OPEN)),), (T1,) * 6 + (0,)),
    C("App L", "Self-RAG, released test / case ignored: PopQA 7B, 13B; TriviaQA (7,313) 7B, 13B; TriviaQA (11,313) 7B, 13B", (55.0, 55.9, 55.9, 56.7, 66.2, 68.5, 67.5, 69.8, 65.6, 67.7, 67.9, 70.1), bl_sr_case, T1),
    C("App L", "case ignored, second configuration: the comparisons not above zero are the same three as in Table L5 / leads that change between positive and negative, README configuration / second configuration", (True, 0, 0),
      lambda: (bl_not_above_zero(SECOND_CFG, "case_ignored") == BL_THREE, bl_lead_changes_sign(README_CFG, "case_ignored"), bl_lead_changes_sign(SECOND_CFG, "case_ignored"))),
    *[C("Table L8", f"batch size 5 and 100, {bl_name(m, mode)}, {BL_FLABEL[f]}: accuracy per seed at 5 / at 100 / difference, lower, upper / identical answer texts per seed", BL_L8[(f, m, mode)],
        (lambda f=f, m=m, mode=mode: bl_l8(f, m, mode)), _tol(BL_L8[(f, m, mode)], 3 if f == "popqa" else 1)) for (f, m, mode) in BL_L8],
    C("App L", "Table L8: rows whose interval includes zero, of 8", 8,
      lambda: sum(bl_batch(f, m, mode)[2][1] <= 0 <= bl_batch(f, m, mode)[2][2] for (f, m, mode) in BL_L8)),
]
BL_SAVED = [
    C("saved", "outputs/tables/baselines/runs.csv: rows / released runs / cells that differ from this kit's recomputation", (178, 178, 0), bl_csv_runs),
    C("saved", "outputs/tables/baselines/cells.csv: rows / cells that differ from this kit's recomputation", (54, 0), bl_csv_cells),
    C("saved", "outputs/tables/baselines/leads.csv: rows / cells that differ from this kit's recomputation", (256, 0), bl_csv_leads),
    C("saved", "outputs/tables/baselines/batch_check.csv: rows / cells that differ from this kit's recomputation", (8, 0), bl_csv_batch),
]
def bl_data_card():
    """The counts that outputs/README.md states for the baseline files: (runs with retrieval, released answers of
    those runs, of them with a verbatim span of 60 or more characters of the passages in their prompt, released
    answers of all runs that repeat their own question)."""
    R = bl_all_runs()
    ret = [r for _, name, _, r, _, _ in R if "_ret_" in name]
    return (len(ret), sum(len(r["preds"]) - len(r["withheld"]) for r in ret), sum(int(r["answers_with_passage_span"]) for r in ret),
            sum(int(r["answers_with_question"]) for _, _, _, r, _, _ in R))


def bl_ids_aligned():
    """Cell files whose question identifiers equal those of our Self-RAG run of the same evaluation file, in its order
    (the paired comparisons of Section 8 rest on this order)."""
    n = 0
    for config in bl_sampled_configs():
        for fn in sorted(os.listdir(os.path.join(BL_DIR, config))):
            name = fn[:-len(".json.gz")]
            f = next(x for x in BL_FILES if name.endswith("_" + x) or ("_%s_" % x) in name)
            n += bl_cell(config, name)["ids"] == load(BL_SR[("7B", f)])["ids"]
    return n


BL_SAVED.append(C("files", "baseline cell files whose question identifiers are those of our Self-RAG run of the same evaluation file, in its order, of 62", 62, bl_ids_aligned))
BL_SAVED.append(C("files", "baseline files of the first two configurations and the batch-size check, as outputs/README.md states: runs with retrieval / their released answers / of them with a verbatim span of the passages in their prompt / released answers of all runs that repeat their own question",
                  (96, 365927, 23910, 8177), bl_data_card))
BL_SAVED.append(C("App K", "outputs/tables/content_counts.json: released baseline answers / of them repeating their question / texts of the ten runs of Table 2 that repeat their question / passage answers of those runs / of them holding 60 or more characters of their passage / of those from passages without a retriever identifier / Self-RAG run files counted / their texts that repeat their question",
                  (759319, 25588, 733, 422090, 6776, 2925, 44, 861), content_counts_saved))
BL_SAVED.append(C("App K", "baseline answers of the first two configurations and the batch-size check: all / withheld for identifier-like text and scored from the saved score / cell files with at least one, of 62; by pattern: address or prompt, handle, IP address, profile or account link, user-path link, home folder of a named user, telephone-like number / runs whose list of withheld answers is not the list of its markers",
                  (648550, 1351, 35, 50, 81, 5, 1126, 110, 25, 0, 0), bl_withheld))
BL_SAVED.append(C("saved", "outputs/tables/withheld/baseline_withheld.csv: rows / cells that differ from the files", (63, 0), bl_withheld_csv))
BL_SAVED.append(C("files", "generated texts under outputs/per_question: files read / markers of withheld answers / released texts that match a pattern of analysis/identifier_patterns.py / markers of a wrong form",
                  (204, 1795, 0, 0), released_text_scan))
BL_DATA = [
    C("flags", "baseline runs: runs / answers scored again from their released text / answers that are withheld and keep the saved score / questions whose saved score differs from the script's test recomputed from the released text and the reference answers / derived flags that differ from their recomputation", (178, 647199, 1351, 0, 0), bl_recomputed),
    C("flags", "the case-ignored flags of the six open-domain Self-RAG runs: questions that differ from their recomputation", 0, bl_sr_case_recomputed),
    C("App K", "the ten runs of Table 2, recounted from the released text and the evaluation files: texts that repeat their question / passage answers / with 60 or more characters of their passage / of those without a retriever identifier / the same two for PopQA 7B", (733, 422090, 6776, 2925, 323, 179), content_counts_recomputed),
]

# ---- the third baseline configuration: one greedy run per cell with a patched copy of the baseline script; our
# reading of the original paper's description (outputs/per_question/baselines/third_configuration). The rules
# below are written again here; they are not imported from analysis/.
THIRD_CFG = "third_configuration"
C3_NAME = re.compile(r"^(llama2-(?:7b|13b|13b-chat))_(noret|ret)_(popqa|tqa7313|tqa11313|pubhealth|arc)\.json\.gz$")
C3_CORR = {"tqa7313": "empty_removed", "tqa11313": "empty_removed", "arc": "mapped"}     # Self-RAG's flag for the corrected scoring
C3_RULES = ("primary", "primary+corr", "C1", "C2", "C3", "C4", "C5", "C6")
_LETTER = re.compile(r"(?<![A-Za-z0-9])[ABCD](?![A-Za-z0-9])")


@memo
def c3_cells():
    """{(model, mode, file): cell file} of the third configuration. The cells come from the file names."""
    d = os.path.join(BL_DIR, THIRD_CFG)
    if not os.path.isdir(d):
        raise Missing("baselines/" + THIRD_CFG)
    out = {}
    for fn in sorted(os.listdir(d)):
        m = C3_NAME.match(fn)
        if not m:
            raise Missing("a file of baselines/%s with an unexpected name: %s" % (THIRD_CFG, fn))
        out[m.groups()] = bl_cell(THIRD_CFG, fn[:-len(".json.gz")])
    return out


def c3_all_runs():
    """(model, mode, file, run label, run, cell file) for every released run of the third configuration."""
    return [(m, mode, f, label, r, c) for (m, mode, f), c in c3_cells().items() for label, r in c["runs"].items()]


@memo
def c3_pick(m, mode, f):
    """(run, positions) of a table cell. Without retrieval the 7,313 TriviaQA questions were not run separately:
    the cell is read, by question identifier, from the run on the 11,313-question file."""
    cells = c3_cells()
    if (m, mode, f) in cells:
        return cells[(m, mode, f)]["runs"]["greedy"], None
    if f == "tqa7313" and mode == "noret" and (m, mode, "tqa11313") in cells:
        big, small = cells[(m, mode, "tqa11313")], load(BL_SR[("7B", "tqa7313")])["ids"]
        pos = {q: i for i, q in enumerate(big["ids"])}
        if len(pos) != len(big["ids"]) or any(q not in pos for q in small):
            raise Missing("identifiers of the 7,313 questions in the 11,313-question run")
        return big["runs"]["greedy"], [pos[q] for q in small]
    raise Missing("baselines/%s/%s_%s_%s" % (THIRD_CFG, m, mode, f))


def _c3_sel(m, mode, f, values):
    run, keep = c3_pick(m, mode, f)
    v = np.array(values(run))
    return v if keep is None else v[keep]


def c3_rules(m, mode, f):
    return [k for k in C3_RULES + ("C1+corr", "C2+corr", "C4+corr", "C5+corr", "C6+corr") if k in c3_pick(m, mode, f)[0]["scores"]]


def c3_v(m, mode, f, rule="primary"):
    return _c3_sel(m, mode, f, lambda r: r["scores"][rule]).astype(float)


def c3_flag(m, mode, f, name):
    return _c3_sel(m, mode, f, lambda r: r["format"][name]).astype(float)


def c3_tok(m, mode, f, name):
    return _c3_sel(m, mode, f, lambda r: r["tokens"][name])


@memo
def c3_file(f):
    """Everything with an interval on one evaluation file:
    acc[(model, mode, rule)], lead[(Self-RAG size, model, mode, rule)], move[(configuration, model, mode, 'own' or 'same')]
    = (mean, lower, upper); old[(configuration, model, mode, 'own' or 'same')] = accuracy of the earlier configuration."""
    X, keys, old = [], [], {}
    for m, mode in BL_ROWS:
        S = {k: c3_v(m, mode, f, k) for k in c3_rules(m, mode, f)}
        if int((S["primary"] != _c3_sel(m, mode, f, lambda r: r["metric_results"])).sum()):
            raise Missing("the saved score is not the primary rule: %s %s %s" % (m, mode, f))
        for k, v in S.items():
            X.append(v)
            keys.append(("acc", m, mode, k))
            for size in ("7B", "13B"):
                X.append(bl_sr(size, f, C3_CORR[f] if (k.endswith("+corr") and f in C3_CORR) else "script") - v)
                keys.append(("lead", size, m, mode, k))
        for cfg in (README_CFG, SECOND_CFG):
            c = bl_cell(cfg if bl_has(cfg, m, mode, f) else README_CFG, "%s_%s_%s" % (m, mode, f))   # second = README where nothing changed
            o = bl_vec(c).mean(axis=0)
            old[(cfg, m, mode, "own")] = 100 * float(o.mean())
            X.append(S["primary"] - o)
            keys.append(("move", cfg, m, mode, "own"))
            if f == "pubhealth":
                same = bl_vec(c, "lowercased").mean(axis=0)
                old[(cfg, m, mode, "same")] = 100 * float(same.mean())
                X.append(S["primary"] - same)
                keys.append(("move", cfg, m, mode, "same"))
            if f == "arc":
                old[(cfg, m, mode, "same")] = old[(cfg, m, mode, "own")]
                X.append(S["C1"] - o)
                keys.append(("move", cfg, m, mode, "same"))
    out = dict(acc={}, lead={}, move={}, old=old)
    for k, r in zip(keys, ci_many(X)):
        out[k[0]][k[1:]] = r
    return out


def c3_acc(m, mode, f, rule="primary"):
    return c3_file(f)["acc"][(m, mode, rule)]


def c3_lead(size, m, mode, f, rule="primary"):
    return c3_file(f)["lead"][(size, m, mode, rule)]


def c3_gap(m, mode, f):
    return bl_pub(m, mode, f) - c3_acc(m, mode, f)[0]


def c3_leads(rule, files=BL_FILES, rows=None):
    """[(size, model, mode, file, (lead, lower, upper))] for every comparison the rule is defined for."""
    return [(size, m, mode, f, c3_lead(size, m, mode, f, rule)) for size in ("7B", "13B") for m, mode in (rows or BL_ROWORDER) for f in files
            if rule in c3_rules(m, mode, f)]


def c3_verdicts(rule, files=BL_FILES, rows=None):
    """(comparisons, interval above zero, interval includes zero, interval below zero)."""
    L = [x[4] for x in c3_leads(rule, files, rows)]
    return (len(L), sum(x[1] > 0 for x in L), sum(x[1] <= 0 <= x[2] for x in L), sum(x[2] < 0 for x in L))


def c3_not_above(rule):
    return [(size, m, mode, f) for size, m, mode, f, x in c3_leads(rule) if x[1] <= 0]


def c3_share(m, mode, f, name):
    return 100 * float(c3_flag(m, mode, f, name).mean())


PRE_RET = [("llama2-7b", "ret"), ("llama2-13b", "ret")]
PRE_NORET = [("llama2-7b", "noret"), ("llama2-13b", "noret")]
CHAT = [("llama2-13b-chat", "noret"), ("llama2-13b-chat", "ret")]


def c3_t5(size, f):
    return c3_lead(size, *CHAT_RET, f) + c3_lead(size, *CHAT_RET, f, "C5")


def c3_l10(m, mode, f):
    a = c3_acc(m, mode, f)
    return (bl_pub(m, mode, f),) + a + (c3_gap(m, mode, f), c3_acc(m, mode, f, "C4")[0]) + \
        ((c3_acc(m, mode, f, "C5")[0],) if "C5" in c3_rules(m, mode, f) else ()) + (c3_share(m, mode, f, "empty"),)


def c3_l11(m, mode, f):
    return (c3_acc(m, mode, f)[0], c3_acc(m, mode, f, "C3" if f == "pubhealth" else "C1")[0]) + ((c3_acc(m, mode, f, "C2")[0],) if f == "arc" else ()) + \
        (c3_acc(m, mode, f, "C5")[0], c3_share(m, mode, f, "one_class"), c3_share(m, mode, f, "no_class"))


def c3_l12(m, mode, f):
    pub = lambda size: BL_PUBLISHED_SR[size][BL_COLUMN[f]] - bl_pub(m, mode, f)
    return (pub("7B"),) + c3_lead("7B", m, mode, f) + (pub("13B"),) + c3_lead("13B", m, mode, f)


def c3_l13(m, mode, f):
    out = ()
    for size in ("7B", "13B"):
        out += c3_lead(size, m, mode, f, "C4") + (c3_lead(size, m, mode, f, "C5") if "C5" in c3_rules(m, mode, f) else ())
    return out


def c3_l14(m, mode, f):
    F = c3_file(f)
    return (F["old"][(README_CFG, m, mode, "own")], F["old"][(SECOND_CFG, m, mode, "own")], c3_acc(m, mode, f)[0]) + \
        F["move"][(README_CFG, m, mode, "own")] + F["move"][(SECOND_CFG, m, mode, "own")]


def c3_l14n(f):
    k = CHAT_RET + (f,)
    return (c3_acc(*k)[0], c3_acc(*k, "C5")[0], c3_acc(*k, "C6")[0], c3_words(*k, "kept"), c3_words(*k, "uncut"), c3_words(*k, "next_paragraph"),
            c3_sr_words("7B", f), c3_sr_words("13B", f)) + c3_lead("7B", *k, "C6") + c3_lead("13B", *k, "C6")


def c3_cut(raw):
    t = raw.split("\n\n")[0].replace("</s>", "")
    return t[1:] if t[:1] == " " else t


def c3_next_paragraph(raw):
    """The second post hoc check: the first paragraph of the generation, or the second if the first ends with a colon."""
    p = [x for x in re.split(r"\n\s*\n", raw.strip()) if x.strip()]
    if not p:
        return ""
    return p[1] if p[0].strip().endswith(":") and len(p) > 1 else p[0]


def c3_words_of(raws):
    return {"kept": [len(c3_cut(r).split()) for r in raws], "uncut": [len(r.split()) for r in raws], "next_paragraph": [len(c3_next_paragraph(r).split()) for r in raws]}


def c3_words(m, mode, f, name):
    """Mean words per answer: kept text, uncut text or the paragraph after an opening line (counted at export on the original text)."""
    return float(_c3_sel(m, mode, f, lambda r: r["words"][name]).mean())


def c3_sr_words(size, f):
    return float(np.mean([len(p.split()) for p in load(BL_SR[(size, f)])["preds"]]))


def c3_first_letter(t):
    m = _LETTER.search(t)
    return m.group(0) if m else ""


def c3_first_label(t):
    m = re.search(r"true|false", t.lower())
    return m.group(0) if m else ""


def c3_candidates(t):
    hit = [c for c in "ABCD" if c in t]
    return hit[-1] if hit else t


def c3_format_of(f, raws):
    """The flags on the form of the kept text, from the generations (no reference answer is needed)."""
    cuts = [c3_cut(r) for r in raws]
    F = {"empty": [int(not x.strip()) for x in cuts], "empty_generation": [int(not r.strip()) for r in raws]}
    if f == "pubhealth":
        F["one_class"] = [int(re.sub(r"[^a-z]", "", x.lower()) in ("true", "false")) for x in cuts]
        F["no_class"] = [int(not c3_first_label(x)) for x in cuts]
        F["both"] = [int("true" in x.lower() and "false" in x.lower()) for x in cuts]
        F["says_true"] = [int(c3_first_label(r) == "true") for r in raws]
    if f == "arc":
        F["one_class"] = [int(x.strip(" \n().:") in ("A", "B", "C", "D")) for x in cuts]
        F["no_class"] = [int(not any(k in x for k in "ABCD")) for x in cuts]
        F["both"] = [int(sum(k in x for k in "ABCD") > 1) for x in cuts]
        F["no_letter_alone"] = [int(c3_first_letter(x) == "") for x in cuts]
        F["matching_returns_B"] = [int(c3_first_letter(x) == "" and c3_candidates(x) == "B") for x in cuts]
    if f in BL_OPEN or f == "arc":
        F["opening_line"] = [int(x.rstrip().endswith(":")) for x in cuts]
    return F


def c3_formats_recomputed():
    """Without the evaluation files: (runs, generations whose text is released, generations withheld, format flags
    that differ from their recomputation from the released text, runs whose flag names differ, runs whose list of
    withheld generations is not exactly the list of its markers)."""
    runs = kept = held = bad = names = lists = 0
    for m, mode, f, label, r, c in c3_all_runs():
        runs += 1
        G = r["generations"]
        keep = [i for i, g in enumerate(G) if not is_withheld(g)]
        kept += len(keep)
        held += len(G) - len(keep)
        lists += {str(i) for i in range(len(G))} - {str(i) for i in keep} != set(r["withheld"])
        want = c3_format_of(f, [G[i] for i in keep])
        names += set(want) != set(r["format"])
        bad += sum(a != r["format"][k][i] for k in want if k in r["format"] for a, i in zip(want[k], keep))
        W = c3_words_of([G[i] for i in keep])
        names += set(W) != set(r["words"])
        bad += sum(a != r["words"][k][i] for k in W if k in r["words"] for a, i in zip(W[k], keep))
    return (runs, kept, held, bad, names, lists)


def c3_scores_recomputed():
    """With the evaluation files: (runs, generations scored again from their released text, generations withheld,
    scores that differ from their recomputation over all rules, runs whose rule names differ, questions whose saved
    score is not the primary rule)."""
    runs = kept = held = bad = names = saved_bad = 0
    for m, mode, f, label, r, c in c3_all_runs():
        runs += 1
        G0 = golds(BL_EVAL[f])
        raws = r["generations"]
        keep = [i for i, g in enumerate(raws) if not is_withheld(g)]
        kept += len(keep)
        held += len(raws) - len(keep)
        R, G = [raws[i] for i in keep], [G0[i] for i in keep]
        cuts, lead = [c3_cut(x) for x in R], [c3_cut(x.lstrip("\n\r \t")) for x in R]
        has = lambda t, g: int(any(x in t for x in g))
        if f in BL_OPEN:
            rule = {"primary": lambda Gs: [has(t, g) for t, g in zip(cuts, Gs)], "C4": lambda Gs: [has(t, g) for t, g in zip(lead, Gs)]}
            if m.endswith("chat"):
                rule["C5"] = lambda Gs: [has(t, g) for t, g in zip(R, Gs)]
                nxt = [c3_next_paragraph(x) for x in R]
                rule["C6"] = lambda Gs: [has(t, g) for t, g in zip(nxt, Gs)]
            fixed = [[x for x in g if x.strip() != ""] for g in G]
        elif f == "pubhealth":
            low = lambda t: {"SUPPORTS": "true"}.get(t, t).lower()
            rule = {"primary": lambda Gs: [has(low(t), g) for t, g in zip(cuts, Gs)], "C3": lambda Gs: [has(t, g) for t, g in zip(cuts, Gs)],
                    "C4": lambda Gs: [has(low(t), g) for t, g in zip(lead, Gs)], "C5": lambda Gs: [int(c3_first_label(t) == g[0]) for t, g in zip(R, Gs)]}
            fixed = None
        else:
            rule = {"primary": lambda Gs: [has(c3_candidates(t), g) for t, g in zip(cuts, Gs)], "C1": lambda Gs: [has(t, g) for t, g in zip(cuts, Gs)],
                    "C2": lambda Gs: [int(c3_first_letter(t) == g[0]) for t, g in zip(cuts, Gs)],
                    "C4": lambda Gs: [has(c3_candidates(t), g) for t, g in zip(lead, Gs)], "C5": lambda Gs: [int(c3_first_letter(t) == g[0]) for t, g in zip(R, Gs)]}
            fixed = [[DIGIT.get(x, x) for x in g] for g in G]
        want = {}
        for k, fn in rule.items():
            want[k] = fn(G)
            if fixed is not None:
                want[k + "+corr"] = fn(fixed)
        names += set(want) != set(r["scores"])
        bad += sum(a != r["scores"][k][i] for k in want if k in r["scores"] for a, i in zip(want[k], keep))
        saved_bad += sum(r["metric_results"][i] != r["scores"]["primary"][i] for i in range(len(raws)))
    return (runs, kept, held, bad, names, saved_bad)


def c3_inventory():
    """(cell files, runs, runs whose lists do not all have the cell's number of questions, table cells, cells read
    from the run on the larger TriviaQA file)."""
    R = c3_all_runs()
    bad = sum(not (len(r["generations"]) == len(r["metric_results"]) == int(c["n"]) == len(c["ids"]) and all(len(v) == int(c["n"]) for v in r["scores"].values())
                   and all(len(v) == int(c["n"]) for v in r["format"].values()) and all(len(v) == int(c["n"]) for v in r["tokens"].values()) and all(len(v) == int(c["n"]) for v in r["words"].values())) for *_, r, c in R)
    cells = [(m, mode, f) for m, mode in BL_ROWORDER for f in BL_FILES]
    return (len(c3_cells()), len(R), bad, len(cells), sum(c3_pick(*k)[1] is not None for k in cells))


def c3_info():
    """From outputs/logs/baseline_config3_runs_info.txt: (runs, with exit code 0, hours of run time in all, shortest
    and longest run in minutes, distinct GPU models, runs that state greedy decoding, runs with --batch_size 100,
    distinct model revisions, distinct GPU labels)."""
    import datetime
    t = log_text("baseline_config3_runs_info.txt")
    st = re.findall(r"start_utc: (\S+)\nend_utc: (\S+)", t)
    p = lambda x: datetime.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ")
    d = [(p(b) - p(a)).total_seconds() for a, b in st]
    return (len(re.findall(r"^===== ", t, flags=re.M)), len(re.findall(r"^exit_code: 0$", t, flags=re.M)), sum(d) / 3600.0, min(d) / 60.0, max(d) / 60.0,
            len(set(re.findall(r"^gpu \(index.*?\): \d, ([^,]+),", t, flags=re.M))), len(re.findall(r"^decoding: greedy \(temperature 0, top_p 1", t, flags=re.M)),
            len(re.findall(r"^command: .*--batch_size 100\b", t, flags=re.M)), tuple(sorted(set(re.findall(r"^model_revision: (\S+)", t, flags=re.M)))),
            tuple(sorted(set(re.findall(r"GPU-[A-Z]\b", t)))))


def c3_withheld():
    """(generations, withheld, cell files with at least one, of all cell files; by pattern in the order of the pattern module)."""
    ip = identifier_patterns()
    by = {k: 0 for k in ip.PATTERNS}
    n = w = 0
    cells = set()
    for m, mode, f, label, r, c in c3_all_runs():
        n += len(r["generations"])
        w += len(r["withheld"])
        if r["withheld"]:
            cells.add((m, mode, f))
        for v in r["withheld"].values():
            for k in v["patterns"]:
                by[k] += 1
    return (n, w, len(cells), len(c3_cells())) + tuple(by[k] for k in ip.PATTERNS)


def c3_withheld_csv():
    ip = identifier_patterns()
    rows = list(_csv_dicts(os.path.join(ROOT, "outputs", "tables", "withheld", "baseline_config3_withheld.csv")))
    per = {}
    for m, mode, f, label, r, c in c3_all_runs():
        row = per.setdefault("%s/%s_%s_%s.json.gz" % (THIRD_CFG, m, mode, f), dict(answers=0, withheld=0, **{k: 0 for k in ip.PATTERNS}))
        row["answers"] += len(r["generations"])
        row["withheld"] += len(r["withheld"])
        for v in r["withheld"].values():
            for k in v["patterns"]:
                row[k] += 1
    per["all"] = {c: sum(v[c] for v in per.values()) for c in ["answers", "withheld"] + list(ip.PATTERNS)}
    bad = sum(str(per.get(x["file"], {}).get(c)) != x[c] for x in rows for c in x if c != "file")
    return (len(rows), bad + (len(rows) != len(per)))


def c3_data_card():
    """(runs with retrieval, their released generations, of them with a verbatim span of 60 or more characters of the
    passages in their prompt, released generations of all runs that repeat their own question)."""
    R = c3_all_runs()
    ret = [r for m, mode, f, label, r, c in R if mode == "ret"]
    return (len(ret), sum(len(r["generations"]) - len(r["withheld"]) for r in ret), sum(int(r["answers_with_passage_span"]) for r in ret),
            sum(int(r["answers_with_question"]) for *_, r, c in R))


def bl_totals():
    """All three configurations: (runs, answers, withheld, released, released answers that repeat their question,
    released answers of runs with retrieval, of them with a span of their passages)."""
    a, c = bl_withheld(), c3_withheld()
    d1, d3 = bl_data_card(), c3_data_card()
    return (len(bl_all_runs()) + len(c3_all_runs()), a[0] + c[0], a[1] + c[1], a[0] + c[0] - a[1] - c[1], d1[3] + d3[3], d1[1] + d3[1], d1[2] + d3[2])


def c3_token_sums():
    """Fingerprint of the token records of the 28 runs: (requests, prompt tokens in all, generated tokens in all,
    requests that ended at the token limit)."""
    R = [r["tokens"] for *_, r, c in c3_all_runs()]
    return (sum(len(x["new_tokens"]) for x in R), sum(sum(x["prompt_tokens"]) for x in R), sum(sum(x["new_tokens"]) for x in R),
            sum(v == "length" for x in R for v in x["finish_reason"]))


def c3_ids_aligned():
    """Cell files of the third configuration whose question identifiers equal those of our Self-RAG run of the same file."""
    return sum(c["ids"] == load(BL_SR[("7B", f)])["ids"] for (m, mode, f), c in c3_cells().items())


def c3_repeat():
    c = c3_cells()[("llama2-13b-chat", "noret", "popqa")]["runs"]
    a, b = c["greedy"], c["greedy_repeat"]
    gpu = lambda r: re.search(r"GPU-[A-Z]\b", r["info"]).group(0)
    return (sum(x == y for x, y in zip(a["generations"], b["generations"])), len(a["generations"]), sum(x == y for x, y in zip(a["metric_results"], b["metric_results"])), gpu(a) != gpu(b))


def c3_csv(name, keyf, want):
    """A saved table of analysis/selfrag_baseline_config3_tables.py against this kit: (rows, cells that differ)."""
    rows, bad = bl_csv(name), 0
    for row in rows:
        bad += sum(not _bl_same(row[k], v) for k, v in want(*keyf(row)).items())
    return (len(rows), bad)


def _c3_cells_want(m, mode, f):
    a = c3_acc(m, mode, f)
    w = dict(n=len(c3_v(m, mode, f)), published=bl_pub(m, mode, f), published_minus_ours=c3_gap(m, mode, f), published_inside=int(a[1] <= bl_pub(m, mode, f) <= a[2]))
    for k in C3_RULES + ("C1+corr", "C2+corr", "C4+corr", "C5+corr", "C6+corr"):
        v = c3_acc(m, mode, f, k) if k in c3_rules(m, mode, f) else (None, None, None)
        w[k], w[k + "_lo"], w[k + "_hi"] = v
    return w


def _c3_leads_want(size, m, mode, f, rule):
    v = c3_lead(size, m, mode, f, rule)
    return dict(lead=v[0], lo=v[1], hi=v[2], verdict="ahead" if v[1] > 0 else "reversed" if v[2] < 0 else "tie",
                published_lead=BL_PUBLISHED_SR[size][BL_COLUMN[f]] - bl_pub(m, mode, f))


def _c3_move_want(m, mode, f):
    F = c3_file(f)
    w = dict(config3=c3_acc(m, mode, f)[0])
    for cfg, tag in ((README_CFG, "readme"), (SECOND_CFG, "second")):
        w[tag] = F["old"][(cfg, m, mode, "own")]
        w[tag + "_seeds"] = len(bl_seeds(bl_cell(cfg if bl_has(cfg, m, mode, f) else README_CFG, "%s_%s_%s" % (m, mode, f))))
        w[tag + "_change"], w[tag + "_change_lo"], w[tag + "_change_hi"] = F["move"][(cfg, m, mode, "own")]
        same = F["move"].get((cfg, m, mode, "same"), (None, None, None))
        w[tag + "_same_rule"] = F["old"].get((cfg, m, mode, "same"))
        w[tag + "_same_rule_change"], w[tag + "_same_rule_change_lo"], w[tag + "_same_rule_change_hi"] = same
    return w


def _c3_format_want(m, mode, f):
    w = dict(n=len(c3_v(m, mode, f)), empty=int(c3_flag(m, mode, f, "empty").sum()), empty_share=c3_share(m, mode, f, "empty"),
             new_tokens_mean=float(c3_tok(m, mode, f, "new_tokens").mean()), at_limit_share=100 * float((c3_tok(m, mode, f, "finish_reason") == "length").mean()),
             over_context=int((c3_tok(m, mode, f, "prompt_tokens") > 4096).sum()), no_tokens=int((c3_tok(m, mode, f, "new_tokens") == 0).sum()))
    for k in ("kept", "uncut", "next_paragraph"):
        w["words_%s_mean" % k] = c3_words(m, mode, f, k)
    for size in ("7B", "13B"):
        w["words_selfrag_%s_mean" % size] = c3_sr_words(size, f)
    for k in c3_pick(m, mode, f)[0]["format"]:            # every flag of the cell file: its count, and for four of them the share
        w[k] = int(c3_flag(m, mode, f, k).sum())
        if k in ("one_class", "no_class", "both", "says_true"):
            w[k + "_share"] = c3_share(m, mode, f, k)
    if f == "arc":
        w["matching_returns_B_scored_right"] = int(((c3_flag(m, mode, f, "matching_returns_B") == 1) & (c3_v(m, mode, f) == 1)).sum())
    if f in BL_OPEN and "C5" in c3_rules(m, mode, f):
        only = (c3_v(m, mode, f, "C5") == 1) & (c3_v(m, mode, f) == 0)
        w["only_uncut_credits"], w["of_those_opening_line"] = int(only.sum()), int((only & (c3_flag(m, mode, f, "opening_line") == 1)).sum())
    return w


def c3_only_uncut(f):
    """Llama-2-chat with retrieval: (answers that only the uncut text credits, of them with a kept text that ends with a colon)."""
    only = (c3_v(*CHAT_RET, f, "C5") == 1) & (c3_v(*CHAT_RET, f) == 0)
    return (int(only.sum()), int((only & (c3_flag(*CHAT_RET, f, "opening_line") == 1)).sum()))


def c3_same_prompt():
    """Retrieval runs on the 7,313-question TriviaQA file: questions whose prompt is that of the run on the larger file, per model."""
    return tuple(int(sum(c3_cells()[(m, "ret", "tqa7313")]["runs"]["greedy"]["prompt_same_as_larger_file"])) for m in BL_MODELS)


def c3_answers_A():
    """Llama-2 7B without retrieval on ARC-Challenge: (kept answers that are the letter A, questions)."""
    r = c3_pick("llama2-7b", "noret", "arc")[0]
    return (sum(c3_cut(g).strip() == "A" for g in r["generations"]), len(r["generations"]))


def c3_constant_answer():
    """With the evaluation file: PubHealth accuracy of always answering true / always answering false."""
    g = [x[0] for x in golds(BL_EVAL["pubhealth"])]
    return (100 * float(np.mean([x == "true" for x in g])), 100 * float(np.mean([x == "false" for x in g])))


C3_T5 = {('7B', 'popqa'): (-1.2, -3.3, 0.9, -7.2, -9.2, -5.2),
 ('7B', 'tqa7313'): (3.7, 2.7, 4.8, -5.7, -6.6, -4.9),
 ('7B', 'tqa11313'): (-0.9, -1.6, -0.2, -6.2, -6.9, -5.5),
 ('13B', 'popqa'): (-0.4, -2.4, 1.7, -6.4, -8.4, -4.3),
 ('13B', 'tqa7313'): (5.1, 4.1, 6.1, -4.4, -5.2, -3.6),
 ('13B', 'tqa11313'): (1.5, 0.8, 2.2, -3.8, -4.4, -3.2)}
C3_L10 = {('llama2-7b', 'noret', 'popqa'): (14.7, 18.2, 16.2, 20.2, -3.5, 18.2, 0.0),
 ('llama2-7b', 'noret', 'tqa7313'): (30.5, 36.0, 34.9, 37.1, -5.5, 36.0, 0.4),
 ('llama2-7b', 'noret', 'tqa11313'): (30.5, 36.2, 35.3, 37.1, -5.7, 36.2, 0.3),
 ('llama2-7b', 'noret', 'pubhealth'): (34.2, 63.0, 60.0, 66.1, -28.8, 63.0, 63.0, 0.0),
 ('llama2-7b', 'noret', 'arc'): (21.8, 26.7, 24.1, 29.2, -4.9, 26.7, 26.7, 0.0),
 ('llama2-13b', 'noret', 'popqa'): (14.7, 22.7, 20.4, 24.9, -8.0, 22.7, 2.6),
 ('llama2-13b', 'noret', 'tqa7313'): (38.5, 56.2, 55.1, 57.4, -17.7, 56.2, 1.1),
 ('llama2-13b', 'noret', 'tqa11313'): (38.5, 56.7, 55.8, 57.6, -18.2, 56.7, 1.1),
 ('llama2-13b', 'noret', 'pubhealth'): (29.4, 40.3, 37.3, 43.4, -10.9, 40.3, 40.3, 0.0),
 ('llama2-13b', 'noret', 'arc'): (29.4, 42.7, 39.9, 45.6, -13.3, 42.7, 42.7, 0.0),
 ('llama2-13b-chat', 'noret', 'popqa'): (20.0, 16.4, 14.4, 18.3, 3.6, 16.4, 17.1, 0.0),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (59.3, 54.8, 53.6, 55.9, 4.5, 54.8, 59.3, 0.0),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (59.3, 55.6, 54.7, 56.5, 3.7, 55.6, 59.8, 0.0),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (49.4, 52.9, 49.7, 55.9, -3.5, 52.9, 52.8, 0.0),
 ('llama2-13b-chat', 'noret', 'arc'): (38.4, 0.4, 0.1, 0.9, 38.0, 0.4, 47.4, 0.0),
 ('llama2-7b', 'ret', 'popqa'): (38.2, 34.8, 32.3, 37.3, 3.4, 53.8, 38.7),
 ('llama2-7b', 'ret', 'tqa7313'): (42.5, 39.1, 38.0, 40.2, 3.4, 57.7, 40.5),
 ('llama2-7b', 'ret', 'tqa11313'): (42.5, 48.5, 47.6, 49.4, -6.0, 58.9, 24.2),
 ('llama2-7b', 'ret', 'pubhealth'): (30.0, 28.4, 25.5, 31.1, 1.6, 32.7, 34.1, 33.7),
 ('llama2-7b', 'ret', 'arc'): (48.0, 21.1, 18.8, 23.4, 26.9, 24.8, 25.1, 17.0),
 ('llama2-13b', 'ret', 'popqa'): (45.7, 39.0, 36.5, 41.5, 6.7, 53.4, 38.0),
 ('llama2-13b', 'ret', 'tqa7313'): (47.0, 34.1, 33.0, 35.2, 12.9, 59.0, 53.4),
 ('llama2-13b', 'ret', 'tqa11313'): (47.0, 51.4, 50.5, 52.4, -4.4, 60.9, 25.4),
 ('llama2-13b', 'ret', 'pubhealth'): (30.2, 25.5, 22.9, 28.3, 4.7, 26.2, 26.0, 60.7),
 ('llama2-13b', 'ret', 'arc'): (26.0, 31.8, 29.2, 34.5, -5.8, 34.8, 37.2, 39.7),
 ('llama2-13b-chat', 'ret', 'popqa'): (51.8, 56.3, 53.6, 58.8, -4.5, 56.3, 62.3, 0.0),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (59.8, 62.4, 61.3, 63.5, -2.6, 62.4, 71.9, 0.1),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (59.8, 66.5, 65.6, 67.3, -6.7, 66.5, 71.8, 0.0),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (52.1, 53.3, 50.2, 56.3, -1.2, 53.3, 53.1, 0.0),
 ('llama2-13b-chat', 'ret', 'arc'): (37.9, 34.1, 31.5, 36.9, 3.8, 34.1, 55.8, 0.0)}
C3_L11 = {('llama2-7b', 'noret', 'pubhealth'): (63.0, 59.2, 63.0, 99.9, 0.1),
 ('llama2-7b', 'noret', 'arc'): (26.7, 26.7, 26.7, 26.7, 100.0, 0.0),
 ('llama2-13b', 'noret', 'pubhealth'): (40.3, 40.3, 40.3, 99.4, 0.6),
 ('llama2-13b', 'noret', 'arc'): (42.7, 42.7, 42.7, 42.7, 99.0, 0.1),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (52.9, 0.6, 52.8, 79.0, 2.3),
 ('llama2-13b-chat', 'noret', 'arc'): (0.4, 0.4, 0.2, 47.4, 0.0, 99.4),
 ('llama2-7b', 'ret', 'pubhealth'): (28.4, 19.8, 34.1, 40.4, 57.8),
 ('llama2-7b', 'ret', 'arc'): (21.1, 27.2, 19.5, 25.1, 41.8, 27.8),
 ('llama2-13b', 'ret', 'pubhealth'): (25.5, 25.5, 26.0, 39.2, 60.7),
 ('llama2-13b', 'ret', 'arc'): (31.8, 32.2, 31.7, 37.2, 57.3, 39.7),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (53.3, 0.7, 53.1, 43.1, 0.2),
 ('llama2-13b-chat', 'ret', 'arc'): (34.1, 35.4, 12.2, 55.8, 2.3, 1.7)}
C3_L12 = {('llama2-7b', 'noret', 'popqa'): (40.2, 36.9, 34.2, 39.5, 41.1, 37.7, 35.0, 40.6),
 ('llama2-7b', 'noret', 'tqa7313'): (35.9, 30.2, 28.9, 31.4, 38.8, 31.5, 30.3, 32.8),
 ('llama2-7b', 'noret', 'tqa11313'): (35.9, 29.4, 28.4, 30.4, 38.8, 31.8, 30.8, 32.8),
 ('llama2-7b', 'noret', 'pubhealth'): (38.2, 8.9, 5.8, 12.2, 40.3, 13.4, 10.2, 16.4),
 ('llama2-7b', 'noret', 'arc'): (45.5, 40.4, 36.9, 44.1, 51.3, 46.5, 43.0, 50.0),
 ('llama2-13b', 'noret', 'popqa'): (40.2, 32.4, 29.7, 35.0, 41.1, 33.2, 30.6, 35.9),
 ('llama2-13b', 'noret', 'tqa7313'): (27.9, 9.9, 8.8, 11.1, 30.8, 11.3, 10.2, 12.4),
 ('llama2-13b', 'noret', 'tqa11313'): (27.9, 8.8, 7.9, 9.7, 30.8, 11.2, 10.3, 12.1),
 ('llama2-13b', 'noret', 'pubhealth'): (43.0, 31.6, 27.1, 36.2, 45.1, 36.1, 31.5, 40.6),
 ('llama2-13b', 'noret', 'arc'): (37.9, 24.4, 20.7, 28.1, 43.7, 30.5, 27.0, 34.0),
 ('llama2-13b-chat', 'noret', 'popqa'): (34.9, 38.7, 35.8, 41.5, 35.8, 39.5, 36.8, 42.3),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (7.1, 11.4, 10.2, 12.6, 10.0, 12.8, 11.6, 13.9),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (7.1, 10.0, 9.0, 10.9, 10.0, 12.3, 11.4, 13.3),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (23.0, 19.0, 15.3, 22.9, 25.1, 23.5, 19.9, 27.3),
 ('llama2-13b-chat', 'noret', 'arc'): (28.9, 66.7, 64.0, 69.5, 34.7, 72.8, 70.2, 75.4),
 ('llama2-7b', 'ret', 'popqa'): (16.7, 20.2, 17.7, 22.8, 17.6, 21.1, 18.5, 23.7),
 ('llama2-7b', 'ret', 'tqa7313'): (23.9, 27.1, 25.8, 28.3, 26.8, 28.4, 27.2, 29.6),
 ('llama2-7b', 'ret', 'tqa11313'): (23.9, 17.0, 16.2, 17.9, 26.8, 19.4, 18.5, 20.3),
 ('llama2-7b', 'ret', 'pubhealth'): (42.4, 43.6, 39.9, 47.3, 44.5, 48.0, 44.3, 51.5),
 ('llama2-7b', 'ret', 'arc'): (19.3, 46.1, 42.6, 49.5, 25.1, 52.1, 48.7, 55.5),
 ('llama2-13b', 'ret', 'popqa'): (9.2, 16.0, 13.6, 18.5, 10.1, 16.9, 14.4, 19.4),
 ('llama2-13b', 'ret', 'tqa7313'): (19.4, 32.1, 30.9, 33.3, 22.3, 33.5, 32.2, 34.6),
 ('llama2-13b', 'ret', 'tqa11313'): (19.4, 14.1, 13.3, 15.0, 22.3, 16.5, 15.7, 17.3),
 ('llama2-13b', 'ret', 'pubhealth'): (42.2, 46.4, 42.7, 50.3, 44.3, 50.9, 47.1, 54.6),
 ('llama2-13b', 'ret', 'arc'): (41.3, 35.3, 31.9, 38.8, 47.1, 41.4, 38.0, 44.8),
 ('llama2-13b-chat', 'ret', 'popqa'): (3.1, -1.2, -3.3, 0.9, 4.0, -0.4, -2.4, 1.7),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (6.6, 3.7, 2.7, 4.8, 9.5, 5.1, 4.1, 6.1),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (6.6, -0.9, -1.6, -0.2, 9.5, 1.5, 0.8, 2.2),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (20.3, 18.6, 14.7, 22.7, 22.4, 23.1, 19.3, 27.1),
 ('llama2-13b-chat', 'ret', 'arc'): (29.4, 33.0, 29.5, 36.7, 35.2, 39.1, 35.5, 42.8)}
C3_L13 = {('llama2-7b', 'noret', 'pubhealth'): (8.9, 5.8, 12.2, 8.9, 5.8, 12.2, 13.4, 10.2, 16.4, 13.4, 10.2, 16.4),
 ('llama2-7b', 'noret', 'arc'): (40.4, 36.9, 44.1, 40.4, 36.9, 44.1, 46.5, 43.0, 50.0, 46.5, 43.0, 50.0),
 ('llama2-13b', 'noret', 'pubhealth'): (31.6, 27.1, 36.2, 31.6, 27.1, 36.2, 36.1, 31.5, 40.6, 36.1, 31.5, 40.6),
 ('llama2-13b', 'noret', 'arc'): (24.4, 20.7, 28.1, 24.5, 20.8, 28.2, 30.5, 27.0, 34.0, 30.5, 27.0, 34.1),
 ('llama2-13b-chat', 'noret', 'popqa'): (38.7, 35.8, 41.5, 38.0, 35.1, 40.8, 39.5, 36.8, 42.3, 38.8, 36.0, 41.6),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (11.4, 10.2, 12.6, 6.9, 5.8, 8.0, 12.8, 11.6, 13.9, 8.3, 7.2, 9.4),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (10.0, 9.0, 10.9, 5.8, 4.9, 6.7, 12.3, 11.4, 13.3, 8.1, 7.2, 9.0),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (19.0, 15.3, 22.9, 19.1, 15.4, 23.0, 23.5, 19.9, 27.3, 23.6, 20.0, 27.4),
 ('llama2-13b-chat', 'noret', 'arc'): (66.7, 64.0, 69.5, 19.8, 16.4, 23.3, 72.8, 70.2, 75.4, 25.9, 22.5, 29.3),
 ('llama2-7b', 'ret', 'popqa'): (1.2, -0.9, 3.4, 2.1, -0.1, 4.4),
 ('llama2-7b', 'ret', 'tqa7313'): (8.4, 7.4, 9.5, 9.8, 8.8, 10.8),
 ('llama2-7b', 'ret', 'tqa11313'): (6.6, 5.8, 7.4, 9.0, 8.2, 9.8),
 ('llama2-7b', 'ret', 'pubhealth'): (39.2, 35.4, 43.0, 37.8, 33.9, 41.6, 43.7, 39.8, 47.2, 42.2, 38.4, 45.9),
 ('llama2-7b', 'ret', 'arc'): (42.3, 38.7, 45.9, 42.1, 38.5, 45.7, 48.4, 44.9, 51.9, 48.1, 44.7, 51.6),
 ('llama2-13b', 'ret', 'popqa'): (1.6, -0.6, 3.8, 2.5, 0.3, 4.7),
 ('llama2-13b', 'ret', 'tqa7313'): (7.1, 6.1, 8.2, 8.5, 7.5, 9.5),
 ('llama2-13b', 'ret', 'tqa11313'): (4.7, 3.9, 5.5, 7.1, 6.3, 7.8),
 ('llama2-13b', 'ret', 'pubhealth'): (45.7, 41.9, 49.5, 45.9, 42.1, 49.7, 50.2, 46.4, 53.9, 50.4, 46.6, 54.0),
 ('llama2-13b', 'ret', 'arc'): (32.3, 28.9, 35.8, 29.9, 26.4, 33.5, 38.4, 35.0, 41.8, 36.0, 32.6, 39.5),
 ('llama2-13b-chat', 'ret', 'popqa'): (-1.2, -3.3, 0.9, -7.2, -9.2, -5.2, -0.4, -2.4, 1.7, -6.4, -8.4, -4.3),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (3.7, 2.7, 4.8, -5.7, -6.6, -4.9, 5.1, 4.1, 6.1, -4.4, -5.2, -3.6),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (-0.9, -1.6, -0.2, -6.2, -6.9, -5.5, 1.5, 0.8, 2.2, -3.8, -4.4, -3.2),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (18.6, 14.7, 22.7, 18.8, 14.9, 22.9, 23.1, 19.3, 27.1, 23.3, 19.4, 27.3),
 ('llama2-13b-chat', 'ret', 'arc'): (33.0, 29.5, 36.7, 11.3, 8.0, 14.8, 39.1, 35.5, 42.8, 17.4, 14.2, 20.8)}
C3_L14 = {('llama2-7b', 'noret', 'popqa'): (10.5, 10.5, 18.2, 7.6, 6.0, 9.3, 7.6, 6.0, 9.3),
 ('llama2-7b', 'noret', 'tqa7313'): (27.5, 27.5, 36.0, 8.5, 7.6, 9.4, 8.5, 7.6, 9.4),
 ('llama2-7b', 'noret', 'tqa11313'): (28.2, 28.2, 36.2, 8.0, 7.2, 8.7, 8.0, 7.2, 8.7),
 ('llama2-7b', 'noret', 'pubhealth'): (16.9, 16.9, 63.0, 46.2, 43.0, 49.2, 46.2, 43.1, 49.3),
 ('llama2-7b', 'noret', 'arc'): (26.0, 28.4, 26.7, 0.7, -1.8, 3.3, -1.7, -4.5, 1.0),
 ('llama2-13b', 'noret', 'popqa'): (15.5, 15.5, 22.7, 7.1, 5.7, 8.6, 7.1, 5.7, 8.6),
 ('llama2-13b', 'noret', 'tqa7313'): (46.5, 46.5, 56.2, 9.8, 9.0, 10.5, 9.8, 9.0, 10.5),
 ('llama2-13b', 'noret', 'tqa11313'): (47.3, 47.3, 56.7, 9.5, 8.9, 10.1, 9.5, 8.9, 10.1),
 ('llama2-13b', 'noret', 'pubhealth'): (18.6, 18.7, 40.3, 21.7, 18.4, 25.0, 21.6, 18.4, 24.9),
 ('llama2-13b', 'noret', 'arc'): (28.2, 33.8, 42.7, 14.6, 11.6, 17.6, 9.0, 6.0, 12.0),
 ('llama2-13b-chat', 'noret', 'popqa'): (20.8, 16.5, 16.4, -4.4, -6.3, -2.5, -0.2, -1.0, 0.6),
 ('llama2-13b-chat', 'noret', 'tqa7313'): (61.1, 54.2, 54.8, -6.3, -7.1, -5.5, 0.6, 0.0, 1.1),
 ('llama2-13b-chat', 'noret', 'tqa11313'): (61.9, 54.8, 55.6, -6.3, -7.0, -5.6, 0.8, 0.4, 1.3),
 ('llama2-13b-chat', 'noret', 'pubhealth'): (0.5, 5.8, 52.9, 52.4, 49.2, 55.5, 47.1, 43.8, 50.3),
 ('llama2-13b-chat', 'noret', 'arc'): (34.2, 21.4, 0.4, -33.8, -35.8, -31.7, -20.9, -23.1, -18.7),
 ('llama2-7b', 'ret', 'popqa'): (36.5, 33.2, 34.8, -1.7, -4.1, 0.6, 1.6, -0.5, 3.6),
 ('llama2-7b', 'ret', 'tqa7313'): (42.1, 39.2, 39.1, -2.9, -4.0, -1.9, -0.1, -1.2, 0.9),
 ('llama2-7b', 'ret', 'tqa11313'): (43.1, 41.0, 48.5, 5.4, 4.6, 6.2, 7.6, 6.8, 8.3),
 ('llama2-7b', 'ret', 'pubhealth'): (13.1, 11.0, 28.4, 15.3, 12.4, 18.2, 17.3, 14.3, 20.4),
 ('llama2-7b', 'ret', 'arc'): (20.0, 26.5, 21.1, 1.1, -1.4, 3.5, -5.5, -8.0, -3.0),
 ('llama2-13b', 'ret', 'popqa'): (39.3, 34.0, 39.0, -0.3, -2.7, 2.0, 5.1, 3.0, 7.1),
 ('llama2-13b', 'ret', 'tqa7313'): (45.9, 39.4, 34.1, -11.8, -12.9, -10.7, -5.3, -6.3, -4.3),
 ('llama2-13b', 'ret', 'tqa11313'): (46.4, 45.0, 51.4, 5.0, 4.2, 5.8, 6.5, 5.7, 7.2),
 ('llama2-13b', 'ret', 'pubhealth'): (14.4, 14.4, 25.5, 11.1, 8.2, 14.2, 11.2, 8.3, 14.1),
 ('llama2-13b', 'ret', 'arc'): (22.7, 31.6, 31.8, 9.1, 6.3, 12.0, 0.3, -2.7, 3.3),
 ('llama2-13b-chat', 'ret', 'popqa'): (51.4, 55.9, 56.3, 4.8, 2.7, 6.9, 0.4, -0.3, 1.0),
 ('llama2-13b-chat', 'ret', 'tqa7313'): (58.3, 62.0, 62.4, 4.1, 3.1, 5.1, 0.4, -0.1, 1.0),
 ('llama2-13b-chat', 'ret', 'tqa11313'): (59.9, 66.4, 66.5, 6.6, 5.9, 7.3, 0.1, -0.3, 0.4),
 ('llama2-13b-chat', 'ret', 'pubhealth'): (0.8, 12.3, 53.3, 52.5, 49.4, 55.6, 41.0, 37.6, 44.2),
 ('llama2-13b-chat', 'ret', 'arc'): (15.7, 27.3, 34.1, 18.4, 15.7, 21.2, 6.8, 4.8, 8.8)}
C3_L14N = {'popqa': (56.3, 62.3, 62.0, 15.4, 21.9, 18.7, 9.3, 8.8, -7.0, -9.0, -4.9, -6.1, -8.1, -4.1),
 'tqa7313': (62.4, 71.9, 70.9, 22.2, 26.9, 22.0, 12.8, 11.6, -4.7, -5.6, -3.8, -3.4, -4.2, -2.5),
 'tqa11313': (66.5, 71.8, 70.9, 23.6, 27.2, 23.6, 12.6, 11.1, -5.3, -6.0, -4.6, -2.9, -3.5, -2.3)}

C3_CHECKS = [
    "Section 8, Table 5 and Appendix L, Tables L9 to L15: the third baseline configuration (outputs/per_question/baselines/third_configuration)",
    C("Sec 8, App L", "third configuration: cells / within 1.0 point of the published value / within 2.0 / published value inside our interval / the two within 2.0 are Llama-2 7B and Llama-2-chat with retrieval on PubHealth, and they are the two inside the interval",
      (30, 0, 2, 2, True),
      lambda: (lambda K, two: (len(K), sum(abs(c3_gap(*k)) <= 1.0 + 1e-9 for k in K), sum(abs(c3_gap(*k)) <= 2.0 + 1e-9 for k in K),
                               sum(c3_acc(*k)[1] <= bl_pub(*k) <= c3_acc(*k)[2] for k in K),
                               [k for k in K if abs(c3_gap(*k)) <= 2.0 + 1e-9] == two and [k for k in K if c3_acc(*k)[1] <= bl_pub(*k) <= c3_acc(*k)[2]] == two))(
          [(m, mode, f) for m, mode in BL_ROWORDER for f in BL_FILES], [("llama2-7b", "ret", "pubhealth"), ("llama2-13b-chat", "ret", "pubhealth")])),
    C("Sec 8, App L", "third configuration, ours minus published: largest (Llama-2 7B, PubHealth) / published minus ours: largest (Llama-2-chat, ARC-Challenge) / these are the extremes of the 30 cells; open-domain files: ours above published, largest / below, largest",
      (28.8, 38.0, True, 18.2, 12.9),
      lambda: (lambda G: (-c3_gap("llama2-7b", "noret", "pubhealth"), c3_gap("llama2-13b-chat", "noret", "arc"),
                          (min(G.values()), max(G.values())) == (c3_gap("llama2-7b", "noret", "pubhealth"), c3_gap("llama2-13b-chat", "noret", "arc")),
                          -min(v for k, v in G.items() if k[2] in BL_OPEN), max(v for k, v in G.items() if k[2] in BL_OPEN)))(
          {(m, mode, f): c3_gap(m, mode, f) for m, mode in BL_ROWORDER for f in BL_FILES}), (T1, T1, 0, T1, T1)),
    C("Sec 8, App L", "Llama-2-chat on ARC-Challenge, third configuration: without retrieval, primary rule / with retrieval, primary rule / uncut text, without / with retrieval", (0.4, 34.1, 47.4, 55.8),
      lambda: (c3_acc("llama2-13b-chat", "noret", "arc")[0], c3_acc(*CHAT_RET, "arc")[0], c3_acc("llama2-13b-chat", "noret", "arc", "C5")[0], c3_acc(*CHAT_RET, "arc", "C5")[0]), T1),
    C("Sec 8, App L", "Llama-2-chat with retrieval on ARC-Challenge: answers scored as correct / of them with no letter standing alone and B returned by the candidate matching / that is more than half", (400, 261, True),
      lambda: (lambda n, b: (n, b, 2 * b > n))(int(c3_v(*CHAT_RET, "arc").sum()), int(((c3_flag(*CHAT_RET, "arc", "matching_returns_B") == 1) & (c3_v(*CHAT_RET, "arc") == 1)).sum()))),
    C("Abstract, Sec 8, Sec 11", "third configuration, primary rule: comparisons / interval above zero / includes zero / below zero / the three not above zero are those of the second configuration (7B and 13B on PopQA, 7B on TriviaQA 11,313, against Llama-2-chat with retrieval)",
      (60, 57, 2, 1, True), lambda: c3_verdicts("primary") + (sorted(c3_not_above("primary")) == sorted(BL_THREE) == sorted(bl_not_above_zero(SECOND_CFG)),)),
    C("Abstract, Sec 8", "third configuration, Self-RAG minus Llama-2-chat with retrieval: PopQA interval includes zero, 7B / 13B; 7B on TriviaQA (11,313): points behind / interval wholly below zero; with empty references removed: lead, lower, upper / interval includes zero",
      (True, True, 0.9, True, -0.7, -1.4, 0.1, True),
      lambda: (lambda p7, p13, a, b: (bool(p7[1] <= 0 <= p7[2]), bool(p13[1] <= 0 <= p13[2]), -a[0], bool(a[2] < 0), b[0], b[1], b[2], bool(b[1] <= 0 <= b[2])))(
          c3_lead("7B", *CHAT_RET, "popqa"), c3_lead("13B", *CHAT_RET, "popqa"), c3_lead("7B", *CHAT_RET, "tqa11313"), c3_lead("7B", *CHAT_RET, "tqa11313", "primary+corr")), (0, 0, T1, 0, T1, T1, T1, 0)),
    C("Table 1", "Llama-2-chat with retrieval, second and third configuration: PopQA interval includes zero in all four comparisons; TriviaQA leads over the two files, checkpoints and configurations, lowest and highest", (True, -0.9, 5.5),
      lambda: (all(x[1] <= 0 <= x[2] for x in [bl_l(SECOND_CFG, s_, *CHAT_RET, "popqa")["lead"] for s_ in ("7B", "13B")] + [c3_lead(s_, *CHAT_RET, "popqa") for s_ in ("7B", "13B")]),)
      + bl_range([bl_l(SECOND_CFG, s_, *CHAT_RET, f)["lead"][0] for s_ in ("7B", "13B") for f in ("tqa7313", "tqa11313")] + [c3_lead(s_, *CHAT_RET, f)[0] for s_ in ("7B", "13B") for f in ("tqa7313", "tqa11313")]),
      (0, T1, T1)),
    C("Table 1, Sec 8", "uncut text (post hoc), Llama-2-chat with retrieval ahead of Self-RAG on the three open-domain files, both checkpoints: smallest and largest, points / comparisons with an interval below zero, of 6", (3.8, 7.2, 6),
      lambda: bl_range(-c3_lead(s_, *CHAT_RET, f, "C5")[0] for s_ in ("7B", "13B") for f in BL_OPEN) + (sum(c3_lead(s_, *CHAT_RET, f, "C5")[2] < 0 for s_ in ("7B", "13B") for f in BL_OPEN),), (T1, T1, 0)),
    C("Sec 8, App L", "pre-trained models with retrieval, third configuration: kept answers that are empty, lowest and highest share over the ten cells", (17.0, 60.7),
      lambda: bl_range(c3_share(m, mode, f, "empty") for m, mode in PRE_RET for f in BL_FILES), T1),
    C("Sec 8, App L", "Self-RAG's four PopQA leads over the pre-trained models with retrieval: primary rule, lowest and highest / leading breaks ignored, lowest and highest / of those four, intervals that include zero / the fourth lead and its lower bound above zero",
      (16.0, 21.1, 1.2, 2.5, 3, 2.5, True),
      lambda: (lambda P, Q: bl_range(x[0] for x in P) + bl_range(x[0] for x in Q) + (sum(x[1] <= 0 <= x[2] for x in Q), c3_lead("13B", "llama2-13b", "ret", "popqa", "C4")[0],
                                                                                      bool(c3_lead("13B", "llama2-13b", "ret", "popqa", "C4")[1] > 0)))(
          [c3_lead(s_, m, mode, "popqa") for s_ in ("7B", "13B") for m, mode in PRE_RET], [c3_lead(s_, m, mode, "popqa", "C4") for s_ in ("7B", "13B") for m, mode in PRE_RET]), (T1, T1, T1, T1, 0, T1, 0)),
    C("App L", "the three PopQA leads that become ties with leading breaks ignored: lowest and highest", (1.2, 2.1),
      lambda: bl_range(x[0] for x in [c3_lead(s_, m, mode, "popqa", "C4") for s_ in ("7B", "13B") for m, mode in PRE_RET] if x[1] <= 0 <= x[2]), T1),
    C("Sec 8, App L", "Self-RAG 7B over Llama-2-chat without retrieval on PubHealth, third configuration: lead / published lead", (19.0, 23.0),
      lambda: (c3_lead("7B", "llama2-13b-chat", "noret", "pubhealth")[0], BL_PUBLISHED_SR["7B"][2] - bl_pub("llama2-13b-chat", "noret", "pubhealth")), (T1, T2)),
    *[C("Table 5", f"Self-RAG {size} minus Llama-2-chat 13B with retrieval, {BL_FLABEL[f]}, third configuration: lead, lower, upper / on the baseline's uncut text (post hoc): lead, lower, upper", C3_T5[(size, f)],
        (lambda size=size, f=f: c3_t5(size, f)), T1) for (size, f) in C3_T5],
    C("App L", "third configuration: released cell files / runs / runs whose lists do not all have the cell's number of questions / table cells / of them read from the run on the 11,313-question file", (27, 28, 0, 30, 3), c3_inventory),
    C("App L, Table A1", "third configuration, run records: runs / with exit code 0 / hours of run time in all / shortest and longest run, minutes / GPU models / runs that state greedy decoding / runs with batch size 100 / model revisions / GPU labels",
      (28, 28, 6.3, 0.6, 74.7, 1, 28, 28, ("01c7f73d771dfac7d292323805ebc428287df4f9", "5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1", "a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8"), ("GPU-E", "GPU-F", "GPU-G", "GPU-H")),
      c3_info, (0, 0, T1, T1, T1, 0, 0, 0, 0, 0)),
    C("Table A1, App K", "baseline runs of all three configurations / hours of run time in all / of the first two / of the third", (206, 31.4, 25.1, 6.3),
      lambda: (bl_info()[0] + c3_info()[0], bl_info()[2] + c3_info()[2], bl_info()[2], c3_info()[2]), (0, T1, T1, T1)),
    C("App L", "the package list of the third configuration's machine is not released separately: packages in the baseline machine's list", 133,
      lambda: len([l for l in open(os.path.join(ROOT, "env", "pip_freeze_baseline_machine.txt"), encoding="utf-8").read().split("\n") if l.strip()])),
    C("App L", "retrieval runs on the 7,313-question TriviaQA file: questions whose prompt equals that of the run on the 11,313-question file, per model (saved flag) / questions", (770, 770, 770, 7313),
      lambda: c3_same_prompt() + (len(c3_v("llama2-7b", "ret", "tqa7313")),)),
    C("App L", "Llama-2-chat without retrieval on PopQA, repeated on another GPU: generations identical / of / scores identical / the two records name different GPUs", (1399, 1399, 1399, True), c3_repeat),
    C("App L", "prompts above the 4,096-token context, ten passages, 7,313-question file: Llama-2 7B / Llama-2 13B / Llama-2-chat; requests of those cells that returned no token; such prompts in every other cell", (7, 7, 6, 7, 7, 6, 0),
      lambda: tuple(int((c3_tok(m, "ret", "tqa7313", "prompt_tokens") > 4096).sum()) for m in BL_MODELS) + tuple(int((c3_tok(m, "ret", "tqa7313", "new_tokens") == 0).sum()) for m in BL_MODELS)
      + (sum(int((c3_tok(m, mode, f, "prompt_tokens") > 4096).sum()) for m, mode in BL_ROWORDER for f in BL_FILES if (mode, f) != ("ret", "tqa7313")),)),
    *[C("Table L10", f"{bl_name(m, mode)}, {BL_FLABEL[f]}, third configuration: published / ours, lower, upper / published minus ours / leading breaks ignored{' / uncut text' if len(C3_L10[(m, mode, f)]) == 8 else ''} / kept answers that are empty %",
        C3_L10[(m, mode, f)], (lambda m=m, mode=mode, f=f: c3_l10(m, mode, f)), T1) for (m, mode, f) in C3_L10],
    C("App L", "Llama-2 13B without retrieval on PubHealth: accuracy / claims for which the uncut text says true, %", (40.3, 3.7),
      lambda: (c3_acc("llama2-13b", "noret", "pubhealth")[0], c3_share("llama2-13b", "noret", "pubhealth", "says_true")), T1),
    C("App L", "ignoring leading breaks, pre-trained models with retrieval, open-domain files: gain in accuracy, smallest and largest; Llama-2 13B with retrieval on TriviaQA (7,313): primary / kept answers empty % / leading breaks ignored", (9.4, 25.0, 34.1, 53.4, 59.0),
      lambda: bl_range(c3_acc(m, mode, f, "C4")[0] - c3_acc(m, mode, f)[0] for m, mode in PRE_RET for f in BL_OPEN)
      + (c3_acc("llama2-13b", "ret", "tqa7313")[0], c3_share("llama2-13b", "ret", "tqa7313", "empty"), c3_acc("llama2-13b", "ret", "tqa7313", "C4")[0]), T1),
    C("App L", "Llama-2-chat with retrieval, answers that only the uncut text credits / of them with a kept text that ends with a colon: PopQA; TriviaQA (7,313); TriviaQA (11,313)", (84, 84, 693, 663, 600, 566),
      lambda: c3_only_uncut("popqa") + c3_only_uncut("tqa7313") + c3_only_uncut("tqa11313")),
    *[C("Table L11", f"{bl_name(m, mode)}, {BL_FLABEL[f]}, third configuration: primary rule / test of the first two configurations{' / first letter' if f == 'arc' else ''} / uncut text / kept answers that are one class and nothing else % / with no class %",
        C3_L11[(m, mode, f)], (lambda m=m, mode=mode, f=f: c3_l11(m, mode, f)), T1) for (m, mode, f) in C3_L11],
    C("App L", "Llama-2-chat on ARC-Challenge: without retrieval, kept texts that end with a colon and hold no letter standing alone / questions; with retrieval, kept texts with no letter standing alone / of them with B returned by the matching / of those scored as correct / first-letter rule",
      (1170, 1172, 929, 906, 261, 12.2),
      lambda: (int(((c3_flag("llama2-13b-chat", "noret", "arc", "opening_line") == 1) & (c3_flag("llama2-13b-chat", "noret", "arc", "no_letter_alone") == 1)).sum()), len(c3_v("llama2-13b-chat", "noret", "arc")),
               int(c3_flag(*CHAT_RET, "arc", "no_letter_alone").sum()), int(c3_flag(*CHAT_RET, "arc", "matching_returns_B").sum()),
               int(((c3_flag(*CHAT_RET, "arc", "matching_returns_B") == 1) & (c3_v(*CHAT_RET, "arc") == 1)).sum()), c3_acc(*CHAT_RET, "arc", "C2")[0]), (0, 0, 0, 0, 0, T1)),
    C("App L", "pre-trained models without retrieval on ARC-Challenge: kept answers that are one letter, %, 7B and 13B / accuracy, 7B and 13B / Llama-2 7B: answers that are the letter A, of all", (100.0, 99.0, 26.7, 42.7, 961, 1172),
      lambda: tuple(c3_share(m, mode, "arc", "one_class") for m, mode in PRE_NORET) + ( c3_acc("llama2-7b", "noret", "arc")[0], c3_acc("llama2-13b", "noret", "arc")[0]) + c3_answers_A(), (T1, T1, T1, T1, 0, 0)),
    C("App L", "kept answers with no class, %: pre-trained models with retrieval on PubHealth, 7B and 13B / on ARC-Challenge, 7B and 13B / Llama-2-chat without retrieval on ARC-Challenge", (58, 61, 28, 40, 99),
      lambda: (c3_share("llama2-7b", "ret", "pubhealth", "no_class"), c3_share("llama2-13b", "ret", "pubhealth", "no_class"), c3_share("llama2-7b", "ret", "arc", "no_class"),
               c3_share("llama2-13b", "ret", "arc", "no_class"), c3_share("llama2-13b-chat", "noret", "arc", "no_class")), 0.5),
    *[C("Table L12", f"Self-RAG minus {bl_name(m, mode)}, {BL_FLABEL[f]}, third configuration: 7B published / ours, lower, upper; 13B published / ours, lower, upper", C3_L12[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: c3_l12(m, mode, f)), (T2, T1, T1, T1) * 2) for (m, mode, f) in C3_L12],
    C("App L", "third configuration, both systems under the corrections of Section 5: comparisons / interval above zero / below zero; ARC-Challenge leads above zero, of 12: primary rule / test of the first two configurations / first-letter rule; PubHealth leads, lowest and highest",
      (48, 45, 0, 12, 12, 12, 8.9, 50.9),
      lambda: (lambda v: (v[0], v[1], v[3]))(c3_verdicts("primary+corr")) + (c3_verdicts("primary", ("arc",))[1], c3_verdicts("C1")[1], c3_verdicts("C2")[1])
      + bl_range(x[4][0] for x in c3_leads("primary", ("pubhealth",))), (0, 0, 0, 0, 0, 0, T1, T1)),
    *[C("Table L13", f"Self-RAG minus {bl_name(m, mode)}, {BL_FLABEL[f]}, third configuration, baseline with leading breaks ignored{' / on its uncut text' if len(C3_L13[(m, mode, f)]) == 12 else ''}: 7B lead, lower, upper; 13B lead, lower, upper",
        C3_L13[(m, mode, f)], (lambda m=m, mode=mode, f=f: c3_l13(m, mode, f)), T1) for (m, mode, f) in C3_L13],
    C("App L", "third configuration, leading breaks ignored: comparisons / above zero / include zero / below zero; uncut text: comparisons / above zero / below zero / those below are the six against Llama-2-chat with retrieval on the open-domain files",
      (60, 54, 5, 1, 36, 30, 6, True),
      lambda: c3_verdicts("C4") + (lambda v: (v[0], v[1], v[3]))(c3_verdicts("C5")) + (sorted(k for k in c3_not_above("C5")) == sorted((s_,) + CHAT_RET + (f,) for s_ in ("7B", "13B") for f in BL_OPEN),)),
    C("App L", "over the baselines without retrieval, third configuration: leads under every rule / with an interval above zero", (180, 180),
      lambda: (lambda L: (len(L), sum(x[1] > 0 for x in L)))([c3_lead(s_, m, mode, f, k) for s_ in ("7B", "13B") for m, mode in BL_ROWORDER if mode == "noret" for f in BL_FILES for k in c3_rules(m, mode, f)])),
    *[C("Table L14", f"Llama-2-chat 13B with retrieval, {BL_FLABEL[f]}, third configuration: accuracy kept / uncut / paragraph after an opening line; mean words kept / uncut / that paragraph / Self-RAG 7B / 13B; 7B lead with that paragraph scored, lower, upper; 13B lead, lower, upper",
        C3_L14N[f], (lambda f=f: c3_l14n(f)), T1) for f in C3_L14N],
    C("Sec 8, App L", "paragraph after an opening line (post hoc), chat model: comparisons / above zero / below zero / Llama-2-chat with retrieval ahead of Self-RAG on the three open-domain files, smallest and largest / Self-RAG over Llama-2-chat without retrieval, smallest and largest",
      (12, 6, 6, 2.9, 7.0, 8.8, 39.4),
      lambda: (lambda v: (v[0], v[1], v[3]))(c3_verdicts("C6")) + bl_range(-c3_lead(s_, *CHAT_RET, f, "C6")[0] for s_ in ("7B", "13B") for f in BL_OPEN)
      + bl_range(c3_lead(s_, "llama2-13b-chat", "noret", f, "C6")[0] for s_ in ("7B", "13B") for f in BL_OPEN), (0, 0, 0, T1, T1, T1, T1)),
    C("App L", "mean words per answer on the open-domain files: Llama-2-chat with retrieval kept, lowest and highest / uncut, lowest and highest / Self-RAG's final answers, lowest and highest over both checkpoints / that paragraph minus kept text on PopQA",
      (15.4, 23.6, 21.9, 27.2, 8.8, 12.8, 3.3),
      lambda: bl_range(c3_words(*CHAT_RET, f, "kept") for f in BL_OPEN) + bl_range(c3_words(*CHAT_RET, f, "uncut") for f in BL_OPEN)
      + bl_range(c3_sr_words(s_, f) for s_ in ("7B", "13B") for f in BL_OPEN) + (c3_words(*CHAT_RET, "popqa", "next_paragraph") - c3_words(*CHAT_RET, "popqa", "kept"),), T1),
    C("Sec 8, App L", "Llama-2-chat with retrieval, kept texts that end with a colon / questions: PopQA; TriviaQA (7,313); TriviaQA (11,313); smallest and largest share, % (12% to 17%)", (236, 1399, 1238, 7313, 1388, 11313, 12.3, 16.9),
      lambda: tuple(x for f in BL_OPEN for x in (int(c3_flag(*CHAT_RET, f, "opening_line").sum()), len(c3_v(*CHAT_RET, f)))) + bl_range(c3_share(*CHAT_RET, f, "opening_line") for f in BL_OPEN),
      (0, 0, 0, 0, 0, 0, T1, T1)),
    C("Sec 8", "of the 57 leads of the third configuration, those over the two ARC-Challenge cells of Llama-2-chat / of them above zero on the uncut text (post hoc)", (4, 4),
      lambda: (lambda L: (len(L), sum(x[1] > 0 for x in L)))([c3_lead(s_, *k, "arc", "C5") for s_ in ("7B", "13B") for k in CHAT if c3_lead(s_, *k, "arc")[1] > 0])),
    C("Abstract, Table 1, Sec 8, Sec 11", "7B behind Llama-2-chat with retrieval on TriviaQA (11,313): second / third configuration; 13B lead there above zero in both; with empty references removed the 7B interval includes zero in both", (0.8, 0.9, True, True),
      lambda: (-bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313")["lead"][0], -c3_lead("7B", *CHAT_RET, "tqa11313")[0],
               bool(bl_l(SECOND_CFG, "13B", *CHAT_RET, "tqa11313")["lead"][1] > 0 and c3_lead("13B", *CHAT_RET, "tqa11313")[1] > 0),
               bool((lambda a, b: a[1] <= 0 <= a[2] and b[1] <= 0 <= b[2])(bl_l(SECOND_CFG, "7B", *CHAT_RET, "tqa11313", "empty_removed")["lead"], c3_lead("7B", *CHAT_RET, "tqa11313", "primary+corr")))), (T1, T1, 0, 0)),
    *[C("Table L15", f"{bl_name(m, mode)}, {BL_FLABEL[f]}: README / second / third configuration; third minus README, lower, upper; third minus second, lower, upper", C3_L14[(m, mode, f)],
        (lambda m=m, mode=mode, f=f: c3_l14(m, mode, f)), T1) for (m, mode, f) in C3_L14],
    C("App L", "third minus second configuration on the open-domain files: pre-trained models without retrieval, lowest and highest / Llama-2-chat, lowest and highest / pre-trained models with retrieval, lowest and highest", (7.1, 9.8, -0.2, 0.8, -5.3, 7.6),
      lambda: tuple(x for rows in (PRE_NORET, CHAT, PRE_RET) for x in bl_range(c3_file(f)["move"][(SECOND_CFG, m, mode, "own")][0] for m, mode in rows for f in BL_OPEN)), T1),
    C("App L", "PubHealth with every configuration's predictions lower-cased: third minus README, lowest and highest / third minus second, lowest and highest", (-15.3, 11.3, -9.8, 12.2),
      lambda: tuple(x for cfg in (README_CFG, SECOND_CFG) for x in bl_range(c3_file("pubhealth")["move"][(cfg, m, mode, "same")][0] for m, mode in BL_ROWORDER)), T1),
    C("App L", "ARC-Challenge, third minus README / minus second: Llama-2 13B without retrieval; Llama-2 7B without retrieval, and both of its intervals include zero", (14.6, 9.0, 0.7, -1.7, True),
      lambda: (lambda F: (F[(README_CFG, "llama2-13b", "noret", "own")][0], F[(SECOND_CFG, "llama2-13b", "noret", "own")][0], F[(README_CFG, "llama2-7b", "noret", "own")][0], F[(SECOND_CFG, "llama2-7b", "noret", "own")][0],
                          all(F[(cfg, "llama2-7b", "noret", "own")][1] <= 0 <= F[(cfg, "llama2-7b", "noret", "own")][2] for cfg in (README_CFG, SECOND_CFG))))(c3_file("arc")["move"]), (T1, T1, T1, T1, 0)),
    C("App K", "third configuration: generations / withheld for identifier-like text / cell files with at least one / of; by pattern: address or prompt, handle, IP address, profile or account link, user-path link, home folder of a named user, telephone-like number",
      (112564, 444, 11, 27, 10, 27, 3, 390, 34, 1, 5), c3_withheld),
    C("App K", "all three configurations: runs / answers / withheld / released / released answers that repeat their question / released answers of runs with retrieval / of them with 60 or more consecutive characters of the passages in their prompt",
      (206, 761114, 1795, 759319, 25588, 432386, 34622), bl_totals),
    C("App K", "of those, the third configuration: released generations that repeat their question / with a span of their passages; withheld in the first two configurations / answers of the first two", (17411, 10712, 1351, 648550),
      lambda: (c3_data_card()[3], c3_data_card()[2], bl_withheld()[1], bl_withheld()[0])),
]
C3_SAVED = [
    C("saved", "outputs/tables/baselines/config3_cells.csv: rows / cells that differ from this kit's recomputation", (30, 0),
      lambda: c3_csv("config3_cells.csv", lambda r: (r["model"], r["mode"], r["file"]), _c3_cells_want)),
    C("saved", "outputs/tables/baselines/config3_leads.csv: rows / cells that differ from this kit's recomputation", (360, 0),
      lambda: c3_csv("config3_leads.csv", lambda r: (r["selfrag"], r["model"], r["mode"], r["file"], r["rule"]), _c3_leads_want)),
    C("saved", "outputs/tables/baselines/config3_movement.csv: rows / cells that differ from this kit's recomputation", (30, 0),
      lambda: c3_csv("config3_movement.csv", lambda r: (r["model"], r["mode"], r["file"]), _c3_move_want)),
    C("saved", "outputs/tables/baselines/config3_format.csv: rows / cells that differ from this kit's recomputation", (30, 0),
      lambda: c3_csv("config3_format.csv", lambda r: (r["model"], r["mode"], r["file"]), _c3_format_want)),
    C("saved", "outputs/tables/withheld/baseline_config3_withheld.csv: rows / cells that differ from the files", (28, 0), c3_withheld_csv),
    C("files", "third configuration: runs / generations whose text is released / withheld / format flags that differ from their recomputation from the released text / runs with other flag names / runs whose list of withheld generations is not the list of its markers",
      (28, 112120, 444, 0, 0, 0), c3_formats_recomputed),
    C("files", "third configuration, token records of the 28 runs: requests / prompt tokens in all / generated tokens in all / requests that ended at the token limit", (112564, 121594252, 8837380, 79246), c3_token_sums),
    C("files", "third configuration: cell files whose question identifiers are those of our Self-RAG run of the same evaluation file, in its order, of 27", 27, c3_ids_aligned),
    C("files", "third configuration, as outputs/README.md states: runs with retrieval / their released generations / of them with a verbatim span of the passages in their prompt / released generations of all runs that repeat their own question",
      (15, 66459, 10712, 17411), c3_data_card),
]
C3_DATA = [
    C("flags", "third configuration: runs / generations scored again from their released text under every rule / generations withheld / scores that differ from their recomputation / runs with other rule names / questions whose saved score is not the primary rule",
      (28, 112120, 444, 0, 0, 0), c3_scores_recomputed),
    C("App L", "PubHealth, accuracy of a constant answer: always true / always false", (60.7, 39.3), c3_constant_answer, T1),
]


# ---- the runs of Tables G2 and L16 (outputs/instruction_runs, written by analysis/export_instruction_runs.py). They are
# kept outside outputs/per_question, so the counts stated for that folder are those of the earlier runs.
IR_DIR = os.path.join(ROOT, "outputs", "instruction_runs")
IR = "../instruction_runs/selfrag/"         # as a run name for load(), relative to outputs/per_question
IR_CONTROL = IR + "A0_13b_pubhealth_released"
IR_RUN = {PUB7: IR + "A3_7b_pubhealth_paper", PUB13: IR + "A1_13b_pubhealth_paper", ARC7: IR + "A4_7b_arc_paper", ARC13: IR + "A2_13b_arc_paper"}
IR_ALL = [IR_CONTROL] + [IR_RUN[r] for r in CLOSED]
IR_G2 = {  # published / released wording / paper's wording / difference, lower, upper / gained, lost / p
    PUB7: (72.4, 71.9, 71.5, -0.4, -1.5, 0.7, 13, 17, 0.58), PUB13: (74.5, 76.4, 75.9, -0.5, -2.0, 1.0, 28, 33, 0.61),
    ARC7: (67.3, 67.2, 65.4, -1.8, -3.0, -0.6, 14, 35, 0.004), ARC13: (73.1, 73.2, 72.1, -1.1, -2.1, -0.1, 13, 26, 0.053)}
IR_L16 = {  # published / seeds 0, 1, 2 / mean, lower, upper / Table L1 / lead of 7B, lower, upper / lead of 13B, lower, upper
    ("llama2-7b", "noret"): (21.8, 25.1, 26.5, 28.7, 26.7, 25.2, 28.2, 26.0, 40.4, 37.4, 43.5, 46.5, 43.6, 49.3),
    ("llama2-13b", "noret"): (29.4, 32.9, 32.3, 34.4, 33.2, 31.5, 34.9, 28.2, 34.0, 31.1, 36.9, 40.0, 37.2, 42.9),
    ("llama2-13b-chat", "noret"): (38.4, 43.2, 43.2, 41.9, 42.7, 40.2, 45.3, 34.2, 24.4, 21.2, 27.7, 30.5, 27.5, 33.6),
    ("llama2-7b", "ret"): (48.0, 22.1, 23.3, 23.6, 23.0, 21.6, 24.5, 20.0, 44.1, 41.2, 47.2, 50.2, 47.4, 53.1),
    ("llama2-13b", "ret"): (26.0, 29.9, 28.8, 29.4, 29.4, 27.8, 31.0, 22.7, 37.8, 34.9, 40.7, 43.9, 41.0, 46.7),
    ("llama2-13b-chat", "ret"): (37.9, 43.2, 41.6, 43.9, 42.9, 40.4, 45.3, 15.7, 24.3, 21.2, 27.4, 30.3, 27.4, 33.3)}
IR_COMMIT = "082a20176adb7cbcf26f41ab11d2e26daea834dd"


def ir_g2(run):
    a, b = saved(IR_RUN[run]), saved(run)
    return (PUBLISHED[run], 100 * float(b.mean()), 100 * float(a.mean())) + dci(a, b) + flips(IR_RUN[run], run) + (pvalue(a - b),)


def ir_shift(run):            # paper's wording minus released wording, points
    return 100 * float((saved(IR_RUN[run]) - saved(run)).mean())


def ir_bare(run):             # final answers that are a bare label
    return sum(p in (("true", "false") if run in (PUB7, PUB13) else ("A", "B", "C", "D")) for p in load(run)["preds"])


@memo
def ir_cell(m, mode):
    p = os.path.join(IR_DIR, "baselines", "%s_%s_arc.json.gz" % (m, mode))
    if not os.path.exists(p):
        raise Missing("instruction_runs/baselines/%s_%s_arc" % (m, mode))
    return json.load(gzip.open(p, "rt", encoding="utf-8"))


@memo
def ir_old(scoring="script"):
    """Per row of Table L16: per-seed accuracies and (mean, lower, upper) of the older script, of the README configuration, of
    their paired difference and of the leads of the 7B and the 13B checkpoint."""
    out = {}
    for m, mode in BL_ROWORDER:
        V, W = bl_vec(ir_cell(m, mode), scoring), bl_vec(bl_cell(README_CFG, "%s_%s_arc" % (m, mode)), scoring).mean(axis=0)
        v = V.mean(axis=0)
        r = ci_many([v, W, v - W, bl_sr("7B", "arc", scoring) - v, bl_sr("13B", "arc", scoring) - v])
        out[(m, mode)] = dict(acc=[100 * float(x.mean()) for x in V], mean=r[0], current=r[1], diff=r[2], lead7=r[3], lead13=r[4])
    return out


def ir_l16(m, mode):
    x = ir_old()[(m, mode)]
    return (bl_pub(m, mode, "arc"),) + tuple(x["acc"]) + x["mean"] + (x["current"][0],) + x["lead7"] + x["lead13"]


def ir_l16_text():
    R = ir_old()
    gaps = {k: x["mean"][0] - bl_pub(*k, "arc") for k, x in R.items()}
    above = [g for g in gaps.values() if g > 0]
    leads = [x[s] for x in R.values() for s in ("lead7", "lead13")]
    return (min(x[0] for x in leads), sum(x[1] > 0 for x in leads), len(above), min(above), max(above), -gaps[("llama2-7b", "ret")],
            min(abs(g) for g in gaps.values()) > 3.0, sum(x["diff"][0] > 0 for x in R.values()), max(R, key=lambda k: R[k]["diff"][0]) == CHAT_RET)


def ir_records():
    """outputs/logs/instruction_runs_info.txt: (records, with exit code 0, Self-RAG runs with the paper's / the released
    instruction, baseline runs of commit 082a201 with the script and helper file of that commit, of them with an --instruction
    argument and 20 new tokens, per seed)."""
    R = re.split(r"(?m)^===== ", log_text("instruction_runs_info.txt"))[1:]
    old = [r for r in R if "\nrepo_commit: " + IR_COMMIT in r and "\nscript_sha256: 062c6da06716dfb1" in r and "\nutils_sha256: 1d0c2cf9043d725c" in r]
    return (len(R), sum("\nexit_code: 0" in r for r in R), sum("\ninstruction: paper" in r for r in R), sum("\ninstruction: released" in r for r in R),
            len(old), sum(" --instruction Given" in r and " --max_new_tokens 20 " in r for r in old), tuple(sum("\nseed: %d " % k in r for r in old) for k in range(3)))


def ir_files():
    """Files under outputs/instruction_runs: (files, baseline answers, withheld, generated texts that match a pattern of
    analysis/identifier_patterns.py, runs whose withheld list is not the list of their markers, runs or cells whose identifiers
    or lengths are not those of our run of the same evaluation file, removed fields that are present)."""
    ip = identifier_patterns()
    files = answers = held = hits = wrong = order = fields = 0
    for dp, ds, fs in os.walk(IR_DIR):
        for fn in sorted(fs):
            p = os.path.join(dp, fn)
            raw = (gzip.open(p, "rb") if fn.endswith(".gz") else open(p, "rb")).read().decode("utf-8")
            files += 1
            fields += sum('"%s":' % k in raw for k in ("prompts", "text", "question", "answers", "answerKey", "paragraph", "instruction", "ctxs", "choices"))
            hits += sum(not is_withheld(s) and bool(ip.kinds(s)) for s in _texts(json.loads(raw)) if _QUICK.search(s))
    for m, mode in BL_ROWORDER:
        c = ir_cell(m, mode)
        order += c["ids"] != load(ARC7)["ids"]
        for r in c["runs"].values():
            answers += len(r["preds"])
            held += len(r["withheld"])
            wrong += {str(i) for i, p in enumerate(r["preds"]) if is_withheld(p)} != set(r["withheld"])
            order += not len(r["preds"]) == len(r["metric_results"]) == len(r["derived"]["mapped"]) == 1172
    order += sum(load(IR_RUN[r])["ids"] != load(r)["ids"] or len(saved(IR_RUN[r])) != len(saved(r)) for r in CLOSED)
    return (files, answers, held, hits, wrong, order, fields)


def ir_data_card():           # retrieval cells: released answers, with a span of their passage; all cells: with their own question
    R = [(mode, r) for m, mode in BL_ROWORDER for r in ir_cell(m, mode)["runs"].values()]
    return (sum(len(r["preds"]) - len(r["withheld"]) for mode, r in R if mode == "ret"), sum(int(r["answers_with_passage_span"]) for _, r in R),
            sum(int(r["answers_with_question"]) for _, r in R))


def ir_withheld_csv():
    ip = identifier_patterns()
    rows = list(_csv_dicts(os.path.join(TABLES, "withheld", "instruction_runs_withheld.csv")))
    per = {}
    for m, mode in BL_ROWORDER:
        R = ir_cell(m, mode)["runs"].values()
        per["baselines/%s_%s_arc.json.gz" % (m, mode)] = dict(answers=sum(len(r["preds"]) for r in R), withheld=sum(len(r["withheld"]) for r in R),
                                                             **{k: sum(k in v["patterns"] for r in R for v in r["withheld"].values()) for k in ip.PATTERNS})
    per["all"] = {c: sum(v[c] for v in per.values()) for c in ["answers", "withheld"] + list(ip.PATTERNS)}
    return (len(rows), sum(str(per[x["file"]][c]) != x[c] for x in rows for c in x if c != "file"))


def _ir_csv(name, want):
    import csv
    with open(os.path.join(TABLES, "instruction_runs", name), encoding="utf-8", newline="") as fh:
        rows = no_repeats(list(csv.DictReader(fh)), name)
    bad = 0
    for row in rows:
        w = want(row)
        bad += set(w) != set(row) or sum(not _bl_same(row[k], v) for k, v in w.items())
    return (len(rows), int(bad))


def _tri(**k):
    return {n + e: v[j] for n, v in k.items() for j, e in enumerate(("", "_lo", "_hi"))}


def ir_csv_g2():
    def want(row):
        run = BL_SR[(row["selfrag"], row["file"])]
        a, b = (saved(IR_RUN[run]), saved(run)) if row["scoring"] == "script" else (flag(IR_RUN[run], "mapped"), flag(run, "mapped"))
        d = a - b
        return dict(file=row["file"], selfrag=row["selfrag"], run=IR_RUN[run].split("/")[-1], scoring=row["scoring"], n=len(a), published=PUBLISHED[run],
                    gained=int((d > 0).sum()), lost=int((d < 0).sum()), mcnemar_p=pvalue(d), **_tri(released=ci(b), paper=ci(a), difference=ci(d)))
    return _ir_csv("selfrag_instructions.csv", want)


def ir_csv_l16():
    def want(row):
        k = (row["model"], row["mode"])
        x = ir_old(row["scoring"])[k]
        P = [p for r in ir_cell(*k)["runs"].values() for p in r["preds"]]
        return dict(model=k[0], mode=k[1], scoring=row["scoring"], n=1172, published=bl_pub(*k, "arc"), empty_answers_share=100 * float(np.mean([p.strip() == "" for p in P])),
                    **{"acc_seed%d" % j: v for j, v in enumerate(x["acc"])},
                    **_tri(mean=x["mean"], current_script=x["current"], difference=x["diff"], lead_7b=x["lead7"], lead_13b=x["lead13"]))
    return _ir_csv("baselines_older_script.csv", want)


def ir_rescored():
    """With the evaluation file: (answers of the 18 runs scored again from their released text, saved scores that differ,
    digit-key flags that differ)."""
    G = golds(BL_EVAL["arc"])
    n = bad = mapped = 0
    for m, mode in BL_ROWORDER:
        for r in ir_cell(m, mode)["runs"].values():
            for p, g, s, d in zip(r["preds"], G, r["metric_results"], r["derived"]["mapped"]):
                if not is_withheld(p):
                    n += 1
                    bad += int(g[0] in p) != s
                    mapped += int(DIGIT.get(g[0], g[0]) in p) != d
    return (n, bad, mapped)


IR_CHECKS = [
    "Table G2, Table L16 and the text beside them: the original paper's instructions, and the baseline script of commit 082a201 (outputs/instruction_runs)",
    *[C("Table G2", f"{NAME[r]}: published / released wording / paper's wording / difference, lower, upper / gained, lost / exact McNemar p", IR_G2[r],
        (lambda r=r: ir_g2(r)), (0,) + (T1,) * 5 + (0, 0, T2 if IR_G2[r][8] > 0.1 else T3)) for r in CLOSED],
    C("App G", "control, 13B PubHealth with the released wording, against the run of Table 2: final answers / passage answers / passage scores that differ, passage answers in all, questions whose saved score differs / accuracy", (0, 0, 0, 4935, 0, 76.4),
      lambda: run_diff(IR_CONTROL, PUB13) + (acc(IR_CONTROL),), (0,) * 5 + (T1,)),
    C("Sec 4.1", "13B PubHealth with the paper's wording: accuracy / points above the published value", (75.9, 1.4), lambda: (acc(IR_RUN[PUB13]), acc(IR_RUN[PUB13]) - PUBLISHED[PUB13]), T1),
    C("Table G1", "paper's wording minus released wording: PubHealth 7B, 13B / ARC-Challenge 7B, 13B", (-0.4, -0.5, -1.8, -1.1), lambda: tuple(ir_shift(r) for r in CLOSED), T1),
    C("App G", "final answers with the released wording that are not a bare label, the four closed-set runs together", 4, lambda: sum(len(saved(r)) - ir_bare(r) for r in CLOSED)),
    C("App G", "paper's wording: PubHealth intervals that include zero, of 2 / ARC-Challenge runs lower, with an interval below zero, of 2 / ARC-Challenge runs further from the published value than with the released wording, of 2", (2, 2, 2),
      lambda: (sum(ir_g2(r)[4] < 0 < ir_g2(r)[5] for r in (PUB7, PUB13)), sum(ir_g2(r)[5] < 0 for r in (ARC7, ARC13)),
               sum(abs(acc(IR_RUN[r]) - PUBLISHED[r]) > abs(acc(r) - PUBLISHED[r]) for r in (ARC7, ARC13)))),
    *[C("Table L16", f"{bl_name(m, mode)}: published / seeds 0, 1, 2 / mean, lower, upper / Table L1 / 7B lead, lower, upper / 13B lead, lower, upper", IR_L16[(m, mode)],
        (lambda m=m, mode=mode: ir_l16(m, mode)), (0,) + (T1,) * 13) for (m, mode) in IR_L16],
    C("Sec 8, App L", "older script: smallest lead of Self-RAG is 24 points or more (24.3) / leads with an interval above zero, of 12 / rows above the published value, smallest and largest distance / Llama-2 7B with retrieval below it by / no row within 3 points / rows higher than with the current script, of 6 / the largest rise is Llama-2-chat with retrieval",
      (24.3, 12, 5, 3.4, 5.0, 25.0, True, 6, True), ir_l16_text, (T1, 0, 0, T1, T1, T1, 0, 0, 0)),
    C("App G, App L", "run records: runs / with exit code 0 / Self-RAG runs with the paper's, the released instruction / baseline runs with script and helper file of commit 082a201 / of them with an --instruction argument and 20 new tokens / runs with seed 0, 1, 2",
      (23, 23, 4, 1, 18, 18, (6, 6, 6)), ir_records),
]
IR_SAVED = [
    C("saved", "outputs/tables/instruction_runs/selfrag_instructions.csv: rows / cells that differ from this kit's recomputation", (6, 0), ir_csv_g2),
    C("saved", "outputs/tables/instruction_runs/baselines_older_script.csv: rows / cells that differ from this kit's recomputation", (12, 0), ir_csv_l16),
    C("saved", "outputs/tables/withheld/instruction_runs_withheld.csv: rows / cells that differ from the files", (7, 0), ir_withheld_csv),
    C("files", "outputs/instruction_runs: files / baseline answers / withheld for identifier-like text / released texts that match a pattern / runs whose list of withheld answers is not the list of their markers / runs or cells with other identifiers or lengths than our run of the same file / removed fields that are present",
      (16, 21096, 3, 0, 0, 0, 0), ir_files),
    C("files", "outputs/instruction_runs, as outputs/README.md states: released answers of the baseline runs with retrieval / of them with a verbatim span of their passage / released answers of all 18 runs that repeat their own question", (10546, 78, 244), ir_data_card),
    C("files", "the five Self-RAG runs of outputs/instruction_runs: passages / largest difference of the logged signals from the logged token probabilities / flags that disagree / largest difference of the saved from the recomputed score / questions retrieved for, of 5,305", (26525, 0.0, 0, 0.0, 5305),
      lambda: (lambda v: (sum(x[0] for x in v), max(x[1] for x in v), sum(x[2] for x in v), max(formula_gap(r) for r in IR_ALL), sum(decisions_sum(r)[1] for r in IR_ALL)))([probs_gap(r) for r in IR_ALL]), (0, 1e-12, 0, 1e-12, 0)),
]
IR_DATA = [
    C("flags", "Table L16: answers of the 18 runs scored again from their released text / saved scores that differ / digit-key flags that differ", (21093, 0, 0), ir_rescored),
    *[C("flags", f"{r.split('/')[-1]}: flag entries and saved scores that differ from a recomputation from the reference answers", 0, (lambda r=r: flags_wrong(r))) for r in IR_ALL],
]


CHECKS = [
    "Abstract",
    C("Abstract", "the 13B checkpoint differs from the published PubHealth and TriviaQA values: smallest and largest distance over PubHealth and the two TriviaQA files, points", (1.4, 1.9),
      lambda: (lambda v: (min(v), max(v)))([abs(gap(r)) for r in (PUB13, TQW13, TQF13)]), (T1, T1)),
    C("Abstract", "7B TriviaQA: within 0.5 of the published number on the 7,313-row file / on the 11,313-row file / points lower on the 11,313-row file / questions in the two files", (True, False, 0.8, 7313, 11313),
      lambda: (abs(gap(TQW)) <= 0.5, abs(gap(TQF)) <= 0.5, -gap(TQF), len(saved(TQW)), len(saved(TQF))), (0, 0, T1, 0, 0)),
    C("Abstract", "published short-form numbers within 0.5, of four: 7B with TriviaQA on the 7,313-row file / on the 11,313-row file; 13B with either TriviaQA file", (4, 3, 2, 2),
      lambda: (sum(abs(gap(r)) <= 0.5 for r in (POP7, TQW, PUB7, ARC7)), sum(abs(gap(r)) <= 0.5 for r in (POP7, TQF, PUB7, ARC7)),
               sum(abs(gap(r)) <= 0.5 for r in (POP13, TQW13, PUB13, ARC13)), sum(abs(gap(r)) <= 0.5 for r in (POP13, TQF13, PUB13, ARC13)))),
    C("Table 1", "ASQA citation recall, 7B: as released / published (typed in) / with special tokens kept", (50.24, 67.8, 66.88),
      lambda: (lf_ci(BASE, "rec")[0], PUB_ASQA["rec"], lf_ci(FIXB, "rec")[0]), (T2, 0, T2)),
    C("Sec 4.2, Table J3", "ASQA citation recall as released is far below the published value (abstract): points below, 7B / 13B", (17.6, 12.7),
      lambda: (PUB_ASQA["rec"] - lf_ci(BASE, "rec")[0], PUB_ASQA_13B["rec"] - lf_ci(B13, "rec")[0]), (T1, T1)),
    C("Sec 4.2, App E", "as released, no passage answer of the 7B run contains a reflection token and every answer has one citation mark (the library removes the tokens the script turns into citations)", (0, 948),
      lambda: (lf(BASE)["text_with_token"], int((lf(BASE)["marks"] == 1).sum()))),
    C("Abstract", "released score over the first passage in the six open-domain runs: smallest and largest gain", (3.6, 5.3),
      lambda: (min(gain(r)[0] for r in OPEN), max(gain(r)[0] for r in OPEN)), (T1, T1)),
    C("Abstract", "the code's ratio reverses the paper's: runs in which the rank correlation of the two ratios is negative, of 10", 10,
      lambda: sum(rank_corr(r) < 0 for r in TEN)),
    C("Abstract", "runs of the released checkpoints in which the code's rule retrieved for every question at 0.2 (logged decisions), of 10", 10,
      lambda: sum(bool(ratios(r)["did"].all()) and len(ratios(r)["did"]) == len(load(r)["preds"]) for r in TEN)),

    "Section 1 and Table 1: summary (cells not repeated in Table 2 or Table 3)",
    C("Sec 5", "RQ2: TriviaQA questions any output answers correctly, smaller / larger file; ARC-Challenge questions no letter answers correctly", (243, 437, 22),
      lambda: (int(flag(TQW, "gold_has_empty").sum()), int(flag(TQF, "gold_has_empty").sum()), int(flag(ARC7, "key_is_digit").sum()))),
    C("Sec 5", "RQ2: the effect, smallest and largest over the TriviaQA and ARC-Challenge corrections of Table 4, points", (1.0, 1.5),
      lambda: (lambda v: (min(v), max(v)))([abs(defect(r, k)[1]) for r, k in ((TQW, "empty_removed"), (TQF, "empty_removed"), (TQW13, "empty_removed"), (TQF13, "empty_removed"),
                                                                             (ARC7, "mapped"), (ARC13, "mapped"))]), (T1, T1)),
    C("Sec 1", "RQ1: short-form tasks on which the 13B model is reproduced, of four (TriviaQA on either file)", (2, 2),
      lambda: (sum(abs(gap(r)) <= 0.5 for r in (POP13, TQW13, PUB13, ARC13)), sum(abs(gap(r)) <= 0.5 for r in (POP13, TQF13, PUB13, ARC13)))),
    C("Sec 1", "RQ4: runs in which the code's rule retrieved for every question at the documented threshold 0.2, of ten / at threshold 0.5", (10, 0),
      lambda: (sum(shares(r, 0.2)[0] == 100.0 for r in TEN), sum(shares(r, 0.5)[0] == 100.0 for r in TEN))),
    C("Sec 1", "RQ3: dropping the utility signal, largest change in any of the ten runs, points", 0.3, lambda: max(abs(family(r)["drop_use"]["diff"]) for r in TEN), T1),
    C("Table 2", "13B on the two TriviaQA files: accuracy / minus published", (67.5, 67.9, -1.8, -1.4), lambda: (acc(TQW13), acc(TQF13), gap(TQW13), gap(TQF13)), (T1,) * 4),
    C("Table 1", "7B on the larger TriviaQA file: below the published value", 0.8, lambda: -gap(TQF), T1),
    C("Table 1", "short-form runs within 0.3 points of the published value, of ten / the other five: smallest and largest distance, points", (5, 0.5, 1.9),
      lambda: (lambda v: (sum(x <= 0.3 for x in v), min(x for x in v if x > 0.3), max(v)))([abs(gap(r)) for r in TEN]), (0, T1, T1)),
    C("App C", "model size, 13B minus 7B: PubHealth / ARC-Challenge / TriviaQA (7,313) / TriviaQA (11,313) / PopQA", (4.5, 6.1, 1.4, 2.4, 0.9),
      lambda: tuple(dci(saved(a), saved(b))[0] for a, b in ((PUB13, PUB7), (ARC13, ARC7), (TQW13, TQW), (TQF13, TQF), (POP13, POP7))), (T1,) * 5),
    C("Table 1", "ASQA, 13B: ROUGE-L below the published 37.0, released behaviour / citation precision above the published 70.3 with tokens kept", (1.1, 1.01),
      lambda: (37.0 - lf_ci(B13, "rouge")[0], lf_ci(B13K, "prec")[0] - 70.3), (T1, T2)),
    C("Table 1", "ASQA citation metrics with tokens kept, within 1.0 of the published value: 7B precision, 7B recall, 13B precision, 13B recall (the verdict names 13B precision as the exception)", (True, True, False, True),
      lambda: (bool(abs(lf_ci(FIXB, "prec")[0] - PUB_ASQA["prec"]) <= 1.0), bool(abs(lf_ci(FIXB, "rec")[0] - PUB_ASQA["rec"]) <= 1.0),
               bool(abs(lf_ci(B13K, "prec")[0] - PUB_ASQA_13B["prec"]) <= 1.0), bool(abs(lf_ci(B13K, "rec")[0] - PUB_ASQA_13B["rec"]) <= 1.0))),
    C("App C", "model size, 13B minus 7B on PopQA: interval includes zero", True,
      lambda: bool(dci(saved(POP13), saved(POP7))[1] < 0 < dci(saved(POP13), saved(POP7))[2])),
    C("Table 1", "first passage on PubHealth: below the released rule, 7B and 13B / both intervals include zero", (0.9, 0.9, True),
      lambda: (gain(PUB7)[0], gain(PUB13)[0], all(family(r)["first"]["lo"] < 0 < family(r)["first"]["hi"] for r in (PUB7, PUB13))), (T1, T1, 0)),
    C("Sec 6", "relevance alone against the released score, open-domain columns: lowest and highest difference", (-2.8, 1.7),
      lambda: (min(family(r)["rel"]["diff"] for r in OPEN), max(family(r)["rel"]["diff"] for r in OPEN)), (T1, T1)),
    C("Sec 6", "relevance alone significantly below the released score (survives Holm), by column of Table C1: only PopQA 13B", (False, True, False, False, False, False),
      lambda: tuple(bool(family(r)["rel"]["diff"] < 0 and family(r)["rel"]["holm"] < 0.05) for r in OPEN)),

    "Section 2 and Section 3: score formula, repeat runs on the pinned stack, agreement across hardware, the tolerance",
    C("Sec 2", "largest |saved score - (rel + sup + 1.0 x utility + exp(seq))| over all passages of the 10 runs", 9e-16,
      lambda: max(formula_gap(r) for r in TEN), 2e-15),
    C("Sec 2", "relevance, support and utility of every passage against the released formulas applied to the logged token probabilities, ten runs: passages / largest difference / passages whose flag for a generated support or utility token disagrees with the logged probabilities", (422090, 0.0, 0),
      lambda: (sum(probs_gap(r)[0] for r in TEN), max(probs_gap(r)[1] for r in TEN), sum(probs_gap(r)[2] for r in TEN)), (0, 1e-12, 0)),
    C("Sec 2", "the same in the 18 other logged runs (Appendix I, the controls, the 40-question runs; the other checkpoint's README runs where they retrieved): largest difference", 9e-16,
      lambda: max(formula_gap(r) for r in (H_POP, H_PUB, A1_POP, A2_POP, A2_PUB, A2_SPACE, A2_S40, A2_S40IDS, A3_POP_RET, A3_PUB + "#retrieved", A3_POPF, A3_PUBF,
                                           C13_H, C13_A, C13_L, A2_PUB13, SMOKE, SMOKE13)), 2e-15),
    C("Sec 2", "the same with the paper's utility weight 0.5: smallest of the 9 largest differences", 0.5, lambda: min(formula_gap(r, "w05") for r in TEN), T1),
    C("Sec 2", "utility weight 0.5 in place of 1.0: largest change of accuracy in any of the 10 runs, points", 0.2, lambda: max(abs(family(r)["w05"]["diff"]) for r in TEN), T1),
    C("Sec 2", "no-retrieval runs: the text generated from the bare prompt equals the pre-retrieval answer, ARC-Challenge / PubHealth", (1172, 987),
      lambda: (bare_prompt_equal(ARC7), bare_prompt_equal(PUB7))),
    C("Sec 3.1", "questions of the 7,313-row TriviaQA file whose identifier is in the 11,313-row file", 7313,
      lambda: len(set(load(TQW)["ids"]) & set(load(TQF)["ids"]))),
    C("App I", "logged = unlogged run, final answers: PopQA / PubHealth / ARC-Challenge", (1399, 987, 1172),
      lambda: tuple(n_same(u, l, "final") for u, l in ((U_POP, POP7), (U_PUB, PUB7), (U_ARC, ARC7)))),
    C("App I", "per-passage answers and scores bit-identical: PopQA / PubHealth / ARC-Challenge", (13990, 4935, 5860),
      lambda: tuple(n_same(u, l, "passages") for u, l in ((U_POP, POP7), (U_PUB, PUB7), (U_ARC, ARC7)))),
    C("App I", "H100 against the PC, pinned stack, PubHealth: final answers that are the same, of 987", 987, lambda: 987 - n_differ(H_PUB, PUB7)),
    C("App I", "H100 against the PC, pinned stack, PopQA: final answers that differ, of 1,399 / that change correctness", (9, 3),
      lambda: (n_differ(H_POP, POP7), sum(flips(POP7, H_POP)))),
    C("Sec 3.4", "what the controls moved, points, 7B: second GPU type (PopQA, PubHealth) and current libraries (PopQA, PubHealth)", (0.1, 0.0, 0.0, 0.3),
      lambda: tuple(abs(acc(a) - acc(b)) for a, b in ((H_POP, POP7), (H_PUB, PUB7), (A2_POP, POP7), (A2_PUB, PUB7))), (T1,) * 4),
    C("Sec 3.4", "the same, 13B on PubHealth: another H100, the A100, the L40S, current libraries / the largest of all eight controls (the paper: at most 0.4)", (0.0, 0.0, 0.0, 0.4, 0.4),
      lambda: (lambda v, w: v + (max(v + w),))(tuple(abs(acc(a) - acc(PUB13)) for a in (C13_H, C13_A, C13_L, A2_PUB13)),
                                               tuple(abs(acc(a) - acc(b)) for a, b in ((H_POP, POP7), (H_PUB, PUB7), (A2_POP, POP7), (A2_PUB, PUB7)))), (T1,) * 5),
    C("Sec 3.4", "every control moved less than the tolerance of 0.5 points: largest movement, unrounded, is below 0.5", True,
      lambda: max(abs(acc(a) - acc(b)) for a, b in ((H_POP, POP7), (H_PUB, PUB7), (A2_POP, POP7), (A2_PUB, PUB7), (C13_H, PUB13), (C13_A, PUB13), (C13_L, PUB13), (A2_PUB13, PUB13))) < 0.5),
    C("Sec 3.4", "the tolerance lies below the 13B gaps on PubHealth and TriviaQA (both files) and above the six others: smallest and largest 13B gap / largest other gap", (1.4, 1.9, 0.5),
      lambda: (min(abs(gap(r)) for r in (PUB13, TQW13, TQF13)), max(abs(gap(r)) for r in (PUB13, TQW13, TQF13)),
               max(abs(gap(r)) for r in EIGHT if r not in (PUB13, TQW13))), (T1, T1, T1)),
    C("App A", "detectable difference: the factor 1.96 + 0.84 (normal quantiles for two-sided 5% and 80% power)", 2.80,
      lambda: (lambda nd: nd.inv_cdf(0.975) + nd.inv_cdf(0.80))(__import__("statistics").NormalDist()), T2),

    "Figure 1, Table 2 and Section 4.1: short-form reproduction",
    *[C("Table 2", f"{NAME[r]}: accuracy with interval", v[0], (lambda r=r: ci(saved(r))), CI3) for r, v in TABLE2.items()],
    *[C("Table 2", f"{NAME[r]}: ours - published in points / in questions (the end nearer zero, the end farther from zero)", (v[1],) + v[2],
        (lambda r=r: (gap(r),) + gap_questions(r)), (T1, 0, 0)) for r, v in TABLE2.items()],
    C("Table 2", "questions in each run", (1399, 1399, 7313, 11313, 7313, 11313, 987, 987, 1172, 1172), lambda: tuple(len(load(r)["preds"]) for r in TEN)),
    C("Figure 1", "runs drawn inside the band of 0.5 points, of ten / the four outside it are 13B TriviaQA (both files), 7B on the larger TriviaQA file and 13B PubHealth", (6, True),
      lambda: (sum(abs(gap(r)) <= 0.5 for r in TEN), {r for r in TEN if abs(gap(r)) > 0.5} == {TQW13, TQF13, TQF, PUB13})),
    C("Figure 1", "rows of the saved table reproduction.csv the figure is drawn from that carry a published value (one marker each)", 10,
      lambda: sum(1 for r in table_rows("final", "reproduction.csv") if r.get("published") not in ("", None))),
    C("Sec 4", "published short-form accuracies the release returns within 0.5 points, of eight: TriviaQA on the 7,313-row file / on the 11,313-row file", (6, 5),
      lambda: (reproduced_count(EIGHT, 0.5), reproduced_count(EIGHT_F, 0.5))),
    C("App I", "two GPU types, pinned stack: answers whose correctness changes, PopQA / PubHealth", (3, 0),
      lambda: (sum(flips(POP7, H_POP)), sum(flips(PUB7, H_PUB)))),
    C("App I", "7B on current libraries minus pinned: PubHealth / PopQA, points", (0.3, 0.0),
      lambda: (dci(saved(A2_PUB), saved(PUB7))[0], dci(saved(A2_POP), saved(POP7))[0]), (T1, T1)),
    C("Sec 4.1", "the same TriviaQA questions, plain passage list below the _w_gs list, points", 1.3, lambda: -dci(saved(TQF_SH), saved(TQW))[0], T1),
    C("Sec 4.1", "gaps of at most 0.3 points among the ten runs / the largest of them", (5, 0.2), lambda: (sum(abs(gap(r)) <= 0.3 for r in TEN), max(abs(gap(r)) for r in TEN if abs(gap(r)) <= 0.3)), (0, T1)),
    C("Sec 4.1", "PubHealth 7B: claims lower / points from the printed 72.4 / points from the implied count / the implied count of correct claims", (5, 0.46, 0.51, 715),
      lambda: (-gap_questions(PUB7)[0], -gap(PUB7), 100 * -gap_questions(PUB7)[0] / 987, published_counts(PUB7)[0]), (0, T2, T2, 0)),
    C("Sec 4.1", "PubHealth 7B: the published value implies one count only / claims moved by the change of library version", (True, 3),
      lambda: (published_counts(PUB7)[0] == published_counts(PUB7)[1], int(saved(A2_PUB).sum() - saved(PUB7).sum()))),
    C("Table 2", "13B: PubHealth claims above the published value / TriviaQA questions below it (range), 7,313-row file / 11,313-row file", (19, 126, 132, 149, 159),
      lambda: (gap_questions(PUB13)[0], -gap_questions(TQW13)[0], -gap_questions(TQW13)[1], -gap_questions(TQF13)[0], -gap_questions(TQF13)[1])),
    C("Sec 4.1", "13B on the 11,313-row file: correct answers / questions / questions the code's rule retrieved for", (7686, 11313, 11313),
      lambda: (int(saved(TQF13).sum()), len(saved(TQF13)), int(ratios(TQF13)["did"].sum()))),
    C("Sec 4.1", "Open-RAG's Self-RAG 13B row (76.3 PubHealth, 67.5 TriviaQA) within 0.1 of ours / our two values", (True, True, 76.4, 67.5),
      lambda: (abs(acc(PUB13) - OPENRAG_13B[PUB13]) <= 0.1, abs(acc(TQW13) - OPENRAG_13B[TQW13]) <= 0.1, acc(PUB13), acc(TQW13)), (0, 0, T1, T1)),
    C("Tables 2, I1", "_w_gs TriviaQA file, 7B: within 0.3 of the published number / plain file: accuracy on all its questions / on the shared questions", (True, 65.6, 64.8),
      lambda: (abs(gap(TQW)) <= 0.3, acc(TQF), acc(TQF_SH)), (0, T1, T1)),
    C("App C", "13B minus 7B on TriviaQA (7,313): difference with interval", (1.4, 0.5, 2.2), lambda: dci(saved(TQW13), saved(TQW)), CI3),
    C("App C", "13B minus 7B on TriviaQA (11,313): difference with interval", (2.4, 1.8, 3.0), lambda: dci(saved(TQF13), saved(TQF)), CI3),
    C("App C", "13B minus 7B on PopQA: difference / interval includes zero / detectable difference", (0.9, True, 2.6),
      lambda: (dci(saved(POP13), saved(POP7))[0], bool(dci(saved(POP13), saved(POP7))[1] < 0 < dci(saved(POP13), saved(POP7))[2]),
               mdd(saved(POP13), saved(POP7))), (T1, 0, T1)),

    "Table 3 and Section 4.2: ASQA, 7B, 948 questions",
    C("Table 3", "questions in each of the seven configurations", (948,) * 7, lambda: tuple(lf(c)["n"] for c in TABLE3)),
    C("Table 3", "pinned stack: questions on which any candidate's reflection tokens differ from the released behaviour, 3 configurations", (0, 0, 0),
      lambda: tuple(lf_count(c, "tokens") for c in (FIXA, FIXB, FIXAB))),
    *[C("Table 3" if c in (BASE, FIXB, B13, B13K) else "App I" if c == NEW else "Table E4", f"{LFNAME[c]}: {lab}", TABLE3[c][j], (lambda c=c, k=k: lf_ci(c, k)), LF3)
      for c in TABLE3 for j, (k, lab) in enumerate(LFKEY)],
    C("Sec 4.2", "released behaviour: str_em and ROUGE-L within 0.1 of the published values", (True, True),
      lambda: (bool(abs(lf_ci(BASE, "str_em")[0] - 30.0) <= 0.1), bool(abs(lf_ci(BASE, "rouge")[0] - 35.7) <= 0.1))),
    C("Sec 4.2", "released behaviour: citation precision / recall below the published value", (2.9, 17.6),
      lambda: (66.9 - lf_ci(BASE, "prec")[0], 67.8 - lf_ci(BASE, "rec")[0]), (T1, T1)),
    C("Sec 4.2", "special tokens kept: both citation metrics within 1.0 of the published table / str_em unchanged on every question", (True, 0),
      lambda: (bool(abs(lf_ci(FIXB, "prec")[0] - 66.9) <= 1.0 and abs(lf_ci(FIXB, "rec")[0] - 67.8) <= 1.0), lf_count(FIXB, "str_em"))),
    C("App E", "passage answers that contain a reflection token: pinned stack as released / with the option off", (0, 4740),
      lambda: (lf(BASE)["text_with_token"], lf(FIXB)["text_with_token"])),
    C("Sec 4.2", "answers with more than one sentence group, of 948 (released behaviour)", 337, lambda: int((lf(BASE)["groups"] > 1).sum())),
    C("Sec 4.2", "tokens kept: questions whose generated tokens differ / whose chosen passage differs / whose final string differs", (0, 0, 337),
      lambda: (lf_count(FIXB, "tokens"), lf_count(FIXB, "passage"), lf_count(FIXB, "output"))),
    C("App E", "citation marks per answer: as released / with the tokens kept", (1.000, 1.522),
      lambda: (float(lf(BASE)["marks"].mean()), float(lf(FIXB)["marks"].mean())), (T3, T3)),
    C("Sec 4.2", "tokens kept: rise of citation recall / precision", (16.64, 3.81), lambda: (lf_d(FIXB, "rec")[0], lf_d(FIXB, "prec")[0]), (T2, T2)),
    C("Sec 4.2", "our run with tokens kept against the evaluation output posted in issue 4: within 0.2 on all four metrics / largest difference", (True, 0.14),
      lambda: (lambda d: (max(d) <= 0.2, max(d)))([abs(lf_ci(FIXB, k)[0] - POSTED_ASQA[k]) for k, _ in LFKEY]), (0, T2)),
    C("Sec 4.2", "13B: citation recall below the published 71.3 as released / with tokens kept; precision above the published 70.3 with tokens kept", (12.7, 0.9, 1.0),
      lambda: (71.3 - lf_ci(B13, "rec")[0], 71.3 - lf_ci(B13K, "rec")[0], lf_ci(B13K, "prec")[0] - 70.3), (T1, T1, T1)),
    C("Sec 4.2", "13B: ROUGE-L below the published 37.0, as released / with tokens kept; ROUGE-L of the 13B evaluation output posted in issue 4", (1.1, 1.0, 36.0),
      lambda: (37.0 - lf_ci(B13, "rouge")[0], 37.0 - lf_ci(B13K, "rouge")[0], POSTED_ASQA_13B["rouge"]), (T1, T1, T1)),
    C("Sec 4.2", "our 13B run with tokens kept against the 13B output posted in issue 4: within 0.2 on all four metrics / largest difference", (True, 0.11),
      lambda: (lambda d: (max(d) <= 0.2, max(d)))([abs(lf_ci(B13K, k)[0] - POSTED_ASQA_13B[k]) for k, _ in LFKEY]), (0, T2)),
    C("App E", "utility score as released: largest value over all passage answers", 0.0, lambda: float(np.abs(lf(BASE)["utility"]).max())),
    C("App E", "loop corrected: chosen passage changes on / str_em change with interval", (25, 0.32, 0.0, 0.69),
      lambda: (lf_count(FIXA, "passage"),) + lf_d(FIXA, "str_em"), (0, T2, TLF, TLF)),
    C("App E", "13B: answers with more than one sentence group as released / final strings that change with tokens kept / citation marks per answer, both", (236, 238, 1.000, 1.393),
      lambda: (int((lf(B13)["groups"] > 1).sum()), lf_count(B13K, "output", B13), float(lf(B13)["marks"].mean()), float(lf(B13K)["marks"].mean())), (0, 0, T3, T3)),
    C("App E", "13B, tokens kept: rise of citation recall with interval / of precision with interval", (11.87, 10.40, 13.33, 2.64, 1.70, 3.59),
      lambda: lf_d(B13K, "rec", B13) + lf_d(B13K, "prec", B13), (T2, TLF, TLF, T2, TLF, TLF)),
    C("App E", "13B evaluation output posted in issue 4 on 2023-12-01 (typed in), at two decimals: recall / precision / str_em / ROUGE-L", (70.35, 71.26, 31.66, 36.01),
      lambda: (POSTED_ASQA_13B["rec"], POSTED_ASQA_13B["prec"], POSTED_ASQA_13B["str_em"], POSTED_ASQA_13B["rouge"]), (T2,) * 4),
    C("App E", "13B: passage answers (candidates) as released / with tokens kept; segments beyond one per answer with tokens kept (3 questions go one level deeper; 7B: 0); chosen passage differs", (4740, 4755, 3, 0, 2),
      lambda: (lf(B13)["n_cands"], lf(B13K)["n_cands"], lf(B13K)["segments"] - lf(B13K)["n"], lf(FIXB)["segments"] - lf(FIXB)["n"],
               lf_count(B13K, "passage", B13))),
    C("App E", "13B: [Retrieval] tokens generated in any passage answer, as released / tokens kept; passage answers whose text contains a reflection token", (0, 0, 0, 4755),
      lambda: (lf(B13)["retrieval_tokens"], lf(B13K)["retrieval_tokens"], lf(B13)["text_with_token"], lf(B13K)["text_with_token"])),
    C("App E", "13B citation recall a user reported in issue 4 (58.35, typed in) against ours as released: difference", 0.2, lambda: abs(lf_ci(B13, "rec")[0] - 58.35016073940123), T1),

    "Table 4, Table F1 and Section 5: scoring corrections",
    *[C(tab, f"{lab}, {NAME[r]}: rows with the feature", rows, (lambda r=r, has=has: int(flag(r, has).sum())))
      for tab, lab, r, key, has, rows, v in TABLE4 if has],
    *[C(tab, f"{lab}, {NAME[r]}: questions changed, change with interval", v, (lambda r=r, key=key: defect(r, key)), (0, T1, T1, T1))
      for tab, lab, r, key, has, rows, v in TABLE4],
    C("Sec 5", "empty references removed lowers TriviaQA by (smallest, largest of four runs) / digit keys mapped raises ARC-Challenge by", (1.0, 1.3, 1.5),
      lambda: (min(-defect(r, "empty_removed")[1] for r in (TQW, TQF, TQW13, TQF13)), max(-defect(r, "empty_removed")[1] for r in (TQW, TQF, TQW13, TQF13)),
               defect(ARC7, "mapped")[1]), (T1, T1, T1)),
    C("Sec 5", "TriviaQA rows with an empty reference: 7,313-row file / 11,313-row file", (243, 437),
      lambda: (int(flag(TQW, "gold_has_empty").sum()), int(flag(TQF, "gold_has_empty").sum()))),
    C("App F", "trace to the original TriviaQA release (saved output): questions / reference list equals all strings of the answer object except its type", (11313, 11313),
      lambda: (trace()["original"]["questions"], trace()["files"]["triviaqa_test.jsonl"]["reference_list_equals_all_strings_of_answer_object_except_Type"])),
    C("App F", "the same: rows with an empty reference of type Numerical / Range / other; all Numerical and all Range rows have one; the other row", (402, 34, 1, "402 of 402", "34 of 34", "qf_1637"),
      lambda: (lambda f: (f["empty_by_answer_type"]["Numerical"], f["empty_by_answer_type"]["Range"], f["empty_by_answer_type"]["WikipediaEntity"],
                          f["share_of_type_with_empty_reference"]["Numerical"], f["share_of_type_with_empty_reference"]["Range"],
                          ",".join(f["rows_with_empty_reference_not_Numerical_or_Range"])))(trace()["files"]["triviaqa_test.jsonl"])),
    C("App F", "the same, smaller file: Numerical / Range / other rows with an empty reference", (213, 29, 1),
      lambda: (lambda f: (f["empty_by_answer_type"]["Numerical"], f["empty_by_answer_type"]["Range"], f["empty_by_answer_type"]["WikipediaEntity"]))(trace()["files"]["triviaqa_test_w_gs.jsonl"])),
    C("App F", "the same: other public copies of TriviaQA (DPR, KILT, FlashRAG), rows with an empty reference", (0, 0, 0),
      lambda: tuple(trace()["other_copies"][k]["rows_with_an_empty_reference"] for k in ("DPR", "KILT", "FlashRAG"))),
    C("App F", "the same: keeping only aliases and values, further fall of accuracy after the empty strings are removed, four runs, points", (0.3, 0.3, 0.3, 0.3),
      lambda: tuple(trace()["rescoring"][k]["accuracy_empty_removed"] - trace()["rescoring"][k]["accuracy_only_aliases_and_values"] for k in TRACE_RUN), (T1,) * 4),
    C("App F", "the same: further questions whose score changes, four runs (the paper prints the range 20 to 35)", (20, 35, 20, 30),
      lambda: tuple(trace()["rescoring"][k]["further_questions_changed_by_keeping_only_aliases_and_values"] for k in TRACE_RUN)),
    C("App F", "saved trace against the released runs: numbers compared / numbers that differ", (24, 0), trace_against_runs),
    C("Sec 5", "ARC-Challenge: rows with a digit key, of 1,172 / scored correct as released / with the key mapped (7B)", (22, 0, 18),
      lambda: (int(flag(ARC7, "key_is_digit").sum()), int(saved(ARC7)[flag(ARC7, "key_is_digit") == 1].sum()),
               int(flag(ARC7, "mapped")[flag(ARC7, "key_is_digit") == 1].sum()))),
    C("Sec 5", "ARC-Challenge 7B with the 22 rows scored wrong: our accuracy / its distance from the published 67.3", (67.2, 0.1), lambda: (acc(ARC7), abs(gap(ARC7))), (T1, T1)),
    C("Table F1", "PopQA answers of the 7B model credited only through a one- or two-character reference", 7, lambda: defect(POP7, "short_removed")[0]),
    C("Sec 5", "aliases removed: smallest and largest change, six open-domain runs / stricter test, the same runs (all with retrieval): smallest and largest absolute change", (0.1, 0.5, 0.1, 3.1),
      lambda: (lambda a, s: (min(a), max(a), min(s), max(s)))([abs(defect(r, "short_removed")[1]) for r in OPEN],
                                                              [abs(defect(r, "strict")[1]) for r in OPEN]), (T1,) * 4),
    C("App F", "stricter matching: runs of Table F1 with retrieval in which accuracy rises (the two 13B TriviaQA runs), of six", (2, True),
      lambda: (sum(defect(r, "strict")[1] > 0 for r in OPEN), {r for r in OPEN if defect(r, "strict")[1] > 0} == {TQW13, TQF13})),
    C("App F", "effect of retrieval on PopQA (7B, separate no-retrieval run): released metric / stricter matching", (26.4, 31.5),
      lambda: (dci(saved(POP7), saved(NR_POP))[0], dci(flag(POP7, "strict"), flag(NR_POP, "strict"))[0]), (T1, T1)),

    "Figure 2, Table C1 and Section 6: selection rules, open-domain sets",
    *[C("Table C1", f"released rule, accuracy: {NAME[r]}", v, (lambda r=r: 100 * rule(r, "released").mean()), T1)
      for r, v in zip(OPEN, (55.0, 55.9, 66.2, 65.6, 67.5, 67.9))],
    *[C("Table C1", f"{RULE[k]}, {NAME[r]}", v, (lambda r=r, k=k: cell(r, k)), CELL)
      for k, row in TABLE5.items() for r, v in zip(OPEN, row)],
    C("Table C1", "comparisons per column (the Holm family)", (13,) * 6, lambda: tuple(multiplicity(r)[0] for r in OPEN)),
    C("Sec 6", "questions on which our released rule does not return the saved correctness, 10 runs", 0,
      lambda: sum(int((rule(r, "released") != saved(r)).sum()) for r in TEN)),
    C("Sec 6", "released score over the first passage, PopQA and TriviaQA: smallest and largest gain / columns in which the difference survives Holm, of six", (3.6, 5.3, 6),
      lambda: (min(gain(r)[0] for r in OPEN), max(gain(r)[0] for r in OPEN), sum(family(r)["first"]["holm"] < 0.05 for r in OPEN)), (T1, T1, 0)),
    C("Sec 6", "relevance alone ahead of the released score (gain that survives Holm), by column of Table C1: only the two 7B TriviaQA columns", (False, False, True, True, False, False),
      lambda: tuple(bool(family(r)["rel"]["diff"] > 0 and family(r)["rel"]["holm"] < 0.05) for r in OPEN)),
    C("Figure 2", "every interval drawn lies inside the axis of its block: small-effect rules in (-7.2, 3.2), large-effect rules in (-36, 21)", True,
      lambda: all((-7.2 if k in ("first", "rel", "sup", "drop_rel", "drop_sup", "drop_use", "drop_seq", "w05") else -36) < family(r)[k]["lo"]
                  and family(r)[k]["hi"] < (3.2 if k in ("first", "rel", "sup", "drop_rel", "drop_sup", "drop_use", "drop_seq", "w05") else 21)
                  for r in OPEN for k in TABLE5)),
    C("App A", "PopQA 7B: accuracy of the first passage / of the sixth, which heads the second list", (50.9, 44.7),
      lambda: (by_position(POP7, 0, 1)[0], by_position(POP7, 5, 6)[0]), (T1, T1)),
    C("Sec 6", "retriever's top ten alone, gain over the first passage: TriviaQA (shared questions) / PopQA / exact test p for PopQA", (4.0, 1.8, 0.057),
      lambda: (gain(TQF_SH)[0], gain(A1_POP)[0], family(A1_POP)["first"]["p"]), (T1, T1, T3)),
    C("App C", "PopQA, drop relevance, support or utility, either model: largest change", 0.4,
      lambda: max(abs(family(r)[k]["diff"]) for r in (POP7, POP13) for k in ("drop_rel", "drop_sup", "drop_use")), T1),
    C("App C", "the same six rows: smallest and largest detectable difference", (0.7, 1.6),
      lambda: (lambda v: (min(v), max(v)))([mdd(rule(r, k), rule(r, "released")) for r in (POP7, POP13) for k in ("drop_rel", "drop_sup", "drop_use")]), (T1, T1)),
    C("App C", "PopQA 7B: dropping all three critique signals (sequence score only) costs", 2.9, lambda: -family(POP7)["seq"]["diff"], T1),
    C("Sec 6", "relevance alone on TriviaQA, 7B: gain with the _w_gs passages / with the plain passages", (1.7, 0.9),
      lambda: (family(TQW)["rel"]["diff"], family(TQF)["rel"]["diff"]), (T1, T1)),
    C("App D", "the 4,000 questions only the larger file contains: how many / relevance-only gain with interval", (4000, 0.88, 0.0, 1.73),
      lambda: (len(load(TQF_ONLY)["preds"]),) + dci(rule(TQF_ONLY, "rel"), rule(TQF_ONLY, "released")), (0, T2, T2, T2)),
    C("Sec 6", "13B, relevance alone: interval includes zero on TriviaQA, both files / loss on PopQA", (True, True, 2.8),
      lambda: (bool(family(TQW13)["rel"]["lo"] < 0 < family(TQW13)["rel"]["hi"]), bool(family(TQF13)["rel"]["lo"] < 0 < family(TQF13)["rel"]["hi"]),
               -family(POP13)["rel"]["diff"]), (0, 0, T1)),
    C("Table D1", "relevance: the two highest values within 0.01 of each other, TriviaQA (7,313) / (11,313), % of questions", (83.8, 80.4),
      lambda: (top2_within(TQW, "rel"), top2_within(TQF, "rel")), (T1, T1)),
    C("Sec 6", "TriviaQA 7B, ties at 0.01: relevance alone below the released rule under all three tie rules, both files", True,
      lambda: all(max(near_tie(r, "rel")[2:]) < 100 * rule(r, "released").mean() for r in (TQW, TQF))),
    C("App D", "the relevance-only gain survives noise of the size measured between two GPU types: lowest relevance-only accuracy over 200 draws above the highest released-rule accuracy, both TriviaQA files", (True, True),
      lambda: tuple(noise_range(r)["rel"][0] > noise_range(r)["released"][1] for r in (TQW, TQF))),
    C("Sec 6", "drop utility, largest change in the six open-domain columns / utility weight 0.5, largest in the six", (0.3, 0.2),
      lambda: (max(abs(family(r)["drop_use"]["diff"]) for r in OPEN), max(abs(family(r)["w05"]["diff"]) for r in OPEN)), (T1, T1)),
    C("Sec 6", "drop utility: columns of Table C1 in which the change survives Holm, of six / it is 13B on the larger TriviaQA file / runs of the ten in which it survives", (1, True, 1),
      lambda: (sum(family(r)["drop_use"]["holm"] < 0.05 for r in OPEN), bool(family(TQF13)["drop_use"]["holm"] < 0.05), sum(family(r)["drop_use"]["holm"] < 0.05 for r in TEN))),
    C("App C", "drop utility with the 13B model on TriviaQA: loss on the larger file / its Holm-adjusted p; loss on the smaller file / its Holm-adjusted p", (0.3, 0.025, 0.3, 0.17),
      lambda: (-family(TQF13)["drop_use"]["diff"], family(TQF13)["drop_use"]["holm"], -family(TQW13)["drop_use"]["diff"], family(TQW13)["drop_use"]["holm"]), (T1, T3, T1, T2)),
    C("Sec 6", "utility weight 0.5: columns of Tables C1 and C2 in which the change survives Holm, of ten", 0, lambda: sum(family(r)["w05"]["holm"] < 0.05 for r in TEN)),
    C("App C", "utility: top two values within 0.01, smallest and largest share over the six columns of Table C1", (89.6, 98.4),
      lambda: (min(top2_within(r, "use") for r in OPEN), max(top2_within(r, "use") for r in OPEN)), (T1, T1)),

    "Table C2, Table C3, Section 6 and Appendix C: closed-set tasks, multiplicity",
    *[C("Table C2", f"released rule, accuracy: {NAME[r]}", v, (lambda r=r: 100 * rule(r, "released").mean()), T1)
      for r, v in zip(CLOSED, (71.9, 76.4, 67.2, 73.2))],
    *[C("Table C2", f"{RULE[k]}, {NAME[r]}", v, (lambda r=r, k=k: cell(r, k)), CELL) for k, row in TABLEC1.items() for r, v in zip(CLOSED, row)],
    *[C("Table C3", f"{NAME[r]}: comparisons / p < 0.05 uncorrected / survive Holm", v, (lambda r=r: multiplicity(r))) for r, v in TABLEC2.items()],
    C("Sec 6", "largest difference from the released rule among the rules that use the scores, 4 runs", 0.7,
      lambda: max(abs(family(r)[k]["diff"]) for r in CLOSED for k in SCORE_RULES), T1),
    C("Sec 6", "all passages give the same answer: smallest and largest share over the 4 runs", (87.9, 89.9),
      lambda: (min(one_answer_share(r) for r in CLOSED), max(one_answer_share(r) for r in CLOSED)), (T1, T1)),
    C("Sec 6, App C", "PubHealth, first passage below the released rule, 7B / 13B, and the two detectable differences", (0.9, 0.9, 1.7, 1.6),
      lambda: (gain(PUB7)[0], gain(PUB13)[0], mdd(rule(PUB7, "first"), rule(PUB7, "released")), mdd(rule(PUB13, "first"), rule(PUB13, "released"))), (T1,) * 4),
    C("App C, Table C4", "retrieval against the separate no-retrieval run (7B): PopQA / PubHealth / ARC-Challenge", (26.4, 1.8, -0.2),
      lambda: tuple(dci(saved(r), saved(NORET[r]))[0] for r in (POP7, PUB7, ARC7)), (T1,) * 3),
    C("App C", "PubHealth and ARC-Challenge: both intervals include zero / detectable differences", (True, 3.6, 1.9),
      lambda: (all(dci(saved(r), saved(NORET[r]))[1] < 0 < dci(saved(r), saved(NORET[r]))[2] for r in (PUB7, ARC7)),
               mdd(saved(PUB7), saved(NR_PUB)), mdd(saved(ARC7), saved(NR_ARC))), (0, T1, T1)),
    C("App C", "comparisons with the released rule in the ten columns", 138, lambda: sum(multiplicity(r)[0] for r in TEN)),
    C("App C", "PopQA 7B, support only: interval excludes zero / Holm-adjusted p (two significant digits, as every p in the paper)", (True, 0.14),
      lambda: (bool(family(POP7)["sup"]["hi"] < 0), family(POP7)["sup"]["holm"]), (0, T2)),
    C("App C", "one Holm correction over all 138: first-passage differences that survive, of the six open-domain columns", 6,
      lambda: sum(holm_all()[(r, "first")] < 0.05 for r in OPEN)),
    C("App C", "the same correction: relevance-only gain survives on the _w_gs TriviaQA file / on the plain file", (True, False),
      lambda: (holm_all()[(TQW, "rel")] < 0.05, holm_all()[(TQF, "rel")] < 0.05)),
    C("App C", "stricter matching, relevance only on TriviaQA (7B): gain on the two files", (1.5, 0.7),
      lambda: (cell(TQW, "rel", True)[0], cell(TQF, "rel", True)[0]), (T1, T1)),
    C("App C", "wider family per dataset: PubHealth pre-retrieval row of the 13B model survives / retrieval effect on PopQA / 13B gain on PubHealth / on ARC-Challenge", (False, True, True, True),
      lambda: (pooled_family("pubhealth")["13B: pre"][1] < 0.05, pooled_family("popqa")["retrieval effect"][1] < 0.05,
               pooled_family("pubhealth")["13B minus 7B"][1] < 0.05, pooled_family("arc")["13B minus 7B"][1] < 0.05)),
    C("App C", "13B minus 7B with the first passage alone: PubHealth / ARC-Challenge; under the released rule: PubHealth / ARC-Challenge", (4.5, 5.1, 4.5, 6.1),
      lambda: (dci(rule(PUB13, "first"), rule(PUB7, "first"))[0], dci(rule(ARC13, "first"), rule(ARC7, "first"))[0],
               dci(saved(PUB13), saved(PUB7))[0], dci(saved(ARC13), saved(ARC7))[0]), (T1,) * 4),
    C("App C", "PopQA 13B: empty passage answers (of 13,990) / questions on which sequence score only selects one", (588, 130), lambda: empty_answers(POP13)),
    C("App C", "sequence score only, 13B against 7B: PopQA / TriviaQA (7,313) / TriviaQA (11,313), loss in points", (10.9, 2.9, 11.8, 3.7, 3.1, 2.9),
      lambda: tuple(-family(r)["seq"]["diff"] for r in (POP13, POP7, TQW13, TQW, TQF13, TQF)), (T1,) * 6),
    C("App A", "13B, first 40 questions of the earlier TriviaQA run again on the machines of 2026-12-25: same final answer / passage answers and scores bit-identical, of 400 / identical retrieval decisions", (40, 400, 40),
      lambda: (n_same(SMOKE13, TQW13, "final"), n_same(SMOKE13, TQW13, "passages"), sum(x == y for x, y in zip(load(SMOKE13)["decisions"], load(TQW13)["decisions"])))),
    C("App A", "13B weight files: SHA-256 in data/MODEL_FILES.sha256 (first eight digits) / the same three values in the setup log of the rented machine", ("ff5f0484", "d5783d52", "93b4e2d1", 3),
      lambda: (lambda h, log: tuple(x[:8] for x in h) + (sum(x in log for x in h),))(
          [l.split()[0] for l in open(os.path.join(ROOT, "data", "MODEL_FILES.sha256"), encoding="utf-8") if "selfrag_llama2_13b/pytorch_model-0000" in l and not l.startswith("#")],
          open(os.path.join(ROOT, "outputs", "logs", "rented_gpu_13b_setup.log"), encoding="utf-8").read())),
    C("App A", "7B weight files: the two SHA-256 values of data/MODEL_FILES.sha256 found in both setup logs (2026-12-24 / 2026-12-25)", (2, 2),
      lambda: (lambda h: tuple(sum(x in open(os.path.join(ROOT, "outputs", "logs", f), encoding="utf-8").read() for x in h) for f in ("rented_gpu_setup.log", "rented_gpu_13b_setup.log")))(
          [l.split()[0] for l in open(os.path.join(ROOT, "data", "MODEL_FILES.sha256"), encoding="utf-8") if "selfrag_llama2_7b/pytorch_model-0000" in l and not l.startswith("#")])),
    C("App B", "13B PubHealth runs of 2026-12-25, status lines: the pinned H100 control did not use 0.42 (a fraction set per card, Appendix I) / the current-stack run did", (True, True),
      lambda: (lambda h, n: ("pubhealth_13b_pinned start" in h and "util=0.42" not in h, "pubhealth_13b_new start" in n and "util=0.42" in n))(
          open(os.path.join(ROOT, "outputs", "logs", "replication13b_control_pinned_h100_status.txt"), encoding="utf-8").read(),
          open(os.path.join(ROOT, "outputs", "logs", "replication13b_arm2_status.txt"), encoding="utf-8").read())),
    C("App B", "memory fraction of the 13B ASQA runs of 2026-12-25 in their status lines: lines that say util=0.42, of 4", 4,
      lambda: sum("util=0.42" in open(os.path.join(ROOT, "outputs", "logs", "longform13b_status_pod%d.txt" % k), encoding="utf-8").read() for k in (0, 2, 3, 4))),
    C("App C", "13B on the plain TriviaQA file: empty passage answers / questions on which sequence score only selects one", (0, 0), lambda: empty_answers(TQF13)),
    C("App I", "13B on the shared TriviaQA questions: plain list minus the _w_gs list, with interval / accuracy with the plain list / with the _w_gs list", (-0.6, -1.2, 0.1, 67.0, 67.5),
      lambda: dci(saved(TQF13_SH), saved(TQW13)) + (acc(TQF13_SH), acc(TQW13)), (T1,) * 5),
    C("App C", "pre-retrieval answer against the released rule in Table C2 (7B): PubHealth / ARC-Challenge; the separate no-retrieval runs: PubHealth / ARC-Challenge", (-1.9, -0.9, -1.8, 0.2),
      lambda: (family(PUB7)["pre"]["diff"], family(ARC7)["pre"]["diff"], -dci(saved(PUB7), saved(NR_PUB))[0], -dci(saved(ARC7), saved(NR_ARC))[0]), (T1,) * 4),
    C("App C", "pre-retrieval answer against the answer of the separate no-retrieval run, accuracy: smallest and largest difference over the ten pairs", (0.1, 2.6),
      lambda: (lambda v: (min(v), max(v)))([abs(100 * float(rule(r, "pre").mean() - saved(NORET_ALL[r]).mean())) for r in TEN]), (T1, T1)),

    "Table D1 and Appendix D: near-ties in the single signals, and the noise column",
    *[C("Table D1", f"{NAME[r]}, {lab}: % within 0.01, exact order, ties earlier / random / later", v, (lambda r=r, k=k: near_tie(r, k)), (T1,) * 5)
      for r, row in TABLED1.items() for (k, lab), v in zip(D1SIG, row)],
    *[C("Table D1", f"{NAME[r]}, {lab}: accuracy under cross-GPU-sized noise, lowest and highest of 200 draws", v,
        (lambda r=r, k=k: noise_range(r)[k]), (T1, T1)) for r, row in TABLED1_NOISE.items() for (k, lab), v in zip(D1SIG, row)],
    C("App D", "passages of the 40-question sample whose text is the same on both GPU types (the pool the noise is drawn from), of 400", 397,
      lambda: len(noise_pool())),
    C("App D", "released score, ties at 0.01: largest distance from the exact-order accuracy / largest spread between earliest and latest", (0.7, 1.3),
      lambda: (max(abs(x - near_tie(r, "released")[1]) for r in OPEN for x in near_tie(r, "released")[2:]),
               max(near_tie(r, "released")[2] - near_tie(r, "released")[4] for r in OPEN)), (T1, T1)),
    C("App D", "closed-set tasks, summed vote, ties at 0.01: largest movement of a single-signal rule, points / the run and signal it belongs to / the same as a number of questions, of 987", (0.3, "PubHealth 7B", "sup", 3),
      lambda: (lambda m: (abs(m[0]), NAME[m[1]], m[2], int(round(abs(m[0]) * len(saved(m[1])) / 100.0))))(
          max(((closed_tie_spread(r, k), r, k) for r in CLOSED for k in ("rel", "sup", "use", "seq")), key=lambda x: abs(x[0]))), (T1, 0, 0, 0)),
    C("App D", "open-domain sets, exact ties only: most questions whose correctness depends on the tie rule, over the six runs and the five signals of the saved table", 4,
      lambda: max(int((tie_vectors(r, signal(r, k), 0.0, False)[0] != tie_vectors(r, signal(r, k), 0.0, False)[2]).sum())
                  for r in OPEN for k in ("rel", "sup", "use", "seq", "released"))),

    "Figure 3, Tables E1, E2 and E3 and Section 7: the retrieval rule",
    *[C("Table E1", f"{NAME[r]}: code/paper at 0.2, code/paper at 0.5, largest probability of each token, lowest code ratio, change [interval]", v,
        (lambda r=r: table_e1(r)), (T1, T1, T1, T1, T2, T2, T3, T1, T1, T1)) for r, v in TABLEE1.items()],
    *[C("Table E2", f"{NAME[r]}: code / paper / agreement at 0.1, 0.2, 0.3, 0.5, 0.7", tuple(x for t in v for x in t),
        (lambda r=r: tuple(x for t in (0.1, 0.2, 0.3, 0.5, 0.7) for x in shares(r, t))), (T1,) * 15) for r, v in TABLEE2.items()],
    C("Figure 3", "runs with a curve in the saved table rule_curve.csv (every run of Table E1), of 10", 10,
      lambda: len({(r["dataset"], r["model"]) for r in table_rows("final", "rule_curve.csv")} & {k for k, v in DSRUN.items() if v in TEN})),
    C("Sec 7.1, App E", "largest probability of either retrieval token on any question of any run, % / runs in which neither exceeds 2.0%, of 10", (3.9, 8),
      lambda: (max(top_prob(r) for r in TEN), sum(top_prob(r) <= 2.0 for r in TEN)), (T1, 0)),
    C("App E", "median probability below 0.06% for [Retrieval] and below 0.01% for [No Retrieval]: runs in which both hold, of 10", 10,
      lambda: sum(100 * float(np.median(ratios(r)["pr"])) < 0.06 and 100 * float(np.median(ratios(r)["pn"])) < 0.01 for r in TEN)),
    C("Sec 7.1", "lowest code ratio on any question of any run / its margin over the threshold 0.2", (0.203, 0.003),
      lambda: (min(float(ratios(r)["code"].min()) for r in TEN), min(float(ratios(r)["code"].min()) for r in TEN) - 0.2), (T3, T3)),
    C("App E", "rank correlation between the two ratios: closest to zero and closest to -1 over the 10 runs", (-0.982, -0.998),
      lambda: (max(rank_corr(r) for r in TEN), min(rank_corr(r) for r in TEN)), (T3, T3)),
    C("App E", "threshold 0.5: most questions per run on which the two rules agree", 8,
      lambda: max(int(((ratios(r)["code"] > 0.5) == (ratios(r)["paper"] > 0.5)).sum()) for r in TEN)),
    C("Sec 7.2", "paper's rule at 0.2: lowest share on PopQA, TriviaQA and PubHealth (eight runs) / share on ARC-Challenge, 7B and 13B", (89.6, 12.2, 17.3),
      lambda: (min(shares(r, 0.2)[1] for r in TEN if r not in (ARC7, ARC13)), shares(ARC7, 0.2)[1], shares(ARC13, 0.2)[1]), (T1, T1, T1)),
    C("Sec 7.2", "the same estimate: intervals that reach beyond one point, of ten / runs whose fallback is a separate no-retrieval run, of ten", (4, 10),
      lambda: (sum(paper_rule_change(r)[1] < -1 or paper_rule_change(r)[2] > 1 for r in TEN), sum(r in NORET_ALL for r in TEN))),
    C("Sec 7.2", "the four runs whose interval reaches beyond one point are PopQA and ARC-Challenge with both checkpoints", True,
      lambda: {r for r in TEN if paper_rule_change(r)[1] < -1 or paper_rule_change(r)[2] > 1} == {POP7, POP13, ARC7, ARC13}),
    C("Sec 7.2", "paper's rule at 0.2: estimated change in accuracy, lowest and highest over the 10 runs / all below one point", (-0.9, 0.0, True),
      lambda: (min(paper_rule_change(r)[0] for r in TEN), max(paper_rule_change(r)[0] for r in TEN), max(abs(paper_rule_change(r)[0]) for r in TEN) < 1.0), (T1, T1, 0)),
    C("Table E3", "saved reading of the original Figure 3c against a recomputation from the saved tick and vertex coordinates: largest difference in frequency / in normalised accuracy / largest unevenness of tick spacing (drawing units)", (0.0, 0.0, 0.0),
      fig3c_from_coordinates, (5e-5, 5e-5, 0.03)),
    *[C("Table E3", f"{ds}, original Figure 3c as read from the vector drawing (saved file): share retrieving at 0, 0.1, 0.5, 0.7", TABLE6[ds]["published"],
        (lambda ds=ds: tuple(100 * x for x in jload("fig3c", "selfrag_fig3c_published.json")["panels"][ds]["frequency"])), (T1,) * 4) for ds in TABLE6],
    *[C("Table E3", f"{ds}, {'code' if k[0] == 'code' else 'paper'}'s rule, {NAME[k[1]]}: share retrieving at 0, 0.1, 0.5, 0.7", v,
        (lambda k=k: fig3c_share(k[1], k[0])), (T1,) * 4) for ds in TABLE6 for k, v in TABLE6[ds].items() if k != "published"],
    C("Sec 7.2, App E", "saved comparison (selfrag_fig3c_compare.json) against this kit: numbers compared / numbers that differ", (188, 0), fig3c_table),
    C("Table E3", "the paper's rule stays above 82% throughout on PubHealth (lowest share, 7B and 13B, four thresholds)", 82.4,
      lambda: min(min(fig3c_share(r, "paper")) for r in (PUB7, PUB13)), T1),
    C("Sec 7.2, App E", "PubHealth: largest gap between the published curve and the code's rule (7B) / the paper's rule (7B), points; PopQA: the same", (6.8, 82.4, 36.3, 42.5),
      lambda: tuple(max(abs(a - b) for a, b in zip(fig3c_share(r, w), TABLE6[ds]["published"])) for ds, r in (("PubHealth", PUB7), ("PopQA", POP7)) for w in ("code", "paper")), (T1,) * 4),
    C("App E", "current stack, 7B, pre-retrieval answers: PopQA / PubHealth answers; of them beginning with a reflection token", (1399, 987, 0, 0),
      lambda: (token_position(A2_POP)["n"], token_position(A2_PUB)["n"], token_position(A2_POP)["begin_any"], token_position(A2_PUB)["begin_any"])),
    C("App E", "PopQA: answers that contain [Retrieval] / always after answer text / [Retrieval] is the first reflection token", (397, 397, 340),
      lambda: (token_position(A2_POP)["contain"], token_position(A2_POP)["contain_after_text"], token_position(A2_POP)["retrieval_is_first_token"])),
    C("App E", "PubHealth: answers whose first reflection token is [Utility:5] / answers that contain [Retrieval]", (986, 1),
      lambda: (token_position(A2_PUB)["utility5_is_first_token"], token_position(A2_PUB)["contain"])),
    C("App E", "pre-retrieval answers with the same text as on the pinned stack once tokens are removed: PopQA / PubHealth", (1366, 986),
      lambda: (pre_same_as_pinned(A2_POP, POP7), pre_same_as_pinned(A2_PUB, PUB7))),
    C("App E", "the script's test without a threshold, with the one-word correction of issue 40 ([Retrieval] anywhere in the pre-retrieval text), current stack: PopQA questions it would retrieve for / share / PubHealth claims", (397, 28.4, 1),
      lambda: (token_position(A2_POP)["hard"], token_position(A2_POP)["hard_share"], token_position(A2_PUB)["hard"]), (0, T1, 0)),
    C("App E", "PopQA accuracy estimated under that test / pre-retrieval answer alone / retrieval throughout", (34.6, 27.8, 55.0),
      lambda: (token_position(A2_POP)["acc_hard"], token_position(A2_POP)["acc_pre"], token_position(A2_POP)["acc_always"]), (T1,) * 3),
    C("App E", "the questions that test would retrieve for are the answers that contain [Retrieval] (the paper prints one count, 397, for both)", True,
      lambda: token_position(A2_POP)["hard"] == token_position(A2_POP)["contain"]),
    C("App E", "pinned stack: pre-retrieval answers whose text contains any reflection token, PopQA / PubHealth", (0, 0),
      lambda: (token_position(POP7)["any_token"], token_position(PUB7)["any_token"])),
    C("App E", "saved table (selfrag_token_position.json) against this kit: numbers compared / numbers that differ", (92, 0), token_position_table),
    C("App E", "normalising over three retrieval tokens: largest change of the paper rule's share at 0.2", 3.1,
      lambda: max(abs(100 * float(((ratios(r)["paper"] > 0.2).mean() - (ratios(r)["paper3"] > 0.2).mean()))) for r in TEN), T1),
    C("App E", "other checkpoint, share retrieving at 0, 0.1, 0.5, 0.7: code's rule on PubHealth / on PopQA", (100.0, 29.6, 11.7, 8.0, 100.0, 73.3, 45.2, 33.1),
      lambda: fig3c_share(A3_PUB, "code") + fig3c_share(A3_POP, "code"), (T1,) * 8),
    C("App E", "other checkpoint: the paper's rule on PubHealth / on PopQA", (100.0, 98.4, 88.3, 82.1, 100.0, 86.9, 54.5, 39.3),
      lambda: fig3c_share(A3_PUB, "paper") + fig3c_share(A3_POP, "paper"), (T1,) * 8),
    C("App E", "original Figure 3c, accuracy relative to threshold 0 as read (saved file): PopQA", (1.00, 0.89, 0.75, 0.44),
      lambda: tuple(jload("fig3c", "selfrag_fig3c_published.json")["panels"]["PopQA"]["normalised_accuracy"]["as_printed"]), (T2,) * 4),
    C("App E", "the same, PubHealth at 0.5 and 0.7 under the two readings of its axis", (0.985, 0.991, 0.980, 0.987),
      lambda: (lambda a: tuple(a["step_0.005"][2:]) + tuple(a["step_0.00667"][2:]))(jload("fig3c", "selfrag_fig3c_published.json")["panels"]["PubHealth"]["normalised_accuracy"]), (T3,) * 4),
    C("App E", "released 7B, PopQA, accuracy relative to threshold 0: code's rule / paper's rule", (1.00, 1.00, 0.59, 0.52, 1.00, 0.99, 0.93, 0.87),
      lambda: fig3c_accuracy(POP7, NR_POP, "code") + fig3c_accuracy(POP7, NR_POP, "paper"), (T2,) * 8),
    C("App E", "released 7B, PubHealth at 0.5 and 0.7: code's rule / paper's rule", (0.980, 0.975, 0.994, 0.979),
      lambda: fig3c_accuracy(PUB7, NR_PUB, "code")[2:] + fig3c_accuracy(PUB7, NR_PUB, "paper")[2:], (T3,) * 4),
    C("App E", "ASQA: [Retrieval] tokens generated, by token id / passage answers", (0, 4740),
      lambda: (lf(BASE)["retrieval_tokens"], lf(BASE)["n_cands"])),

    "Table E4 and Appendix E: long-form differences",
    *[C("Table E4", f"{LFNAME[c]}: final outputs / chosen passages that differ from the released behaviour", (v["output"], v["passage"]),
        (lambda c=c: (lf_count(c, "output"), lf_count(c, "passage")))) for c, v in TABLEE3.items()],
    *[C("Table E4", f"{LFNAME[c]}: {lab}, difference with interval", v[k], (lambda c=c, k=k: lf_d(c, k)), LF3)
      for c, v in TABLEE3.items() for k, lab in LFKEY],
    *[C("Table E4", f"{LFNAME[c]}: citation marks per answer, difference with interval", v["marks"],
        (lambda c=c: tuple(x / 100 for x in dci(lf(c)["marks"], lf(BASE)["marks"]))), (T3, 0.005, 0.005)) for c, v in TABLEE3.items()],
    C("App E", "special tokens kept, answers that retain literal token text", 8, lambda: lf(FIXB)["leftover"]),
    C("App E", "utility loop corrected: mean utility score", 0.991, lambda: float(lf(FIXA)["utility"].mean()), T3),
    C("App E", "the same for the 13B model: published precision 70.3 against posted recall / published recall 71.3 against posted precision, both within 0.1", (True, True),
      lambda: (abs(POSTED_ASQA_13B["rec"] - PUB_ASQA_13B["prec"]) < 0.1, abs(POSTED_ASQA_13B["prec"] - PUB_ASQA_13B["rec"]) < 0.1)),
    C("App E", "our values with tokens kept fall the same way round as the posted output: precision above recall, 7B / 13B", (True, True),
      lambda: (lf_ci(FIXB, "prec")[0] > lf_ci(FIXB, "rec")[0], lf_ci(B13K, "prec")[0] > lf_ci(B13K, "rec")[0])),
    C("App E", "the published citation precision and recall agree to within 0.1, in the opposite order, with the posted recall and precision (7B): both within 0.1 / the posted values as printed", (True, True, 66.97, 67.82),
      lambda: (abs(POSTED_ASQA["rec"] - PUB_ASQA["prec"]) < 0.1, abs(POSTED_ASQA["prec"] - PUB_ASQA["rec"]) < 0.1, POSTED_ASQA["rec"], POSTED_ASQA["prec"]), (0, 0, T2, T2)),
    C("Sec 4.2", "the two citation columns match the posted output to within 0.1 when swapped, both model sizes: all four values within 0.1 swapped / any within 0.1 in the printed order", (True, False),
      lambda: (max(abs(POSTED_ASQA["rec"] - PUB_ASQA["prec"]), abs(POSTED_ASQA["prec"] - PUB_ASQA["rec"]),
                   abs(POSTED_ASQA_13B["rec"] - PUB_ASQA_13B["prec"]), abs(POSTED_ASQA_13B["prec"] - PUB_ASQA_13B["rec"])) < 0.1,
               min(abs(POSTED_ASQA["prec"] - PUB_ASQA["prec"]), abs(POSTED_ASQA["rec"] - PUB_ASQA["rec"]),
                   abs(POSTED_ASQA_13B["prec"] - PUB_ASQA_13B["prec"]), abs(POSTED_ASQA_13B["rec"] - PUB_ASQA_13B["rec"])) < 0.1)),

    "Section 7.3, Table G1 and Appendix G: the released code and the paper",
    C("Sec 7.3", "measured effects on short-form accuracy of the seven behaviours: largest, points (digit keys)", 1.5,
      lambda: max([abs(defect(ARC7, "mapped")[1]), abs(defect(ARC13, "mapped")[1])] + [abs(defect(r, "empty_removed")[1]) for r in (TQW, TQF, TQW13, TQF13)]
                  + [abs(family(r)["w05"]["diff"]) for r in TEN] + [abs(paper_rule_change(r)[0]) for r in TEN]), T1),
    C("App G", "ARC-Challenge keys that are letters already, of 1,172 (the rows the relabelling leaves unaffected)", (1150, 1172),
      lambda: (int((flag(ARC7, "key_is_digit") == 0).sum()), len(flag(ARC7, "key_is_digit")))),
    C("Sec 11", "ASQA citation metrics with tokens kept come back to within about one point: largest distance from the published value over 7B and 13B, precision and recall", 1.01,
      lambda: max(abs(lf_ci(c, k)[0] - pub[k]) for c, pub in ((FIXB, PUB_ASQA), (B13K, PUB_ASQA_13B)) for k in ("prec", "rec")), T2),
    C("Sec 7.2", "the paper's own rule at 0.2 retrieves for most questions on three of four tasks: runs above 50% among the eight of PopQA, TriviaQA and PubHealth / among the two of ARC-Challenge", (8, 0),
      lambda: (sum(shares(r, 0.2)[1] > 50 for r in TEN if r not in (ARC7, ARC13)), sum(shares(r, 0.2)[1] > 50 for r in (ARC7, ARC13)))),
    C("Table G1", "ASQA citation recall: as released / with the tokens kept", (50.24, 66.88), lambda: (lf_ci(BASE, "rec")[0], lf_ci(FIXB, "rec")[0]), (T2, T2)),
    C("Table G1", "utility loop corrected: questions on which the chosen passage changes, of 948", 25, lambda: lf_count(FIXA, "passage")),
    C("Table G1", "short-form retrieval rule at 0.2 retrieves for 100% of questions in each of the 10 runs", (100.0,) * 10,
      lambda: tuple(shares(r, 0.2)[0] for r in TEN), (T1,) * 10),
    C("Table G1", "utility weight 0.5 in place of 1.0: largest change in any of the 10 runs", 0.2, lambda: max(abs(family(r)["w05"]["diff"]) for r in TEN), T1),
    C("Table G1", "empty references removed: smallest and largest fall / digit keys mapped: rise (7B)", (1.0, 1.3, 1.5),
      lambda: (min(-defect(r, "empty_removed")[1] for r in (TQW, TQF, TQW13, TQF13)), max(-defect(r, "empty_removed")[1] for r in (TQW, TQF, TQW13, TQF13)), defect(ARC7, "mapped")[1]), (T1,) * 3),
    C("Table G1", "ASQA citation recall, 13B: as released / with the tokens kept", (58.56, 70.43), lambda: (lf_ci(B13, "rec")[0], lf_ci(B13K, "rec")[0]), (T2, T2)),
    C("App G", "long-form score = relevance + support + 0.5 x utility: largest difference over the 4,740 passage answers", 0.0,
      lambda: lf(BASE)["score_gap"], 1e-12),
    C("App G", "printed retrieval frequency = questions retrieved for / 8, the number of keys of the results dictionary: holds in the console logs of the 13B PopQA, PubHealth and ARC-Challenge runs (printed 174.875, 123.375, 146.5)",
      (True, True, True), lambda: tuple(printed_frequency(log) == int(ratios(r)["did"].sum()) / 8 == v for log, r, v in
                                         (("popqa_13b.log", POP13, 174.875), ("pubhealth_13b.log", PUB13, 123.375), ("arc_c_13b.log", ARC13, 146.5)))),

    "13B on PubHealth: hardware and library controls, and a no-retrieval run (Sections 3.4, 4.1, 6, 8, 9; Appendix I)",
    C("Sec 4.1", "13B PubHealth, pinned stack on another H100 / an A100 / an L40S: final answers that differ from the original run, of 987", (0, 0, 0),
      lambda: tuple(n_differ(r, PUB13) for r in (C13_H, C13_A, C13_L))),
    C("Sec 4.1, App I", "13B PubHealth on current libraries: accuracy / final answers that differ from the original run once reflection-token text is removed", (76.0, 8),
      lambda: (acc(A2_PUB13), n_differ(A2_PUB13, PUB13)), (T1, 0)),
    C("Sec 4.1", "the published 74.5 lies inside the sampling interval of our 13B PubHealth value: the original run and the four control runs with retrieval", (True,) * 5,
      lambda: tuple(bool(ci(saved(r))[1] < 74.5 < ci(saved(r))[2]) for r in (PUB13, C13_H, C13_A, C13_L, A2_PUB13))),
    C("Sec 4.1", "13B PubHealth controls: correct answers of 987, three pinned runs / current stack; claims above the published value implied count, pinned", (754, 754, 754, 750, 19),
      lambda: tuple(int(saved(r).sum()) for r in (C13_H, C13_A, C13_L, A2_PUB13)) + (int(saved(C13_H).sum()) - published_counts(PUB13)[0],)),
    C("App C", "13B on PubHealth, retrieval against the separate no-retrieval run: difference / interval includes zero", (1.5, True),
      lambda: (lambda d: (d[0], bool(d[1] < 0 < d[2])))(dci(saved(PUB13), saved(NR_PUB13))), (T1, 0)),
    C("Table I1", "current libraries, 13B on PubHealth: accuracy on the current stack / above the published 74.5", (76.0, True), lambda: (acc(A2_PUB13), acc(A2_PUB13) > 74.5), (T1, 0)),
    C("App I", "13B PubHealth, pinned stack on another H100: passage answers and scores bit-identical to the original run, of 4,935 / identical retrieval records, of 987", (4935, 987),
      lambda: (n_same(C13_H, PUB13, "passages"), decisions_equal(C13_H, PUB13))),
    C("App I", "13B PubHealth, pinned stack on the A100 / the L40S: passage answers that differ from the original run, of 4,935 / passage scores exactly equal", (5, 6, 0, 0),
      lambda: (4935 - n_same(C13_A, PUB13, "passage answers"), 4935 - n_same(C13_L, PUB13, "passage answers"),
               sum(p["score"] == q["score"] for a, b in zip(load(C13_A)["all_results"], load(PUB13)["all_results"]) for p, q in zip(passages(a), passages(b))),
               sum(p["score"] == q["score"] for a, b in zip(load(C13_L)["all_results"], load(PUB13)["all_results"]) for p, q in zip(passages(a), passages(b))))),
    *[C("App I", f"13B PubHealth, pinned stack, {g}: accuracy with interval", (76.4, 73.7, 78.9), (lambda r=r: ci(saved(r))), CI3)
      for g, r in (("another H100", C13_H), ("A100", C13_A), ("L40S", C13_L))],
    C("App I", "13B PubHealth, current stack: accuracy with interval", (76.0, 73.3, 78.6), lambda: ci(saved(A2_PUB13)), CI3),
    C("App I", "13B PubHealth, current stack minus the pinned run, with interval / correct only on the current stack, only on the pinned stack", (-0.4, -1.0, 0.1, 2, 6),
      lambda: dci(saved(A2_PUB13), saved(PUB13)) + flips(A2_PUB13, PUB13), (T1, T1, T1, 0, 0)),
    C("App I", "13B PubHealth: claims the code's rule retrieved for, three pinned controls and the current stack, of 987", (987,) * 4,
      lambda: tuple(int(ratios(r)["did"].sum()) for r in (C13_H, C13_A, C13_L, A2_PUB13))),
    C("App I", "13B PubHealth, no-retrieval run on the pinned stack: accuracy with interval", (74.9, 72.2, 77.5), lambda: ci(saved(NR_PUB13)), CI3),
    C("App I", "13B PubHealth, retrieval effect with interval", (1.5, -0.5, 3.6), lambda: dci(saved(PUB13), saved(NR_PUB13)), CI3),
    C("App I", "13B PubHealth: cache blocks reported by the engine in the logs of the original run, the three pinned controls and the no-retrieval run", (295,) * 5,
      lambda: tuple(int(re.search(r"# GPU blocks: (\d+)", open(os.path.join(ROOT, "outputs", "logs", f), encoding="utf-8").read()).group(1))
                    for f in ("pubhealth_13b.log", "replication13b_control_pinned_h100_pubhealth_13b_pinned.log", "replication13b_control_pinned_a100_pubhealth_13b_pinned.log",
                              "replication13b_control_pinned_l40s_pubhealth_13b_pinned.log", "replication13b_noret_pubhealth_13b_noret.log"))),

    "Table I1, Section 9 and Appendix I: beyond the released setup",
    C("Table I1", "other passage list, published numbers: PopQA with the plain list / with the _w_gs list", (52.7, 55.0), lambda: (acc(A1_POP), acc(POP7)), (T1, T1)),
    C("Table I1", "other passage list, published numbers: TriviaQA on the shared questions, plain list / _w_gs list", (64.8, 66.2), lambda: (acc(TQF_SH), acc(TQW)), (T1, T1)),
    C("Table I1", "other passage list, selection over the first passage: TriviaQA / PopQA / exact test p for PopQA", (4.0, 1.8, 0.057),
      lambda: (gain(TQF_SH)[0], gain(A1_POP)[0], family(A1_POP)["first"]["p"]), (T1, T1, T3)),
    C("Table I1", "other passage list, relevance alone against the released score: PopQA / TriviaQA", (-1.1, 0.9),
      lambda: (family(A1_POP)["rel"]["diff"], family(TQF_SH)["rel"]["diff"]), (T1, T1)),
    C("Table I1", "other passage list, utility changes nothing detectable (neither utility row survives Holm): PopQA / TriviaQA", (True, True),
      lambda: (utility_inert(A1_POP), utility_inert(TQF_SH))),
    C("Table I1", "other passage list, the code's rule at 0.2 retrieves for every question: PopQA of 1,399 / TriviaQA of 7,313", (1399, 7313),
      lambda: (int(ratios(A1_POP)["did"].sum()), int(ratios(TQF_SH)["did"].sum()))),
    C("Table I1", "other passage list, the decision does not depend on the passages: largest difference of a retrieval log-probability between the two TriviaQA runs", 0.0,
      lambda: max(float(np.abs(np.log(ratios(TQF_SH)[k]) - np.log(ratios(TQW)[k])).max()) for k in ("pr", "pn")), 1e-12),
    C("Table I1", "current libraries, published numbers: PopQA / PubHealth on the current stack", (55.0, 72.2), lambda: (acc(A2_POP), acc(A2_PUB)), (T1, T1)),
    C("Table I1", "current libraries, selection over the first passage, PopQA", 3.9, lambda: gain(A2_POP)[0], T1),
    C("Table I1", "current libraries, closed-set task: no rule that uses the scores, nor the first or a random passage, survives Holm on PubHealth", True,
      lambda: not any(family(A2_PUB)[k]["holm"] < 0.05 for k in SCORE_RULES + ("first", "random", "plurality"))),
    C("Table I1", "current libraries, relevance alone against the released score, PopQA", 0.1, lambda: family(A2_POP)["rel"]["diff"], T1),
    C("Table I1", "current libraries, utility changes nothing detectable: PopQA / PubHealth", (True, True), lambda: (utility_inert(A2_POP), utility_inert(A2_PUB))),
    C("Table I1", "current libraries, the code's rule at 0.2 retrieves for every question: PopQA of 1,399 / PubHealth of 987", (1399, 987),
      lambda: (int(ratios(A2_POP)["did"].sum()), int(ratios(A2_PUB)["did"].sum()))),
    C("Table I1", "current libraries, ASQA citation recall as released", 67.46, lambda: lf_ci(NEW, "rec")[0], T2),
    C("Table I1", "other checkpoint, the other checkpoint with the README command: PopQA / PubHealth", (41.4, 65.0), lambda: (acc(A3_POP), acc(A3_PUB)), (T1, T1)),
    C("Table I1", "other checkpoint, selection over the first passage on PopQA where it retrieved", 4.2, lambda: gain(A3_POP_RET)[0], T1),
    C("Table I1", "other checkpoint, closed-set task (PubHealth, retrieval forced): first passage below the released rule / its Holm-adjusted p / no rule survives Holm", (1.1, 0.68, True),
      lambda: (gain(A3_PUBF)[0], family(A3_PUBF)["first"]["holm"], not any(family(A3_PUBF)[k]["holm"] < 0.05 for k in SCORE_RULES + ("first", "random", "plurality"))), (T1, T2, 0)),
    C("Table I1", "other checkpoint, relevance alone against the released score on PopQA (retrieval forced)", -2.8, lambda: family(A3_POPF)["rel"]["diff"], T1),
    C("Table I1", "other checkpoint, utility changes nothing detectable: PopQA where it retrieved / PopQA forced / PubHealth forced", (True, True, True),
      lambda: (utility_inert(A3_POP_RET), utility_inert(A3_POPF), utility_inert(A3_PUBF))),
    C("Table I1", "other checkpoint, share of questions the code's rule retrieves for at 0.2: PopQA / PubHealth, %", (63.2, 20.3),
      lambda: (100 * float(ratios(A3_POP)["did"].mean()), 100 * float(ratios(A3_PUB)["did"].mean())), (T1, T1)),
    C("App I", "released rule returns the saved correctness on every question of the runs of Appendix I (other checkpoint, README command: where it retrieved): differences", 0,
      lambda: sum(int((rule(r, "released") != saved(r)).sum()) for r in (H_POP, H_PUB, A1_POP, TQF_SH, A2_POP, A2_PUB, A2_SPACE, A3_POP_RET, A3_POPF, A3_PUBF))),
    C("App I", "PopQA with the retriever's own top ten: accuracy / below the _w_gs list, with interval", (52.7, 2.4, 0.7, 4.0),
      lambda: (acc(A1_POP),) + (lambda d: (-d[0], -d[2], -d[1]))(dci(saved(A1_POP), saved(POP7))), (T1, T1, T1, T1)),
    C("App I", "shared TriviaQA questions: plain list below the _w_gs list", 1.3, lambda: -dci(saved(TQF_SH), saved(TQW))[0], T1),
    C("App I", "PopQA, where the _w_gs run selected a passage without a retriever identifier: questions / _w_gs accuracy / plain accuracy; elsewhere", (543, 42.5, 36.6, 63.0, 62.9),
      lambda: (lambda m: (int(m.sum()), 100 * saved(POP7)[m].mean(), 100 * saved(A1_POP)[m].mean(), 100 * saved(POP7)[~m].mean(), 100 * saved(A1_POP)[~m].mean()))(picked_without_id(POP7)),
      (0, T1, T1, T1, T1)),
    C("App I", "TriviaQA, the same split: questions / _w_gs accuracy / plain accuracy; elsewhere", (2712, 61.7, 58.9, 68.8, 68.3),
      lambda: (lambda m: (int(m.sum()), 100 * saved(TQW)[m].mean(), 100 * saved(TQF_SH)[m].mean(), 100 * saved(TQW)[~m].mean(), 100 * saved(TQF_SH)[~m].mean()))(picked_without_id(TQW)),
      (0, T1, T1, T1, T1)),
    C("App I", "current stack: PopQA / PubHealth / PopQA answers that differ from the pinned stack's once reflection-token text is removed", (55.0, 72.2, 120),
      lambda: (acc(A2_POP), acc(A2_PUB), n_differ(A2_POP, POP7)), (T1, T1, 0)),
    C("Sec 3.2, Table I1", "library versions in the released package lists: pinned stack vLLM / transformers; current stack vLLM / transformers", ("0.2.6", "4.36.2", "0.35.0", "5.25.1"),
      lambda: (frozen("pip_freeze_rented_gpu.txt", "vllm"), frozen("pip_freeze_rented_gpu.txt", "transformers"),
               frozen("pip_freeze_current_stack.txt", "vllm"), frozen("pip_freeze_current_stack.txt", "transformers"))),
    C("App K", "files the reproducibility statement names that are in this repository: the two current-stack diffs, the current-stack package list, the tokenizer records, the list of further code behaviours, the affected question identifiers, the code that rebuilds corrected references", (7, 7),
      lambda: (release_files(("patches/current_stack_short_form.diff", "patches/current_stack_long_form.diff", "env/pip_freeze_current_stack.txt",
                              "outputs/tables/tokenizer/tokenizer_comparison.json", "docs/code_behaviours.md", "fixes/affected_question_ids.json",
                              "fixes/make_corrected_references.py")), 7)),
    C("App I", "special tokens the tokenizer lists for the released 7B checkpoint: current stack / pinned stack (saved tokenizer records)", (4, 19),
      lambda: (len(tokenizer_records()["current"]["all_special_tokens"]), len(tokenizer_records()["pinned"]["all_special_tokens"]))),
    C("App I", "the same records: the 15 tokens the pinned stack lists beyond the current stack's 4 are the checkpoint's added tokens / their ids are the same on both stacks, as the saved flag says / library versions", (15, True, True, "4.36.2", "5.25.1"),
      lambda: (lambda r: (len(set(r["pinned"]["all_special_tokens"]) - set(r["current"]["all_special_tokens"])),
                          set(r["pinned"]["all_special_tokens"]) - set(r["current"]["all_special_tokens"]) == set(r["pinned"]["reflection_ids"]),
                          r["pinned"]["reflection_ids"] == r["current"]["reflection_ids"] and r["reflection_token_ids_equal"] is True,
                          r["pinned"]["transformers"], r["current"]["transformers"]))(tokenizer_records())),
    C("App I", "tokenizer records: passage prompts examined / with different token ids on the two stacks; prompts without a passage / with different ids", (2000, 2000, 200, 0),
      lambda: (lambda r: (r["passage_prompts"]["n"], r["passage_prompts"]["different_ids"], r["pre_retrieval_prompts"]["n"],
                          r["pre_retrieval_prompts"]["n"] - r["pre_retrieval_prompts"]["same_ids"]))(tokenizer_records())),
    C("App I", "other checkpoint, first PopQA question: probability of [No Retrieval] / [Retrieval] at the position read", (0.67, 0.32),
      lambda: (float(ratios(A3_POP)["pn"][0]), float(ratios(A3_POP)["pr"][0])), (T2, T2)),
    C("App I", "other checkpoint, PopQA: questions retrieved for, of 1,399 / accuracy as run / with retrieval forced / what the reversed rule costs", (884, 41.4, 52.7, 11.3),
      lambda: (int(ratios(A3_POP)["did"].sum()), acc(A3_POP), acc(A3_POPF), dci(saved(A3_POPF), saved(A3_POP))[0]), (0, T1, T1, T1)),
    C("App I", "the two runs printed as 52.7 (plain list, 7B; other checkpoint, retrieval forced): correct answers of 1,399", (737, 737),
      lambda: (int(saved(A1_POP).sum()), int(saved(A3_POPF).sum()))),

    "Appendix A and Appendix I: passage lists, replication details",
    C("App A", "rows whose passages 6 to 10 include one without a retriever identifier: PopQA of 1,399 / TriviaQA of 7,313", (1386, 6543),
      lambda: (no_id_rows(POP7), no_id_rows(TQW))),
    C("App A", "PopQA 7B, accuracy by passage position, first five", (50.9, 34.0, 28.9, 28.2, 26.5), lambda: by_position(POP7, 0, 5), (T1,) * 5),
    C("App A", "PopQA 7B, accuracy by passage position, next five", (44.7, 33.5, 31.5, 30.9, 28.2), lambda: by_position(POP7, 5, 10), (T1,) * 5),
    C("App I", "first five passages of the _w_gs run equal the plain run's (retriever identifiers): PopQA questions / shared TriviaQA questions", (1399, 7313),
      lambda: (sum(x == y and None not in x for x, y in zip(ids_of(POP7, 0, 5), ids_of(A1_POP, 0, 5))),
               sum(x == y and None not in x for x, y in zip(ids_of(TQW, 0, 5), ids_of(TQF_SH, 0, 5))))),
    C("App I", "the same ten passages in both files: PopQA questions / TriviaQA questions / of those, with the same answer in both runs", (0, 770, 770),
      lambda: (int(same_ten(POP7, A1_POP).sum()), int(same_ten(TQW, TQF_SH).sum()),
               sum(x == y for x, y, m in zip(load(TQW)["preds"], load(TQF_SH)["preds"], same_ten(TQW, TQF_SH)) if m))),
    C("App I", "PopQA, plain list: dropping support costs, with interval / with the _w_gs list", (1.4, 0.4, 2.5, 0.2),
      lambda: gain(A1_POP, "drop_sup") + (gain(POP7, "drop_sup")[0],), (T1,) * 4),
    C("App I", "first 40 PopQA questions, the two log-probability requests: same final answer / identical retrieval log-probabilities", (40, 40),
      lambda: (40 - n_differ(A2_S40, A2_S40IDS), sum(x["logp"] == y["logp"] for x, y in zip(load(A2_S40)["decisions"], load(A2_S40IDS)["decisions"])))),
    C("App I", "PopQA answers that differ from the pinned stack's (reflection-token text removed): as run / with one space after the passage marker", (120, 15),
      lambda: (n_differ(A2_POP, POP7), n_differ(A2_SPACE, POP7))),
    C("App I", "as strings all PopQA answers differ, of 1,399 / answers with the same text without tokens whose score differs", (1399, 0),
      lambda: (sum(x != y for x, y in zip(load(A2_POP)["preds"], load(POP7)["preds"])),
               sum(plain(x) == plain(y) and a != b for x, y, a, b in zip(load(A2_POP)["preds"], load(POP7)["preds"], saved(A2_POP), saved(POP7))))),
    C("App I", "the 120 differences in accuracy: questions lost / gained", (10, 10), lambda: flips(POP7, A2_POP)),
    C("App I", "current against pinned stack: PubHealth answers that differ / ASQA answers that differ from the pinned run with tokens kept, of 948", (11, 173),
      lambda: (n_differ(A2_PUB, PUB7), lf_count(NEW, "output", FIXB))),
    C("App I", "ASQA, current stack against the pinned run with tokens kept: metrics whose paired interval excludes zero, of 4", 0,
      lambda: sum(not (lf_d(NEW, k, FIXB)[1] < 0 < lf_d(NEW, k, FIXB)[2]) for k, _ in LFKEY)),
    C("App I", "other checkpoint, retrieval forced, PopQA: relevance alone below the released score, with interval", (2.8, 1.1, 4.5),
      lambda: gain(A3_POPF, "rel"), CI3),
    C("App I", "the same run: dropping utility / its interval includes zero / utility alone", (0.6, True, -15.2),
      lambda: (family(A3_POPF)["drop_use"]["diff"], bool(family(A3_POPF)["drop_use"]["lo"] < 0 < family(A3_POPF)["drop_use"]["hi"]),
               family(A3_POPF)["use"]["diff"]), (T1, 0, T1)),
    C("App I", "other checkpoint with the README command: PopQA / PubHealth", (41.4, 65.0), lambda: (acc(A3_POP), acc(A3_PUB)), (T1, T1)),
    C("App I", "other checkpoint, PubHealth: claims retrieved for, of 987 / accuracy with retrieval forced", (200, 65.0),
      lambda: (int(ratios(A3_PUB)["did"].sum()), acc(A3_PUBF)), (0, T1)),
    C("App I", "RAGLAB checkpoint: the rank correlation of the two decision ratios is below -0.999, PopQA / PubHealth; the two values", (True, True, -1.0, -0.999),
      lambda: (rank_corr(A3_POP) < -0.999, rank_corr(A3_PUB) < -0.999, rank_corr(A3_POP), rank_corr(A3_PUB)), (0, 0, T3, T3)),
    C("earlier", "other checkpoint: Pearson correlation of the two decision ratios, PopQA / PubHealth (the paper now gives the rank correlation, as for the released checkpoints)", (-0.996, -0.992),
      lambda: (pearson(A3_POP), pearson(A3_PUB)), (T3, T3)),
    C("App I", "other checkpoint, retrieval forced, PopQA: released rule above the first passage, with interval / support alone", (2.6, 0.6, 4.7, -4.0),
      lambda: gain(A3_POPF) + (family(A3_POPF)["sup"]["diff"],), (T1,) * 4),
    C("App I", "other checkpoint on the current stack: pre-retrieval answers whose text contains a reflection token, PopQA / PubHealth", (0, 0),
      lambda: (token_position(A3_POP)["any_token"], token_position(A3_PUB)["any_token"])),

    "Appendix H: other projects (saved outputs of analysis/third_party_checks.py; the other projects' files are not in this repository)",
    C("App H", "files with the same content as a member of the mirror: RAGLAB/data / jesse-tong/selfrag-eval-data / awinml/crag_self_rag_datasets", (6, 8, 8),
      lambda: tuple(len(third_party()["mirror_copies"][r]["same_content"]) for r in ("RAGLAB/data", "jesse-tong/selfrag-eval-data", "awinml/crag_self_rag_datasets"))),
    C("App H", "the same from the saved listings alone, large files only (LFS SHA-256 against data/EVAL_FILES.sha256)", (5, 7, 7),
      lambda: tuple(listing_lfs_matches(r) for r in ("RAGLAB/data", "jesse-tong/selfrag-eval-data", "awinml/crag_self_rag_datasets"))),
    C("App H", "years the three repositories were created", ("2024-08", "2025-03", "2025-07"),
      lambda: tuple(third_party()["mirror_copies"][r]["created"][:7] for r in ("RAGLAB/data", "jesse-tong/selfrag-eval-data", "awinml/crag_self_rag_datasets"))),
    C("App H", "RAGLAB's first-500 files, TriviaQA / ARC-Challenge: rows equal to the mirror's first 500 rows / byte-identical", (500, 500, False, False),
      lambda: (lambda f: (f["triviaqa_test_w_gs.jsonl"]["rows_equal_as_parsed_objects"], f["arc_challenge_processed.jsonl"]["rows_equal_as_parsed_objects"],
                          f["triviaqa_test_w_gs.jsonl"]["byte_identical_to_first_500_rows"], f["arc_challenge_processed.jsonl"]["byte_identical_to_first_500_rows"]))(third_party()["raglab_first_500"])),
    C("App H", "the same files: TriviaQA rows with an empty reference / ARC-Challenge rows with a digit key", (18, 9),
      lambda: (third_party()["raglab_first_500"]["triviaqa_test_w_gs.jsonl"]["rows_with_empty_reference"], third_party()["raglab_first_500"]["arc_challenge_processed.jsonl"]["rows_with_digit_key"])),
    C("App H", "first 500 rows of our runs (released flags): TriviaQA (7,313-row file) rows with an empty reference / ARC-Challenge rows with a digit key", (18, 9),
      lambda: (int(flag(TQW, "gold_has_empty")[:500].sum()), int(flag(ARC7, "key_is_digit")[:500].sum()))),
    C("App H", "RAGLAB's released runs whose accuracy, exact match and F1 are all reproduced / runs", (96, 96),
      lambda: (third_party()["raglab_rescoring"]["runs_reproduced"], third_party()["raglab_rescoring"]["runs"])),
    C("App H", "TriviaQA, empty references removed: accuracy falls by (smallest, largest) / runs / pairs of runs / pairs whose order changes", (0.4, 2.8, 24, 276, 3),
      lambda: (lambda t: (t["accuracy_drop_min"], t["accuracy_drop_max"], t["runs"], t["pairs"], t["pairs_whose_order_changes"]))(third_party()["raglab_rescoring"]["triviaqa"]), (T1, T1, 0, 0, 0)),
    C("App H", "ARC-Challenge, digit keys mapped: accuracy rises by (smallest, largest)", (0.6, 1.8),
      lambda: (lambda t: (t["accuracy_rise_min"], t["accuracy_rise_max"]))(third_party()["raglab_rescoring"]["arc_challenge"]), (T1, T1)),
    C("App H", "the local copy of RAGLAB's results that was rescored: files / identical to the files of the saved listing", (384, 384),
      lambda: (third_party()["raglab_rescoring"]["local_files"], third_party()["raglab_rescoring"]["local_files_identical_to_listing"])),

    "Verdicts at other tolerances (Section 3.4, Appendix J)",
    *[C("Table J1", f"{NAME[r]}: ours minus published from the unrounded accuracy / within 0.25 / 0.5 / 1.0", v, (lambda r=r: tolerance_row(r)), (T2, 0, 0, 0))
      for r, v in TABLEJ1.items()],
    C("Table J1", "PubHealth 7B from the count of correct claims the printed value implies (715): gap / within 0.25 / 0.5 / 1.0", (-0.51, False, False, True),
      lambda: tolerance_row(PUB7, implied=True), (T2, 0, 0, 0)),
    C("App J", "of the eight published numbers, within 0.25 / 0.5 / 1.0 points: TriviaQA on the 7,313-row file; on the 11,313-row file", (5, 6, 6, 4, 5, 6),
      lambda: tuple(reproduced_count(e, t) for e in (EIGHT, EIGHT_F) for t in (0.25, 0.5, 1.0))),
    C("App J", "the same at 0.5 with PubHealth 7B measured from the implied count: TriviaQA on the 7,313-row file / on the 11,313-row file", (5, 4),
      lambda: (reproduced_count(EIGHT, 0.5, (PUB7,)), reproduced_count(EIGHT_F, 0.5, (PUB7,)))),
    C("Sec 3.4, Sec 4.1", "runs of the ten whose verdict is the same at 0.25, 0.5 and 1.0 / reproduced at each (PopQA and ARC-Challenge, both sizes; 7B TriviaQA on the 7,313-row file) / at none (13B PubHealth; 13B TriviaQA, both files)", (8, 5, 3),
      lambda: (lambda rows: (sum(len(set(v[1:])) == 1 for v in rows.values()), sum(all(v[1:]) for v in rows.values()), sum(not any(v[1:]) for v in rows.values())))(
          {r: tolerance_row(r) for r in TEN})),
    C("Sec 4.1, App J", "the runs reproduced at each tolerance and at none are the ones the text names / the two whose verdict depends on it are 7B PubHealth and 7B TriviaQA on the 11,313-row file", (True, True, True),
      lambda: ({r for r in TEN if all(tolerance_row(r)[1:])} == {POP7, POP13, ARC7, ARC13, TQW}, {r for r in TEN if not any(tolerance_row(r)[1:])} == {PUB13, TQW13, TQF13},
               {r for r in TEN if len(set(tolerance_row(r)[1:])) > 1} == {PUB7, TQF})),
    C("Sec 4.1, App I", "a change of passage list moves accuracy by more than the tolerance: shared TriviaQA questions / PopQA, points (7B)", (1.3, 2.4),
      lambda: (-dci(saved(TQF_SH), saved(TQW))[0], -dci(saved(A1_POP), saved(POP7))[0]), (T1, T1)),
    *[C("Tables J2, J3", f"{LFNAME[c]}: str_em, ROUGE-L, precision and recall as labelled, precision and recall in the posted order; each: ours minus published / within 0.5 / 1.0 / 2.0", v,
        (lambda c=c: asqa_row(c)), (T2, 0, 0, 0) * 6) for c, v in TABLEJ2.items()],
    C("App J", "str_em within every tolerance in all four configurations / citation recall as released outside every tolerance under either reading of the columns (7B, 13B)", (True, True),
      lambda: (all(all(asqa_row(c)[1:4]) for c in TABLEJ2), all(not any(asqa_row(c)[13:16]) and not any(asqa_row(c)[21:24]) for c in (BASE, B13)))),
    C("App J", "ROUGE-L, 13B, within 0.5 / 1.0 / 2.0: as released; with tokens kept", (False, False, True, False, False, True),
      lambda: asqa_row(B13)[5:8] + asqa_row(B13K)[5:8]),
    C("App J", "tokens kept, columns as labelled: citation metrics within 0.5 / 1.0 / 2.0, of four (7B and 13B, precision and recall); in the posted order within 0.5", (0, 3, 4, 4),
      lambda: (lambda d, sw: (sum(abs(x) <= 0.5 for x in d), sum(abs(x) <= 1.0 for x in d), sum(abs(x) <= 2.0 for x in d), sum(abs(x) <= 0.5 for x in sw)))(
          [asqa_gap(c, k) for c in (FIXB, B13K) for k in ("prec", "rec")], [asqa_gap(c, k, True) for c in (FIXB, B13K) for k in ("prec", "rec")])),
    C("Sec 4.2", "tokens kept, columns as printed: smallest and largest distance of our four citation numbers from the published ones / in the posted order: largest (the paper: less than 0.15) / it is below 0.15", (0.9, 1.0, 0.13, True),
      lambda: (lambda d, sw: (min(d), max(d), max(sw), max(sw) < 0.15))([abs(asqa_gap(c, k)) for c in (FIXB, B13K) for k in ("prec", "rec")],
                                                        [abs(asqa_gap(c, k, True)) for c in (FIXB, B13K) for k in ("prec", "rec")]), (T1, T1, T2, 0)),
    C("Table 1", "ASQA citation metrics with tokens kept, the two published columns read in the order of the posted output: all four within 0.15 / the largest of the four", (True, 0.13),
      lambda: (lambda d: (max(d) < 0.15, max(d)))([abs(asqa_gap(c, k, True)) for c in (FIXB, B13K) for k in ("prec", "rec")]), (0, T2)),

    "Single runs and repeat runs (Section 3.3, Appendix I)",
    C("App I", "current stack, the same command twice on the same machine, PopQA: final answers that differ, of 1,399 / passage answers that differ, of 13,990 / questions whose correctness changes", (4, 1399, 47, 13990, 0),
      lambda: (lambda d: (d[0], len(saved(A2_POP)), d[1], d[3], d[4]))(run_diff(A2_POP_R2, A2_POP))),
    C("App I", "the same, PubHealth: final answers that differ, of 987 / passage answers that differ, of 4,935 / questions whose correctness changes", (0, 987, 1, 4935, 0),
      lambda: (lambda d: (d[0], len(saved(A2_PUB)), d[1], d[3], d[4]))(run_diff(A2_PUB_R2, A2_PUB))),
    C("App I", "the same two pairs of runs: passage scores that are not exactly equal, PopQA / PubHealth", (6179, 2034),
      lambda: (run_diff(A2_POP_R2, A2_POP)[2], run_diff(A2_PUB_R2, A2_PUB)[2])),
    C("App I", "current against pinned stack, reflection-token text removed: PopQA / PubHealth answers that differ; between the two current-stack runs, counted the same way", (120, 11, 4, 0),
      lambda: (n_differ(A2_POP, POP7), n_differ(A2_PUB, PUB7), n_differ(A2_POP_R2, A2_POP), n_differ(A2_PUB_R2, A2_PUB))),
    C("App I", "PopQA answers of the current stack that differ from the pinned run on the H100 (the 120 are against the pinned run on the PC)", 118, lambda: n_differ(A2_POP, H_POP)),
    C("App I", "the repeat runs: the code's rule retrieved for every question / the released rule returns the saved correctness on every question", (1399, 987, 0),
      lambda: (int(ratios(A2_POP_R2)["did"].sum()), int(ratios(A2_PUB_R2)["did"].sum()),
               sum(int((rule(r, "released") != saved(r)).sum()) for r in (A2_POP_R2, A2_PUB_R2)))),

    "Sections 4 and 6, Table I1: further values",
    C("Sec 4.2", "Open-RAG's Self-RAG 13B row on ASQA (str_em 31.6, ROUGE-L 35.9; typed in) within 0.1 of ours as released / our two values", (True, True, 31.65, 35.94),
      lambda: (abs(lf_ci(B13, "str_em")[0] - 31.6) <= 0.1, abs(lf_ci(B13, "rouge")[0] - 35.9) <= 0.1, lf_ci(B13, "str_em")[0], lf_ci(B13, "rouge")[0]), (0, 0, T2, T2)),
    C("App E", "13B citation precision a user reported in issue 4 (68.67088607594937, typed in) equals ours as released in every digit / ours and the user's recall at two decimals", (True, 58.56, 58.35),
      lambda: (abs(float(np.mean(lf(B13)["prec"])) - 68.67088607594937) < 1e-12, lf_ci(B13, "rec")[0], 58.35016073940123), (0, T2, T2)),
    C("Sec 6", "relevance alone against the released score, six open-domain columns: not detectably different (does not survive Holm) / significantly below / significantly above", (3, 1, 2),
      lambda: (sum(family(r)["rel"]["holm"] >= 0.05 for r in OPEN), sum(family(r)["rel"]["holm"] < 0.05 and family(r)["rel"]["diff"] < 0 for r in OPEN),
               sum(family(r)["rel"]["holm"] < 0.05 and family(r)["rel"]["diff"] > 0 for r in OPEN))),
    C("Table I1", "main setup, relevance alone not significantly below the released score: columns, of six / dropping utility changes nothing detectable: runs, of ten", (5, 9),
      lambda: (sum(not (family(r)["rel"]["holm"] < 0.05 and family(r)["rel"]["diff"] < 0) for r in OPEN), sum(family(r)["drop_use"]["holm"] >= 0.05 for r in TEN))),
    C("Sec 4.1", "13B TriviaQA: the 11,313-row file is the closer of the two to the published number", True, lambda: abs(gap(TQF13)) < abs(gap(TQW13))),

    "The public files of official issue 4 (Section 4.2, Appendix E; saved output of analysis/selfrag_issue4_diff.py, the files are not in this repository)",
    C("Sec 4.2", "'author' side of the linked comparison minus the evaluation output posted on 2023-11-08: length / str_em / str_hit", (0.0, 0.0, 0.0),
      lambda: tuple(issue4()["author_side"][k] - I4_POSTED[k] for k in ("length", "str_em", "str_hit")), (1e-12,) * 3),
    C("App E", "the three posted values as printed in the paper (typed in here and in the analysis script)", (29.829113924050635, 29.957805907172997, 8.544303797468354),
      lambda: tuple(issue4()["posted_7b_2023-11-08"][k] for k in ("length", "str_em", "str_hit")), (1e-12,) * 3),
    C("App E", "'author' side: answers / saved passage answers with reflection-token text / citation marks per answer / answers with exactly one mark", (948, 948, 1.516, 619),
      lambda: (lambda e: (e["n"], e["intermediate_with_reflection_token_text"], e["citation_marks_per_answer"], e["answers_with_exactly_one_mark"]))(issue4()["author_side"]), (0, 0, T3, 0)),
    C("App E", "other side: answers / saved passage answers with reflection-token text / answers with exactly one mark", (948, 0, 948),
      lambda: (lambda e: (e["n"], e["intermediate_with_reflection_token_text"], e["answers_with_exactly_one_mark"]))(issue4()["reproduction_side"])),
    C("App E", "our run with special tokens kept against the 'author' side, of 948: same output string / same saved passage answer / same number of citation marks", (922, 922, 941),
      lambda: (lambda c: (c["same_output"], c["same_intermediate"], c["same_number_of_marks"]))(issue4()["comparisons"]["ours (special tokens kept) vs author_side"])),
    C("App E", "the other questions: how many / the 'author' passage answer is another of our candidates / is none of them", (26, 8, 18),
      lambda: (lambda e: (e["questions"], e["author_text_is_another_candidate_of_ours"], e["author_text_is_none_of_our_candidates"]))(issue4()["tokens_kept_vs_author_side_differences"])),
    C("App E", "our run as released against the other side: same output string, of 948", 736,
      lambda: issue4()["comparisons"]["ours (released behaviour) vs reproduction_side"]["same_output"]),
    C("App E", "file attached to the opening post (2023-10-25): answers / with exactly one citation mark / saved passage answers with reflection-token text / its str_em minus the value reported in the post", (948, 948, 0, 0.0),
      lambda: (lambda e: (e["n"], e["answers_with_exactly_one_mark"], e["intermediate_with_reflection_token_text"], e["str_em"] - I4_REPORTED_STR_EM))(issue4()["first_reporter"]), (0, 0, 0, 1e-12)),
    C("App E", "the same file against our run as released: identical output strings / outputs equal apart from a leading fragment, of 948", (0, 926),
      lambda: (lambda c: (c["same_output"], c["one_output_is_the_other_plus_a_leading_fragment"]))(issue4()["comparisons"]["ours (released behaviour) vs first_reporter"])),
    C("App E", "saved table against the released runs alone: our citation marks per answer, as released / tokens kept, and answers with exactly one mark", (1.0, 948, 1.522, 615),
      lambda: (float(lf(BASE)["marks"].mean()), int((lf(BASE)["marks"] == 1).sum()), float(lf(FIXB)["marks"].mean()), int((lf(FIXB)["marks"] == 1).sum())), (T3, 0, T3, 0)),
    C("saved", "outputs/tables/issue4/selfrag_issue4_diff.json: our rows of the saved table against the released runs (marks per answer, answers with one mark, four configurations): numbers that differ", 0,
      lambda: sum(abs(issue4()["ours: " + lab]["citation_marks_per_answer"] - float(lf(c)["marks"].mean())) > 1e-12
                  or issue4()["ours: " + lab]["answers_with_exactly_one_mark"] != int((lf(c)["marks"] == 1).sum()) for lab, c in I4_OURS.items())),

    "Logs (Table A1, Appendix B)",
    C("App E", "the toolkit's unseeded ROUGE-L aggregate: ASQA configurations with a saved .score file and a seeded value in the saved tables / largest difference between the two calls", (6, 0.05),
      lambda: rouge_two_calls(), (0, T2)),
    C("Table A1", "released logs of short-form processes on rented GPUs that carry a progress line / hours of generation up to the last progress line kept in each / the same rounded to whole hours (\"about 17\")", (45, 16.8, 17),
      lambda: (lambda h: (len(SHORT_LOGS), h, int(round(h))))(sum(log_minutes(f) for f in SHORT_LOGS) / 60.0), (0, T1, 0)),
    C("Table A1", "a 13B PubHealth run on the pinned stack, minutes from the start line to the exit line of its status file: H100 / A100 / L40S", (3.7, 7.0, 9.3),
      lambda: tuple(status_minutes("replication13b_control_pinned_%s_status.txt" % g, "pubhealth_13b_pinned") for g in ("h100", "a100", "l40s")), (T1,) * 3),
    C("Table A1", "the same three runs: minutes of generation at the last progress line kept in the released log (the full console logs end 3 to 6 questions later; not printed in the paper)", (2.97, 5.67, 8.32),
      lambda: tuple(log_minutes("replication13b_control_pinned_%s_pubhealth_13b_pinned.log" % g) for g in ("h100", "a100", "l40s")), (T2,) * 3),
    C("Table A1", "13B ASQA, minutes per half of 474 questions (start and exit lines of the four status files), rounded", (13, 13, 13, 13),
      lambda: tuple(round(status_minutes("longform13b_status_pod%d.txt" % k, run)) for k, run in
                    ((0, "asqa13b_base_0_473"), (2, "asqa13b_base_474_947"), (3, "asqa13b_fixb_474_947"), (4, "asqa13b_fixb_0_473")))),
    C("App B", "cache blocks in the logs: the ten 7B TriviaQA slices (distinct values) / slices at 132 / 13B PopQA / 13B PubHealth / 13B ARC-Challenge / the ten 13B TriviaQA slices (distinct values)",
      ((132, 151), 1, 295, 295, 1643, (619,)),
      lambda: (lambda b7, b13: (tuple(sorted(set(b7))), b7.count(132), log_blocks("popqa_13b.log"), log_blocks("pubhealth_13b.log"), log_blocks("arc_c_13b.log"), tuple(sorted(set(b13)))))(
          [log_blocks("%s_%d.log" % (p, k)) for p in ("trivia", "tqfull") for k in range(5)], [log_blocks("%s_%d.log" % (p, k)) for p in ("tq13b", "tqfull13b") for k in range(5)])),
    C("App K", "files Appendix K names that are in this repository: the script and saved table of the issue-4 comparison, the checksum list of its files", (3, 3),
      lambda: (release_files(("analysis/selfrag_issue4_diff.py", "outputs/tables/issue4/selfrag_issue4_diff.json", "data/ISSUE4_FILES.sha256")), 3)),


    "The extra controls (separate no-retrieval runs for every row of Table E1; 13B PubHealth at another cache size; the unmodified long-form script; the two-GPU attempt)",
    C("App C", "the eight no-retrieval runs: questions whose bare-prompt text equals the pre-retrieval answer saved in the run with retrieval (PopQA, TriviaQA on the 11,313-row file, PubHealth, ARC-Challenge; 7B then 13B) / in all / questions in all", (1399, 11313, 987, 1172, 1399, 11313, 987, 1172, 29742, 29742),
      lambda: (lambda runs: (lambda v: v + (sum(v), sum(len(saved(r)) for r in runs)))(tuple(bare_prompt_equal(r) for r in runs)))((POP7, TQF, PUB7, ARC7, POP13, TQF13, PUB13, ARC13))),
    C("App C", "the same for the rows used for the 7,313-row file (the rows of the two TriviaQA no-retrieval runs with its question identifiers): 7B / 13B, of 7,313", (7313, 7313),
      lambda: (bare_prompt_equal(TQW), bare_prompt_equal(TQW13))),
    *[C("App C", f"{NAME[r]}: accuracy of the separate no-retrieval run, with interval", v[0], (lambda r=r: ci(saved(NORET_ALL[r]))), CI3) for r, v in NORET_NEW.items()],
    *[C("App C", f"{NAME[r]}: retrieval minus the separate no-retrieval run, with interval", v[1], (lambda r=r: dci(saved(r), saved(NORET_ALL[r]))), CI3)
      for r, v in NORET_NEW.items()],
    C("App C", "retrieval against a separate no-retrieval run, 13B on ARC-Challenge and on PubHealth: both intervals include zero / detectable differences", (True, 1.9, 2.9),
      lambda: (all(dci(saved(r), saved(NORET_ALL[r]))[1] < 0 < dci(saved(r), saved(NORET_ALL[r]))[2] for r in (ARC13, PUB13)),
               mdd(saved(ARC13), saved(NR_ARC13)), mdd(saved(PUB13), saved(NR_PUB13))), (0, T1, T1)),
    C("App C", "retrieval is worth more than nine points in every open-domain run and its interval excludes zero: smallest effect over the six open-domain runs / runs whose interval excludes zero", (9.9, 6),
      lambda: (min(dci(saved(r), saved(NORET_ALL[r]))[0] for r in OPEN), sum(dci(saved(r), saved(NORET_ALL[r]))[1] > 0 for r in OPEN)), (T1, 0)),
    C("App C", "pre-retrieval answer against the answer of the separate no-retrieval run: questions on which the two texts differ, fewest and most over the ten pairs, with their question counts", (54, 987, 7828, 11313),
      lambda: (lambda v: min(v, key=lambda x: x[0]) + max(v, key=lambda x: x[0]))([answers_differ(r) for r in TEN])),
    C("App C", "the same as a share of the questions: lowest and highest over the ten pairs, %", (5.5, 69.3),
      lambda: (lambda v: (min(v), max(v)))([100.0 * answers_differ(r)[0] / answers_differ(r)[1] for r in TEN]), (T1, T1)),
    C("App C", "accuracy over all questions, no-retrieval run minus pre-retrieval answer, every run whose name says PopQA or TriviaQA: runs / runs in which the no-retrieval run is the more accurate / lowest and highest difference (points)", (6, 6, 0.9, 2.6),
      lambda: (lambda v: (len(v), sum(x > 0 for x in v), min(v), max(v)))(noret_minus_pre(OPEN_BY_NAME)), (0, 0, T1, T1)),
    C("App C", "the same for each of those runs, in the column order of Table C1 (points, two decimals)", (0.86, 1.07, 2.60, 2.42, 1.67, 1.61),
      lambda: tuple(noret_minus_pre(OPEN)), (T2,) * 6),
    C("App C", "the smallest of the six is PopQA with the 7B checkpoint: accuracy of the no-retrieval run / of the pre-retrieval answer", ("PopQA 7B", 28.7, 27.8),
      lambda: (NAME[min(OPEN_BY_NAME, key=lambda r: noret_minus_pre([r])[0])], 100 * float(saved(NORET_ALL[POP7]).mean()), 100 * float(rule(POP7, "pre").mean())), (0, T1, T1)),
    C("App C", "drop-support rule against the released rule: PopQA 7B / PopQA 13B / PubHealth 7B / PubHealth 13B (points) / the two PopQA intervals include zero", (-0.2, -0.4, 0.2, 0.1, True),
      lambda: (family(POP7)["drop_sup"]["diff"], family(POP13)["drop_sup"]["diff"], family(PUB7)["drop_sup"]["diff"], family(PUB13)["drop_sup"]["diff"],
               all(family(r)["drop_sup"]["lo"] < 0 < family(r)["drop_sup"]["hi"] for r in (POP7, POP13))), (T1, T1, T1, T1, 0)),
    C("App C", "Figure 3a of the original paper, typed in: full system minus the row \"Remove IsSUP\" on PopQA (45.5, 44.1) and on PubHealth (73.5, 73.2)", (1.4, 0.3),
      lambda: (45.5 - 44.1, 73.5 - 73.2), (T2, T2)),
    C("App C", "the runs named PopQA or TriviaQA are the six columns of Table C1 and no other run", True,
      lambda: sorted(OPEN_BY_NAME) == sorted(OPEN) and len(OPEN) == 6),
    C("App E", "the pre-retrieval answer as fallback instead of the no-retrieval run: largest movement of the estimate over the ten runs, points / the estimate it gives for 7B on PopQA and on ARC-Challenge", (0.9, -1.6, -1.0),
      lambda: (max(abs(paper_rule_change(r)[0] - paper_rule_change_with(r, rule(r, "pre"))[0]) for r in TEN),
               paper_rule_change_with(POP7, rule(POP7, "pre"))[0], paper_rule_change_with(ARC7, rule(ARC7, "pre"))[0]), (T1, T1, T1)),
    C("earlier", "the six rows that first used the pre-retrieval answer: largest movement of the estimate now that they use a separate no-retrieval run, points", 0.17,
      lambda: max(abs(paper_rule_change(r)[0] - paper_rule_change_with(r, rule(r, "pre"))[0]) for r in TABLEE1_STAND_IN), T2),
    *[C("Table C4", f"{NAME[r]}: questions / no-retrieval accuracy with interval / retrieval minus no-retrieval with interval / questions whose no-retrieval answer is not the pre-retrieval answer", v,
        (lambda r=r: (len(saved(r)),) + ci(saved(NORET_ALL[r])) + dci(saved(r), saved(NORET_ALL[r])) + (answers_differ(r)[0],)), (0,) + CI3 + CI3 + (0,))
      for r, v in TABLEC4.items()],
    C("Table C4", "the no-retrieval run of each 7,313-question row is the run of the 11,313-question row: 7B / 13B", (True, True),
      lambda: (NORET_ALL[TQW] == NORET_ALL[TQF] + "#shared", NORET_ALL[TQW13] == NORET_ALL[TQF13] + "#shared")),
    C("App C", "detectable difference of the retrieval effect: PubHealth 7B, 13B / ARC-Challenge 7B, 13B", (3.6, 2.9, 1.9, 1.9),
      lambda: tuple(mdd(saved(r), saved(NORET_ALL[r])) for r in (PUB7, PUB13, ARC7, ARC13)), (T1,) * 4),
    C("App B", "cache blocks in the log of the unmodified long-form run / in the status line of the logging copy's released-behaviour run on the first 300 questions", (7347, 254),
      lambda: (log_blocks("extra_controls_asqa100_7b_unmodified.log"), int(re.search(r"asqa300_base exit=0 \S+ # GPU blocks: (\d+)", log_text("longform_status.txt")).group(1)))),
    C("App I", "13B PubHealth with the memory fraction not set: cache blocks in its log / in the log of the first run", (3733, 295),
      lambda: (log_blocks("extra_controls_pubhealth_13b_defaultmem.log"), log_blocks("pubhealth_13b.log"))),
    C("Sec 4.1, App I", "the same run against the first run: final answers that differ, of 987 / passage answers that differ, of 4,935 / passage scores not exactly equal / identical retrieval records, of 987", (0, 987, 0, 4935, 0, 987),
      lambda: (lambda d: (d[0], len(saved(C13_DEF)), d[1], d[3], d[2], decisions_equal(C13_DEF, PUB13)))(run_diff(C13_DEF, PUB13))),
    C("App I", "the same run: accuracy with interval / against the second H100 at 295 blocks: passage answers and scores bit-identical, of 4,935", (76.4, 73.7, 78.9, 4935),
      lambda: ci(saved(C13_DEF)) + (n_same(C13_DEF, C13_H, "passages"),), (T1, T1, T1, 0)),
    C("App I", "the same run against the A100 and the L40S at 295 blocks: passage answers that differ (the counts those cards have against the first run)", (5, 6),
      lambda: (4935 - n_same(C13_DEF, C13_A, "passage answers"), 4935 - n_same(C13_DEF, C13_L, "passage answers"))),
    C("Sec 9, App B", "the released long-form script, unchanged, on the first ASQA questions against our logging copy with both switches off: questions / same sample identifier / same output string / same saved passage answers / same cited passages", (100, 100, 100, 100, 100),
      lf_unmodified),
    C("App I", "the two-GPU attempt (--world_size 2) on the pinned package list: last line of its log / it wrote no output file", ("ImportError: Ray is not installed. Please install Ray to use distributed serving.", 0),
      lambda: (log_text("extra_controls_pubhealth_13b_ws2.log").strip().split("\n")[-1],
               release_files(("outputs/per_question/pod_run/extra_controls/run5_pubhealth_13b_ws2/pubhealth_13b_ws2.json",)))),
    C("App I", "the first attempt: the warning in its log names the module vLLM cannot import", True,
      lambda: "No module named 'ray.air.util.torch_dist'" in log_text("extra_controls_pubhealth_13b_ws2.log")),
    C("App I", "ray / setuptools in the pinned package list", ("2.60.1", "84.2.1"), lambda: (frozen("pip_freeze_rented_gpu.txt", "ray"), frozen("pip_freeze_rented_gpu.txt", "setuptools"))),
    C("App I", "the second two-GPU attempt, ray replaced by 2.9.0: last line of its log / the warning names pkg_resources / it wrote no output file", ("ImportError: Ray is not installed. Please install Ray to use distributed serving.", True, 0),
      lambda: (log_text("extra_controls_pubhealth_13b_ws2_ray290.log").strip().split("\n")[-1],
               "No module named 'pkg_resources'" in log_text("extra_controls_pubhealth_13b_ws2_ray290.log"),
               release_files(("outputs/per_question/pod_run/extra_controls/run5b_pubhealth_13b_ws2_ray290/pubhealth_13b_ws2_ray290.json",)))),
    C("App I", "package list of the second attempt: ray / setuptools / lines that differ from the pinned list", ("2.9.0", "84.2.1", 1),
      lambda: (frozen("pip_freeze_two_gpu_attempt_ray290.txt", "ray"), frozen("pip_freeze_two_gpu_attempt_ray290.txt", "setuptools"),
               (lambda a, b: len(set(a) - set(b)))(open(os.path.join(ROOT, "env", "pip_freeze_two_gpu_attempt_ray290.txt"), encoding="utf-8").read().split("\n"),
                                                   open(os.path.join(ROOT, "env", "pip_freeze_rented_gpu.txt"), encoding="utf-8").read().split("\n")))),
    C("App B", "cache blocks of the new no-retrieval runs equal those of their runs with retrieval: 7B TriviaQA slices (distinct values) / 13B PopQA / 13B TriviaQA slices / 13B ARC-Challenge", ((151,), 295, (619,), 1643),
      lambda: (tuple(sorted({log_blocks("extra_controls_tq7b_noret_%d.log" % k) for k in range(5)})), log_blocks("extra_controls_popqa_13b_noret.log"),
               tuple(sorted({log_blocks("extra_controls_tq13b_noret_%d.log" % k) for k in range(5)})), log_blocks("extra_controls_arc_13b_noret.log"))),

    "The two-GPU run (three packages at the versions of the repository's environment file) and further statements of the text",
    C("App I", "two GPUs: accuracy with interval / correct answers", (76.3, 73.6, 78.9, 753), lambda: ci(saved(C13_WS2)) + (int(saved(C13_WS2).sum()),), (T1, T1, T1, 0)),
    C("Sec 4.1, App I", "two GPUs against the single-GPU run on the pinned stack: final answers that differ, of 987 / the same / passage answers that differ, of 4,935 / passage scores not exactly equal / pre-retrieval answers that differ", (1, 987, 986, 4, 4935, 4935, 1),
      lambda: (lambda d: (d[0], len(saved(C13_WS2)), len(saved(C13_WS2)) - d[0], d[1], d[3], d[2], 987 - n_same(C13_WS2, C13_H, "pre")))(run_diff(C13_WS2, C13_H))),
    C("App I", "the same against the first run of Table 2: final / passage answers that differ (the first run and the second H100 are bit-identical)", (1, 4), lambda: run_diff(C13_WS2, PUB13)[:2]),
    C("App I", "two GPUs minus one GPU, paired difference in accuracy with interval / median absolute difference of a passage score", (-0.1, -0.3, 0.0, 0.0008),
      lambda: dci(saved(C13_WS2), saved(C13_H)) + (float(np.median([abs(p["score"] - q["score"]) for x, y in zip(load(C13_WS2)["all_results"], load(C13_H)["all_results"])
                                                               for p, q in zip(passages(x), passages(y))])),), (T1, T1, T1, 0.00005)),
    C("App I", "the three-package environment on one GPU against the pinned run: final answers / passage answers / passage scores that differ; identical retrieval records, of 987; accuracy", (0, 0, 0, 987, 76.4),
      lambda: (lambda d: (d[0], d[1], d[2], decisions_equal(C13_ENV1, PUB13), acc(C13_ENV1)))(run_diff(C13_ENV1, C13_H)), (0, 0, 0, 0, T1)),
    C("App I", "the code's rule retrieved for all 987 claims in the two runs of the three-package environment", (987, 987), lambda: (decisions_sum(C13_WS2)[1], decisions_sum(C13_ENV1)[1])),
    C("App I", "package list of the run: ray / setuptools / pyarrow; the same three in the pinned list; lines that differ between the two lists", ("2.9.0", "68.2.2", "14.0.2", "2.60.1", "84.2.1", "25.0.1", 3),
      lambda: tuple(frozen("pip_freeze_two_gpu_run_envyml.txt", k) for k in ("ray", "setuptools", "pyarrow")) + tuple(frozen("pip_freeze_rented_gpu.txt", k) for k in ("ray", "setuptools", "pyarrow"))
      + ((lambda a, b: len(set(a) - set(b)))(open(os.path.join(ROOT, "env", "pip_freeze_two_gpu_run_envyml.txt"), encoding="utf-8").read().split("\n"),
                                           open(os.path.join(ROOT, "env", "pip_freeze_rented_gpu.txt"), encoding="utf-8").read().split("\n")),)),
    C("App I", "cache blocks in the logs: the two-GPU run / the one-GPU run of the same environment", (2398, 295),
      lambda: (log_blocks("extra_controls_pubhealth_13b_ws2_envyml.log"), log_blocks("extra_controls_pubhealth_13b_1gpu_envyml.log"))),
    C("App I", "final answer the same on all 987 claims across the three single-GPU types (H100, A100, L40S against the first run) / on 986 of 987 across the two-GPU split", (987, 987, 987, 986),
      lambda: tuple(n_same(r, PUB13, "final") for r in (C13_H, C13_A, C13_L, C13_WS2))),
    C("Sec 4.1", "13B PubHealth controls, change in accuracy against the first run: second H100, A100, L40S, larger cache, current libraries, two GPUs / the largest in size", (0.0, 0.0, 0.0, 0.0, -0.4, -0.1, 0.4),
      lambda: (lambda v: v + (max(abs(x) for x in v),))(tuple(100 * float(saved(r).mean() - saved(PUB13).mean()) for r in (C13_H, C13_A, C13_L, C13_DEF, A2_PUB13, C13_WS2))), (T1,) * 7),
    C("Abstract, Sec 4", "13B TriviaQA below the published value: 7,313-question file / 11,313-question file, points", (1.8, 1.4), lambda: (-gap(TQW13), -gap(TQF13)), (T1, T1)),
    C("Sec 5", "ARC-Challenge questions with a digit key that are correct once the key is mapped: 7B / 13B, of 22; correct as released, 7B / 13B", (18, 17, 0, 0),
      lambda: tuple(int(flag(r, "mapped")[flag(r, "key_is_digit") == 1].sum()) for r in (ARC7, ARC13)) + tuple(int(saved(r)[flag(r, "key_is_digit") == 1].sum()) for r in (ARC7, ARC13))),
    C("Sec 6", "relevance, 7B: the two highest values are within 0.01 of each other on more than 80% of TriviaQA questions, both files", (True, True),
      lambda: (top2_within(TQW, "rel") > 80, top2_within(TQF, "rel") > 80)),
    C("App C", "retrieval against a separate no-retrieval run: lowest and highest effect on TriviaQA (four runs) / on PubHealth and ARC-Challenge (four runs) / of the latter, intervals that include zero", (9.9, 16.0, -0.3, 1.8, 4),
      lambda: (lambda tq, cl: (min(tq), max(tq), min(cl), max(cl), sum(dci(saved(r), saved(NORET_ALL[r]))[1] < 0 < dci(saved(r), saved(NORET_ALL[r]))[2] for r in (PUB7, PUB13, ARC7, ARC13))))(
          [dci(saved(r), saved(NORET_ALL[r]))[0] for r in (TQW, TQF, TQW13, TQF13)], [dci(saved(r), saved(NORET_ALL[r]))[0] for r in (PUB7, PUB13, ARC7, ARC13)]), (T1, T1, T1, T1, 0)),
    C("Sec 7.2", "paper's rule at 0.2: lowest and highest share on PopQA, TriviaQA and PubHealth (eight runs), %", (89.6, 98.7),
      lambda: (lambda v: (min(v), max(v)))([shares(r, 0.2)[1] for r in TEN if r not in (ARC7, ARC13)]), (T1, T1)),
    C("Sec 7.1, App E", "code's rule at 0.2, the bound p_N^0.25 against p_R: lowest share of questions on which it is more than ten times p_R, over the ten runs, % / its smallest value over p_R on any question / on every question it is above p_R", (97.7, 1.07, True),
      lambda: (min(100 * float((rhs_over_pr(r) > 10).mean()) for r in TEN), min(float(rhs_over_pr(r).min()) for r in TEN), all(bool((rhs_over_pr(r) > 1).all()) for r in TEN)), (T1, T2, 0)),
    C("App E", "13B on ASQA: passage answers in which the model generated [No Retrieval], as released / special tokens kept; of the latter, rewritten to [Retrieval] by the script", (4, 4, 3),
      lambda: (lf_noret_text(B13)[0], lf_noret_text(B13K)[0], lf_noret_text(B13K)[2])),
    C("App E", "7B on ASQA: the same three counts (no second segment)", (1, 1, 0), lambda: (lf_noret_text(BASE)[0], lf_noret_text(FIXB)[0], lf_noret_text(FIXB)[2])),
    C("App G", "PopQA with the 7B checkpoint: share of questions for which the paper's rule retrieves at 0.2, % (the number set beside the 90% that a course project reports on 514 of the questions; that number is typed in) / questions", (89.6, 1399),
      lambda: (shares(POP7, 0.2)[1], len(saved(POP7))), (T1, 0)),
    C("App F", "other public copies of TriviaQA, rows of the file checked: DPR test file / KILT development file / FlashRAG test file", (11313, 5359, 11313),
      lambda: tuple(trace()["other_copies"][k]["rows"] for k in ("DPR", "KILT", "FlashRAG"))),
    C("Table A1", "7B weight files: first and last eight digits of the two SHA-256 values in data/MODEL_FILES.sha256", ("5c726ea0", "0380bbd1", "0883291f", "3ad8ed93"),
      lambda: (lambda v: (v[0][:8], v[0][-8:], v[1][:8], v[1][-8:]))([l.split()[0] for l in open(os.path.join(ROOT, "data", "MODEL_FILES.sha256"), encoding="utf-8")
                                                                      if "selfrag_llama2_7b/pytorch_model-0000" in l and not l.startswith("#")])),
    C("Table A1", "13B weight files: last eight digits of the three SHA-256 values", ("2900b9ce", "3667755e", "7b7e30db"),
      lambda: tuple(l.split()[0][-8:] for l in open(os.path.join(ROOT, "data", "MODEL_FILES.sha256"), encoding="utf-8") if "selfrag_llama2_13b/pytorch_model-0000" in l and not l.startswith("#"))),

    *BL_CHECKS,
    *C3_CHECKS,
    *IR_CHECKS,

    "Saved tables: every file under outputs/tables against this kit's own recomputation",
    *[saved_table_check(p, n, fn) for p, n, fn in SAVED_TABLES],
    C("saved", "outputs/tables/longform/compare_full948.md: cells compared / cells whose value differs / interval ends that differ by more than 0.20", (165, 0, 0), longform_table),
    C("saved", "outputs/tables/longform/compare_full948_13b.md: cells compared / cells whose value differs / interval ends that differ by more than 0.20", (73, 0, 0),
      lambda: longform_table("compare_full948_13b.md", (B13, B13K))),
    C("saved", "noise table: 60 rows are the six open-domain runs x ten score-based rules", (6, 10),
      lambda: (len({(r["dataset"], r["model"]) for r in table_rows("final", "noise.csv")}), len({r["rule"] for r in table_rows("final", "noise.csv")}))),

    *BL_SAVED,
    *C3_SAVED,
    *IR_SAVED,

    "Decisions files, fixes and file integrity",
    C("files", "fixes/affected_question_ids.json: identifiers listed and lists that differ from the rows flagged in the released runs (TriviaQA 7,313 / TriviaQA 11,313 / ARC-Challenge), files named", (243, 0, 437, 0, 22, 0, 3), fixes_ids),
    C("files", "decisions files of runs that take no retrieval decision (three no-retrieval runs, two runs with retrieval forced): entries", (0, 0, 0, 0, 0),
      lambda: tuple(len(load(r)["decisions"]) for r in (NR_POP, NR_ARC, NR_PUB, A3_POPF, A3_PUBF))),
    C("files", "decisions file of the 13B PubHealth no-retrieval run: entries", 0, lambda: len(load(NR_PUB13)["decisions"])),
    C("files", "decisions files of the four no-retrieval runs of the extra controls: entries", (0, 0, 0, 0),
      lambda: tuple(len(load(r)["decisions"]) for r in (NR_TQ7, NR_POP13, NR_TQ13, NR_ARC13))),
    C("files", "pinned stack on the H100: decisions equal in sign to the PC run's (retrieved for every question), PopQA / PubHealth; largest difference of a retrieval log-probability", (1399, 987, 0.05),
      lambda: (int(ratios(H_POP)["did"].sum()), int(ratios(H_PUB)["did"].sum()),
               max(float(np.abs(np.log(ratios(h)[k]) - np.log(ratios(p)[k])).max()) for h, p in ((H_POP, POP7), (H_PUB, PUB7)) for k in ("pr", "pn"))), (0, 0, 0.05)),
    C("files", "current stack: decisions of the one-space diagnostic run identical to the main run's, of 1,399 / of the two 40-question runs, of 40", (1399, 40),
      lambda: (decisions_equal(A2_SPACE, A2_POP), decisions_equal(A2_S40, A2_S40IDS))),
    C("files", "the same test of the logged signals against the logged token probabilities in the 18 other logged runs (Appendix I, the controls, the 40-question runs): passages / largest difference / flags that disagree", (115935, 0.0, 0),
      lambda: (lambda v: (sum(x[0] for x in v), max(x[1] for x in v), sum(x[2] for x in v)))(
          [probs_gap(r) for r in (H_POP, H_PUB, A1_POP, A2_POP, A2_PUB, A2_SPACE, A2_S40, A2_S40IDS, A3_POP, A3_PUB, A3_POPF, A3_PUBF,
                                  C13_H, C13_A, C13_L, A2_PUB13, SMOKE, SMOKE13)]), (0, 1e-12, 0)),
    C("files", "ASQA, seven configurations: saved aggregates against the means of the per-question values / the toolkit's .score file against the saved aggregate / final score against relevance + support + 0.5 x utility on every passage answer / relevance and support against the logged token probabilities: largest differences", (0.0, 0.0, 0.0, 0.0),
      lambda: tuple(max(lf_consistency(c)[j] for c in TABLE3) for j in range(4)), (1e-9, 1e-9, 1e-12, 1e-12)),
    C("files", "ASQA, seven configurations: sum of the per-question ROUGE-L values (a fingerprint; the toolkit's ROUGE-L aggregate has no seed, so the check above leaves these values out)",
      tuple(LF_ROUGE_SUMS.values()), lambda: tuple(float(lf(c)["rouge"].sum()) for c in LF_ROUGE_SUMS), 1e-6),
    C("files", "the four 40-question runs, whose accuracy the paper does not print: correct answers by the saved scores (two GPU types, pinned; current stack, two log-probability requests; 13B TriviaQA rerun)", (26, 26, 26, 27),
      lambda: tuple(int(saved(r).sum()) for r in (SMOKE, A2_S40, A2_S40IDS, SMOKE13))),
    C("files", "13B TriviaQA rerun of the first 40 questions: saved scores equal to the earlier run's on", 40,
      lambda: int((saved(SMOKE13) == saved(TQW13)[:40]).sum())),
    *[C("files", f"decisions file of {NAME.get(r, r)}: entries, retrieved, sums of the three logged log-probabilities", v, (lambda r=r: decisions_sum(r)), (0, 0, 5e-6, 5e-6, 5e-6))
      for r, v in DECISION_SUMS.items()],
    C("files", "MANIFEST.sha256: files listed / listed files missing or with another SHA-256 / files under outputs, fixes and data that are not listed", MANIFEST_COUNT + (0, 0), manifest),

    "The list of further code behaviours (docs/code_behaviours.md; the paper does not print these counts)",
    C("files", "docs/code_behaviours.md: rows of the list / rows marked as resting on reading fixed text / rows shown with the stub model / rows on the baseline script", (34, 5, 29, 6),
      lambda: behaviour_rows()),

    "Further checks of the released files (values the paper does not print)",
    *[C("earlier", f"Table E1 with the pre-retrieval answer in place of the separate no-retrieval run, {NAME[r]}: change under the paper's rule, with interval", v,
        (lambda r=r: paper_rule_change_with(r, rule(r, "pre"))), CI3) for r, v in TABLEE1_STAND_IN.items()],
    C("earlier", "the same six rows: highest estimate with the pre-retrieval answer / number of rows", (0.1, 6),
      lambda: (max(paper_rule_change_with(r, rule(r, "pre"))[0] for r in TABLEE1_STAND_IN), len(TABLEE1_STAND_IN)), (T1, 0)),
    C("earlier", "pre-retrieval answer against the no-retrieval run, accuracy: smallest and largest difference over the three 7B pairs PopQA, PubHealth, ARC-Challenge / the 13B PubHealth pair", (0.1, 1.0, 2.5),
      lambda: (lambda v: (min(v), max(v), abs(100 * float(rule(PUB13, "pre").mean() - saved(NR_PUB13).mean()))))(
          [abs(100 * float(rule(r, "pre").mean() - saved(NORET[r]).mean())) for r in (POP7, PUB7, ARC7)]), (T1, T1, T1)),
    C("earlier", "gaps within 0.3 points, of eight published values with TriviaQA on the 7,313-question file / PubHealth 7B, claims lower / 7B numbers within 0.5 on the files of the README commands, of four", (5, 5, 4),
      lambda: (sum(abs(gap(r)) <= 0.3 for r in EIGHT), -gap_questions(PUB7)[0], sum(abs(gap(r)) <= 0.5 for r in (POP7, TQW, PUB7, ARC7)))),
    C("earlier", "the test without a threshold after a cut at the first blank line, which the short-form script does not make (the paper prints 397, 28.4, 34.6 without the cut): PopQA questions / share / estimated accuracy", (395, 28.2, 34.5),
      lambda: (token_position(A2_POP)["hard_cut"], token_position(A2_POP)["hard_cut_share"], token_position(A2_POP)["acc_hard_cut"]), (0, T1, T1)),
    C("earlier", "utility: top two values within 0.01, smallest and largest share over the four runs PopQA 7B and 13B, TriviaQA 7B on both files (the paper gives the range over six)", (93.3, 98.4),
      lambda: (min(top2_within(r, "use") for r in OPEN4), max(top2_within(r, "use") for r in OPEN4)), (T1, T1)),
    C("earlier", "what the four 7B controls moved, largest, points (the paper gives the largest of eight controls, 0.4)", 0.3,
      lambda: max(abs(acc(a) - acc(b)) for a, b in ((H_POP, POP7), (H_PUB, PUB7), (A2_POP, POP7), (A2_PUB, PUB7))), T1),
    C("earlier", "two GPU types, first 40 PopQA questions: same final answer / same selected passage", (40, 40),
      lambda: (n_same(SMOKE, POP7, "final"), n_same(SMOKE, POP7, "selected"))),
    C("earlier", "two GPU types: passage answers that differ (of 400) / pre-retrieval answers that differ (of 40)", (3, 3),
      lambda: (400 - n_same(SMOKE, POP7, "passage answers"), 40 - n_same(SMOKE, POP7, "pre"))),
    C("earlier", "two GPU types: median passage-score difference where the text is the same", 5.7e-04,
      lambda: n_same(SMOKE, POP7, "median score gap, same text"), 5e-06),
    C("earlier", "shards of the 7,313-row TriviaQA file: lowest and highest accuracy", (61.7, 70.7),
      lambda: (min(shard_accuracy(TQW)), max(shard_accuracy(TQW))), (T1, T1)),
    C("earlier", "13B minus 7B on PopQA under the stricter matching: difference / interval above zero", (2.7, True),
      lambda: (dci(flag(POP13, "strict"), flag(POP7, "strict"))[0], dci(flag(POP13, "strict"), flag(POP7, "strict"))[1] > 0), (T1, 0)),
    C("earlier", "13B gain over 7B on ARC-Challenge with keys mapped", 6.0, lambda: dci(flag(ARC13, "mapped"), flag(ARC7, "mapped"))[0], T1),
    C("earlier", "closed-set tasks: most questions changed by the stricter matching in any of the 4 runs is at most one", True,
      lambda: max(int((flag(r, "strict") != saved(r)).sum()) for r in CLOSED) <= 1),
    C("earlier", "questions on which the released answer differs from a plurality vote: fewest and most per closed-set run", (2, 5),
      lambda: (min(differs_from_plurality(r) for r in CLOSED), max(differs_from_plurality(r) for r in CLOSED))),
    C("earlier", "ROUGE-L, released behaviour: the scoring toolkit's own aggregate (saved .score file)", 35.77, lambda: lf(BASE)["toolkit_rouge"], T2),
    C("earlier", "ASQA: segments in the 948 answers of each pinned-stack configuration (one per answer)", (948,) * 4,
      lambda: tuple(lf(c)["segments"] for c in (BASE, FIXA, FIXB, FIXAB))),
    C("earlier", "detectable gap against a fixed published number: PopQA, PubHealth, ARC-Challenge (7B) / the two TriviaQA files", (3.7, 3.9, 3.8, 1.6, 1.3),
      lambda: tuple(gap_detectable(r) for r in (POP7, PUB7, ARC7, TQW, TQF)), (T1,) * 5),
    C("earlier", "stricter matching, PopQA 7B: relevance only and drop sequence score are losses whose intervals exclude zero", (True, True),
      lambda: (cell(POP7, "rel", True)[2] < 0, cell(POP7, "drop_seq", True)[2] < 0)),
    C("earlier", "ARC-Challenge: oracle over the five passages above the no-retrieval run", 3.3, lambda: dci(rule(ARC7, "oracle"), saved(NR_ARC))[0], T1),
    C("earlier", "PopQA 7B: earliest passage within 0.01 of the best relevance / released rule (the sentence is gone; the value is in Table D1)", (56.5, 55.0),
      lambda: (near_tie(POP7, "rel")[2], 100 * rule(POP7, "released").mean()), (T1, T1)),

    "Checks that need the evaluation files (DATA_DIR): the archive, and every correctness flag recomputed from the reference answers",
    *BL_DATA,
    *C3_DATA,
    *IR_DATA,
    C("Sec 3.1", "SHA-256 of eval_data.zip (the mirror's copy used in every run)", "66c5e031ba8a53503b7b0af638c9fcbf26d648f0f6ad3c4ffe526b3b0e2ff226", archive_sha256),
    C("App A", "size of eval_data.zip in bytes", 156826751, lambda: os.path.getsize(_archive())),
    C("App A", "members of the archive / last modified on 2023-10-18 / UTC offset of the machine that built it / first and last time (UT) of the files",
      (9, 9, (-7,), "20:36", "20:41"), archive_times),
    C("saved", "outputs/tables/archive_timestamps.txt: member lines / lines that differ from the archive", (9, 0), archive_table),
    C("App A", "rows: PopQA _w_gs / PopQA / TriviaQA _w_gs / TriviaQA / PubHealth / ARC-Challenge / ASQA", (1399, 1399, 7313, 11313, 987, 1172, 948),
      lambda: tuple(len(eval_rows(f)) for f in ("popqa_longtail_w_gs.jsonl", "popqa_longtail.jsonl", "triviaqa_test_w_gs.jsonl", "triviaqa_test.jsonl",
                                                 "health_claims_processed.jsonl", "arc_challenge_processed.jsonl", "asqa_eval_gtr_top100.json"))),
    C("App A", "the _w_gs TriviaQA file holds rows 4,000 to 11,312 of the plain file, counted from zero (identifiers and references)", True,
      lambda: [(r["id"], r["gold"]) for r in eval_rows("triviaqa_test_w_gs.jsonl")] == [(r["id"], r["gold"]) for r in eval_rows("triviaqa_test.jsonl")[4000:11313]]),
    C("App A", "passages per question: _w_gs PopQA (every row) / ARC-Challenge / PubHealth", ((25,), (20,), (20,)),
      lambda: tuple(tuple(sorted({r["n_ctx"] for r in eval_rows(f)})) for f in ("popqa_longtail_w_gs.jsonl", "arc_challenge_processed.jsonl", "health_claims_processed.jsonl"))),
    C("Table 4", "rows with an empty reference: TriviaQA _w_gs / TriviaQA; ARC-Challenge rows with a digit key", (243, 437, 22),
      lambda: (sum(any(a.strip() == "" for a in g) for g in golds("triviaqa_test_w_gs.jsonl")),
               sum(any(a.strip() == "" for a in g) for g in golds("triviaqa_test.jsonl")),
               sum(g[0] in DIGIT for g in golds("arc_challenge_processed.jsonl")))),
    C("Table F1", "rows with a one- or two-character alias: PopQA / TriviaQA _w_gs / TriviaQA", (305, 445, 843),
      lambda: tuple(sum(any(0 < len(a.strip()) <= 2 for a in g) for g in golds(f))
                    for f in ("popqa_longtail_w_gs.jsonl", "triviaqa_test_w_gs.jsonl", "triviaqa_test.jsonl"))),
    C("App H", "first 500 rows of the files: TriviaQA _w_gs rows with an empty reference / ARC-Challenge rows with a digit key", (18, 9),
      lambda: (sum(any(a.strip() == "" for a in g) for g in golds("triviaqa_test_w_gs.jsonl")[:500]),
               sum(g[0] in DIGIT for g in golds("arc_challenge_processed.jsonl")[:500]))),
    C("App H", "saved listings against the archive's members, all files (SHA-256 or git blob id): RAGLAB/data / jesse-tong / awinml", (6, 8, 8),
      lambda: tuple(listing_all_matches(r) for r in ("RAGLAB/data", "jesse-tong/selfrag-eval-data", "awinml/crag_self_rag_datasets"))),
    C("Sec 3.1", "7,313-row questions found in the 11,313-row file / with the same reference answers", (7313, 7313), tqa_subset),
    C("App I", "the two PopQA files hold the same questions with the same reference answers, in the same order", True,
      lambda: [(r["id"], r["gold"]) for r in eval_rows("popqa_longtail_w_gs.jsonl")] == [(r["id"], r["gold"]) for r in eval_rows("popqa_longtail.jsonl")]),
    C("Sec 3.1", "ASQA: sample identifiers of the released outputs equal the file's, in order (pinned run / current-stack run)", (True, True),
      lambda: tuple([r["id"] for r in eval_rows("asqa_eval_gtr_top100.json")] == [x["sample_id"] for x in json.load(
          open(os.path.join(OUT, *d.split("/"), c + ".json"), encoding="utf-8"))["data"]] for d, c in ((LF + "/out", BASE), (LF_DIRS[NEW][0], NEW)))),
    C("App F", "saved trace: accuracy with empty references removed, recomputed from the evaluation files, three runs: numbers that differ", 0,
      lambda: sum(abs(trace()["rescoring"][k]["accuracy_empty_removed"] - round(100 * float(np.mean([m_released(p, [x for x in g if x.strip() != ""])
                  for p, g in zip(load(r)["preds"], golds(load(r)["_export"]["evaluation_file"]))])), 3)) > 1e-9 for k, r in TRACE_RUN.items())),
    C("Sec 4.2", "the files of issue 4 (DATA_DIR/issue4_diff): numbers of the saved table recomputed from the downloaded files and the released runs / numbers that differ / files whose SHA-256 equals data/ISSUE4_FILES.sha256 and the saved table's", (72, 0, 3),
      issue4_recompute),
    *[C("flags", f"{NAME.get(r, r)}: flag entries and saved scores that differ from a recomputation from the reference answers", 0,
        (lambda r=r: flags_wrong(r))) for r in FLAG_RUNS],
]


# ------------------------------------------------------------------------------------------------ runner
def fmt(v):
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(fmt(x) for x in v) + ")"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if v == 0:
            return "0"
        if abs(v) < 0.001:
            return f"{v:.3g}"
        t = (f"{v:.4f}" if abs(v) < 1 else f"{v:.3f}" if abs(v) < 100 else f"{v:.2f}").rstrip("0")
        return t + "0" if t.endswith(".") else t
    return str(v)[:16] + "..." if isinstance(v, str) and len(v) > 20 else str(v)


def agree(stated, got, tol):
    if isinstance(stated, (tuple, list)):
        tols = tol if isinstance(tol, (tuple, list)) else (tol,) * len(stated)
        return len(stated) == len(got) and all(agree(s, g, t) for s, g, t in zip(stated, got, tols))
    if isinstance(stated, (bool, str)) or isinstance(got, (bool, np.bool_)):
        return bool(stated == got)
    return abs(float(stated) - float(got)) <= tol + 1e-9


def headline():
    """Table 2 of the paper (short-form accuracy of the ten main runs against the published values), recomputed
    from the released per-question files and printed as text. Reads nothing but outputs/per_question."""
    print("Table 2 of the paper, recomputed from the released per-question files")
    print("accuracy in %, released metric, one run per configuration; 95% bootstrap interval over questions")
    print(f"{'Run':<24s}{'Questions':>10s}{'Published':>11s}{'Ours':>7s}{'95% interval':>16s}{'Ours - published':>18s}{'Within 0.5':>12s}")
    for r in TEN:
        m, lo, hi = ci(saved(r))
        print(f"{NAME[r]:<24s}{len(saved(r)):>10,d}{PUBLISHED[r]:>11.1f}{m:>7.1f}{'[%.1f, %.1f]' % (lo, hi):>16s}{gap(r):>+18.1f}"
              f"{'yes' if abs(gap(r)) <= 0.5 else 'no':>12s}")
    print("Differences are computed from unrounded accuracies. TriviaQA has one published value per checkpoint, shown")
    print("beside both TriviaQA files. PubHealth 7B is 0.46 below the printed value (Table J1 of the paper).")


def main():
    if "--headline" in sys.argv[1:]:
        headline()
        return
    t0 = time.time()
    count = {"PASS": 0, "FAIL": 0, "PENDING": 0, "SKIPPED": 0}
    failed = []
    print(f"verify_paper.py: Self-RAG reproducibility study; numpy {np.__version__}; {B:,} bootstrap resamples, seed {SEED}")
    print(f"result files: outputs/per_question   evaluation files: {'DATA_DIR=' + DATA_DIR if DATA_DIR else 'DATA_DIR not set'}")
    for c in CHECKS:
        if not isinstance(c, str) and os.environ.get("VERIFY_SKIP_MANIFEST") and c["what"].startswith("MANIFEST.sha256"):
            continue
        if isinstance(c, str):
            print(f"\n== {c}")
            continue
        stated, pending = c["stated"], isinstance(c["stated"], PENDING)
        tol = c["tol"]
        try:
            got = c["compute"]()
            if pending:
                status, line = "PENDING", f"paper: not reported yet; recomputed: {fmt(got)}"
            else:
                status = "PASS" if agree(stated, got, tol) else "FAIL"
                label = {"flags": "expected", "earlier": "expected", "saved": "expected", "files": "expected"}.get(c["where"], "paper")
                line = f"{label}: {fmt(stated)}\n{'':24s}ours:  {fmt(got)}"
        except Missing as e:
            status = "PENDING" if pending else "FAIL"
            line = f"{'paper: not reported yet' if pending else 'paper: ' + fmt(stated)}; no result file ({e})"
        except NeedsData as e:
            status, line = "SKIPPED", f"paper: {fmt(stated)}; needs the evaluation files ({e}): set DATA_DIR"
        except Exception as e:      # a damaged result file: one failed check, not a crash without a summary
            status, line = "FAIL", f"paper: {fmt(stated)}; error: {type(e).__name__}: {e}"
        count[status] += 1
        if status == "FAIL":
            failed.append(c)
        tol = "" if not tol or status in ("PENDING", "SKIPPED") else f"   tol {fmt(tol)}"
        print(f"[{status:<7s}] {c['where']:<10s} {c['what']}\n{'':24s}{line}{tol}")
    print(f"\n{count['PASS']} PASS, {count['FAIL']} FAIL, {count['PENDING']} PENDING, {count['SKIPPED']} SKIPPED "
          f"of {sum(count.values())} checks in {time.time() - t0:.0f} s")
    if failed:
        print("FAILED: " + "; ".join(f"{c['where']}: {c['what']}" for c in failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
