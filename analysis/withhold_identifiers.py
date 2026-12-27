#!/usr/bin/env python3
"""Withhold identifier-like text in the released per-question files of the Self-RAG runs.

    python -I analysis/withhold_identifiers.py            # rewrites outputs/per_question in place, prints counts
    python -I analysis/withhold_identifiers.py --check    # changes nothing; exit status 1 if any released text matches

Every generated text (final answer, passage answer, pre-retrieval answer, candidate continuation of the long-form
log) that matches a pattern of analysis/identifier_patterns.py is replaced by that module's marker, which keeps the
length of the text and the SHA-256 of the original. Scores, flags, probabilities and titles are not touched. The
baseline files under outputs/per_question/baselines are written with the same rule by analysis/export_baselines.py
and are only checked here. The script is idempotent: a marker is never matched again.

At the last export the Self-RAG files needed no change: they are decoded greedily, and the only match in them is
the one string that identifier_patterns.py lets through by name. The counts for the baseline files are in
outputs/tables/withheld/baseline_withheld.csv, written by export_baselines.py. Standard library only.
"""
import gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import identifier_patterns as ip

PQ = os.path.join(ROOT, "outputs", "per_question")
NOT_TEXT = ("title", "ctx_title", "passage_titles", "info", "run", "file", "cell", "ids", "id", "sample_id", "evaluation_file")   # never generated text


def strings(o, key=None):
    """Every string leaf that can hold generated text."""
    if isinstance(o, str):
        if key not in NOT_TEXT:
            yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in NOT_TEXT:
                yield from strings(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v, key)


def read(path):
    raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
    text = raw.decode("utf-8")
    objs = [json.loads(l) for l in text.splitlines() if l.strip()] if path.endswith(".jsonl") else [json.loads(text)]
    return text, objs


def write(path, text):
    data = text.encode("utf-8")
    if path.endswith(".gz"):
        with open(path, "wb") as fh:
            with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as g:
                g.write(data)
    else:
        open(path, "wb").write(data)


def main():
    check = "--check" in sys.argv[1:]
    rows, left = [], 0
    for dp, dirs, files in os.walk(PQ):
        dirs.sort()
        for fn in sorted(files):
            path = os.path.join(dp, fn)
            rel = os.path.relpath(path, PQ).replace(os.sep, "/")
            if not fn.endswith((".json", ".json.gz", ".jsonl")):
                continue
            text, objs = read(path)
            seen, n, by, marked = {}, 0, {k: 0 for k in ip.PATTERNS}, 0
            for s in (s for o in objs for s in strings(o)):
                if ip.withheld(s) is not None:
                    marked += 1
                    continue
                k = ip.kinds(s)
                if k:
                    n += 1
                    for x in k:
                        by[x] += 1
                    seen[s] = ip.marker(s)
            left += n
            if n and not check and not rel.startswith("baselines/"):
                # the original string is replaced where it stands, in either JSON spelling, so that nothing else in
                # the file changes
                for s, m in seen.items():
                    for enc in (json.dumps(s, ensure_ascii=False), json.dumps(s, ensure_ascii=True)):
                        text = text.replace(enc, json.dumps(m))
                write(path, text)
                again = sum(1 for o in read(path)[1] for s in strings(o) if ip.withheld(s) is None and ip.kinds(s))
                assert again == 0, (rel, again)
                marked += n
                left -= n
            if marked or n:
                rows.append((rel, marked, n if (check or rel.startswith("baselines/")) else 0, by))
    if check:
        print("released texts that match a pattern: %d" % left)
        for rel, marked, n, by in rows:
            if n:
                print("  %s: %d" % (rel, n))
        sys.exit(1 if left else 0)
    print("texts withheld by this run, per file (Self-RAG files only; the baseline files are written by export_baselines.py):")
    for rel, marked, n, by in rows:
        if not rel.startswith("baselines/") and sum(by.values()):
            print("  %s: %d  %s" % (rel, marked, {k: v for k, v in by.items() if v}))
    print("texts that still match a pattern: %d" % left)
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
