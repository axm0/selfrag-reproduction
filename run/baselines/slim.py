"""Runs on the GPU machine. Reduce a result file of run_baseline_lm.py to a copy without the `ctxs` field (the passages, which the
script copies from the input into every result row), after checking that the reduced copy plus the input file
reproduces the script's file byte for byte. usage: slim.py <raw result> <input file> <out .jsonl.gz> <expected rows>"""
import gzip, hashlib, io, json, sys
import jsonlines

raw_p, inp_p, out_p, rows = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
raw_bytes = open(raw_p, "rb").read()
raw_sha = hashlib.sha256(raw_bytes).hexdigest()
raw = [json.loads(l) for l in raw_bytes.decode("utf-8").split("\n") if l.strip()]
with jsonlines.open(inp_p) as r:
    inp = [o for o in r]
assert len(raw) == len(inp) == rows, (len(raw), len(inp), rows)
slim = [{k: v for k, v in row.items() if k != "ctxs"} for row in raw]
# reconstruction: ctxs from the input, at its original position, everything else from the reduced copy
rebuilt = []
for s, i in zip(slim, inp):
    d = {}
    for k in i:
        d[k] = i["ctxs"] if k == "ctxs" else s[k]
    for k in s:
        if k not in d:
            d[k] = s[k]
    rebuilt.append(d)
buf = io.StringIO()
with jsonlines.Writer(buf) as w:
    w.write_all(rebuilt)
same = hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest() == raw_sha
with gzip.open(out_p, "wt", encoding="utf-8") as g:
    for s in slim:
        g.write(json.dumps(s, ensure_ascii=False) + "\n")
ok = same and all("output" in s and "metric_result" in s for s in slim)
mean = sum(s["metric_result"] for s in slim) / len(slim)
print("slim rows=%d raw_sha256=%s raw_bytes=%d rebuilt_equals_raw=%s mean_metric=%.10f %s" % (len(slim), raw_sha, len(raw_bytes), same, mean, "SLIM-OK" if ok else "SLIM-FAIL"))
sys.exit(0 if ok else 1)
