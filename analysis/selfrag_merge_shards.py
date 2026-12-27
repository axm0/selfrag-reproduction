"""Merge the five TriviaQA shard outputs (run on rented GPUs) into one output file in question order.
Usage (from the repository root):
    python -I analysis/selfrag_merge_shards.py                                         # the 7,313-row file
    python -I analysis/selfrag_merge_shards.py tqfull triviaqa_full_adaptive 11313     # the 11,313-row file
   reads  $RAW_OUTPUTS/pod_run/out/<prefix>_{0..4}.json (+ _decisions.json); RAW_OUTPUTS defaults to raw_outputs
   writes $MERGED_DIR/<name>.json (+ _decisions.json); MERGED_DIR defaults to the folder read; then run
   analysis/export_outputs.py
The shards are raw outputs (with passage text) and are not part of the repository. The two optional-argument
forms were added afterwards: the runs used this script for the 7,313-row file only, and no script
for the merge of the 11,313-row file was kept. analysis/export_outputs.py checks on the raw files that each merged
file equals the concatenation of its shards.
"""
import json, os, sys, numpy as np
D = os.path.join(os.environ.get("RAW_OUTPUTS", "raw_outputs"), 'pod_run', 'out')
OUT = os.environ.get("MERGED_DIR", D)
prefix, name, rows = (sys.argv[1], sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 3 else ("trivia", "triviaqa_adaptive", 7313)
out = {"preds": [], "prompts": [], "metric_results": [], "all_results": [], "golds": [], "metric": "match", "scores": []}
dec = []
for i in range(5):
    d = json.load(open(f'{D}/{prefix}_{i}.json')); dd = json.load(open(f'{D}/{prefix}_{i}.json_decisions.json'))
    assert len(d['preds']) == len(d['metric_results']) == len(d['all_results']) == len(dd), (i, len(d['preds']), len(dd))
    for k in ("preds", "prompts", "metric_results", "all_results"): out[k] += d[k]
    dec += dd; print(f'shard {i}: {len(d["preds"])} questions, accuracy {100*np.mean(d["metric_results"]):.2f}')
out["metric_mean"] = float(np.mean(out["metric_results"]))
assert len(out["preds"]) == rows, len(out["preds"])
json.dump(out, open(f'{OUT}/{name}.json', 'w')); json.dump(dec, open(f'{OUT}/{name}.json_decisions.json', 'w'))
print(f'merged: {len(out["preds"])} questions, accuracy {100*out["metric_mean"]:.2f}')
