"""Concatenate the pieces of one configuration (questions 0-299, then four shards of 162) into one 948-question
output file and one log, in the order of the released ASQA file. usage: merge_runs.py <out dir> <fixa|fixb|fixab> [dest dir]
ASQA_FILE names the released asqa_eval_gtr_top100.json (default: eval_data/asqa_eval_gtr_top100.json)."""
import sys, json, os
src, cfg = sys.argv[1], sys.argv[2]
dst = sys.argv[3] if len(sys.argv) > 3 else src
parts = [f"asqa300_{cfg}"] + [f"asqa_{cfg}_{s}" for s in ("300_461", "462_623", "624_785", "786_947")]
data, logs = [], []
for p in parts:
    d = json.load(open(f"{src}/{p}.json"))
    data += d["data"]
    for l in open(f"{src}/{p}.json_log.jsonl"):
        r = json.loads(l); r["shard"] = p; r["idx_in_shard"] = r["idx"]; r["idx"] = len(logs); logs.append(r)
ref = json.load(open(os.environ.get("ASQA_FILE", "eval_data/asqa_eval_gtr_top100.json")))
assert len(data) == len(logs) == len(ref) == 948
assert all(a["sample_id"] == b["sample_id"] and a["question"] == l["question"] for a, b, l in zip(data, ref, logs))
json.dump({"data": data, "args": [], "total_cost": 0.0, "azure_filter_fail": ""}, open(f"{dst}/asqa948_{cfg}.json", "w"))
with open(f"{dst}/asqa948_{cfg}.json_log.jsonl", "w") as f:
    for r in logs: f.write(json.dumps(r) + "\n")
print("merged", cfg, len(data))
