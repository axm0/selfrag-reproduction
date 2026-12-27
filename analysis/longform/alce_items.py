"""Per-question ALCE metrics that need no large model, computed by calling ALCE's own functions (eval.py at
commit 246c476) on one question at a time, after the same preprocessing as ALCE's main(). Also the aggregate
from the same functions on the whole file. usage: alce_items.py <ALCE dir> <run.json> [...]"""
import sys, json, copy
import numpy as np
ALCE = sys.argv[1]
sys.path.insert(0, ALCE)
import eval as alce                      # ALCE's eval.py
from utils import remove_citations      # ALCE's utils.py


def load(f):
    data = json.load(open(f))["data"]
    for i in range(len(data)):           # same two lines as ALCE main()
        data[i]["output"] = data[i]["output"].strip().split("\n")[0]
        data[i]["output"] = data[i]["output"].replace("<|im_end|>", "")
    norm = copy.deepcopy(data)
    for i in range(len(norm)):
        norm[i]["output"] = remove_citations(norm[i]["output"])
    return data, norm


for f in sys.argv[2:]:
    data, norm = load(f)
    items = []
    for it in norm:
        em, hit = alce.compute_str_em([it])
        items.append({"sample_id": it["sample_id"], "length": alce.compute_len([it]), "str_em": float(em),
                      "str_hit": float(hit), "rougeLsum": float(alce.compute_rouge([it]))})
    np.random.seed(0)                    # ALCE's ROUGE aggregate is a bootstrap median, so it needs a seed
    em, hit = alce.compute_str_em(norm)
    agg = {"n": len(norm), "length": alce.compute_len(norm), "str_em": float(em), "str_hit": float(hit),
           "rougeLsum": float(alce.compute_rouge(norm))}
    json.dump({"file": f, "aggregate_alce": agg, "items": items}, open(f + ".alce_items.json", "w"))
    print(f, agg, "per-item means:", {k: round(float(np.mean([x[k] for x in items])), 4)
                                      for k in ("length", "str_em", "str_hit", "rougeLsum")})
