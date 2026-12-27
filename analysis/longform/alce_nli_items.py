"""Citation recall and precision with ALCE's own compute_autoais (eval.py at commit 246c476, model
google/t5_xxl_true_nli_mixture, at_most_citations=3 as in ALCE's main()), called one question at a time so that
per-question values are kept. ALCE's aggregate is the mean of these per-question values over questions that have
at least one sentence. usage: alce_nli_items.py <ALCE dir> <run.json> [...]"""
import sys, json, logging, warnings
import numpy as np
ALCE = sys.argv[1]
sys.path.insert(0, ALCE)
import eval as alce
alce.logger.setLevel(logging.WARNING)
alce.tqdm = lambda x, *a, **k: x        # silence the per-call progress bar only
warnings.filterwarnings("ignore")

for f in sys.argv[2:]:
    data = json.load(open(f))["data"]
    for i in range(len(data)):           # same two lines as ALCE main()
        data[i]["output"] = data[i]["output"].strip().split("\n")[0]
        data[i]["output"] = data[i]["output"].replace("<|im_end|>", "")
    items = []
    for n, it in enumerate(data):
        if len(alce.sent_tokenize(it["output"])) == 0:
            items.append({"sample_id": it["sample_id"], "citation_rec": None, "citation_prec": None})
            continue
        r = alce.compute_autoais([it], at_most_citations=3)
        items.append({"sample_id": it["sample_id"], "citation_rec": float(r["citation_rec"]),
                      "citation_prec": float(r["citation_prec"])})
        if n % 50 == 0:
            print(f, n, flush=True)
    ok = [x for x in items if x["citation_rec"] is not None]
    agg = {"n": len(items), "n_scored": len(ok), "citation_rec": float(np.mean([x["citation_rec"] for x in ok])),
           "citation_prec": float(np.mean([x["citation_prec"] for x in ok]))}
    json.dump({"file": f, "aggregate": agg, "items": items}, open(f + ".alce_nli_items.json", "w"))
    print("NLI", f, agg, flush=True)
