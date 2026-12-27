"""Where do the two stacks' token ids differ? usage: tok_diff.py tok_old.json tok_new.json  (run on the GPU machine, in the environment of the current libraries)"""
import sys, json, collections
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
ia, ib = a["ids"], b["ids"]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("selfrag/selfrag_llama2_7b")
same = sum(x == y for x, y in zip(ia, ib)); print("prompts identical:", same, "of", len(ia))
print("token totals", sum(map(len, ia)), sum(map(len, ib)))
kinds = collections.Counter(); shown = 0
import difflib
for n, (x, y) in enumerate(zip(ia, ib)):
    if x == y: continue
    sm = difflib.SequenceMatcher(a=x, b=y, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal": continue
        key = (tag, tuple(tok.convert_ids_to_tokens(x[i1:i2])), tuple(tok.convert_ids_to_tokens(y[j1:j2])))
        kinds[key] += 1
        if shown < 6:
            shown += 1
            print(n, tag, "old:", tok.convert_ids_to_tokens(x[max(0, i1-3):i2+3]), "new:", tok.convert_ids_to_tokens(y[max(0, j1-3):j2+3]))
print("distinct edit kinds:", len(kinds))
for k, v in kinds.most_common(25): print(v, k)
