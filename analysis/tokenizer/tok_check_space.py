"""Diagnostic: does inserting one space after <paragraph> make the current stack's tokenizer give the pinned stack's
token ids? usage (retrieval_lm, new environment): python tok_check_space.py <model> <input.jsonl> <N> <tok_old.json>"""
import sys, json
from transformers import AutoTokenizer
from utils import PROMPT_DICT, load_jsonlines
model, inp, n, old = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))["ids"]
tok = AutoTokenizer.from_pretrained(model, padding_side="left")
rows = load_jsonlines(inp)[:n]; ids = []; ids_plain = []
for item in rows:
    item = dict(item); item["instruction"] = item["question"]
    prompt = PROMPT_DICT["prompt_no_input"].format_map(item)
    ids.append(tok(prompt).input_ids); ids_plain.append(ids[-1])
    for para in item["ctxs"][:10]:
        ids.append(tok(prompt + "[Retrieval]<paragraph> {0}\n{1}</paragraph>".format(para["title"], para["text"])).input_ids)
        ids_plain.append(tok(prompt + "[Retrieval]<paragraph>{0}\n{1}</paragraph>".format(para["title"], para["text"])).input_ids)
print("prompts:", len(ids), "identical to the pinned stack's ids, released template:", sum(a == b for a, b in zip(ids_plain, old)),
      "; with one space after <paragraph>:", sum(a == b for a, b in zip(ids, old)))
bad = [(i, a, b) for i, (a, b) in enumerate(zip(ids, old)) if a != b][:3]
for i, a, b in bad:
    j = next(k for k in range(min(len(a), len(b))) if a[k] != b[k])
    print(i, "new+space:", tok.convert_ids_to_tokens(a[j-2:j+4]), "old:", tok.convert_ids_to_tokens(b[j-2:j+4]))
