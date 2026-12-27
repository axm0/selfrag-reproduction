"""Tokenizer parity check between the two stacks: token ids of the prompts the short-form script builds for the first
N PopQA questions (the pre-retrieval prompt and the ten passage prompts), with AutoTokenizer as each stack loads it.
usage (inside retrieval_lm, either environment): python tok_check.py <model> <input.jsonl> <N> <out.json>"""
import sys, json, hashlib
import transformers
from transformers import AutoTokenizer
from utils import PROMPT_DICT, load_jsonlines
model, inp, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tok = AutoTokenizer.from_pretrained(model, padding_side="left")
rows = load_jsonlines(inp)[:n]
ids = []
for item in rows:
    item = dict(item); item["instruction"] = item["question"]
    prompt = PROMPT_DICT["prompt_no_input"].format_map(item)
    ids.append(tok(prompt).input_ids)
    for para in item["ctxs"][:10]:
        ids.append(tok(prompt + "[Retrieval]<paragraph>{0}\n{1}</paragraph>".format(para["title"], para["text"])).input_ids)
refl = ["[No Retrieval]", "[Retrieval]", "[Continue to Use Evidence]", "[Irrelevant]", "[Relevant]", "<paragraph>", "</paragraph>",
        "[Utility:1]", "[Utility:2]", "[Utility:3]", "[Utility:4]", "[Utility:5]", "[Fully supported]", "[Partially supported]",
        "[No support / Contradictory]"]
sample = [32003, 29871, 3186, 32006, 32000, 32001, 2]   # decode a short sequence both ways
rec = {"transformers": transformers.__version__, "tokenizer_class": type(tok).__name__, "is_fast": tok.is_fast,
       "vocab": len(tok), "n_prompts": len(ids), "n_tokens": sum(map(len, ids)),
       "sha256_ids": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
       "reflection_ids": {t: tok.convert_tokens_to_ids(t) for t in refl},
       "all_special_tokens": tok.all_special_tokens,
       "decode_skip_true": tok.decode(sample, skip_special_tokens=True),
       "decode_skip_false": tok.decode(sample, skip_special_tokens=False)}
json.dump({"record": rec, "ids": ids}, open(out, "w"))
print(json.dumps(rec, indent=1))
