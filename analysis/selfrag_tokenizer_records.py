#!/usr/bin/env python3
"""The tokenizer comparison of Section 9 and Appendix I, from the two records made on the rented machine.

    python -I analysis/selfrag_tokenizer_records.py tok_old.json tok_new.json [out_prefix]

`tok_old.json` and `tok_new.json` were written by `analysis/tokenizer/tok_check.py` in the pinned environment
(transformers 4.36.2) and in the current one (transformers 5.25.1): the token ids of the prompts the short-form
script builds for the first 200 PopQA questions (one pre-retrieval prompt and ten passage prompts each), and a
record of how the tokenizer was loaded. The token ids encode the passage text and are not redistributed. This
script writes what can be: the two records without the ids, and the counts of prompts whose ids are the same
on both stacks, by kind of prompt.

Default output: outputs/tables/tokenizer/tokenizer_comparison (.json, .txt).
Standard library only.
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
old_p, new_p = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "outputs", "tables", "tokenizer", "tokenizer_comparison")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


old, new = json.load(open(old_p, encoding="utf-8")), json.load(open(new_p, encoding="utf-8"))
io, inew = old["ids"], new["ids"]
assert len(io) == len(inew) and len(io) % 11 == 0, (len(io), len(inew))
for rec, ids in ((old["record"], io), (new["record"], inew)):      # the records describe the ids beside them
    assert rec["n_prompts"] == len(ids) and rec["n_tokens"] == sum(map(len, ids))
    assert rec["sha256_ids"] == hashlib.sha256(json.dumps(ids).encode()).hexdigest()
pre = [k for k in range(len(io)) if k % 11 == 0]            # the prompt without a passage of each question
pas = [k for k in range(len(io)) if k % 11 != 0]            # its ten passage prompts
res = {
    "inputs": {"pinned": {"file": os.path.basename(old_p), "sha256": sha(old_p)}, "current": {"file": os.path.basename(new_p), "sha256": sha(new_p)}},
    "pinned": old["record"], "current": new["record"],
    "special_tokens": {"pinned": len(old["record"]["all_special_tokens"]), "current": len(new["record"]["all_special_tokens"])},
    "reflection_token_ids_equal": old["record"]["reflection_ids"] == new["record"]["reflection_ids"],
    "questions": len(pre),
    "pre_retrieval_prompts": {"n": len(pre), "same_ids": sum(io[k] == inew[k] for k in pre)},
    "passage_prompts": {"n": len(pas), "same_ids": sum(io[k] == inew[k] for k in pas), "different_ids": sum(io[k] != inew[k] for k in pas)},
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
lines = ["Tokenizer comparison (written by selfrag_tokenizer_records.py)", "",
         "transformers: pinned %s (%s), current %s (%s)" % (old["record"]["transformers"], old["record"]["tokenizer_class"],
                                                             new["record"]["transformers"], new["record"]["tokenizer_class"]),
         "special tokens listed by the tokenizer as loaded: pinned %d, current %d" % (res["special_tokens"]["pinned"], res["special_tokens"]["current"]),
         "   pinned:  " + ", ".join(old["record"]["all_special_tokens"]),
         "   current: " + ", ".join(new["record"]["all_special_tokens"]),
         "ids of the fifteen added tokens equal on both stacks: %s" % res["reflection_token_ids_equal"],
         "a short id sequence decoded with skip_special_tokens=True: pinned %r, current %r" % (old["record"]["decode_skip_true"], new["record"]["decode_skip_true"]),
         "prompts of the first %d PopQA questions:" % len(pre),
         "   without a passage: %d, same token ids on both stacks: %d" % (len(pre), res["pre_retrieval_prompts"]["same_ids"]),
         "   with a passage:    %d, different token ids: %d" % (len(pas), res["passage_prompts"]["different_ids"])]
open(OUT + ".txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
