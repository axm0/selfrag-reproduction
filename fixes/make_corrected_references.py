"""Rebuild corrected reference lists for the two evaluation-file defects of Section 5.1, from the released files.

The evaluation files are not redistributed, and neither are corrected copies of them. This script reads the
files of the archive from DATA_DIR and writes, into OUT_DIR, copies in which

  triviaqa_test_w_gs.jsonl, triviaqa_test.jsonl   every empty (or blank) string is removed from `answers`
                                                  (243 and 437 rows; such a string is a substring of any output)
  arc_challenge_processed.jsonl                   a digit `answerKey` is replaced by the letter the run script
                                                  gives that choice when it builds the prompt, 1 -> A ... 4 -> D
                                                  (22 rows; a correct letter can never match the digit)

Nothing else in a row is changed, and rows are written in file order. The identifiers of the affected questions
are in fixes/affected_question_ids.json; with --check the script verifies that list against the files, and
with --ids it rewrites the list from the released per-question outputs alone (no evaluation file needed).

Usage (from the repository root):
    DATA_DIR=data python -I fixes/make_corrected_references.py            # writes OUT_DIR (default: corrected/)
    DATA_DIR=data python -I fixes/make_corrected_references.py --check    # compares with affected_question_ids.json
    python -I fixes/make_corrected_references.py --ids                    # rewrites affected_question_ids.json
Do not publish the files written to OUT_DIR: the archive they are made from carries no licence (THIRD_PARTY.md).
"""
import gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "corrected")
IDS = os.path.join(HERE, "affected_question_ids.json")
DIGIT2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}
FILES = {"triviaqa_test_w_gs.jsonl": "pod_run/out/triviaqa_adaptive.json", "triviaqa_test.jsonl": "pod_run/out/triviaqa_full_adaptive.json",
         "arc_challenge_processed.jsonl": "pc_run/out2/arc_c.json"}


def source(name):
    for sub in (os.path.join("selfrag_eval_mirror", "eval_data"), "eval_data", ""):
        p = os.path.join(DATA_DIR, sub, name)
        if os.path.exists(p):
            return p
    sys.exit(f"{name} not found under {DATA_DIR} (docs/reproducing.md, 'Data'); unpack eval_data.zip first")


def correct(name, row):
    """Return (corrected row, whether it was changed)."""
    if name.startswith("triviaqa"):
        kept = [a for a in row["answers"] if a.strip() != ""]
        changed = len(kept) != len(row["answers"])
        row["answers"] = kept
        return row, changed
    changed = row["answerKey"] in DIGIT2LETTER
    row["answerKey"] = DIGIT2LETTER.get(row["answerKey"], row["answerKey"])
    return row, changed


def ids_from_outputs():
    out = {}
    for name, run in FILES.items():
        p = os.path.join("outputs", "per_question", run)
        d = json.load(gzip.open(p + ".gz", "rt", encoding="utf-8") if os.path.exists(p + ".gz") else open(p, encoding="utf-8"))
        flag = d["derived"]["key_is_digit" if name.startswith("arc") else "gold_has_empty"]
        out[name] = [i for i, f in zip(d["ids"], flag) if f]
    json.dump(out, open(IDS, "w"), indent=0)
    print({k: len(v) for k, v in out.items()})


def main():
    if "--ids" in sys.argv:
        return ids_from_outputs()
    check = "--check" in sys.argv
    listed = json.load(open(IDS))
    paths = {name: source(name) for name in FILES}          # all three inputs must be there before anything is written
    if not check:
        for name, p in paths.items():
            if os.path.realpath(os.path.join(OUT_DIR, name)) == os.path.realpath(p):
                sys.exit("OUT_DIR is the folder of the evaluation files; choose another one, so that they are not overwritten")
        os.makedirs(OUT_DIR, exist_ok=True)
    for name in FILES:
        affected = []
        out = None if check else open(os.path.join(OUT_DIR, name), "w", encoding="utf-8", newline="\n")
        with open(paths[name], encoding="utf-8", newline="\n") as f:
            for line in f:
                row, changed = correct(name, json.loads(line))
                if changed:
                    affected.append(row["id"])
                if out:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if out:
            out.close()
        same = affected == listed[name]
        print(f"{name}: {len(affected)} rows corrected; identifiers {'equal' if same else 'DIFFER from'} affected_question_ids.json")
        if not same:
            sys.exit(1)


if __name__ == "__main__":
    main()
