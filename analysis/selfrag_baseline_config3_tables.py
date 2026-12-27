"""Tables of the third baseline configuration (Section 8 and Appendix L), from the released per-question files.

    python -I analysis/selfrag_baseline_config3_tables.py        (from the repository root; needs numpy)

The third configuration is our reading of the original paper's description of its baselines, completed from the
repository's code where the paper is silent: greedy decoding, the closed-set instructions of the paper's Table 5,
answer choices in the ARC-Challenge prompt, ten passages on the open-domain files and five on the closed-set files,
predictions lower-cased on PubHealth and matched with the answer candidates on ARC-Challenge. It is run with a
patched copy of the baseline script (run/baselines/config3/run_baseline_lm_config3.diff). One greedy run per cell.

Reads outputs/per_question/baselines/third_configuration/ (written by analysis/export_baselines_config3.py), the
cell files of the first two configurations and the per-question files of our ten main Self-RAG runs. Writes four
files to outputs/tables/baselines/:

  config3_cells.csv     one row per cell (six rows of the original table, five evaluation files): accuracy under the
                        primary rule and under every check, each with a 95% interval; the published value and the gap
  config3_leads.csv     Self-RAG minus baseline, paired on the questions, per cell, checkpoint and rule
  config3_movement.csv  the cell against the same cell of the first two configurations (mean of their seeds)
  config3_format.csv    per cell: empty answers after the cut, generated tokens, answers stopped by the token limit,
                        and on the closed-set files how many kept answers are one class and nothing else

Rules (the names used in the files; RULES below is the code):
  primary    the patched script's own score. Open-domain: a reference is a substring of the kept text. PubHealth: the
             reference is a substring of the lower-cased kept text. ARC-Challenge: the key is a substring of the output
             of the repository's candidate matching. "Kept text" is the generation up to its first blank line.
  +corr      the same rule after the two corrections of Section 5: empty reference strings removed (TriviaQA), digit
             keys mapped to letters (ARC-Challenge). For a lead, Self-RAG is scored with the same correction.
  C1         ARC-Challenge: the key occurs anywhere in the kept text (the test of the first two configurations)
  C2         ARC-Challenge: the first capital A-D that stands alone in the kept text is the prediction
  C3         PubHealth: the case-sensitive test on the kept text (the test of the first two configurations)
  C4         leading line breaks and spaces removed from the generation before the cut; then the primary rule
  C5         the uncut generation. ARC-Challenge: C2 on it. PubHealth: its first "true" or "false". Open-domain, chat
             model only: the primary test on it. C5 was added after two cells had been seen; C1 to C4 were fixed before
             the runs (run/baselines/config3/PLAN_config3.md). It scores a longer text of the baseline than of
             Self-RAG's answer and can favour the baseline, whose text is longer and sometimes names several candidates.
  C6         open-domain files, chat model only, post hoc as well (added after all results were known):
             the paragraph after an opening line. Leading and trailing white space is removed from the generation
             and it is split at blank lines; if the first paragraph ends with a colon and another follows, the second
             paragraph alone is scored with the primary test, otherwise the first. This reads about as much text as
             the script keeps. The Self-RAG short-form script makes no cut at a blank line: it deletes line breaks.

The per-question 0/1 vector of every rule was computed at export from the original text and is in the cell file
(`scores`), so the tables need no evaluation file; verify/verify_paper.py recomputes the vectors from the released
text when the evaluation files are given. Intervals: as in analysis/selfrag_baseline_tables.py.
"""
import csv, gzip, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FILES = ("popqa", "tqa7313", "tqa11313", "pubhealth", "arc")
OPEN = ("popqa", "tqa7313", "tqa11313")
MODELS = ("llama2-7b", "llama2-13b", "llama2-13b-chat")
MODES = ("noret", "ret")
CONFIG = "third_configuration"
DIGIT2LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}
CHECKS = ("primary", "primary+corr", "C1", "C2", "C3", "C4", "C5", "C6")


# ---------------------------------------------------------------- the rules
def has(text, golds):
    return int(any(g in text for g in golds))


def clean(t):                                             # run_baseline_lm.py, postprocess_output
    t = t.replace("</s>", "")
    return t[1:] if t[:1] == " " else t


def cut(raw):
    """The text the script keeps: up to the first blank line."""
    return clean(raw.split("\n\n")[0])


def candidates(t):                                        # utils.postprocess_answers_closed with choices "A B C D"
    hit = [c for c in "ABCD" if c in t]
    return hit[-1] if hit else t


def lower_label(t):                                       # the same function for task fever, then lower-casing
    return {"SUPPORTS": "true"}.get(t, t).lower()


def first_letter(t):
    m = re.search(r"(?<![A-Za-z0-9])[ABCD](?![A-Za-z0-9])", t)
    return m.group(0) if m else ""


def first_label(t):
    m = re.search(r"true|false", t.lower())
    return m.group(0) if m else ""


def next_paragraph(raw):
    """C6: the first paragraph of the generation, or the second if the first ends with a colon (an opening line)."""
    p = [x for x in re.split(r"\n\s*\n", raw.strip()) if x.strip()]
    if not p:
        return ""
    return p[1] if p[0].strip().endswith(":") and len(p) > 1 else p[0]


def word_counts(raws):
    """Words per question of the kept text, of the uncut generation and of the paragraph that C6 scores."""
    return {"kept": [len(cut(r).split()) for r in raws], "uncut": [len(r.split()) for r in raws],
            "next_paragraph": [len(next_paragraph(r).split()) for r in raws]}


def rules(f, raws, golds, chat):
    """rule name -> list of 0/1, one per question, from the uncut generations and the reference answers."""
    cuts = [cut(r) for r in raws]
    lead = [cut(r.lstrip("\n\r \t")) for r in raws]
    if f in OPEN:
        rule = {"primary": lambda G: [has(t, g) for t, g in zip(cuts, G)], "C4": lambda G: [has(t, g) for t, g in zip(lead, G)]}
        if chat:
            rule["C5"] = lambda G: [has(t, g) for t, g in zip(raws, G)]
            nxt = [next_paragraph(r) for r in raws]
            rule["C6"] = lambda G: [has(t, g) for t, g in zip(nxt, G)]
        fixed = [[g for g in G if g.strip() != ""] for G in golds]
    elif f == "pubhealth":
        rule = {"primary": lambda G: [has(lower_label(t), g) for t, g in zip(cuts, G)], "C3": lambda G: [has(t, g) for t, g in zip(cuts, G)],
                "C4": lambda G: [has(lower_label(t), g) for t, g in zip(lead, G)], "C5": lambda G: [int(first_label(t) == g[0]) for t, g in zip(raws, G)]}
        fixed = None
    else:
        rule = {"primary": lambda G: [has(candidates(t), g) for t, g in zip(cuts, G)], "C1": lambda G: [has(t, g) for t, g in zip(cuts, G)],
                "C2": lambda G: [int(first_letter(t) == g[0]) for t, g in zip(cuts, G)],
                "C4": lambda G: [has(candidates(t), g) for t, g in zip(lead, G)], "C5": lambda G: [int(first_letter(t) == g[0]) for t, g in zip(raws, G)]}
        fixed = [[DIGIT2LETTER.get(g, g) for g in G] for G in golds]
    V = {}
    for k, fn in rule.items():
        V[k] = fn(golds)
        if fixed is not None:
            V[k + "+corr"] = fn(fixed)
    return V


def formats(f, raws):
    """flag name -> list of 0/1, one per question: the shape of the kept text."""
    cuts = [cut(r) for r in raws]
    F = {"empty": [int(not x.strip()) for x in cuts], "empty_generation": [int(not r.strip()) for r in raws]}
    if f == "pubhealth":
        F["one_class"] = [int(re.sub(r"[^a-z]", "", x.lower()) in ("true", "false")) for x in cuts]
        F["no_class"] = [int(not first_label(x)) for x in cuts]
        F["both"] = [int("true" in x.lower() and "false" in x.lower()) for x in cuts]
        F["says_true"] = [int(first_label(r) == "true") for r in raws]
    if f == "arc":
        F["one_class"] = [int(x.strip(" \n().:") in list("ABCD")) for x in cuts]
        F["no_class"] = [int(not any(k in x for k in "ABCD")) for x in cuts]
        F["both"] = [int(sum(k in x for k in "ABCD") > 1) for x in cuts]
        # the two chat cells: a kept text with no answer letter standing alone, and what the candidate matching returns
        F["no_letter_alone"] = [int(first_letter(x) == "") for x in cuts]
        F["matching_returns_B"] = [int(first_letter(x) == "" and candidates(x) == "B") for x in cuts]
        F["opening_line"] = [int(x.rstrip().endswith(":")) for x in cuts]
    if f in OPEN:
        F["opening_line"] = [int(x.rstrip().endswith(":")) for x in cuts]
    return F


# ---------------------------------------------------------------- tables
def main():
    import numpy as np
    import selfrag_baseline_tables as BT

    SRC, DEST = BT.SRC, BT.DEST

    def cell3(m, mode, f):
        """The run of a cell. Without retrieval the prompts of the 7,313 TriviaQA questions are the same in both
        files, so that cell is read, by question identifier, from the run on the 11,313-question file."""
        src = "tqa11313" if (f == "tqa7313" and mode == "noret") else f
        c = BT.cell(CONFIG, "%s_%s_%s" % (m, mode, src))
        r = c["runs"]["greedy"]
        keep = None
        if src != f:
            small = BT.cell(CONFIG, "llama2-7b_ret_tqa7313")["ids"]
            pos = {q: i for i, q in enumerate(c["ids"])}
            assert len(pos) == len(c["ids"]) and len(set(small)) == len(small) == 7313
            keep = [pos[q] for q in small]
        pick = (lambda v: np.array(v, float)) if keep is None else (lambda v: np.array(v, float)[keep])
        return r, pick

    cells, leads, moves, forms = [], [], [], []
    for f in FILES:
        for m in MODELS:
            for mode in MODES:
                r, pick = cell3(m, mode, f)
                S = {k: pick(v) for k, v in r["scores"].items()}
                assert (S["primary"] == pick(r["metric_results"])).all()
                pub = BT.PUBLISHED[(m, mode)][BT.COLUMN[f]]
                names = [k for k in CHECKS + ("C1+corr", "C2+corr", "C4+corr", "C5+corr", "C6+corr") if k in S]
                X, keys = [S[k] for k in names], [("acc", k) for k in names]
                corr = {"tqa7313": "empty_removed", "tqa11313": "empty_removed", "arc": "mapped"}.get(f)
                for size in ("7B", "13B"):
                    for k in names:
                        sr = BT.selfrag(size, f, corr if (k.endswith("+corr") and corr) else "script")
                        X.append(sr - S[k])
                        keys.append((size, k))
                old = {}
                for cfg in ("readme_configuration", "second_configuration"):
                    c = BT.cell(cfg, "%s_%s_%s" % (m, mode, f)) or BT.cell("readme_configuration", "%s_%s_%s" % (m, mode, f))
                    o = BT.vectors(c, "script").mean(axis=0)
                    old[cfg] = dict(acc=100 * float(o.mean()), seeds=len(BT.seeds(c)))
                    X.append(S["primary"] - o)
                    keys.append((cfg, "change"))
                    if f == "pubhealth":
                        same = BT.vectors(c, "lowercased").mean(axis=0)
                        old[cfg]["acc_same_rule"] = 100 * float(same.mean())
                        X.append(S["primary"] - same)
                        keys.append((cfg, "change_same_rule"))
                    if f == "arc":
                        old[cfg]["acc_same_rule"] = old[cfg]["acc"]
                        X.append(S["C1"] - o)
                        keys.append((cfg, "change_same_rule"))
                R = dict(zip(keys, BT.ci_many(X)))
                row = dict(model=m, mode=mode, file=f, n=len(S["primary"]), run=r["run"], published=pub, published_minus_ours=pub - R[("acc", "primary")][0],
                           published_inside=int(R[("acc", "primary")][1] <= pub <= R[("acc", "primary")][2]))
                for k in names:
                    row[k], row[k + "_lo"], row[k + "_hi"] = R[("acc", k)]
                cells.append(row)
                for size in ("7B", "13B"):
                    for k in names:
                        v = R[(size, k)]
                        leads.append(dict(selfrag=size, model=m, mode=mode, file=f, rule=k, lead=v[0], lo=v[1], hi=v[2],
                                          verdict="ahead" if v[1] > 0 else "reversed" if v[2] < 0 else "tie",
                                          published_lead=BT.PUBLISHED_SELFRAG[size][BT.COLUMN[f]] - pub))
                mv = dict(model=m, mode=mode, file=f, config3=R[("acc", "primary")][0])
                for cfg, tag in (("readme_configuration", "readme"), ("second_configuration", "second")):
                    mv[tag], mv[tag + "_seeds"] = old[cfg]["acc"], old[cfg]["seeds"]
                    mv[tag + "_change"], mv[tag + "_change_lo"], mv[tag + "_change_hi"] = R[(cfg, "change")]
                    if (cfg, "change_same_rule") in R:
                        mv[tag + "_same_rule"] = old[cfg]["acc_same_rule"]
                        mv[tag + "_same_rule_change"], mv[tag + "_same_rule_change_lo"], mv[tag + "_same_rule_change_hi"] = R[(cfg, "change_same_rule")]
                moves.append(mv)
                T = r["tokens"]
                fr = dict(model=m, mode=mode, file=f, n=len(S["primary"]), new_tokens_mean=float(pick(T["new_tokens"]).mean()),
                          at_limit_share=100 * float(pick([x == "length" for x in T["finish_reason"]]).mean()),
                          over_context=int(pick([x > 4096 for x in T["prompt_tokens"]]).sum()), no_tokens=int(pick([x == 0 for x in T["new_tokens"]]).sum()))
                for k, v in r["words"].items():
                    fr["words_" + k + "_mean"] = float(pick(v).mean())
                for size in ("7B", "13B"):               # words of Self-RAG's final answer on the same questions
                    d = BT.load_json(os.path.join(BT.PQ, *BT.SELFRAG[(size, f)].split("/")) + ".json")
                    fr["words_selfrag_%s_mean" % size] = float(np.mean([len(p.split()) for p in d["preds"]]))
                for k, v in r["format"].items():
                    fr[k + "_share"], fr[k] = 100 * float(pick(v).mean()), int(pick(v).sum())
                # answers that only the uncut text credits, and how many of their kept texts are an opening line
                if "C5" in S and f in OPEN:
                    only = (S["C5"] == 1) & (S["primary"] == 0)
                    fr["only_uncut_credits"], fr["of_those_opening_line"] = int(only.sum()), int((only & (pick(r["format"]["opening_line"]) == 1)).sum())
                if f == "arc":
                    fr["matching_returns_B_scored_right"] = int(((pick(r["format"]["matching_returns_B"]) == 1) & (S["primary"] == 1)).sum())
                forms.append(fr)
    head = ["model", "mode", "file", "n", "run", "published", "published_minus_ours", "published_inside"]
    for k in CHECKS + ("C1+corr", "C2+corr", "C4+corr", "C5+corr", "C6+corr"):
        head += [k, k + "_lo", k + "_hi"]
    BT.write("config3_cells.csv", head, cells)
    BT.write("config3_leads.csv", ["selfrag", "model", "mode", "file", "rule", "lead", "lo", "hi", "verdict", "published_lead"], leads)
    mh = ["model", "mode", "file", "config3"]
    for tag in ("readme", "second"):
        mh += [tag, tag + "_seeds", tag + "_change", tag + "_change_lo", tag + "_change_hi", tag + "_same_rule", tag + "_same_rule_change",
               tag + "_same_rule_change_lo", tag + "_same_rule_change_hi"]
    BT.write("config3_movement.csv", mh, moves)
    fh = ["model", "mode", "file", "n", "empty", "empty_share", "empty_generation", "new_tokens_mean", "at_limit_share", "no_tokens", "over_context", "one_class",
          "one_class_share", "no_class", "no_class_share", "both", "both_share", "says_true", "says_true_share", "no_letter_alone", "matching_returns_B",
          "matching_returns_B_scored_right", "opening_line", "only_uncut_credits", "of_those_opening_line", "words_kept_mean", "words_uncut_mean",
          "words_next_paragraph_mean", "words_selfrag_7B_mean", "words_selfrag_13B_mean"]
    BT.write("config3_format.csv", fh, forms)
    for k in ("primary", "primary+corr", "C1", "C2", "C4", "C5", "C6"):
        L = [x for x in leads if x["rule"] == k]
        print("leads, %s: %d comparisons, ahead %d, tie %d, reversed %d" % (k, len(L), *[sum(x["verdict"] == v for x in L) for v in ("ahead", "tie", "reversed")]))
    g = [c["published_minus_ours"] for c in cells]
    print("cells: %d; published within 1.0: %d, within 2.0: %d, inside our interval: %d; published minus ours from %+.1f to %+.1f" % (
        len(cells), sum(abs(x) <= 1 for x in g), sum(abs(x) <= 2 for x in g), sum(c["published_inside"] for c in cells), min(g), max(g)))
    c = BT.cell(CONFIG, "llama2-13b-chat_noret_popqa")
    if "greedy_repeat" in c["runs"]:
        a, b = c["runs"]["greedy"], c["runs"]["greedy_repeat"]
        print("repeat on another GPU: %d of %d generations identical, %d of %d scores" % (
            sum(x == y for x, y in zip(a["generations"], b["generations"])), len(a["generations"]),
            sum(x == y for x, y in zip(a["metric_results"], b["metric_results"])), len(a["metric_results"])))


if __name__ == "__main__":
    main()
