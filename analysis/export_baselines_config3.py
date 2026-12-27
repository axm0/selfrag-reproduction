"""Export the per-question outputs of the third baseline configuration (Section 8 and Appendix L) to releasable files.

The third configuration was run with a patched copy of the repository's baseline script
(run/baselines/config3/run_baseline_lm_config3.diff), which also saves the uncut generation of every question. The
result file holds the question, the reference answers, the prompt and the text of the passages; none of these is
redistributed (THIRD_PARTY.md). This script writes one file per run cell (a model, with or without retrieval, on one
evaluation file) to outputs/per_question/baselines/third_configuration/. For every run of the cell it holds

  kept      `generations`     the uncut generated text. The script's kept answer is this text up to its first blank
                              line (analysis/selfrag_baseline_config3_tables.py, cut). A generation that matches a
                              pattern of analysis/identifier_patterns.py is not released: it is replaced by that
                              module's marker, as in the other baseline files, and `withheld` lists the patterns
            `metric_results`  the 0/1 score the patched script saved (the primary rule)
  added     `scores`          the 0/1 vector of every rule of the plan, computed here from the original text and the
                              reference answers (rules: selfrag_baseline_config3_tables.py)
            `words`           words per question of the kept text, of the uncut generation and of the paragraph that
                              check C6 scores, counted on the original text
            `format`          0/1 flags on the shape of the kept text (empty, one class and nothing else, ...)
            `tokens`          prompt tokens, generated tokens and finish reason of every request, from the launcher's log
            `info`            the run's record, with the rented machine's folders written as $BL and $TOOLS and the serial
                              identifiers of its four GPUs written as GPU-E to GPU-H (GPU-A to GPU-D are the machine
                              of the first two configurations)
            `prompt_same_as_larger_file`
                              retrieval runs on the 7,313-question TriviaQA file only: per question, whether the
                              prompt was the same as for that question in the run on the 11,313-question file
            `answers_with_question`, `answers_with_passage_span`
                              how many released generations repeat their own question (20 or more characters), and
                              how many hold 60 or more consecutive characters of the passages in their prompt

and `ids` (question identifiers) and, for retrieval cells, `passage_titles` as in the other baseline files.

Usage (from the repository root):
    python -I analysis/export_baselines_config3.py
Environment: RAW_OUTPUTS (folder holding baselines/runs_config3/<run>/; default raw_outputs; never committed) and
DATA_DIR, as for analysis/export_baselines.py.
Also writes outputs/tables/withheld/baseline_config3_withheld.csv, outputs/logs/baseline_config3_runs_info.txt and
outputs/MANIFEST.sha256.
"""
import csv, gzip, hashlib, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identifier_patterns as ip
import export_baselines as EB
import selfrag_baseline_config3_tables as C3

FOLDER = "third_configuration"
SUFFIX = "_config3"


GPU_IDS = {}


def scrub_info(text):
    """As export_baselines.scrub_info, with the letters E to H for the GPUs of this machine."""
    text = text.replace("/root/bl", "$BL").replace("/root/x", "$TOOLS")
    for u in re.findall(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text):
        if u not in GPU_IDS:
            GPU_IDS[u] = "GPU-" + "EFGH"[len(GPU_IDS)]
        text = text.replace(u, GPU_IDS[u])
    assert "/root/" not in text and not re.search(r"GPU-[0-9a-f]{8}-", text)
    return text


def read_run(run, key, chat):
    folder = os.path.join(EB.RAW, "baselines", "runs_config3", run)
    p = os.path.join(folder, "output.jsonl.gz")
    rows = [json.loads(l) for l in gzip.open(p, "rt", encoding="utf-8") if l.strip()]
    gen = [json.loads(l) for l in gzip.open(os.path.join(folder, "gen.jsonl.gz"), "rt", encoding="utf-8") if l.strip()]
    golds = [r["gold"] for r in EB.eval_rows(key)]
    assert len(rows) == len(gen) == EB.ROWS[key] and [r["golds"] for r in rows] == golds, run
    raws = [r["raw_generation"] for r in rows]
    assert [C3.cut(x) for x in raws] == [r["output_before_postprocessing"] for r in rows], run      # the kept text is the cut of the generation
    scores = C3.rules(key, raws, golds, chat)
    saved = [int(float(r["metric_result"])) for r in rows]
    assert saved == scores["primary"], run                                                         # the saved score is the primary rule
    released, withheld = [], {}
    copied = echoed = 0
    for i, (r, o) in enumerate(zip(rows, raws)):
        out, kinds = ip.apply(o)
        released.append(out)
        if kinds:
            withheld[str(i)] = {"patterns": kinds}
            continue
        par = r.get("paragraph")
        if par and len(o) >= 60:
            copied += any(o[k:k + 60] in par for k in range(len(o) - 59))
        q = r.get("question") or r.get("claim") or ""
        echoed += len(q) >= 20 and q in o
    assert all(ip.withheld(o) == (len(t), len(t.split()), hashlib.sha256(t.encode("utf-8")).hexdigest()) for o, t in zip(released, raws) if o != t)
    assert sum(o != t for o, t in zip(released, raws)) == len(withheld) and not any(ip.kinds(o) for o in released if ip.withheld(o) is None)
    info = scrub_info(open(os.path.join(folder, "info.txt"), encoding="utf-8").read())
    extra = {}
    if key == "tqa7313" and "_ret_" in run:
        # with retrieval the two TriviaQA files give most questions different passages: per question, is the prompt of
        # this run the prompt of the same question in the run on the 11,313-question file? (from the saved prompt hashes)
        big = os.path.join(EB.RAW, "baselines", "runs_config3", run.replace("tqa7313", "tqa11313"), "output.jsonl.gz")
        h = {}
        for l in gzip.open(big, "rt", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                h[r["question"]] = r["prompt_sha256"]
        extra["prompt_same_as_larger_file"] = [int(h[r["question"]] == r["prompt_sha256"]) for r in rows]
    return {**extra, "run": run, "generations": released, "metric_results": saved, "scores": scores, "format": C3.formats(key, raws), "words": C3.word_counts(raws),
            "tokens": {"prompt_tokens": [g["prompt_tokens"] for g in gen], "new_tokens": [g["new_tokens"] for g in gen],
                       "finish_reason": [g["finish_reason"] for g in gen]},
            "withheld": withheld, "raw_sha256": EB.sha256(p), "answers_with_passage_span": str(copied), "answers_with_question": str(echoed), "info": info}


def main():
    src = os.path.join(EB.RAW, "baselines", "runs_config3")
    have = sorted(d for d in os.listdir(src) if not d.startswith("_"))
    cells, used = {}, set()
    for d in have:                                     # the cells and their runs come from the folder names
        m = re.match(r"^(llama2-(?:7b|13b|13b-chat))_(noret|ret)_(popqa|tqa7313|tqa11313|pubhealth|arc)%s(_repeat)?$" % SUFFIX, d)
        assert m, d
        cells.setdefault((m.group(1), m.group(2), m.group(3)), {})["greedy_repeat" if m.group(4) else "greedy"] = d
    per, infos, spans = {}, [], []
    for (model, mode, key), runs in sorted(cells.items()):
        name = "%s_%s_%s" % (model, mode, key)
        obj = {"cell": name, "file": EB.FILES[key], "n": str(EB.ROWS[key]), "ids": [r["id"] for r in EB.eval_rows(key)], "runs": {}}
        if mode == "ret":
            top = 10 if key in EB.OPEN else 5
            obj["passages_in_prompt"] = str(top)
            obj["passage_titles"] = [r["titles"][:top] for r in EB.eval_rows(key)]
        row = per.setdefault("%s/%s.json.gz" % (FOLDER, name), dict(answers=0, withheld=0, **{k: 0 for k in ip.PATTERNS}))
        for label in sorted(runs):
            r = read_run(runs[label], key, model.endswith("chat"))
            obj["runs"][label] = r
            used.add(runs[label])
            infos.append("===== %s\n%s" % (runs[label], r["info"].rstrip("\n")))
            row["answers"] += len(r["generations"])
            row["withheld"] += len(r["withheld"])
            for v in r["withheld"].values():
                for k in v["patterns"]:
                    row[k] += 1
            if mode == "ret":
                spans.append((int(r["answers_with_passage_span"]), len(r["generations"]) - len(r["withheld"])))
        size = EB.write(os.path.join(EB.DEST, FOLDER, name + ".json.gz"), obj)
        t = gzip.open(os.path.join(EB.DEST, FOLDER, name + ".json.gz"), "rt", encoding="utf-8").read()
        assert "/root/" not in t and not re.search(r"GPU-[0-9a-f]{8}-", t)
        for k in ("question", "golds", "answers", "paragraph", "instruction", "ctxs", "claim", "choices", "prompt"):
            assert '"%s":' % k not in t, (name, k)
        print("export %s/%s: %d runs of %d questions, %.1f MB" % (FOLDER, name, len(runs), EB.ROWS[key], size / 1e6), flush=True)
    assert used == set(have)
    names = list(ip.PATTERNS)
    os.makedirs(os.path.join("outputs", "tables", "withheld"), exist_ok=True)
    with open(os.path.join("outputs", "tables", "withheld", "baseline_config3_withheld.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["file", "answers", "withheld"] + names)
        for f in sorted(per):
            wr.writerow([f, per[f]["answers"], per[f]["withheld"]] + [per[f][k] for k in names])
        wr.writerow(["all"] + [sum(v[c] for v in per.values()) for c in ["answers", "withheld"] + names])
    open(os.path.join("outputs", "logs", "baseline_config3_runs_info.txt"), "w", encoding="utf-8").write("\n\n".join(sorted(infos)) + "\n")
    print("runs exported: %d in %d cell files" % (len(used), len(per)))
    print("generations withheld for identifier-like text: %d of %d in %d of %d cell files; by pattern (one can match several): %s"
          % (sum(v["withheld"] for v in per.values()), sum(v["answers"] for v in per.values()), sum(v["withheld"] > 0 for v in per.values()), len(per),
             ", ".join("%s %d" % (k, sum(v[k] for v in per.values())) for k in names)))
    print("released generations that hold a verbatim span of 60 or more characters of the passages in their prompt: %d of %d in %d runs with retrieval"
          % (sum(c for c, _ in spans), sum(n for _, n in spans), len(spans)))
    lines = []
    for root, _, files in sorted(os.walk(os.path.join("outputs", "per_question"))):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            lines.append("%s  %s" % (EB.sha256(p), os.path.relpath(p, "outputs").replace(os.sep, "/")))
    open(os.path.join("outputs", "MANIFEST.sha256"), "w").write("\n".join(lines) + "\n")
    print("wrote outputs/MANIFEST.sha256 (%d files)" % len(lines))


if __name__ == "__main__":
    main()
