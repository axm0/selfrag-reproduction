"""Export the runs of Tables G2 and L16 to releasable per-question files, in the form of the other runs.

    Table G2   four closed-set Self-RAG runs with the instructions of the original paper's Table 5 in place of the released
               ones (patches/utils_paper_instructions.diff), and a control with the released instruction
    Table L16  18 ARC-Challenge runs (three Llama-2 models, without and with retrieval, seeds 0 to 2) of the baseline script
               and its helper file as they stood at commit 082a201, unmodified

The Self-RAG runs go through export() of analysis/export_outputs.py: prompts and passage text are removed, and the flags,
the question identifiers and the decisions file are written as there. A baseline cell file has the fields that
analysis/export_baselines.py writes, and an answer that matches a pattern of analysis/identifier_patterns.py is replaced
by that module's marker. The files are in a folder of their own, because the counts that the paper and outputs/README.md
give for outputs/per_question/ are those of the earlier runs.

Usage (from the repository root):
    python -I analysis/export_instruction_runs.py
Environment:
    RAW_OUTPUTS  folder holding instruction_runs/{runs_A,runs_B,logs,records} (default: raw_outputs; never committed)
    DATA_DIR     as for analysis/export_baselines.py
Writes outputs/instruction_runs/selfrag/ and baselines/, outputs/tables/withheld/instruction_runs_withheld.csv and
outputs/logs/instruction_runs_{info.txt,console_logs.txt,selfrag_setup.log,baseline_setup.log}. Run
verify/make_manifest.py afterwards.
"""
import csv, gzip, hashlib, json, os, re, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identifier_patterns as ip
import export_baselines as EB
import export_outputs as EO

SRC = os.path.join(EB.RAW, "instruction_runs")
DEST = os.path.join("outputs", "instruction_runs")
LOGS = os.path.join("outputs", "logs")
SELFRAG = [("A0_13b_pubhealth_released", "fever"), ("A1_13b_pubhealth_paper", "fever"), ("A2_13b_arc_paper", "arc_c"),
           ("A3_7b_pubhealth_paper", "fever"), ("A4_7b_arc_paper", "arc_c")]
EVAL = {"fever": ("health_claims_processed.jsonl", 987), "arc_c": ("arc_challenge_processed.jsonl", 1172)}


def scrub(text):
    """The rented machines' folders as $BL and $TOOLS; no address, identifier or absolute home path may be left."""
    for home in ("/root", "$HOME"):
        text = text.replace(home + "/bl", "$BL").replace(home + "/x", "$TOOLS")
    text = re.sub(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}|<gpu id>", "GPU-(serial identifier removed)", text)
    assert not re.search(r"/(?:root|home|Users|mnt)/|GPU-[0-9a-f]{8}-|hf_[A-Za-z0-9]{20}|<ip>|\d{1,3}(?:\.\d{1,3}){3}|@[A-Za-z]", text)
    return text


def read(*path):
    return open(os.path.join(SRC, *path), encoding="utf-8").read()


def generated(o):
    """Every generated text of an exported Self-RAG run."""
    yield from o["preds"]
    for q in o["all_results"]:
        for v in q.values():
            yield v["pred"] if isinstance(v, dict) else v


def export_selfrag():
    EO.DEST = DEST
    with tempfile.TemporaryDirectory() as tmp:            # export() reads the unpacked output of the run script
        EO.RAW = tmp
        os.makedirs(os.path.join(tmp, "selfrag"))
        for run, task in SELFRAG:
            dst = os.path.join(tmp, "selfrag", run + ".json")
            open(dst, "wb").write(gzip.open(os.path.join(SRC, "runs_A", run + ".json.gz"), "rb").read())
            open(dst + "_decisions.json", "w").write(read("runs_A", run + ".json_decisions.json"))
            assert EO.export("selfrag/%s.json" % run, EVAL[task][0], task, EVAL[task][1]) == 0, run
            texts = list(generated(json.load(open(os.path.join(DEST, "selfrag", run + ".json"), encoding="utf-8"))))
            hits = sum(1 for t in texts if t and ip.kinds(t))
            print("  %s: %d generated texts, %d match a pattern" % (run, len(texts), hits))
            assert hits == 0, run


def read_run(run):
    p = os.path.join(SRC, "runs_B", run, "output.jsonl.gz")
    rows = [json.loads(l) for l in gzip.open(p, "rt", encoding="utf-8")]
    golds = [r["gold"] for r in EB.eval_rows("arc")]
    assert [r["golds"] for r in rows] == golds and [r["id"] for r in rows] == [r["id"] for r in EB.eval_rows("arc")], run
    texts = [r["output"] for r in rows]
    saved = [int(r["metric_result"]) for r in rows]
    assert saved == [r["metric_result"] for r in rows] == [EB.script_score(o, G, True) for o, G in zip(texts, golds)], run
    released, withheld, copied, echoed = [], {}, 0, 0
    for i, (r, o) in enumerate(zip(rows, texts)):
        out, kinds = ip.apply(o)
        released.append(out)
        if kinds:
            withheld[str(i)] = {"patterns": kinds}
            continue
        par = r.get("paragraph")
        copied += bool(par) and len(o) >= 60 and any(o[k:k + 60] in par for k in range(len(o) - 59))
        echoed += len(r["question"]) >= 20 and r["question"] in o
    return {"run": run, "preds": released, "metric_results": saved, "derived": EB.derive(texts, golds, "arc"), "withheld": withheld,
            "raw_sha256": EB.sha256(p), "answers_with_passage_span": str(copied), "answers_with_question": str(echoed),
            "info": scrub(read("logs", "B", run + ".info.txt"))}


def export_baselines():
    table, names = [], list(ip.PATTERNS)
    for m in EB.MODELS:
        for mode in EB.MODES:
            name = "%s_%s_arc" % (m, mode)
            obj = {"cell": name, "file": EB.FILES["arc"], "n": str(EB.ROWS["arc"]), "ids": [r["id"] for r in EB.eval_rows("arc")], "runs": {}}
            if mode == "ret":
                obj["passages_in_prompt"] = "1"
                obj["passage_titles"] = [r["titles"][:1] for r in EB.eval_rows("arc")]
            for k in range(3):
                obj["runs"]["seed%d" % k] = read_run("%s_old_seed%d" % (name, k))
            path = os.path.join(DEST, "baselines", name + ".json.gz")
            size = EB.write(path, obj)
            t = gzip.open(path, "rt", encoding="utf-8").read()
            for key in ("question", "golds", "answers", "answerKey", "paragraph", "instruction", "ctxs", "choices"):
                assert '"%s":' % key not in t, (name, key)
            R = obj["runs"].values()
            row = [len(r["preds"]) for r in R], [len(r["withheld"]) for r in R]
            table.append(["baselines/%s.json.gz" % name] + [sum(x) for x in row] + [sum(k in v["patterns"] for r in R for v in r["withheld"].values()) for k in names])
            print("export baselines/%s: 3 runs, %d bytes; answers withheld %d; answers with a span of their passage %d, with their question %d"
                  % (name, size, table[-1][2], sum(int(r["answers_with_passage_span"]) for r in R), sum(int(r["answers_with_question"]) for r in R)))
    table.append(["all"] + [sum(r[k] for r in table) for k in range(1, len(names) + 3)])
    with open(os.path.join("outputs", "tables", "withheld", "instruction_runs_withheld.csv"), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows([["file", "answers", "withheld"] + names] + table)
    print("withheld:", dict(zip(["answers", "withheld"] + names, table[-1][1:])))


def export_logs():
    runs = [("A", r) for r, _ in SELFRAG] + [("B", "%s_%s_arc_old_seed%d" % (m, mode, k)) for m in EB.MODELS for mode in EB.MODES for k in range(3)]
    for ext, name in ((".info.txt", "instruction_runs_info.txt"), (".log", "instruction_runs_console_logs.txt")):
        text = "\n\n".join("===== %s\n%s" % (r, scrub(read("logs", f, r + ext)).rstrip("\n")) for f, r in runs) + "\n"
        open(os.path.join(LOGS, name), "w", encoding="utf-8").write(text)
    open(os.path.join(LOGS, "instruction_runs_selfrag_setup.log"), "w", encoding="utf-8").write(scrub(read("records", "A", "setup.log")))
    open(os.path.join(LOGS, "instruction_runs_baseline_setup.log"), "w", encoding="utf-8").write(
        scrub(read("records", "B", "setup.log") + read("records", "B", "weights_check.txt")))
    print("logs of %d runs" % len(runs))


if __name__ == "__main__":
    export_selfrag()
    export_baselines()
    export_logs()
