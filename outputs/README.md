# Outputs

## Data card

| | |
|---|---|
| Purpose | To let a reader recompute every number of *A Reproducibility Study of Self-RAG* and to inspect, question by question, what the released Self-RAG code and checkpoints returned. |
| Composition | Per-question outputs of 44 short-form Self-RAG runs, 7 ASQA configurations, one 100-question ASQA run of the unmodified released script and 206 baseline runs with three Llama-2 models, 178 of the released baseline script and 28 of a patched copy of it (`per_question/`): question identifier (row position on PubHealth, whose file has none), final answer, the answer and four signals of every passage, saved scores, retrieval-token log-probabilities, 0/1 correctness flags; for ASQA the answers, the per-candidate log and per-question metric values. Saved tables of the analysis scripts (`tables/`). Condensed console logs of the rented-GPU runs (`logs/`). Of the 761,114 baseline answers, 1,795 are released as a marker and not as text ("People" below). |
| How produced | By running the official scripts of `AkariAsai/self-rag` at commit `1fcdc42` (with the patches under `patches/`) on the released 7B and 13B checkpoints and, for four runs, on `RAGLAB/selfrag_llama3-8B`; greedy decoding, one run per configuration; then `analysis/export_outputs.py`, which removes prompts, questions, reference answers and passage text. The baseline runs: the repository's `retrieval_lm/run_baseline_lm.py`, unedited, with `meta-llama/Llama-2-7b-hf`, `Llama-2-13b-hf` and `Llama-2-13b-chat-hf`, sampled at temperature 0.8 with engine seeds 0, 1 and 2; then `analysis/export_baselines.py`. The third baseline configuration: a copy of that script with the patch `run/baselines/config3/run_baseline_lm_config3.diff`, greedy decoding, one run per cell; then `analysis/export_baselines_config3.py`. |
| What is not in it | No field with a question, a reference answer, a prompt or a passage text; no model weight; no file of another project. Text of the evaluation files does occur inside generated answers, because a model can repeat its question and copy from a passage: 25,588 of the 759,319 released baseline answers (17,411 of them uncut generations of the third configuration) and 861 of the 693,619 generated texts of the 44 short-form Self-RAG run files (733 of them in the ten runs of Table 2) contain their own question, and 6,776 of the 422,090 passage answers of those ten runs contain 60 or more characters of their passage ("What remains of the evaluation files" below; `tables/content_counts.txt`). |
| People | No data were collected from people. The files contain model-generated statements about named people from Wikipedia-based benchmarks; some are false, and they are distributed as model outputs, not as facts. The baseline answers, most of them sampled at temperature 0.8, sometimes contain text that looks like a person's contact detail or account: an e-mail address, an IP address, a link to a profile, an account or a chat server, an @handle, a terminal prompt with a user name, the home folder of a named user in a file path. Whether such a string refers to a real person cannot be told from the answer, so no such answer is released as text: 1,795 of the 761,114 baseline answers, in 46 of the 89 cell files, are replaced by a marker that keeps the length of the text and its SHA-256, and their scores stay in the files ("Answers that are withheld" below). The Self-RAG outputs, which are decoded greedily, contain no text that matches these patterns except the handle of Instagram's own account in four candidate answers, which is left in. |
| Licence, per part | Our code and tables: MIT (`LICENSE`). Generated answers: model outputs under the restriction of the Llama 2 and Meta Llama 3 community licences below; spans that quote a Wikipedia passage remain under CC BY-SA (below). Console logs: ours. |
| Do not use it | To improve a large language model other than those the two Llama licences allow; as a source of facts about the people and entities named in the answers; as a copy of the benchmarks (it has no questions or references). |

| Folder | Contents |
|---|---|
| `per_question/` | One file per finished run: the raw output of the run script with prompts and passage text removed (below). `MANIFEST.sha256` in this folder lists the per-question files as exported; `MANIFEST.sha256` at the repository root lists every file under `data/`, `fixes/` and `outputs/` and is what `verify/verify_paper.py` checks. |
| `instruction_runs/` | The runs of Tables G2 and L16 in the same form as `per_question/` ("Runs of Tables G2 and L16" below). They are in a folder of their own, so the counts given on this page for `per_question/` and for the 206 baseline runs do not include them. |
| `tables/final/` | The 15 tables of `analysis/selfrag_final_tables.py` that the paper uses, regenerated on 2026-12-25 from the ten short-form runs of the released checkpoints with retrieval and a separate no-retrieval run for each of them (eight output files: the two TriviaQA no-retrieval runs were made on the 11,313-row file, and the rows of the 7,313-row file are taken from them, written `...#rows4000-` in the `file` column): `reproduction`, `defects`, `ablation`, `ablation_strict`, `multiplicity`, `signal_flatness`, `near_ties`, `noise`, `rule_share`, `rule_curve`, `rule_accuracy`, `model_size`, `retrieval_effect`, `by_index`, `determinism` (CSV, six significant digits). |
| `tables/baselines/` | The four tables of `analysis/selfrag_baseline_tables.py` for Section 8 and Appendix L: `runs.csv` (one row per baseline run), `cells.csv` (one row per cell: accuracy per seed, mean with interval, published value, the rescored variants), `leads.csv` (Self-RAG minus baseline per cell and scoring, with interval) and `batch_check.csv` (batch size 5 against 100). The four tables of `analysis/selfrag_baseline_config3_tables.py` for the third configuration: `config3_cells.csv` (accuracy per cell under the primary rule and every check, with intervals, the published value and the gap), `config3_leads.csv` (Self-RAG minus baseline per cell, checkpoint and rule, with interval and verdict), `config3_movement.csv` (each cell against the same cell of the first two configurations) and `config3_format.csv` (empty kept answers, generated tokens, answers stopped by the token limit, the form of the closed-set answers, mean words per answer of the kept text, the uncut text, the paragraph after an opening line and of Self-RAG's answers). |
| `tables/replication/` | The four tables of `analysis/selfrag_replication_tables.py` for Appendix I (Table I1): `ablation.csv`, `contrasts.csv`, `passage_list_split.csv`, `retrieval.csv`. |
| `tables/instruction_runs/` | The two tables of `analysis/selfrag_instruction_tables.py`: `selfrag_instructions.csv` (Table G2) and `baselines_older_script.csv` (Table L16), each also with digit answer keys mapped to letters. |
| `tables/longform/` | `compare_full948.md` and `compare_full948_13b.md`, the outputs of `analysis/longform/compare_runs.py` for the 7B and the 13B runs (Table 3, Table E4, Appendix E). |
| `tables/fig3c/` | `selfrag_fig3c_published.json` (the values of the original paper's Figure 3c, read from the vector drawing in the arXiv PDF by `analysis/selfrag_fig3c_read.py`) and `selfrag_fig3c_compare.json`, `.md` (Section 7.2, Table E3, Appendix E). |
| `tables/token_position/` | `selfrag_token_position.json`, `.md`: where the reflection tokens stand in the pre-retrieval answers, and the script's test without a threshold with the one-word correction of official issue 40 (Appendix E). |
| `tables/issue4/` | `selfrag_issue4_diff.json`, `.md`: output of `analysis/selfrag_issue4_diff.py` (Section 4.2, Appendix E): the three text metrics, the reflection-token text and the citation marks of the public files linked in official issue 4, and on how many questions our ASQA runs return the same output. Counts and sample identifiers only; the files themselves are not redistributed (`data/ISSUE4_FILES.sha256` has their addresses and checksums). |
| `tables/triviaqa_reference_trace.json`, `.txt` | Output of `analysis/triviaqa_reference_trace.py` (Section 5, Appendix F): the reference lists traced to the original TriviaQA release, the 437 rows with an empty reference with the type of their answer object (identifiers only, no text), and the rescoring. |
| `tables/third_party/` | `third_party_checks.json`, `.txt` (Appendices A and H) and the four Hugging Face file listings the script reads (`hf_listing_*.json`: repository, revision, and per file its path, size, git blob id and LFS SHA-256, as the Hub's API returned them on 2026-12-25; the listing of `RAGLAB/data` is cut down to its `eval_datasets/` folder). |
| `tables/tokenizer/` | `tokenizer_comparison.json`, `.txt`: output of `analysis/selfrag_tokenizer_records.py` (Appendix I): how the tokenizer of the released 7B checkpoint loads on the pinned and on the current stack (library version, class, the special tokens it lists, the ids of the fifteen added tokens) and how many of the 2,200 prompts of the first 200 PopQA questions get the same token ids on both. No token ids and no prompt text. |
| `tables/withheld/baseline_withheld.csv`, `baseline_config3_withheld.csv`, `instruction_runs_withheld.csv` | Written by `analysis/export_baselines.py`, for the third configuration by `analysis/export_baselines_config3.py` and for Table L16 by `analysis/export_instruction_runs.py`: for every baseline cell file the number of answers, the number withheld for identifier-like text and how many of them match each pattern of `analysis/identifier_patterns.py`; the last row has the totals. |
| `tables/content_counts.json`, `.txt` | Output of `analysis/content_counts.py` (needs the evaluation files): how many released texts repeat their own question, and how many passage answers of each Self-RAG run contain 60 or more characters of their passage, separately for passages with and without a retriever identifier. |
| `tables/archive_timestamps.txt` | Output of `analysis/archive_timestamps.py` (Section 3.1, Appendix A). |
| `logs/` | Console logs of the runs on rented GPUs, condensed by `analysis/condense_logs.py` (progress bars dropped, folders written as `$WORK` and `$HOME`): the short-form runs, `baseline_console_logs.txt` (the console log of each of the 178 baseline runs of the first two configurations, one section per run; the console logs of the 28 runs of the third configuration are not here, their records are in `baseline_config3_runs_info.txt`) and `baseline_machine_setup.log` (the setup record of their machine), `longform_*` (ASQA runs and their timeline `longform_status.txt`), `longform13b_*` (the 13B ASQA runs of 2026-12-25 and their status lines), `tqfull13b_*` (the 13B run of the 11,313-row TriviaQA file, five shards), `replication13b_*` (the 13B PubHealth controls: console log and status lines of each run), `extra_controls_*` (the four no-retrieval runs added last, the 13B PubHealth run at another cache size, the unmodified long-form script on 100 questions, the two two-GPU attempts that did not start, whose logs end in the error, and the two runs of run 5c), `instruction_runs_*` (the runs of Tables G2 and L16: records, console logs and the setup log of each machine), and `rented_gpu_*` (setup records with commit, checkpoint snapshots and weight hashes; run status; `rented_gpu_13b_setup.log` is the first of the five machines of 2026-12-25 and has the hashes of both checkpoints). The console logs of the runs on the 16 GB machine were not copied off that machine and are not here. |

Which table of the paper each file is behind: `docs/reproducing.md`, "Commands".

## `per_question/`

Path mirrors the run machines' output folders: `pc_run/out` (16 GB machine, patched script without logging),
`pc_run/out2` (same machine, logging script), `pod_run/out` (rented H100s: both TriviaQA files with both
checkpoints, the 13B checkpoint on the other tasks, the no-retrieval runs for ARC-Challenge and PubHealth, a
40-question cross-hardware check), `pod_run/pod13b_records/smoke` (the first 40 questions of the 13B run of the
7,313-row TriviaQA file, run again on the machines of 2026-12-25), `pod_run/longform` (ASQA, 7B),
`pod_run/longform13b` (ASQA, 13B: `asqa948_13b_base`, released behaviour, and `asqa948_13b_fixb`, special tokens
kept, same layout as `pod_run/longform`), `pod_run/replication13b` (13B on PubHealth, runs of 2026-12-25:
`control_pinned_h100`, `control_pinned_a100`, `control_pinned_l40s` on the pinned stack, `arm2` on the current
stack, `noret` without retrieval), `pod_run/extra_controls` (one rented machine with two H100s, pinned stack, one
process per GPU: `run1_tqa_7b_noret` and `run3_tqa_13b_noret`, the 11,313-row TriviaQA file without retrieval;
`run2_popqa_13b_noret`; `run4_arc_13b_noret`; `run6_pubhealth_13b_defaultmem`, 13B on PubHealth with the memory
fraction not set, 3,733 cache blocks; `run7_asqa100_7b_unmodified`, the released long-form script run unchanged
on the first 100 ASQA questions, output file only because that script writes no per-candidate log; runs 5 and 5b,
the two-GPU attempts that did not start, wrote no output and have only their logs; `run5c_pubhealth_13b_ws2_envyml`
holds the two-GPU run and the one-GPU run of the environment with three packages at the versions of the
repository's `environment.yml`), and `pod_run/replication` (the runs of Appendix I, one rented
H100):

| Folder under `pod_run/replication/` | Runs |
|---|---|
| `control_pinned/out/` | the pinned stack on the second GPU type: `popqa_wgs_7b_pinned`, `pubhealth_7b_pinned` |
| `arm1/out/` | `popqa_longtail_7b`: PopQA with the plain passage list (the TriviaQA half of arm 1 is the two runs in `pod_run/out`, compared on the questions they share) |
| `arm2/out/` | current stack, 7B: `popqa_wgs_7b_new`, `pubhealth_7b_new`; `popqa_wgs_7b_new_rep2` and `pubhealth_7b_new_rep2` (the same two commands run a second time on the same machine: the repeat runs of Section 3.3, which are not bit-identical to the first); `popqa_wgs_7b_new_paraspace` (diagnostic run with one space after the passage marker); `smoke_popqa40_new` and `smoke_popqa40_new_ids` (first 40 PopQA questions with all log-probabilities requested, and with the reflection-token ids only) |
| `arm2/longform_out/`, `arm2/longform_eval/` | `asqa948_new_base`: ASQA on the current stack, released behaviour, with its per-question metric values |
| `arm3/out/` | the other group's checkpoint, `RAGLAB/selfrag_llama3-8B`: `popqa_wgs_llama3`, `pubhealth_llama3` (README command), `popqa_wgs_llama3_always`, `pubhealth_llama3_always` (retrieval forced; these have no pre-retrieval answer and an empty decisions file) |

On the current stack the reflection tokens stay in the generated text, so the answers of the `arm2` runs contain
strings such as `[Relevant]` and `[Utility:5]`. Where the other checkpoint did not retrieve, a row of
`all_results` holds the pre-retrieval answer only.

### Short form

Each `<run>.json` (`.json.gz` above 45 MB) keeps the key layout of the run script's output:

- `preds`, `metric_results`, `metric`, `metric_mean`: final answer and the script's own 0/1 score per question.
  (`golds` and `scores` are fields the script never fills.)
- `all_results[i]`: `no_retrieval` (the pre-retrieval answer) and `retrieval_k` for each passage with the answer
  generated from it (`pred`), the saved selection score (`score`) and, in logged runs, `rel`, `sup`, `use`, `seq`,
  `n_tokens`, `has_sup`, `has_use` and the token probabilities behind them. `ctx` keeps the passage's retriever
  `id`, `title` and retriever `score` where the passage has an id, and is empty otherwise.
- `ids`: question identifiers from the evaluation file (PubHealth has none; row order is the file order).
- `derived`: 0/1 flags computed from the gold answers by `analysis/export_outputs.py` so that the tables can be
  recomputed without the evaluation files: correctness of every passage's answer and of the pre-retrieval answer
  under the released metric and under normalised word-boundary matching, the final answer rescored with empty
  references removed, with one- and two-character aliases removed, with digit keys mapped, and which rows have
  such references. The script's comment block "FLAGS" defines each one. `verify/verify_paper.py` recomputes every
  flag from the evaluation files when `DATA_DIR` is set.
- `_export`: SHA-256 of the raw output and of the evaluation file the flags were computed from.

`<run>.json_decisions.json` (logged runs) holds the first-position log-probabilities of the retrieval tokens and
the run's retrieval decision per question. `pod_run/out/shard_sizes.json` gives the sizes of the five shards each
TriviaQA file was run in; the shard outputs themselves are not duplicated here (the export script checked on the
raw files that each merged file is the concatenation of its shards, row for row).

### Baselines (`per_question/baselines/`)

One file per cell of Tables L1, L2 and L10 of the paper: a model (`llama2-7b`, `llama2-13b`, `llama2-13b-chat`),
without or with retrieval (`noret`, `ret`), on one evaluation file (`popqa`, `tqa7313`, `tqa11313`, `pubhealth`,
`arc`), in one configuration:

| Folder | Cells | What was run |
|---|---|---|
| `readme_configuration/` | 30 | the README's flags, every other setting the script's default (TriviaQA: `--batch_size 100`); seeds 0, 1, 2. The two cells that were checked for determinism also hold `seed0_repeat` (the plain command again, on another GPU) and `seed0_launcher` (the launcher with seed 0) |
| `second_configuration/` | 24 | settings the original paper describes, set by arguments: 50 new tokens and 5 passages on the closed-set tasks, 10 passages on the open-domain files, the script's chat prompt for the chat model; seeds 0, 1, 2 (TriviaQA: 0 and 1) |
| `batch_size_check/` | 8 | PopQA at `--batch_size 100` (six cells, three seeds) and the 7,313-question TriviaQA file at the default batch size (Llama-2 7B, seed 0) |
| `third_configuration/` | 27 | our reading of the original paper's description, with a patched copy of the script: greedy decoding, the paper's closed-set instructions, answer choices in the ARC-Challenge prompt, 10 passages on the open-domain files and 5 on the closed-set files, PubHealth predictions lower-cased, ARC-Challenge predictions matched with the answer candidates; one run per cell (`greedy`), and one cell run twice (`greedy_repeat`). It is not known to be the setup behind the published rows. Its files have other fields: see "Third configuration" below |

Each file of the first three folders is gzip-compressed JSON: `cell`, `file` (the evaluation file), `n`, `ids` (question identifiers, null
where the file has none), and under `runs` one entry per seed with `run` (the run's name), `preds` (the text the
script saved as the answer), `metric_results` (the 0/1 score the script saved), `derived` (0/1 flags computed
from the reference answers at export: `selfrag_path`, the scoring path of the Self-RAG short-form script on the
same text; `case_ignored` and `empty_removed` on PopQA and TriviaQA; `lowercased` on PubHealth; `mapped` on
ARC-Challenge), `raw_sha256` (of the run's output file before export),
`answers_with_passage_span` and `info` (the run's own record: command, seed, GPU, hashes of the script and the
input, model revision, start and end time, exit code). Retrieval cells also hold `passages_in_prompt` and
`passage_titles`: for every question the titles of the passages its prompt held, null where a passage has no
retriever identifier. `selfrag_case_ignored.json.gz` holds the `case_ignored` flag of the six open-domain Self-RAG
runs. Removed: the question, the reference answers, the instruction and the passage text, which the script copies
into its result file. Each run also holds `withheld` (below), `answers_with_passage_span` and
`answers_with_question`: of the 365,927 released answers of the 96 retrieval runs, 23,910 (6.5%) contain a
verbatim span of 60 or more characters of the passages in their prompt (at most 10.5% in one run), and 8,177 of
all 647,199 released answers of these three folders repeat their own question. In the second configuration on the PopQA and
7,313-question TriviaQA files up to five of the ten passages have no retriever identifier; `quoted_passage_titles.csv` names the articles of those that an answer quotes.

#### Third configuration

The 27 files of `third_configuration/` hold, under `runs`, the run `greedy` (and `greedy_repeat` in
`llama2-13b-chat_noret_popqa`, the same job on another GPU: 1,399 of 1,399 generations identical). There is no
file `*_noret_tqa7313`: without retrieval the prompts of the 7,313 TriviaQA questions are the same in both files,
so Tables L10 to L15 read that cell, by question identifier, from the run on the 11,313-question file. A run has

- `generations`: the uncut generated text. The patched script keeps, as its answer, this text up to the first
  blank line (`cut` in `analysis/selfrag_baseline_config3_tables.py`); the first two configurations saved only
  the kept text. A generation that matches a pattern is a marker, as below;
- `metric_results`: the 0/1 score the patched script saved, which is the primary rule;
- `scores`: the 0/1 vector of every rule, computed at export from the original text and the reference answers:
  `primary`, the checks `C1` to `C6` where they apply, and each of them with the two corrections of Section 5
  (`+corr`). The rules are in the docstring and the code of `selfrag_baseline_config3_tables.py`. `C1` to `C4`
  were fixed before the runs. `C5`, on the uncut text, was added after two cells had been seen
  (`run/baselines/config3/PLAN_config3.md`); `C6`, on the paragraph after an opening line that ends with a
  colon, was added after all results were known. Both are post hoc and can favour the baseline, whose answers
  are longer than Self-RAG's; `C6` reads about as much text as the script keeps. The Self-RAG short-form script
  makes no cut at a blank line;
- `words`: words per question of the kept text, of the uncut generation and of the paragraph that `C6` scores;
- `format`: 0/1 flags on the form of the kept text (empty; one class and nothing else; no class; ends with a
  colon; on ARC-Challenge no letter standing alone, and the candidate matching returns B);
- `tokens`: prompt tokens, generated tokens and finish reason of every request, from the launcher's log;
- `prompt_same_as_larger_file` (retrieval runs on the 7,313-question TriviaQA file): whether the prompt was the
  prompt of the same question in the run on the 11,313-question file (770 of 7,313);
- `withheld`, `raw_sha256`, `answers_with_passage_span`, `answers_with_question`, `info` as above.

The two ARC-Challenge cells of `llama2-13b-chat` score 0.4% and 34.1% under the primary rule. They measure the
text handling and not the model's answers: the model opens with a line such as "Sure! Here's the answer:" and a
blank line, the script keeps only that line, and with retrieval the candidate matching reads the capital B of
"Based on" as choice B. On the uncut text the cells score 47.4% and 55.8% (Appendix L of the paper).

Because the text is uncut, these files hold more passage text and more repeated prompts than the others: of the
66,459 released generations of the 15 retrieval runs, 10,712 (16.1%) contain a verbatim span of 60 or more
characters of the passages in their prompt, and 17,411 of the 112,120 released generations repeat their own
question. Over all baseline files: 34,622 of 432,386 released retrieval answers, and 25,588 of 759,319 released
answers.

#### Answers that are withheld

An answer whose text matches one of the patterns of `analysis/identifier_patterns.py` is not released as text. The
patterns are: `name@host` (e-mail addresses and terminal prompts), `@name` (handles), an IP address, a link with a
path to a site of profiles, accounts, posts or chat servers (among them `github.com/<account>`), any other link
whose path names a user or profile, the home folder of a named user in a file path (`/home/name`), and a telephone-like number. They are broad on purpose and also match strings
that are not personal, such as `package@version`; three things are left alone and named in that file (list
numbering that looks like an IP address, which by the rule used also covers the loopback address `127.0.0.1` and
`10.0.0.4`-like strings in three generations of the third configuration; toll-free service numbers; the bare name of a site). In `preds` such an
answer is the marker

    [withheld: identifier-like text; 412 characters; 61 words; sha256 3f1c...]

with the number of characters and words and the SHA-256 of the original text. `metric_results` and every flag
under `derived` were computed from the original text and are unchanged, and `withheld` maps the position of each
such answer to the patterns it matched (and, on PubHealth, to whether the text held a capitalised label, which the
tables need). Two withheld answers have the same marker exactly when their original texts were the same, so the
comparisons between runs still work. In the third configuration the uncut generation is tested and withheld as
a whole, and its position is listed under `withheld`. `tables/withheld/baseline_withheld.csv` and
`baseline_config3_withheld.csv` give the counts per file:

| | First two configurations and batch-size check | Third configuration | All |
|---|---|---|---|
| Baseline answers | 648,550 | 112,564 | 761,114 |
| Withheld | 1,351 (0.2%), in 35 of 62 cell files | 444 (0.4%), in 11 of 27 cell files | 1,795 (0.2%), in 46 of 89 |
| of them with a link to a profile, account, post or chat server | 1,126 | 390 | 1,516 |
| with another link whose path names a user or profile | 110 | 34 | 144 |
| with an @handle | 81 | 27 | 108 |
| with `name@host` (e-mail address or terminal prompt) | 50 | 10 | 60 |
| with the home folder of a named user in a path | 25 | 1 | 26 |
| with an IP address | 5 | 3 | 8 |
| with a telephone-like number | 0 | 5 | 5 |

An answer can match several patterns. `verify/verify_paper.py` recomputes every accuracy from the saved scores, scores each released answer
again from its text when the evaluation files are given (759,319 answers, those of the third configuration
under every rule; the 1,795 withheld ones keep the saved scores), and checks that no released text matches a pattern. The unredacted run outputs are not in this
repository. `python -I analysis/withhold_identifiers.py --check` scans every file under `per_question/` again.

The records of the runs (`info`, and `logs/baseline_runs_info.txt`) are as the run machine wrote them, with two
changes made by `analysis/export_baselines.py`: the machine's two working folders are written `$BL` and `$TOOLS`,
and the serial identifiers of its four GPUs are written `GPU-A` to `GPU-D`. The records of the third
configuration (`logs/baseline_config3_runs_info.txt`, 28 runs) are treated the same way by
`analysis/export_baselines_config3.py`; its machine's GPUs are written `GPU-E` to `GPU-H`.

`logs/baseline_runs_info.txt` repeats the record of all 178 runs of the first two configurations, and
`logs/baseline_first_attempt_stopped_jobs.txt` names the 31 jobs of a first attempt that stopped at start-up and
were run again (Appendix L of the paper). The launcher that sets the engine seed is `run/baselines/bl_launcher.py`;
the scripts and job lists of the runs are beside it, and the package list of the machine is
`env/pip_freeze_baseline_machine.txt`. The third configuration's machine reported the same 133 packages at the
same versions, so no second list is kept; its patch, plan, scripts and job list are in `run/baselines/config3/`.

### Runs of Tables G2 and L16 (`instruction_runs/`)

The plan is `run/instruction_runs/PLAN.md`; the export is `analysis/export_instruction_runs.py`.

- `selfrag/`: five short-form runs in the form described under "Short form", with their decisions files, on the pinned
  stack and one rented H100. `A0_13b_pubhealth_released` is the control with the released instruction; its answers and scores
  equal those of `per_question/pod_run/out/pubhealth_13b.json`. The other four (`A1_13b_pubhealth_paper`,
  `A2_13b_arc_paper`, `A3_7b_pubhealth_paper`, `A4_7b_arc_paper`) use the instructions of the original paper's Table 5
  (`patches/utils_paper_instructions.diff`).
- `baselines/`: six cell files with the fields of the sampled baselines above, seeds 0, 1 and 2 each: ARC-Challenge with
  `run_baseline_lm.py` and `utils.py` of commit `082a201`, unmodified, and the ARC-Challenge instruction of Table 5.

Of the 21,096 baseline answers, 3 match a pattern and are withheld: two with a link to a profile, account, post or chat server
and one with an @handle (`tables/withheld/instruction_runs_withheld.csv`). Of the 10,546 released answers of the retrieval runs, 78 hold
60 or more consecutive characters of the passage in their prompt, and 244 of all 21,093 released answers repeat their
question. The Self-RAG answers of these runs match no pattern, repeat no question and hold no such span.

### Long form (ASQA; four configurations of 948 questions with the 7B model, two with the 13B model)

- `pod_run/longform/out/asqa948_<config>.json`: per question the `sample_id`, the final `output` with its citation
  marks, the cited passage (`docs`: `id`, `title`, retriever `score`) and `intermediate`.
- `pod_run/longform/out/asqa948_<config>.json_log.jsonl`: one line per question with every candidate
  continuation (`nodes`): generated text, reflection tokens with their positions, relevance, support and utility
  probabilities and scores, the final score, passage id, title and rank, finish reason, and the chosen path.
- `pod_run/longform/eval/`: per-question metric values (`.alce_items.json`: length, str_em, str_hit, ROUGE-L;
  `.alce_nli_items.json`: citation recall and precision) and the scoring toolkit's own aggregate (`.score`).

`<config>` is `base` (released behaviour), `fixa` (utility loop corrected), `fixb` (special tokens kept), `fixab`
(both).

### Removed

Every prompt (question text) and every passage text; passage titles where the passage has no retriever id; in
the long-form files also the question, the gold answers, the passage summaries that the evaluation file carries
and the logging copy's stored-prompt field. Gold answer strings are not included anywhere.
`export_outputs.py` asserts that the only free-text fields left are generated answers and passage titles, tests
that no removed passage or prompt survives as a substring (short form: anywhere in the file; long form: outside
the generated text), and finds no e-mail address in the exported tree (the raw PubHealth outputs contain four,
all inside passages).

### What remains of the evaluation files

Answers the model generated, and what they repeat. Counted by `analysis/content_counts.py` with these rules: a
text repeats its question when it contains the whole question (or claim) of 20 or more characters verbatim, and a
passage answer holds a span of its passage when it contains 60 or more consecutive characters of the passage text.

- Questions. 733 of the 466,458 generated texts of the ten Self-RAG runs of Table 2 repeat their question (364 on
  the 7,313-question TriviaQA file, 367 on the 11,313-question file, 2 on PopQA, none on PubHealth and
  ARC-Challenge); 861 of 693,619 over all 44 short-form run files. Of the 759,319 released baseline answers,
  25,588 do (TriviaQA 21,151, PopQA 1,959, PubHealth 1,115, ARC-Challenge 1,363); 17,411 of them are uncut
  generations of the third configuration, and 8,177 are answers of the other baseline files (TriviaQA 6,468,
  PopQA 711, PubHealth 557, ARC-Challenge 441).
- Passages. In the 7B PopQA run 323 of the 13,990 passage answers (2.3%) hold a span of their passage: 144 from
  passages with a retriever identifier and 179 from the web-search passages, which have none. Over the ten runs
  of Table 2 it is 6,776 of 422,090 (3,851 and 2,925); on PubHealth and ARC-Challenge none.
  `tables/content_counts.txt` has every run. In the long-form files, 57 to 68 of the 9,429 removed strings of 40 or more
characters per 7B configuration, and 86 and 83 of about 9,430 in the two 13B configurations, are equal to a span of
generated text: mostly passage summaries and passage extracts that the evaluation file carries (the longest 436 characters).
By the 60-character rule the overlap is larger: of the 948 final answers, 376 to 383 in the 7B configurations and 398 in
the 13B ones share a span with one of their five passages, and 118 to 122 (7B) and 140 to 141 (13B) with an ASQA
reference answer. At most three final answers per run contain a whole reference answer. These are model outputs and
were kept; anyone who needs outputs free of passage text should filter on length of overlap with the passages.

## Terms for model outputs

The answers were generated by `selfrag/selfrag_llama2_7b` and `selfrag/selfrag_llama2_13b`, which are fine-tuned
from Llama 2. Their model cards state the MIT licence; the weights are derivatives of Llama 2 and we treat them
as subject to the Llama 2 Community License Agreement. Under that agreement the Llama Materials, and any output
or results of them, may not be used to improve any other large language model (excluding Llama 2 or derivative
works thereof). Anyone using the files in `per_question/` or `instruction_runs/` should observe that restriction. The weights are not
redistributed here.

The files under `per_question/baselines/` and `instruction_runs/baselines/` were generated by `meta-llama/Llama-2-7b-hf`, `meta-llama/Llama-2-13b-hf`
and `meta-llama/Llama-2-13b-chat-hf`, which are under the same agreement, and the same restriction applies to
them. The agreement was read again on 2026-12-26 (`THIRD_PARTY.md`): its conditions on redistribution (Section
1.b.i to 1.b.iii) name the Llama Materials and derivative works of them, and the only clauses that name outputs
are the restriction above (1.b.v), the disclaimer of warranty (3) and the litigation clause (5.c).

The four runs under `pod_run/replication/arm3/` were generated by `RAGLAB/selfrag_llama3-8B`. That model
repository has no model card and states no licence; its `config.json` names `./model/Meta-Llama-3-8B` as the model
it was fine-tuned from. The Meta Llama 3 Community License (version release date April 18, 2024, read at
`https://dev.meta.ai/llama/llama3/license/` on 2026-12-25) has no general bar on sharing outputs. Its Section
1.b.v says: "You will not use the Llama Materials or any output or results of the Llama Materials to improve any
other large language model (excluding Meta Llama 3 or derivative works thereof)." Its naming and notice duties
(Section 1.b.i and 1.b.iii) fall on those who distribute the Llama Materials, a product or service that uses them, or a model built with them. We read a set of
saved outputs as none of these. Anyone using the `arm3` files should observe the restriction on outputs.

## Attribution for quoted passage text and repeated questions

`per_question/` and `instruction_runs/` are not under the MIT licence of this repository (`NOTICE`).

The questions that some answers repeat come from PopQA (Mallen et al., 2023; source repository under the MIT
licence), TriviaQA (Joshi et al., 2017; its repository states Apache-2.0 for code and data, and the dataset's home
page says that the University of Washington does not own the copyright of the questions), PubHealth (Kotonya and
Toni, 2020; repository under the MIT licence) and ARC-Challenge (Clark et al., 2018; CC BY-SA 4.0,
`https://creativecommons.org/licenses/by-sa/4.0/`). A repeated ARC-Challenge question stays under CC BY-SA 4.0.
Each answer file names its evaluation file, and `ids` names the question.

Generated answers can reproduce text of the passage they were written from (counts above). ASQA answers can also reproduce
text of ASQA reference answers (Stelmakh et al., 2022; repository Apache-2.0, no separate licence stated for the data) and of the
passage summaries and extracts that ALCE added (Gao et al., 2023; repository MIT, none stated for the data).

The passages that carry a retriever identifier are text of English Wikipedia, retrieved by the Self-RAG and ALCE authors. According to the original
paper, those for PopQA come from the December 2020 corpus of the Atlas project (Izacard et al., 2022; `github.com/facebookresearch/atlas`,
which licenses its Wikipedia-derived data under CC BY-SA), and those for the other short-form tasks from a 2018 snapshot. Wikipedia's text is available under the Creative Commons Attribution-ShareAlike License: version 3.0,
`https://creativecommons.org/licenses/by-sa/3.0/`, from 2009, and version 4.0,
`https://creativecommons.org/licenses/by-sa/4.0/`, under the terms of use in force since 7 June 2023, so those
snapshots were published under version 3.0 (`THIRD_PARTY.md`). The article
each such passage comes from is named by the `title` field beside the answer (`ctx.title` in the short-form
files, `ctx_title` in the ASQA logs, `passage_titles` in the baseline files). The answers are otherwise unmodified model output; any span that quotes a
Wikipedia passage is an excerpt and stays under CC BY-SA, which the MIT licence of this repository does not
replace.

The passages without a retriever identifier in the `_w_gs` files were added through a web search. The original paper
(arXiv:2310.11511v1, Appendix B.2) says that it searched English Wikipedia and took the introductory paragraphs of the articles found. We take
these passages to be those paragraphs: of 700 sampled titles, 698 are articles on English Wikipedia today. The date of the text is not
stated, so either version of the licence may apply.
The answer files have no title for them (`title` or `passage_titles` is empty). `quoted_passage_titles.csv` names the article for every such
passage that a released answer quotes: evaluation file, row, question identifier, position in the passage list and title. The article
"Edward Corser" is at `https://en.wikipedia.org/wiki/Edward_Corser`, and so on.

The restriction of the Llama licences above is Meta's condition on model outputs. We do not apply it to the quoted Wikipedia or
ARC-Challenge text itself, which anyone may reuse under CC BY-SA.
