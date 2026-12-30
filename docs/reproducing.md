# Reproducing each table and figure

The short version is in the top-level README. This page lists the data and versions we used, which command makes which
table, how long things take and what is missing.

## Data

No dataset, evaluation archive, passage or model weight is in this repository.

- **Evaluation archive.** Every run used `eval_data.zip` from the Hugging Face dataset repository
  `JIM-Zhangxw/eval_self_rag`, revision `6c6824acd43dadd76f8d63f5d087960a3d6534fe`, 156,826,751 bytes, SHA-256
  `66c5e031ba8a53503b7b0af638c9fcbf26d648f0f6ad3c4ffe526b3b0e2ff226`. This is a third-party mirror. The authors'
  own links return 404: the Google Drive link in the official README (file id
  `1TLKhWjez63H4uBtgCxyoyJsZi-IMgnDb`) gave HTTP 404 by every route tried on 2026-12-24 and 2026-12-25, as did the
  other three Drive links in that README, and no official copy of the evaluation data was found on Hugging Face.
  The mirror has therefore not been compared with the authors' file by hash. What supports it, short of a hash:
  an archived copy of the authors' Drive page (Internet Archive, 2024-12-02) shows the same file name and byte
  size, and the members of the zip are dated 2023-10-18, the day the link was added to the README. Per-file
  hashes and row counts: `data/EVAL_FILES.sha256`.

  ```
  export DATA_DIR=data            # any folder; the scripts read $DATA_DIR/selfrag_eval_mirror/eval_data/* (most also read the archive beside it)
  pip install huggingface_hub
  bash run/fetch_eval_archive.sh  # downloads, checks the SHA-256, unpacks
  ```
  Files used: `popqa_longtail_w_gs.jsonl` (1,399), `popqa_longtail.jsonl` (1,399), `triviaqa_test_w_gs.jsonl`
  (7,313), `triviaqa_test.jsonl` (11,313), `health_claims_processed.jsonl` (987), `arc_challenge_processed.jsonl`
  (1,172), `asqa_eval_gtr_top100.json` (948).
- **Checkpoints.** `selfrag/selfrag_llama2_7b`, snapshot `190261383b0779ff66d2f95a73c7ad267d94b820`;
  `selfrag/selfrag_llama2_13b`, snapshot `3d308b05d77bcff0e199b210bece367461173163`. `data/MODEL_FILES.sha256`
  has the SHA-256 of the weight files of both as hashed on the rented machines; they equal the values the Hub
  lists.
  `hf download selfrag/selfrag_llama2_7b --revision 190261383b0779ff66d2f95a73c7ad267d94b820` (older versions of
  `huggingface_hub` name the program `huggingface-cli`)
- **Official code.** `git clone https://github.com/AkariAsai/self-rag && git -C self-rag checkout 1fcdc420e48f50a7d7ab1ece5494221b93252e99`
- **ASQA scoring.** ALCE, `git clone https://github.com/princeton-nlp/ALCE && git -C ALCE checkout 246c476`, with the
  entailment model `google/t5_xxl_true_nli_mixture`.
- **Files of other sources that three analysis scripts read** (not redistributed; each script records the SHA-256 of
  what it read): the original TriviaQA release `triviaqa-unfiltered.tar.gz`
  (`https://nlp.cs.washington.edu/triviaqa/data/triviaqa-unfiltered.tar.gz`, SHA-256
  `7f0c94207fd0a1eb7bba3d52cdfe0735c98de850b9e5aa4e75f2776ef9a531d0`) and, optionally, the TriviaQA copies of DPR,
  KILT and FlashRAG for `analysis/triviaqa_reference_trace.py`; the Hugging Face dataset repositories
  `RAGLAB/raglab-eval_results` (revision `ffec1cf`) and the four first-500 files of `RAGLAB/data` (revision
  `83ec195`) for `analysis/third_party_checks.py`; page 9 of the original paper's arXiv PDF, converted with
  `pdftocairo -svg`, for `analysis/selfrag_fig3c_read.py`.
- **Our own records that are not redistributed.** `analysis/selfrag_tokenizer_records.py` reads the two tokenizer
  records of Appendix I (`tok_old.json`, `tok_new.json`), which hold the token ids of 2,200 prompts with passage
  text. The saved output keeps the records without the ids and the SHA-256 of both files.

## Environment

- **Analysis and verification:** Python 3.12.16; `pip install -r env/requirements.txt` (numpy 2.5.5, scipy 1.18.1,
  matplotlib 3.11.2). The verification kit needs numpy only.
- **Inference:** Python 3.10, vLLM 0.2.6, torch 2.1.2+cu121, transformers 4.36.2, tokenizers 0.15.0, numpy 1.26.4;
  `run/pc_selfrag_setup.sh` then `run/pc_selfrag_model.sh`. The setup script is as it was run: it installs eight
  packages without a pin, clones the default branch and downloads the checkpoint without a revision. To rebuild the
  stack today, install `env/pip_freeze_rented_gpu.txt`, check out the commit and pin the snapshot ("Data" above).
  `env/pip_freeze_rented_gpu.txt` is the full package list
  of the rented GPU machine, which its setup log records as identical to the 16 GB machine's.
- **ASQA scoring:** Python 3.11, torch 2.4.1+cu124, transformers 4.44.2, accelerate 0.34.2
  (`env/pip_freeze_asqa_scoring.txt`).
- **Missing:** the 16 GB machine's own records (`pip_freeze.txt`, `commit.txt`, `model.sha256`, `eval_data.sha256`,
  console logs, status files) were not copied off that machine; the GPU driver and CUDA runtime versions of
  the machines of 2026-12-24 were not recorded; the weight files of the 13B checkpoint were not hashed on the
  machines that produced the first four 13B runs (2026-12-24). They were hashed on the five machines of 2026-12-25
  (`outputs/logs/rented_gpu_13b_setup.log`), where a rerun of the first 40 TriviaQA questions gave outputs identical
  to the earlier run's (`outputs/per_question/pod_run/pod13b_records/smoke/`).

## Commands

All commands run from the repository root. The analysis commands read the released per-question files and need
`DATA_DIR` for the gold answers; the verification kit reads the same files and also runs without
`DATA_DIR`, skipping 64 checks. Table numbers are those of the paper.

| Item of the paper | Command | Saved output |
|---|---|---|
| The numbers of the paper that come from our runs (64 of the 1,317 checks need `DATA_DIR`); every saved table against a recomputation; file integrity | `python verify/verify_paper.py` | `verify/README.md` |
| Table 2, Figure 1 (short-form reproduction) | `python -I analysis/selfrag_final_tables.py` | `outputs/tables/final/reproduction.csv` |
| Table 4, Table F1 (scoring corrections) | same run | `defects.csv` |
| Tables C1 and C2, Figure 2 (selection rules) | same run | `ablation.csv`; under the stricter metric `ablation_strict.csv`; `by_index.csv` |
| Table C3 and the wider family (multiplicity) | same run | `multiplicity.csv` |
| Table D1 (near-ties, noise); the near-ties of the rule without the sequence score, Section 6 | same run | `near_ties.csv`, `signal_flatness.csv`, `noise.csv` |
| Tables E1 and E2, Figure 3 (retrieval rule) | same run | `rule_share.csv`, `rule_accuracy.csv`, `rule_curve.csv` |
| Appendices C and I (logged against unlogged runs, model size, effect of retrieval: Table C4) | same run | `determinism.csv`, `model_size.csv`, `retrieval_effect.csv` |
| Table 5 (README and second configuration) and L1 to L8, Section 8, Appendix L (the Llama-2 baselines) | `python -I analysis/selfrag_baseline_tables.py` (reads `outputs/per_question/baselines/`, written by `analysis/export_baselines.py` from the raw run folders) | `outputs/tables/baselines/` (`runs.csv`, `cells.csv`, `leads.csv`, `batch_check.csv`) |
| Table 5 (third configuration) and L10 to L15, Section 8, Appendix L | `python -I analysis/selfrag_baseline_config3_tables.py` (reads `outputs/per_question/baselines/third_configuration/`, written by `analysis/export_baselines_config3.py`, the cell files of the first two configurations and the Self-RAG runs; no evaluation file needed) | `outputs/tables/baselines/` (`config3_cells.csv`, `config3_leads.csv`, `config3_movement.csv`, `config3_format.csv`) |
| Table I1, Appendix I (the three changed setups) | `python -I analysis/selfrag_replication_tables.py` | `outputs/tables/replication/` (`ablation.csv`, `contrasts.csv`, `passage_list_split.csv`, `retrieval.csv`) |
| Table E3, Figure 3, Section 7.2, Appendix E (the original Figure 3c against the two rules) | `pdftocairo -svg -f 9 -l 9 2310.11511.pdf p9.svg`, `python -I analysis/selfrag_fig3c_read.py p9.svg outputs/tables/fig3c/selfrag_fig3c_published.json`, then `python -I analysis/selfrag_fig3c_compare.py` | `outputs/tables/fig3c/` |
| Appendix E (position of the reflection tokens; the test without a threshold) | `python -I analysis/selfrag_token_position.py` | `outputs/tables/token_position/` |
| Section 4.2, Appendix E (the public files linked in official issue 4) | `DATA_DIR=... python -I analysis/selfrag_issue4_diff.py` (the three files named in `data/ISSUE4_FILES.sha256` under `$DATA_DIR/issue4_diff/`; two of them are written from the saved page by the same command with `--extract`, which only extracts) | `outputs/tables/issue4/` |
| `outputs/README.md`, data card (questions and passage spans inside released answers) | `DATA_DIR=... python -I analysis/content_counts.py` | `outputs/tables/content_counts.json`, `.txt` |
| `outputs/README.md`, attribution (articles of quoted passages without a title field) | `DATA_DIR=... python -I analysis/quoted_passage_titles.py` | `outputs/quoted_passage_titles.csv` |
| `outputs/README.md`, answers that are withheld | written by `analysis/export_baselines.py` and `analysis/export_baselines_config3.py`; `python -I analysis/withhold_identifiers.py --check` scans every released text again | `outputs/tables/withheld/baseline_withheld.csv`, `baseline_config3_withheld.csv` |
| Tables J1 to J3, Sections 3.4 and 4.1 (verdicts at other tolerances) | computed by `python verify/verify_paper.py` from the released runs (group "verdicts at other tolerances"); Figure 1 draws the three bands | |
| Section 3.3, Appendix I (repeat runs on current libraries) | computed by the kit from `outputs/per_question/pod_run/replication/arm2/out/*_rep2.json` | |
| Appendix I (special tokens listed by the tokenizer on the two stacks; prompts with different token ids) | `python -I analysis/selfrag_tokenizer_records.py tok_old.json tok_new.json` (the two records are made on a GPU machine by `analysis/tokenizer/tok_check.py`, once in each environment) | `outputs/tables/tokenizer/` |
| Section 5, Appendix F (origin of the empty references; units as references) | `TRIVIAQA_TAR=... DATA_DIR=... python -I analysis/triviaqa_reference_trace.py` | `outputs/tables/triviaqa_reference_trace.json`, `.txt` |
| Appendices A and H (copies of the files elsewhere; RAGLAB's first-500 files and released runs) | `DATA_DIR=... RAGLAB_DATA=... RAGLAB_RESULTS=... python -I analysis/third_party_checks.py` | `outputs/tables/third_party/` (with the four file listings it reads) |
| Table 3 (the 7B rows), Table E4 (ASQA) | `python -I analysis/longform/compare_runs.py outputs/per_question/pod_run/longform asqa948_base asqa948_fixa asqa948_fixb asqa948_fixab > outputs/tables/longform/compare_full948.md` (the script prints the table) | `outputs/tables/longform/compare_full948.md` |
| Table 3 (the 13B rows), Appendix E | `python -I analysis/longform/compare_runs.py outputs/per_question/pod_run/longform13b asqa948_13b_base asqa948_13b_fixb > outputs/tables/longform/compare_full948_13b.md` | `outputs/tables/longform/compare_full948_13b.md` |
| Section 3.1 and Appendix A, time stamps inside the archive | `DATA_DIR=... python -I analysis/archive_timestamps.py` | `outputs/tables/archive_timestamps.txt` |
| Figures 1 to 3 | `python -I figures/make_figures.py` (after the tables run) | `figures/fig1_reproduction`, `fig2_selection_rules`, `fig3_retrieval_rule` (PDF and PNG) |
| Table 1 | summary of the rows above | |
| Table G1, Appendix G | code read at commit `1fcdc42` (`code_behaviours.md`); the measured effects are checked by the kit | |
| Tables G2 and L16 (the original paper's instructions; the baseline script of commit `082a201`) | `python -I analysis/selfrag_instruction_tables.py` (reads `outputs/instruction_runs/`, written by `RAW_OUTPUTS=... DATA_DIR=... python -I analysis/export_instruction_runs.py`, and the runs they are compared with) | `outputs/tables/instruction_runs/` (`selfrag_instructions.csv`, `baselines_older_script.csv`) |
| Appendix B | `run/pc_selfrag_run.sh`, `run/pc_selfrag_run2.sh`, `run/longform/lf_run.sh` | |
| Corrected reference lists | `python -I fixes/make_corrected_references.py` | `corrected/` (local, not for redistribution) |
| Per-question files from raw outputs | `RAW_OUTPUTS=... python -I analysis/export_outputs.py`, `RAW_OUTPUTS=... python -I analysis/condense_logs.py`, then `python verify/make_manifest.py` | `outputs/per_question/`, `outputs/logs/`, `MANIFEST.sha256` |
| The GPU runs, short form | `run/apply_patches.sh self-rag`, `run/pc_selfrag_run.sh full`, `run/pc_selfrag_run2.sh` | raw outputs (not released) |
| The GPU runs, ASQA | `run/longform/lf_queue.sh`, `lf_ext2.sh`, `lf_ext3.sh`, then `analysis/longform/merge_base.py`, `run/longform/finish_cfg.sh`, `run/longform/nli_run.sh` | raw outputs (not released) |

`selfrag_final_tables.py` writes the 15 tables the paper uses. With `ALL_TABLES=1` it also writes further
tables that the paper does not use (`contrasts`, `defect_contrasts`, `reconstruction`, `closed_structure`, `signal_stats`, further
metric variants, the noise test for the closed-set runs, `results.json`); those are not kept here. To
write elsewhere, `selfrag_final_tables.py`, `selfrag_replication_tables.py`, `content_counts.py`,
`triviaqa_reference_trace.py`, `third_party_checks.py` and `fixes/make_corrected_references.py` take
`OUT_DIR=/some/folder`; `selfrag_fig3c_compare.py`, `selfrag_token_position.py` and `selfrag_issue4_diff.py` take
the output location as an argument (see the head of each script); `figures/make_figures.py` takes `FIG_DIR`;
`selfrag_baseline_tables.py` always writes to `outputs/tables/baselines/`. Which per-question file is behind a
row is in the table itself: column `file` of `reproduction.csv`, `ablation.csv` and `defects.csv`, `with_file` and
`without_file` of `retrieval_effect.csv` (Table C4), `file_7b` and `file_13b` of `model_size.csv`, `run` of the
replication tables and of `baselines/runs.csv`; the other tables name dataset and model, which
`DATASETS` at the head of `selfrag_final_tables.py` maps to files.

## Runtime and hardware

| Step | Hardware | Time |
|---|---|---|
| `verify/verify_paper.py` | laptop (Apple M4 Max), one core, no GPU | about 60 seconds; three to five minutes with `DATA_DIR` |
| `selfrag_final_tables.py`; `selfrag_replication_tables.py` | same | 30 seconds; 30 seconds |
| `figures/make_figures.py`; `longform/compare_runs.py`; the other analysis scripts | same | seconds each (`triviaqa_reference_trace.py`: half a minute) |
| 7B runs on PopQA, PubHealth, ARC-Challenge | one NVIDIA RTX 4060 Ti 16 GB, WSL2 Ubuntu 24.04 | not recorded |
| 13B, no-retrieval and TriviaQA runs | rented NVIDIA H100 80 GB | 7 to 29 minutes per 13B or no-retrieval run; each TriviaQA file in five shards of roughly half an hour, several at once (the 13B run of the 11,313-row file: five machines, 36 to 41 minutes per shard) |
| The 178 baseline runs of the first two configurations (three Llama-2 models, Section 8) | one rented machine with four NVIDIA A100 80 GB, one process per GPU | 25.1 hours of run time in all, 0.9 to 70.5 minutes per run (`outputs/logs/baseline_runs_info.txt`) |
| The 28 runs of the third configuration | a second rental of the same type, one process per GPU | 6.3 hours of run time in all, 0.6 to 74.7 minutes per run (`outputs/logs/baseline_config3_runs_info.txt`) |
| The five runs of Table G2; the 18 runs of Table L16 | one rented NVIDIA H100 80 GB; one rented NVIDIA A100 80 GB; one run at a time | 2.6 to 4.7 minutes per run; 1.4 to 2.9 minutes per run (`outputs/logs/instruction_runs_info.txt`) |
| ASQA, four 7B configurations of 948 questions, and scoring | rented NVIDIA H100 80 GB | 64 minutes of GPU time with up to four processes at once (`outputs/logs/longform_status.txt`) |
| ASQA, two 13B configurations, and scoring | rented NVIDIA H100 80 GB, one process per GPU | 13 minutes per half of 474 questions (`outputs/logs/longform13b_status_pod*.txt`); scoring 3 minutes |
| The runs of Appendix I | one rented NVIDIA H100 80 GB, shared by up to four processes | about 100 minutes of wall-clock time in all |
| 13B on PubHealth, controls (Appendix I) | rented H100 80 GB, A100 80 GB, L40S 48 GB, one process per GPU | 4, 7 and 9 minutes per pinned run; 3.5 minutes on the current stack; 2 minutes without retrieval (`outputs/logs/replication13b_*_status.txt`) |

## What is missing or not checked

- **Evaluation archive from a mirror**, not compared with the authors' copy by hash (above).
- **The inference environment of the 16 GB machine is known only through the rented machine's record.** The
  setup script clones the default branch and records its head, which was the commit above; check out that commit.
- **No run script for the short-form runs on the rented GPUs** (13B, no-retrieval on ARC-Challenge and PubHealth,
  the TriviaQA files in shards, the 40-question checks) is in this repository. Their flags are those of
  `run/pc_selfrag_run2.sh` (Appendix B of the paper); their condensed logs and outputs are here. The memory
  fraction of the runs of 2026-12-24 was not recorded in their logs. The 13B runs of 2026-12-25 used 0.42 (written
  in the status lines of the ASQA runs; for the TriviaQA run it is in the run script, which is not here); their
  engine logs report the same number of cache blocks, 619, as the earlier 13B TriviaQA logs.
- **Long form.** The baseline is the logging copy with both switches off. The official file was run unchanged on
  the first 100 ASQA questions only (`outputs/per_question/pod_run/extra_controls/run7_asqa100_7b_unmodified/`);
  its 100 outputs equal the copy's, which the kit checks. The official `run_long_form_static.py` was fetched again from the repository at the pinned commit on
  2026-12-25; it is byte-identical to the copy the diffs were made from, and all four long-form diffs apply to it
  (`patches/README.md`). The scoring scripts and the run queues were converted but not re-run.
  Only the 948-question runs are exported. The 13B ASQA runs (released behaviour and tokens kept; no utility-loop
  variant) ran as two halves of 474 questions on separate machines; their queue scripts are not here.
- **13B on PubHealth, controls.** Five runs of 2026-12-25 (`outputs/per_question/pod_run/replication13b/`): the
  pinned stack on another H100, an A100 and an L40S, the current stack on an H100, and a no-retrieval run. The
  memory fraction was set per card so that the engine reported the 295 cache blocks of the original run; the
  fractions are in the status lines. Their run scripts and package lists are not here. No second current-stack
  run was made for the 13B checkpoint. A sixth control ran with the memory fraction not set (3,733 cache blocks,
  `outputs/per_question/pod_run/extra_controls/run6_pubhealth_13b_defaultmem/`).
- **The two-GPU run is not on the pinned package list.** Two attempts with `--world_size 2` stopped at
  `ImportError: Ray is not installed` (`outputs/logs/extra_controls_pubhealth_13b_ws2.log`,
  `..._ws2_ray290.log`). The third ran after three packages were set to the versions the repository's
  `environment.yml` names (`env/pip_freeze_two_gpu_run_envyml.txt`); the same environment on one GPU is
  bit-identical to the pinned run (`outputs/per_question/pod_run/extra_controls/run5c_pubhealth_13b_ws2_envyml/`).
  It was run once, on two 80 GB cards. See Appendix I of the paper.
- **TriviaQA without retrieval was run on the 11,313-row file only.** The 7,313 questions of the `_w_gs` file are
  rows 4000 to 11312 of that file with the same identifiers and reference answers, and a no-retrieval run reads no
  passage, so their no-retrieval answers are taken from the same runs.
- **Appendix I runs.** Their per-question outputs are here, `analysis/selfrag_replication_tables.py` makes their
  tables and the kit checks every number the paper takes from them. The scripts as changed for the current stack
  are here as two diffs against the logging copies (`patches/`), with the package list of that environment
  (`env/pip_freeze_current_stack.txt`) and the tokenizer records without token ids
  (`outputs/tables/tokenizer/`). Not here: the run queues of that machine, its console logs, the failed starts,
  the token ids behind the tokenizer comparison. The two current-stack runs that repeat the PopQA and PubHealth commands on the same machine are here (`*_rep2`); they are not bit-identical to the first runs (Section 3.3 of the paper). The other group's checkpoint, `RAGLAB/selfrag_llama3-8B`, has no model
  card (`THIRD_PARTY.md`).
- **Five analyses need files that are not redistributed** (the original TriviaQA release, RAGLAB's files, the
  original paper's PDF, the token ids of the tokenizer comparison, the public files linked in official issue 4). Their scripts and saved outputs are here. The kit compares those outputs with the
  paper and recomputes the parts the released runs allow; it cannot recompute the rest.
- **Not recomputed by the verification kit:** the code readings, the repository history and the tracker entries
  (read from the official repository; `code_behaviours.md` and the paper give commit ids and dates), numbers
  quoted from other papers, and the original paper's numbers, which are typed in
  (`verify/README.md`).
- **1,795 of the 761,114 baseline answers are not released as text**, because their text looks like a person's
  contact detail or account. Their scores are kept, so every number is still recomputed; their text cannot be
  read or rescored from this repository (`outputs/README.md`, "Answers that are withheld"). The same holds for 3 of the
  21,096 answers of Table L16.
- **The runs of Tables G2 and L16.** Their outputs, records, condensed console logs, setup logs, plan and patch are here.
  The scripts that started them on the rented machines are not; the command of every run is in its record
  (`outputs/logs/instruction_runs_info.txt`), and the package list was `env/pip_freeze_rented_gpu.txt` plus `backoff` 2.2.1. The
  7B run on ARC-Challenge has no control with the released instruction on the same GPU type (Appendix G of the paper).
- **The baseline runs.** The record of every run, the condensed console logs of the 178 runs of the first two
  configurations, the scripts, the job lists and the package list of the machine are here. The script that downloaded the gated Llama-2 weights with the
  runner's own access token is not, and the scripts were not run again with their folders written as variables.

## What the released files cannot reproduce

`analysis/selfrag_final_tables.py` reads `.json.gz` and runs on the released files. Three of its checks need
prompts, shard outputs or a partial run, which are not released, and return "not checked" there: that every prompt
contains its question, that the prompts of the logged and unlogged runs are identical, and that each merged
TriviaQA file equals its shards row by row (the shard accuracies are computed from the merged file and the
recorded shard sizes). With the raw outputs all three pass.
