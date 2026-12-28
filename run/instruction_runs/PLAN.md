> Note added for this repository. This is the plan of the runs of Tables G2 and L16 as it was written; only the budget in
> its second paragraph was taken out. That it was written before the machines were rented is our own record. File names in it
> refer to our working folders: `stage/utils_paper_instructions.diff` is `patches/utils_paper_instructions.diff`,
> `bl_launcher.py` is `run/baselines/bl_launcher.py`, and the dry run and the scripts of the rented machines are not
> included. The command of every run is in `outputs/logs/instruction_runs_info.txt`. The tables are made by
> `analysis/selfrag_instruction_tables.py`.

# Plan: two instruction experiments (written 2026-12-28, before any pod was created)

No cell is added after results are seen. Every cell below is reported
whatever it shows. A run that crashes is repeated unchanged once and both attempts are reported.

## Experiment A: Self-RAG with the original paper's instructions
Question: do the closed-set numbers, above all 13B on PubHealth (ours 76.4, published 74.5), depend on the shorter
instructions in the released short-form script?

Code: AkariAsai/self-rag at 1fcdc420e48f50a7d7ab1ece5494221b93252e99, our `run_short_form_logged.py` (SHA-256
42e6d5ec...). In a second checkout, two values of `TASK_INST` in `retrieval_lm/utils.py` are replaced and nothing else
(`stage/utils_paper_instructions.diff`). The strings come from Table 5 of the original paper (arXiv 2310.11511v1, p. 23),
with typographic quotes written as straight quotes; they are byte-identical to those of our third baseline configuration.

| Task | Released string | String used here |
|---|---|---|
| `fever` (PubHealth) | Is the following statement correct or not? Say true if it's correct; otherwise say false. | Is the following statement correct or not? Say true if it's correct; otherwise, say false. Don't capitalize or add periods, just say "true" or "false". |
| `arc_c` | Given four answer candidates, A, B, C and D, choose the best answer choice. | Given four answer candidates, A, B, C and D, choose the best answer choice. Please answer with the capitalized alphabet only, without adding any extra phrase or period. |

The layout around the string (`## Input:` / `### Input:`, choices) is unchanged. Greedy (the script's setting), pinned stack
(vLLM 0.2.6, torch 2.1.2, transformers 4.36.2), one H100 80 GB (the GPU type of the 13B runs in Table 2), one process.
Flags: `--threshold 0.2 --metric match --use_groundness --use_utility --use_seqscore --max_new_tokens 50 --ndocs 5 --task <fever|arc_c>`.

| Run | Checkpoint | File | Instruction | Cache blocks |
|---|---|---|---|---|
| A0 control | selfrag_llama2_13b | PubHealth (987) | released | 295 (as Table 2 run) |
| A1 | selfrag_llama2_13b | PubHealth (987) | Table 5 | 295 (as Table 2 run) |
| A2 | selfrag_llama2_13b | ARC-Challenge (1,172) | Table 5 | 1,643 (as Table 2 run) |
| A3 | selfrag_llama2_7b | PubHealth (987) | Table 5 | 372 (our earlier H100 control; the Table 2 run on the 16 GB card has no record) |
| A4 | selfrag_llama2_7b | ARC-Challenge (1,172) | Table 5 | 372 (no record exists for this cell; same value as A3) |

The memory fraction is found on 40-question slices, whose accuracy is not reported as a result.
Control criterion: 987 of 987 final answers equal the saved outputs (accuracy 76.39). If it fails, A is reported with that fact first.

Reported per run: accuracy; 95% percentile bootstrap interval over questions (10,000 resamples, seed 20261224); published
value; paired difference to our released-instruction run with interval; questions gained and lost; exact two-sided McNemar p;
counts of answer formats; for ARC-Challenge the same accuracy with digit keys mapped to letters. No multiplicity correction; four tests, stated as such.

Reading fixed in advance: the instruction explains the 13B PubHealth gap only if the Table 5 run moves toward 74.5; a run within
0.5 points of 74.5 is "reproduced" by the paper's tolerance. A null result is reported as "the instruction does not explain it".

## Experiment B: the baseline script as it was before February 2024
Question: do the published ARC-Challenge baselines come back with the older script, whose prompt lists the choices?

Code: UNMODIFIED `run_baseline_lm.py` (SHA-256 062c6da0...) and `utils.py` (1d0c2cf9...) of 082a20176adb7cbcf26f41ab11d2e26daea834dd,
the parent of 92aa25a. That version of the script was committed 2023-10-31 and `utils.py` last changed 2023-11-30.
Dry run on the Mac with a stub model (`dryrun/`): without `--instruction` the script stops with a TypeError; with it the
instruction appears twice in the prompt, each time followed by `### Input:`, then the question and choices A to D.

Models (revisions of Table A1): Llama-2-7b-hf 01c7f73d, Llama-2-13b-hf 5c31dfb6, Llama-2-13b-chat-hf a2cb7a71.
Flags: `--max_new_tokens 20 --metric accuracy --task arc_c --instruction "<Table 5 arc_c string>"`, with
`--prompt_name prompt_no_input`, or `--mode retrieval --prompt_name prompt_no_input_retrieval` (one passage). Default batch
size 5, the script's sampling (temperature 0.8, top-p 0.95). Seeds 0, 1, 2 through `bl_launcher.py` (aa7a43d9...).
Three models x two modes x three seeds = 18 runs, one at a time on one A100 80 GB (the GPU type of the Table L1 runs), default memory share.

Reported per row: accuracy per seed; mean with a bootstrap interval over questions of the per-question seed mean; published value
(21.8, 29.4, 38.4; with retrieval 48.0, 26.0, 37.9); Table L1 mean; difference to Table L1; share of empty answers; accuracy with digit keys
mapped; paired lead of Self-RAG 7B and 13B (released-instruction runs of Table 2) over the row, with interval.
Post-processing is the script's (text up to the first blank line, substring test). Answer formats are described, not rescored.

Neither experiment can show what the authors ran. A match would show only that a setting is sufficient to give the number.
