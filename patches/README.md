# Patches to the official Self-RAG inference scripts

All diffs are against files of `AkariAsai/self-rag` at commit `1fcdc420e48f50a7d7ab1ece5494221b93252e99`.

## Short form: `retrieval_lm/run_short_form.py` (git blob `034e2981b423cb413abdf69c4804480c2c4e0c83`)

| File | From | To | What it changes |
|---|---|---|---|
| `patch_local.diff` | official script | the patched script (runs without logging, `outputs/per_question/pc_run/out`) | removes the `max_depth` keyword that stops the script on the first question; passes `gpu_memory_utilization` to vLLM, read from `VLLM_GPU_UTIL` (default 0.9, vLLM's own default) |
| `run_short_form_logged.diff` | official script | `run_short_form_logged.py`, used for every run the tables are computed from | the two changes above plus logging of each passage's relevance, support, utility and sequence scores and of the retrieval-token log-probabilities; nothing reads the logged fields |
| `patched_to_logged.diff` | patched script | logging copy | the logging lines only (for reading; not needed to build) |

## Instructions of the original paper (Table G2): `retrieval_lm/utils.py`

| File | From | To | What it changes |
|---|---|---|---|
| `utils_paper_instructions.diff` | official file | the copy used for the four runs of Table G2 | two values of `TASK_INST`: the PubHealth (`fever`) and ARC-Challenge (`arc_c`) instructions become those of the original paper's Table 5 |

Apply it in a separate checkout, after `../run/apply_patches.sh`, with `patch -p1 < patches/utils_paper_instructions.diff`; the script does
not apply it. The result has the SHA-256 in `SHA256SUMS`.

## Long form: `retrieval_lm/run_long_form_static.py`

| File | From | To | What it changes |
|---|---|---|---|
| `run_long_form_logged.diff` | official script | `run_long_form_logged.py`, used for all four ASQA configurations | `gpu_memory_utilization` from `VLLM_GPU_UTIL`; two switches that default to the released behaviour (`LF_FIX_UT=1` corrects the utility loop, `LF_KEEP_SPECIAL=1` keeps special tokens in the returned text); a per-candidate log |
| `effective_needed_to_run.diff` | official script | | the memory option alone (3 lines); the long-form script needs no crash fix |
| `effective_fix_a.diff` | official script | | the utility-loop correction alone (1 line) |
| `effective_fix_b.diff` | official script | | `skip_special_tokens=False` in all four `SamplingParams` (4 lines) |

## Current libraries (Appendix I of the paper): the two logging copies as changed for vLLM 0.35.0

| File | From | To | What it changes |
|---|---|---|---|
| `current_stack_short_form.diff` | `run_short_form_logged.py` | `run_short_form_logged_new.py`, used for every short-form run on the current stack (7B and 13B) | reads the float from the log-probability objects the library now returns; raises the engine's cap on returned log-probabilities; `NEW_LOGPROBS_MODE=ids` asks only for the reflection-token ids the script reads (the runs used it; `full`, the default, is the released request); `NEW_PARA_SPACE=1` writes one space after the passage marker (the diagnostic run of Appendix I; off by default) |
| `current_stack_long_form.diff` | `run_long_form_logged.py` | `run_long_form_logged_new.py`, used for the ASQA run on the current stack | the same three changes, without the diagnostic switch |

Apply each to the logging copy that `../run/apply_patches.sh` produces, for example
`cp retrieval_lm/run_short_form_logged.py retrieval_lm/run_short_form_logged_new.py && patch retrieval_lm/run_short_form_logged_new.py < patches/current_stack_short_form.diff`.
Checked on 2026-12-25: applied to the two logging copies, the diffs give the scripts that ran, byte for byte
(SHA-256 in `SHA256SUMS`). The other repairs of Appendix I need no code: `VLLM_WORKER_MULTIPROC_METHOD=spawn` (the script
initialises CUDA at import and the engine now starts in a child process), `vllm download-kernels` after the
install (precompiled sampling kernels), and a larger per-process memory share through `VLLM_GPU_UTIL` (0.25 for the
7B model, 0.32 for the Llama-3 8B checkpoint, 0.42 for the 13B model). The runs set
`NEW_LOGPROBS_MODE=ids`. The run queues of that machine are not here.

The three `effective_*` diffs state each change as a minimal patch for readers; the runs used the logging copy
with the switches, and the released file itself was not executed byte for byte, except
in the 100-question ASQA check (`outputs/README.md`).

## Applying and checking

`../run/apply_patches.sh /path/to/self-rag` applies the short-form and long-form diffs to a checkout and checks the
results against `SHA256SUMS`. When the release was built, the short-form diffs were checked against the official
file reconstructed by reversing `patch_local.diff` on the script that ran (its SHA-256 and git blob are the ones
recorded), and both results are byte-identical to the scripts that ran. The long-form diff was checked against the
copy of the official file kept beside the run scripts and reproduces the script that ran byte for byte.

**Long-form base checked against upstream (2026-12-25).** `retrieval_lm/run_long_form_static.py` was fetched from
`raw.githubusercontent.com/AkariAsai/self-rag/1fcdc420e48f50a7d7ab1ece5494221b93252e99/` (441 lines, 22,021
bytes). Its SHA-256 is `3bdaecd4dfc92b40b8541ade08ed1c053e22e965738e14ac5069ced851cc3acc` and its git blob is
`4388ddc6793dbc2bc514c12a86a294d9df662281`, the values recorded in `SHA256SUMS`; it is byte-identical to the copy
the diffs were made from. `run_long_form_logged.diff`, `effective_needed_to_run.diff`, `effective_fix_a.diff` and
`effective_fix_b.diff` each apply to the fetched file without offset or reject, and the four results have the
SHA-256 values listed in `SHA256SUMS`. The fetched file was not executed and is not redistributed here. The
short-form official file was not fetched again; its check remains the reconstruction described above.

The official scripts are MIT licensed, Copyright (c) 2023 Akari Asai; see `LICENSE.self-rag`. That notice covers
these diffs and the files they produce.
