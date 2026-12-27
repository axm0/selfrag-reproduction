> Note added for this repository. This is the plan of the third baseline configuration as it was written; below this
> note only the budget in Section 7 was taken out. Its times are local times of the day of the runs; that it was written before the machine was
> rented is our own record. File names in it refer to our working folders: the patched script is described by
> `run_baseline_lm_config3.diff` in this folder (the patched file itself is a copy of the official script and is not
> redistributed), `PLAN.md` and `published_table2.md` are working notes that hold the model revisions (THIRD_PARTY.md)
> and the published rows (analysis/selfrag_baseline_tables.py, PUBLISHED), the stub test is not included, and
> `pilots/selfrag_baselines.py` is `analysis/selfrag_baseline_tables.py`. The analysis of this configuration is
> `analysis/selfrag_baseline_config3_tables.py`.

# Plan for the third baseline configuration ("config3")

Written 2026-12-26 14:48:29 CST, before any pod was created and before any model output of this configuration existed.
Matrix, scoring rules and comparisons below are fixed from this moment; later remarks go into dated addenda only.

**What it is.** The README command and the second configuration both sample at temperature 0.8, score PubHealth with a
case-sensitive test and give ARC-Challenge a prompt without choices. This configuration follows the original paper's
*description* as closely as we can determine it. It is our reading of that description. What produced the published
rows is not known, and no result of this configuration is to be called "the published setup".

## 1. What the paper says, at source

Read again on 2026-12-26 from the text layer of the PDFs: arXiv 2310.11511v1 (SHA-256 d9eaa139...dd52978) and the ICLR
2024 proceedings PDF (SHA-256 b1b57b5d...7666e7e). Both hashes equal those in `published_table2.md`. Quotations are
from arXiv v1; the ICLR text was searched for the same sentences.

| Topic | Quotation | Where |
|---|---|---|
| Setting | "we conduct zero-shot evaluations, where we provide instructions describing tasks without few-shot demonstrations" | 4.1 |
| Prompt format | "For instruction-tuned LMs, we use the official system prompt or instruction format used during training if publicly available." | 4.2 |
| Retrieval for baselines | "an LM (Llama2, Alpaca) generates output given the query prepended with the top retrieved documents using the same retriever as in our system"; Ret-Llama2-chat "deploy[s] the same augmentation technique above" | 4.2 |
| Decoding | "For a token-level generation, we use greedy decoding." (paragraph "Inference settings", which otherwise describes Self-RAG; there is no other statement on decoding for short-form baselines) | 4.3 |
| Passages | "By default, we use the top five documents from Contriever-MS MARCO"; "for biographies and open-domain QA, we use additional top five documents retrieved by a web search engine" (same paragraph; not said to hold for baselines) | 4.3, B.2 |
| Token limits | "For OpenQA datasets, we set the maximum new token number to 100 tokens. For closed-set tasks (PubHealth and ARC-C), we set the maximum new token length to 50 for all baselines." | B.2 |
| PubHealth post-processing | "some LLMs can generate capitalized class labels (e.g., True) while our gold labels are lower-cased. Therefore, across different LMs, for fact checking, we lowercase the predictions." | B.2 |
| ARC post-processing | "some models generate answers in slightly different ways (e.g., (A) instead of A). We slightly modify instructions for each LLM to avoid such format violations, and further conduct string matching between each candidate and model predictions if format violations still remain. After that processing, in closed set tasks, model predictions match one of the gold classes in almost all cases." | B.2 |
| Instructions | ARC-C: "Given four answer candidates, A, B, C and D, choose the best answer choice. Please answer with the capitalized alphabet only, without adding any extra phrase or period." PubHealth: "Is the following statement correct or not? Say true if it's correct; otherwise, say false. Don't capitalize or add periods, just say "true" or "false"." Open-domain QA: "we don't use any task specific instruction and simply use the original questions as input query" | Table 5, B.2 |
| Metrics | Open-domain QA: "whether gold answers are included in the model generations instead of strictly requiring exact matching". Closed-set: "accuracy" | 4.1 |

Self-RAG itself is scored on the closed-set tasks from aggregated class probabilities (4.1, B.2); that is not a
baseline setting.

## 2. Settings

| Setting | Stated by the paper? | Value here | Source of the value where the paper is silent |
|---|---|---|---|
| Decoding | Stated in the Self-RAG inference paragraph; **not stated separately for baselines** | greedy: temperature 0, top-p 1 | |
| New tokens | **Stated** for baselines | 100 (open-domain), 50 (closed-set) | |
| Closed-set instructions | **Stated** (Table 5) | Table 5 text, straight quotation marks | |
| "Slightly modified" instructions per LLM | Stated that it was done, **not what they were** | not imitated | |
| Open-domain input | **Stated** | the question, no instruction | |
| Answer choices in the ARC prompt | Implied by the instruction, **layout not stated** | `\nA: ...\nB: ...\nC: ...\nD: ...` after the question | `utils.process_arc_instruction` of the repository, imported by the baseline script and never called there; same layout as in `run_short_form.py` |
| Prompt around the query, pre-trained models | **Not stated** | `prompt_no_input`, `prompt_no_input_retrieval` | the repository's baseline prompts (README) |
| Prompt, Llama2-chat | "official system prompt or instruction format"; **text not given** | `[INST]...[/INST]`, no system prompt (`llama_chat_prompt[_retrieval]`) | the repository's chat prompts |
| Passages given to baselines | "the top retrieved documents"; **count not stated** | **one choice: the first 10 on the open-domain files, the first 5 on PubHealth and ARC** | see below |
| Passage layout | "prepended"; layout **not stated** | `[i] title\ntext`, before the instruction | baseline script |
| Text kept | **Not stated** | text up to the first blank line | baseline script, line 54 |
| PubHealth prediction | **Stated**: lower-cased | every prediction lower-cased | |
| PubHealth test | "accuracy"; **test not stated** | reference is a substring of the lower-cased prediction | baseline script, line 208 |
| ARC prediction | String matching with each candidate; **what is matched, and ties, not stated** | `postprocess_answers_closed(pred, "arc_c", "A B C D")`: a letter that occurs in the text; if several do, the last in the order A, B, C, D | the repository's function, through the script's `--choices` argument |
| Evaluation files | 1,399 PopQA and 11,313 TriviaQA questions stated; files **not stated** | the files of the earlier runs, both TriviaQA files | |
| Model revisions, library versions, hardware | **Not stated** | those of the earlier runs | |
| Batch size | **Not stated** | `--batch_size 100` everywhere (an argument; with greedy decoding it draws nothing and, after the patch, does not affect scoring) | |

**Why 10 and 5 passages.** They are the only counts the paper gives, for its own system, and it says baselines use the
same retriever as that system. They are also what the second configuration used, so differences from it are due to
decoding, instructions, choices and scoring and not to the passage count. No other count will be run.

**Known weakness of the repository's ARC function.** For "B: Dry palms" it returns D, because a capital D occurs in the
text (seen in the stub test). It is still the primary rule, because it is the repository's code for what the paper
describes; the two alternative rules of Section 4 are fixed here so that the effect is visible.

## 3. Matrix

Models and revisions: `meta-llama/Llama-2-7b-hf` 01c7f73d, `Llama-2-13b-hf` 5c31dfb6, `Llama-2-13b-chat-hf` a2cb7a71 (full
values in `PLAN.md`). Modes: without and with retrieval. Files: PopQA 1,399; TriviaQA 7,313; TriviaQA 11,313; PubHealth
987; ARC-Challenge 1,172. **30 cells, greedy, one run each.**

- All 7,313 questions of the smaller TriviaQA file are in the larger one with the same references. **Without retrieval**
  the prompts are byte-identical for 7,313 of 7,313 (both prompt formats), so one run on the 11,313 file serves both
  cells; the 7,313 cell is read from it by question. **With retrieval** only 770 of 7,313 prompts are identical, so both
  files are run. That gives 27 generation runs.
- Determinism: `llama2-13b-chat_noret_popqa` is run a second time (28th job), on whatever GPU is free.
- Prompt lengths (Llama-2 tokenizer): with ten passages 7 prompts of the 7,313 file exceed the 4,096-token context in the
  pre-trained format and 6 in the chat format. vLLM returns no text for them; they count as wrong. No other prompt does.

## 4. Scoring rules

Primary ("paper description"), the patched script's own metric:
- open-domain: any reference is a substring of the kept text (`metrics.match`, case-sensitive);
- PubHealth: the reference is a substring of the lower-cased kept text;
- ARC: the key is a substring of the output of the repository's candidate matching.

Corrected (the paper draft's two corrections, on top of the primary rule, both systems): empty reference strings removed
(TriviaQA); digit keys 1-4 mapped to A-D (ARC).

Checks, reported beside the primary for every cell they apply to and never in its place:
- C1, ARC, *released test*: the key occurs anywhere in the kept text before candidate matching (the rule of the first two
  configurations, needed for comparison with them).
- C2, ARC, *first letter*: the first capital A-D not adjacent to another letter or digit is the prediction.
- C3, PubHealth, *released test*: case-sensitive, on the kept text before lower-casing (comparison with the first two).
- C4, all: leading line breaks and spaces are removed from the saved full generation before the cut at the first blank
  line (the released cut turns an answer that begins with a blank line into an empty one); then the primary rule.
A statement about ARC is made in the summary only if it holds under the primary rule, C1 and C2, or with the exception named.

## 5. Comparisons

1. Accuracy per cell, 95% percentile bootstrap over questions, 10,000 resamples, seed 20261224 (the draft's draws).
2. Published value minus ours, points; whether the published value is inside our interval; count within 1 and 2 points.
3. Lead of Self-RAG 7B and 13B over each cell: paired difference on the same questions with interval, the saved Self-RAG
   runs of `pilots/selfrag_baselines.py`; primary and corrected scoring; and with C4 and (ARC) C1, C2 for the baseline.
   "Ahead": interval above zero. "Tie": interval includes zero. "Reversed": interval below zero.
4. Movement from the README configuration and from the second configuration (seed means): paired differences, each
   configuration under its own scoring; for PubHealth and ARC also with the scoring held the same (lower-cased; C1).
   Second configuration, pre-trained models without retrieval, open-domain: those cells were identical to the README's.
5. Format statistics: empty answers, share that is a label or single letter, generations stopped by the token limit.
6. A recheck of a sample of accuracies by separately written code.
Every cell is reported. No cell is rerun to change a number; a technical failure is rerun once and recorded.

## 6. Implementation

`setup/pods/runconfig3/stage/run_baseline_lm_config3.py` (SHA-256 c6f3330536510129cd42402d8f19b1c222ba58fd412dbd3c1f50bbb6edb752d3) is a copy of the
released script (d2a911ca...39db0e9d) with the changes in `run_baseline_lm_config3.diff`: greedy sampling parameters, Table 5
instructions, ARC choices by `process_arc_instruction`, closed-set post-processing kept for every row, PubHealth
predictions lower-cased, and the full generation, the text before post-processing and the prompt hash saved. The original
file stays untouched in the checkout. The logging launcher of the earlier runs is used without a seed: it only records
token counts and finish reasons. Stub test: `stub_config3/` (20 small cases, full prompts in `out/prompts_shown.txt`; all
prompts of all files in `out/prompt_audit.txt`).

## 7. Machine and guards

One pod, 4 x A100 80 GB preferred (the earlier GPU type), else 2 to 4 H100. Expected about 6.5
GPU-hours, under 2 hours. [Budget limits removed.] If the budget ends first, missing cells are listed as missing.

## Addendum 1, 2026-12-26 14:54:28 CST, during the run: one post hoc check (nothing above was changed)

Written after the outputs of two of the 28 jobs had been seen (`llama2-7b_noret_pubhealth`, `llama2-13b-chat_noret_arc`).
The second scores 0.4% under the primary rule: the chat model opens nearly every reply with "Sure! Here's the answer:",
a blank line, and then the letter, and the released script's cut at the first blank line keeps only the opening. The
primary rule and checks C1 to C4 stay as fixed, and that cell is reported as it is. Because none of C1 to C4 looks behind the
cut, one more check is added, **post hoc** and always labelled so. It needs no new generation (the uncut text is saved):

- C5, uncut text. ARC: rule C2 applied to the full generation. PubHealth: the first occurrence of "true" or "false" in
  the lower-cased full generation is the prediction. Open-domain files, chat model only: the primary test on the full
  generation (for the pre-trained models the full generation runs on into invented further questions, so no such
  number is given). Applied to every cell it is defined for, whatever it shows, with Self-RAG's leads.
