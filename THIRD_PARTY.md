# Third-party code, models and data

Nothing in this table is redistributed here unless the last column says so. Licence statements are as read on
the projects' pages in December 2026; they are not legal advice. The rows for ASQA, ALCE and its entailment model were
read at their sources on 2026-12-25 (section "Licences read on 2026-12-25" below).

| Resource | Source and revision | Licence as stated at the source | What this repository contains |
|---|---|---|---|
| Self-RAG code | `github.com/AkariAsai/self-rag`, commit `1fcdc420e48f50a7d7ab1ece5494221b93252e99` | MIT, Copyright (c) 2023 Akari Asai | Diffs of `retrieval_lm/run_short_form.py`, `retrieval_lm/run_long_form_static.py` and `retrieval_lm/utils.py` (`patches/`), with the MIT notice (`patches/LICENSE.self-rag`) |
| Self-RAG 7B checkpoint | Hugging Face `selfrag/selfrag_llama2_7b`, snapshot `190261383b0779ff66d2f95a73c7ad267d94b820` | Model card: `mit`. Fine-tuned from Llama 2; treated here as subject to the Llama 2 Community License Agreement | Checksums of the weight files (`data/MODEL_FILES.sha256`); generated answers (`outputs/per_question/` and two runs in `outputs/instruction_runs/`, terms in `outputs/README.md`) |
| Self-RAG 13B checkpoint | Hugging Face `selfrag/selfrag_llama2_13b`, snapshot `3d308b05d77bcff0e199b210bece367461173163` | as above | Checksums of the weight files (`data/MODEL_FILES.sha256`); generated answers of sixteen short-form runs (eight of them PubHealth controls, three of them no-retrieval runs on PopQA, TriviaQA and ARC-Challenge), three runs in `outputs/instruction_runs/`, a 40-question run and two ASQA runs |
| Llama 2 models used as baselines (Section 8 of the paper) | Hugging Face `meta-llama/Llama-2-7b-hf`, revision `01c7f73d771dfac7d292323805ebc428287df4f9`; `meta-llama/Llama-2-13b-hf`, revision `5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`; `meta-llama/Llama-2-13b-chat-hf`, revision `a2cb7a712bb6e5e736ca7f8cd98167f81a0b5bd8`; downloaded 2026-12-26; access to the three repositories is gated | Llama 2 Community License Agreement (read on 2026-12-26, section "Llama 2 licence and model outputs" below) | No weights. Generated answers and 0/1 scores of 178 runs of the repository's baseline script and of 28 runs of a patched copy of it (`outputs/per_question/baselines/`, terms in `outputs/README.md`), and of 18 runs of the script as of commit `082a201` (`outputs/instruction_runs/baselines/`) |
| Self-RAG baseline script | `retrieval_lm/run_baseline_lm.py` of the commit above, SHA-256 `d2a911ca7666186ef8cdf6838791cc3a81a56b9587ffcaa781ba453939db0e9d` | MIT, as the repository | Nothing of the script as a file. `run/baselines/bl_launcher.py` is ours: it sets vLLM's engine seed and then executes the unmodified script. `run/baselines/config3/run_baseline_lm_config3.diff` is a unified diff against the script (the third baseline configuration); its context and removed lines are lines of the script, under the MIT notice in `patches/LICENSE.self-rag` |
| Another group's Self-RAG checkpoint (Appendix I) | Hugging Face `RAGLAB/selfrag_llama3-8B`, revision `0ecd6016`; released with the RAGLAB toolkit | No model card and no licence statement in the model repository (Hugging Face API, 2026-12-25); its `config.json` names `./model/Meta-Llama-3-8B` as the model it was fine-tuned from. The base model's licence, the Meta Llama 3 Community License, was read on 2026-12-25 (section "Licences read on 2026-12-25"): it does not bar sharing outputs and forbids using them to improve any other large language model | Generated answers of four runs (`outputs/per_question/pod_run/replication/arm3/`) |
| Self-RAG evaluation archive `eval_data.zip` | The copy used is a third-party mirror: Hugging Face dataset `JIM-Zhangxw/eval_self_rag`, revision `6c6824acd43dadd76f8d63f5d087960a3d6534fe`, SHA-256 `66c5e031ba8a53503b7b0af638c9fcbf26d648f0f6ad3c4ffe526b3b0e2ff226`. The authors' own link (Google Drive file id `1TLKhWjez63H4uBtgCxyoyJsZi-IMgnDb`) returns 404, so the two have not been compared (`docs/reproducing.md`, "Data") | None stated by the authors or on the mirror. Two other uploads of the same or overlapping files carry tags set by their uploaders: `mit` (`awinml/crag_self_rag_datasets`) and `apache-2.0` (`RAGLAB/data`) | Checksums only (`data/EVAL_FILES.sha256`); a download script; a script that corrects two of its files locally (`fixes/`) |
| PopQA | Inside the archive (`popqa_longtail_w_gs.jsonl`); original: `AlexTMallen/adaptive-retrieval` | Hugging Face card: none; source repository: MIT | Question ids, generated answers, 0/1 scores |
| TriviaQA | Inside the archive (`triviaqa_test_w_gs.jsonl`, `triviaqa_test.jsonl`); original: the release of its authors, GitHub `mandarjoshi90/triviaqa` and `nlp.cs.washington.edu/triviaqa` | GitHub repository: Apache-2.0 (licence file; the README says so for code and data; GitHub licence API, 2026-12-26). The dataset site says the university does not own the copyright of the questions. The Hugging Face dataset `mandarjoshi/trivia_qa` carries the licence tag `unknown` | Question ids, generated answers, 0/1 scores; the ids of the 243 and 437 questions with an empty reference (`fixes/affected_question_ids.json`) |
| ARC-Challenge | Inside the archive (`arc_challenge_processed.jsonl`); original: `allenai/ai2_arc` | CC BY-SA 4.0 (Hugging Face tag) | Question ids, generated answers, 0/1 scores, a flag for the 22 rows with a digit answer key, and their ids (`fixes/affected_question_ids.json`) |
| PubHealth | Inside the archive (`health_claims_processed.jsonl`); original: GitHub `neemakot/Health-Fact-Checking` | MIT (GitHub licence API, 2026-12-26); the claim texts come from news and fact-checking sites | Row positions, generated answers, 0/1 scores, a true/false flag for the gold label |
| ASQA | Inside the archive (`asqa_eval_gtr_top100.json`, 948 questions with passages provided by the Self-RAG authors); original: the ASQA release of its authors, `github.com/google-research/language`, folder `language/asqa` | The folder's README states no licence for the dataset; the repository's `LICENSE` file is Apache-2.0. The data file itself is served from a storage bucket and was not opened | Sample ids, generated answers, per-question metric values. No question, no reference answer |
| Retrieved passages | Inside the archive: Wikipedia passages from the dumps used by dense retrievers, and passages added through a web search of English Wikipedia in the `_w_gs` files (original paper, Appendix B.2) | Wikipedia text: CC BY-SA. The December 2020 corpus used for PopQA comes from `facebookresearch/atlas`, whose README licenses its Wikipedia-derived data under CC BY-SA (read 2026-12-27). ALCE's ASQA passages use the DPR project's passage file; that project is under CC BY-NC 4.0 | Passage position, and retriever id, title and score where the passage has an id. No passage text |
| ALCE | `github.com/princeton-nlp/ALCE`, commit `246c476` | Code: MIT, Copyright (c) 2023 Princeton Natural Language Processing (the `LICENSE` file is the same at that commit and on the main branch). Its data download (`princeton-nlp/ALCE-data` on Hugging Face) has no dataset card and no licence tag | Two scripts that call its functions one question at a time (`analysis/longform/alce_*.py`), one copied line of its `utils.remove_citations` in `compare_runs.py` and two lines of its `main()` in each of the two scripts, the metric values it produced, and its licence notice (`analysis/longform/LICENSE.ALCE`) |
| Entailment model used by ALCE | Hugging Face `google/t5_xxl_true_nli_mixture` | Model card: `apache-2.0` | Nothing (citation precision and recall were computed with it) |
| vLLM | version 0.2.6 | Apache-2.0 | Nothing (a dependency of the runs) |
| Original TriviaQA release (read by `analysis/triviaqa_reference_trace.py`) | `triviaqa-unfiltered.tar.gz` from the dataset's home page, SHA-256 `7f0c94207fd0a1eb7bba3d52cdfe0735c98de850b9e5aa4e75f2776ef9a531d0` | as for TriviaQA above | For the 437 rows with an empty reference: question identifier, type of the answer object and names of its empty fields (`outputs/tables/triviaqa_reference_trace.json`). No question, no answer string |
| TriviaQA copies of DPR, KILT and FlashRAG (same script, optional) | `trivia-test.qa.csv.gz`, `triviaqa-dev_id-kilt.jsonl`, `RUC-NLPIR/FlashRAG_datasets` `triviaqa/test.jsonl`; SHA-256 of each in the script's output | Read 2026-12-26: `facebookresearch/DPR`, CC BY-NC 4.0 (its `LICENSE` file; the GitHub licence API reports no standard identifier); `facebookresearch/KILT`, MIT (GitHub licence API); `RUC-NLPIR/FlashRAG_datasets`, licence tag `cc-by-sa-4.0` (Hugging Face API) | Row counts and the count of rows with an empty reference (0 in each) |
| RAGLAB evaluation files and released results (read by `analysis/third_party_checks.py`) | Hugging Face datasets `RAGLAB/data`, revision `83ec195`, and `RAGLAB/raglab-eval_results`, revision `ffec1cf`; the toolkit `github.com/fate-ubw/RAGLAB`, commit `a1b655e` | Toolkit repository: MIT (GitHub licence API, 2026-12-25). The two Hugging Face datasets carry the licence tags `apache-2.0` (`RAGLAB/data`) and `mit` (`RAGLAB/raglab-eval_results`) (Hugging Face API, 2026-12-26) | Counts and ranges computed from them (`outputs/tables/third_party/third_party_checks.json`); file listings with paths, sizes and content hashes as returned by the Hub's API (`hf_listing_*.json`). No file content. Three metric definitions re-implemented from a reading of the toolkit's metrics file |
| File listings of `jesse-tong/selfrag-eval-data` and `awinml/crag_self_rag_datasets` | Hugging Face API, 2026-12-25 | - | Paths, sizes and content hashes (`hf_listing_*.json`) |
| The original paper's Figure 3c | arXiv:2310.11511v1, page 9 | The abstract page of arXiv:2310.11511v1 links `creativecommons.org/licenses/by/4.0/` (read 2026-12-26): CC BY 4.0, which allows reuse with attribution. The paper is cited wherever the values are used | Twelve plotted values and the axis tick positions read from the drawing (`outputs/tables/fig3c/selfrag_fig3c_published.json`). No image |

## Llama 2 licence and model outputs (read on 2026-12-26)

Source: `https://raw.githubusercontent.com/meta-llama/llama/main/LICENSE`, retrieved 2026-12-26, 7,023 bytes,
SHA-256 `f28d05612fee8ef09283d4e755c468080b13d1cd92c9ae1aa52c84b075799e23` ("LLAMA 2 COMMUNITY LICENSE AGREEMENT",
Llama 2 Version Release Date: July 18, 2023). Read for one question: may the OUTPUTS of the Llama 2 models be
redistributed, as `outputs/per_question/baselines/` does?

What the text says:

- "Llama Materials" are defined as Meta's Llama 2 (model code, trained weights, inference, training and
  fine-tuning code and other elements distributed by Meta) and its documentation. Outputs are not part of that
  definition.
- The conditions on redistribution, Section 1.b.i (provide a copy of the agreement) and 1.b.iii (retain the
  attribution notice in a "Notice" file), apply when one distributes "the Llama Materials, or any derivative
  works thereof".
- Outputs are named in three places. Section 1.b.v: "You will not use the Llama Materials or any output or
  results of the Llama Materials to improve any other large language model (excluding Llama 2 or derivative
  works thereof)." Section 3 disclaims warranties for the Llama Materials "and any output and results therefrom".
  Section 5.c ends the licence for a licensee who brings a claim that the Llama Materials or "Llama 2 outputs or
  results" infringe that licensee's rights.
- Section 1.b.iv requires that use of the Llama Materials comply with applicable law and with the Acceptable Use
  Policy for the Llama Materials. That policy was read on 2026-12-26 at `https://ai.meta.com/llama/use-policy/`
  ("Llama 2 Acceptable Use Policy"). It is a list of prohibited uses. Three items bear on releasing sampled
  outputs. The one after 1.f bars content that "infringes, misappropriates, or otherwise violates any third-party rights", which the attribution in
  `outputs/README.md` addresses for quoted text. Item 3.b bars generating or furthering defamatory content; some answers contain false
  statements about named people, and the files present them as model outputs and not as facts. Item 1.f prohibits use of Llama 2 to "Collect, process, disclose, generate, or infer health,
  demographic, or other sensitive personal or private information about individuals without rights and consents
  required by applicable laws". Item 3.e prohibits "Representing that the use of Llama 2 or outputs are
  human-generated". What was done with these in mind: every sampled answer whose text looks like a contact detail
  or an account of a person is withheld (`outputs/README.md`, "Answers that are withheld"), and the files and
  documents call the answers model outputs throughout. Whether item 1.f applies to invented strings in sampled
  text is a legal question that this file does not answer.

What we take from it: the agreement contains no clause that forbids sharing outputs or that attaches the
redistribution conditions to them; the one restriction it places on outputs is on their use to improve other
large language models. This repository therefore releases the baseline answers with that restriction stated
(`outputs/README.md`, "Terms for model outputs") and releases no weights. This is our reading of the text and not
legal advice.

Three further points about the baseline answers:

- 23,910 of the 365,927 released answers of the 96 baseline runs with retrieval (6.5%) contain a verbatim span of 60 or
  more characters of the passages in their prompt. In the README configuration the prompt holds the first
  passage, which always has a retriever identifier; its title is in `passage_titles`. In the second configuration
  the open-domain prompts hold ten passages, and on the PopQA file and the 7,313-question TriviaQA file those at
  positions six to ten can lack a retriever identifier; `outputs/quoted_passage_titles.csv` names the articles of those that are quoted. The third configuration releases the uncut generation, which holds more
  passage text: 10,712 of the 66,459 released generations of its 15 retrieval runs (16.1%) contain such a span,
  with the same ten or five passages in the prompt. Over all baseline files: 34,622 of 432,386.
- 1,795 of the 761,114 baseline answers (1,351 of the 648,550 sampled answers of the first two configurations and
  444 of the 112,564 uncut generations of the third) contain text that looks like a person's contact detail or account (an
  e-mail address, an IP address, a link to a profile or account, an @handle, a terminal prompt with a user
  name, the home folder of a named user in a file path). The strings were generated by the models and may or may not refer to real people. None of these answers
  is released as text: each is replaced by a marker with its length and SHA-256, and its scores are kept
  (`outputs/README.md`, "Answers that are withheld"; `analysis/identifier_patterns.py`).
- 25,588 of the 759,319 released answers (17,411 of them uncut generations of the third configuration) repeat their own question, which is text of the evaluation files
  (`outputs/README.md`, "What remains of the evaluation files").

## Licences read on 2026-12-25

Each file was fetched once from its primary source with a generic client and not executed. This is a record of what
the texts say, not legal advice.

| Source read | What it says | What it permits and requires |
|---|---|---|
| ALCE, `LICENSE` at commit `246c476` and on `main` (identical; SHA-256 `8872dbf8660b00890b5e07ce1ea1f7a44fa7ae4e1857da56caba172b51dab3cb`) | MIT License, Copyright (c) 2023 Princeton Natural Language Processing | Use, copy, modify, merge, publish, distribute, sublicense and sell, provided the copyright notice and the permission notice are included in all copies or substantial portions. The notice is in `analysis/longform/LICENSE.ALCE` |
| ALCE, `README.md` on `main`, and the Hugging Face record of `princeton-nlp/ALCE-data` | The README says the repository contains "the code and data" and gives no separate terms for the data; the dataset record has no card and no licence tag | Nothing is stated for ALCE's data files (retrieved passages, passage summaries and extracts). Self-RAG's ASQA file descends from them |
| ASQA, `language/asqa/README.md` in `google-research/language` (SHA-256 `b135f103f73bcc83f1329acd702a7c5cdc5df6a682ec72942a43602c91b1d1b6`), and that repository's `LICENSE` | The README describes the dataset and its download and contains no licence statement; the repository licence is Apache License 2.0. ASQA's questions come from AmbigQA, whose repository README states no licence either; the AmbigQA project page could not be read without running its scripts | Apache-2.0 permits reproduction and distribution with the licence text and notices kept. Whether it is meant to cover the dataset file is not stated in what was read |
| `google/t5_xxl_true_nli_mixture`, model card | `license: apache-2.0` | Use and redistribution under Apache-2.0; the card asks that the TRUE paper and the training-data papers be cited |
| Wikimedia, `dumps.wikimedia.org/legal.html` | Original text of Wikimedia projects is licensed under the GFDL and under Creative Commons Attribution-ShareAlike (the page names version 4.0). `meta.wikimedia.org/wiki/Terms_of_use/Creative_Commons_4.0` says that Wikimedia projects have been under a Creative Commons licence since June 2009, at version 3.0, and that text created or edited after the change of the terms of use is under version 4.0; the terms of use at `foundation.wikimedia.org/wiki/Policy:Terms_of_Use` went into effect on 7 June 2023 (all three pages read 2026-12-26). The passages come from snapshots of 2018 and of December 2020 (Appendix B.2 of the original paper), which were therefore published under version 3.0 | Copying and redistribution, including commercial, with attribution to the source, a link to the licence, an indication of changes, and the same licence for adaptations |
| Meta Llama 3 Community License, `https://dev.meta.ai/llama/llama3/license/` (version release date April 18, 2024), read 2026-12-25 for the outputs of `RAGLAB/selfrag_llama3-8B` | Section 1.b.v: "You will not use the Llama Materials or any output or results of the Llama Materials to improve any other large language model (excluding Meta Llama 3 or derivative works thereof)." Section 1.b.i: whoever distributes or makes available the Llama Materials, or a product or service that uses them, must provide a copy of the agreement and display "Built with Meta Llama 3"; a model trained or improved with the Llama Materials that is distributed must carry "Llama 3" at the beginning of its name. Section 1.b.iii: a "Notice" file with the attribution line in all copies of the Llama Materials that are distributed | No general bar on sharing outputs. The restriction on improving other language models applies to the released `arm3` answers and is repeated in `outputs/README.md`. The naming and notice duties concern distributing the Llama Materials, a product or service that uses them, or a model; we read a set of saved outputs as none of these |
| Llama 2 Community License, `https://ai.meta.com/llama/license/` (version release date July 18, 2023), read again 2026-12-25 | Section 1.b.v, the same sentence with "(excluding Llama 2 or derivative works thereof)"; Section 1.b.iii, the "Notice" file for copies of the Llama Materials that are distributed | As above for the answers of the two released checkpoints; the weights are not redistributed |
| Wikimedia Foundation Terms of Use, Section 7, `https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use`, and the CC BY-SA 4.0 legal code, read 2026-12-25 | Text is licensed under the Creative Commons Attribution-ShareAlike 4.0 International License. Re-users of a text page attribute "Through hyperlink (where possible) or URL to the page or pages that you are reusing", through a stable online copy, or through a list of all authors; they indicate that the original work has been modified, and include a licensing notice with a link to the licence or a copy of it | Verbatim spans of Wikipedia passages inside the released answers may be redistributed with attribution (the article is named by the `title` field), a link to the licence, and under the same licence for the spans. `outputs/README.md`, "Attribution for quoted passage text", carries that notice |
| DPR, `LICENSE` in `facebookresearch/DPR` (ALCE's README builds its index on this project's Wikipedia passage file, `psgs_w100`) | Creative Commons Attribution-NonCommercial 4.0 International | Covers what that project released; the underlying text is Wikipedia's |

## Generated answers that quote passages

What the files of this repository contain. No passage text, question or reference answer is distributed as such:
no file has a field for one.
The model's answers are distributed, and a model that reads a passage sometimes copies from it. Measured at export
(`outputs/README.md`; recounted by `analysis/content_counts.py`): 323 of the 13,990 per-passage answers of the 7B PopQA run (144 from Wikipedia passages, 179 from passages without a retriever identifier) contain a
span of 60 or more characters of their passage; in each ASQA configuration 57 to 68 of the removed strings of 40
or more characters equal a span of generated text (the longest 436 characters), among them passage summaries and
extracts that come from ALCE's data. In three configurations one to three final answers contain a whole ASQA reference answer
(shorter overlaps are counted in `outputs/README.md`). The runs added on 2026-12-25 were exported the same way and counted the same way for ASQA (58 strings on the current stack; 86 and 83 in the two 13B runs); the 60-character count of every short-form run is in `outputs/tables/content_counts.txt`. Passage titles are released where the passage has a
retriever identifier.

Where the quoted text comes from, and what its source allows.

- Wikipedia passages (the retriever's lists, and ALCE's passages for ASQA): Creative Commons
  Attribution-ShareAlike. Redistribution of verbatim spans is permitted with attribution and under the same
  licence. The MIT licence of this repository cannot replace that licence for the quoted spans.
- Passages without a retriever identifier in the `_w_gs` files: a maintainer's reply in official issue 58 describes them as web-search
  results, and the original paper says that this search was of English Wikipedia and that the articles' introductory paragraphs were taken
  (arXiv:2310.11511v1, Appendix B.2). The files themselves do not say so. Checked on 2026-12-27: of 700 sampled titles, 698 are articles on English
  Wikipedia, and 36 of 40 sampled texts still share more than 30% of their five-word sequences with the article's introduction. We therefore
  treat them as CC BY-SA text, version 3.0 or 4.0, since their date is not stated. `outputs/quoted_passage_titles.csv` names the article of each one that a
  released answer quotes (`analysis/quoted_passage_titles.py`).
- ASQA reference answers and ALCE's passage summaries and extracts: no licence is stated for either dataset in
  what was read.
- Questions that an answer repeats (25,588 released baseline answers; 861 texts of the Self-RAG runs): PopQA
  (source repository MIT), TriviaQA (repository Apache-2.0; the dataset site says the university does not own the
  copyright of the questions), PubHealth (repository MIT), ARC-Challenge (CC BY-SA 4.0). `outputs/README.md`
  carries the attribution; a repeated ARC-Challenge question stays under CC BY-SA 4.0.
- All answers are outputs of Llama-2-based checkpoints (and, for the other group's checkpoint of Appendix I, of a checkpoint based on
  Llama 3), with the restriction recorded in `outputs/README.md`.

Attribution, as given in `outputs/README.md` ("Attribution for quoted passage text") and in the data card at the
top of that file: generated answers may reproduce text from English Wikipedia (retrieved by
the Self-RAG and ALCE authors), that such text is available under CC BY-SA, with links to versions 3.0 and 4.0 of the
licence, that the article of each passage is named by the `title` field beside the answer or in `outputs/quoted_passage_titles.csv`, and that the answers
are otherwise unmodified model output.

One point that attribution does not settle: the spans that equal ASQA reference answers or ALCE summaries, whose data state no licence.

## Works to cite

- Self-RAG: Asai, Wu, Wang, Sil, Hajishirzi. "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection." ICLR 2024. arXiv:2310.11511.
- Llama 2: Touvron et al. "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv:2307.09288.
- PopQA: Mallen et al. "When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories." ACL 2023.
- TriviaQA: Joshi, Choi, Weld, Zettlemoyer. "TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension." ACL 2017.
- ARC: Clark et al. "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge." arXiv:1803.05457.
- PubHealth: Kotonya, Toni. "Explainable Automated Fact-Checking for Public Health Claims." EMNLP 2020.
- ASQA: Stelmakh, Luan, Dhingra, Chang. "ASQA: Factoid Questions Meet Long-Form Answers." EMNLP 2022.
- ALCE: Gao, Yen, Yu, Chen. "Enabling Large Language Models to Generate Text with Citations." EMNLP 2023.
- vLLM: Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023.
- The dense retrievers and the passage corpus used to build the archive, as named in the Self-RAG paper.

These entries follow the reference list of the paper.

## What the MIT licence covers

`NOTICE` has the short version of this section. The MIT licence in `LICENSE` covers the code written for this study: analysis/, figures/make_figures.py,
fixes/make_corrected_references.py, run/ (except the diff named below), verify/
and the documentation, and the tables and logs we wrote under outputs/.

It does not cover, and cannot change the terms of:

- patches/ and run/baselines/config3/run_baseline_lm_config3.diff
                Modifications of files of the Self-RAG repository, which is
                MIT licensed, Copyright (c) 2023 Akari Asai. The notice is in
                patches/LICENSE.self-rag and must stay with the diffs.
- outputs/per_question/ and outputs/instruction_runs/
                Text generated by the Self-RAG checkpoints, the Llama 2 models
                and a Llama 3 checkpoint, and the passage titles beside it. See outputs/README.md for the terms that
                apply to model outputs, and THIRD_PARTY.md for every dataset,
                model and code base with its source, revision and licence.
- data/         Checksums and download records only. No dataset, evaluation
                archive, retrieved passage or model weight is distributed here.
