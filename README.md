# A reproducibility study of Self-RAG

Code and per-question outputs for the paper *A Reproducibility Study of Self-RAG*
([PDF](https://axm0.com/self-rag-reproduction.pdf)).

[Self-RAG](https://github.com/AkariAsai/self-rag) (Asai et al., ICLR 2024) trains a language model to decide when to look things
up and to grade its own answers. We ran the authors' released code and checkpoints again and compared the results with the
published numbers. We used a public copy of the evaluation files, because the authors' own link no longer works.

What we found:

- **Most of the short-form accuracies reproduce.** Six of eight are within 0.5 points with one of the two TriviaQA files, and
  five of eight with the other. The 13B model is 1.9 points higher than published on PubHealth and 1.4 to 1.8 lower on TriviaQA.
- **Citation recall on ASQA drops because of a missing setting.** The long-form script doesn't ask vLLM to keep special tokens, and
  the pinned version strips the ones that mark citations. Keep them and recall comes back to within one point of the paper.
- **Some questions are scored the same whatever the model says.** 243 of 7,313 TriviaQA questions are always right, and 22 of
  1,172 ARC-Challenge questions are always wrong.
- **Choosing passages by Self-RAG's own score helps.** It beats always taking the first passage by 3.6 to 5.3 points on
  open-domain questions. We found no detectable gain on PubHealth or ARC-Challenge.
- **With the released models, the short-form code always retrieves** at the documented threshold. It runs the paper's retrieval test on log-probabilities,
  which reverses it. The paper's rule would have cost an estimated 0.9 points at most.
- **The comparison with Llama-2 depends on the setup.** With the README's settings Self-RAG beats every Llama-2 baseline we ran.
  With a chat prompt and ten passages, which was our choice, Llama-2-chat with retrieval ties it on PopQA and is slightly ahead
  of the 7B model on one TriviaQA file. Some of the leads also depend on where the script cuts the baselines' answers.

Several of these problems were reported by others before us; the paper says which. None of this shows that a published number is
wrong, because the exact files and code behind those numbers aren't known.

![Reproduced and published accuracy](figures/fig1_reproduction.png)

## Quick start

Needs Python 3.12 or newer. No GPU.

```
pip install numpy==2.5.5
python verify/verify_paper.py --headline    # the main results table, a few seconds
python verify/verify_paper.py               # 1,253 of the 1,317 checks, about a minute
```

63 of the other checks need the evaluation files and one needs three more public files. Rerunning the models needs a GPU. For both, see [docs/reproducing.md](docs/reproducing.md).

## What's here

| Folder | Contents |
|---|---|
| `outputs/` | the answer and score for every question of every run in the paper's tables, plus tables and logs ([guide](outputs/README.md)) |
| `verify/` | the script that checks the paper's numbers |
| `analysis/`, `figures/` | the scripts behind the tables and figures |
| `run/`, `patches/`, `env/` | how the models were run: scripts, changes to the official code, package versions |
| `fixes/` | the affected questions, and a script that corrects their reference answers |
| `data/` | file hashes only |
| `docs/` | [which command makes which table](docs/reproducing.md) and [other behaviours of the official code](docs/code_behaviours.md) |

**The answers in `outputs/per_question/` and `outputs/instruction_runs/` are not MIT.** Meta's licences say Llama outputs may not be used to improve other language
models. See [NOTICE](NOTICE).

## Data and licence

Our code is MIT. The datasets and model weights are not included. Passages that the answers quote from Wikipedia stay under CC BY-SA. See
[outputs/README.md](outputs/README.md) and [THIRD_PARTY.md](THIRD_PARTY.md). Baseline answers that looked like someone's contact
details or account were removed; their scores are kept.

To cite this work, use the "Cite this repository" button or `CITATION.cff`.
