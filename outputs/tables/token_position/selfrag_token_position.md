# Position of the reflection tokens in the pre-retrieval answer

Written by `selfrag_token_position.py` from the field `no_retrieval` of each question.

| Run | Questions | Answers with any reflection token in the text | Begin with a retrieval token | Contain `[Retrieval]` | of which after answer text | Most frequent first reflection token | Corrected test without a threshold would retrieve (share) |
|---|---|---|---|---|---|---|---|
| PopQA, released 7B, current stack | 1,399 | 1,399 | 0 | 397 | 397 | `[Utility:5]` (881) | 397 (28.4%) |
| PubHealth, released 7B, current stack | 987 | 987 | 0 | 1 | 1 | `[Utility:5]` (986) | 1 (0.1%) |
| PopQA, released 7B, pinned stack | 1,399 | 0 | 0 | 0 | 0 | `(none)` (1,399) | 0 (0.0%) |
| PubHealth, released 7B, pinned stack | 987 | 0 | 0 | 0 | 0 | `(none)` (987) | 0 (0.0%) |
| PopQA, other checkpoint (Llama-3 8B), current stack | 1,399 | 0 | 0 | 0 | 0 | `(none)` (1,399) | 0 (0.0%) |
| PubHealth, other checkpoint (Llama-3 8B), current stack | 987 | 0 | 0 | 0 | 0 | `(none)` (987) | 0 (0.0%) |

PopQA: 1,366 of 1,399 pre-retrieval answers are the same text as on the pinned stack once token text is removed.

PubHealth: 986 of 987 pre-retrieval answers are the same text as on the pinned stack once token text is removed.

## Accuracy (%), released 7B on the current stack

| Run | Always retrieve (the run) | Pre-retrieval answer only | Retrieve only where the text has `[Retrieval]` (estimate) |
|---|---|---|---|
| PopQA, released 7B, current stack | 55.0 | 27.8 | 34.6 |
| PubHealth, released 7B, current stack | 72.2 | 70.1 | 70.0 |
