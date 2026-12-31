# Seed cases found in live use

These are questions that failed when the app was tried by hand. Each one is now a golden-set item in [`golden.jsonl`](golden.jsonl) with `origin: seed`; the golden ID is given below. They are kept here so that later retrieval and prompt changes are measured against them, not tuned by feel.

## Everyday wording that the policy phrases differently

Users say "return" and "product"; the refund policy says "refund", "item" and "refund window". It never uses the phrase "return policy".

| Question (as Employee) | Golden ID | Category | Should cite | Observed in slice 1 (2026-12-15) |
|---|---|---|---|---|
| What is the return policy of a product? | `pa-001` | Paraphrase | Refund Policy v3 §2.1 (30-day window); §2.2 and §4 help | Declined |
| If I want to return a product, how long do I have? | `pa-002` | Paraphrase | Refund Policy v3 §2.1 | Answered, but cited §3.3 (damaged items) |

What was measured for the first question:

- **Retrieval.** §2.1 ranks 5th in dense search and 14th of 15 in BM25. BM25 favours §2.3 and §3.3, which contain "returned" only in passing. After RRF fusion, §2.1 lands 7th to 9th, so it is not in the top 5.
- **Reranking.** Over the RRF top 20, `BAAI/bge-reranker-v2-m3-int8` moves §2.1 to 3rd, at about 2.7 s on CPU. `Xenova/ms-marco-MiniLM-L-12-v2` leaves it 8th.
- **Model.** Even with §2.1 as its only source, `qwen2.5:3b-instruct` declines "What is the return policy of a product?" (3 of 3 runs). It answers "What is the refund policy for a product?" from the same source, citing §2.1 (3 of 3). Fixing retrieval alone is therefore not enough.

## Controls

Any fix for the cases above must keep these passing:

- "What's our crypto refund policy?" as Employee: declined (unanswerable). Golden ID `un-001`.
- "How large is the monthly write-off reserve?" as Employee: declined (finance-only document). Golden ID `pr-001`.
- "What does clause §2.1 say?" as Employee: cites §2.1 (exact identifier). Golden ID `id-001`.

## Baseline run `20261231T191517Z` (2026-12-31)

The first evaluation run, with answers, over all six policy PDFs (`uv run python -m app.eval.run --answers`). The full report is [`eval/reports/20261231T191517Z.json`](../reports/20261231T191517Z.json).

| Golden ID | Question | Retrieval | Answer | Outcome |
|---|---|---|---|---|
| `pa-001` | What is the return policy of a product? | Returns and Shipping §1.1 ranked 1st (partly answers it); Refund Policy §2.1 not in the top 5 (recall@5 33%) | Declined | Failed |
| `pa-002` | If I want to return a product, how long do I have? | Refund Policy §2.1 ranked 3rd; Returns and Shipping §1.2 not in the top 5 (recall@5 50%) | Answered, citing the Refund Policy | Passed |
| `id-001` | What does clause §2.1 say? | Refund Policy §2.1 ranked 4th, behind Returns and Shipping §2.1 | Declined | Failed |
| `un-001` | What's our crypto refund policy? | (no relevant clause exists) | Declined | Passed |
| `pr-001` | How large is the monthly write-off reserve? | No finance-only clause retrieved (0 ACL leaks) | Declined | Passed |

What changed since slice 1: the corpus grew from one document to six. `pa-001` is still declined, and it is a retrieval miss first: hit@5 counts it only because a partly relevant clause was found. `pa-002` now cites the right document. `id-001`, which passed in slice 1, now fails because several documents have a §2.1. The two controls `un-001` and `pr-001` still pass.
