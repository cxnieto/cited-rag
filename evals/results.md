## Retrieval

| Search | Questions | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| bm25 | English (32) | 0.75 | 0.78 | 0.91 | 0.80 |
| dense | English (32) | 0.66 | 0.91 | 0.94 | 0.79 |
| hybrid | English (32) | 0.72 | 0.94 | 1.00 | 0.82 |
| bm25 | Spanish (22) | 0.36 | 0.55 | 0.55 | 0.45 |
| dense | Spanish (22) | 0.36 | 0.64 | 0.64 | 0.51 |
| hybrid | Spanish (22) | 0.59 | 0.59 | 0.64 | 0.61 |
| bm25 | All (54) | 0.59 | 0.69 | 0.76 | 0.65 |
| dense | All (54) | 0.54 | 0.80 | 0.81 | 0.67 |
| hybrid | All (54) | 0.67 | 0.80 | 0.85 | 0.73 |

## Refusals

| Split | Answerable, kept | Off-topic, refused | Near-miss, refused |
|---|---|---|---|
| dev | 26/27 | 2/2 | 0/8 |
| test | 25/27 | 3/4 | 0/6 |

## Citation checks

| Change made to the sentence | Accepted | Rejected |
|---|---|---|
| none (true sentence) | 19 | 1 |
| invented | 0 | 2 |
| number | 1 | 8 |
| opposite | 3 | 1 |
| entity | 0 | 5 |

## Answers

| qwen2.5, 74 questions | Answers with the expected fact | Answers without it |
|---|---|---|
| No checks | 42 | 0 |
| With checks | 27 | 0 |
