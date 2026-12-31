# cited-rag

Ask a folder of Markdown a question, in English or Spanish. It answers with the lines it used, removes the sentences it can't back up, and says so when the answer isn't there. Everything runs on your PC.

![An answer with its two sentences, the lines each one came from, and one sentence that was left out](docs/page.png)

*An example to show the page: I wrote the three sentences by hand. The third one says something that the document does not, so it was left out.*

## How it works

```mermaid
flowchart LR
    md[Markdown] --> chunks[Chunks by heading<br/>with line numbers]
    chunks --> db[(SQLite)]
    q([Question]) --> bm25[BM25<br/>exact words]
    q --> e5[multilingual-e5-small<br/>meaning]
    db --> bm25 --> rrf[Merge by rank]
    db --> e5 --> rrf
    rrf --> read[Reranker reads the 20 best<br/>next to the question]
    read --> far{Anything close?}
    far -- no --> none([Not in the documents])
    far -- yes --> llm[Local model]
    llm --> check{Each sentence:<br/>cites, matches, supported?}
    check -- yes --> answer([Answer with lines])
    check -- no --> drop([Removed, with the reason])
```

No framework: chunking, BM25, rank fusion and the checks are a few hundred lines of Python, so every step can be read and measured.

**Every sentence is checked after the model writes it.** Its numbers and names must appear in the passage, and a second model, trained to tell whether one text follows from another, reads both together. A true sentence with the wrong number gets the right one. If nothing survives, you get the passages instead of a made-up answer.

## Install

Requires Python 3.11+ and [Ollama](https://ollama.com) for the answers. Search works without it.

```powershell
git clone https://github.com/cxnieto/cited-rag
cd cited-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ollama pull qwen2.5

cited-rag index C:\Path\To\Notes
cited-rag ask "Which variable keeps the model in VRAM?"
cited-rag serve
```

The first run downloads three small models (135 MB for the embeddings, 118 MB for the reranker and 559 MB for the sentence checks) and checks their SHA-256. With `CITED_RAG_LIGHT=1` it only uses the first one, as before. Indexing again only processes files that changed.

| Variable | Default | Used for |
|---|---|---|
| `CITED_RAG_LLM` | `qwen2.5` | Model that writes the answers |
| `CITED_RAG_LLM_URL` | `http://localhost:11434/v1` | Any server with the OpenAI chat format |
| `CITED_RAG_LLM_KEY` | none | Key, if that server needs one |
| `CITED_RAG_MODEL` | `~/.cache/cited-rag/...` | Folder of the embedding model |
| `CITED_RAG_MODELS` | `~/.cache/cited-rag` | Folder of the other two |
| `CITED_RAG_LIGHT` | none | `1` turns the reranker and the second model off |

## Evaluation

The corpus is the README of 16 of my repositories, two of them in Spanish. There are 54 questions with an answer and 20 without one. Settings were chosen on half of the questions.

### Search

| Search | All questions: Hit@1 | Hit@5 | MRR | Spanish only: Hit@1 |
|---|---|---|---|---|
| BM25 | 0.59 | 0.76 | 0.65 | 0.36 |
| Embeddings | 0.54 | 0.81 | 0.67 | 0.36 |
| Both | 0.67 | 0.85 | 0.73 | 0.59 |
| **Both, then the reranker** | **0.76** | **0.96** | **0.85** | **0.82** |

What I learned getting there:

- **The reranker fixed Spanish, not English.** Hit@5 on Spanish questions about English documents went from 0.64 to 0.95. On English questions it stayed the same or lost one (1.00 to 0.97).
- **My first hybrid search was worse than embeddings alone** (Hit@1 0.52 against 0.57). BM25 was matching words like "the" and "de", and a Spanish question shares few words with an English document. Dropping those words and giving BM25 half the weight fixed it.
- **A paragraph alone doesn't say what it is about.** "120 steps per second" never mentions parkour. Adding the first sentence of the document to each chunk was part of the jump from 0.52 to 0.67.

### Saying no

| Questions | Handled by the similarity threshold |
|---|---|
| With an answer, not refused | 52/54 |
| Off-topic ("capital of Australia") | 5/6 refused |
| Near-miss ("does Wickwarden have multiplayer?") | 0/14 refused |

A threshold only catches questions about something else. When the topic is right but the fact isn't there, the similarity is as high as in a good match, so that has to be caught by the model and the sentence checks.

### Sentence checks

40 sentences written by hand, half true and half altered:

| Sentence | Accepted | Rejected |
|---|---|---|
| True | 19 | 1 |
| Wrong number | 0 | 9 |
| Wrong name | 0 | 5 |
| Invented | 1 | 1 |
| Says the opposite | 0 | 4 |

Comparing embeddings let 3 of the 4 opposites through, because "stored in plain text" and "stored hashed" are about the same thing. The second model rejects the four. The rule was chosen looking at these same sentences, so treat it as a best case.

### Answers with a real model

The same 74 questions, answered by Qwen2.5 7B (Q4_K_M, temperature 0) on llama.cpp. An answer is right when it contains the expected fact.

| 54 questions with an answer | Right | Wrong | No answer |
|---|---|---|---|
| Model alone, before the reranker | 42 | 0 | 12 |
| After the checks, before | 27 | 0 | 27 |
| **Model alone, now** | 47 | 2 | 5 |
| **After the checks, now** | **41** | 2 | 11 |

It also said that the answer wasn't there in all 20 questions without one, including the 14 near-misses that the threshold can't catch.

- **The checks used to remove 15 right answers. Now they remove 6:** 3 that the second model reads as contradicted, 2 refused by the relevance threshold and 1 whose number was not in the cited passage.
- **They stopped neither of the 2 wrong ones.** One says that the passages do not specify the answer, and the other gives a true sentence that is not the answer. With this model the checks still cost more than they save.
- Measuring this uncovered a bug: `UL002` was read as `002`, and `2500` didn't match `2,500`.

The checks matter when the model is weak. With SmolLM2 (135M parameters), which gets almost everything wrong, they let through 4 of its 66 wrong replies, but also removed its 8 right ones, because it doesn't cite. That run is from before the reranker and the second model.

`python evals/run_evals.py --llm` repeats this with whatever `CITED_RAG_LLM` points to. On 4 CPU cores without a GPU it takes about an hour.

Full tables: [`evals/results.md`](evals/results.md).

## Limitations

- **The two extra models take time and memory.** On 4 CPU cores, a search takes about 1.3 s and each sentence about 1.8 s more. `CITED_RAG_LIGHT=1` avoids both.
- **The checks read one passage at a time.** A sentence that joins facts from two passages may be dropped, and so may a very short one, such as "With the Space key".
- **Results change a little between processors.** The embedding model is quantized. With the same versions, three of four CI machines gave the numbers above and one gave Hit@1 0.61 and Hit@5 0.83, and its similarity threshold refused fewer off-topic questions.
- The numbers come from 74 questions about 16 short files. With 22 questions in Spanish, one more or one less moves its Hit@1 by 0.05.
- Only Markdown. BM25 goes over every passage in memory, which is fine for thousands of them, not for millions.

## Development

```powershell
pytest -q
ruff check . ; ruff format --check .
python evals/run_evals.py --write
```

The tests use small fakes and don't download anything.

## License

MIT. The embedding model is [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT), in the ONNX version by Xenova. The reranker is [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (Apache 2.0) and the second model is [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) (MIT), also in the ONNX version by Xenova.
