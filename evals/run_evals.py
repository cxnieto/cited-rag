"""Scores retrieval, refusals and, with --llm, the answers. Thresholds are read on 'dev' and reported on 'test'."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from questions import load

from cited_rag.answer import Sentence, answer, build_messages, parse, verify
from cited_rag.chunk import Chunk
from cited_rag.embed import E5
from cited_rag.index import Hit, Index
from cited_rag.judge import Entailment, Reranker
from cited_rag.llm import LLM

ROOT = Path(__file__).parent


def holds(chunk: Chunk, file: str, passage: str) -> bool:
    if chunk.path != file:
        return False
    source = (ROOT / "corpus" / file).read_text("utf-8").splitlines()
    return passage in "\n".join(source[chunk.start - 1 : chunk.end])


def rank(index: Index, q: dict, mode: str) -> int | None:
    for i, hit in enumerate(index.search(q["question"], 10, mode), 1):
        if holds(hit.chunk, q["file"], q["passage"]):
            return i
    return None


def retrieval(index: Index, questions: list[dict]) -> tuple[list[str], float]:
    rows = ["| Search | Questions | Hit@1 | Hit@3 | Hit@5 | MRR |", "|---|---|---|---|---|---|"]
    best = 0.0
    modes = ("bm25", "dense", "hybrid", "rerank")
    found = {(q["question"], mode): rank(index, q, mode) for q in questions for mode in modes}
    for lang, label in (("en", "English"), ("es", "Spanish"), (None, "All")):
        group = [q for q in questions if lang in (None, q["lang"])]
        for mode in modes:
            ranks = [found[q["question"], mode] for q in group]
            at = [sum(r is not None and r <= k for r in ranks) / len(ranks) for k in (1, 3, 5)]
            mrr = sum(1 / r for r in ranks if r) / len(ranks)
            rows.append(f"| {mode} | {label} ({len(group)}) | {' | '.join(f'{v:.2f}' for v in at)} | {mrr:.2f} |")
            best = at[2]
    return rows, best


def refusals(index: Index, questions: list[dict]) -> list[str]:
    rows = ["| Split | Answerable, kept | Off-topic, refused | Near-miss, refused |", "|---|---|---|---|"]
    for split in ("dev", "test"):
        cells = []
        for kind in ("answerable", "off-topic", "near-miss"):
            group = [q for q in questions if q["split"] == split and q["kind"] == kind]
            refused = sum(answer(q["question"], index).status == "not_found" for q in group)
            cells.append(f"{len(group) - refused if kind == 'answerable' else refused}/{len(group)}")
        rows.append(f"| {split} | {' | '.join(cells)} |")
    return rows


def claims(index: Index, entails: Entailment) -> list[str]:
    """Hand-written true sentences and altered versions, each citing the right passage."""
    results: dict[str, list[bool]] = {}
    for c in json.loads((ROOT / "claims.json").read_text("utf-8")):
        chunk = next(x for x in index.chunks if holds(x, c["file"], c["passage"]))
        problem = verify(Sentence(f"{c['claim']} [1]", (1,)), [Hit(chunk, 1, 1)], index, entails).problem
        results.setdefault(c["change"] or "none (true sentence)", []).append(problem is None)
    rows = ["| Change made to the sentence | Accepted | Rejected |", "|---|---|---|"]
    return rows + [f"| {k} | {sum(v)} | {len(v) - sum(v)} |" for k, v in results.items()]


def answers(index: Index, questions: list[dict], llm: LLM, entails: Entailment) -> list[str]:
    raw_right = raw_wrong = right = wrong = 0
    for q in questions:
        reply = llm(build_messages(q["question"], index.search(q["question"])))
        said = " ".join(s.text for s in parse(reply))
        result = answer(q["question"], index, lambda _, reply=reply: reply, entails=entails)
        for text, checked in ((said, False), (result.text, True)):
            if not text or "NOT_FOUND" in text:
                continue
            good = bool(q["answer"] and re.search(q["answer"], text, re.I))
            if checked:
                right, wrong = right + good, wrong + (not good)
            else:
                raw_right, raw_wrong = raw_right + good, raw_wrong + (not good)
    n = len(questions)
    return [
        f"| {llm.model}, {n} questions | Answers with the expected fact | Answers without it |",
        "|---|---|---|",
        f"| No checks | {raw_right} | {raw_wrong} |",
        f"| With checks | {right} | {wrong} |",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also score answers with the configured model")
    parser.add_argument("--write", action="store_true", help="save evals/results.md")
    ns = parser.parse_args()
    questions = load()
    index, entails = Index(":memory:", E5(), Reranker()), Entailment()
    index.update(ROOT / "corpus")
    table, best = retrieval(index, [q for q in questions if q["file"]])
    report = ["## Retrieval", "", *table, "", "## Refusals", "", *refusals(index, questions)]
    report += ["", "## Citation checks", "", *claims(index, entails)]
    if ns.llm:
        report += ["", "## Answers", "", *answers(index, questions, LLM(timeout=900), entails)]
    text = "\n".join(report) + "\n"
    print(text)
    if ns.write:
        (ROOT / "results.md").write_text(text, "utf-8", newline="\n")
    # Quantized embeddings change slightly with the processor: Hit@5 has been 0.83 and 0.85 on CI machines.
    return 0 if best >= 0.90 else 1


if __name__ == "__main__":
    raise SystemExit(main())
