"""Prints questions.json statistics and checks that every expected passage really exists in the corpus."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent


def load() -> list[dict]:
    questions = json.loads((ROOT / "questions.json").read_text("utf-8"))
    for q in questions:
        if q["file"]:
            text = (ROOT / "corpus" / q["file"]).read_text("utf-8")
            assert q["passage"] in text, f"passage not in {q['file']}: {q['passage']}"
    return questions


if __name__ == "__main__":
    print(Counter((q["split"], q["lang"], bool(q["file"])) for q in load()))
