from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from cited_rag.answer import Sentence, answer, check, parse
from cited_rag.chunk import Chunk
from cited_rag.cli import main
from cited_rag.llm import LLM, LLMError
from cited_rag.web import create_app

QUESTION = "How long does the battery last?"


def says(text):
    return lambda messages: text


def ask(index, reply, question=QUESTION):
    return answer(question, index, says(reply), min_relevance=0.2)


def test_citation_after_the_full_stop_belongs_to_that_sentence():
    assert parse("It lasts 8 hours. [1] It charges fast [2][3].") == [
        Sentence("It lasts 8 hours [1].", (1,)),
        Sentence("It charges fast [2][3].", (2, 3)),
    ]


def test_supported_sentence_is_kept(index):
    result = ask(index, "The battery lasts 8 hours and charges in 45 minutes [1].")
    assert result.status == "answered"
    assert result.passages[0].chunk.ref == "robot.md:7-7"


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        ("The battery lasts 8 hours.", "no citation"),
        ("The battery lasts 8 hours [9].", "does not exist"),
        ("The battery lasts 12 hours and charges in 45 minutes [1].", "12"),
        ("The battery made by Tesla lasts 8 hours and charges in 45 minutes [1].", "Tesla"),
        ("Dragons enjoy warm soup [1].", "weak support"),
    ],
)
def test_unsupported_sentences_are_dropped(index, reply, problem):
    result = ask(index, reply)
    assert result.status == "passages_only"
    assert problem in result.dropped[0].problem


@pytest.mark.parametrize(
    ("claim", "passage", "ok"),
    [
        ("UL002 is the rule.", "| UL002 | Looks up a component every frame |", True),
        ("UL003 is the rule.", "| UL002 | Looks up a component every frame |", False),
        ("The seed makes 2500 accounts.", "The seed makes 2,500 accounts.", True),
        ("El seed crea 2.500 cuentas.", "The seed makes 2,500 accounts.", True),
        ("The seed makes 500 accounts.", "The seed makes 2,500 accounts.", False),
        ("The accuracy was 1.5.", "The accuracy was 1.6.", False),
    ],
)
def test_codes_and_thousands_are_compared_whole(index, claim, passage, ok):
    hit = replace(index.search("battery", 1)[0], chunk=Chunk("a.md", "", 1, 1, passage, ""))
    problem = check(Sentence(f"{claim} [1]", (1,)), [hit], index, min_support=-1)
    assert (problem is None) == ok


def test_good_sentence_survives_a_bad_neighbour(index):
    result = ask(index, "The battery lasts 8 hours and charges in 45 minutes [1]. It costs 99 dollars [1].")
    assert result.text.startswith("The battery lasts")
    assert len(result.dropped) == 1


def test_not_found(index):
    assert ask(index, "NOT_FOUND").status == "not_found"
    called = []
    result = answer("quantum physics lecture", index, lambda m: called.append(m), min_relevance=0.9)
    assert result.status == "not_found"
    assert not called


def test_model_down_still_returns_passages(index):
    def broken(messages):
        raise LLMError("connection refused")

    result = answer(QUESTION, index, broken, min_relevance=0.2)
    assert result.status == "passages_only"
    assert result.passages
    with pytest.raises(LLMError):
        LLM("x", "http://127.0.0.1:9", timeout=2)([])


def test_check_accepts_any_of_several_citations(index):
    hits = index.search("battery robot parcels candle", 3)
    text = "The battery lasts 8 hours and charges in 45 minutes [1][2][3]."
    assert check(Sentence(text, (1, 2, 3)), hits, index) is None


def test_web(index):
    client = TestClient(create_app(index, says("The battery lasts 8 hours and charges in 45 minutes [1].")))
    assert "cited-rag" in client.get("/").text
    assert client.get("/api/status").json() == {"files": 2, "chunks": 3}
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": QUESTION}).json()["status"] in ("answered", "not_found")


def test_cli(docs, embedder, tmp_path, capsys):
    db = ["--db", str(tmp_path / "i.db")]
    assert main([*db, "index", str(docs)], embedder) == 0
    assert main([*db, "search", "candle dawn"], embedder) == 0
    assert "sub/candle.md:3-3" in capsys.readouterr().out
    assert main([*db, "index", "missing"], embedder) == 2
    assert "not a folder" in capsys.readouterr().err
