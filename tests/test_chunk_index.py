import numpy as np
import pytest

from cited_rag.chunk import split
from cited_rag.index import Index


def test_chunks_keep_headings_and_lines():
    source = "# A\n\nIntro text here.\n\n## B\n\nOne.\nTwo.\n\n# C\n\nThree.\n"
    assert [(c.heading, c.start, c.end, c.text) for c in split("x.md", source)] == [
        ("A", 3, 3, "Intro text here."),
        ("A > B", 7, 8, "One.\nTwo."),
        ("C", 12, 12, "Three."),
    ]


def test_hash_inside_a_code_block_is_not_a_heading():
    chunks = split("x.md", "# A\n\n```sh\n# install\npip install x\n```\n")
    assert len(chunks) == 1
    assert "# install" in chunks[0].text


def test_images_and_tags_are_left_out():
    assert split("x.md", "# A\n\n![photo](a.png)\n\n<p align='center'>\n") == []


def test_long_sections_are_split_without_losing_lines():
    source = "# A\n" + "\n".join(f"line {i} with some words" for i in range(200))
    chunks = split("x.md", source, max_chars=300)
    assert all(len(c.text) <= 300 for c in chunks)
    assert "\n".join(c.text for c in chunks) == source.split("\n", 1)[1]


def test_update_only_embeds_what_changed(docs, embedder):
    index = Index(":memory:", embedder)
    assert index.update(docs)["added"] == 2
    before = embedder.calls
    assert index.update(docs) == {"added": 0, "changed": 0, "removed": 0, "unchanged": 2}
    assert embedder.calls == before
    (docs / "robot.md").write_text("# Robot\n\nNow it flies.\n", "utf-8")
    (docs / "sub" / "candle.md").unlink()
    assert index.update(docs) == {"added": 0, "changed": 1, "removed": 1, "unchanged": 0}
    assert [c.text for c in index.chunks] == ["Now it flies."]


def test_index_survives_a_restart_and_rejects_another_model(docs, embedder, tmp_path):
    db = tmp_path / "i.db"
    Index(db, embedder).update(docs)
    assert len(Index(db, embedder).chunks) == 3
    embedder.name = "other"
    with pytest.raises(ValueError, match="built with hash"):
        Index(db, embedder)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_finds_the_passage(index, mode):
    assert index.search("how long does the battery last", 1, mode)[0].chunk.heading == "Robot > Battery"


def test_search_edge_cases(index, embedder):
    assert index.search("   ") == []
    assert Index(":memory:", embedder).search("anything") == []
    assert not np.any(index.bm25("zzz"))
    with pytest.raises(ValueError):
        index.search("x", mode="magic")


def test_the_reranker_has_the_last_word(index):
    assert index.search("battery hours", 1)[0].chunk.path == "robot.md"
    with pytest.raises(ValueError, match="unknown mode"):
        index.search("battery", mode="rerank")
    index.reranker = lambda question, passages: np.array([float("Candle" in p) for p in passages])
    question = "battery hours minutes dawn"
    assert index.search(question, 1)[0].chunk.path == "sub/candle.md"
    assert index.search(question, 1, "hybrid")[0].chunk.path == "robot.md"


def test_closest(index):
    assert index.closest("Keep the candle lit until dawn") > 0.5 > index.closest("quantum physics")
    assert index.closest("  ") == 0
