"""Splits Markdown by heading and keeps the line numbers, so a citation can point to the exact place."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 900
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_NOISE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<[^>\n]+>")


@dataclass(frozen=True)
class Chunk:
    path: str
    heading: str
    start: int
    end: int
    text: str
    about: str = ""

    @property
    def ref(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"

    @property
    def indexed(self) -> str:
        """What gets searched: a loose paragraph no longer says what document it came from, so that goes first."""
        name = self.path.rsplit("/", 1)[-1].removesuffix(".md")
        return f"{name}: {self.about}\n{self.heading}\n{self.text}"


def describe(source: str) -> str:
    """The first real sentence of a document, which in a README says what the thing is."""
    for line in source.splitlines():
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", _NOISE.sub("", line)).strip(" >*")
        if len(plain) > 40 and not line.startswith("#"):
            return plain[:200]
    return ""


def split(path: str, source: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    block: list[tuple[int, str]] = []
    fenced = False
    about = describe(source)

    def flush() -> None:
        lines = [(n, _NOISE.sub("", line).rstrip()) for n, line in block]
        block.clear()
        while lines and not lines[0][1].strip():
            lines.pop(0)
        while lines and not lines[-1][1].strip():
            lines.pop()
        text = "\n".join(line for _, line in lines)
        if re.search(r"\w", text):
            chunks.append(Chunk(path, " > ".join(h for _, h in stack), lines[0][0], lines[-1][0], text, about))

    for n, line in enumerate(source.splitlines(), 1):
        if _FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading[1])
            stack[:] = [item for item in stack if item[0] < level] + [(level, heading[2])]
            continue
        size = sum(len(text) + 1 for _, text in block)
        if size + len(line) > max_chars or (not line.strip() and size > max_chars // 2 and not fenced):
            flush()
        block.append((n, line))
    flush()
    return chunks
