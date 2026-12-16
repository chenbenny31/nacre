"""BM25 over the functions of one snapshot: the retrieval arm sees nothing else of the repo."""

import collections
import dataclasses
import math
import re
import subprocess
from pathlib import Path

from nacre.repo_bench import source

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_PART = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
# Okapi BM25's usual constants.
K1 = 1.5
B = 0.75
# A chunk longer than this is cut, so one huge function cannot fill the whole budget.
CHUNK_CHARS = 4000


@dataclasses.dataclass(frozen=True)
class Chunk:
    path: str
    qualname: str
    text: str


def terms(text: str) -> list[str]:
    """Identifiers, and their snake_case and camelCase parts, in lower case."""
    found = []
    for word in IDENTIFIER.findall(text):
        found.append(word.lower())
        parts = [part.lower() for piece in word.split("_") for part in CAMEL_PART.findall(piece)]
        if len(parts) > 1:
            found += parts
    return found


def read_tree(repo: Path, commit: str, package: str) -> dict[str, str]:
    """The text of every Python file under package at commit, through one git process."""
    paths = [path for path in subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit, package],
        capture_output=True, text=True, check=True).stdout.splitlines() if path.endswith(".py")]
    request = "".join(f"{commit}:{path}\n" for path in paths).encode()
    output = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"], input=request,
                            capture_output=True, check=True).stdout
    texts, offset = {}, 0
    for path in paths:
        header_end = output.index(b"\n", offset)
        size = int(output[offset:header_end].split()[2])
        texts[path] = output[header_end + 1:header_end + 1 + size].decode(errors="replace")
        offset = header_end + 1 + size + 1
    return texts


def chunks(texts: dict[str, str], is_test) -> list[Chunk]:
    found = []
    for path, text in texts.items():
        if is_test(path):
            continue
        try:
            functions = source.functions(text)
        except SyntaxError:
            continue
        lines = text.splitlines(keepends=True)
        for name, function in functions.items():
            body = "".join(lines[function.def_line - 1:function.end_line])[:CHUNK_CHARS]
            found.append(Chunk(path, name, body))
    return found


class Index:
    def __init__(self, found: list[Chunk]):
        self.chunks = found
        self.counts = [collections.Counter(terms(chunk.qualname + " " + chunk.text))
                       for chunk in found]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        frequency = collections.Counter(term for count in self.counts for term in count)
        total = len(found)
        self.idf = {term: math.log(1 + (total - n + 0.5) / (n + 0.5))
                    for term, n in frequency.items()}

    def search(self, query: str, budget_chars: int,
               exclude: set[tuple[str, str]]) -> list[Chunk]:
        """The best chunks, in order, until the next would pass budget_chars."""
        wanted = set(terms(query)) & self.idf.keys()
        scored = []
        for position, (chunk, count, length) in enumerate(
                zip(self.chunks, self.counts, self.lengths)):
            if (chunk.path, chunk.qualname) in exclude:
                continue
            score = sum(self.idf[term] * count[term] * (K1 + 1)
                        / (count[term] + K1 * (1 - B + B * length / self.average))
                        for term in wanted if term in count)
            if score > 0:
                scored.append((-score, position))
        picked, used = [], 0
        for _, position in sorted(scored):
            chunk = self.chunks[position]
            if used + len(chunk.text) > budget_chars:
                break
            picked.append(chunk)
            used += len(chunk.text)
        return picked
