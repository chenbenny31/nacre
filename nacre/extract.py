"""Take the code out of a model reply (design §5.2)."""

import ast
import hashlib

FENCE = "```"


def extract_code(response_text: str) -> str | None:
    """lcb_runner's rule: the lines between the last two lines that hold a fence.

    None, the design's `no_code`, when the reply has fewer than two such lines.
    """
    lines = response_text.split("\n")
    fence_lines = [index for index, line in enumerate(lines) if FENCE in line]
    if len(fence_lines) < 2:
        return None
    return "\n".join(lines[fence_lines[-2] + 1 : fence_lines[-1]])


def code_hash(code: str) -> str:
    """One hash for programs that differ only in comments and layout."""
    try:
        normalized = ast.unparse(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        # Code that does not parse is compared as written.
        normalized = code
    return hashlib.sha256(normalized.encode()).hexdigest()
