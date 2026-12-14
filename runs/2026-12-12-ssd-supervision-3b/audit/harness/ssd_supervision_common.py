"""The one form every training reply of the 3B supervision study takes, shared by gates A and B."""

import ast
import io
import tokenize

from nacre import prompts
from nacre.distill import train


def strip_comments(code: str) -> str | None:
    """The code without its comments, or None when that would change its syntax tree.

    Comments are found by Python's tokenizer, so strings and docstrings stay as they are.
    """
    try:
        tree = ast.dump(ast.parse(code))
        comments = [
            token
            for token in tokenize.generate_tokens(io.StringIO(code).readline)
            if token.type == tokenize.COMMENT
        ]
    except (SyntaxError, tokenize.TokenError, IndentationError, ValueError):
        return None
    lines = code.splitlines(keepends=True)
    for token in reversed(comments):
        (row, start), (_, end) = token.start, token.end
        line = lines[row - 1]
        kept = (line[:start] + line[end:]).rstrip()
        # A line that held only a comment goes; one with code keeps its code.
        lines[row - 1] = kept + "\n" if kept else ""
    stripped = "".join(lines)
    try:
        same = ast.dump(ast.parse(stripped)) == tree
    except SyntaxError:
        return None
    return stripped if same else None


def fenced(code: str) -> str:
    return f"```python\n{code.rstrip()}\n```"


def normalize(code: str) -> tuple[str, bool]:
    """The training reply for a program, and whether its comments could be removed."""
    stripped = strip_comments(code)
    return fenced(code if stripped is None else stripped), stripped is not None


def training_messages(problem, reply: str) -> list[dict]:
    messages = prompts.messages(problem.content, problem.starter_code)
    return messages + [{"role": "assistant", "content": reply}]


def fits(tokenizer, messages: list[dict], max_length: int) -> bool:
    """The trainer's own rule: it drops an exchange longer than max_length."""
    return train.encode(tokenizer, messages, max_length) is not None
