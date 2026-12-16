"""The repo task prompt, the same in both arms except for the retrieved functions, and the
function taken back out of the reply."""

import ast
import textwrap

from nacre.extract import extract_code
from nacre.repo_bench import retrieve, source

SYSTEM = "You are an expert Python developer working in an existing repository."
REMOVED = "...  # body removed: write it"


def window(text: str, qualname: str, budget_chars: int) -> str:
    """The file with the target's body removed, cut to budget_chars around the target.

    Lines are taken outward from the target, one above and one below in turn, so the code
    nearest the target stays; a cut is marked with a comment.
    """
    stubbed = source.stub(text, qualname, REMOVED)
    lines = stubbed.splitlines(keepends=True)
    function = source.functions(stubbed)[qualname]
    first, last = function.def_line - 1, function.end_line
    used = sum(len(line) for line in lines[first:last])
    above, below = first - 1, last
    while above >= 0 or below < len(lines):
        took = False
        for side in ("above", "below"):
            index = above if side == "above" else below
            if 0 <= index < len(lines) and used + len(lines[index]) <= budget_chars:
                used += len(lines[index])
                took = True
                if side == "above":
                    above -= 1
                else:
                    below += 1
        if not took:
            break
    kept = lines[above + 1:below]
    head = ["# ... earlier lines of the file left out\n"] if above >= 0 else []
    tail = ["# ... later lines of the file left out\n"] if below < len(lines) else []
    return "".join(head + kept + tail)


def messages(path: str, qualname: str, file_window: str,
             retrieved: list[retrieve.Chunk]) -> list[dict]:
    name = qualname.rsplit(".", 1)[-1]
    parts = [f"Here is `{path}` from the repository, with the body of `{qualname}` removed:\n\n"
             f"```python\n{file_window}```\n"]
    if retrieved:
        listing = "\n\n".join(f"# {chunk.path}: {chunk.qualname}\n{chunk.text.rstrip()}"
                              for chunk in retrieved)
        parts.append("Other functions from the same repository, which may help:\n\n"
                     f"```python\n{listing}\n```\n")
    parts.append(f"Write the complete `{name}` so the repository's tests for it pass. Reply with "
                 f"the whole function, from its `def` line, without decorators, in one "
                 f"```python code block.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


def definition(answer: str, qualname: str) -> str | None:
    """The last def of the target's name in the reply's code, from its def line, or None."""
    code = extract_code(answer)
    if code is None:
        return None
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return None
    name = qualname.rsplit(".", 1)[-1]
    found = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    if not found:
        return None
    node = max(found, key=lambda node: node.lineno)
    lines = textwrap.dedent(code).splitlines(keepends=True)
    return textwrap.dedent("".join(lines[node.lineno - 1:node.end_lineno])).rstrip("\n") + "\n"
