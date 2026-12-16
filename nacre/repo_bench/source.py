"""Functions in Python source: find them, tell whether one changed, and swap in another body."""

import ast
import dataclasses
import textwrap


@dataclasses.dataclass(frozen=True)
class Function:
    """Line numbers are 1-based and inclusive; def_line skips decorators."""

    qualname: str
    def_line: int
    body_line: int
    end_line: int
    indent: int
    body_indent: int
    # The body as an AST dump without its docstring, so comments and layout do not count.
    normalized: str
    statements: int


def functions(text: str) -> dict[str, Function]:
    """Module-level functions and methods of classes at any depth; not functions in functions."""
    found = {}

    def visit(nodes, prefix):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                if docstring(node) is not None and len(body) > 1:
                    body = body[1:]
                found[prefix + node.name] = Function(
                    prefix + node.name, node.lineno, body[0].lineno, node.end_lineno,
                    node.col_offset, body[0].col_offset,
                    ast.dump(ast.Module(body, []), annotate_fields=False), len(body))

    visit(ast.parse(text).body, "")
    return found


def docstring(node) -> str | None:
    return ast.get_docstring(node, clean=False)


def changed(before: str | None, after: str) -> list[str]:
    """Functions of after that are new or whose body differs from before."""
    old = functions(before) if before is not None else {}
    return [name for name, function in functions(after).items()
            if name not in old or old[name].normalized != function.normalized]


def stub(text: str, qualname: str, body: str = "raise NotImplementedError") -> str:
    """The function keeps its signature and docstring; the rest of its body becomes body."""
    function = functions(text)[qualname]
    lines = text.splitlines(keepends=True)
    replacement = textwrap.indent(body.rstrip("\n") + "\n", " " * function.body_indent)
    return "".join(lines[:function.body_line - 1] + [replacement] + lines[function.end_line:])


def replace(text: str, qualname: str, definition: str) -> str:
    """Put definition, a complete def without decorators, where the function's def was.

    The decorators above the def stay.
    """
    function = functions(text)[qualname]
    lines = text.splitlines(keepends=True)
    moved = textwrap.indent(textwrap.dedent(definition).rstrip("\n") + "\n",
                            " " * function.indent)
    return "".join(lines[:function.def_line - 1] + [moved] + lines[function.end_line:])


def definition(text: str, qualname: str) -> str:
    """The function's source from its def line to its end, without decorators."""
    function = functions(text)[qualname]
    return "".join(text.splitlines(keepends=True)[function.def_line - 1:function.end_line])
