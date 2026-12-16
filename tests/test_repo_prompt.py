import subprocess

from nacre.repo_bench import check, prompt, retrieve

FILE = "".join(f"CONSTANT_{n} = {n}\n" for n in range(40)) + (
    "\n\ndef area(width, height):\n    \"\"\"Area of a rectangle.\"\"\"\n"
    "    width = abs(width)\n    return width * height\n\n\n") + "".join(
    f"LATER_{n} = {n}\n" for n in range(40))


def test_window_removes_the_body_and_keeps_nearby_lines():
    shown = prompt.window(FILE, "area", 300)
    assert "def area(width, height):" in shown and '"""Area of a rectangle."""' in shown
    assert "width = abs(width)" not in shown and prompt.REMOVED in shown
    assert "CONSTANT_39" in shown and "CONSTANT_0 " not in shown and "LATER_0" in shown
    assert shown.startswith("# ... earlier") and shown.endswith("left out\n")
    assert prompt.window(FILE, "area", 10**6).count("left out") == 0


def test_definition_takes_the_last_def_of_the_name_without_decorators():
    reply = ("Here:\n```python\nclass Shape:\n    @staticmethod\n    def area(w, h):\n"
             "        return 0\n\n    def area(w, h):\n        return w * h\n```\n")
    assert prompt.definition(reply, "Shape.area") == "def area(w, h):\n    return w * h\n"
    assert prompt.definition("no code", "area") is None
    assert prompt.definition("```python\ndef other():\n    pass\n```", "area") is None
    assert prompt.definition("```python\ndef area(:\n```", "area") is None


def test_messages_differ_only_by_the_retrieved_block():
    chunk = retrieve.Chunk("pkg/b.py", "helper", "def helper():\n    return 1\n")
    direct = prompt.messages("pkg/a.py", "Shape.area", "x = 1\n", [])
    with_retrieval = prompt.messages("pkg/a.py", "Shape.area", "x = 1\n", [chunk])
    assert direct[0] == with_retrieval[0]
    assert "Other functions" not in direct[1]["content"]
    assert "# pkg/b.py: helper\ndef helper():" in with_retrieval[1]["content"]
    assert "Write the complete `area`" in direct[1]["content"]


def test_terms_split_identifiers():
    assert retrieve.terms("parseHTTPHeader snake_case") == [
        "parsehttpheader", "parse", "http", "header", "snake_case", "snake", "case"]


def test_search_ranks_matches_excludes_and_keeps_the_budget():
    chunks = [retrieve.Chunk("a.py", "rectangle_area", "def rectangle_area(w, h):\n    return w*h"),
              retrieve.Chunk("b.py", "circle_area", "def circle_area(r):\n    return 3.14*r*r"),
              retrieve.Chunk("c.py", "parse", "def parse(text):\n    return text.split()")]
    index = retrieve.Index(chunks)
    assert [c.qualname for c in index.search("rectangle area", 1000, set())] == [
        "rectangle_area", "circle_area"]
    assert [c.qualname for c in index.search("rectangle area", 1000,
                                             {("a.py", "rectangle_area")})] == ["circle_area"]
    assert index.search("rectangle area", 10, set()) == []


def test_read_tree_and_chunks_skip_tests(tmp_path):
    for name, text in [("pkg/a.py", "def f():\n    return 1\n"),
                       ("pkg/tests/test_a.py", "def test_f():\n    pass\n"),
                       ("pkg/notes.txt", "x")]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    for arguments in (["init", "-q"], ["add", "."],
                      ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True)
    texts = retrieve.read_tree(tmp_path, "HEAD", "pkg")
    assert set(texts) == {"pkg/a.py", "pkg/tests/test_a.py"}
    assert texts["pkg/a.py"] == "def f():\n    return 1\n"
    assert retrieve.chunks(texts, check.is_test) == [
        retrieve.Chunk("pkg/a.py", "f", "def f():\n    return 1\n")]
