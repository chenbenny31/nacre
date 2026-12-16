import subprocess
import sys
import textwrap

from nacre.repo_bench import check, history, source

MODULE = textwrap.dedent('''\
    import functools


    def plain(x):
        """Doubles."""
        y = x * 2
        return y


    class Outer:
        class Inner:
            @functools.cache
            def method(self, x):
                # a comment
                z = x + 1
                return z

        def one(self): return 1
''')


def test_functions_reach_nested_methods_and_skip_docstrings():
    found = source.functions(MODULE)
    assert set(found) == {"plain", "Outer.Inner.method", "Outer.one"}
    assert found["plain"].body_line == 6 and found["plain"].statements == 2
    assert found["Outer.Inner.method"].def_line == 13
    assert found["Outer.one"].body_line == found["Outer.one"].def_line


def test_changed_ignores_comments_and_docstrings_but_not_code():
    reworded = MODULE.replace('"""Doubles."""', '"""Twice x."""').replace("# a comment", "")
    assert source.changed(MODULE, reworded) == []
    assert source.changed(MODULE, MODULE.replace("x + 1", "x + 2")) == ["Outer.Inner.method"]
    assert set(source.changed(None, MODULE)) == {"plain", "Outer.Inner.method", "Outer.one"}


def test_stub_keeps_signature_and_docstring():
    stubbed = source.stub(MODULE, "plain")
    namespace = {}
    exec(compile(stubbed, "m", "exec"), namespace)
    assert namespace["plain"].__doc__ == "Doubles."
    assert "y = x * 2" not in stubbed and "raise NotImplementedError" in stubbed
    assert source.functions(stubbed)["Outer.Inner.method"].statements == 2


def test_replace_keeps_decorators_and_reindents():
    replaced = source.replace(MODULE, "Outer.Inner.method", "def method(self, x):\n  return 7\n")
    assert "        @functools.cache\n        def method(self, x):\n          return 7" in replaced
    namespace = {}
    exec(compile(replaced, "m", "exec"), namespace)
    assert namespace["Outer"].Inner().method(0) == 7
    assert source.definition(MODULE, "plain").startswith("def plain(x):")


def commit(sha, date, parent="p"):
    return history.Commit(sha, parent, date, date, sha)


def test_split_holds_out_after_the_release_day_and_matches_the_count():
    commits = [commit(str(day), f"2026-12-{day:02d}T12:00:00Z") for day in range(1, 9)]
    development, held_out = history.split(commits, "2026-12-05")
    assert [c.sha for c in held_out] == ["6", "7", "8"]
    assert [c.sha for c in development] == ["3", "4", "5"]
    development, held_out = history.split([commit("0", "x", None)] + commits[:5], None)
    assert [c.sha for c in development] == ["2", "3"] and [c.sha for c in held_out] == ["4", "5"]


def test_pull_request_numbers_and_test_ids():
    assert history.pull_request("Fix a bug (#30655)") == 30655
    assert history.pull_request("Fixed #123 -- thing") is None
    pytest_repo = check.Repo("r", None, "", "pkg", "pytest", None, "", "")
    django_repo = check.Repo("r", None, "", "django", "django", None, "", "")
    assert check.test_id(pytest_repo, "a/tests/test_b.py", "TestC.test_d") == \
        "a/tests/test_b.py::TestC::test_d"
    assert check.test_id(pytest_repo, "a/tests/test_b.py", "Helper.test_d") is None
    assert check.test_id(django_repo, "tests/app/tests.py", "C.test_d") == "app.tests.C.test_d"
    assert check.is_test("a/tests/helpers.py") and not check.is_test("a/testing.py")


def test_outcome_parsers(tmp_path):
    report = tmp_path / "j.xml"
    report.write_text(
        '<testsuites><testsuite>'
        '<testcase classname="a.test_b" name="test_p[1]"/>'
        '<testcase classname="a.test_b" name="test_p[2]"><failure/></testcase>'
        '<testcase classname="a.test_b.TestC" name="test_q"/>'
        '<testcase classname="a.test_b" name="test_s"><skipped/></testcase>'
        '</testsuite></testsuites>')
    tests = ["a/test_b.py::test_p", "a/test_b.py::TestC::test_q", "a/test_b.py::test_s",
             "a/test_b.py::test_gone"]
    assert check.pytest_outcomes(report, tests) == dict(zip(tests, [
        "failed", "passed", "skipped", "missing"]))
    output = ("test_a (app.tests.C.test_a) ... ok\n"
              "test_b (app.tests.C.test_b)\nA docstring. ... FAIL\n"
              "test_c (app.tests.C.test_c) ... skipped 'no db'\n")
    labels = ["app.tests.C.test_a", "app.tests.C.test_b", "app.tests.C.test_c"]
    assert check.django_outcomes(output, labels) == dict(zip(labels, [
        "passed", "failed", "skipped"]))


def git(repo, *arguments):
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True)


def test_a_commit_with_a_function_and_its_test_becomes_a_task(tmp_path):
    repo_path = tmp_path / "repo"
    (repo_path / "pkg").mkdir(parents=True)
    (repo_path / "tests").mkdir()
    git(repo_path, "init", "-q")
    git(repo_path, "config", "user.email", "t@t")
    git(repo_path, "config", "user.name", "t")
    (repo_path / "pkg/__init__.py").write_text("")
    (repo_path / "pkg/mod.py").write_text(
        "def area(w, h):\n    w = abs(w)\n    return w * h\n\n\n"
        "def unchanged(x):\n    x += 1\n    return x\n")
    (repo_path / "tests/test_mod.py").write_text(
        "from pkg.mod import area\n\n\ndef test_area():\n    assert area(2, 3) == 6\n")
    git(repo_path, "add", ".")
    git(repo_path, "commit", "-qm", "first")
    (repo_path / "pkg/mod.py").write_text(
        "def area(w, h):\n    w, h = abs(w), abs(h)\n    return w * h\n\n\n"
        "def unchanged(x):\n    x += 1\n    return x\n")
    (repo_path / "tests/test_mod.py").write_text(
        "from pkg.mod import area\n\n\ndef test_area():\n    assert area(2, -3) == 6\n")
    git(repo_path, "commit", "-qam", "second")
    head = subprocess.run(["git", "-C", str(repo_path), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    repo = check.Repo("toy", repo_path, head, "pkg", "pytest", None, "", sys.executable)
    [first, second] = history.first_parent(repo_path, head)
    assert first.parent is None and second.parent == first.sha
    found = check.candidates(repo, second, "held-out")
    assert [(c.path, c.qualname, c.new, c.tests) for c in found] == [
        ("pkg/mod.py", "area", False, ("tests/test_mod.py::test_area",))]
    [result] = check.check_commit(repo, second.sha, found, tmp_path / "scratch")
    assert result.passing == ("tests/test_mod.py::test_area",)
    assert result.stub_fails and result.previous_fails and result.reason is None
    assert not (tmp_path / "scratch" / second.sha[:12]).exists()
