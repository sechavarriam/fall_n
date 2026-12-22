#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/type_chains.py, the check of the type chains that users write.

Run: py -3.12 tools/lint/test_type_chains.py
(or py -3.12 -m pytest tools/lint/test_type_chains.py)
"""
import contextlib
import io
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import type_chains  # noqa: E402


def findings(code: str) -> list[tuple[str, str]]:
    listing = type_chains.Listing("examples/x/main.cpp", 1, code)
    return [(f.rule, f.text) for f in type_chains.check_listing(listing)]


def test_two_arguments_pass_and_three_are_reported():
    assert findings("std::array<double, 3> a;\n") == []
    assert findings("Eigen::Matrix<double, 6, 6> m;\n") == [
        ("ARGS", "Eigen::Matrix<double, 6, 6>")]


def test_nesting_counts_the_levels_of_one_written_type():
    assert findings("std::vector<std::vector<int>> v;\n") == []
    assert findings("std::vector<std::vector<std::array<int, 2>>> v;\n") == [
        ("NEST", "std::vector<std::vector<std::array<int, 2>>>")]


def test_lists_inside_a_decltype_nest_in_the_list_around_it():
    code = "static_assert(std::is_const_v<std::remove_reference_t<decltype(f<int>())>>);\n"
    assert [rule for rule, _ in findings(code)] == ["NEST"]


def test_commas_of_a_function_type_are_not_arguments():
    assert findings("std::function<double(double, double, double)> f;\n") == []


def test_a_written_type_longer_than_the_limit_is_reported():
    name = "ns::" + "a" * 100
    assert findings(f"{name} x;\n") == [("LEN", name)]


def test_comparisons_and_shifts_open_no_list():
    code = ("for (int i = 0; i < n; ++i) {\n"
            "    if (a < b && c > d) { out << x << y; }\n"
            "    ok = p < q, r > s;\n"
            "}\n")
    assert findings(code) == []


def test_template_parameter_lists_comments_and_literals_are_not_read():
    code = ("template <typename A, typename B, typename C>\n"
            "struct S;\n"
            "// Eigen::Matrix<double, 6, 6>\n"
            "const char* s = \"std::map<a, b, c>\";\n"
            "#include <map>\n")
    assert findings(code) == []


def test_a_member_template_call_is_one_written_type():
    code = "domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(rule, 0, ids);\n"
    assert findings(code) == [("ARGS", "add_cell<mesh::Lagrange<3, 2, 2, 2>>")]


def test_line_numbers_follow_the_listing():
    listing = type_chains.Listing("docs/page.md", 10, "int a;\n\nEigen::Matrix<double, 6, 6> m;\n")
    assert [f.line for f in type_chains.check_listing(listing)] == [12]


def test_include_region_follows_sphinx():
    lines = ["a", "// start", "b", "c", "// end", "d"]
    assert type_chains.include_region(lines, {"start-at": "// start", "end-before": "// end"}) \
        == (2, ["// start", "b", "c"])
    assert type_chains.include_region(lines, {"start-after": "// start", "end-at": "// end"}) \
        == (3, ["b", "c", "// end"])


def run_on(files: dict[str, str]) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "docs").mkdir()
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = type_chains.main(["--root", str(root)])
        return code, out.getvalue()


def test_markdown_blocks_and_test_regions_are_read():
    page = ("Text.\n\n```cpp\nEigen::Matrix<double, 6, 6> m;\n```\n\n"
            "```{literalinclude} ../tests/a.cpp\n:language: cpp\n:start-at: // shown\n```\n")
    test = "Eigen::Matrix<double, 3, 3> hidden;\n// shown\nstd::tuple<int, int, int> t;\n"
    code, out = run_on({"docs/page.md": page, "tests/a.cpp": test})
    assert code == 1
    assert "docs/page.md:4: ARGS" in out
    assert "tests/a.cpp:3: ARGS" in out
    assert "hidden" not in out


def test_an_exception_excuses_its_finding_and_an_unused_one_fails():
    source = {"examples/x/main.cpp": "Eigen::Matrix<double, 6, 6> m;\n"}
    entry = ('[[exception]]\npath = "examples/x/main.cpp"\nrule = "ARGS"\n'
             'text = "Eigen::Matrix<double, 6, 6>"\nreason = "Eigen."\n')
    code, _ = run_on({**source, "tools/lint/type_chains.toml": entry})
    assert code == 0
    code, out = run_on({"examples/x/main.cpp": "int a;\n", "tools/lint/type_chains.toml": entry})
    assert code == 1 and "unused exception" in out


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
