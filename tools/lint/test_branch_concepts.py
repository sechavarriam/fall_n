#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/lint/branch_concepts.py, the check of the cases of the branch concepts.

Run: py -3.12 tools/lint/test_branch_concepts.py
(or py -3.12 -m pytest tools/lint/test_branch_concepts.py)
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from branch_concepts import missing_cases  # noqa: E402

HEADER = """
template <typename T> concept Sized = requires(T& t) { t.size(); };
template <typename T> concept Named = requires(T& t) { t.name(); };
template <typename T> void f(T& t)
{
    if constexpr (detail::Sized<T> && !Unknown<T>) { t.size(); }
}
"""


def test_only_a_concept_named_in_a_branch_needs_cases():
    branch, no_positive, no_negative = missing_cases([HEADER], "")
    assert branch == {"Sized"}
    assert no_positive == ["Sized"] and no_negative == ["Sized"]


def test_both_cases_are_read_from_the_test():
    tests = "static_assert(ns::Sized<A>);\nstatic_assert(\n    !ns::detail::Sized<B<int>>);\n"
    assert missing_cases([HEADER], tests)[1:] == ([], [])


def test_a_header_gives_the_positive_case_but_not_the_negative_one():
    asserted = "static_assert(Sized<A>);\nstatic_assert(!Sized<B>);\n"
    assert missing_cases([HEADER, asserted], "")[1:] == ([], ["Sized"])


def test_a_conjunction_gives_each_case():
    assert missing_cases([HEADER], "static_assert(Sized<A> && !Sized<B>);")[1:] == ([], [])


def test_comments_and_other_expressions_are_not_cases():
    tests = "// static_assert(Sized<A>);\nCHECK(!Sized<B>);\nstatic_assert(Oversized<A>);\n"
    assert missing_cases([HEADER], tests)[1:] == (["Sized"], ["Sized"])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
