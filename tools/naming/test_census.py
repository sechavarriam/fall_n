# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of the census line map: py -3.12 tools/naming/test_census.py

Builds a small git history in a temporary directory and checks that `chain_map` carries the
lines of a census through a rename in place, an insertion of namespace lines and a move that
joins two headers into one, and that a line it cannot place is reported as lost.
"""
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import census  # noqa: E402

NODES = """#pragma once
template <int n> constexpr double node() {
    if constexpr (n == 1) {
        return 0.0;
    } else if constexpr (n == 2) {
        return 0.5;
    }
}
"""
WEIGHTS = """#pragma once
template <int n> constexpr double weight() {
    if constexpr (n == 1) {
        return 2.0;
    } else if constexpr (n == 2) {
        return 1.0;
    }
}
"""
USER = """#pragma once
#include "nodes.hh"
template <int n> constexpr double first() {
    if constexpr (n > 0) { return node<n>(); }
    return 0.0;
}
"""
FAILED = 0


def check(cond, what):
    global FAILED
    if not cond:
        FAILED += 1
        print("FAIL:", what)


def git(root, *args):
    subprocess.run(["git", "-C", root, *args], check=True, capture_output=True)


def commit(root, files, message, remove=()):
    for name in remove:
        git(root, "rm", "-q", name)
    for name, text in files.items():
        path = pathlib.Path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        git(root, "add", name)
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message)
    out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                         text=True, check=True)
    return out.stdout.strip()


def main():
    with tempfile.TemporaryDirectory() as root:
        git(root, "init", "-q")
        base = commit(root, {"nodes.hh": NODES, "weights.hh": WEIGHTS, "user.hh": USER}, "base")
        # 1. rename in place: `node` -> `point`, same line count
        commit(root, {"nodes.hh": NODES.replace("node()", "point()"),
                      "user.hh": USER.replace("node<n>", "point<n>")}, "rename")
        # 2. namespace lines inserted above the code
        wrap = lambda t: t.replace("#pragma once\n", "#pragma once\nnamespace g {\n") + "}\n"
        commit(root, {"nodes.hh": wrap(NODES.replace("node()", "point()")),
                      "user.hh": wrap(USER.replace("node<n>", "point<n>"))}, "wrap")
        # 3. move: nodes.hh and weights.hh joined into g/rule.hh, nodes first
        joined = (wrap(NODES.replace("node()", "point()"))
                  + "\n" + WEIGHTS.replace("#pragma once\n", ""))
        head = commit(root, {"g/rule.hh": joined}, "move", remove=("nodes.hh", "weights.hh"))

        carry = census.chain_map(root, base, head)
        rule = joined.splitlines()
        at = lambda text: rule.index(text) + 1
        # nodes.hh lines 3 and 5, carried through rename, wrap and move
        check(carry("nodes.hh", 3) == ("g/rule.hh", 4), f"nodes:3 -> {carry('nodes.hh', 3)}")
        check(carry("nodes.hh", 5) == ("g/rule.hh", 6), f"nodes:5 -> {carry('nodes.hh', 5)}")
        # weights.hh has no rename partner: found by content after the join
        w3 = [i + 1 for i, x in enumerate(rule) if x == "    if constexpr (n == 1) {"][1]
        check(carry("weights.hh", 3) == ("g/rule.hh", w3), f"weights:3 -> {carry('weights.hh', 3)}")
        check(carry("weights.hh", 5) == ("g/rule.hh", w3 + 2),
              f"weights:5 -> {carry('weights.hh', 5)}")
        # user.hh: renamed token on the site line, then wrapped
        check(carry("user.hh", 4) == ("user.hh", 5), f"user:4 -> {carry('user.hh', 4)}")
        # a line of a deleted file whose text is gone stays lost
        commit(root, {"x.hh": "a\nb\nc\n"}, "x")
        x_base = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        x_head = commit(root, {"y.hh": "q\nr\ns\n"}, "y", remove=("x.hh",))
        lost = census.chain_map(root, x_base, x_head)("x.hh", 2)
        check(lost[1] is None, f"x:2 -> {lost}")
        # the single diff over the whole range cannot place the joined weights
        single = census.line_map(root, base, head)
        f, ln = single("weights.hh", 3)
        check(f != "g/rule.hh" or ln != w3, "single diff unexpectedly placed weights:3")
        check(at("namespace g {") == 2, "fixture layout")

    print("census: all checks passed" if not FAILED else f"census: {FAILED} checks failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
