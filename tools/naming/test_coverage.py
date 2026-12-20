#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of tools/naming/coverage.py on a small tree written to a temporary directory.

Run: py -3.12 tools/naming/test_coverage.py   (exit 0 when every expectation holds)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
TABLE_HEAD = "id,batch,kind,old,new,scope,docs,note,approved\n"
FILES = {
    # Two declarations in the old namespace; only Kept has a wrap row.
    "src/a/A.hh": """#pragma once
namespace old {
struct Kept {};
inline constexpr std::array<int, 2> table{1, 2};
inline int forgotten() { return 0; }
namespace detail { inline int helper() { return 1; } }
}
""",
    # A declaration that a row moves into a class, and one sent to another namespace.
    "src/b/B.hh": """#pragma once
namespace fall_n {
struct Owner {};
struct Inner {};
inline double area() { return 0.0; }
}
""",
    # No destination row.
    "src/c/C.hh": "#pragma once\nstruct C {};\n",
    "src/validation/V.hh": "#pragma once\nstruct V {};\n",
    "tools/naming/destinations.csv": """current_file,new_file,namespace,status
a/A.hh,x/A.hh,x,public
b/B.hh,x/B.hh,x,public
""",
}
ROWS = """r1,Xw,type,Kept,fall_n::x::Kept,old,code,,yes
r2,Xw,type,Owner,fall_n::x::Owner,fall_n,code,,yes
r3,Xw,type,Inner,fall_n::x::Owner::Inner,fall_n,code,,yes
r4,Xw,function,area,fall_n::y::area,fall_n,code,,yes
"""


def run(root, *extra):
    return subprocess.run([sys.executable, str(HERE / "coverage.py"), "--root", str(root),
                           "--table", str(root / "tools/naming/renames.csv"),
                           "--batch", "Xw", "--namespaces", "x", *extra],
                          capture_output=True, text=True)


def main() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in FILES.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
        table = root / "tools/naming/renames.csv"
        table.write_text(TABLE_HEAD + ROWS, encoding="utf-8", newline="\n")

        out = run(root)
        text = out.stdout
        expect = [
            (out.returncode == 1, "exit code 1 with a gap"),
            ("function forgotten stays in old" in text, "reports the declaration without a row"),
            ("variable table stays in old" in text,
             "a constant with a braced initializer is a declaration"),
            ("Kept stays" not in text, "a wrapped declaration is not reported"),
            ("function helper stays in old::detail" in text,
             "a nested detail block needs rows of its own"),
            ("by hand  src/b/B.hh: type Inner" in text, "class-scope row listed as by hand"),
            ("misfiled src/b/B.hh: function area goes to fall_n::y" in text,
             "row to another namespace listed as misfiled"),
            ("no row   src/c/C.hh" in text, "header without destination"),
            ("validation" not in text, "src/validation is ignored"),
        ]
        # Close the gap: the check passes.
        table.write_text(TABLE_HEAD + ROWS +
                         "r5,Xw,function,forgotten,fall_n::x::forgotten,old,code,,yes\n"
                         "r6,Xw,function,helper,fall_n::x::detail::helper,old::detail,code,,yes\n"
                         "r7,Xw,constant,table,fall_n::x::table,old,code,,yes\n",
                         encoding="utf-8", newline="\n")
        (root / "tools/naming/destinations.csv").write_text(
            FILES["tools/naming/destinations.csv"] + "c/C.hh,x/C.hh,x,public\n",
            encoding="utf-8", newline="\n")
        (root / "src/c/C.hh").write_text("#pragma once\nnamespace fall_n::x { struct C {}; }\n",
                                         encoding="utf-8", newline="\n")
        out2 = run(root)
        expect.append((out2.returncode == 0, "exit code 0 once every declaration has a home"))
        for ok, what in expect:
            if not ok:
                failures.append(what)
        if failures:
            print(text)
            print(out2.stdout)
    if check_keyword_head():
        failures.append("a requires-expression read as a function named requires")
    for f in failures:
        print("FAIL", f)
    print(f"test_coverage: {len(failures)} failures")
    return 1 if failures else 0


def check_keyword_head():
    """A requires-expression in a template head is not a function named requires."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import coverage
    text = """template <typename H>
requires requires(const H& h) {
    std::begin(h);
}
inline int sample(const H& h) { return 0; }
"""
    found = coverage.declarations(text)
    if ("", "function", "requires") in found or ("", "function", "sample") not in found:
        print(f"keyword head: got {found}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
