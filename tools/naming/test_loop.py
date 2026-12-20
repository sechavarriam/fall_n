#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Tests of tools/naming/loop.py, the compiler-guided loop of the rename tool.

Run: py -3.12 tools/naming/test_loop.py        (or py -3.12 -m pytest tools/naming/test_loop.py)
The parsing tests use diagnostics captured from GCC 15.2. The end-to-end tests call
g++ -fsyntax-only on a tiny tree; they are skipped when no g++ is found (FALLN_TEST_CXX
names one explicitly).
"""
import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import apply  # noqa: E402
import loop  # noqa: E402

# --- fixtures captured from g++ 15.2 (-fdiagnostics-column-unit=byte) ----------------------

T_CPP = (
    '#include "a.hh"\n'
    '#include <vector>\n'
    'template <class T> int f(const T& t) { return t.old(); }\n'
    'template <class T> struct D : Base<T> { int g() { return this->bold(); } };\n'
    'struct E : ns::A { int h() { return old(); } };\n'
    '\tint tab_site(const ns::A& a) {\treturn a.old(); }\n'
    'int use(const ns::A& a, const ns::A* p, B b, C c, std::vector<int> v) {\n'
    '    int s = a.old() + p->old() + f(a) + f(b);\n'
)

GCC_T = """\
t.cpp: In member function 'int E::h()':
t.cpp:5:37: error: 'old' was not declared in this scope
    5 | struct E : ns::A { int h() { return old(); } };
      |                                     ^~~
t.cpp: In function 'int tab_site(const ns::A&)':
t.cpp:6:42: error: 'const struct ns::A' has no member named 'old'
    6 |         int tab_site(const ns::A& a) {  return a.old(); }
      |                                                  ^~~
t.cpp: In function 'int use(const ns::A&, const ns::A*, B, C, std::vector<int>)':
t.cpp:8:15: error: 'const struct ns::A' has no member named 'old'
    8 |     int s = a.old() + p->old() + f(a) + f(b);
      |               ^~~
t.cpp:8:26: error: 'const struct ns::A' has no member named 'old'
    8 |     int s = a.old() + p->old() + f(a) + f(b);
      |                          ^~~
t.cpp:11:17: error: no matching function for call to 'C::fresh()'
   11 |     s += c.fresh();
      |          ~~~~~~~^~
t.cpp:11:17: note: there is 1 candidate
In file included from t.cpp:1:
a.hh:6:23: note: candidate 1: 'int C::fresh(int) const'
    6 | class C { public: int fresh(int) const { return 0; } };
      |                       ^~~~~
a.hh:6:23: note: candidate expects 1 argument, 0 provided
t.cpp:16:53: error: 'const Alias' {aka 'const struct ns::A'} has no member named 'old'
   16 |     using Alias = ns::A; const Alias& r = a; s += r.old();
      |                                                     ^~~
t.cpp: In instantiation of 'int f(const T&) [with T = ns::A]':
t.cpp:8:35:   required from here
    8 |     int s = a.old() + p->old() + f(a) + f(b);
      |                                  ~^~~
t.cpp:3:49: error: 'const struct ns::A' has no member named 'old'
    3 | template <class T> int f(const T& t) { return t.old(); }
      |                                               ~~^~~
t.cpp: In instantiation of 'int D<T>::g() [with T = int]':
t.cpp:15:23:   required from here
   15 |     D<int> d; s += d.g();
      |                    ~~~^~
t.cpp:4:64: error: 'struct D<int>' has no member named 'bold'
    4 | template <class T> struct D : Base<T> { int g() { return this->bold(); } };
      |                                                          ~~~~~~^~~~
"""

GCC_CHAIN = """\
u.cpp: In instantiation of 'int g1(T&) [with T = ns::A]':
u.cpp:7:44:   required from 'int g2(T&) [with T = ns::A]'
    7 | template <class T> int g2(T& t) { return g1(t); }
      |                                          ~~^~~
u.cpp:20:12:   required from here
   20 |     r += g2(a);
      |          ~~^~~
u.cpp:6:53: error: 'struct ns::A' has no member named 'oldt'
    6 | template <class T> int g1(T& t) { return t.template oldt<int>(); }
      |                                          ~~~~~~~~~~~^~~~~~~~~
u.cpp: In instantiation of 'int P<T>::k() [with T = int]':
u.cpp:21:23:   required from here
   21 |     P<int> p; r += p.k();
      |                    ~~~^~
u.cpp:8:59: error: 'old' was not declared in this scope
    8 | template <class T> struct P : ns::A { int k() { return old(); } };
      |                                                        ~~~^~
"""

MESSAGES = [
    ("'evaluation_points<n>' is not a member of 'fall_n::gauss::detail::LobattoTable'",
     "not_member", "evaluation_points", "fall_n::gauss::detail::LobattoTable", None),
    ("'const struct ns::A' has no member named 'old'", "member", "old", "const struct ns::A",
     None),
    ("'struct V' has no member named 'count_old'; did you mean 'count_new'?", "member",
     "count_old", "struct V", "count_new"),
    ("'const Alias' {aka 'const struct ns::A'} has no member named 'old'", "member", "old",
     "const struct ns::A", None),
    ("'S' has no non-static data member named 'iters'", "designated", "iters", "S", None),
    ("'sold' is not a member of 'ns::A'", "not_member", "sold", "ns::A", None),
    ("'helper_old' is not a member of 'nn'; did you mean 'helper_new'?", "not_member",
     "helper_old", "nn", "helper_new"),
    ("'kold' has not been declared in 'struct K'", "not_declared_in", "kold", "struct K", None),
    ("no type named 'value_old' in 'struct K'", "no_type", "value_old", "struct K", None),
    ("no matching function for call to 'C::fresh(int, int)'", "no_match", "fresh", "C", None),
    ("no matching function for call to 'ns::B<int>::get<double>(int) const'", "no_match",
     "get", "ns::B<int>", None),
    ("'count_old' was not declared in this scope; did you mean 'count_new'?", "undeclared",
     "count_old", None, "count_new"),
    ("there are no arguments to 'old' that depend on a template parameter, so a declaration "
     "of 'old' must be available", "no_args", "old", None, None),
]


def check(cond, what):
    if not cond:
        raise AssertionError(what)


# --- parsing ---------------------------------------------------------------------------------

def test_messages():
    for msg, kind, name, cls, sugg in MESSAGES:
        m = loop.match_message(msg)
        check(m is not None, f"no match: {msg}")
        check((m.kind, m.name, m.cls, m.sugg) == (kind, name, cls, sugg),
              f"{msg}: got {m}")
    check(loop.match_message("'x' does not name a type") is None, "unrelated message")
    check(loop.match_message("no match for call to '(const _Size) (Sz&)'") is None, "functor")


def test_class_names():
    check(loop.class_name("const struct fall_n::A<3, std::vector<int> >") == "fall_n::A", "cv")
    check(loop.class_name("enum class K::Mode") == "K::Mode", "enum")
    check(loop.same_class("const struct fall_n::mat::Model", "Model"), "leaf")
    check(loop.same_class("Model", "fall_n::Model"), "unqualified diagnostic")
    check(not loop.same_class("other::Model", "fall_n::Model"), "other namespace")
    check(loop.context_class("In member function 'int W::m()'") == "W", "member function")
    check(loop.context_class("In instantiation of 'int P<T>::k() [with T = int]'") == "P",
          "instantiation")
    check(loop.context_class("In instantiation of 'struct Dep<K>'") == "Dep", "class")
    check(loop.context_class("In function 'int fall_n::f()'") is None, "free function")
    check(loop.split_call("ns::C<int>::fresh<double>(int, int) const") == ("ns::C<int>", "fresh"),
          "split_call")


def test_renamed_owner():
    """GCC names a class the batch renamed; its member rows still use the old name."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        write_tree(root, {"tools/naming/renames.csv": (
            "id,batch,kind,old,new,scope,docs,note,approved\n"
            "1,R,type,ConicalProductIntegrator,fall_n::gauss::ConicalProduct,fall_n::gauss,"
            "code,,yes\n"
            "2,R,member,num_integration_points,num_points,class:ConicalProductIntegrator,"
            "code,,yes\n"
            "3,R,function,push_forward,fall_n::math::cauchy_stress,continuum::ops,code,,yes\n")})
        idx = loop.RowIndex(apply.load_rows(root / "tools/naming/renames.csv", "R"))
        r = idx.owner_row("num_integration_points", "fall_n::gauss::ConicalProduct<3, 2>")
        check(r is not None and r.new_leaf == "num_points", f"renamed owner: {r}")
        check(idx.owner_row("num_integration_points", "fall_n::gauss::Other") is None,
              "another class")
        check(idx.owners("push_forward") == ["continuum::ops"],
              f"namespace scope spelled whole: {idx.owners('push_forward')}")


def test_parse_context_and_chain():
    ds = loop.parse_gcc(GCC_T)
    check(len(ds) == 8, f"8 errors, got {len(ds)}")
    check(ds[0].context == "In member function 'int E::h()'", "context of the first error")
    check(len(ds[4].notes) == 3, "notes of the call")
    tmpl = ds[6]
    check((tmpl.file, tmpl.line, tmpl.col) == ("t.cpp", 3, 49), "template body location")
    check([(f.line, f.what) for f in tmpl.chain] == [(8, "required from here")], "chain")
    check(tmpl.caret_pair()[1].strip() == "~~^~~", "caret line")
    ds = loop.parse_gcc(GCC_CHAIN)
    check([(f.line, f.what.split(" '")[0]) for f in ds[0].chain] ==
          [(7, "required from"), (20, "required from here")], "two frames")
    check(ds[1].context.startswith("In instantiation of 'int P<T>::k()"), "second context")
    check(loop.context_class(ds[1].context) == "P", "class of the second context")


def test_locate():
    ft = loop.FileText(T_CPP)
    ds = loop.parse_gcc(GCC_T)
    # tab before the token: the byte column is exact
    d = ds[1]
    check(loop.locate(ft, d.line, d.col, "old", d.caret_pair()) == (6, 42), "tab line")
    # two sites on one line, each diagnostic picks its own
    check(loop.locate(ft, 8, 15, "old", ds[2].caret_pair()) == (8, 15), "first of the line")
    check(loop.locate(ft, 8, 26, "old", ds[3].caret_pair()) == (8, 26), "second of the line")
    # template body reported through its instantiation
    check(loop.locate(ft, 3, 49, "old", ds[6].caret_pair()) == (3, 49), "template body")
    # byte columns after multibyte characters
    utf = loop.FileText("int f(V& v) {\n    int r = /* \u00f1and\u00fa */ v.count_old();\n")
    check(loop.locate(utf, 2, 29, "count_old") == (2, 27), "utf-8 column")
    # caret on '&' of &T::kold with another kold to the left: the range decides
    line = "    auto q = x.kold + &T::kold;"
    amp = line.index("&") + 1
    pair = (line, " " * (amp - 1) + "^" + "~" * len("T::kold"))
    ft2 = loop.FileText("\n" + line + "\n")
    check(loop.locate(ft2, 2, amp, "kold", pair) == (2, line.rindex("kold") + 1), "range")
    # SFINAE error reported on the function name: the token is elsewhere on the line
    tv = "template <class T> typename T::value_old tv(const T&) { return 0; }"
    check(loop.locate(loop.FileText(tv), 1, 42, "value_old") == (1, 32), "no type named")
    # a designated initializer closed on a later line
    braced = "void f() {\n    S s{\n        .tol = 1,\n        .iters = 2,\n    };\n}\n"
    check(loop.locate(loop.FileText(braced), 5, 5, "iters", designated=True) == (4, 10),
          "designated initializer")
    # a call whose caret is on '('
    check(loop.locate(loop.FileText("    s += c.fresh();"), 1, 17, "fresh") == (1, 12),
          "call caret")


def test_position_map():
    a = "int f(Alpha& a, Beta& b) { return a.setup() + b.setup() + fall_n::Old(); }"
    b = "int f(Alpha& a, Beta& b) { return a.configure() + b.setup() + mat::New(); }"
    pm = loop.PositionMap(a, b)
    check(pm.to_pristine(1, b.index("b.setup") + 3) == (1, a.index("b.setup") + 3, False, None),
          "unchanged token after a rename")
    check(pm.to_pristine(1, b.index("configure") + 1) == (1, a.index("setup") + 1, True, "setup"),
          "renamed token")
    check(pm.to_pristine(1, b.index("New") + 1)[2:] == (True, "Old"), "qualified chain")
    a2 = "x;\nfall_n::\n  Old y;\nb.setup();\n"
    b2 = "x;\nmat::New y;\nb.setup();\n"
    check(loop.PositionMap(a2, b2).to_pristine(3, 3) == (4, 3, False, None), "lines removed")


def test_seed_positions_on_one_line():
    # Two line-level seeds on one line with different old names must both survive: they
    # become column-level positions read from the file.
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "a.hh").write_text("int f(X x) { return shape(x, X); }  // X shape\n",
                                   encoding="utf-8")
        seeds = root / "seeds.csv"
        seeds.write_text("path,line,old,new,column\n"
                         "a.hh,1,X,xi,\n"
                         "a.hh,1,shape,shape_function,\n", encoding="utf-8")
        got = loop.read_positions(seeds, root)
        text = (root / "a.hh").read_text(encoding="utf-8")
        want = {("a.hh", 1, text.index("X x") + 1): "xi",
                ("a.hh", 1, text.index("X);") + 1): "xi",
                ("a.hh", 1, text.index("shape(") + 1): "shape_function"}
        check({k: v["new"] for k, v in got.items()} == want,
              "two old names on one line: one column position per code token")
        single = root / "single.csv"
        single.write_text("path,line,old,new,column\na.hh,1,X,xi,\n", encoding="utf-8")
        check(list(loop.read_positions(single, root)) == [("a.hh", 1, 0)],
              "a lone line-level seed stays line-level")


def test_stale_database():
    # A CMakeLists.txt that names a unit the compile database lacks stops the loop before it
    # writes anything: the unit would never be compiled.
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        build = make_tree(root, "g++", units={"late.cpp": "int late() { return 0; }\n"})
        db = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
        db = [e for e in db if not e["file"].endswith("late.cpp")]
        (build / "compile_commands.json").write_text(json.dumps(db), encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "add_executable(a src/use.cpp)  # src/other.cpp in a comment\n"
            "add_subdirectory(src)\n", encoding="utf-8")
        (root / "src" / "CMakeLists.txt").write_text("add_library(b late.cpp other.cpp)\n",
                                                     encoding="utf-8")
        rels = ["src/use.cpp", "src/other.cpp", "src/late.cpp", "src/shapes.hh"]
        check(loop.cmake_sources(root, rels) == {"src/use.cpp", "src/other.cpp", "src/late.cpp"},
              "sources named from the root and from the folder of the CMakeLists.txt")
        before = (root / "src" / "use.cpp").read_text(encoding="utf-8")
        rc, out = run_loop(["--root", str(root), "--build", str(build), "--batch", "B",
                            "--run-dir", str(root / "run")])
        check(rc == 2 and "src/late.cpp" in out and "--allow-stale-db" in out,
              f"a stale database stops the loop (rc {rc}): {out[-300:]}")
        check((root / "src" / "use.cpp").read_text(encoding="utf-8") == before,
              "the tree is untouched when the loop stops on a stale database")


def test_split_windows():
    cmd = (r'C:\msys64\ucrt64\bin\c++.exe -DFALL_N_SOURCE_DIR=\"C:/MyLibs/fall_n-pub\" '
           r'-IC:/MyLibs/fall_n-pub/build-tooling/generated -isystem C:/msys64/include '
           r'"-DX=a b" -o CMakeFiles\fall_n.dir\main.cpp.obj -c C:\MyLibs\fall_n-pub\main.cpp')
    check(loop.split_windows(cmd) == [
        r"C:\msys64\ucrt64\bin\c++.exe", '-DFALL_N_SOURCE_DIR="C:/MyLibs/fall_n-pub"',
        "-IC:/MyLibs/fall_n-pub/build-tooling/generated", "-isystem", "C:/msys64/include",
        "-DX=a b", "-o", r"CMakeFiles\fall_n.dir\main.cpp.obj", "-c",
        r"C:\MyLibs\fall_n-pub\main.cpp"], "CMake command line")
    tu = loop.TU("main.cpp", "main.cpp", ".", loop.split_windows(cmd))
    args = loop.syntax_command(tu)
    check("-o" not in args and "-c" not in args and "-fsyntax-only" in args, "syntax command")
    mapper = loop.PathMapper("C:/MyLibs/fall_n-pub", "D:/tree",
                             "C:/MyLibs/fall_n-pub/build-tooling")
    check(mapper("-IC:/MyLibs/fall_n-pub/src") == "-ID:/tree/src", "source root mapped")
    check(mapper("-IC:/MyLibs/fall_n-pub/build-tooling/generated") ==
          "-IC:/MyLibs/fall_n-pub/build-tooling/generated", "build directory kept")


# --- classification on a small tree -----------------------------------------------------------

ROWS = """id,batch,kind,old,new,scope,docs,note,approved
1,B,member,setup,configure,class:Alpha,code,,yes
2,B,member,reset,clear,class:Alpha,code,,yes
"""

PRISTINE_S = """#pragma once
#include <memory>
struct Alpha { int setup() const { return 1; } void reset() {} };
struct Beta { int setup() const { return 2; } };
struct Gamma : Alpha {};
template <class T> int any(const T& t) { return t.setup(); }
int f(const Alpha& a, const Beta& b, const Gamma& g, std::unique_ptr<int>& p) { p.reset(); return a.setup() + b.setup() + g.setup(); }
"""

CURRENT_S = """#pragma once
#include <memory>
struct Alpha { int configure() const { return 1; } void clear() {} };
struct Beta { int setup() const { return 2; } };
struct Gamma : Alpha {};
template <class T> int any(const T& t) { return t.configure(); }
int f(const Alpha& a, const Beta& b, const Gamma& g, std::unique_ptr<int>& p) { p.clear(); return a.setup() + b.setup() + g.setup(); }
"""


def write_tree(root: pathlib.Path, files: dict):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8", newline="\n")


def test_classifier():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        write_tree(root, {"src/s.hh": CURRENT_S, "tools/naming/renames.csv": ROWS})
        rows = apply.load_rows(root / "tools/naming/renames.csv", "B")
        rel = "src/s.hh"
        canon = loop.Canon(root, [rel])
        tu = loop.TU("src/s.cpp", str(root / "src/s.cpp"), str(root / "src"), ["g++"])
        line7 = CURRENT_S.split("\n")[6]
        col = lambda needle, k=0: [i + 1 for i in range(len(line7))
                                   if line7.startswith(needle, i)][k] + 2
        text = "\n".join([
            "s.hh: In function 'int f(const Alpha&, const Beta&, const Gamma&, "
            "std::unique_ptr<int>&)':",
            f"s.hh:7:{col('a.setup')}: error: 'const struct Alpha' has no member named 'setup'",
            f"s.hh:7:{col('p.clear')}: error: 'class std::unique_ptr<int>' has no member named "
            f"'clear'",
            f"s.hh:7:{col('g.setup')}: error: 'const struct Gamma' has no member named 'setup'; "
            f"did you mean 'configure'?",
            "s.hh:7:2: error: 'x' was not declared in this scope",
            "s.hh: In instantiation of 'int any(const T&) [with T = Beta]':",
            "s.hh:9:5:   required from here",
            f"s.hh:6:{CURRENT_S.split(chr(10))[5].index('configure') + 1}: error: "
            "'const struct Beta' has no member named 'configure'",
            ""])
        diags = loop.parse_gcc(text)
        pristine = {rel: PRISTINE_S.encode()}
        for trust in (False, True):
            c = loop.Classifier(loop.RowIndex(rows), canon, pristine, {rel}, trust)
            got = [c.classify(d, tu) for d in diags]
            kinds = [f.kind for f in got]
            want = ["position", "misrenamed", "position" if trust else "unresolved", "other",
                    "misrenamed"]
            check(kinds == want, f"trust={trust}: {kinds}")
            p = got[0]
            pline7 = PRISTINE_S.split("\n")[6]
            check((p.line, p.col, p.old, p.new, p.cls) ==
                  (7, pline7.index("a.setup") + 3, "setup", "configure", "Alpha"),
                  f"position of a.setup: {p}")
            check(got[1].old == "reset" and "std::unique_ptr" in got[1].reason,
                  "std collision renamed by mistake")
            check(got[4].line == 6 and got[4].old == "setup", "template site of Beta")


# --- end to end with g++ -------------------------------------------------------------------------

SHAPES = """#pragma once
#include <memory>
struct Alpha {
    int setup() const { return 1; }
    void reset() {}
};
struct Beta {
    int setup() const { return 2; }
};
template <class T> int prepare_any(const T& t) { return t.setup(); }
"""

USE = """#include "shapes.hh"
int use_alpha(Alpha& a) { a.reset(); return a.setup(); }
int use_beta(const Beta& b) { return b.setup(); }
int use_both(const Alpha& a, const Beta& b) { return a.setup() + b.setup(); }
int use_tmpl(const Alpha& a) { return prepare_any(a); }
void use_std(std::unique_ptr<int>& p) { p.reset(); }
"""

OTHER = """int unrelated() { return 0; }
"""


def find_gxx():
    cand = os.environ.get("FALLN_TEST_CXX") or shutil.which("g++")
    if not cand and os.path.isfile(r"C:\msys64\ucrt64\bin\g++.exe"):
        cand = r"C:\msys64\ucrt64\bin\g++.exe"
    return cand


def make_tree(root: pathlib.Path, gxx: str, units=None, command_form=False):
    units = units or {}
    write_tree(root, {"src/shapes.hh": SHAPES, "src/use.cpp": USE, "src/other.cpp": OTHER,
                      "tools/naming/renames.csv": ROWS,
                      **{"src/" + k: v for k, v in units.items()}})
    build = root / "build"
    build.mkdir()
    db = []
    for name in ["use.cpp", "other.cpp", *units]:
        src = str(root / "src" / name)
        args = [gxx, "-std=gnu++20", "-I", str(root / "src"), "-Werror", "-o", name + ".o",
                "-c", src]
        e = {"directory": str(build), "file": src}
        if command_form:
            e["command"] = subprocess.list2cmdline(args) if os.name == "nt" else \
                " ".join(map(__import__("shlex").quote, args))
        else:
            e["arguments"] = args
        db.append(e)
    (build / "compile_commands.json").write_text(json.dumps(db, indent=1), encoding="utf-8")
    return build


def run_loop(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = loop.main(argv)
    return rc, out.getvalue()


def test_end_to_end():
    gxx = find_gxx()
    if not gxx:
        print("  skipped: no g++")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        build = make_tree(root, gxx)
        argv = ["--root", str(root), "--build", str(build), "--batch", "B"]
        rc, out = run_loop(argv + ["--list-tus"])
        check(rc == 0 and out.splitlines()[-2:] == ["src/use.cpp", "1 units for 1 touched files"]
              and (root / "src/shapes.hh").read_text(encoding="utf-8") == SHAPES,
              f"--list-tus lists the unit and restores the tree\n{out}")
        rc, out = run_loop(argv)
        check(rc == 0, f"loop status {rc}\n{out}")
        shapes = (root / "src/shapes.hh").read_text(encoding="utf-8")
        use = (root / "src/use.cpp").read_text(encoding="utf-8")
        for needle in ("int configure() const { return 1; }", "void clear() {}",
                       "int setup() const { return 2; }",          # Beta keeps its name
                       "return t.configure(); }"):                  # template via Alpha
            check(needle in shapes, f"shapes.hh lacks {needle!r}\n{shapes}")
        for needle in ("a.clear(); return a.configure(); }", "return b.setup(); }",
                       "return a.configure() + b.setup(); }",       # one of two on a line
                       "{ p.reset(); }"):                           # std::unique_ptr::reset
            check(needle in use, f"use.cpp lacks {needle!r}\n{use}")
        run_dir = build / "naming-loop" / "B"
        log = (run_dir / "loop.log").read_text(encoding="utf-8")
        check("units selected 1" in log, "only the unit that includes the touched header")
        positions = (run_dir / "positions.csv").read_text(encoding="utf-8")
        check(positions.count("\n") == 5, f"four positions\n{positions}")
        check("src/shapes.hh,10," in positions, "template site among the positions")
        # the run is deterministic, and --restore gives the pristine tree back
        rc, _ = run_loop(["--restore", "--root", str(root), "--run-dir", str(run_dir)])
        check(rc == 0 and (root / "src/shapes.hh").read_text(encoding="utf-8") == SHAPES
              and (root / "src/use.cpp").read_text(encoding="utf-8") == USE, "restore")
        rc2, _ = run_loop(argv)
        check(rc2 == 0, "second run")
        check((run_dir / "positions.csv").read_text(encoding="utf-8") == positions,
              "same positions")
        check((run_dir / "loop.log").read_text(encoding="utf-8") == log, "same log")
        renamed = {rel: (root / rel).read_bytes() for rel in ("src/shapes.hh", "src/use.cpp")}
        # the positions of a run, given back as a seed, reproduce the tree in one pass
        seed = root / "seed.csv"
        shutil.copyfile(run_dir / "positions.csv", seed)
        run_loop(["--restore", "--root", str(root), "--run-dir", str(run_dir)])
        rc3, out3 = run_loop(argv + ["--positions", str(seed)])
        check(rc3 == 0 and "passes 1:" in out3, f"seeded run\n{out3}")
        check(all((root / rel).read_bytes() == b for rel, b in renamed.items()),
              "seeded run gives the same tree")


def test_end_to_end_fast():
    """--fast (cover first pass, cached PCH, recheck errors) ends with the same tree and the
    same positions as the default mode, and still compiles every unit at the end."""
    gxx = find_gxx()
    if not gxx:
        print("  skipped: no g++")
        return
    more = {"more.cpp": '#include "shapes.hh"\nint more_alpha(const Alpha& a) '
                        '{ return prepare_any(a); }\n',
            "pch.hh": "#pragma once\n#include <memory>\n#include <vector>\n"}
    trees, logs, positions = {}, {}, {}
    for mode in ("default", "fast"):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build = make_tree(root, gxx, units={"more.cpp": more["more.cpp"]})
            (root / "src/pch.hh").write_text(more["pch.hh"], encoding="utf-8", newline="\n")
            argv = ["--root", str(root), "--build", str(build), "--batch", "B"]
            if mode == "fast":
                argv += ["--fast", "--pch", "src/pch.hh"]
            rc, out = run_loop(argv)
            check(rc == 0, f"{mode}: loop status {rc}\n{out}")
            trees[mode] = {rel: (root / rel).read_bytes()
                           for rel in ("src/shapes.hh", "src/use.cpp", "src/more.cpp")}
            run_dir = build / "naming-loop" / "B"
            logs[mode] = (run_dir / "loop.log").read_text(encoding="utf-8")
            rows = (run_dir / "positions.csv").read_text(encoding="utf-8").splitlines()
            positions[mode] = [",".join(r.split(",")[:5]) for r in rows]
            if mode == "fast":
                gch = list((build / "naming-pch").rglob("pch.hh.gch"))
                check(len(gch) == 1, f"one cached PCH: {gch}")
    check(trees["default"] == trees["fast"], "same tree in both modes")
    check(positions["default"] == positions["fast"], "same positions in both modes")
    fast = logs["fast"]
    check("units selected 2, compiled 1" in fast, f"pass 1 compiles the cover only\n{fast}")
    check("pch: 1 of 1 units; flag sets built 1" in fast, f"PCH built and used\n{fast}")
    unit_lines = [ln for ln in fast.splitlines() if "units selected" in ln]
    check("deferred 1" in unit_lines[0] and "deferred" not in unit_lines[-1],
          f"the cover defers a unit and the last pass leaves none unchecked\n{fast}")


def test_end_to_end_conflict():
    """A template instantiated for an owner in one unit and for an unrelated class in
    another: the site is renamed for the owner, then reported (not reverted) when the other
    unit fails. With --recheck errors the clean unit is deferred to a last pass."""
    gxx = find_gxx()
    if not gxx:
        print("  skipped: no g++")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        beta = '#include "shapes.hh"\nint use_tmpl_beta(const Beta& b) { return prepare_any(b); }\n'
        build = make_tree(root, gxx, {"beta.cpp": beta}, command_form=True)
        rc, out = run_loop(["--root", str(root), "--build", str(build), "--batch", "B",
                            "--recheck", "errors"])
        check(rc == 1, f"errors remain\n{out}")
        check("! src/shapes.hh:10:" in out and "Beta" in out, f"misrenamed site reported\n{out}")
        shapes = (root / "src/shapes.hh").read_text(encoding="utf-8")
        check("return t.configure(); }" in shapes, "the site is not reverted")
        log = (build / "naming-loop/B/loop.log").read_text(encoding="utf-8")
        check("units selected 2, compiled 1, reused 0, deferred 1" in log,
              f"pass 2 defers the clean unit\n{log}")
        check("passes 3:" in log, f"a last pass checks the deferred unit\n{log}")
        check("forced in pass 1 for class Alpha" in log, f"the log names the forcing\n{log}")


TESTS = [test_messages, test_class_names, test_renamed_owner, test_parse_context_and_chain,
         test_locate,
         test_position_map, test_seed_positions_on_one_line, test_stale_database,
         test_split_windows,
         test_classifier, test_end_to_end,
         test_end_to_end_fast, test_end_to_end_conflict]


def main():
    failures = 0
    for t in TESTS:
        try:
            t()
            print(f"ok    {t.__name__}")
        except Exception as e:                          # noqa: BLE001
            failures += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print("ok" if not failures else f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
