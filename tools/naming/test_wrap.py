#!/usr/bin/env python3
"""Self-test of tools/naming/wrap.py on a small tree written to a temporary directory.

Run: py -3.12 tools/naming/test_wrap.py   (exit 0 when every expectation holds)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
FILES = {
    # every statement moves: the opener and its closing comment are rewritten
    "src/petsc/Owned.hh": """#pragma once
namespace petsc {
template <class T> class OwnedHandle { T h; };
using OwnedVec = OwnedHandle<int>;
}  // namespace petsc
""",
    # two targets in one block: the block is cut, the doc comment travels
    "src/petsc/check.hh": """#pragma once
namespace petsc {

/// Formats a PETSc error code.
inline int format_petsc_error(int code) { return code; }

class PetscError { int code; };

}  // namespace petsc
""",
    # one run moves, one statement stays; braces in a default argument are no body
    "src/utils/Bench.hh": """#pragma once
#include <chrono>
namespace fall_n {
class StopWatch { double t; };
template <class R = int> inline R tick(R r = R{1}) { return r; }
class Keep { int k; };
}
""",
    # a deduction guide and an out-of-line member move with their class
    "src/algorithms/Box.hh": """#pragma once
namespace fall_n::algorithms {
template <class T> requires Small<T> && (sizeof(T) > 0) struct Box { T v; void f(); };
template <class T> Box(T) -> Box<T>;
template <class T> void Box<T>::f() {}
inline int keep() { return 1; }
}  // namespace fall_n::algorithms
""",
    # the file level
    "src/global.hh": """#pragma once
struct Global { int g; };
int keep_global();
""",
    # a cut inside a preprocessor conditional is refused
    "src/guarded.hh": """#pragma once
namespace fall_n {
#ifdef FEATURE
class Moving { int a; };
class Staying { int b; };
#endif
}
""",
    # a chain of wrappers collapses into one opener
    "src/continuum/Strain.hh": """#pragma once
namespace continuum { namespace strain {
inline double green(double f) { return f; }
}} // namespace continuum::strain
""",
    # a child block under a parent that moves keeps its place; another dissolves
    "src/continuum/Kin.hh": """#pragma once
namespace continuum {
struct Small { int s; };
namespace detail { struct Helper { int h; }; }
namespace inner { inline int flat() { return 0; } }
}  // namespace continuum
""",
    # a run that goes outside the parent leaves the enclosing blocks and comes back
    "src/continuum/Mixed.hh": """#pragma once
namespace continuum { namespace strain {
inline double green2(double f) { return f; }
inline double hencky(double f) { return f; }
}} // namespace continuum::strain
""",
    # an escape through a parent that was itself cut into runs
    "src/geometry/Cell.hh": """#pragma once
namespace geometry::cell {
struct Moves1 {};
struct Stays1 {};
namespace subentity_detail {
struct Helper2 {};
struct Stays2 {};
}
}  // namespace geometry::cell
""",
    # a byte order mark before the include guard is no code
    "src/bom.hh": "\ufeff#ifndef BOM_HH\n#define BOM_HH\nnamespace fall_n {\nenum class Engine { a, b };\n}\n#endif\n",
    # a function that moves into a class is an interface step, not a wrap
    "src/analysis/Profiles.hh": """#pragma once
namespace fall_n {
inline int newton_profile() { return 1; }
}
""",
    # a header of another module: an overload with a row's name is another entity
    "src/materials/Other.hh": """#pragma once
namespace fall_n {
inline int tick(double) { return 0; }
}
""",
    # destinations.csv gives each header its namespace; only the batch's headers wrap
    "tools/naming/destinations.csv": """current_file,new_file,namespace,status
petsc/Owned.hh,petsc/Owned.hh,petsc,public
petsc/check.hh,petsc/check.hh,petsc,public
utils/Bench.hh,util/Bench.hh,util,public
algorithms/Box.hh,optim/Box.hh,optim,public
global.hh,util/global.hh,util,public
guarded.hh,util/guarded.hh,util,public
continuum/Strain.hh,math/Strain.hh,math,public
continuum/Kin.hh,kin/Kin.hh,kin,public
continuum/Mixed.hh,kin/Mixed.hh,kin,public
geometry/Cell.hh,geom/Cell.hh,geom,public
bom.hh,fe2/bom.hh,fe2,public
analysis/Profiles.hh,solve/Profiles.hh,solve,public
materials/Other.hh,mat/Other.hh,mat,public
mesh/ElemGeo.hh,mesh/ElemGeo.hh,mesh,public
mesh/Lagr.hh,mesh/Lagr.hh,mesh,public
""",
    # a variable template and its partial specialization move together
    "src/mesh/Lagr.hh": """#pragma once
template <int d, int... n> class Lagr { int x; };
template <class T>
inline constexpr bool is_lagr = false;
template <int d, int... n>
inline constexpr bool is_lagr<Lagr<d, n...>> = true;
template <class T>
concept LagrFamily = is_lagr<T>;
""",
    # a class of the batch, and a forward declaration of it in a header of another module
    "src/mesh/ElemGeo.hh": """#pragma once
template <int d>
class ElemGeo { int x; };
""",
    "src/continuum/Policy.hh": """#pragma once
// Forward-declare ElemGeo (used only through a pointer).
template <int d>
class ElemGeo;

namespace continuum {
template <int d> int use(const ElemGeo<d>* g) { return g ? 1 : 0; }
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,W,type,OwnedHandle,fall_n::petsc::OwnedHandle,petsc,code,,yes
2,W,alias,OwnedVec,fall_n::petsc::OwnedVec,petsc,code,,yes
3,W,function,format_petsc_error,fall_n::petsc::detail::format_petsc_error,petsc,code,,yes
4,W,type,PetscError,fall_n::petsc::PetscError,petsc,code,,yes
5,W,type,StopWatch,fall_n::util::StopWatch,fall_n,code,,yes
9,W,function,tick,fall_n::util::tick,fall_n,code,,yes
6,W,type,Box,fall_n::optim::Box,fall_n::algorithms,code,,yes
7,W,type,Global,fall_n::util::Global,,code,,yes
8,P,type,Moving,fall_n::util::Moving,fall_n,code,,yes
10,W,function,green,fall_n::math::green,continuum::strain,code,,yes
11,W,type,Small,fall_n::kin::Small,continuum,code,,yes
12,W,type,Helper,fall_n::kin::detail::Helper,continuum::detail,code,,yes
13,W,function,flat,fall_n::kin::flat,continuum::inner,code,,yes
14,W,function,newton_profile,fall_n::solve::Profile::newton,fall_n,code,,yes
15,W,function,green2,fall_n::math::green2,continuum::strain,code,,yes
16,W,type,Moves1,fall_n::geom::Moves1,geometry::cell,code,,yes
17,W,type,Helper2,fall_n::geom::detail::Helper2,geometry::cell::subentity_detail,code,,yes
18,W,enum,Engine,fall_n::fe2::Engine,fall_n,code,,yes
19,W,type,ElemGeo,fall_n::mesh::ElemGeo,,code,,yes
20,W,type,Lagr,fall_n::mesh::Lagr,,code,,yes
21,W,constant,is_lagr,fall_n::mesh::is_lagr,,code,,yes
22,W,concept,LagrFamily,fall_n::mesh::detail::LagrFamily,,code,,yes
""",
}
EXPECT = {
    "src/continuum/Strain.hh": """#pragma once
namespace fall_n::math {
inline double green(double f) { return f; }
}  // namespace fall_n::math
""",
    "src/continuum/Kin.hh": """#pragma once
namespace fall_n::kin {
struct Small { int s; };
namespace detail { struct Helper { int h; }; }
 inline int flat() { return 0; } 
}  // namespace fall_n::kin
""",
    "src/analysis/Profiles.hh": """#pragma once
namespace fall_n {
inline int newton_profile() { return 1; }
}
""",
    "src/continuum/Mixed.hh": """#pragma once

namespace fall_n::math {

inline double green2(double f) { return f; }

}  // namespace fall_n::math

namespace continuum {
namespace strain {

inline double hencky(double f) { return f; }
}} // namespace continuum::strain
""",
    "src/geometry/Cell.hh": """#pragma once
namespace fall_n::geom {
struct Moves1 {};
}  // namespace fall_n::geom

namespace geometry::cell {

struct Stays1 {};
}

namespace fall_n::geom::detail {

struct Helper2 {};

}  // namespace fall_n::geom::detail

namespace geometry::cell {
namespace subentity_detail {

struct Stays2 {};
}
}  // namespace geometry::cell
""",
    "src/bom.hh": "\ufeff#ifndef BOM_HH\n#define BOM_HH\nnamespace fall_n::fe2 {\nenum class Engine { a, b };\n}\n#endif\n",
    "src/petsc/Owned.hh": """#pragma once
namespace fall_n::petsc {
template <class T> class OwnedHandle { T h; };
using OwnedVec = OwnedHandle<int>;
}  // namespace fall_n::petsc
""",
    "src/petsc/check.hh": """#pragma once
namespace fall_n::petsc::detail {

/// Formats a PETSc error code.
inline int format_petsc_error(int code) { return code; }

}  // namespace fall_n::petsc::detail

namespace fall_n::petsc {

class PetscError { int code; };

}  // namespace fall_n::petsc
""",
    "src/utils/Bench.hh": """#pragma once
#include <chrono>
namespace fall_n::util {
class StopWatch { double t; };
template <class R = int> inline R tick(R r = R{1}) { return r; }
}  // namespace fall_n::util

namespace fall_n {

class Keep { int k; };
}
""",
    "src/algorithms/Box.hh": """#pragma once
namespace fall_n::optim {
template <class T> requires Small<T> && (sizeof(T) > 0) struct Box { T v; void f(); };
template <class T> Box(T) -> Box<T>;
template <class T> void Box<T>::f() {}
}  // namespace fall_n::optim

namespace fall_n::algorithms {

inline int keep() { return 1; }
}  // namespace fall_n::algorithms
""",
    "src/global.hh": """#pragma once
namespace fall_n::util {

struct Global { int g; };
}  // namespace fall_n::util

int keep_global();
""",
}


def run(root, batch, write=True):
    cmd = [sys.executable, str(HERE / "wrap.py"), "--root", str(root), "--batch", batch]
    if write:
        cmd.append("--write")
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in FILES.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "W")
        if p.returncode != 0:
            print(f"batch W failed:\n{p.stdout}{p.stderr}")
            return 1
        for rel, want in EXPECT.items():
            got = (root / rel).read_text(encoding="utf-8")
            if got != want:
                print(f"{rel}: expected\n{want}\ngot\n{got}")
                failures += 1
        if (root / "src/materials/Other.hh").read_text(encoding="utf-8") != \
                FILES["src/materials/Other.hh"]:
            print("batch W: a header of another namespace must stay unchanged")
            failures += 1
        policy = (root / "src/continuum/Policy.hh").read_text(encoding="utf-8")
        opened = policy.find("namespace fall_n::mesh {")
        if opened < 0 or "class ElemGeo;" not in policy[opened:policy.find("}", opened)]:
            print("batch W: a forward declaration moves with its class\n" + policy)
            failures += 1
        if "namespace fall_n::mesh {" not in \
                (root / "src/mesh/ElemGeo.hh").read_text(encoding="utf-8"):
            print("batch W: the class itself moves")
            failures += 1
        lagr = (root / "src/mesh/Lagr.hh").read_text(encoding="utf-8")
        opened = lagr.find("namespace fall_n::mesh {")
        closed = lagr.find("}  // namespace fall_n::mesh\n", opened)
        if opened < 0 or "is_lagr<Lagr<d, n...>> = true;" not in lagr[opened:closed]:
            print("batch W: a variable-template specialization moves with its primary\n" + lagr)
            failures += 1
        before = (root / "src/guarded.hh").read_text(encoding="utf-8")
        p = run(root, "P")
        if p.returncode == 0 or "preprocessor conditional" not in p.stdout:
            print("batch P: a cut inside #ifdef must be refused\n" + p.stdout)
            failures += 1
        if (root / "src/guarded.hh").read_text(encoding="utf-8") != before:
            print("batch P: the refused file must stay unchanged")
            failures += 1
    print("ok" if not failures else f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
