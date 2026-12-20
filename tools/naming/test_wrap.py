#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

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


# Customization points: each labels/to_string overload goes with the type it takes.
ADL_FILES = {
    # (a) two enums of one header go to two namespaces, a third stays (c)
    "src/out/Profile.hh": """#pragma once
namespace fall_n {

// Files the writer keeps.
enum class Profile { minimal, full };

enum class Filter { all, visible };

enum class Unit { metre, second };

/// Label table of Profile.
constexpr std::array<util::Label<Profile>, 2> labels(Profile) noexcept
{
    return {{{Profile::minimal, "minimal"}, {Profile::full, "full"}}};
}
static_assert(util::is_complete(labels(Profile{})));

constexpr std::string_view to_string(Profile profile) noexcept { return util::to_string(profile); }

constexpr std::array<util::Label<Filter>, 2> labels(Filter) noexcept
{
    return {{{Filter::all, "all"}, {Filter::visible, "visible"}}};
}
static_assert(util::is_complete(labels(Filter{})));

constexpr std::string_view to_string(Filter filter) noexcept { return util::to_string(filter); }

constexpr std::array<util::Label<Unit>, 2> labels(Unit) noexcept
{
    return {{{Unit::metre, "m"}, {Unit::second, "s"}}};
}

constexpr std::string_view to_string(Unit unit) noexcept { return util::to_string(unit); }

}  // namespace fall_n
""",
    # (b) the enum is declared in another header of the batch
    "src/out/Kind.hh": """#pragma once
namespace fall_n {
enum class Kind { solid, shell };
}  // namespace fall_n
""",
    "src/out/KindLabels.hh": """#pragma once
#include "Kind.hh"
namespace fall_n {
constexpr std::array<util::Label<Kind>, 2> labels(Kind) noexcept
{
    return {{{Kind::solid, "solid"}, {Kind::shell, "shell"}}};
}
}  // namespace fall_n
""",
    # (d) qualified parameter types: a nested namespace, and an enum nested in a class
    "src/out/Qual.hh": """#pragma once
namespace fall_n {
namespace gfx {
enum class Shade { flat, smooth };
}  // namespace gfx

struct Options {
    enum class Mode { fast, exact };
};

constexpr std::array<util::Label<gfx::Shade>, 2> labels(gfx::Shade) noexcept
{
    return {{{gfx::Shade::flat, "flat"}, {gfx::Shade::smooth, "smooth"}}};
}

constexpr std::string_view to_string(const Options::Mode& mode) noexcept { return "mode"; }
}  // namespace fall_n
""",
    # (e) types no file declares: the row of kind adl that names the type, else the
    # plain rows of the name
    "src/out/Vendor.hh": """#pragma once
#include <vendor/color.h>
namespace fall_n {
constexpr std::string_view to_string(vendor::Color color) noexcept { return "color"; }
constexpr std::string_view to_string(vendor::Tone tone) noexcept { return "tone"; }
template <class E>
constexpr std::string_view to_string(E e) noexcept { return "e"; }
}  // namespace fall_n
""",
    # a plain to_string row elsewhere and an overload that lands in the same namespace
    "src/out/Mixed.hh": """#pragma once
namespace fall_n::frac {
enum class Crack { open, shut };
constexpr std::string_view to_string(Crack crack) noexcept { return "crack"; }
}  // namespace fall_n::frac

namespace fall_n {
enum class Gap { wide, narrow };
constexpr std::string_view to_string(Gap gap) noexcept { return "gap"; }
}  // namespace fall_n
""",
    # batch T1aw has the [adl] row, T1bw of the same lot moves the enum: wrap them together
    "src/out/Split.hh": """#pragma once
namespace fall_n {
enum class Split { left, right };
constexpr std::array<util::Label<Split>, 2> labels(Split) noexcept
{
    return {{{Split::left, "left"}, {Split::right, "right"}}};
}
}  // namespace fall_n
""",
    # not a header of the batch: left alone, with a note for the overload whose enum moves
    "src/other/Extra.hh": """#pragma once
#include "../out/Kind.hh"
namespace fall_n {
constexpr std::string_view to_string(Kind kind) noexcept { return "kind"; }
}  // namespace fall_n
""",
    "tools/naming/destinations.csv": """current_file,new_file,namespace,status
out/Profile.hh,out/Profile.hh,out,public
out/Kind.hh,out/Kind.hh,out,public
out/KindLabels.hh,out/KindLabels.hh,out,public
out/Qual.hh,out/Qual.hh,out,public
out/Vendor.hh,out/Vendor.hh,out,public
out/Mixed.hh,out/Mixed.hh,out,public
out/Split.hh,out/Split.hh,out,public
other/Extra.hh,other/Extra.hh,other,public
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
a1,A,enum,Profile,fall_n::out::vtk::Profile,fall_n,code,,yes
a2,A,enum,Filter,fall_n::out::Filter,fall_n,code,,yes
a3,A,function,labels,fall_n::out::labels,fall_n,code,[adl] label table of an enum,yes
a4,A,function,to_string,fall_n::out::to_string,fall_n,code,[coverage] leaf kept,yes
a5,A,adl,to_string(Color),fall_n::out::vtk::to_string,fall_n,code,[w9 a] adl overload,yes
a6,A,enum,Kind,fall_n::out::vtk::Kind,fall_n,code,,yes
a7,A,enum,Shade,fall_n::out::gfx::Shade,fall_n::gfx,code,,yes
a8,A,type,Options,fall_n::out::Options,fall_n,code,,yes
a9,A,enum,Crack,fall_n::out::Crack,fall_n::frac,code,,yes
a10,A,function,to_string,fall_n::out::to_string,fall_n::frac,code,[coverage] leaf kept,yes
a11,A,enum,Gap,fall_n::out::Gap,fall_n,code,,yes
s1,T1aw,function,labels,fall_n::out::labels,fall_n,code,[adl] label table of an enum,yes
s2,T1bw,enum,Split,fall_n::out::vtk::Split,fall_n,code,,yes
""",
}
ADL_EXPECT = {
    "src/out/Profile.hh": """#pragma once
namespace fall_n::out::vtk {

// Files the writer keeps.
enum class Profile { minimal, full };

}  // namespace fall_n::out::vtk

namespace fall_n::out {

enum class Filter { all, visible };

}  // namespace fall_n::out

namespace fall_n {

enum class Unit { metre, second };

}  // namespace fall_n

namespace fall_n::out::vtk {

/// Label table of Profile.
constexpr std::array<util::Label<Profile>, 2> labels(Profile) noexcept
{
    return {{{Profile::minimal, "minimal"}, {Profile::full, "full"}}};
}
static_assert(util::is_complete(labels(Profile{})));

constexpr std::string_view to_string(Profile profile) noexcept { return util::to_string(profile); }

}  // namespace fall_n::out::vtk

namespace fall_n::out {

constexpr std::array<util::Label<Filter>, 2> labels(Filter) noexcept
{
    return {{{Filter::all, "all"}, {Filter::visible, "visible"}}};
}
static_assert(util::is_complete(labels(Filter{})));

constexpr std::string_view to_string(Filter filter) noexcept { return util::to_string(filter); }

}  // namespace fall_n::out

namespace fall_n {

constexpr std::array<util::Label<Unit>, 2> labels(Unit) noexcept
{
    return {{{Unit::metre, "m"}, {Unit::second, "s"}}};
}

constexpr std::string_view to_string(Unit unit) noexcept { return util::to_string(unit); }

}  // namespace fall_n
""",
    "src/out/KindLabels.hh": """#pragma once
#include "Kind.hh"
namespace fall_n::out::vtk {
constexpr std::array<util::Label<Kind>, 2> labels(Kind) noexcept
{
    return {{{Kind::solid, "solid"}, {Kind::shell, "shell"}}};
}
}  // namespace fall_n::out::vtk
""",
    "src/out/Qual.hh": """#pragma once
namespace fall_n::out {
namespace gfx {
enum class Shade { flat, smooth };
}  // namespace gfx

struct Options {
    enum class Mode { fast, exact };
};

}  // namespace fall_n::out

namespace fall_n::out::gfx {

constexpr std::array<util::Label<gfx::Shade>, 2> labels(gfx::Shade) noexcept
{
    return {{{gfx::Shade::flat, "flat"}, {gfx::Shade::smooth, "smooth"}}};
}

}  // namespace fall_n::out::gfx

namespace fall_n::out {

constexpr std::string_view to_string(const Options::Mode& mode) noexcept { return "mode"; }
}  // namespace fall_n::out
""",
    "src/out/Vendor.hh": """#pragma once
#include <vendor/color.h>
namespace fall_n::out::vtk {
constexpr std::string_view to_string(vendor::Color color) noexcept { return "color"; }
}  // namespace fall_n::out::vtk

namespace fall_n::out {

constexpr std::string_view to_string(vendor::Tone tone) noexcept { return "tone"; }
template <class E>
constexpr std::string_view to_string(E e) noexcept { return "e"; }
}  // namespace fall_n::out
""",
    "src/out/Mixed.hh": """#pragma once
namespace fall_n::out {
enum class Crack { open, shut };
constexpr std::string_view to_string(Crack crack) noexcept { return "crack"; }
}  // namespace fall_n::out

namespace fall_n::out {
enum class Gap { wide, narrow };
constexpr std::string_view to_string(Gap gap) noexcept { return "gap"; }
}  // namespace fall_n::out
""",
}
ADL_NOTES = [
    "row a4: to_string in 'fall_n' is a customization point",
    "src/out/Profile.hh: labels(Profile) follows fall_n::Profile to fall_n::out::vtk",
    "src/out/Profile.hh: to_string(Filter) follows fall_n::Filter to fall_n::out",
    "src/out/Profile.hh: labels(Unit) stays in 'fall_n' with fall_n::Unit",
    "src/out/KindLabels.hh: labels(Kind) follows fall_n::Kind to fall_n::out::vtk",
    "src/out/Qual.hh: labels(gfx::Shade) follows fall_n::gfx::Shade to fall_n::out::gfx",
    "src/out/Qual.hh: to_string(Options::Mode) follows fall_n::Options to fall_n::out",
    "src/out/Vendor.hh: to_string(vendor::Color) follows row a5 to fall_n::out::vtk (fallback",
    "src/out/Vendor.hh: to_string(vendor::Tone) follows row a4 to fall_n::out (fallback",
    "src/out/Vendor.hh: to_string(E) follows row a4 to fall_n::out (fallback: E is a template",
    "src/other/Extra.hh: to_string(Kind) follows fall_n::Kind to fall_n::out::vtk, but the "
    "file is left alone",
]


def check_adl():
    """Batch A: the overloads of customization points follow the types they take."""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in ADL_FILES.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "A")
        if p.returncode != 0:
            print(f"batch A failed:\n{p.stdout}{p.stderr}")
            return 1
        for rel, want in ADL_EXPECT.items():
            got = (root / rel).read_text(encoding="utf-8")
            if got != want:
                print(f"{rel}: expected\n{want}\ngot\n{got}")
                failures += 1
        for note in ADL_NOTES:
            if note not in p.stdout:
                print(f"batch A: missing note '{note}'\n{p.stdout}")
                failures += 1
        if "stays behind" in p.stdout:
            print(f"batch A: T1bw is another lot, no hint expected\n{p.stdout}")
            failures += 1
        if (root / "src/other/Extra.hh").read_text(encoding="utf-8") != \
                ADL_FILES["src/other/Extra.hh"]:
            print("batch A: a header of another namespace must stay unchanged")
            failures += 1
        p = run(root, "T1aw", write=False)
        if "labels(Split) stays behind when batch T1bw moves fall_n::Split to " \
                "fall_n::out::vtk" not in p.stdout or "--batch T1aw T1bw" not in p.stdout:
            print(f"batch T1aw: the split batches must be reported\n{p.stdout}")
            failures += 1
        p = run(root, "T1aw T1bw")
        split = (root / "src/out/Split.hh").read_text(encoding="utf-8")
        if p.returncode != 0 or split != ADL_FILES["src/out/Split.hh"].replace(
                "namespace fall_n {", "namespace fall_n::out::vtk {").replace(
                "// namespace fall_n\n", "// namespace fall_n::out::vtk\n"):
            print(f"batches T1aw T1bw: labels(Split) goes with Split\n{p.stdout}\n{split}")
            failures += 1
    return failures


def run(root, batch, write=True):
    cmd = [sys.executable, str(HERE / "wrap.py"), "--root", str(root), "--batch",
           *batch.split()]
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
    failures += check_adl()
    print("ok" if not failures else f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
