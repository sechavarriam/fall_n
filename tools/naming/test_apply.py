#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of tools/naming/apply.py on a small tree written to a temporary directory.

Run: py -3.12 tools/naming/test_apply.py   (exit 0 when every expectation holds)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
FILES = {
    "src/Tensor.hh": """#pragma once
#include "Model.hh"
// Tensor2 is a symmetric tensor
namespace fall_n::math {
struct Tensor2 { double v; };
inline double trace(const Tensor2& t) { return t.v; }
}
""",
    "src/Model.hh": """#pragma once
namespace fall_n {
class Model {
public:
    int get_domain() const { return 1; }
    int twice() const { return 2 * get_domain(); }
    int thrice() const;
    int count_items() const { return 4; }
};
inline int Model::thrice() const { return 3 * get_domain(); }
namespace elem {
inline double size_of(const Tensor2& t) { return t.v; }
}
}
static const char* label = "Tensor2 get_domain";
""",
    "src/other.hh": """#pragma once
struct Other { int count_items() const { return 0; } };
""",
    "src/use.cpp": """#include "Tensor.hh"
Tensor2 global_t{1.0};
int f(fall_n::Model& m) { return m.get_domain(); }
int h(fall_n::Model& m, Other& o) { return m.count_items() + o.count_items(); }
namespace other { using namespace fall_n; Tensor2 g{2.0}; }
""",
    "src/nested.hh": """#pragma once
namespace fall_n {
struct Context { int c; };
class Solver {
public:
    struct Context { double x; };
    Context ctx;
};
inline Solver::Context make_inner() { return {}; }
inline Context make_outer() { return {}; }
}
""",
    "src/gmsh.hh": """#pragma once
namespace gmsh {
struct Node { int tag; };
inline Node first_node() { return {}; }
}
""",
    "src/node.hh": """#pragma once
#include "gmsh.hh"
namespace fall_n {
struct Node { int id; };
inline Node make_node() { return {}; }
inline gmsh::Node read_node() { return {}; }
inline int count_nodes() { using Node = int; Node n = 3; return n; }
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,W,type,Tensor2,fall_n::math::Tensor2,,code,,yes
2,I,type,Tensor2,fall_n::math::Tensor,fall_n::math,comments,,yes
3,I,member,get_domain,domain,class:Model,code,,yes
4,X,type,Model,fall_n::Tensor,fall_n,code,,yes
5,I,member,count_items,num_items,class:Model,code,,yes
6,I,type,Context,fall_n::Setup,fall_n,code,,yes
7,I,type,Node,fall_n::Vertex,fall_n,code,,yes
""",
}
EXPECT = {
    "W": {
        "src/Model.hh": ["inline double size_of(const math::Tensor2& t)"],
        "src/use.cpp": ["fall_n::math::Tensor2 global_t{1.0};",
                        "using namespace fall_n; math::Tensor2 g{2.0};"],
        "src/Tensor.hh": ["struct Tensor2 { double v; };", "// Tensor2 is a symmetric"],
    },
    "I": {
        "src/Model.hh": ["int domain() const { return 1; }", "return 2 * domain();",
                         "return 3 * domain();", "const math::Tensor& t",
                         "int num_items() const { return 4; }",
                         '"Tensor2 get_domain"'],
        "src/use.cpp": ["fall_n::math::Tensor global_t", "return m.domain();",
                        "math::Tensor g{2.0}",
                        # Other also declares count_items: the access stays and is reported
                        "m.count_items() + o.count_items()"],
        "src/Tensor.hh": ["struct Tensor { double v; };", "// Tensor is a symmetric",
                          "trace(const Tensor& t)"],
        # a type nested in a class keeps its name; the namespace entity is renamed
        # a homonym in another namespace is a different entity
        "src/gmsh.hh": ["struct Node { int tag; };", "inline Node first_node()"],
        "src/node.hh": ["struct Vertex { int id; };", "inline Vertex make_node()",
                        "inline gmsh::Node read_node()",
                        "using Node = int; Node n = 3;"],
        "src/nested.hh": ["struct Setup { int c; };", "struct Context { double x; };",
                          "    Context ctx;", "inline Solver::Context make_inner()",
                          "inline Setup make_outer()"],
    },
}


# Unqualified names outside the row's namespaces: a wrap batch moved petsc::guard and
# petsc::Error to fall_n::petsc. A local variable named guard is another entity; a call may
# reach the function by argument-dependent lookup; a using-declaration makes Error visible.
# The vendored doctest header is never rewritten, and aliases and using-directives of
# the emptied namespace petsc follow it.
UNQUALIFIED = {
    "src/check.hh": """#pragma once
namespace fall_n::petsc {
struct Snes {};
struct Error {};
inline int guard(int x) { return x; }
inline int guard(Snes) { return 0; }
}
""",
    "src/use.cpp": """#include "check.hh"
int f() { const double guard = 1.0; return int(guard) + petsc::guard(2); }
""",
    "src/adl.cpp": """#include "check.hh"
int g() { return guard(fall_n::petsc::Snes{}); }
""",
    "src/using.cpp": """#include "check.hh"
using petsc::Error;
Error last_error;
""",
    "tests/support/doctest.h": """#pragma once
inline int count() { int guard = 0; return guard; }
""",
    # petsc is emptied by the batch: an alias and a using-directive that name it follow it;
    # fall_n still declares entities, so an alias of fall_n stays.
    "src/alias.cpp": """#include "check.hh"
namespace pe = petsc;
namespace fn = fall_n;
using namespace ::petsc;
int h() { return pe::guard(1); }
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,G,function,guard,fall_n::petsc::guard,petsc,code,,yes
2,G,type,Error,fall_n::petsc::Error,petsc,code,,yes
""",
}
UNQUALIFIED_EXPECT = {
    "src/use.cpp": ["const double guard = 1.0;", "int(guard)", "fall_n::petsc::guard(2)"],
    "src/adl.cpp": ["return fall_n::petsc::guard(fall_n::petsc::Snes{});"],
    "src/using.cpp": ["using fall_n::petsc::Error;", "fall_n::petsc::Error last_error;"],
    "tests/support/doctest.h": ["int guard = 0; return guard;"],
    "src/alias.cpp": ["namespace pe = fall_n::petsc;", "namespace fn = fall_n;",
                      "using namespace ::fall_n::petsc;", "return fall_n::petsc::guard(1);"],
}


def check_unqualified():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in UNQUALIFIED.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "G")
        if p.returncode != 0:
            print(f"batch G failed:\n{p.stdout}{p.stderr}")
            return 1
        for rel, needles in UNQUALIFIED_EXPECT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n not in text:
                    print(f"batch G: {rel} lacks {n!r}\n{text}")
                    failures += 1
    return failures


# Inside a file the wrap commit already moved: continuum::strain went to fall_n::math, so a
# bare Tensor2 or trace there names the moved entity by its new namespace and stays as it
# is; it is not ambiguous. Users elsewhere are qualified, and a local variable that shares
# a leaf with a row is left alone.
WRAPPED = {
    "src/tensor.hh": """#pragma once
namespace fall_n::math {
template <int d> class Tensor2 {};
template <int d> double trace(const Tensor2<d>&) { return 0.0; }
template <int d> Tensor2<d> cg(const Tensor2<d>& F) { return F; }
}
""",
    # the wrap moved this block from continuum::strain: its ops:: still means continuum::ops
    "src/strain.hh": """#pragma once
#include "tensor.hh"
namespace fall_n::math {
template <int d> double jacobian(const Tensor2<d>& F) { return trace(F); }
template <int d> double norm(const Tensor2<d>& F) { return trace(ops::cg(F)); }
}
""",
    # a declarator, a member of the enclosing class and an argument-dependent
    # customization point are other entities than the rows' functions
    "src/user.cpp": """#include "strain.hh"
double u(const continuum::Tensor2<3>& t) { return continuum::trace(t); }
namespace other { double v() { double trace = 1.0; return trace; } }
namespace other {
enum class E { a };
inline int labels(E) { return 1; }
inline int count() { return labels(E{}); }
}
""",
    "src/exporter.hh": """#pragma once
#include "tensor.hh"
namespace fall_n::vtk {
class Exporter {
public:
    void f() { std::vector<double> trace(3, 0.0); trace[0] = 1.0; }
};
}
template <class T> class Plastic {
    static double trace(double x) { return x; }
public:
    double g(double x) const { return trace(x); }
};
""",
    # a template parameter, a static member reached through a class template, a
    # using-enum-declaration and an alias of a namespace the batch splits
    "src/rules.hh": """#pragma once
namespace fall_n::math {
enum class Family { legendre, lobatto };
template <int n> struct Line {};
}
namespace fall_n::math::detail {
template <int n> struct Detail {};
}
""",
    "src/rules_use.cpp": """#include "rules.hh"
template <typename Rule> int count_points() { Rule r; return sizeof(r); }
inline auto dyadic_of() { return continuum::Tensor2<3>::cg(0); }
inline bool is_legendre(fall_n::math::Family f) { using enum Family; return f == legendre; }
namespace qs = quad_split;
inline int lines() { qs::Line<2> l; qs::Detail<1> d; return sizeof(l) + sizeof(d); }
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,M,type,Tensor2,fall_n::math::Tensor2,continuum,code,,yes
2,M,function,trace,fall_n::math::trace,continuum,code,,yes
3,M,function,jacobian,fall_n::math::jacobian,continuum::strain,code,,yes
4,M,function,cg,fall_n::math::cg,continuum::ops,code,,yes
5,M,function,labels,fall_n::math::labels,continuum,code,[adl] label table of an enum,yes
6,M,function,weights,GaussRadau::radau_weights,GaussRadau,code,,yes
7,M,type,Rule,fall_n::math::Rule,,code,,yes
8,M,enum,Family,fall_n::math::Family,,code,,yes
9,M,type,Line,fall_n::math::Line,quad_split,code,,yes
10,M,type,Detail,fall_n::math::detail::Detail,quad_split,code,,yes
""",
    # a rename inside a namespace whose name is UpperCamel: the entity stays, so it is no
    # move into a class
    "src/gauss.hh": """#pragma once
namespace GaussRadau {
template <int n> constexpr int weights() { return n; }
}
inline int w3() { return GaussRadau::weights<3>(); }
""",
}
WRAPPED_EXPECT = {
    "src/strain.hh": ["double jacobian(const Tensor2<d>& F) { return trace(F); }",
                      "return trace(cg(F));"],
    "src/user.cpp": ["double u(const fall_n::math::Tensor2<3>& t)",
                     "return fall_n::math::trace(t);",
                     "double trace = 1.0; return trace;",
                     "inline int labels(E) { return 1; }", "return labels(E{});"],
    "src/rules_use.cpp": ["template <typename Rule> int count_points() { Rule r;",
                          "return fall_n::math::Tensor2<3>::cg(0);",
                          "using enum fall_n::math::Family; return f == legendre;",
                          "fall_n::math::Line<2> l; fall_n::math::detail::Detail<1> d;"],
    "src/gauss.hh": ["constexpr int radau_weights() { return n; }",
                     "return GaussRadau::radau_weights<3>();"],
    "src/exporter.hh": ["std::vector<double> trace(3, 0.0);", "static double trace(double x)",
                        "return trace(x);"],
}


def check_wrapped():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in WRAPPED.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "M")
        if p.returncode != 0:
            print(f"batch M failed:\n{p.stdout}{p.stderr}")
            return 1
        if "ambiguous src/strain.hh" in p.stdout:
            print("batch M: a bare name inside the row's new namespace is not ambiguous\n"
                  + p.stdout)
            failures += 1
        if "namespace qs" in (root / "src/rules_use.cpp").read_text(encoding="utf-8"):
            print("batch M: an alias of a namespace the batch splits must go")
            failures += 1
        for rel, needles in WRAPPED_EXPECT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n not in text:
                    print(f"batch M: {rel} lacks {n!r}\n{text}")
                    failures += 1
    return failures


# Enumerators are renamed where the enum declares them and after `using enum`; a type named
# after `->` is a trailing return type; a nested struct sees its outer class's alias; and a
# name qualified by another class (Eigen's M::StorageIndex) is not the class's member.
ENUMS = {
    "src/rule.hh": """#pragma once
namespace fall_n::gauss {
enum class BeamFamily { GaussLegendre, GaussLobatto };
enum Endpoint : int { Left, Right };
inline const char* name(BeamFamily f) {
    using enum BeamFamily;
    switch (f) { case GaussLegendre: return "legendre"; default: return "lobatto"; }
}
template <BeamFamily F> struct Pick;
template <BeamFamily Family, int n> struct Sel { static constexpr bool lo = Family == BeamFamily::GaussLobatto; };
template <> struct Pick<BeamFamily::GaussLegendre> { static constexpr Endpoint e = Endpoint::Left; };
template <int D> struct ConicalRule { int n; };
template <int D> inline auto conical(int n) -> ConicalRule<D> { return ConicalRule<D>{n}; }
template <typename M> class Workspace {
public:
    using StorageIndex = typename M::StorageIndex;
    StorageIndex first{};
};
template <int D> class Conical {
    using Point = int;
    struct Data { Point points[2]; };
    struct Table { std::array<Point, 2> points{}; int count = 0; };
    Data data_{};
};
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,E,enum,BeamFamily,fall_n::gauss::Family,fall_n::gauss,code,,yes
2,E,enumerator,GaussLegendre,legendre,enum:BeamFamily,code,,yes
2,E,enumerator,GaussLobatto,lobatto,enum:BeamFamily,code,,yes
3,E,enumerator,Left,left,enum:Endpoint,code,,yes
3,E,enumerator,Right,right,enum:Endpoint,code,,yes
4,E,type,ConicalRule,fall_n::gauss::DynamicRule,fall_n::gauss,code,,yes
5,E,member,StorageIndex,index_type,class:Workspace,code,,yes
6,E,member,Point,point_type,class:Conical,code,,yes
""",
}
ENUMS_EXPECT = {
    "src/rule.hh": ["enum class Family { legendre, lobatto };",
                    "enum Endpoint : int { left, right };",
                    "using enum Family;", "case legendre: return",
                    "struct Pick<Family::legendre>", "Endpoint e = Endpoint::left;",
                    "-> DynamicRule<D> { return DynamicRule<D>{n}; }",
                    "using index_type = typename M::StorageIndex;", "index_type first{};",
                    "using point_type = int;", "struct Data { point_type points[2]; };",
                    "struct Table { std::array<point_type, 2> points{};"],
}


# A wrap splits a namespace: its helpers go to `detail` and its classes to the public
# namespace. Calls to a helper from a class body of the same file, in a class-level
# initializer or through a template argument list, take the `detail::` qualifier.
SPLIT = {
    "src/cell.hh": """#pragma once
namespace fall_n::geom::detail {
constexpr int count_nodes(int d, int p) { return d * p + 1; }
template <int n> constexpr int node_ijk(int i) { return i * n; }
}  // namespace fall_n::geom::detail
namespace fall_n::geom {
template <int D, int P> class Simplex {
public:
    static constexpr int num_nodes = count_nodes(D, P);
    static constexpr int first = node_ijk<D>(1);
    static constexpr int face(int f) { return count_nodes(D - 1, P) + f; }
};
}  // namespace fall_n::geom
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,S,function,count_nodes,fall_n::geom::detail::count_nodes,geometry::simplex,code,,yes
2,S,function,node_ijk,fall_n::geom::detail::node_ijk,geometry::simplex,code,,yes
3,S,type,Simplex,fall_n::geom::Simplex,geometry::simplex,code,,yes
""",
    "tests/use.cpp": """#include "cell.hh"
int use() {
    using namespace geometry::simplex;
    return Simplex<2, 1>::num_nodes + count_nodes(1, 1);
}
""",
    "tests/cls.cpp": """#include "cell.hh"
using namespace geometry::simplex;
int only_class() { return Simplex<1, 1>::num_nodes; }
""",
}
SPLIT_EXPECT = {
    "src/cell.hh": ["static constexpr int num_nodes = detail::count_nodes(D, P);",
                    "static constexpr int first = detail::node_ijk<D>(1);",
                    "return detail::count_nodes(D - 1, P) + f;",
                    "constexpr int count_nodes(int d, int p)"],
    "tests/use.cpp": ["    using namespace fall_n::geom;\n    using namespace fall_n::geom::detail;\n",
                      "return Simplex<2, 1>::num_nodes + count_nodes(1, 1);"],
    "tests/cls.cpp": ["using namespace fall_n::geom;\nint only_class()",
                      "return Simplex<1, 1>::num_nodes;"],
}
SPLIT_ABSENT = {"tests/cls.cpp": ["detail"], "tests/use.cpp": ["geometry"]}


def check_split():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in SPLIT.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "S")
        if p.returncode != 0:
            print(f"batch S failed:\n{p.stdout}{p.stderr}")
            return 1
        if "ambiguous src/" in p.stdout:
            print("batch S: a helper called from a class body is not ambiguous\n" + p.stdout)
            failures += 1
        for rel, needles in SPLIT_EXPECT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n not in text:
                    print(f"batch S: {rel} lacks {n!r}\n{text}")
                    failures += 1
        for rel, needles in SPLIT_ABSENT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n in text:
                    print(f"batch S: {rel} still has {n!r}\n{text}")
                    failures += 1
    return failures


# A parameter hides a member of the same name: renaming the member `x` to `node` leaves the
# lambda and constructor parameters `x` alone.
HIDDEN = {
    "src/basis.hh": """#pragma once
namespace fall_n::math {
class Basis {
    double v_[3]{};
public:
    constexpr double x(int i) const { return v_[i]; }
    auto shape(int i) const { return [this, i](const double& x) { return x * this->x(i); }; }
    explicit Basis(double x) : v_{x, x, x} { (void)x; }
    double operator()(double x) const { return x + this->x(0); }
    double first() const { return x(0); }
};
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,H,member,x,node,class:Basis,code,,yes
""",
}
HIDDEN_EXPECT = {
    "src/basis.hh": ["constexpr double node(int i) const { return v_[i]; }",
                     "[this, i](const double& x) { return x * this->node(i); }",
                     "explicit Basis(double x) : v_{x, x, x} { (void)x; }",
                     "double operator()(double x) const { return x + this->node(0); }",
                     "double first() const { return node(0); }"],
}


def check_hidden():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in HIDDEN.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "H")
        if p.returncode != 0:
            print(f"batch H failed:\n{p.stdout}{p.stderr}")
            return 1
        # a position forces a token that no row names: the member v_ becomes values_ on
        # line 4 only
        pos = root / "pos.csv"
        pos.write_text("path,line,old,new,column\nsrc/basis.hh,4,v_,values_,12\n",
                       encoding="utf-8", newline="\n")
        q = subprocess.run([sys.executable, str(HERE / "apply.py"), "--root", str(root),
                            "--batch", "H", "--positions", str(pos), "--write"],
                           capture_output=True, text=True)
        text = (root / "src/basis.hh").read_text(encoding="utf-8")
        if q.returncode != 0 or "    double values_[3]{};" not in text \
                or "return v_[i];" not in text:
            print("batch H: a position must force its token without a row\n" + q.stdout + text)
            failures += 1
        for rel, needles in HIDDEN_EXPECT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n not in text:
                    print(f"batch H: {rel} lacks {n!r}\n{text}")
                    failures += 1
    return failures


def check_enums():
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in ENUMS.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "E")
        if p.returncode != 0:
            print(f"batch E failed:\n{p.stdout}{p.stderr}")
            return 1
        if "template parameter Family takes the new name of BeamFamily" not in p.stdout:
            print("batch E: a template parameter named like the new type must be reported\n"
                  + p.stdout)
            failures += 1
        for rel, needles in ENUMS_EXPECT.items():
            text = (root / rel).read_text(encoding="utf-8")
            for n in needles:
                if n not in text:
                    print(f"batch E: {rel} lacks {n!r}")
                    failures += 1
            if failures:
                print(text)
    return failures


LOCALS = {
    "src/holder.hh": """#pragma once
namespace fall_n::mesh {
template <class Rule> struct Holder {
    Rule rule_;
    double first() const { auto xi = rule_.xi(0); return xi + Rule::xi(1); }
};
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,L,local,xi,xi_p,file:src/holder.hh,code,,yes
""",
}


def check_locals():
    """A file-scoped local row never renames a member reached through `.`, `->` or `::`."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in LOCALS.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "L")
        text = (root / "src/holder.hh").read_text(encoding="utf-8")
        want = "auto xi_p = rule_.xi(0); return xi_p + Rule::xi(1);"
        if p.returncode != 0 or want not in text:
            print(f"batch L: expected {want!r}\n{p.stdout}{text}")
            return 1
    return 0


SHADOW = {
    "src/time.hh": """#pragma once
namespace fall_n::old {
inline double step(double t) { return t > 0.0 ? 1.0 : 0.0; }
inline double ramp(double t, double i) {
    double y = -1 + i * step(t);
    return y + (t > step(t) ? 1.0 : 0.0);
}
}
""",
    "src/user.hh": """#pragma once
#include <random>
#include "time.hh"
namespace fall_n::optim {
inline double jitter(std::mt19937& rng, double t) {
    std::normal_distribution<double> step(0.0, 1.0);
    double x = step(rng);
    return x + old::step(t);
}
inline double later(double t) { return old::step(t); }
inline double table(double t) {
    const auto step = [](int i, int j) { return double(i + j); };
    double z = step(1, 2);
    return z + old::step(t);
}
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,S,function,step,fall_n::bc::step,fall_n::old,code,,yes
""",
}


def check_shadow():
    """A local variable named like a function of the batch hides it inside its block."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in SHADOW.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "S")
        text = (root / "src/user.hh").read_text(encoding="utf-8")
        text += (root / "src/time.hh").read_text(encoding="utf-8")
        want = ["double x = step(rng);", "std::normal_distribution<double> step(0.0, 1.0);",
                "return x + bc::step(t);", "inline double later(double t) { return bc::step(t); }",
                "double y = -1 + i * bc::step(t);", "return y + (t > bc::step(t) ? 1.0 : 0.0);",
                "double z = step(1, 2);", "return z + bc::step(t);"]
        missing = [w for w in want if w not in text]
        if p.returncode != 0 or missing:
            print(f"batch S: missing {missing}\n{p.stdout}{text}")
            return 1
    return 0


REQUIRES_TEXT = """template <class G>
concept Shape = requires(const G& g) {
    { g.area()     } -> std::convertible_to<double>;
    { g.moment_y() } -> std::convertible_to<double>;
};
template <class E> struct Holder {
    static constexpr auto tdim = [] {
        if constexpr (requires { E::topological_dim; }) return E::topological_dim;
        else return 0;
    }();
    static constexpr const char* label = "fall_n.physical_group";  // .setup() in a comment
    double H(int i) const requires (E::dim == 3) { return geometry_->H(i); }
    double J(int i) const requires Shape<E> { return element_.dH_dx(i); }
};
"""


def check_requires():
    """requires_members finds members named by requires-expressions, with their line."""
    sys.path.insert(0, str(HERE))
    import apply
    found = sorted(set(apply.requires_members(REQUIRES_TEXT)))
    want = [("area", 3), ("dim", 12), ("moment_y", 4), ("topological_dim", 8)]
    if found != want:
        print(f"requires_members: expected {want}, got {found}")
        return 1
    return 0


MEMBER_SAME = {
    "src/jac.hh": """#pragma once
namespace fall_n::old {
inline double jac(double x) { return 2.0 * x; }
}
namespace fall_n::kin {
struct Shell {
    static double jac(double x) { return old::jac(x); }
    static double twice(double x) { return jac(x) + old::jac(x); }
};
inline double free_use(double x) { return old::jac(x); }
}
namespace fall_n::old {
struct Box {
    double side;
    explicit Box(double s) : side(s) {}
    Box twice() const { return Box(2.0 * side); }
};
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,M,function,jac,fall_n::kin::jac,fall_n::old,code,,yes
2,M,type,Box,fall_n::old::Box,fall_n::old,code,,yes
""",
}


def check_member_same():
    """A shortened spelling inside a class that declares a member with the new leaf would
    name the member: the site keeps one namespace qualifier."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in MEMBER_SAME.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "M")
        text = (root / "src/jac.hh").read_text(encoding="utf-8")
        want = ["static double jac(double x) { return kin::jac(x); }",
                "static double twice(double x) { return jac(x) + kin::jac(x); }",
                "inline double free_use(double x) { return jac(x); }",
                "explicit Box(double s) : side(s) {}",
                "Box twice() const { return Box(2.0 * side); }"]
        missing = [w for w in want if w not in text]
        if p.returncode != 0 or missing:
            print(f"batch M: missing {missing}\n{p.stdout}{text}")
            return 1
    return 0



QUALIFIER = {
    "src/dom.hh": """#pragma once
namespace fall_n::mesh { template <int d> struct Cell {}; struct Plex {}; }
namespace fall_n {
class Domain {
    mesh::Plex mesh_store;
public:
    mesh::Plex& mesh() { return mesh_store; }
    mesh::Cell<3> first() const { return mesh::Cell<3>{}; }
};
inline mesh::Plex& plex_of(Domain& d) { return d.mesh(); }
}
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
1,Q,member,mesh,plex,class:Domain,code,,yes
""",
}


def check_qualifier():
    """A member row does not rename a namespace qualifier with the same name (`mesh::Cell`)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in QUALIFIER.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "Q")
        text = (root / "src/dom.hh").read_text(encoding="utf-8")
        want = ["mesh::Plex& plex() { return mesh_store; }",
                "mesh::Cell<3> first() const { return mesh::Cell<3>{}; }",
                "inline mesh::Plex& plex_of(Domain& d) { return d.plex(); }"]
        missing = [w for w in want if w not in text]
        if p.returncode != 0 or missing:
            print(f"batch Q: missing {missing}\n{p.stdout}{text}")
            return 1
    return 0



# A row for the template parameters of one file renames the declaration of a parameter pack,
# `std::size_t... dims`, as well as its uses (`sizeof...(dims)`, `dims...`).
PACK = {
    "src/lattice.hh": """#pragma once
#include <array>
#include <cstddef>
template <std::size_t... dims>
std::array<double, sizeof...(dims)> lattice() { return {double(dims)...}; }
""",
    "tools/naming/renames.csv": """id,batch,kind,old,new,scope,docs,note,approved
p1,P,tparam,dims,n,file:src/lattice.hh,code,pack,yes
""",
}


def check_pack():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in PACK.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        p = run(root, "P")
        text = (root / "src/lattice.hh").read_text(encoding="utf-8")
        want = ["template <std::size_t... n>", "sizeof...(n)", "double(n)..."]
        missing = [w for w in want if w not in text]
        if p.returncode != 0 or missing or "dims" in text:
            print(f"batch P: missing {missing}\n{p.stdout}{text}")
            return 1
    return 0


def run(root, batch, write=True):
    cmd = [sys.executable, str(HERE / "apply.py"), "--root", str(root), "--batch", batch]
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
        for batch in ("W", "I"):
            p = run(root, batch)
            if p.returncode != 0:
                print(f"batch {batch} failed:\n{p.stdout}{p.stderr}")
                return 1
            if batch == "I" and "ambiguous src/use.cpp:4 count_items" not in p.stdout:
                print("batch I: a member access whose name another class declares must be "
                      "reported as ambiguous\n" + p.stdout)
                failures += 1
            for rel, needles in EXPECT[batch].items():
                text = (root / rel).read_text(encoding="utf-8")
                for n in needles:
                    if n not in text:
                        print(f"batch {batch}: {rel} lacks {n!r}")
                        failures += 1
        # a new name that is already declared stops the batch before writing
        p = run(root, "X")
        if p.returncode == 0 or "already declared" not in p.stdout:
            print("batch X: expected a refusal for an occupied name\n" + p.stdout)
            failures += 1
    failures += check_unqualified()
    failures += check_wrapped()
    failures += check_enums()
    failures += check_split()
    failures += check_hidden()
    failures += check_requires()
    failures += check_locals()
    failures += check_shadow()
    failures += check_member_same()
    failures += check_qualifier()
    failures += check_pack()
    print("ok" if not failures else f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
