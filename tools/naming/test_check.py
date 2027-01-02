# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Self-test of check.py: py -3.12 tools/naming/test_check.py

The stiffness symbols of N33 (K, K_T, K_0) read as words inside snake_case names. A
template parameter that receives a policy is named <Role>Policy (D24); one that only
selects a constitutive space is Space; a T suffix is still a finding. A type declared
outside namespace fall_n is a finding.

The scanner reads a using alias inside a function body as local, an alias template with
a requires clause as an alias, a class head with parentheses in its template arguments as
a class, and the init-statement of a for loop; `*p = v;` and `using enum E;` declare
nothing. The member `type` of a trait follows the std idiom.

Scope by path: the vendored doctest.h is not read; GLOBAL and N22 hold under include/
only; under tests/ the doctest-style CHECK_* and REQUIRE_* macros and the test namespaces
are accepted; tests/fe2/, tests/api and an example that name fe2 may use `local`, tests/petsc/ a
backend word; notation symbols such as R0, E, G and K_T are names, while DIM and kDim
are still constants in the wrong case. An explicit instantiation and a specialization of
a std template declare no name.

Placement and the rules of W15d: a header under include/fall_n/<ns>/ declares in
fall_n::<ns>, its detail or a closed subnamespace [PLACE], and a qualified definition
declares nothing new; the first declaration after an access label is read, and a public
data member with a trailing underscore is a finding (N12); a block-scope alias is
UpperCamel or ends in _type, and no type name ends in a T suffix (N3); a camelCase value
template parameter or function parameter is a finding (CASE), and so is a parameter named
like its unqualified type or concept (N17, N14); the retired vocabulary of plan B2 is
found inside identifiers (SubModel*, *Relation, ConstitutiveSite, ConstitutiveHandle,
upscal*, subscale) and the retired prefix nlsub_ inside string literals [VOCAB].
"""
import contextlib
import csv
import io
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check  # noqa: E402


def rules(kind, name, scope="fall_n::elem", path="include/fall_n/elem/Beam.hh", context=()):
    return {rule for rule, _ in check.check(kind, name, scope, path, frozenset(context))}


def tree_findings(files, paths):
    """Run check.py on a temporary tree; return {(path, name, rule)}."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for rel, text in files.items():
            f = root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8")
        out = root / "findings.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            check.main(["--root", str(root), "--paths", *paths, "--csv", str(out)])
        with open(out, encoding="utf-8", newline="") as fh:
            return {(r["path"], r["name"], r["rule"]) for r in csv.DictReader(fh)}


def main():
    failures = []

    def expect(cond, what):
        if not cond:
            failures.append(what)

    for name in ("add_K", "add_K_T", "assemble_K_0", "assemble_K_T", "assemble_M", "assemble_C",
                 "assemble_K_sigma"):
        expect("CASE" not in rules("function", name), f"{name}: stiffness symbol is a word")
    expect(check.split_words("add_K_T") == ["add", "K_T"], "K_T splits as one word")
    expect("CASE" in rules("function", "assembleK"), "camelCase function is still a finding")

    for name in ("KinematicPolicy", "StoragePolicy", "UpdatePolicy"):
        expect("N17" not in rules("tparam", name), f"{name}: policy parameter (D24)")
    for name in ("MaterialPolicy", "BeamPolicy", "ShellPolicy", "MaterialT", "IntegratorT"):
        expect("N17" in rules("tparam", name), f"{name}: still a finding")
    expect("N6" in rules("concept", "StoragePolicy", "fall_n::mat"), "concept suffix Policy")
    expect("GLOBAL" in rules("type", "KentParkVariables", "(global)"), "type outside fall_n")
    expect("GLOBAL" not in rules("type", "KentParkVariables", "fall_n::mat"), "type inside fall_n")

    macro = "#define FALL_N_CHECK(x) \\\n    do { int long_continued_name_ = (x); } while (0)\nint y;\n"
    tokens, macros = check.lex(macro)
    expect("long_continued_name_" not in [t for t, _ in tokens], "macro continuation is not code")
    expect([m for m, _ in macros] == ["FALL_N_CHECK"], "macro name is read")

    expect("N7" not in rules("function", "make_vtk_array", "fall_n::io::vtk"), "vtk inside io::vtk")
    expect("N7" in rules("function", "make_vtk_array", "fall_n::io"), "vtk outside io::vtk")
    expect("N7" not in rules("function", "setup_ksp", "fall_n::petsc"), "ksp inside petsc is a word of petsc")

    def decls(code):
        tokens, macros = check.lex(code)
        sc = check.Scanner("x.hh", tokens, macros)
        sc.scan()
        return {(k, n) for k, n, _, _ in sc.decls}

    body = "namespace fall_n::mat {\ninline void f() {\n    using strain_type = int;\n" \
           "    if constexpr (true) { using state_type = int; }\n}\n}\n"
    expect(not {("alias", "strain_type"), ("alias", "state_type")} & decls(body),
           "a using alias inside a function body or block is local")
    expect(("member_alias", "value_type") in decls("struct A { using value_type = int; };"),
           "a member alias is still read")
    req = "namespace fall_n::mat {\ntemplate <class K, class T>\n    requires Pair<K, T>\n" \
          "using TangentMatrix = T;\n}\n"
    expect(("global", "TangentMatrix") not in decls(req) and ("alias", "TangentMatrix") in decls(req),
           "an alias template with a requires clause is an alias")
    expect(("local", "max_component_gap") not in decls("void f(int* max_component_gap) {\n"
                                                        "    *max_component_gap = 3;\n}\n"),
           "a statement that starts with * declares nothing")
    expect(("enum", "Mode") not in decls("struct A {\n    using enum Mode;\n};\n"),
           "using enum declares no enum")
    expect(("local", "new_plane") in decls("void f() {\n    for (int new_plane = 0; new_plane < 3; ++new_plane) {}\n}\n"),
           "a declaration in the init-statement of a for loop is read")
    expect("N19" not in rules("member_alias", "type", "fall_n::gauss::detail"),
           "the member type of a trait")
    expect("N19" in rules("member_alias", "kind", "fall_n::gauss::detail"),
           "another member alias still needs _type")
    head = "namespace fall_n::gauss::detail {\ntemplate <int n>\nstruct CellRule : Table<(n * 2), n> {\n" \
           "    using point_type = int;\n};\ntemplate <class F> struct First;\n" \
           "template <class R, class A> struct First<R(A)> { using type = A; };\n}\n"
    d = decls(head)
    expect(("member_alias", "point_type") in d and ("alias", "point_type") not in d,
           "a class head with parentheses in its template arguments opens the class")
    expect(("member_alias", "type") in d and ("alias", "type") not in d,
           "a partial specialization with a function type opens the class")

    # scope by path
    tree = {
        "tests/support/doctest.h": "namespace doctest { namespace detail { struct BadName_x {}; } }\n"
                                   "#define DOCTEST_CHECK_EQ(a, b) a\n",
        "tests/support/check.hh": "#pragma once\nnamespace fall_n::test {\n"
                                  "inline bool close(double a, double b) { return a == b; }\n}\n"
                                  "#define CHECK_NEAR(a, b) CHECK(fall_n::test::close(a, b))\n"
                                  "#define REQUIRE_WITHIN(a, b) REQUIRE(a == b)\n",
        "tests/support/main.cpp": "#define DOCTEST_CONFIG_IMPLEMENT\n",
        "tests/mat/rejects/harness.cpp": "namespace fall_n_test { struct ReadOnlySite {}; }\n",
        "tests/mat/law.cpp": "struct Fixture {};\nusing Law = int;\nstruct LocalRun {};\n"
                             "namespace fall_n_test::mat_rejects {}\n",
        "tests/fe2/coupling.cpp": "struct LocalRun {};\nusing SiteModel = int;\n",
        "tests/api/concepts.cpp": "using ContinuumLocal = fall_n::fe2::ContinuumLocal<int>;\n"
                                  "using PlainLocal = int;\n",
        "tests/api/plain.cpp": "using PlainLocal = int;\n",
        "tests/petsc/vector.cpp": "inline void make_snes() {}\n",
        "tests/solve/newton.cpp": "inline void make_snes() {}\n",
        "examples/fe2_cantilever/main.cpp": "#include <fall_n/fe2/AffineLocal.hh>\n"
                                            "using LocalModel = fall_n::fe2::AffineLocal;\n"
                                            "constexpr double R0 = 20.0;\n"
                                            "const double E = 200.0e3;\nconst double G = 80.0e3;\n"
                                            "constexpr int DIM = 3;\nconstexpr int kDim = 3;\n",
        "examples/fiber_section/main.cpp": "using LocalModel = int;\nconstexpr double K_T = 1.0;\n",
        "include/fall_n/mat/Law.hh": "#pragma once\nstruct Stray {};\n#define BAD_MACRO 1\n"
                                     "#define CHECK_THING 1\nnamespace test {}\n",
    }
    found = tree_findings(tree, ["include", "tests", "examples"])
    expect(not {f for f in found if f[0] == "tests/support/doctest.h"},
           "the vendored doctest.h is not read")
    expect(not {f for f in found if f[2] in ("GLOBAL", "N22") and not f[0].startswith("include/")},
           "GLOBAL and N22 hold under include/ only")
    expect(("include/fall_n/mat/Law.hh", "Stray", "GLOBAL") in found, "GLOBAL still holds in include/")
    expect(("include/fall_n/mat/Law.hh", "BAD_MACRO", "N22") in found, "N22 still holds in include/")
    expect(not {f for f in found if f[1] in ("CHECK_NEAR", "REQUIRE_WITHIN")},
           "the doctest-style assertion macros of the tests keep their names")
    expect(("include/fall_n/mat/Law.hh", "CHECK_THING", "N22") in found,
           "a CHECK_ macro of the library is still a finding")
    expect("N21" not in rules("macro", "CHECK_NEAR_H", "(preprocessor)", "tests/support/check.hh"),
           "a test assertion macro is not read as an include guard")
    expect(not {f for f in found if f[1] in ("test", "fall_n_test") and f[2] == "N1"
                and f[0].startswith("tests/")},
           "the test namespaces fall_n::test and fall_n_test")
    expect(("tests/mat/law.cpp", "mat_rejects", "N1") in found,
           "a test namespace outside the closed list is still a finding")
    expect(("include/fall_n/mat/Law.hh", "test", "N1") in found, "the library has no test namespace")
    expect(("tests/fe2/coupling.cpp", "LocalRun", "VOCAB") not in found, "local is fe2 vocabulary in tests/fe2")
    expect(("tests/mat/law.cpp", "LocalRun", "VOCAB") in found, "local outside tests/fe2 is a finding")
    expect(("examples/fe2_cantilever/main.cpp", "LocalModel", "VOCAB") not in found,
           "local in an example that uses fe2")
    expect(("examples/fiber_section/main.cpp", "LocalModel", "VOCAB") in found,
           "local in an example that does not use fe2")
    expect(("tests/petsc/vector.cpp", "make_snes", "N7") not in found, "snes is petsc vocabulary in tests/petsc")
    expect(("tests/solve/newton.cpp", "make_snes", "N7") in found, "snes outside tests/petsc is a finding")
    expect(("tests/api/concepts.cpp", "ContinuumLocal", "VOCAB") not in found
           and ("tests/api/concepts.cpp", "PlainLocal", "VOCAB") not in found,
           "local in a test outside the namespace directories that uses fe2")
    expect(("tests/api/plain.cpp", "PlainLocal", "VOCAB") in found,
           "local in a test outside the namespace directories that does not use fe2")
    expect(check.path_namespaces("examples/x/main.cpp", "using namespace fall_n::fe2;\n") == {"fe2"},
           "a using-directive names the namespace")
    expect(not {f for f in found if f[1] in ("R0", "E", "G", "K_T")},
           "notation symbols are names (R0, E, G, K_T)")
    expect(("examples/fe2_cantilever/main.cpp", "DIM", "N15") in found, "DIM is a constant in capitals")
    expect(("examples/fe2_cantilever/main.cpp", "kDim", "N15") in found, "kDim is a constant with k")
    for name in ("R0", "K_T", "K_0"):
        expect("N15" not in rules("constant", name, "fall_n::mat"), f"{name}: notation symbol")
    for name in ("E", "G", "nu", "fc", "fy", "detJ"):
        expect("CASE" not in rules("global", name, "(global)", "tests/mat/law.cpp"),
               f"{name}: notation symbol")
    expect("CASE" in rules("global", "MESH", "(global)", "tests/mat/law.cpp"), "MESH is not a symbol")
    expect("CASE" in rules("enumerator", "E", "fall_n::mat"), "an enumerator is not a symbol")

    inst = "template class fall_n::mat::Instance<int>;\ntemplate struct fall_n::Holder<double>;\n"
    expect(not {n for k, n in decls(inst) if k == "type"}, "an explicit instantiation declares nothing")
    spec = "struct Tally { int n; };\ntemplate <>\nstruct std::formatter<Tally> : std::formatter<int> {\n" \
           "    auto format(const Tally& t, std::format_context& ctx) const { return ctx.out(); }\n};\n"
    d = decls(spec)
    expect(("type", "formatter") not in d, "a specialization of a std template declares no type")
    expect(("function", "format") in d, "the members of a std specialization are read")

    # W15d: placement, access, local type names, parameters and the vocabulary of plan B2
    labels = "namespace fall_n::mesh {\nclass A {\n    int hidden_;\npublic:\n    void declared();\n" \
             "    int shown_;\nprivate:\n    int kept_;\n};\n}\n"
    d = decls(labels)
    expect(("function", "declared") in d, "the first declaration after an access label is read")
    expect(("field", "shown_") in d, "a public member with a trailing underscore is a field")
    expect(("private_field", "kept_") in d, "the first member after private: is read as private")
    expect(("private_field", "hidden_") in d, "a class member before any label is private")
    w15d = {
        "include/fall_n/mat/CrackRecord.hh":
            "#pragma once\nnamespace fall_n::mat { struct CrackRecord {}; }\n"
            "namespace fall_n::mat::detail { struct Kept {}; }\n"
            "namespace fall_n::fe2 { struct CrackSnapshot {}; }\n",
        "include/fall_n/solve/Profile.hh":
            "#pragma once\nnamespace fall_n::solve { struct Profile { void write() const; }; }\n"
            "namespace fall_n {\ninline int make_newton_basic() { return 0; }\n"
            "inline void solve::Profile::write() const {}\n}\n",
        "include/fall_n/io/vtk/Writer.hh": "#pragma once\nnamespace fall_n::io::vtk { struct Writer {}; }\n",
        "include/fall_n/mesh/building.hh":
            "#pragma once\nnamespace fall_n::mesh {\ntemplate <typename ModelT> void load(ModelT& m);\n}\n",
        "build-dev/_deps/x/include/fall_n/mesh/bad.hh": "struct bad_type {};\n",
        "include/fall_n/mesh/Lagrange.hh":
            "#pragma once\nnamespace fall_n::mesh {\nclass Lagrange {\n    int order_{0};\n"
            "public:\n    int id_{0};\n    int points_{0};\nprivate:\n    int ordering_{0};\n};\n"
            "struct Spec { int num_nodes_; };\n}\n",
        "include/fall_n/geom/LagrangeBasis.hh":
            "#pragma once\nnamespace fall_n::geom {\ntemplate <std::size_t nPoints>\nclass Basis {\n"
            "public:\n    explicit Basis(double xCoordinates, double nodes);\n};\n"
            "template <std::size_t n> struct Fine {};\n}\n",
        "include/fall_n/optim/cma_es.hh":
            "#pragma once\nnamespace fall_n::optim {\n"
            "template <SearchSpace Space, Objective Objective>\nvoid cma_es(Space space, Objective o);\n"
            "inline void read(const std::filesystem::path& path, Objective Objective);\n}\n",
        "include/fall_n/kin/Corotational.hh":
            "#pragma once\nnamespace fall_n::kin {\nusing FrameModelT = int;\ninline void f() {\n"
            "    using MatrixT = int;\n    using Matrix6 = int;\n    using strain_type = int;\n"
            "    using bad_alias = int;\n}\n}\n",
        "include/fall_n/fe2/SolveReport.hh":
            "#pragma once\nnamespace fall_n::fe2 {\nclass SubModelSolver {\n    int sub_models_;\n};\n"
            "inline double upscaled_force();\nstruct RelationalComparator {};\n"
            "inline const char* file() { return \"/nlsub_step\"; }\n}\n",
        "include/fall_n/mat/HyperelasticRelation.hh":
            "#pragma once\nnamespace fall_n::mat {\ntemplate <typename Relation> struct Problem {};\n"
            "template <class M> class HyperelasticRelation {};\nusing ConstitutiveSite = int;\n}\n"
            "namespace fall_n { using ConstitutiveHandle = int; }\n",
    }
    found = tree_findings(w15d, ["include"])
    cr, pr = "include/fall_n/mat/CrackRecord.hh", "include/fall_n/solve/Profile.hh"
    expect((cr, "CrackSnapshot", "PLACE") in found, "a mat header that declares in fe2 [PLACE]")
    expect((pr, "make_newton_basic", "PLACE") in found, "a solve header that declares in fall_n [PLACE]")
    expect(not {f for f in found if f[2] == "PLACE" and f[1] in ("CrackRecord", "Kept", "Writer",
                                                                    "Profile", "write")},
           "the home namespace, its detail and its subnamespaces; a qualified definition")
    lg = "include/fall_n/mesh/Lagrange.hh"
    expect({(lg, "id_", "N12"), (lg, "points_", "N12"), (lg, "num_nodes_", "N12")} <= found,
           "a public data member with a trailing underscore (N12)")
    expect(not {f for f in found if f[1] in ("order_", "ordering_")}, "private members keep it")
    expect(("include/fall_n/mesh/building.hh", "ModelT", "N17") in found,
           "a header whose name starts with build is read")
    lb, cma = "include/fall_n/geom/LagrangeBasis.hh", "include/fall_n/optim/cma_es.hh"
    expect((lb, "nPoints", "CASE") in found, "a camelCase value template parameter")
    expect((lb, "xCoordinates", "CASE") in found, "a camelCase function parameter")
    expect(not {f for f in found if f[1] in ("n", "nodes", "Space", "space", "o")},
           "snake_case and constrained parameters pass")
    expect((cma, "Objective", "N17") in found, "a template parameter named like its concept")
    expect((cma, "Objective", "N14") in found, "a parameter named like its unqualified type")
    expect((cma, "path", "N14") not in found, "a parameter of a qualified type of the same name")
    cr2 = "include/fall_n/kin/Corotational.hh"
    expect((cr2, "FrameModelT", "N3") in found, "a T suffix on an alias (N3)")
    expect((cr2, "MatrixT", "N3") in found, "a T suffix on a block-scope alias (N3)")
    expect((cr2, "bad_alias", "CASE") in found, "a block-scope alias in snake_case without _type")
    expect(not {f for f in found if f[1] in ("Matrix6", "strain_type")},
           "a block-scope alias in UpperCamel or ending in _type")
    sr, hr = "include/fall_n/fe2/SolveReport.hh", "include/fall_n/mat/HyperelasticRelation.hh"
    expect({(sr, "SubModelSolver", "VOCAB"), (sr, "sub_models_", "VOCAB"),
            (sr, "upscaled_force", "VOCAB"), (sr, "nlsub_", "VOCAB")} <= found,
           "SubModel, sub_models, upscal and the nlsub_ prefix [VOCAB]")
    expect({(hr, "Relation", "VOCAB"), (hr, "HyperelasticRelation", "VOCAB"),
            (hr, "ConstitutiveSite", "VOCAB"), (hr, "ConstitutiveHandle", "VOCAB")} <= found,
           "Relation, ConstitutiveSite and ConstitutiveHandle in type names [VOCAB]")
    expect((sr, "RelationalComparator", "VOCAB") not in found, "Relational is another word")

    if failures:
        print("test_check: FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("test_check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
