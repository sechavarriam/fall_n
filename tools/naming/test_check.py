"""Self-test of check.py: py -3.12 tools/naming/test_check.py

The stiffness symbols of N33 (K, K_T, K_0) read as words inside snake_case names. A
template parameter that receives a policy is named <Role>Policy (D24); one that only
selects a constitutive space is Space; a T suffix is still a finding. A type declared
outside namespace fall_n is a finding.

The scanner reads a using alias inside a function body as local, an alias template with
a requires clause as an alias, a class head with parentheses in its template arguments as
a class, and the init-statement of a for loop; `*p = v;` and `using enum E;` declare
nothing. The member `type` of a trait follows the std idiom.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check  # noqa: E402


def rules(kind, name, scope="fall_n::elem"):
    return {rule for rule, _ in check.check(kind, name, scope)}


def main():
    failures = []

    def expect(cond, what):
        if not cond:
            failures.append(what)

    for name in ("add_K", "add_K_T", "assemble_K_0", "assemble_K_T"):
        expect("CASE" not in rules("function", name), f"{name}: stiffness symbol is a word")
    expect(check.split_words("add_K_T") == ["add", "K_T"], "K_T splits as one word")
    expect("CASE" in rules("function", "assembleK"), "camelCase function is still a finding")

    for name in ("KinematicPolicy", "StoragePolicy", "UpdatePolicy"):
        expect("N17" not in rules("tparam", name), f"{name}: policy parameter (D24)")
    for name in ("MaterialPolicy", "BeamPolicy", "ShellPolicy", "MaterialT", "IntegratorT"):
        expect("N17" in rules("tparam", name), f"{name}: still a finding")
    expect("N6" in rules("concept", "StoragePolicy", "fall_n::mat"), "concept suffix Policy")
    expect("GLOBAL" in rules("type", "KentParkState", "(global)"), "type outside fall_n")
    expect("GLOBAL" not in rules("type", "KentParkState", "fall_n::mat"), "type inside fall_n")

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

    if failures:
        print("test_check: FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("test_check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
