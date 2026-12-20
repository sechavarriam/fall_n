"""Self-test of check.py: py -3.12 tools/naming/test_check.py

The stiffness symbols of N33 (K, K_T, K_0) read as words inside snake_case names. A
template parameter that receives a policy is named <Role>Policy (D24); one that only
selects a constitutive space is Space; a T suffix is still a finding. A type declared
outside namespace fall_n is a finding.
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

    if failures:
        print("test_check: FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("test_check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
