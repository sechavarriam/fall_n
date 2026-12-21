// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Precedence of the PETSc options of the user over the solver profiles: an option in the
// options database wins over the primary profile of NonlinearAnalysis and DynamicAnalysis,
// a fallback profile runs with its own settings, the ASM subdomain settings of a profile stay
// out of the global options database, and the local models of FE² read only the options with
// the prefix local_.
//
// Every case sets its options through ScopedOptions, which clears them when the case ends.

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Profile.hh>

#include <fall_n/mat/Hyperelastic.hh>

#include "doctest.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

namespace {

// Sets PETSc options in the global database for the lifetime of the object and clears them
// after, so the solvers of other test cases keep their defaults.
struct ScopedOptions {
    std::vector<std::string> names;
    ScopedOptions(std::initializer_list<std::pair<const char*, const char*>> options)
    {
        for (const auto& [name, value] : options) {
            PetscOptionsSetValue(nullptr, name, value);
            names.emplace_back(name);
        }
    }
    ~ScopedOptions()
    {
        for (const auto& name : names)
            PetscOptionsClearValue(nullptr, name.c_str());
    }
    ScopedOptions(const ScopedOptions&) = delete;
    ScopedOptions& operator=(const ScopedOptions&) = delete;
};

// Every entry of the global options database, as one string.
std::string global_options()
{
    char* text = nullptr;
    PetscOptionsGetAll(nullptr, &text);
    std::string all = text != nullptr ? text : "";
    PetscFree(text);
    return all;
}

// True when a solver has read the option, given with its leading dash; PetscOptionsUsed takes
// the name without it.
bool option_used(const char* name)
{
    PetscBool used = PETSC_FALSE;
    PetscOptionsUsed(nullptr, name + 1, &used);
    return used == PETSC_TRUE;
}

void create_unit_cube(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.build();
}

using CubeModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>>;

// One hex8 of Saint Venant-Kirchhoff material in total Lagrangian kinematics, clamped at
// x = 0 and pulled along x at x = 1: a nonlinear problem that Newton solves in a few
// iterations.
struct Cube {
    fall_n::Domain<3> domain;
    fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> relation{
        fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(200.0, 0.3)};
    fall_n::Material<fall_n::mat::Solid3D> material{relation, fall_n::mat::ElasticUpdate{}};
    std::unique_ptr<CubeModel> model;

    explicit Cube(double force)
    {
        create_unit_cube(domain);
        model = std::make_unique<CubeModel>(domain, material);
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();
        model->set_density(1.0);
        for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
            model->add_load(id, force / 4.0, 0.0, 0.0);
    }
};

std::string solver_type(SNES snes)
{
    SNESType type = nullptr;
    SNESGetType(snes, &type);
    return type != nullptr ? type : "";
}

struct SnesTolerances {
    PetscReal atol, rtol, stol;
    PetscInt max_it, max_funcs;
};

SnesTolerances solver_tolerances(SNES snes)
{
    SnesTolerances t{};
    SNESGetTolerances(snes, &t.atol, &t.rtol, &t.stol, &t.max_it, &t.max_funcs);
    return t;
}

// KSP type and PC type of the first ASM subdomain of a KSP whose PC is PCASM and set up.
std::pair<std::string, std::string> asm_subdomain_types(KSP ksp)
{
    PC pc = nullptr;
    KSPGetPC(ksp, &pc);
    PetscInt num_local = 0;
    PetscInt first = 0;
    KSP* sub = nullptr;
    PCASMGetSubKSP(pc, &num_local, &first, &sub);
    REQUIRE(num_local > 0);
    KSPType ksp_type = nullptr;
    KSPGetType(sub[0], &ksp_type);
    PC sub_pc = nullptr;
    KSPGetPC(sub[0], &sub_pc);
    PCType pc_type = nullptr;
    PCGetType(sub_pc, &pc_type);
    return {ksp_type != nullptr ? ksp_type : "", pc_type != nullptr ? pc_type : ""};
}

} // namespace

TEST_CASE("a user option wins over the primary profile")
{
    const ScopedOptions options{{"-snes_type", "newtontr"}};
    Cube cube{0.5};
    fall_n::NonlinearAnalysis nl{*cube.model};
    REQUIRE(nl.solve());

    // the default profile asks for Newton with a line search; the user option replaces it
    CHECK(solver_type(nl.snes()) == SNESNEWTONTR);
    CHECK(nl.report().last.snes_type == SNESNEWTONTR);
    CHECK(nl.report().last.profile.label == "newton_backtracking");
    CHECK(nl.report().num_attempts == 1);
}

TEST_CASE("the step report reads the solver settings back from PETSc")
{
    const ScopedOptions options{{"-snes_rtol", "1e-9"},
                                {"-snes_max_it", "25"},
                                {"-ksp_type", "gmres"},
                                {"-pc_type", "jacobi"}};
    Cube cube{0.5};
    fall_n::NonlinearAnalysis nl{*cube.model};
    REQUIRE(nl.solve());

    const auto& report = nl.report();
    CHECK(report.last.snes_type == SNESNEWTONLS);
    CHECK(report.last.line_search_type == SNESLINESEARCHBT);
    CHECK(report.last.ksp_type == KSPGMRES);
    CHECK(report.last.pc_type == PCJACOBI);
    CHECK(report.last.rtol == 1.0e-9);
    CHECK(report.last.max_iter == 25);
    // the options the user did not give keep the values of the profile
    CHECK(report.last.atol == 1.0e-10);
    CHECK(report.last.step_rtol == 1.0e-12);
}

TEST_CASE("a fallback profile runs with its own type and tolerances, not the user's")
{
    auto primary = fall_n::solve::Profile::newton_backtracking("primary");
    auto fallback = fall_n::solve::Profile::newton_l2("fallback");
    fallback.rtol = 1.0e-9;
    fallback.max_iter = 30;

    {
        // control: without options the primary converges on the first attempt
        Cube cube{0.5};
        fall_n::NonlinearAnalysis nl{*cube.model};
        nl.set_profiles({primary, fallback});
        REQUIRE(nl.solve());
        CHECK(nl.report().num_attempts == 1);
        CHECK(nl.report().last.profile.label == "primary");
    }

    // one trust-region iteration cannot reach a relative residual of 1e-14
    const ScopedOptions options{
        {"-snes_type", "newtontr"}, {"-snes_max_it", "1"}, {"-snes_rtol", "1e-14"}};
    Cube cube{0.5};
    fall_n::NonlinearAnalysis nl{*cube.model};
    nl.set_profiles({primary, fallback});
    REQUIRE(nl.solve());

    const auto& report = nl.report();
    CHECK(report.num_attempts == 2);
    CHECK(report.last.profile.label == "fallback");
    CHECK(report.last.snes_type == SNESNEWTONLS);
    CHECK(report.last.rtol == 1.0e-9);
    CHECK(report.last.max_iter == 30);
    CHECK(solver_type(nl.snes()) == SNESNEWTONLS);
    const auto tolerances = solver_tolerances(nl.snes());
    CHECK(tolerances.rtol == 1.0e-9);
    CHECK(tolerances.max_it == 30);
}

TEST_CASE("an analysis with an options prefix reads only the options with that prefix")
{
    const ScopedOptions options{{"-snes_type", "ksponly"}, {"-local_snes_type", "newtontr"}};
    Cube cube{0.5};
    fall_n::NonlinearAnalysis nl{*cube.model, fall_n::solve::local_options_prefix};
    REQUIRE(nl.solve());
    CHECK(solver_type(nl.snes()) == SNESNEWTONTR);
    CHECK(nl.report().last.snes_type == SNESNEWTONTR);
    CHECK(!option_used("-snes_type"));
}

TEST_CASE("the tangent predictor reads the options with the prefix predictor_")
{
    const ScopedOptions options{{"-predictor_ksp_type", "preonly"}};
    Cube cube{1.0};
    fall_n::NonlinearAnalysis nl{*cube.model};
    nl.set_predictor({.enabled = true, .kind = fall_n::solve::Predictor::tangent});
    REQUIRE(nl.solve_incremental({.count = 2}));
    CHECK(option_used("-predictor_ksp_type"));
}

TEST_CASE("a user option reaches the SNES of DynamicAnalysis only under the primary profile")
{
    const ScopedOptions options{{"-snes_type", "newtontr"}};
    Cube cube{0.0};
    fall_n::DynamicAnalysis dyn{*cube.model};
    dyn.set_profiles({fall_n::solve::Profile::newton_backtracking("primary"),
                      fall_n::solve::Profile::newton_l2("fallback")});
    dyn.setup();

    SNES snes = nullptr;
    TSGetSNES(dyn.ts(), &snes);
    CHECK(solver_type(snes) == SNESNEWTONTR);

    dyn.select_profile(1);
    CHECK(solver_type(snes) == SNESNEWTONLS);

    dyn.select_profile(0);
    CHECK(solver_type(snes) == SNESNEWTONTR);
}

TEST_CASE("the ASM subdomain settings stay out of the global options database")
{
    // An empty prefix: the subdomain options of the profile would read -sub_ksp_type and
    // -sub_pc_type, which every unprefixed solver reads too.
    auto profile = fall_n::solve::Profile::newton_gmres_asm();
    profile.linear_tuning.prefix.clear();

    const std::string before = global_options();
    {
        Cube cube{0.5};
        fall_n::NonlinearAnalysis nl{*cube.model};
        nl.set_profiles({profile});
        REQUIRE(nl.solve());

        KSP ksp = nullptr;
        SNESGetKSP(nl.snes(), &ksp);
        const auto [sub_ksp, sub_pc] = asm_subdomain_types(ksp);
        CHECK(sub_ksp == KSPPREONLY);
        CHECK(sub_pc == PCLU);
    }
    CHECK(global_options() == before);

    PetscBool found = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, "-sub_ksp_type", &found);
    CHECK(!found);
    PetscOptionsHasName(nullptr, nullptr, "-sub_pc_type", &found);
    CHECK(!found);

    // A second solver without a prefix gets the PETSc defaults on its subdomains.
    Mat A = nullptr;
    MatCreateSeqAIJ(PETSC_COMM_SELF, 8, 8, 3, nullptr, &A);
    for (PetscInt i = 0; i < 8; ++i) {
        if (i > 0)
            MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES);
        MatSetValue(A, i, i, 2.0, INSERT_VALUES);
        if (i + 1 < 8)
            MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES);
    }
    MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
    Vec x = nullptr;
    Vec b = nullptr;
    MatCreateVecs(A, &x, &b);
    VecSet(b, 1.0);
    KSP other = nullptr;
    KSPCreate(PETSC_COMM_SELF, &other);
    KSPSetOperators(other, A, A);
    PC pc = nullptr;
    KSPGetPC(other, &pc);
    PCSetType(pc, PCASM);
    KSPSetFromOptions(other);
    KSPSolve(other, b, x);
    CHECK(asm_subdomain_types(other).second != PCLU);
    KSPDestroy(&other);
    VecDestroy(&x);
    VecDestroy(&b);
    MatDestroy(&A);
}

TEST_CASE("a user option with the ASM prefix wins over the subdomain settings of the profile")
{
    const ScopedOptions options{{"-asm_sub_pc_type", "ilu"}};
    const std::string before = global_options();
    Cube cube{0.5};
    fall_n::NonlinearAnalysis nl{*cube.model};
    nl.set_profiles({fall_n::solve::Profile::newton_gmres_asm()});
    REQUIRE(nl.solve());

    KSP ksp = nullptr;
    SNESGetKSP(nl.snes(), &ksp);
    CHECK(asm_subdomain_types(ksp).second == PCILU);
    CHECK(global_options() == before);
}

namespace {

fall_n::fe2::BeamEnds pulled_segment()
{
    fall_n::fe2::BeamEnds ends;
    ends.element_id = 0;
    ends.point_a = {0.0, 0.0, 0.0};
    ends.point_b = {1.0, 0.0, 0.0};
    ends.up = {0.0, 1.0, 0.0};
    for (auto* face : {&ends.face_a, &ends.face_b}) {
        face->R = Eigen::Matrix3d::Identity();
        face->u_local = Eigen::Vector3d::Zero();
        face->theta_local = Eigen::Vector3d::Zero();
        face->E = 200.0;
        face->G = 80.0;
        face->nu = 0.25;
    }
    ends.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ends.face_b.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ends.face_b.u_local = Eigen::Vector3d{5.0e-5, 0.0, 0.0};
    return ends;
}

// Last SNES reason of the first solve of the smallest local model of the fe2 tests.
fall_n::fe2::SolveReport solve_local_model()
{
    fall_n::fe2::Coordinator coordinator;
    coordinator.add(pulled_segment());
    coordinator.build(fall_n::fe2::LocalSpec{0.30, 0.40, 2, 2, 4});
    fall_n::fe2::ContinuumLocal<> local{
        coordinator.domains()[0], 30.0, ".",
        fall_n::fe2::ContinuumLocalOptions{.vtk = {.interval = 9999}}};
    return local.solve_step(0.0);
}

} // namespace

TEST_CASE("a local model reads the options with the prefix local_ and no others")
{
    {
        // KSPONLY takes one linear step and reports SNES_CONVERGED_ITS
        const ScopedOptions options{{"-local_snes_type", "ksponly"}};
        const auto report = solve_local_model();
        CHECK(report.converged);
        CHECK(report.reason == SNES_CONVERGED_ITS);
        CHECK(report.num_iter == 1);
        CHECK(option_used("-local_snes_type"));
    }
    {
        const ScopedOptions options{{"-snes_type", "ksponly"}};
        const auto report = solve_local_model();
        CHECK(report.converged);
        CHECK(report.reason != SNES_CONVERGED_ITS);
        CHECK(!option_used("-snes_type"));
    }
}

TEST_CASE("every option the cases set is cleared")
{
    for (const char* name : {"-snes_type", "-snes_max_it", "-snes_rtol", "-ksp_type", "-pc_type",
                             "-asm_sub_pc_type", "-local_snes_type", "-predictor_ksp_type"}) {
        PetscBool found = PETSC_TRUE;
        PetscOptionsHasName(nullptr, nullptr, name, &found);
        CHECK_MESSAGE(!found, name);
    }
}
