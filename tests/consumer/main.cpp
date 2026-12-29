// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A program outside the fall_n tree. It finds the installed package and includes the public
// headers by their installed paths. It checks that the installed version header matches the
// version find_package found, and three small problems against their closed form:
//
// - one isotropic linear elastic material point under uniaxial strain, σ_xx = (λ + 2μ) ε and
//   σ_yy = λ ε;
// - a problem written here, with one unknown and neither a domain nor a mesh, solved by
//   fall_n::NonlinearAnalysis;
// - two models on one domain, a bar alone and the same bar with a spring written here as a term
//   of the model.

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/version.hh>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include <petscmat.h>
#include <petscvec.h>

namespace {

namespace petsc = fall_n::petsc;

/// True when a value is within a relative gap of 1e-9 of the expected one. Reports both.
bool matches(const char* name, double value, double expected)
{
    const bool close = std::abs(value - expected) <= 1.0e-9 * std::abs(expected);
    std::printf("  %-28s %.12g, expected %.12g%s\n", name, value, expected,
                close ? "" : "  <-- FAILED");
    return close;
}

/// Entry i of a sequential vector.
double entry(Vec v, PetscInt i)
{
    PetscScalar value = 0.0;
    FALL_N_PETSC_CHECK(VecGetValues(v, 1, &i, &value));
    return static_cast<double>(value);
}

bool check_material()
{
    const double E = 200000.0; // [F/L²]
    const double nu = 0.3;     // [-]
    const double eps = 1.0e-3; // [-]

    const fall_n::Material material{fall_n::mat::LinearElastic3D{E, nu}};
    const auto sigma =
        material.point().stress(fall_n::mat::Strain<6>{eps, 0.0, 0.0, 0.0, 0.0, 0.0});

    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const bool axial = matches("sigma_xx", sigma[0], (lambda + 2.0 * mu) * eps);
    return matches("sigma_yy", sigma[1], lambda * eps) && axial;
}

/// A spring that hardens, with one unknown u and the load λ f:
///
///     r(u) = k u + c u³ − λ f,   K_T(u) = k + 3 c u².
///
/// It names no node, no cell and no DM. Its state (u, λ) is in two slots, the accepted one and
/// the trial one, as fall_n::NonlinearAnalysis asks.
class HardeningSpring {
    /// Unknown and load factor of one slot.
    struct State {
        double u{0.0};      ///< unknown [L]
        double lambda{0.0}; ///< load factor [-]
    };

    double k_;         ///< stiffness [F/L]
    double c_;         ///< cubic hardening [F/L³]
    double f_;         ///< reference force [F]
    State accepted_{}; ///< accepted state
    State trial_{};    ///< trial state

    static void set(Vec v, double value)
    {
        FALL_N_PETSC_CHECK(VecSetValue(v, 0, value, INSERT_VALUES));
        FALL_N_PETSC_CHECK(VecAssemblyBegin(v));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(v));
    }

public:
    using checkpoint_type = State;

    HardeningSpring(double k, double c, double f) : k_{k}, c_{c}, f_{f} {}

    [[nodiscard]] petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        FALL_N_PETSC_CHECK(VecCreateSeq(PETSC_COMM_SELF, 1, &v));
        return petsc::OwnedUnknowns{v};
    }
    [[nodiscard]] petsc::OwnedMat make_matrix() const
    {
        Mat K = nullptr;
        FALL_N_PETSC_CHECK(MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &K));
        return petsc::OwnedMat{K};
    }

    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r)
    {
        set_trial(u);
        set(r, k_ * trial_.u + c_ * trial_.u * trial_.u * trial_.u - trial_.lambda * f_);
    }
    void assemble_K_T(petsc::Unknowns u, Mat K)
    {
        set_trial(u);
        FALL_N_PETSC_CHECK(
            MatSetValue(K, 0, 0, k_ + 3.0 * c_ * trial_.u * trial_.u, INSERT_VALUES));
        FALL_N_PETSC_CHECK(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));
    }

    void set_trial(petsc::Unknowns u) { trial_.u = entry(u, 0); }
    void commit(petsc::Unknowns u)
    {
        set_trial(u);
        accepted_ = trial_;
    }
    void revert() { trial_ = accepted_; }
    void unknowns(petsc::Unknowns u) const { set(u, accepted_.u); }

    [[nodiscard]] checkpoint_type checkpoint() const { return accepted_; }
    void restore(const checkpoint_type& kept) { accepted_ = trial_ = kept; }

    void set_load_factor(double lambda) { trial_.lambda = lambda; }
    [[nodiscard]] double load_factor() const { return accepted_.lambda; }
    [[nodiscard]] double trial_load_factor() const { return trial_.lambda; }
    void reference_force(petsc::Unknowns f) const { set(f, f_); }

    /// Accepted unknown [L].
    [[nodiscard]] double u() const { return accepted_.u; }
};
static_assert(fall_n::solve::TangentAssembling<HardeningSpring>);
static_assert(fall_n::solve::StateCheckpointing<HardeningSpring>);
static_assert(fall_n::solve::LoadScalable<HardeningSpring>);

bool check_problem()
{
    const double k = 100.0;  // [F/L]
    const double c = 2500.0; // [F/L³]
    const double u = 0.2;    // unknown under the whole load [L]

    HardeningSpring spring{k, c, k * u + c * u * u * u};
    fall_n::NonlinearAnalysis analysis{spring};
    analysis.set_log(fall_n::solve::Trace::off);
    const bool solved = analysis.solve_incremental({.count = 4});
    return matches("u without a domain", spring.u(), u) && solved;
}

/// A linear spring from the ground to one entry of the local vector of a model, as a term.
struct GroundSpring {
    PetscInt dof; ///< entry of the local vector [-]
    double k;     ///< stiffness [F/L]

    void add_K(Mat K) const
    {
        FALL_N_PETSC_CHECK(MatSetValuesLocal(K, 1, &dof, 1, &dof, &k, ADD_VALUES));
    }
    void add_internal_force(petsc::DofField u, petsc::DofField f) const
    {
        FALL_N_PETSC_CHECK(VecSetValue(f, dof, k * entry(u, dof), ADD_VALUES));
    }
    void add_K_T(petsc::DofField /*u*/, Mat K) const { add_K(K); }
    void commit(petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(fall_n::elem::ResidualTerm<GroundSpring>);

bool check_models()
{
    using Bar = fall_n::elem::Truss<3>;
    const double E = 200000.0; // [F/L²]
    const double area = 2.0;   // [L²]
    const double length = 4.0; // [L]
    const double pull = 50.0;  // [F]
    const double k = 25000.0;  // stiffness of the spring [F/L]

    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, length, 0.0, 0.0);
    std::array<PetscInt, 2> nodes{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, nodes.data());
    domain.build();

    // Clamped at one end, pulled along its axis at the other.
    const auto make_bar = [&] {
        std::vector<Bar> bars;
        bars.emplace_back(&domain.cell(0),
                          fall_n::Material<fall_n::mat::Uniaxial>{fall_n::mat::LinearElastic1D{E}},
                          area);
        return bars;
    };
    const auto load = [&](auto& model) {
        model.fix(0);
        model.prescribe(1, 1);
        model.prescribe(1, 2);
        model.setup();
        model.add_load(1, pull, 0.0, 0.0);
    };
    fall_n::Model bare{domain, make_bar()};
    fall_n::Model held{domain, make_bar()};
    load(bare);
    load(held);
    const PetscInt tip = held.node(1).dof(0);
    held.add_term(GroundSpring{.dof = tip, .k = k});

    const bool solved =
        fall_n::LinearAnalysis{bare}.solve() && fall_n::LinearAnalysis{held}.solve();
    const double axial = E * area / length;
    const bool alone =
        matches("u of the bar", entry(bare.displacement(), bare.node(1).dof(0)), pull / axial);
    return matches("u of the bar and the spring", entry(held.displacement(), tip),
                   pull / (axial + k)) &&
           alone && solved;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const petsc::Session session{argc, argv};
        std::printf("fall_n %s (package %s)\n", fall_n::version().data(), FALL_N_FOUND_VERSION);
        const std::array checks{fall_n::version() == FALL_N_FOUND_VERSION, check_material(),
                                check_problem(), check_models()};
        std::size_t failed = 0;
        for (const bool passed : checks) {
            failed += passed ? 0U : 1U;
        }
        std::printf("%s\n", failed == 0 ? "PASSED" : "FAILED");
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
