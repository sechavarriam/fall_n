#pragma once

/// \file
/// PETSc kernel of the bordered Newton iteration for mixed load and displacement control:
/// bordered::State, System, Merit, NewtonOptions, NewtonReport and newton. The bordered matrix is
/// an explicit AIJ Mat solved with a KSP. Sources: [Keller1977_NumericalBifurcationEigenvalue],
/// [Govaerts2000_NumericalBifurcations, Ch. 3] (bordered system), [Armijo1966_Minimization] (line
/// search), [Levenberg1944_LeastSquares] and [Marquardt1963_Algorithm] (diagonal shift).

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mpi.h>
#include <petscksp.h>

#include <fall_n/solve/bordered/detail/dense.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/util/DomainError.hh>

namespace fall_n::solve::bordered {

/// Point (u, λ) at which the evaluator linearizes; a view that does not own u.
struct State {
    Vec u{nullptr};      ///< borrowed vector of the free unknowns, [L] and [rad]
    double lambda{0.0};  ///< continuation unknown λ; for the analysis adapter the control
                         ///< parameter p of the control law [-]
};

/// Residual, constraint and their derivatives at a state, the blocks of the bordered system.
///
/// From them newton assembles the (n + 1) × (n + 1) system
///
///     [ K_T        ∂r/∂λ ] [ Δu ]     [ r ]
///     [ (∂c/∂u)ᵀ   ∂c/∂λ ] [ Δλ ] = − [ c ]
///
/// with the column ∂r/∂λ as given, so for load control (r = f_int − λ f) it is −f. Every member
/// is owned. newton shifts K_T in place when its diagonal shift is on.
struct System {
    petsc::OwnedVec residual{};    ///< residual r(u, λ) = f_int − f_ext over the free unknowns [F]
    petsc::OwnedMat K_T{};         ///< tangent stiffness ∂r/∂u, n × n [F/L]
    petsc::OwnedVec dr_dlambda{};  ///< column ∂r/∂λ [F]
    petsc::OwnedVec dc_du{};       ///< row ∂c/∂u of the constraint
    double constraint{0.0};        ///< scalar constraint c(u, λ) of the control, zero on the path
    double dc_dlambda{0.0};        ///< corner entry ∂c/∂λ
};

/// Merit function that the line search of newton must decrease.
enum class Merit {
    full,     ///< m = ‖r‖₂² + c²
    residual  ///< m = ‖r‖₂², which leaves the constraint out
};

/// Iteration limits, tolerances, line search, linear solver and diagonal shift of newton.
///
/// newton clamps the values into the ranges stated on the members before it uses them.
struct NewtonOptions {
    int max_iter{30};                 ///< loop passes allowed, at least 1; a pass that only
                                      ///< raises the diagonal shift counts as one
    double atol{1.0e-10};             ///< absolute tolerance on ‖r‖₂ [F]
    double constraint_atol{1.0e-10};  ///< absolute tolerance on |c|
    double step_atol{1.0e-12};        ///< tolerance on ‖(Δu, Δλ)‖₂ of the step test

    bool line_search_enabled{true};   ///< false takes every full step, α = 1
    int max_line_search_cutbacks{10}; ///< cuts of α after the full step, at least 0
    double cut_factor{0.5};           ///< multiplier β of α per cut, clamped to [0.05, 0.95] [-]
    double min_alpha{1.0e-4};         ///< smallest α tried, clamped to [1e-12, 1] [-]
    /// Number k of fractions α = i/(k + 1), i = k, …, 1, tried after the cuts fail; at least 0.
    int extra_trials{0};
    double armijo{1.0e-4};            ///< sufficient-decrease constant c₁, clamped to [0, 0.5] [-]
    Merit merit{
        Merit::full};                 ///< merit function of the line search
    /// When every trial fails, accept the trial of least merit if it is at most
    /// (1 + best_growth) times the merit at α = 0, an increase when best_growth > 0.
    bool accept_best_line_search_trial{false};
    double best_growth{0.0};          ///< allowed relative growth of that trial, at least 0 [-]

    std::string ksp_type{KSPPREONLY}; ///< KSP type of the bordered solve
    std::string pc_type{PCLU};        ///< preconditioner type; with preonly, LU is a direct solve
    double ksp_rtol{1.0e-12};         ///< relative tolerance of an iterative KSP [-]
    double ksp_atol{1.0e-14};         ///< absolute tolerance of an iterative KSP
    int ksp_max_iterations{1000};     ///< iteration cap of an iterative KSP, at least 1
    /// Keep the preconditioner of the first solve of a call for every later solve. With the
    /// preonly and LU pair, later steps then use the first factorization (a chord iteration),
    /// not the bordered matrix of their own iterate.
    bool reuse_preconditioner{false};

    /// Initial diagonal shift μ as a fraction of ‖diag K_T‖₂ [-]; 0 turns the shift off.
    ///
    /// With the shift on, each iteration solves the bordered system with K_T + μ I in place of
    /// K_T [Levenberg1944_LeastSquares], [Marquardt1963_Algorithm]; the border is not shifted.
    /// μ starts at start·‖diag K_T‖₂ and never exceeds cap·‖diag K_T‖₂, with the diagonal of the
    /// current iterate. It is multiplied by grow when the linear solve fails, when the line
    /// search fails, and after a step with α < 0.999, and by drop after a full step. A failed
    /// solve or search repeats the iteration at the same state with the larger μ while μ is below
    /// its cap and fewer than max_raises raises have followed the last applied step.
    double start{0.0};
    double cap{1.0e-1};  ///< cap on μ as a fraction of ‖diag K_T‖₂ [-]
    double grow{4.0};    ///< multiplier of μ after a failure or a damped step [-]
    double drop{0.25};   ///< multiplier of μ after a full step [-]
    int    max_raises{12};  ///< consecutive raises of μ allowed without an applied step
};

/// Result of newton: status, final state, last norms, solver counters and iteration history.
struct NewtonReport {
    NewtonStatus status{
        NewtonStatus::invalid_input};  ///< outcome of the solve
    petsc::OwnedVec u{};               ///< owned copy of the final unknowns
    double lambda{0.0};                ///< final continuation unknown λ [-]
    /// Index of the pass that stopped the loop, or the passes up to the last applied update when
    /// the budget ran out.
    int num_iter{0};
    int last_ksp_iterations{0};        ///< KSP iterations of the last linear solve
    int total_ksp_iterations{0};       ///< KSP iterations of all linear solves of the call
    KSPConvergedReason last_reason{KSP_CONVERGED_ITERATING};  ///< reason of the last solve
    double residual_norm{0.0};         ///< last computed ‖r‖₂ [F]
    double constraint{0.0};            ///< last computed |c|
    double correction{0.0};            ///< ‖(Δu, Δλ)‖₂ of the last solved step
    int num_evals{0};                  ///< evaluator calls, line-search trials included
    /// PETSc objects allocated for the bordered solve: 4 (matrix, right-hand side, step and
    /// trial vector), allocated once per call; the work vector of the shift is not counted.
    int augmented_system_allocations{0};
    std::vector<Iteration> history{};  ///< one entry per applied update

    /// True when status is NewtonStatus::converged.
    [[nodiscard]] bool is_converged() const noexcept
    {
        return status == NewtonStatus::converged;
    }
};

namespace detail {

/// MPI communicator of a PETSc object.
[[nodiscard]] inline MPI_Comm petsc_object_comm(PetscObject obj)
{
    MPI_Comm comm = PETSC_COMM_SELF;
    FALL_N_PETSC_CHECK(PetscObjectGetComm(obj, &comm));
    return comm;
}

/// Global length of a vector.
[[nodiscard]] inline PetscInt global_size(Vec v)
{
    PetscInt n = 0;
    FALL_N_PETSC_CHECK(VecGetSize(v, &n));
    return n;
}

/// Euclidean norm ‖v‖₂ of a vector.
[[nodiscard]] inline double norm2(Vec v)
{
    PetscReal n = 0.0;
    FALL_N_PETSC_CHECK(VecNorm(v, NORM_2, &n));
    return static_cast<double>(n);
}

/// Tells whether an evaluation has every block, the sizes of an n-unknown problem and finite
/// scalars.
///
/// The entries of the vectors and of K_T are not checked for finiteness.
///
/// \param e  evaluation to check
/// \param n  number of unknowns
/// \return true when n > 0, every member is allocated, every vector has length n, K_T is n × n,
///         and c and ∂c/∂λ are finite
[[nodiscard]] inline bool is_valid(
    const System& e,
    PetscInt n)
{
    if (n <= 0 || !e.residual || !e.K_T || !e.dr_dlambda ||
        !e.dc_du || !std::isfinite(e.constraint) ||
        !std::isfinite(e.dc_dlambda))
    {
        return false;
    }

    PetscInt r_n = 0;
    PetscInt load_n = 0;
    PetscInt grad_n = 0;
    PetscInt k_m = 0;
    PetscInt k_n = 0;
    FALL_N_PETSC_CHECK(VecGetSize(e.residual.get(), &r_n));
    FALL_N_PETSC_CHECK(VecGetSize(e.dr_dlambda.get(), &load_n));
    FALL_N_PETSC_CHECK(VecGetSize(e.dc_du.get(), &grad_n));
    FALL_N_PETSC_CHECK(MatGetSize(e.K_T.get(), &k_m, &k_n));
    return r_n == n && load_n == n && grad_n == n && k_m == n && k_n == n;
}

/// Merit of an evaluation: ‖r‖₂² + c² for Merit::full and ‖r‖₂² for Merit::residual.
///
/// The two terms of the full merit carry the units of r² and of c², so the scaling the caller
/// gives c sets their relative weight.
[[nodiscard]] inline double merit(
    const System& e,
    Merit kind)
{
    const double r = norm2(e.residual.get());
    const double residual_merit = r * r;
    if (kind == Merit::residual) {
        return residual_merit;
    }
    return residual_merit + e.constraint * e.constraint;
}

/// Evaluates a state, or returns no evaluation when the state lies outside a material's domain.
///
/// \return the evaluation, or std::nullopt when the evaluator throws fall_n::util::DomainError
/// \throws any other exception of the evaluator
template <typename EvaluatorT>
[[nodiscard]] std::optional<System>
try_evaluate(EvaluatorT& evaluator, const State& state)
{
    try {
        return evaluator(state);
    } catch (const util::DomainError&) {
        return std::nullopt;
    }
}

/// New vector with the layout of prototype; its values are not set.
[[nodiscard]] inline petsc::OwnedVec duplicate(Vec prototype)
{
    petsc::OwnedVec out;
    FALL_N_PETSC_CHECK(VecDuplicate(prototype, out.ptr()));
    return out;
}

/// New vector with the layout and the values of source.
[[nodiscard]] inline petsc::OwnedVec clone(Vec source)
{
    auto out = duplicate(source);
    FALL_N_PETSC_CHECK(VecCopy(source, out.get()));
    return out;
}

/// Zero vector of length n + 1 for the bordered right-hand side or step, laid out by PETSc.
[[nodiscard]] inline petsc::OwnedVec create_augmented_vec(
    MPI_Comm comm,
    PetscInt n)
{
    petsc::OwnedVec out;
    FALL_N_PETSC_CHECK(VecCreate(comm, out.ptr()));
    FALL_N_PETSC_CHECK(VecSetSizes(out.get(), PETSC_DECIDE, n + 1));
    FALL_N_PETSC_CHECK(VecSetFromOptions(out.get()));
    FALL_N_PETSC_CHECK(VecSet(out.get(), 0.0));
    return out;
}

/// (n + 1) × (n + 1) AIJ matrix for the bordered system, without preallocation.
///
/// New nonzeros are allowed, and MatZeroEntries keeps the pattern, so one matrix serves every
/// iteration of a call.
[[nodiscard]] inline petsc::OwnedMat create_augmented_mat(
    MPI_Comm comm,
    PetscInt n)
{
    petsc::OwnedMat out;
    FALL_N_PETSC_CHECK(MatCreate(comm, out.ptr()));
    FALL_N_PETSC_CHECK(
        MatSetSizes(out.get(), PETSC_DECIDE, PETSC_DECIDE, n + 1, n + 1));
    FALL_N_PETSC_CHECK(MatSetType(out.get(), MATAIJ));
    FALL_N_PETSC_CHECK(MatSetFromOptions(out.get()));
    FALL_N_PETSC_CHECK(MatSetUp(out.get()));
    FALL_N_PETSC_CHECK(
        MatSetOption(out.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    FALL_N_PETSC_CHECK(
        MatSetOption(out.get(), MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));
    return out;
}

/// Inserts value at global index n of v from rank 0; the caller assembles v afterwards.
inline void set_last(Vec v, PetscInt n, PetscScalar value)
{
    MPI_Comm comm = petsc_object_comm(reinterpret_cast<PetscObject>(v));
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        FALL_N_PETSC_CHECK(VecSetValue(v, n, value, INSERT_VALUES));
    }
}

/// Writes the bordered right-hand side −[r; c] into rhs and assembles it.
inline void assemble_rhs(
    const System& e,
    Vec rhs)
{
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(e.residual.get(), &r0, &r1));
    const PetscScalar* residual = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(e.residual.get(), &residual));
    for (PetscInt r = r0; r < r1; ++r) {
        const PetscScalar value = -residual[r - r0];
        FALL_N_PETSC_CHECK(VecSetValue(rhs, r, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(e.residual.get(), &residual));
    set_last(rhs, global_size(e.residual.get()), -e.constraint);
    FALL_N_PETSC_CHECK(VecAssemblyBegin(rhs));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(rhs));
}

/// Writes the bordered matrix [K_T ∂r/∂λ; (∂c/∂u)ᵀ ∂c/∂λ] into augmented and assembles it.
///
/// The rows of K_T fill rows and columns 0, …, n − 1, the column ∂r/∂λ fills column n, the row
/// ∂c/∂u fills row n and ∂c/∂λ the corner (n, n).
///
/// \pre augmented is (n + 1) × (n + 1) with its entries zeroed (not checked)
inline void assemble_matrix(
    const System& e,
    Mat augmented)
{
    const PetscInt n = global_size(e.residual.get());

    PetscInt k0 = 0;
    PetscInt k1 = 0;
    FALL_N_PETSC_CHECK(MatGetOwnershipRange(e.K_T.get(), &k0, &k1));
    for (PetscInt r = k0; r < k1; ++r) {
        PetscInt ncols = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* values = nullptr;
        FALL_N_PETSC_CHECK(MatGetRow(
            e.K_T.get(), r, &ncols, &cols, &values));
        if (ncols > 0) {
            FALL_N_PETSC_CHECK(MatSetValues(
                augmented, 1, &r, ncols, cols, values, INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(MatRestoreRow(
            e.K_T.get(), r, &ncols, &cols, &values));
    }

    PetscInt v0 = 0;
    PetscInt v1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(e.dr_dlambda.get(), &v0, &v1));
    const PetscScalar* load = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(e.dr_dlambda.get(), &load));
    for (PetscInt r = v0; r < v1; ++r) {
        const PetscScalar value = load[r - v0];
        FALL_N_PETSC_CHECK(
            MatSetValue(augmented, r, n, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(e.dr_dlambda.get(), &load));

    PetscInt g0 = 0;
    PetscInt g1 = 0;
    FALL_N_PETSC_CHECK(
        VecGetOwnershipRange(e.dc_du.get(), &g0, &g1));
    const PetscScalar* gradient = nullptr;
    FALL_N_PETSC_CHECK(
        VecGetArrayRead(e.dc_du.get(), &gradient));
    for (PetscInt c = g0; c < g1; ++c) {
        const PetscScalar value = gradient[c - g0];
        FALL_N_PETSC_CHECK(
            MatSetValue(augmented, n, c, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(
        VecRestoreArrayRead(e.dc_du.get(), &gradient));

    MPI_Comm comm = petsc_object_comm(reinterpret_cast<PetscObject>(augmented));
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        FALL_N_PETSC_CHECK(MatSetValue(
            augmented,
            n,
            n,
            static_cast<PetscScalar>(e.dc_dlambda),
            INSERT_VALUES));
    }

    FALL_N_PETSC_CHECK(MatAssemblyBegin(augmented, MAT_FINAL_ASSEMBLY));
    FALL_N_PETSC_CHECK(MatAssemblyEnd(augmented, MAT_FINAL_ASSEMBLY));
}

/// Adds α Δu to the unknowns, Δu being the first n entries of the bordered step (Δu, Δλ).
///
/// \param unknowns        vector u of length n, updated in place
/// \param augmented_step  bordered step of length n + 1, read only
/// \param alpha           step fraction α [-]
/// \pre the entries that unknowns owns on this rank are also local to augmented_step, which holds
///      on one rank (not checked); VecGetValues reads local entries only
inline void add_step(
    Vec unknowns,
    Vec augmented_step,
    double alpha)
{
    PetscInt u0 = 0;
    PetscInt u1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(unknowns, &u0, &u1));
    if (u1 > u0) {
        std::vector<PetscInt> rows(static_cast<std::size_t>(u1 - u0));
        std::vector<PetscScalar> values(rows.size(), 0.0);
        for (PetscInt i = u0; i < u1; ++i) {
            rows[static_cast<std::size_t>(i - u0)] = i;
        }
        FALL_N_PETSC_CHECK(VecGetValues(
            augmented_step,
            static_cast<PetscInt>(rows.size()),
            rows.data(),
            values.data()));
        for (auto& value : values) {
            value *= static_cast<PetscScalar>(alpha);
        }
        FALL_N_PETSC_CHECK(VecSetValues(
            unknowns,
            static_cast<PetscInt>(rows.size()),
            rows.data(),
            values.data(),
            ADD_VALUES));
        FALL_N_PETSC_CHECK(VecAssemblyBegin(unknowns));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(unknowns));
    }
}

/// New vector u + α Δu, with Δu the first n entries of the bordered step; current is unchanged.
[[nodiscard]] inline petsc::OwnedVec make_trial_unknowns(
    Vec current,
    Vec augmented_step,
    double alpha)
{
    auto trial = clone(current);
    add_step(
        trial.get(),
        augmented_step,
        alpha);
    return trial;
}

/// Writes u + α Δu into the preallocated vector trial, with the layout of current.
inline void make_trial(
    Vec current,
    Vec augmented_step,
    double alpha,
    Vec trial)
{
    FALL_N_PETSC_CHECK(VecCopy(current, trial));
    add_step(trial, augmented_step, alpha);
}

/// Load step Δλ, the entry n of the bordered step, read on its owner and summed over the ranks.
[[nodiscard]] inline double read_dlambda(
    Vec augmented_step,
    PetscInt n)
{
    MPI_Comm comm =
        petsc_object_comm(reinterpret_cast<PetscObject>(augmented_step));
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(augmented_step, &r0, &r1));
    double dlambda = 0.0;
    if (n >= r0 && n < r1) {
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(VecGetValues(augmented_step, 1, &n, &value));
        dlambda = static_cast<double>(value);
    }
    MPI_Allreduce(MPI_IN_PLACE, &dlambda, 1, MPI_DOUBLE, MPI_SUM, comm);
    return dlambda;
}

/// Euclidean norm ‖(Δu, Δλ)‖₂ of the whole bordered step, mixing [L] and [-].
///
/// \param augmented_step  bordered step of length n + 1
/// \param n               unused
[[nodiscard]] inline double step_norm(
    Vec augmented_step,
    PetscInt n)
{
    (void)n;
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(augmented_step, &r0, &r1));
    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(augmented_step, &values));
    double local = 0.0;
    for (PetscInt i = r0; i < r1; ++i) {
        const auto value = static_cast<double>(values[i - r0]);
        local += value * value;
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(augmented_step, &values));
    MPI_Comm comm =
        petsc_object_comm(reinterpret_cast<PetscObject>(augmented_step));
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
    return std::sqrt(std::max(global, 0.0));
}

/// Sets the operator, the KSP and PC types, the tolerances and the reuse flag of the bordered
/// solve, then reads the PETSc options database.
///
/// KSPSetFromOptions runs last and the KSP has no options prefix, so -ksp_* and -pc_* options of
/// the database override these settings.
inline void configure_linear_solver(
    KSP ksp,
    Mat augmented,
    const NewtonOptions& settings)
{
    FALL_N_PETSC_CHECK(KSPSetOperators(ksp, augmented, augmented));
    FALL_N_PETSC_CHECK(KSPSetType(ksp, settings.ksp_type.c_str()));
    FALL_N_PETSC_CHECK(KSPSetTolerances(
        ksp,
        settings.ksp_rtol,
        settings.ksp_atol,
        PETSC_DEFAULT,
        settings.ksp_max_iterations));
    PC pc = nullptr;
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    FALL_N_PETSC_CHECK(PCSetType(pc, settings.pc_type.c_str()));
    if (settings.reuse_preconditioner) {
        FALL_N_PETSC_CHECK(KSPSetReusePreconditioner(ksp, PETSC_TRUE));
    }
    FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp));
}

} // namespace detail

/// Solves r(u, λ) = 0 and c(u, λ) = 0 by Newton iteration on the bordered system with PETSc.
///
/// Each iteration evaluates the state, assembles the AIJ matrix and right-hand side of
///
///     [ K_T        ∂r/∂λ ] [ Δu ]     [ r ]
///     [ (∂c/∂u)ᵀ   ∂c/∂λ ] [ Δλ ] = − [ c ]
///
/// and solves it with one KSP [Keller1977_NumericalBifurcationEigenvalue],
/// [Govaerts2000_NumericalBifurcations, Ch. 3]. The right-hand side is −[r; c] and the column is
/// ∂r/∂λ as the evaluator gives it, so for load control (r = f_int − λ f) it is −f. When K_T is
/// regular the solution equals the block elimination
///
///     K_T δu_r = −r,   K_T δu_λ = −∂r/∂λ,
///     Δλ = −(c + (∂c/∂u)ᵀ δu_r) / (∂c/∂λ + (∂c/∂u)ᵀ δu_λ),   Δu = δu_r + Δλ δu_λ,
///
/// but the kernel solves the whole (n + 1) × (n + 1) matrix, which stays regular at a limit point
/// where K_T is singular and the bordered matrix is not, and lets the KSP choose the method.
///
/// Line search. With m the merit of NewtonOptions::merit, the search tries α = 1, β, β², …
/// (β = cut_factor, at most max_line_search_cutbacks cuts, none below min_alpha), then the
/// extra_trials fractions, and accepts the first α with
///
///     m(u + α Δu, λ + α Δλ) ≤ (1 − 2 c₁ α) m(u, λ),   c₁ = armijo,
///
/// the Armijo condition [Armijo1966_Minimization] with the slope −2 m: the top block gives
/// K_T Δu + (∂r/∂λ) Δλ = −r and the border row gives (∂c/∂u)ᵀ Δu + (∂c/∂λ) Δλ = −c, so both
/// merits have dm/dα = −2 m at α = 0. With c₁ = 0 the test accepts any non-increase of m. A trial
/// outside a material's domain or with an invalid evaluation counts as rejected. When every trial
/// fails, accept_best_line_search_trial may still accept the best one (see NewtonOptions).
///
/// Known limitations. The slope −2 m holds for the exact Jacobian of (r, c). With the diagonal
/// shift on it is the slope of the linear model of the shifted system, and with an inexact
/// tangent or a finite-difference column it is approximate, so the test then compares with a
/// slope that m need not have. The evaluator may change the state of the object it wraps, and
/// its last call is not always at the returned state (after a step test without line search,
/// after the best-trial fallback, after search_failed); a caller that needs that object at the
/// returned state evaluates it there once more.
///
/// Stopping. Converged when ‖r‖₂ ≤ atol and |c| ≤ constraint_atol at the start of an iteration,
/// or after an update when ‖(Δu, Δλ)‖₂ ≤ step_atol, ‖r‖₂ ≤ 10 atol and |c| ≤ 10 constraint_atol,
/// with r and c of the iterate before that update. After max_iter passes it evaluates once more
/// and reports converged or max_iter. It reports invalid_input when u is null or empty or the
/// evaluation of an accepted iterate fails, singular when the KSP returns a negative reason and
/// the shift cannot rise, and search_failed when the search and the shift are exhausted.
///
/// \tparam EvaluatorT callable as System(const State&) (no concept constrains it); it may throw
///                    fall_n::util::DomainError for a state outside a material's domain, and
///                    other exceptions propagate
/// \param initial_state  starting point (u₀, λ₀); u₀ is borrowed, copied and never modified
/// \param evaluator      returns r, K_T, ∂r/∂λ, c, ∂c/∂u and ∂c/∂λ at a state
/// \param settings       limits, tolerances, solver and shift, clamped as stated on their members
/// \return the report with an owned copy of the final unknowns
/// \throws fall_n::petsc::Error when a PETSc call fails
template <typename EvaluatorT>
[[nodiscard]] NewtonReport
newton(
    State initial_state,
    EvaluatorT&& evaluator,
    NewtonOptions settings = {})
{
    NewtonReport result{};
    if (!initial_state.u) {
        return result;
    }

    settings.max_iter = std::max(settings.max_iter, 1);
    settings.max_line_search_cutbacks =
        std::max(settings.max_line_search_cutbacks, 0);
    settings.cut_factor =
        std::clamp(settings.cut_factor, 0.05, 0.95);
    settings.min_alpha =
        std::clamp(settings.min_alpha, 1.0e-12, 1.0);
    settings.extra_trials =
        std::max(settings.extra_trials, 0);
    settings.armijo = std::clamp(settings.armijo, 0.0, 0.5);
    settings.best_growth = std::max(
        0.0,
        settings.best_growth);
    settings.ksp_max_iterations = std::max(settings.ksp_max_iterations, 1);

    result.u = detail::clone(initial_state.u);
    result.lambda = initial_state.lambda;
    const PetscInt n = detail::global_size(result.u.get());
    if (n <= 0) {
        result.status = NewtonStatus::invalid_input;
        return result;
    }
    MPI_Comm solve_comm = detail::petsc_object_comm(
        reinterpret_cast<PetscObject>(result.u.get()));
    petsc::OwnedKSP ksp;
    FALL_N_PETSC_CHECK(KSPCreate(solve_comm, ksp.ptr()));
    auto augmented = detail::create_augmented_mat(solve_comm, n);
    auto rhs = detail::create_augmented_vec(solve_comm, n);
    auto step = detail::create_augmented_vec(solve_comm, n);
    auto trial_unknowns = detail::duplicate(result.u.get());
    auto diag_vec = detail::duplicate(result.u.get());
    result.augmented_system_allocations = 4;

    // Diagonal shift state: mu is the shift applied to the K_T block, raised after a failure
    // and lowered after a full step; escalations counts the raises since the last applied step
    // and bounds the retries at one state.
    const bool reg_on = settings.start > 0.0;
    double mu = 0.0;
    int escalations = 0;

    for (int iter = 0; iter < settings.max_iter; ++iter) {
        // An iterate outside a material's domain has no evaluation: the solve stops with
        // invalid_input, a failed step for the caller.
        auto evaluated = detail::try_evaluate(
            evaluator,
            State{
                .u = result.u.get(),
                .lambda = result.lambda});
        ++result.num_evals;
        if (!evaluated ||
            !detail::is_valid(*evaluated, n))
        {
            result.status =
                NewtonStatus::invalid_input;
            return result;
        }
        auto& eval = *evaluated;

        const double residual_norm =
            detail::norm2(eval.residual.get());
        const double constraint_abs = std::abs(eval.constraint);
        if (residual_norm <= settings.atol &&
            constraint_abs <= settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            result.num_iter = iter;
            result.residual_norm = residual_norm;
            result.constraint = constraint_abs;
            result.correction = 0.0;
            return result;
        }

        // Shift the K_T block by mu, capped at cap ||diag K_T||, before the bordered matrix is
        // built; mu carries over from the previous iteration.
        double mu_max = 0.0;
        if (reg_on) {
            FALL_N_PETSC_CHECK(MatGetDiagonal(eval.K_T.get(), diag_vec.get()));
            const double diagn = detail::norm2(diag_vec.get());
            mu_max = settings.cap *
                     std::max(diagn, 1.0e-30);
            if (mu <= 0.0) {
                mu = settings.start * std::max(diagn, 1.0e-30);
            }
            mu = std::min(mu, mu_max);
            if (mu > 0.0) {
                FALL_N_PETSC_CHECK(MatShift(eval.K_T.get(),
                                            static_cast<PetscScalar>(mu)));
            }
        }

        FALL_N_PETSC_CHECK(MatZeroEntries(augmented.get()));
        FALL_N_PETSC_CHECK(VecSet(rhs.get(), 0.0));
        FALL_N_PETSC_CHECK(VecSet(step.get(), 0.0));
        detail::assemble_matrix(eval, augmented.get());
        detail::assemble_rhs(eval, rhs.get());

        detail::configure_linear_solver(ksp.get(), augmented.get(), settings);
        FALL_N_PETSC_CHECK(KSPSolve(ksp.get(), rhs.get(), step.get()));
        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        PetscInt ksp_iterations = 0;
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp.get(), &ksp_reason));
        FALL_N_PETSC_CHECK(KSPGetIterationNumber(ksp.get(), &ksp_iterations));
        result.last_reason = ksp_reason;
        result.last_ksp_iterations = static_cast<int>(ksp_iterations);
        result.total_ksp_iterations += static_cast<int>(ksp_iterations);
        if (ksp_reason < 0) {
            // The bordered solve failed: with the shift on and room below its cap, raise mu
            // and repeat the iteration at the same state.
            if (reg_on && mu < mu_max &&
                escalations < settings.max_raises) {
                mu = std::min(mu * settings.grow, mu_max);
                ++escalations;
                continue;
            }
            result.status =
                NewtonStatus::singular;
            result.num_iter = iter;
            result.residual_norm = residual_norm;
            result.constraint = constraint_abs;
            return result;
        }

        const double dlambda =
            detail::read_dlambda(step.get(), n);
        const double correction_norm =
            detail::step_norm(step.get(), n);

        double alpha = 1.0;
        if (settings.line_search_enabled) {
            // Armijo test on the selected merit. The top block gives K_T du + dr/dlambda dlambda
            // = -r and the border row dc/du^T du + dc/dlambda dlambda = -c, so for ||r||^2 and
            // for ||r||^2 + c^2 the slope along the step is -2 m(0). A trial length a is
            // accepted when m(a) <= (1 - 2 armijo a) m(0). Under the diagonal shift, -2 m(0) is
            // the slope of the linear model of the shifted system.
            const double old_merit = detail::merit(
                eval,
                settings.merit);
            bool accepted = false;
            bool best_valid = false;
            double best_alpha = alpha;
            double best_merit = std::numeric_limits<double>::infinity();
            const auto try_alpha = [&](double trial_alpha) {
                if (!std::isfinite(trial_alpha) ||
                    trial_alpha < settings.min_alpha ||
                    trial_alpha > 1.0)
                {
                    return false;
                }
                detail::make_trial(
                    result.u.get(),
                    step.get(),
                    trial_alpha,
                    trial_unknowns.get());
                // A trial point outside a material's domain is rejected like one that does
                // not decrease the merit: the step is cut.
                const auto trial_eval = detail::try_evaluate(
                    evaluator,
                    State{
                        .u = trial_unknowns.get(),
                        .lambda =
                            result.lambda + trial_alpha * dlambda});
                ++result.num_evals;
                if (!trial_eval ||
                    !detail::is_valid(
                        *trial_eval, n))
                {
                    return false;
                }

                const double trial_merit = detail::merit(
                    *trial_eval,
                    settings.merit);
                if (std::isfinite(trial_merit) &&
                    (!best_valid || trial_merit < best_merit))
                {
                    best_valid = true;
                    best_alpha = trial_alpha;
                    best_merit = trial_merit;
                }
                const double target =
                    (1.0 - 2.0 * settings.armijo * trial_alpha) *
                    old_merit;
                if (trial_merit <= target) {
                    alpha = trial_alpha;
                    return true;
                }
                return false;
            };
            for (int cutback = 0;
                 cutback <= settings.max_line_search_cutbacks;
                 ++cutback)
            {
                if (try_alpha(alpha)) {
                    accepted = true;
                    break;
                }
                alpha *= settings.cut_factor;
                if (alpha < settings.min_alpha) {
                    break;
                }
            }
            if (!accepted && settings.extra_trials > 0) {
                const int samples = settings.extra_trials;
                for (int i = samples; i >= 1; --i) {
                    const double trial_alpha =
                        static_cast<double>(i) /
                        static_cast<double>(samples + 1);
                    if (try_alpha(trial_alpha)) {
                        accepted = true;
                        break;
                    }
                }
            }
            if (!accepted && settings.accept_best_line_search_trial &&
                best_valid)
            {
                const double allowed =
                    (1.0 + settings.best_growth) *
                    old_merit;
                if (best_merit <= allowed) {
                    alpha = best_alpha;
                    accepted = true;
                }
            }
            if (!accepted) {
                // No trial passed: with the shift on and room below its cap, raise mu and
                // repeat the iteration at the same state without a step.
                if (reg_on && mu < mu_max &&
                    escalations < settings.max_raises) {
                    mu = std::min(mu * settings.grow, mu_max);
                    ++escalations;
                    continue;
                }
                result.status =
                    NewtonStatus::search_failed;
                result.num_iter = iter;
                result.residual_norm = residual_norm;
                result.constraint = constraint_abs;
                result.correction = correction_norm;
                return result;
            }
        }

        detail::add_step(
            result.u.get(),
            step.get(),
            alpha);
        result.lambda += alpha * dlambda;
        // After an applied step: lower mu after a full step, raise it after a damped one, and
        // reset the count of raises.
        if (reg_on) {
            if (alpha >= 0.999) {
                mu = std::max(0.0, mu * settings.drop);
            } else {
                mu = std::min(mu * settings.grow, mu_max);
            }
            escalations = 0;
        }
        result.history.push_back(
            Iteration{
                .iter = iter + 1,
                .residual_norm = residual_norm,
                .constraint = constraint_abs,
                .correction = correction_norm,
                .dlambda = std::abs(dlambda),
                .alpha = alpha});
        result.num_iter = iter + 1;
        result.residual_norm = residual_norm;
        result.constraint = constraint_abs;
        result.correction = correction_norm;

        // Step test: a vanishing step near the tolerances ends the loop.
        if (correction_norm <= settings.step_atol &&
            residual_norm <= 10.0 * settings.atol &&
            constraint_abs <= 10.0 * settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            return result;
        }
    }

    const auto final_eval = detail::try_evaluate(
        evaluator,
        State{
            .u = result.u.get(),
            .lambda = result.lambda});
    ++result.num_evals;
    if (final_eval &&
        detail::is_valid(*final_eval, n))
    {
        result.residual_norm = detail::norm2(final_eval->residual.get());
        result.constraint = std::abs(final_eval->constraint);
        if (result.residual_norm <= settings.atol &&
            result.constraint <= settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            return result;
        }
    }
    result.status = NewtonStatus::max_iter;
    return result;
}

}  // namespace fall_n::solve::bordered
