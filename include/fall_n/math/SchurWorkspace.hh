#pragma once

/// \file
/// Condensed operator of a sparse partitioned matrix applied to a transfer matrix.
/// apply_condensed_operator() forms S T = K_cc T − K_cf K_ff⁻¹ K_fc T with a sparse LU
/// factorization of K_ff, without forming the Schur complement S = K_cc − K_cf K_ff⁻¹ K_fc.
/// SchurWorkspace keeps the solver and the sparsity pattern of K_ff between calls, so the
/// symbolic analysis runs again only when the pattern changes. SchurStatus and
/// SparseSchurResult report the outcome.

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

namespace fall_n::math {

/// Outcome of apply_condensed_operator().
enum class SchurStatus {
    /// S T was computed and is finite.
    success,
    /// The dimensions of the inputs are inconsistent. Nothing was computed.
    invalid_input,
    /// The numeric sparse LU factorization of K_ff failed, for example for a singular K_ff.
    factor_failed,
    /// The solve with K_ff failed or gave non-finite values, or S T is not finite.
    solve_failed,
    /// The relative residual of the solve is above the tolerance or is not finite.
    large_residual
};

/// Reusable sparse LU solver and cached sparsity pattern for repeated factorizations of K_ff.
///
/// prepare_pattern() runs the symbolic analysis (Eigen::SparseLU::analyzePattern) only when
/// the dimensions or the compressed index arrays of the matrix differ from the cached ones,
/// and the caller then runs the numeric factorization through solver(). The workspace holds
/// mutable state and is not safe to share between threads that use it at the same time.
///
/// \tparam SparseMatrixT  Eigen sparse matrix type accepted by Eigen::SparseLU, in
///                        column-major storage. Eigen::SparseMatrix<double> by default.
template <typename SparseMatrixT = Eigen::SparseMatrix<double>>
class SchurWorkspace {
public:
    /// Index type of the compressed storage of SparseMatrixT.
    using index_type = typename SparseMatrixT::StorageIndex;
    /// Sparse LU solver type that factors K_ff.
    using solver_type = Eigen::SparseLU<SparseMatrixT>;

    /// Forgets the cached pattern and sets the symbolic-analysis count to zero.
    ///
    /// The next prepare_pattern() call runs the symbolic analysis. The solver object itself is
    /// kept.
    void reset()
    {
        pattern_ready_ = false;
        pattern_reused_last_call_ = false;
        symbolic_factorizations_ = 0;
        rows_ = -1;
        cols_ = -1;
        outer_index_cache_.clear();
        inner_index_cache_.clear();
    }

    /// Number of symbolic analyses run since construction or the last reset().
    [[nodiscard]] std::size_t num_symbolic() const noexcept
    {
        return symbolic_factorizations_;
    }

    /// Whether the last prepare_pattern() call reused the cached pattern and skipped the analysis.
    [[nodiscard]] bool has_reused() const noexcept
    {
        return pattern_reused_last_call_;
    }

    /// Makes the solver ready for a numeric factorization of matrix.
    ///
    /// If the dimensions and the outer and inner index arrays of matrix equal the cached ones,
    /// the symbolic analysis is skipped. Otherwise analyzePattern runs, the pattern is cached
    /// and num_symbolic() grows by one.
    ///
    /// \param matrix  sparse matrix to be factored next
    /// \return        true when the cached pattern was reused, false when the analysis ran
    /// \pre           matrix is in compressed form (assumed, not checked)
    [[nodiscard]] bool prepare_pattern(const SparseMatrixT& matrix)
    {
        const bool reuse = pattern_matches_(matrix);
        if (!reuse) {
            solver_.analyzePattern(matrix);
            rows_ = matrix.rows();
            cols_ = matrix.cols();
            outer_index_cache_.assign(
                matrix.outerIndexPtr(),
                matrix.outerIndexPtr() + matrix.outerSize() + 1);
            inner_index_cache_.assign(
                matrix.innerIndexPtr(),
                matrix.innerIndexPtr() + matrix.nonZeros());
            pattern_ready_ = true;
            ++symbolic_factorizations_;
        }

        pattern_reused_last_call_ = reuse;
        return reuse;
    }

    /// Sparse LU solver, for the numeric factorization and the solves after prepare_pattern().
    solver_type& solver() noexcept { return solver_; }

private:
    /// Whether matrix has the cached dimensions and the cached outer and inner index arrays.
    [[nodiscard]] bool pattern_matches_(const SparseMatrixT& matrix) const
    {
        if (!pattern_ready_
            || rows_ != matrix.rows()
            || cols_ != matrix.cols()
            || outer_index_cache_.size()
                   != static_cast<std::size_t>(matrix.outerSize() + 1)
            || inner_index_cache_.size()
                   != static_cast<std::size_t>(matrix.nonZeros()))
        {
            return false;
        }

        for (Eigen::Index i = 0; i < matrix.outerSize() + 1; ++i) {
            if (outer_index_cache_[static_cast<std::size_t>(i)]
                != matrix.outerIndexPtr()[i])
            {
                return false;
            }
        }

        for (Eigen::Index i = 0; i < matrix.nonZeros(); ++i) {
            if (inner_index_cache_[static_cast<std::size_t>(i)]
                != matrix.innerIndexPtr()[i])
            {
                return false;
            }
        }

        return true;
    }

    solver_type solver_{};                      ///< sparse LU solver of K_ff
    bool pattern_ready_{false};                 ///< whether a pattern is cached
    bool pattern_reused_last_call_{false};      ///< value returned by has_reused()
    std::size_t symbolic_factorizations_{0};    ///< value returned by num_symbolic()
    Eigen::Index rows_{-1};                     ///< rows of the cached pattern, −1 when none
    Eigen::Index cols_{-1};                     ///< columns of the cached pattern, −1 when none
    std::vector<index_type> outer_index_cache_{};  ///< cached outer index array
    std::vector<index_type> inner_index_cache_{};  ///< cached inner index array
};

/// Result of apply_condensed_operator().
///
/// \tparam SparseMatrixT  sparse matrix type of the call
template <typename SparseMatrixT = Eigen::SparseMatrix<double>>
struct SparseSchurResult {
    /// Outcome of the call. invalid_input until the inputs are checked.
    SchurStatus status{SchurStatus::invalid_input};
    /// S T = K_cc T − K_cf K_ff⁻¹ K_fc T, n_c × m. Valid only when status is success.
    Eigen::MatrixXd S_T{};
    /// Relative residual ‖K_ff X − K_fc T‖ / max(1, ‖K_fc T‖) of the solve, Frobenius norms.
    double solve_residual{0.0};
    bool pattern_reused{false};  ///< whether the symbolic analysis of K_ff was skipped
    std::size_t num_symbolic{0};  ///< symbolic analyses counted by the workspace after the call
};

/// Applies the condensed operator S = K_cc − K_cf K_ff⁻¹ K_fc to a transfer matrix T.
///
/// The DOFs are split into n_f free (eliminated) and n_c condensed (retained) ones. The
/// caller passes the sparse blocks K_ff and K_cf and the dense products K_fc T and K_cc T.
/// The function factors K_ff with sparse LU, solves K_ff X = K_fc T, checks the relative
/// residual and returns S T = K_cc T − K_cf X, the Schur complement of K_ff applied to T
/// [GolubVanLoan2013_MatrixComputations]. Inputs that are not in compressed form are copied
/// and compressed first. When n_f = 0 the result is K_cc T with status success.
///
/// \tparam SparseMatrixT        Eigen sparse matrix type accepted by Eigen::SparseLU
/// \param K_ff_input            free-free block K_ff, n_f × n_f
/// \param K_cf_input            condensed-free block K_cf, n_c × n_f
/// \param K_fc_times_transfer   K_fc T, n_f × m
/// \param K_cc_times_transfer   K_cc T, n_c × m
/// \param residual_tolerance    largest accepted relative residual of the solve [-]
/// \param workspace             optional workspace that keeps the solver and pattern between
///                              calls, not owned. With nullptr a local workspace is used and
///                              the symbolic analysis runs on every call.
/// \return  the status, S T, the residual and the pattern statistics. status is invalid_input
///          when K_ff is not square or the other dimensions do not match. On a status other
///          than success, S_T must not be used.
/// \post    Dimension and numerical failures are reported in status, not by exceptions.
template <typename SparseMatrixT = Eigen::SparseMatrix<double>>
inline auto apply_condensed_operator(
    const SparseMatrixT& K_ff_input,
    const SparseMatrixT& K_cf_input,
    const Eigen::Ref<const Eigen::MatrixXd>& K_fc_times_transfer,
    const Eigen::Ref<const Eigen::MatrixXd>& K_cc_times_transfer,
    double residual_tolerance = 1.0e-8,
    SchurWorkspace<SparseMatrixT>* workspace = nullptr)
    -> SparseSchurResult<SparseMatrixT>
{
    SparseSchurResult<SparseMatrixT> result;

    if (K_ff_input.rows() != K_ff_input.cols()
        || K_cf_input.cols() != K_ff_input.rows()
        || K_fc_times_transfer.rows() != K_ff_input.rows()
        || K_cf_input.rows() != K_cc_times_transfer.rows()
        || K_fc_times_transfer.cols() != K_cc_times_transfer.cols())
    {
        return result;
    }

    result.S_T = K_cc_times_transfer;
    if (K_ff_input.rows() == 0) {
        result.status = SchurStatus::success;
        return result;
    }

    const SparseMatrixT* K_ff_ptr = &K_ff_input;
    const SparseMatrixT* K_cf_ptr = &K_cf_input;
    SparseMatrixT K_ff_storage;
    SparseMatrixT K_cf_storage;

    if (!K_ff_input.isCompressed()) {
        K_ff_storage = K_ff_input;
        K_ff_storage.makeCompressed();
        K_ff_ptr = &K_ff_storage;
    }
    if (!K_cf_input.isCompressed()) {
        K_cf_storage = K_cf_input;
        K_cf_storage.makeCompressed();
        K_cf_ptr = &K_cf_storage;
    }

    SchurWorkspace<SparseMatrixT> local_workspace;
    auto& active_workspace = workspace ? *workspace : local_workspace;

    result.pattern_reused = active_workspace.prepare_pattern(*K_ff_ptr);
    result.num_symbolic =
        active_workspace.num_symbolic();

    active_workspace.solver().factorize(*K_ff_ptr);
    if (active_workspace.solver().info() != Eigen::Success) {
        result.status = SchurStatus::factor_failed;
        return result;
    }

    const Eigen::MatrixXd free_response =
        active_workspace.solver().solve(K_fc_times_transfer);
    if (active_workspace.solver().info() != Eigen::Success
        || !free_response.allFinite())
    {
        result.status = SchurStatus::solve_failed;
        return result;
    }

    result.solve_residual =
        ((*K_ff_ptr) * free_response - K_fc_times_transfer).norm()
        / std::max(1.0, K_fc_times_transfer.norm());
    if (!std::isfinite(result.solve_residual)
        || result.solve_residual > residual_tolerance)
    {
        result.status = SchurStatus::large_residual;
        return result;
    }

    result.S_T.noalias() -= (*K_cf_ptr) * free_response;
    if (!result.S_T.allFinite()) {
        result.status = SchurStatus::solve_failed;
        return result;
    }

    result.status = SchurStatus::success;
    return result;
}

}  // namespace fall_n::math
