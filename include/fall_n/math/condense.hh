#pragma once

/// \file
/// Static condensation of a partitioned linear system with dense Eigen matrices.
/// For [K_ee K_ei; K_ie K_ii] [u_e; u_i] = [f_e; f_i], with the external DOFs first, condense()
/// forms K̂ = K_ee − K_ei K_ii⁻¹ K_ie and f̂ = f_e − K_ei K_ii⁻¹ f_i, and recover() returns
/// u_i = K_ii⁻¹ (f_i − K_ie u_e) once the reduced system K̂ u_e = f̂ is solved. The module
/// depends on Eigen only and knows nothing of elements or PETSc.

#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/Error.hh>

namespace fall_n::math {

/// Condensed system K̂ u_e = f̂ and the blocks that recover() needs to rebuild u_i.
///
/// n_ext is the number of external (retained) DOFs and n_int the number of internal
/// (condensed) DOFs. Units follow the input system.
struct CondensedSystem {
    Eigen::MatrixXd K_hat;      ///< K̂ = K_ee − K_ei K_ii⁻¹ K_ie, n_ext × n_ext
    Eigen::VectorXd f_hat;      ///< f̂ = f_e − K_ei K_ii⁻¹ f_i, n_ext entries

    // Cached intermediates required for recovery
    Eigen::MatrixXd K_ii_inv;   ///< explicit inverse K_ii⁻¹, n_int × n_int
    Eigen::MatrixXd K_ie;       ///< coupling block K_ie, n_int × n_ext
    Eigen::VectorXd f_i;        ///< internal load f_i, n_int entries
};

/// Statically condenses the internal DOFs out of K u = f [Guyan1965].
///
/// The DOFs are ordered [external | internal], so rows and columns 0 … n_ext − 1 are external.
/// The internal block is factored as LDLᵀ with Eigen::LDLT, which reads only the lower
/// triangle of K_ii [GolubVanLoan2013_MatrixComputations]. K_ii⁻¹ is formed explicitly, as
/// the internal block is meant to be small (the internal DOFs of one element). Then
/// K̂ = K_ee − K_ei K_ii⁻¹ K_ie (the Schur complement of K_ii) and f̂ = f_e − K_ei K_ii⁻¹ f_i.
/// K_ei and K_ie are used as given, so K_full need not be symmetric off the K_ii block.
///
/// \param K_full  n × n matrix of the full system
/// \param f_full  right-hand side with n entries
/// \param n_ext   number n_ext of external DOFs, which come first
/// \return        K̂, f̂ and the blocks K_ii⁻¹, K_ie and f_i kept for recover()
/// \pre           K_ii is symmetric (assumed, not checked). Its upper triangle is not read.
/// \throws fall_n::Error of kind usage when K_full is not square, f_full does not have n
///         entries, or n_ext is not in 0 < n_ext < n
/// \throws fall_n::Error of kind input when the LDLᵀ factorization of K_ii fails or D has an
///         entry ≤ 0, that is K_ii is singular or not positive definite
inline auto condense(const Eigen::MatrixXd& K_full,
                     const Eigen::VectorXd& f_full,
                     std::size_t            n_ext) -> CondensedSystem
{
    const auto n = static_cast<std::size_t>(K_full.rows());

    if (static_cast<std::size_t>(K_full.cols()) != n)
        throw Error{ErrorKind::usage, "fall_n::math::condense: K_full must be square."};

    if (static_cast<std::size_t>(f_full.size()) != n)
        throw Error{ErrorKind::usage,
            "fall_n::math::condense: f_full size must match K_full dimension."};

    if (n_ext == 0 || n_ext >= n)
        throw Error{ErrorKind::usage, "fall_n::math::condense: n_ext must satisfy 0 < n_ext < n."};

    const auto n_int = n - n_ext;

    const auto ne = static_cast<Eigen::Index>(n_ext);
    const auto ni = static_cast<Eigen::Index>(n_int);

    // ── Extract sub-blocks ──────────────────────────────────────────────
    Eigen::MatrixXd K_ee = K_full.topLeftCorner    (ne, ne);
    Eigen::MatrixXd K_ei = K_full.topRightCorner   (ne, ni);
    Eigen::MatrixXd K_ie = K_full.bottomLeftCorner (ni, ne);
    Eigen::MatrixXd K_ii = K_full.bottomRightCorner(ni, ni);

    Eigen::VectorXd f_e = f_full.head(ne);
    Eigen::VectorXd f_i = f_full.tail(ni);

    // ── Factor K_ii as LDLᵀ (Eigen::LDLT, with pivoting) ────────────────
    Eigen::LDLT<Eigen::MatrixXd> ldlt(K_ii);

    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()
        || ldlt.vectorD().minCoeff() <= 0.0)
        throw Error{ErrorKind::input,
            "fall_n::math::condense: K_ii is singular or not positive-definite; "
            "cannot condense."};

    // Compute K_ii⁻¹ explicitly — the dimension is typically small
    // (number of internal element DOFs), so the explicit inverse is fine.
    Eigen::MatrixXd K_ii_inv = ldlt.solve(
        Eigen::MatrixXd::Identity(ni, ni));

    // ── Schur complement ────────────────────────────────────────────────
    // K̂ = K_ee – K_ei · K_ii⁻¹ · K_ie
    Eigen::MatrixXd K_hat = K_ee - K_ei * K_ii_inv * K_ie;

    // f̂ = f_e – K_ei · K_ii⁻¹ · f_i
    Eigen::VectorXd f_hat = f_e - K_ei * K_ii_inv * f_i;

    return CondensedSystem{
        .K_hat    = std::move(K_hat),
        .f_hat    = std::move(f_hat),
        .K_ii_inv = std::move(K_ii_inv),
        .K_ie     = std::move(K_ie),
        .f_i      = std::move(f_i),
    };
}

/// Internal DOFs u_i = K_ii⁻¹ (f_i − K_ie u_e) from the solved external DOFs.
///
/// Back-substitution step of static condensation, using the blocks cached by condense().
///
/// \param cs     condensed system returned by condense(K_full, f_full, n_ext)
/// \param u_ext  solution u_e of K̂ u_e = f̂, with n_ext entries
/// \return       u_i, with n_int entries, in the order of the internal DOFs of K_full
/// \throws fall_n::Error of kind usage when u_ext does not have as many entries as K̂ has rows
inline auto recover(const CondensedSystem& cs,
                             const Eigen::VectorXd& u_ext) -> Eigen::VectorXd
{
    if (u_ext.size() != cs.K_hat.rows())
        throw Error{ErrorKind::usage,
            "fall_n::math::recover: u_ext size must match K_hat dimension."};

    return cs.K_ii_inv * (cs.f_i - cs.K_ie * u_ext);
}

/// Condensed stiffness K̂ and the blocks needed to rebuild u_i, without a load vector.
///
/// Result of the stiffness-only overload of condense(). n_ext and n_int are as in
/// CondensedSystem.
struct CondensedStiffness {
    Eigen::MatrixXd K_hat;     ///< K̂ = K_ee − K_ei K_ii⁻¹ K_ie, n_ext × n_ext
    Eigen::MatrixXd K_ii_inv;  ///< explicit inverse K_ii⁻¹, n_int × n_int
    Eigen::MatrixXd K_ie;      ///< coupling block K_ie, n_int × n_ext
};

/// Statically condenses the internal DOFs out of a matrix without a load vector [Guyan1965].
///
/// Same partition, factorization and checks as condense(K_full, f_full, n_ext), for cases
/// such as eigenvalue problems in which only K̂ = K_ee − K_ei K_ii⁻¹ K_ie is needed.
///
/// \param K_full  n × n matrix of the full system, external DOFs first
/// \param n_ext   number n_ext of external DOFs
/// \return        K̂ and the blocks K_ii⁻¹ and K_ie
/// \pre           K_ii is symmetric (assumed, not checked). Its upper triangle is not read.
/// \throws fall_n::Error of kind usage when K_full is not square or n_ext is not in
///         0 < n_ext < n
/// \throws fall_n::Error of kind input when K_ii is singular or not positive definite
inline auto condense(const Eigen::MatrixXd& K_full,
                     std::size_t            n_ext) -> CondensedStiffness
{
    const auto n = static_cast<std::size_t>(K_full.rows());

    if (static_cast<std::size_t>(K_full.cols()) != n)
        throw Error{ErrorKind::usage, "fall_n::math::condense: K_full must be square."};

    if (n_ext == 0 || n_ext >= n)
        throw Error{ErrorKind::usage, "fall_n::math::condense: n_ext must satisfy 0 < n_ext < n."};

    const auto n_int = n - n_ext;

    const auto ne = static_cast<Eigen::Index>(n_ext);
    const auto ni = static_cast<Eigen::Index>(n_int);

    Eigen::MatrixXd K_ee = K_full.topLeftCorner    (ne, ne);
    Eigen::MatrixXd K_ei = K_full.topRightCorner   (ne, ni);
    Eigen::MatrixXd K_ie = K_full.bottomLeftCorner (ni, ne);
    Eigen::MatrixXd K_ii = K_full.bottomRightCorner(ni, ni);

    Eigen::LDLT<Eigen::MatrixXd> ldlt(K_ii);

    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()
        || ldlt.vectorD().minCoeff() <= 0.0)
        throw Error{ErrorKind::input,
            "fall_n::math::condense: K_ii is singular or not positive-definite; "
            "cannot condense."};

    Eigen::MatrixXd K_ii_inv = ldlt.solve(
        Eigen::MatrixXd::Identity(ni, ni));

    Eigen::MatrixXd K_hat = K_ee - K_ei * K_ii_inv * K_ie;

    return CondensedStiffness{
        .K_hat    = std::move(K_hat),
        .K_ii_inv = std::move(K_ii_inv),
        .K_ie     = std::move(K_ie),
    };
}

}  // namespace fall_n::math
