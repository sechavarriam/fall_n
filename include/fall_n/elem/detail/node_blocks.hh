// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Force and stiffness of a continuum point assembled node by node from the gradients ∂N/∂X,
/// for a formulation whose B is the symmetric gradient operator: Bᵀσ and BᵀDB without the zeros
/// of B [Hughes2000_FEMlinearStaticDynamic].

#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/assembly.hh>
#include <fall_n/math/SymmetricTensor2.hh>

namespace fall_n::elem::detail {

/// Adds scale · Bᵀσ into f_e, where B is the matrix of kin::SmallStrain::b_matrix for dN_dX:
/// node I receives f_I = scale · σ ∇N_I.
///
/// \tparam dim    spatial dimension, equal to the number of DOFs per node
/// \param dN_dX   gradients ∂N_I/∂X_j at the point, one row per node [1/L]
/// \param stress  σ in tensor-shear Voigt form {11, 22, 33, 23, 13, 12} [F/L²]
/// \param scale   volume of the point [L^dim]
/// \param f_e     element force, dim entries per node (size not checked) [F]
template <std::size_t dim>
void add_node_forces(
    const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& dN_dX,
    const Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>& stress,
    double scale,
    Eigen::VectorXd& f_e)
{
    constexpr auto D = static_cast<int>(dim);
    const Eigen::Matrix<double, D, D> sigma =
        scale * fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(stress);
    Eigen::Map<Eigen::Matrix<double, D, Eigen::Dynamic>> forces{f_e.data(), D, dN_dX.rows()};
    forces.noalias() += sigma * dN_dX.transpose();
}

/// Adds scale · BᵀCB into K_e, where B is the matrix of kin::SmallStrain::b_matrix for dN_dX: the
/// dim × dim block of nodes I and J receives scale · B_IᵀCB_J.
///
/// C needs no symmetry. The columns of node J give CB_J once, and each entry of a block reads the
/// dim rows of CB_J that B_I does not make zero.
///
/// \tparam dim   spatial dimension, equal to the number of DOFs per node
/// \param dN_dX  gradients ∂N_I/∂X_j at the point, one row per node [1/L]
/// \param C      tangent ∂σ/∂ε with engineering shear strains [F/L²]
/// \param scale  volume of the point [L^dim]
/// \param K_e    element matrix, dim rows and columns per node (size not checked) [F/L]
template <std::size_t dim>
void add_node_blocks(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& dN_dX,
                     const fall_n::kin::VoigtTangent<dim>& C,
                     double scale,
                     Eigen::MatrixXd& K_e)
{
    constexpr auto D = static_cast<int>(dim);
    constexpr auto NV = static_cast<int>(fall_n::math::voigt_size<dim>());
    const Eigen::Index n = dN_dX.rows();
    const fall_n::kin::VoigtTangent<dim> C_dV = scale * C;

    for (Eigen::Index J = 0; J < n; ++J) {
        // C B_J, one column per displacement component of node J.
        Eigen::Matrix<double, NV, D> CB;
        if constexpr (dim == 1) {
            CB(0, 0) = C_dV(0, 0) * dN_dX(J, 0);
        } else if constexpr (dim == 2) {
            const double x = dN_dX(J, 0);
            const double y = dN_dX(J, 1);
            CB.col(0) = C_dV.col(0) * x + C_dV.col(2) * y;
            CB.col(1) = C_dV.col(1) * y + C_dV.col(2) * x;
        } else {
            const double x = dN_dX(J, 0);
            const double y = dN_dX(J, 1);
            const double z = dN_dX(J, 2);
            CB.col(0) = C_dV.col(0) * x + C_dV.col(4) * z + C_dV.col(5) * y;
            CB.col(1) = C_dV.col(1) * y + C_dV.col(3) * z + C_dV.col(5) * x;
            CB.col(2) = C_dV.col(2) * z + C_dV.col(3) * y + C_dV.col(4) * x;
        }

        for (int c = 0; c < D; ++c) {
            double* column = K_e.col(D * J + c).data();
            for (Eigen::Index I = 0; I < n; ++I) {
                if constexpr (dim == 1) {
                    column[I] += dN_dX(I, 0) * CB(0, 0);
                } else if constexpr (dim == 2) {
                    const double x = dN_dX(I, 0);
                    const double y = dN_dX(I, 1);
                    column[2 * I] += x * CB(0, c) + y * CB(2, c);
                    column[2 * I + 1] += y * CB(1, c) + x * CB(2, c);
                } else {
                    const double x = dN_dX(I, 0);
                    const double y = dN_dX(I, 1);
                    const double z = dN_dX(I, 2);
                    column[3 * I] += x * CB(0, c) + z * CB(4, c) + y * CB(5, c);
                    column[3 * I + 1] += y * CB(1, c) + z * CB(3, c) + x * CB(5, c);
                    column[3 * I + 2] += z * CB(2, c) + y * CB(3, c) + x * CB(4, c);
                }
            }
        }
    }
}

} // namespace fall_n::elem::detail
