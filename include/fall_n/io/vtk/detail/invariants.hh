#pragma once

/// \file
/// Scalar views of a symmetric stress or strain tensor stored in Voigt order, written as VTK
/// arrays beside the tensor: the component suffixes of the array names (suffixes), the trace,
/// mean stress, pressure, deviator norm, J₂, von Mises stress, triaxiality and octahedral shear
/// of a stress (StressScalars, stress_scalars), and the trace, volumetric strain, deviator norm
/// and equivalent strain of a strain (StrainScalars, strain_scalars)
/// [SimoHughes1998_ComputationalInelasticity].

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>

namespace fall_n::io::vtk::detail {

/// Number of independent components of a symmetric dim × dim tensor, dim(dim + 1)/2.
///
/// It is the length of the Voigt vectors that the helpers of this file read: 1, 3 and 6 for
/// dim = 1, 2 and 3.
///
/// \tparam dim  dimension of the tensor, 1 to 3
/// \return dim(dim + 1)/2 [-]
template <std::size_t dim>
consteval std::size_t num_components() noexcept {
    return dim * (dim + 1) / 2;
}

/// Suffixes of the VTK arrays of the Voigt components, in the Voigt order of fall_n.
///
/// The order is xx for dim = 1; xx, yy, xy for dim = 2; and xx, yy, zz, yz, xz, xy for
/// dim = 3. The exporter writes one array named prefix + "_" + suffix per component
/// (qp_stress_xx, nodal_strain_xy), so these strings are part of the output schema.
///
/// \tparam dim  dimension of the tensor, 1, 2 or 3; any other value takes the 3D list
///              (not checked)
/// \return one suffix per Voigt component
template <std::size_t dim>
consteval auto suffixes()
    -> std::array<std::string_view, num_components<dim>()>
{
    if constexpr (dim == 1) {
        return {"xx"};
    } else if constexpr (dim == 2) {
        return {"xx", "yy", "xy"};
    } else {
        return {"xx", "yy", "zz", "yz", "xz", "xy"};
    }
}

/// Scalar views of one stress tensor σ given in Voigt order, as stress_scalars fills them.
///
/// For dim = 3 the views are invariants of σ. For dim = 1 and dim = 2 they are computed from
/// the dim × dim tensor alone, with mean = tr σ / dim, and are not the invariants of the
/// three-dimensional state of a bar, of plane stress or of plane strain (see stress_scalars).
///
/// \tparam dim  dimension of the tensor, 1 to 3
template <std::size_t dim>
struct StressScalars {
    /// Voigt components of σ, copied unchanged: (σxx, σyy, σzz, σyz, σxz, σxy) in 3D,
    /// (σxx, σyy, σxy) in 2D, σxx in 1D [F/L²].
    std::array<double, num_components<dim>()> components{};
    /// Trace I₁ = tr σ, the sum of the first dim Voigt entries [F/L²].
    double trace{0.0};
    /// Mean stress σ_m = tr σ / dim; I₁/3 for dim = 3 [F/L²].
    double mean{0.0};
    /// Pressure p = −σ_m, positive in compression [F/L²].
    double pressure{0.0};
    /// Norm of the deviator ‖s‖ = √(s:s), with s = σ − σ_m I [F/L²].
    double deviatoric_norm{0.0};
    /// Second invariant of the deviator J₂ = ½ s:s [F²/L⁴].
    double j2{0.0};
    /// von Mises stress σ_vm = √(3 J₂) [F/L²].
    double von_mises{0.0};
    /// Stress triaxiality η = σ_m / σ_vm, 0 when σ_vm ≤ 1e-30 [-].
    double triaxiality{0.0};
    /// Octahedral shear stress τ_oct = √(⅔ J₂) = √(s:s / 3) [F/L²].
    double octahedral_shear{0.0};
};

/// Scalar views of one strain tensor ε given in Voigt order with engineering shear, as
/// strain_scalars fills them.
///
/// For dim = 3 the views are invariants of ε. For dim = 1 and dim = 2 they are computed from
/// the dim × dim tensor alone (see strain_scalars).
///
/// \tparam dim  dimension of the tensor, 1 to 3
template <std::size_t dim>
struct StrainScalars {
    /// Voigt components of ε, copied unchanged: (εxx, εyy, εzz, γyz, γxz, γxy) in 3D,
    /// (εxx, εyy, γxy) in 2D, εxx in 1D, with the engineering shear γ_ij = 2ε_ij [-].
    std::array<double, num_components<dim>()> components{};
    /// Trace tr ε, the sum of the first dim Voigt entries [-].
    double trace{0.0};
    /// Volumetric strain ε_v = tr ε, the volume change to first order in ε [-].
    double volumetric{0.0};
    /// Norm of the deviator ‖ε_dev‖ = √(ε_dev:ε_dev), ε_dev = ε − (tr ε / dim) I [-].
    double deviatoric_norm{0.0};
    /// Equivalent (von Mises) strain ε_eq = √(⅔ ε_dev:ε_dev) [-].
    double equivalent{0.0};
};

/// Trace of a symmetric tensor in Voigt order, the sum of its first dim entries.
///
/// \tparam dim    dimension of the tensor, 1 to 3
/// \param  voigt  tensor in Voigt order, at least dim entries (not owned; not checked)
/// \return the trace, in the unit of the entries
template <std::size_t dim>
inline double trace(const double* voigt) noexcept {
    double trace = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        trace += voigt[i];
    }
    return trace;
}

/// Tensor component held by the off-diagonal Voigt entry k.
///
/// A strain stores the engineering shear γ_ij = 2ε_ij, so its tensor component is half the
/// entry; a stress stores the tensor component itself.
///
/// \tparam dim                dimension of the tensor; not read
/// \param  voigt              tensor in Voigt order (not owned)
/// \param  k                  index of an off-diagonal entry, dim ≤ k < num_components<dim>()
///                            (not checked)
/// \param  engineering_shear  true when the entry holds an engineering shear strain
/// \return voigt[k]/2 when engineering_shear is true, voigt[k] otherwise
template <std::size_t dim>
inline double off_diagonal_tensor_component(const double* voigt,
                                            std::size_t k,
                                            bool engineering_shear) noexcept
{
    return engineering_shear ? 0.5 * voigt[k] : voigt[k];
}

/// Squared norm of the deviator of a dim × dim symmetric tensor A given in Voigt order.
///
/// With m = tr A / dim it returns
///
///     A_dev:A_dev = Σ_i (A_ii − m)² + 2 Σ_{i<j} A_ij² ,
///
/// where A_ij is the tensor component of the off-diagonal entries
/// (off_diagonal_tensor_component). For dim = 1 it returns 0, the deviator of a 1 × 1 tensor.
///
/// \tparam dim                dimension of the tensor, 1 to 3
/// \param  voigt              A in Voigt order, num_components<dim>() entries (not owned; not
///                            checked)
/// \param  engineering_shear  true for a strain with engineering shear entries
/// \return A_dev:A_dev, in the square of the unit of the entries
template <std::size_t dim>
inline double squared_deviator_norm(const double* voigt,
                                            bool engineering_shear) noexcept
{
    if constexpr (dim == 1) {
        return 0.0;
    }

    const double mean = trace<dim>(voigt) / static_cast<double>(dim);

    double norm_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double dev = voigt[i] - mean;
        norm_sq += dev * dev;
    }

    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = dim; k < nvoigt; ++k) {
        const double shear =
            off_diagonal_tensor_component<dim>(voigt, k, engineering_shear);
        norm_sq += 2.0 * shear * shear;
    }

    return norm_sq;
}

/// Scalar views of a stress σ given in Voigt order.
///
/// For dim = 2 and dim = 3, with σ_m = tr σ / dim and s = σ − σ_m I,
///
///     I₁ = tr σ ,  σ_m = I₁ / dim ,  p = −σ_m ,  ‖s‖ = √(s:s) ,  J₂ = ½ s:s ,
///     σ_vm = √(3 J₂) ,  η = σ_m / σ_vm ,  τ_oct = √(⅔ J₂) .
///
/// For dim = 3 these are the classical invariants of σ [SimoHughes1998_ComputationalInelasticity].
/// The triaxiality is set to 0 when σ_vm ≤ 1e-30, an absolute bound in the unit of σ that
/// avoids the division for a hydrostatic or zero stress.
///
/// Deviation from [SimoHughes1998_ComputationalInelasticity] for dim = 2: the deviator is
/// that of the in-plane 2 × 2 tensor, σ_m = (σxx + σyy)/2, because the Voigt vector has no
/// σzz; so the views are not those of the plane-stress or plane-strain state. For example,
/// the equibiaxial plane stress σxx = σyy = σ, σxy = 0 gives von_mises = 0, while its von
/// Mises stress is |σ|.
///
/// Deviation from [SimoHughes1998_ComputationalInelasticity] for dim = 1, where the 1 × 1
/// tensor is all that is stored: the views are σ_m = σxx, p = −σxx, ‖s‖ = |σxx|, J₂ = 0,
/// σ_vm = |σxx|, η = sign σxx and τ_oct = 0. Only σ_vm is the value of the uniaxial stress
/// state diag(σxx, 0, 0), which has σ_m = σxx/3, ‖s‖ = √(⅔)|σxx|, J₂ = σxx²/3, η = ±⅓ and
/// τ_oct = (√2/3)|σxx|.
///
/// \tparam dim    dimension of the tensor, 1 to 3
/// \param  voigt  σ in Voigt order, num_components<dim>() entries (not owned; not checked)
///                [F/L²]
/// \return the views of σ
template <std::size_t dim>
inline auto stress_scalars(const double* voigt) noexcept
    -> StressScalars<dim>
{
    StressScalars<dim> result;
    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = 0; k < nvoigt; ++k) {
        result.components[k] = voigt[k];
    }

    result.trace = trace<dim>(voigt);
    result.mean = result.trace / static_cast<double>(dim);
    result.pressure = -result.mean;

    if constexpr (dim == 1) {
        result.deviatoric_norm = std::abs(voigt[0]);
        result.j2 = 0.0;
        result.von_mises = std::abs(voigt[0]);
        result.triaxiality = result.von_mises > 1.0e-30
            ? result.mean / result.von_mises
            : 0.0;
        result.octahedral_shear = 0.0;
        return result;
    }

    const double dev_norm_sq =
        squared_deviator_norm<dim>(voigt, false);
    result.deviatoric_norm = std::sqrt(dev_norm_sq);
    result.j2 = 0.5 * dev_norm_sq;
    result.von_mises = std::sqrt(1.5 * dev_norm_sq);
    result.triaxiality = result.von_mises > 1.0e-30
        ? result.mean / result.von_mises
        : 0.0;
    result.octahedral_shear = std::sqrt(dev_norm_sq / 3.0);
    return result;
}

/// Scalar views of a strain ε given in Voigt order with engineering shear.
///
/// For dim = 2 and dim = 3, with ε_dev = ε − (tr ε / dim) I built from the tensor components
/// (half the engineering shear entries),
///
///     tr ε ,  ε_v = tr ε ,  ‖ε_dev‖ = √(ε_dev:ε_dev) ,  ε_eq = √(⅔ ε_dev:ε_dev) .
///
/// For dim = 3, ε_eq is the von Mises equivalent strain
/// [SimoHughes1998_ComputationalInelasticity], equal to |εxx| for the isochoric uniaxial
/// state diag(εxx, −εxx/2, −εxx/2). ε_v is the volume change only to first order, so for a
/// finite-strain measure (Green–Lagrange E, Almansi e) it is the trace and no more.
///
/// Deviation from [SimoHughes1998_ComputationalInelasticity] for dim = 2: the deviator is
/// that of the in-plane 2 × 2 tensor, because the Voigt vector has no εzz; so ε_eq and
/// ‖ε_dev‖ are not those of the plane state, and ε_v is the volumetric strain of plane strain
/// only.
///
/// Deviation from [SimoHughes1998_ComputationalInelasticity] for dim = 1, where the 1 × 1
/// tensor is all that is stored: ‖ε_dev‖ = ε_eq = |εxx|. ε_eq agrees with the isochoric
/// uniaxial state; ‖ε_dev‖ does not, since that state has ‖ε_dev‖ = √(3/2)|εxx|.
///
/// \tparam dim    dimension of the tensor, 1 to 3
/// \param  voigt  ε in Voigt order with engineering shear, num_components<dim>() entries (not
///                owned; not checked) [-]
/// \return the views of ε
template <std::size_t dim>
inline auto strain_scalars(const double* voigt) noexcept
    -> StrainScalars<dim>
{
    StrainScalars<dim> result;
    constexpr std::size_t nvoigt = num_components<dim>();
    for (std::size_t k = 0; k < nvoigt; ++k) {
        result.components[k] = voigt[k];
    }

    result.trace = trace<dim>(voigt);
    result.volumetric = result.trace;

    if constexpr (dim == 1) {
        result.deviatoric_norm = std::abs(voigt[0]);
        result.equivalent = std::abs(voigt[0]);
        return result;
    }

    const double dev_norm_sq =
        squared_deviator_norm<dim>(voigt, true);
    result.deviatoric_norm = std::sqrt(dev_norm_sq);
    result.equivalent = std::sqrt((2.0 / 3.0) * dev_norm_sq);
    return result;
}

}  // namespace fall_n::io::vtk::detail
