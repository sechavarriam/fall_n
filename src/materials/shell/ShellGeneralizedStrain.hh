#ifndef FALL_N_SHELL_GENERALIZED_STRAIN_HH
#define FALL_N_SHELL_GENERALIZED_STRAIN_HH

/// \file
/// ShellStrain<N, Dim>, the generalized strain of a Mindlin–Reissner shell at a mid-surface
/// point (membrane strains, curvatures, transverse shear strains) [zienkiewicz2]
/// [bathe2014_FiniteElementProcedures], with the alias MindlinReissnerShellStrain3D. It is the
/// strain_type of ShellSpace and models KinematicMeasure.

#include <cstddef>
#include <type_traits>
#include <Eigen/Dense>

namespace fall_n::mat {

/// Generalized strain of a shell at a mid-surface point: N section deformations.
///
/// For the Mindlin–Reissner shell (N = 8, Dim = 3) the order, shared with ShellResultants and
/// the shell section laws, is (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃): three membrane strains,
/// three curvatures and two transverse shear strains in the local axes x₁, x₂ of the
/// mid-surface [zienkiewicz2]. With the mid-surface displacements u₁, u₂, w and the rotations
/// β₁ = θ₂, β₂ = −θ₁ of the normal (right-hand rule):
///
///  - membrane: ε₁₁ = ∂u₁/∂x₁, ε₂₂ = ∂u₂/∂x₂, γ₁₂ = ∂u₁/∂x₂ + ∂u₂/∂x₁ [-];
///  - bending: κ₁₁ = ∂β₁/∂x₁, κ₂₂ = ∂β₂/∂x₂, κ₁₂ = ∂β₁/∂x₂ + ∂β₂/∂x₁ [1/L];
///  - transverse shear: γ_α3 = ∂w/∂x_α + β_α [-].
///
/// The in-plane shear γ₁₂ and the twist κ₁₂ are engineering values, twice the tensor
/// components, consistent with the (1 − ν)/2 factor of the elastic section stiffness. The MITC
/// shell elements compute γ₁₃ and γ₂₃ by assumed-strain interpolation, not from the pointwise
/// formula [bathe2014_FiniteElementProcedures].
///
/// \tparam N    number of generalized strains (8 for Mindlin–Reissner).
/// \tparam Dim  spatial dimension of the structural model, 1 ≤ Dim ≤ 3.
template <std::size_t N, std::size_t Dim>
    requires (N > 0 && Dim > 0 && Dim <= 3)
class ShellStrain {

public:
    /// Number of generalized strains N.
    static constexpr std::size_t num_components{N};
    /// Spatial dimension of the structural model.
    static constexpr std::size_t dim{Dim};

    /// Column of the N generalized strains.
    using vector_type = Eigen::Vector<double, N>;

private:
    /// Generalized strains in section order, zero on construction.
    vector_type components_ = vector_type::Zero();

public:
    /// Generalized strain i in section order.
    /// \pre i < N (not checked).
    constexpr double  operator[](std::size_t i) const { return components_[i]; }
    /// Generalized strain i in section order, writable.
    /// \pre i < N (not checked).
    constexpr double& operator[](std::size_t i)       { return components_[i]; }

    /// Read-only view of the N generalized strains, for lvalues only.
    Eigen::Ref<const vector_type> components() const &  { return components_; }
    /// Deleted: a view of a temporary would dangle.
    Eigen::Ref<const vector_type> components() const && = delete;

    /// Pointer to the N contiguous generalized strains, for lvalues only.
    const double* data() const &  { return components_.data(); }
    /// Deleted: a pointer into a temporary would dangle.
    const double* data() const && = delete;

    /// Overwrites the N generalized strains with an Eigen column vector in section order.
    /// \param v  generalized strains in section order.
    /// \pre v has N rows and one column (checked by Eigen).
    template <typename Derived>
    constexpr void set_components(const Eigen::MatrixBase<Derived>& v) {
        components_ = v;
    }

    /// Membrane strain ε₁₁, component 0 [-]. The named accessors exist for N = 8 only.
    constexpr double membrane_11()    const requires (N == 8) { return components_[0]; }
    /// Membrane strain ε₂₂, component 1 [-].
    constexpr double membrane_22()    const requires (N == 8) { return components_[1]; }
    /// In-plane engineering shear strain γ₁₂, component 2 [-].
    constexpr double membrane_12()    const requires (N == 8) { return components_[2]; }
    /// Curvature κ₁₁, component 3 [1/L].
    constexpr double curvature_11()   const requires (N == 8) { return components_[3]; }
    /// Curvature κ₂₂, component 4 [1/L].
    constexpr double curvature_22()   const requires (N == 8) { return components_[4]; }
    /// Engineering twist curvature κ₁₂, component 5 [1/L].
    constexpr double curvature_12()   const requires (N == 8) { return components_[5]; }
    /// Transverse shear strain γ₁₃, component 6 [-].
    constexpr double shear_13()       const requires (N == 8) { return components_[6]; }
    /// Transverse shear strain γ₂₃, component 7 [-].
    constexpr double shear_23()       const requires (N == 8) { return components_[7]; }

    /// Zero section strain.
    constexpr ShellStrain() = default;
    /// Trivial destructor.
    constexpr ~ShellStrain() = default;

    /// Copies the generalized strains.
    constexpr ShellStrain(const ShellStrain&) = default;
    /// Takes the generalized strains.
    constexpr ShellStrain(ShellStrain&&) noexcept = default;
    /// Copies the generalized strains.
    constexpr ShellStrain& operator=(const ShellStrain&) = default;
    /// Takes the generalized strains.
    constexpr ShellStrain& operator=(ShellStrain&&) noexcept = default;

    /// Builds the section strain from its N components in section order.
    /// \param s  one value per component, each convertible to double.
    template <typename... S>
        requires (sizeof...(S) == N && (std::convertible_to<S, double> && ...))
    constexpr ShellStrain(S... s) : components_{ static_cast<double>(s)... } {}
};


/// Section strain of the Mindlin–Reissner shell: three membrane strains, three curvatures and
/// two transverse shear strains.
using MindlinReissnerShellStrain3D = ShellStrain<8, 3>;

}  // namespace fall_n::mat


#endif // FALL_N_SHELL_GENERALIZED_STRAIN_HH
