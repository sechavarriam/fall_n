#ifndef FALL_N_BEAM_GENERALIZED_STRAIN_HH
#define FALL_N_BEAM_GENERALIZED_STRAIN_HH

/// \file
/// BeamStrain<N, Dim>, the generalized strain of a beam cross-section (axial strain,
/// curvatures, shear strains, twist rate) for Timoshenko [Timoshenko1921] and Euler–Bernoulli
/// sections, with the aliases TimoshenkoBeamStrain3D, TimoshenkoBeamStrain2D and
/// EulerBernoulliBeamStrain2D. It is the strain_type of BeamSpace and models KinematicMeasure.

#include <cstddef>
#include <Eigen/Dense>

namespace fall_n::mat {

/// Generalized strain of a beam cross-section: N heterogeneous section deformations.
///
/// Component order, shared with BeamResultants and the section laws:
///
///  - N = 6, Dim = 3 (Timoshenko): (ε, κ_y, κ_z, γ_y, γ_z, θ'), that is, axial strain ε [-],
///    curvatures about the local y and z axes κ_y, κ_z [1/L], shear strains in the local y and
///    z directions γ_y, γ_z [-], and twist rate θ' [rad/L].
///  - N = 3, Dim = 2 (Timoshenko): (ε, κ, γ).
///  - N = 2, Dim = 2 (Euler–Bernoulli): (ε, κ), without shear deformation.
///
/// The components are not those of a symmetric tensor, so the type does not derive from
/// VoigtVector; it offers the same access interface (operator[], components(), data(),
/// set_components()) so that generic code treats continua and sections alike, and
/// components() enters Eigen products with the N × N section tangent D directly.
///
/// \tparam N    number of generalized strains.
/// \tparam Dim  spatial dimension of the structural model, 1 ≤ Dim ≤ 3.
template <std::size_t N, std::size_t Dim> requires (N > 0 && Dim > 0 && Dim <= 3)
class BeamStrain {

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

    /// Axial strain ε of the reference axis, component 0 [-].
    ///
    /// The named accessors exist only for the values of N their requires-clauses admit. The
    /// Euler–Bernoulli section (N = 2) has this accessor only; its curvature is component 1.
    constexpr double axial_strain() const requires (N >= 2) { return components_[0]; }

    /// Curvature κ_y about the local y axis, component 1 of the 3D section [1/L].
    constexpr double curvature_y()  const requires (N == 6) { return components_[1]; }
    /// Curvature κ_z about the local z axis, component 2 of the 3D section [1/L].
    constexpr double curvature_z()  const requires (N == 6) { return components_[2]; }
    /// Shear strain γ_y in the local y direction, component 3 of the 3D section [-].
    constexpr double shear_y()      const requires (N == 6) { return components_[3]; }
    /// Shear strain γ_z in the local z direction, component 4 of the 3D section [-].
    constexpr double shear_z()      const requires (N == 6) { return components_[4]; }
    /// Twist rate θ' about the reference axis, component 5 of the 3D section [rad/L].
    constexpr double twist_rate()   const requires (N == 6) { return components_[5]; }

    /// Curvature κ of the 2D Timoshenko section, component 1 [1/L].
    constexpr double curvature()    const requires (N == 3) { return components_[1]; }
    /// Shear strain γ of the 2D Timoshenko section, component 2 [-].
    constexpr double shear()        const requires (N == 3) { return components_[2]; }

    /// Zero section strain.
    constexpr BeamStrain() = default;
    /// Trivial destructor.
    constexpr ~BeamStrain() = default;

    /// Copies the generalized strains.
    constexpr BeamStrain(const BeamStrain&) = default;
    /// Takes the generalized strains.
    constexpr BeamStrain(BeamStrain&&) noexcept = default;
    /// Copies the generalized strains.
    constexpr BeamStrain& operator=(const BeamStrain&) = default;
    /// Takes the generalized strains.
    constexpr BeamStrain& operator=(BeamStrain&&) noexcept = default;

    /// Builds the section strain from its N components in section order.
    /// \param s  one value per component, each convertible to double.
    template <typename... S>
        requires (sizeof...(S) == N && (std::convertible_to<S, double> && ...))
    constexpr BeamStrain(S... s) : components_{ static_cast<double>(s)... } {}
};


/// Section strain of the 3D Timoshenko beam: (ε, κ_y, κ_z, γ_y, γ_z, θ').
using TimoshenkoBeamStrain3D = BeamStrain<6, 3>;

/// Section strain of the 2D Timoshenko beam: (ε, κ, γ).
using TimoshenkoBeamStrain2D = BeamStrain<3, 2>;

/// Section strain of the 2D Euler–Bernoulli beam: (ε, κ), without shear deformation.
using EulerBernoulliBeamStrain2D = BeamStrain<2, 2>;

}  // namespace fall_n::mat


#endif // FALL_N_BEAM_GENERALIZED_STRAIN_HH
