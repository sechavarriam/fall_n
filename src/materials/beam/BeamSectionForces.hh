#ifndef FALL_N_BEAM_SECTION_FORCES_HH
#define FALL_N_BEAM_SECTION_FORCES_HH

/// \file
/// BeamResultants<N>, the stress resultants of a beam cross-section (axial force, bending
/// moments, shear forces, torque), the work conjugate of BeamStrain [Timoshenko1921], with the
/// aliases TimoshenkoBeamForces3D, TimoshenkoBeamForces2D and EulerBernoulliBeamForces2D. It is
/// the stress_type of BeamSpace and models ConjugateStress.

#include <cstddef>
#include <Eigen/Dense>

namespace fall_n::mat {

/// Stress resultants of a beam cross-section: N section forces and moments.
///
/// Component order, shared with BeamStrain and the section laws, so that component i of the
/// resultants is the work conjugate of component i of the section strain:
///
///  - N = 6 (3D Timoshenko): (N, M_y, M_z, V_y, V_z, T), that is, axial force N [F], bending
///    moments about the local y and z axes M_y, M_z [F·L], shear forces in the local y and z
///    directions V_y, V_z [F], and torque T [F·L].
///  - N = 3 (2D Timoshenko): (N, M, V).
///  - N = 2 (2D Euler–Bernoulli): (N, M).
///
/// The section work per unit length is the dot product of the resultants with the section
/// strain, for example N ε + M_y κ_y + M_z κ_z + V_y γ_y + V_z γ_z + T θ' in 3D.
///
/// \tparam N  number of resultant components.
template <std::size_t N>
    requires (N > 0)
class BeamResultants {

public:
    /// Number of resultant components N.
    static constexpr std::size_t num_components{N};

    /// Column of the N resultants.
    using vector_type = Eigen::Vector<double, N>;

private:
    /// Resultants in section order, zero on construction.
    vector_type components_ = vector_type::Zero();

public:
    /// Resultant i in section order.
    /// \pre i < N (not checked).
    constexpr double  operator[](std::size_t i) const { return components_[i]; }
    /// Resultant i in section order, writable.
    /// \pre i < N (not checked).
    constexpr double& operator[](std::size_t i)       { return components_[i]; }

    /// Read-only view of the N resultants, for lvalues only.
    Eigen::Ref<const vector_type> components() const &  { return components_; }
    /// Deleted: a view of a temporary would dangle.
    Eigen::Ref<const vector_type> components() const && = delete;

    /// Pointer to the N contiguous resultants, for lvalues only.
    const double* data() const &  { return components_.data(); }
    /// Deleted: a pointer into a temporary would dangle.
    const double* data() const && = delete;

    /// Overwrites the N resultants with an Eigen column vector in section order; section laws
    /// write their output through it.
    /// \param v  resultants in section order.
    /// \pre v has N rows and one column (checked by Eigen).
    template <typename Derived>
    constexpr void set_components(const Eigen::MatrixBase<Derived>& v) {
        components_ = v;
    }

    /// Axial force N, component 0 [F].
    ///
    /// The named accessors exist only for the values of N their requires-clauses admit. The
    /// Euler–Bernoulli section (N = 2) has this accessor only; its moment is component 1.
    constexpr double axial_force()   const requires (N >= 2) { return components_[0]; }

    /// Bending moment M_y about the local y axis, component 1 of the 3D section [F·L].
    constexpr double moment_y()      const requires (N == 6) { return components_[1]; }
    /// Bending moment M_z about the local z axis, component 2 of the 3D section [F·L].
    constexpr double moment_z()      const requires (N == 6) { return components_[2]; }
    /// Shear force V_y in the local y direction, component 3 of the 3D section [F].
    constexpr double shear_force_y() const requires (N == 6) { return components_[3]; }
    /// Shear force V_z in the local z direction, component 4 of the 3D section [F].
    constexpr double shear_force_z() const requires (N == 6) { return components_[4]; }
    /// Torque T about the reference axis, component 5 of the 3D section [F·L].
    constexpr double torque()        const requires (N == 6) { return components_[5]; }

    /// Bending moment M of the 2D Timoshenko section, component 1 [F·L].
    constexpr double moment()        const requires (N == 3) { return components_[1]; }
    /// Shear force V of the 2D Timoshenko section, component 2 [F].
    constexpr double shear_force()   const requires (N == 3) { return components_[2]; }

    /// Zero resultants.
    constexpr BeamResultants() = default;
    /// Trivial destructor.
    constexpr ~BeamResultants() = default;

    /// Copies the resultants.
    constexpr BeamResultants(const BeamResultants&) = default;
    /// Takes the resultants.
    constexpr BeamResultants(BeamResultants&&) noexcept = default;
    /// Copies the resultants.
    constexpr BeamResultants& operator=(const BeamResultants&) = default;
    /// Takes the resultants.
    constexpr BeamResultants& operator=(BeamResultants&&) noexcept = default;

    /// Builds the resultants from their N components in section order.
    /// \param s  one value per component, each convertible to double.
    template <typename... S>
        requires (sizeof...(S) == N && (std::convertible_to<S, double> && ...))
    constexpr BeamResultants(S... s) : components_{ static_cast<double>(s)... } {}
};


/// Resultants of the 3D Timoshenko section: (N, M_y, M_z, V_y, V_z, T).
using TimoshenkoBeamForces3D      = BeamResultants<6>;
/// Resultants of the 2D Timoshenko section: (N, M, V).
using TimoshenkoBeamForces2D      = BeamResultants<3>;
/// Resultants of the 2D Euler–Bernoulli section: (N, M).
using EulerBernoulliBeamForces2D  = BeamResultants<2>;

}  // namespace fall_n::mat


#endif // FALL_N_BEAM_SECTION_FORCES_HH
