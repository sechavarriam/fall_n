#ifndef FALL_N_CAUCHY_STRESS
#define FALL_N_CAUCHY_STRESS

/// \file
/// Stress<N>, the stress σ of a continuum point in Voigt notation [Belytschko2014_NonlinearFEM],
/// the work conjugate of Strain<N>. It is the stress_type of every ContinuumSpace and models
/// ConjugateStress.

# include <array>
# include <concepts>
# include <span>

# include "VoigtVector.hh"



namespace fall_n::mat {

/// Stress σ of a continuum point as N Voigt components [F/L²].
///
/// Shear components are the tensor components σ_ij, so VoigtVector::matrix() returns the
/// symmetric stress tensor. Component order is that of VoigtVector. Which stress measure the
/// components hold (Cauchy σ or second Piola–Kirchhoff S) is fixed by the law and the
/// kinematic formulation that produce it, not by this type.
///
/// \tparam N  number of Voigt components, 1, 3 or 6 (enforced by VoigtVector).
template <std::size_t N> requires(N > 0)
class Stress : public VoigtVector<N> {

    public:
    /// Constructors of VoigtVector: zero, copy, move and one value per component.
    using VoigtVector<N>::VoigtVector;
    /// Number of Voigt components N.
    using VoigtVector<N>::num_components;

    /// Overwrites the N components with an Eigen column vector; same as
    /// VoigtVector::set_components.
    ///
    /// \param s  stress components in Voigt order [F/L²].
    /// \pre s has N rows and one column (checked by Eigen: at compile time for a fixed size,
    ///      by assertion in debug builds otherwise). For N = 1 the base takes a double, so this
    ///      overload compiles only for an argument convertible to double.
    template <typename Derived>
    constexpr void set_stress(const Eigen::MatrixBase<Derived> &s) { VoigtVector<N>::set_components(s); }

    /// Zero stress.
    constexpr  Stress() = default;
    /// Trivial destructor.
    constexpr ~Stress() = default;

};

}  // namespace fall_n::mat



#endif // FALL_N_CAUCHY_STRESS