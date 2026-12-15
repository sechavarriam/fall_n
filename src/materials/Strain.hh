#ifndef FN_ABSTRACT_STRAIN
#define FN_ABSTRACT_STRAIN

/// \file
/// Strain<N>, the small strain ε of a continuum point in Voigt notation with engineering shear
/// γ_ij = 2ε_ij [Belytschko2014_NonlinearFEM]. It is the strain_type of every ContinuumSpace and
/// models KinematicMeasure.

#include <concepts>
#include <ranges>

#include "VoigtVector.hh"

namespace fall_n::mat {

/// Small strain ε of a continuum point as N Voigt components [-].
///
/// Normal components are the tensor components ε_ii; shear components are engineering strains
/// γ_ij = 2ε_ij, so that σ · ε in Voigt notation equals σ : ε. Component order is that of
/// VoigtVector. Because of the engineering shear, VoigtVector::matrix() does not return the
/// strain tensor for N > 1 (its off-diagonal entries are γ_ij, not ε_ij).
///
/// \tparam N  number of Voigt components, 1, 3 or 6 (enforced by VoigtVector).
template <std::size_t N> requires(N > 0)
class Strain : public VoigtVector<N> {

  public:
    /// Constructors of VoigtVector: zero, copy, move and one value per component.
    using VoigtVector<N>::VoigtVector;
    /// Number of Voigt components N.
    using VoigtVector<N>::num_components;

    /// Overwrites the N components with an Eigen column vector; same as
    /// VoigtVector::set_components.
    ///
    /// \param s  strain components in Voigt order, shear as engineering strain [-].
    /// \pre s has N rows and one column (checked by Eigen: at compile time for a fixed size,
    ///      by assertion in debug builds otherwise). For N = 1 the base takes a double, so this
    ///      overload compiles only for an argument convertible to double.
    template <typename Derived>
    constexpr void set_strain(const Eigen::MatrixBase<Derived> &s) { VoigtVector<N>::set_components(s); }

    /// Zero strain.
    constexpr  Strain() = default;
    /// Trivial destructor.
    constexpr ~Strain() = default;
};

}  // namespace fall_n::mat


#endif


