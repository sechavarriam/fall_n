#ifndef FALL_N_SHELL_RESULTANTS_HH
#define FALL_N_SHELL_RESULTANTS_HH

/// \file
/// ShellResultants<N>, the stress resultants of a Mindlin–Reissner shell per unit length of
/// the mid-surface (membrane forces, moments, transverse shear forces), the work conjugate of
/// ShellStrain [zienkiewicz2], with the alias MindlinReissnerShellResultants. It is the
/// stress_type of ShellSpace and models ConjugateStress.

#include <cstddef>
#include <type_traits>
#include <Eigen/Dense>

namespace fall_n::mat {

/// Stress resultants of a shell at a mid-surface point: N forces and moments per unit length.
///
/// For the Mindlin–Reissner shell (N = 8) the order, shared with ShellStrain, is
/// (N₁₁, N₂₂, N₁₂, M₁₁, M₂₂, M₁₂, Q₁, Q₂): membrane forces N_αβ [F/L], bending and twisting
/// moments M_αβ [F·L/L] and transverse shear forces Q_α [F/L], obtained by integrating the
/// stresses through the thickness [zienkiewicz2]. Component i is the work conjugate of
/// component i of ShellStrain, so the internal work per unit area is
/// N₁₁ ε₁₁ + N₂₂ ε₂₂ + N₁₂ γ₁₂ + M₁₁ κ₁₁ + M₂₂ κ₂₂ + M₁₂ κ₁₂ + Q₁ γ₁₃ + Q₂ γ₂₃.
///
/// \tparam N  number of resultant components (8 for Mindlin–Reissner).
template <std::size_t N>
    requires (N > 0)
class ShellResultants {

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

    /// Membrane force N₁₁, component 0 [F/L]. The named accessors exist for N = 8 only.
    constexpr double membrane_force_11()   const requires (N == 8) { return components_[0]; }
    /// Membrane force N₂₂, component 1 [F/L].
    constexpr double membrane_force_22()   const requires (N == 8) { return components_[1]; }
    /// In-plane shear force N₁₂, component 2 [F/L].
    constexpr double membrane_force_12()   const requires (N == 8) { return components_[2]; }
    /// Bending moment M₁₁, component 3 [F·L/L].
    constexpr double bending_moment_11()   const requires (N == 8) { return components_[3]; }
    /// Bending moment M₂₂, component 4 [F·L/L].
    constexpr double bending_moment_22()   const requires (N == 8) { return components_[4]; }
    /// Twisting moment M₁₂, component 5 [F·L/L].
    constexpr double bending_moment_12()   const requires (N == 8) { return components_[5]; }
    /// Transverse shear force Q₁, component 6 [F/L].
    constexpr double shear_force_1()       const requires (N == 8) { return components_[6]; }
    /// Transverse shear force Q₂, component 7 [F/L].
    constexpr double shear_force_2()       const requires (N == 8) { return components_[7]; }

    /// Zero resultants.
    constexpr ShellResultants() = default;
    /// Trivial destructor.
    constexpr ~ShellResultants() = default;

    /// Copies the resultants.
    constexpr ShellResultants(const ShellResultants&) = default;
    /// Takes the resultants.
    constexpr ShellResultants(ShellResultants&&) noexcept = default;
    /// Copies the resultants.
    constexpr ShellResultants& operator=(const ShellResultants&) = default;
    /// Takes the resultants.
    constexpr ShellResultants& operator=(ShellResultants&&) noexcept = default;

    /// Builds the resultants from their N components in section order.
    /// \param s  one value per component, each convertible to double.
    template <typename... S>
        requires (sizeof...(S) == N && (std::convertible_to<S, double> && ...))
    constexpr ShellResultants(S... s) : components_{ static_cast<double>(s)... } {}
};


/// Resultants of the Mindlin–Reissner shell: three membrane forces, three moments and two
/// transverse shear forces.
using MindlinReissnerShellResultants = ShellResultants<8>;

}  // namespace fall_n::mat


#endif // FALL_N_SHELL_RESULTANTS_HH
