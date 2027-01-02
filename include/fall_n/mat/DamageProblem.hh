// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Parts of the finite-strain isotropic damage law of FiniteStrainDamage.hh: the state
/// mat::DamageVariables (κ, d), the driving force mat::PositiveStrainNorm Y = ‖E₊‖, the evolution law
/// mat::ExponentialDamage with d(κ) and g(d), the concepts that constrain each part, and
/// the local problem mat::DamageProblem that updates (κ, d) at one integration point
/// [JirasekBazant2002_InelasticAnalysis].

#include <algorithm>
#include <cmath>
#include <concepts>

#include <Eigen/Dense>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/PointProblem.hh>

namespace fall_n::mat {

/// History variables of the isotropic damage law at one integration point.
///
/// κ has the units of the driving force Y, a strain for PositiveStrainNorm.
struct DamageVariables {
    double kappa{0.0};  ///< history κ, the largest driving force Y reached [-]
    double damage{0.0}; ///< damage d ∈ [0, 1]: 0 intact, 1 fully damaged [-]

    /// Damage d, the value of damage.
    [[nodiscard]] double d() const noexcept { return damage; }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const DamageVariables&) const = default;
};

/// Writes the damage d of s into the damage field of out; κ is not exported.
///
/// \param s    state of one integration point
/// \param out  snapshot that receives d; its other fields are left unchanged
inline void fields(const DamageVariables& s, FieldSnapshot& out)
{
    out.damage = s.damage;
}
static_assert(FieldSource<DamageVariables>);

} // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Trial values of a damage update for the current strain, computed once per DamageProblem context.
struct DamageTrial {
    double driving_force{0.0}; ///< driving force Yₙ₊₁ of the current kinematic state [-]
    double target_kappa{0.0};  ///< trial history κₙ₊₁ = max(κₙ, Yₙ₊₁) [-]
    double target_damage{0.0}; ///< trial damage d(κₙ₊₁) of the evolution law [-]
};

} // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Damage driving force Y = ‖E₊‖, the Frobenius norm of the positive spectral part of E.
///
/// With the spectral decomposition E = Σ_a E_a n_a ⊗ n_a, E₊ = Σ_a ⟨E_a⟩ n_a ⊗ n_a with
/// ⟨x⟩ = max(x, 0), and Y = (Σ_a ⟨E_a⟩²)^½. It is the equivalent strain of Mazars written with
/// the principal Green–Lagrange strains in place of the principal small strains, so only tensile
/// principal strains drive damage. Y is differentiable wherever E₊ ≠ 0, with ∂Y/∂E = E₊ / ‖E₊‖,
/// because ∂(‖E₊‖²)/∂E = 2E₊. Y is convex in E.
///
/// \tparam dim  spatial dimension, models math::Embeddable
template <std::size_t dim>
struct PositiveStrainNorm {
    /// Engineering Voigt vector of N entries, the type of ∂Y/∂γ.
    using gradient_type = typename fall_n::kin::Measures<dim>::voigt_type;

    /// Driving force Y = ‖E₊‖ at E = kin.green_lagrange.
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange only
    /// \return     Y [-]
    [[nodiscard]] double operator()(const fall_n::kin::Measures<dim>& kin) const
    {
        return positive_norm(kin.green_lagrange);
    }

    /// Driving force Y = ‖E₊‖ of a strain object in engineering Voigt form.
    ///
    /// \tparam StrainType  strain type with num_components = voigt_size<dim>() whose components()
    ///                     are in engineering Voigt form, such as Strain<N>
    /// \param k            E in engineering Voigt form [-]
    /// \return             Y [-]
    template <typename StrainType>
        requires(StrainType::num_components == fall_n::math::voigt_size<dim>())
    [[nodiscard]] double operator()(const StrainType& k) const
    {
        fall_n::math::SymmetricTensor2<dim> E;
        E.set_voigt_engineering(k.components());
        return positive_norm(E);
    }

    /// Tensor gradient ∂Y/∂E = E₊ / ‖E₊‖ at E = kin.green_lagrange; zero when ‖E₊‖ ≤ 10⁻¹⁶.
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange only
    /// \return     ∂Y/∂E, a symmetric tensor of unit norm, or zero [-]
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim>
    gradient(const fall_n::kin::Measures<dim>& kin) const
    {
        return gradient(kin.green_lagrange);
    }

    /// Tensor gradient ∂Y/∂E = E₊ / ‖E₊‖ of a strain object; zero when ‖E₊‖ ≤ 10⁻¹⁶.
    ///
    /// \tparam StrainType  strain type as in operator()(const StrainType&)
    /// \param k            E in engineering Voigt form [-]
    /// \return             ∂Y/∂E, a symmetric tensor of unit norm, or zero [-]
    template <typename StrainType>
        requires(StrainType::num_components == fall_n::math::voigt_size<dim>())
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim> gradient(const StrainType& k) const
    {
        fall_n::math::SymmetricTensor2<dim> E;
        E.set_voigt_engineering(k.components());
        return gradient(E);
    }

    /// Gradient ∂Y/∂γ with respect to the engineering Voigt strain, at E = kin.green_lagrange.
    ///
    /// For a shear pair γ_ij = 2E_ij, and dY = (∂Y/∂E) : dE counts E_ij and E_ji, so
    /// ∂Y/∂γ_ij = (∂Y/∂E)_ij: the vector holds the tensor Voigt components of ∂Y/∂E, with no
    /// factor on shears. It is the row the element B matrices of engineering strain expect.
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange only
    /// \return     ∂Y/∂γ [-]
    [[nodiscard]] gradient_type engineering_gradient(const fall_n::kin::Measures<dim>& kin) const
    {
        return gradient(kin.green_lagrange).voigt();
    }

    /// Gradient ∂Y/∂γ of a strain object, as engineering_gradient(kin) describes.
    ///
    /// \tparam StrainType  strain type as in operator()(const StrainType&)
    /// \param k            E in engineering Voigt form [-]
    /// \return             ∂Y/∂γ [-]
    template <typename StrainType>
        requires(StrainType::num_components == fall_n::math::voigt_size<dim>())
    [[nodiscard]] gradient_type engineering_gradient(const StrainType& k) const
    {
        return gradient(k).voigt();
    }

private:
    /// ‖E₊‖ = (Σ_a ⟨E_a⟩²)^½ from the eigenvalues E_a of E [-].
    [[nodiscard]] static double positive_norm(const fall_n::math::SymmetricTensor2<dim>& E)
    {
        const auto spectral = E.eigensystem();
        double sum = 0.0;
        for (std::size_t a = 0; a < dim; ++a) {
            const double eps_pos =
                std::max(0.0, spectral.eigenvalues(static_cast<Eigen::Index>(a)));
            sum += eps_pos * eps_pos;
        }
        return std::sqrt(sum);
    }

    /// Positive part E₊ = Σ_a ⟨E_a⟩ n_a ⊗ n_a from the eigensystem of E [-].
    [[nodiscard]] static fall_n::math::SymmetricTensor2<dim>
    positive_part(const fall_n::math::SymmetricTensor2<dim>& E)
    {
        const auto spectral = E.eigensystem();
        typename fall_n::math::SymmetricTensor2<dim>::matrix_type E_pos =
            fall_n::math::SymmetricTensor2<dim>::matrix_type::Zero();

        for (std::size_t a = 0; a < dim; ++a) {
            const double eps_pos =
                std::max(0.0, spectral.eigenvalues(static_cast<Eigen::Index>(a)));
            if (eps_pos <= 0.0) {
                continue;
            }

            const auto na = spectral.eigenvectors.col(static_cast<Eigen::Index>(a));
            E_pos += eps_pos * (na * na.transpose()).eval();
        }

        return fall_n::math::SymmetricTensor2<dim>{fall_n::math::Tensor2<dim>{E_pos}};
    }

    /// ∂Y/∂E = E₊ / ‖E₊‖ [-].
    ///
    /// Where ‖E₊‖ ≤ 10⁻¹⁶ (no tensile principal strain above round-off) Y is not differentiable,
    /// and the function returns zero, which is a subgradient of the convex Y there.
    [[nodiscard]] static fall_n::math::SymmetricTensor2<dim>
    gradient(const fall_n::math::SymmetricTensor2<dim>& E)
    {
        const auto E_pos = positive_part(E);
        const double norm_pos = positive_norm(E);
        if (norm_pos <= 1.0e-16) {
            return fall_n::math::SymmetricTensor2<dim>::zero();
        }
        return E_pos / norm_pos;
    }
};

/// Driving force of the damage law: a callable that returns the scalar Y for a kin::Measures.
///
/// \tparam DriverPolicy  candidate driver type
/// \tparam dim            spatial dimension of the kin::Measures it reads
template <typename DriverPolicy, std::size_t dim>
concept DamageDriver =
    requires(const DriverPolicy& driving, const fall_n::kin::Measures<dim>& kin) {
        { driving(kin) } -> std::convertible_to<double>;
    };

/// Damage driver that also provides the gradient of Y, which the damage term of the tangent needs.
///
/// The driver provides engineering_gradient(kin), ∂Y/∂γ as an engineering Voigt vector, or
/// gradient(kin), ∂Y/∂E as a SymmetricTensor2. With a driver that is not smooth,
/// FiniteStrainDamage leaves the damage term out of its tangent.
///
/// \tparam DriverPolicy  candidate driver type, models DamageDriver
/// \tparam dim            spatial dimension of the kin::Measures it reads
template <typename DriverPolicy, std::size_t dim>
concept SmoothDamageDriver =
    DamageDriver<DriverPolicy, dim> &&
    (
        requires(const DriverPolicy& driving,
                 const fall_n::kin::Measures<dim>& kin)
        {
            { driving.engineering_gradient(kin) }
                -> std::convertible_to<typename fall_n::kin::Measures<dim>::voigt_type>;
        } ||
        requires(const DriverPolicy& driving,
                 const fall_n::kin::Measures<dim>& kin)
        {
            { driving.gradient(kin) }
                -> std::convertible_to<fall_n::math::SymmetricTensor2<dim>>;
        }
    );

/// Damage driver that reads a strain object k of type K itself, driving(k), on a const
/// driver.
///
/// FiniteStrainDamage passes it the strain object when the driver models it, and
/// reference_measures(E) otherwise.
///
/// \tparam DriverPolicy  candidate driver type
/// \tparam K              strain type
template <typename DriverPolicy, typename K>
concept StrainDamageDriver = requires(const DriverPolicy& driving, const K& k) { driving(k); };

/// Damage driver that gives ∂Y/∂γ, the gradient of the driving force with respect to the
/// engineering strain, at x through engineering_gradient(x), on a const driver.
///
/// FiniteStrainDamage reads it at a strain object and at a kin::Measures.
///
/// \tparam DriverPolicy  candidate driver type
/// \tparam X              argument type: a strain type or a kin::Measures
template <typename DriverPolicy, typename X>
concept VoigtGradientDriver =
    requires(const DriverPolicy& driving, const X& x) { driving.engineering_gradient(x); };

/// Damage driver that gives ∂Y/∂E, the gradient of the driving force with respect to the
/// Green-Lagrange strain, at x through gradient(x), on a const driver.
///
/// FiniteStrainDamage reads it at a kin::Measures when the driver is no VoigtGradientDriver.
///
/// \tparam DriverPolicy  candidate driver type
/// \tparam X              argument type, a kin::Measures
template <typename DriverPolicy, typename X>
concept TensorGradientDriver =
    requires(const DriverPolicy& driving, const X& x) { driving.gradient(x); };

/// Constants of ExponentialDamage, in the units of the driving force (strain for
/// PositiveStrainNorm).
///
/// The fields follow the order of use: the threshold, the softening scale and the residual
/// stiffness. The defaults are not calibrated to a material. κ₀ = 10⁻⁴ is of the order of the
/// tensile cracking strain f_t/E of normal-strength concrete, and r = 10⁻⁸ keeps g(d) > 0, and
/// with it a nonsingular tangent, at d = 1.
struct DamageParameters {
    /// Damage threshold κ₀ [-]; 10⁻⁴ by default.
    double kappa0{1.0e-4};
    /// Softening scale κ_f > 0 [-]; 5·10⁻³ by default. damage() and damage_derivative() use
    /// max(κ_f, 10⁻¹⁶).
    double kappa_f{5.0e-3};
    /// Residual stiffness ratio r in [0, 1] [-]; 10⁻⁸ by default.
    double residual{1.0e-8};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const DamageParameters&) const = default;
};

/// Exponential damage evolution d(κ) with a quadratic degradation function g(d).
///
///     d(κ) = 0 for κ ≤ κ₀,   d(κ) = 1 − exp(−(κ − κ₀)/κ_f) for κ > κ₀
///     g(d) = r + (1 − r)(1 − d)²
///
/// κ₀ is the damage threshold and κ_f the softening scale, both in the units of the driving
/// force (strain for PositiveStrainNorm); r is the residual stiffness ratio [-]. d is continuous
/// at κ₀ with right slope 1/κ_f and tends to 1 as κ → ∞, where g → r keeps the stiffness positive
/// for r > 0. For a stress S₀ linear in E and Y equal to the axial strain of a uniaxial test, the
/// stress g(d) S₀ peaks at κ = max(κ₀, κ_f/2) (for r → 0), so κ₀ marks the onset of damage and
/// not necessarily the peak stress.
///
/// Deviation from the isotropic damage models of [JirasekBazant2002_InelasticAnalysis], which
/// degrade the stress by 1 − d: the law degrades it by g(d), the quadratic degradation of
/// phase-field fracture models, so the fraction of stiffness lost is 1 − g(d) and not d.
///
/// Known limitation: the law has no regularization (no crack band, no nonlocal averaging), so
/// softening localizes in one element and the dissipated energy depends on the mesh
/// [BazantOh1983_CrackBandConcrete] [PijaudierCabotBazant1987_NonlocalDamage].
class ExponentialDamage {
public:
    /// Evolution with the defaults of DamageParameters.
    constexpr ExponentialDamage() noexcept = default;

    /// Evolution with threshold κ₀, softening scale κ_f and residual stiffness ratio r, for
    /// example ExponentialDamage{{.kappa0 = 0.02, .kappa_f = 0.05}}.
    ///
    /// \param parameters  κ₀, κ_f and r
    /// \pre κ_f > 0 and 0 ≤ r ≤ 1 (not checked)
    constexpr explicit ExponentialDamage(const DamageParameters& parameters) noexcept
        : kappa0_{parameters.kappa0},
          kappa_f_{parameters.kappa_f},
          residual_stiffness_{parameters.residual}
    {
    }

    /// Damage threshold κ₀ [-].
    [[nodiscard]] constexpr double threshold() const noexcept { return kappa0_; }

    /// Softening scale κ_f as given to the constructor [-].
    [[nodiscard]] constexpr double softening_scale() const noexcept { return kappa_f_; }

    /// Residual stiffness ratio r [-].
    [[nodiscard]] constexpr double residual_stiffness() const noexcept
    {
        return residual_stiffness_;
    }

    /// Damage d(κ), clamped to [0, 1].
    ///
    /// \param kappa  history κ [-]
    /// \return       d [-]
    [[nodiscard]] double damage(double kappa) const noexcept
    {
        if (kappa <= kappa0_) {
            return 0.0;
        }

        const double scale = std::max(kappa_f_, 1.0e-16);
        const double d = 1.0 - std::exp(-(kappa - kappa0_) / scale);
        return std::clamp(d, 0.0, 1.0);
    }

    /// Degradation g(d) = r + (1 − r)(1 − d)², with d first clamped to [0, 1].
    ///
    /// \param damage  damage d [-]
    /// \return        g, in [r, 1] for 0 ≤ r ≤ 1 [-]
    [[nodiscard]] double degradation(double damage) const noexcept
    {
        const double d = std::clamp(damage, 0.0, 1.0);
        const double one_minus_d = 1.0 - d;
        return residual_stiffness_ + (1.0 - residual_stiffness_) * one_minus_d * one_minus_d;
    }

    /// Derivative d′(κ) = exp(−(κ − κ₀)/κ_f) / κ_f for κ > κ₀, and 0 for κ ≤ κ₀ (the left
    /// derivative at κ₀).
    ///
    /// \param kappa  history κ [-]
    /// \return       dd/dκ [-]
    [[nodiscard]] double damage_derivative(double kappa) const noexcept
    {
        if (kappa <= kappa0_) {
            return 0.0;
        }

        const double scale = std::max(kappa_f_, 1.0e-16);
        return std::exp(-(kappa - kappa0_) / scale) / scale;
    }

    /// Derivative g′(d) = −2(1 − r)(1 − d), with d first clamped to [0, 1].
    ///
    /// \param damage  damage d [-]
    /// \return        dg/dd [-]
    [[nodiscard]] double degradation_derivative(double damage) const noexcept
    {
        const double d = std::clamp(damage, 0.0, 1.0);
        return -2.0 * (1.0 - residual_stiffness_) * (1.0 - d);
    }

private:
    double kappa0_{1.0e-4};             ///< threshold κ₀ [-]
    double kappa_f_{5.0e-3};            ///< softening scale κ_f [-]
    double residual_stiffness_{1.0e-8}; ///< residual stiffness ratio r [-]
};

/// Damage evolution law: the threshold κ₀, the damage d(κ) and the degradation g(d).
///
/// \tparam Evolution  candidate evolution type
template <typename Evolution>
concept DamageEvolution = requires(const Evolution& evolution, double kappa, double damage) {
    { evolution.threshold() } -> std::convertible_to<double>;
    { evolution.damage(kappa) } -> std::convertible_to<double>;
    { evolution.degradation(damage) } -> std::convertible_to<double>;
};

/// Damage evolution law that also provides d′(κ) and g′(d), which the damage term of the tangent
/// and the analytic Jacobian of DamageProblem need.
///
/// \tparam Evolution  candidate evolution type, models DamageEvolution
template <typename Evolution>
concept SmoothEvolution = DamageEvolution<Evolution> &&
                          requires(const Evolution& evolution, double kappa, double damage) {
                              { evolution.damage_derivative(kappa) } -> std::convertible_to<double>;
                              {
                                  evolution.degradation_derivative(damage)
                              } -> std::convertible_to<double>;
                          };

} // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Law that DamageProblem can update.
///
/// A mat::ConstitutiveLaw that reads the kinematic carrier, whose driver() evaluates Y for a
/// kin::Measures, whose evolution() evaluates d(κ), and whose variables have the members kappa
/// and damage.
///
/// \tparam LawType  candidate law type
template <typename LawType>
concept DamageLaw =
    ConstitutiveLaw<LawType> &&
    std::same_as<MeasuresOf<LawType>, fall_n::kin::Measures<LawType::space_type::dim>> &&
    requires(const LawType& relation,
             const VariablesOf<LawType>& alpha,
             const fall_n::kin::Measures<LawType::space_type::dim>& kin) {
        { relation.driver()(kin) } -> std::convertible_to<double>;
        { relation.evolution().damage(alpha.kappa) } -> std::convertible_to<double>;
        { alpha.kappa } -> std::convertible_to<double>;
        { alpha.damage } -> std::convertible_to<double>;
    };

} // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Local problem of the rate-independent damage update at one integration point, solved by
/// ProblemIntegrator.
///
/// From the committed state (κₙ, dₙ) and the kinematic state kinₙ₊₁ the update is
///     κₙ₊₁ = max(κₙ, Y(kinₙ₊₁)),   dₙ₊₁ = d(κₙ₊₁),
/// written for the unknown x = (κ, d) as the residual
///     R₁(x) = κ − max(κₙ, Yₙ₊₁),   R₂(x) = d − d(κ),
/// with the lower triangular Jacobian ∂R/∂x = [[1, 0], [−d′(κ), 1]]. The solution is explicit:
/// initial_guess returns it, so a Newton solver finds R = 0 at its first check. The 2 × 2 form
/// lets the damage law use the interface of laws whose local unknowns are coupled.
///
/// The result carries the stress and tangent of the relation at the updated state, so the
/// tangent includes the damage term of FiniteStrainDamage at a loading point.
struct DamageProblem {
    /// Local unknown x = (κ, d) [-].
    using unknown_type = Eigen::Vector2d;
    /// Residual R(x) = (R₁, R₂) [-].
    using residual_type = Eigen::Vector2d;
    /// Jacobian ∂R/∂x, a 2 × 2 matrix [-].
    using jacobian_type = Eigen::Matrix2d;

    /// Data of one update: kinₙ₊₁, the committed state (κₙ, dₙ) and the trial values of
    /// detail::DamageTrial.
    template <typename LawType>
    using context_type = ProblemContext<LawType, detail::DamageTrial>;

    /// Result of one update: stress, tangent, updated state and whether d grew (mat::Response).
    template <typename LawType>
    using result_type = Response<LawType>;

    /// Context of an update: stores kin and alpha and computes Yₙ₊₁, κₙ₊₁ = max(κₙ, Yₙ₊₁) and
    /// d(κₙ₊₁).
    ///
    /// \param relation  damage law; its driver() and evolution() are read
    /// \param kin       kinematic state kinₙ₊₁ of the point
    /// \param alpha     committed state (κₙ, dₙ)
    /// \return          the context
    template <typename LawType>
        requires detail::DamageLaw<LawType>
    [[nodiscard]] auto make_context(const LawType& relation,
                                    const fall_n::kin::Measures<LawType::space_type::dim>& kin,
                                    const VariablesOf<LawType>& alpha) const
        -> context_type<LawType>
    {
        context_type<LawType> context{};
        context.measures = kin;
        context.committed_variables = alpha;
        context.trial_state.driving_force = relation.driver()(kin);
        context.trial_state.target_kappa =
            std::max(context.committed_variables.kappa, context.trial_state.driving_force);
        context.trial_state.target_damage =
            relation.evolution().damage(context.trial_state.target_kappa);
        return context;
    }

    /// Starting point x₀ = (κₙ₊₁, d(κₙ₊₁)) from the context, which is already the solution.
    template <typename LawType>
    [[nodiscard]] unknown_type initial_guess(const LawType&,
                                             const context_type<LawType>& context) const
    {
        unknown_type guess = unknown_type::Zero();
        guess(0) = context.trial_state.target_kappa;
        guess(1) = context.trial_state.target_damage;
        return guess;
    }

    /// Residual R(x) = (κ − max(κₙ, Yₙ₊₁), d − d(κ)) [-].
    ///
    /// \param relation  damage law; its evolution() gives d(κ)
    /// \param context   context of the update
    /// \param unknown   iterate x = (κ, d)
    /// \return          R(x)
    template <typename LawType>
    [[nodiscard]] residual_type residual(const LawType& relation,
                                         const context_type<LawType>& context,
                                         const unknown_type& unknown) const
    {
        residual_type residual = residual_type::Zero();
        residual(0) = unknown(0) - context.trial_state.target_kappa;
        residual(1) = unknown(1) - relation.evolution().damage(unknown(0));
        return residual;
    }

    /// Jacobian ∂R/∂x = [[1, 0], [−d′(κ), 1]] at the iterate.
    ///
    /// With a SmoothEvolution d′(κ) is the analytic derivative; otherwise it is the central
    /// difference with step h = 10⁻⁸ max(1, |κ|).
    ///
    /// \param relation  damage law; its evolution() gives d(κ) and, if smooth, d′(κ)
    /// \param unknown   iterate x = (κ, d)
    /// \return          ∂R/∂x
    template <typename LawType>
    [[nodiscard]] jacobian_type jacobian(const LawType& relation,
                                         const context_type<LawType>&,
                                         const unknown_type& unknown) const
    {
        jacobian_type jacobian = jacobian_type::Identity();
        if constexpr (SmoothEvolution<typename LawType::evolution_type>) {
            jacobian(1, 0) = -relation.evolution().damage_derivative(unknown(0));
        } else {
            const double h = 1.0e-8 * std::max(1.0, std::abs(unknown(0)));
            const double d_plus = relation.evolution().damage(unknown(0) + h);
            const double d_minus = relation.evolution().damage(unknown(0) - h);
            jacobian(1, 0) = -(d_plus - d_minus) / (2.0 * h);
        }
        return jacobian;
    }

    /// Euclidean norm ‖R‖ of the residual [-], the convergence measure of the local solver.
    [[nodiscard]] double residual_norm(const residual_type& residual) const
    {
        return residual.norm();
    }

    /// Projection of an iterate onto the admissible set κ ≥ 0, 0 ≤ d ≤ 1; the local solver
    /// replaces each corrected iterate by it.
    ///
    /// \param unknown  iterate (κ, d)
    /// \return (max(κ, 0), clamp(d, 0, 1))
    [[nodiscard]] unknown_type project(const unknown_type& unknown) const
    {
        unknown_type projected = unknown;
        projected(0) = std::max(0.0, unknown(0));
        projected(1) = std::clamp(unknown(1), 0.0, 1.0);
        return projected;
    }

    /// True when the trial damage d(κₙ₊₁) exceeds dₙ by more than 10⁻¹⁴, a round-off margin on
    /// d ∈ [0, 1]; the local solve runs only then.
    template <typename LawType>
        requires detail::DamageLaw<LawType>
    [[nodiscard]] bool is_inelastic([[maybe_unused]] const LawType& relation,
                                    const context_type<LawType>& context) const
    {
        return context.trial_state.target_damage > context.committed_variables.damage + 1.0e-14;
    }

    /// Result without damage growth: finalize at the explicit solution x₀, with
    /// inelastic = false.
    ///
    /// κ can grow while d does not (below κ₀, or with d saturated), so the returned state holds
    /// κₙ₊₁ = max(κₙ, Yₙ₊₁) and not κₙ.
    template <typename LawType>
        requires detail::DamageLaw<LawType>
    [[nodiscard]] result_type<LawType> elastic_result(const LawType& relation,
                                                      const context_type<LawType>& context) const
    {
        return finalize(relation, context, initial_guess(relation, context));
    }

    /// Result from the solved unknown x = (κ, d).
    ///
    /// The updated state is κₙ₊₁ = max(κₙ, κ) and dₙ₊₁ = max(dₙ, clamp(d, 0, 1)); the maxima
    /// keep κ and d nondecreasing for any x. The result carries the stress and tangent of the
    /// relation at that state, and inelastic = true when d grew by more than 10⁻¹⁴.
    ///
    /// \param relation  damage law
    /// \param context   context of the update
    /// \param unknown   solution x of the local solver
    /// \return          stress, tangent, updated state and the inelastic flag
    template <typename LawType>
        requires detail::DamageLaw<LawType>
    [[nodiscard]] result_type<LawType> finalize(const LawType& relation,
                                                const context_type<LawType>& context,
                                                const unknown_type& unknown) const
    {
        auto alpha_next = context.committed_variables;
        alpha_next.kappa = std::max(context.committed_variables.kappa, unknown(0));
        alpha_next.damage =
            std::max(context.committed_variables.damage, std::clamp(unknown(1), 0.0, 1.0));

        // The law answers at the measures from the updated variables, which its own update
        // leaves as they are. The result keeps alpha_next and not what the law returns.
        result_type<LawType> result{};
        VariablesOf<LawType> evaluated{};
        TrialDataOf<LawType> unused{};
        LawOutput<LawType> out{result.stress, evaluated, unused, &result.tangent};
        (void)relation.respond(
            LawInput<LawType>{LawCause<typename LawType::space_type>{context.measures}, alpha_next,
                              Absent{}},
            out);
        result.variables = alpha_next;
        result.inelastic = alpha_next.damage > context.committed_variables.damage + 1.0e-14;
        return result;
    }
};

// The damage update projects its iterates onto κ ≥ 0, 0 ≤ d ≤ 1.
static_assert(ProjectedProblem<DamageProblem, DamageProblem::unknown_type>);

} // namespace fall_n::mat
