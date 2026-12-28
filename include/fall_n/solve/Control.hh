// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Incremental control laws of a nonlinear analysis: the solve::Control concept, LoadControl,
/// DisplacementControl, CustomControl with make_control, and ArcLengthControl with the
/// constraint variants ArcConstraint. A law maps the pseudo-time p to the external force vector
/// and the prescribed displacements. ArcLengthControl is experimental; its corrector follows
/// [Riks1979_IncrementalSnappingBuckling] and [Crisfield1991_NLFEA_Vol1].

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>
#include <petscvec.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::solve {

/// An incremental control law: scheme.apply(p, f_full, f_ext, model) sets the loads and the
/// prescribed displacements of pseudo-time p.
///
/// The concept checks only that the call compiles. Its semantic requirement, not checked, is
/// that apply is absolute: the state it sets depends on p alone, never on earlier calls, so a
/// step can be retried from a checkpoint by calling apply again with any p.
///
/// The arguments are p, the pseudo-time [-], 0 at the start and 1 at the full reference load
/// or target displacement; f_full, the reference external force vector [F], read only; f_ext,
/// the external force vector [F] to fill, which the residual r = f_int − f_ext reads; and
/// model, the Model whose prescribed values the law may change (borrowed).
///
/// \tparam S      control law type
/// \tparam ModelType model type passed by pointer to apply
template <typename S, typename ModelType>
concept Control = requires(S& scheme,
                           double p,
                           petsc::detail::AsUnknowns f_full,
                           petsc::detail::AsUnknowns f_ext,
                           ModelType* model) { scheme.apply(p, f_full, f_ext, model); };

/// Proportional load control, f_ext = p f_full; the default law of NonlinearAnalysis.
struct LoadControl {
    /// Sets f_ext = p f_full; the model is not touched.
    ///
    /// \param p       pseudo-time [-]
    /// \param f_full  reference external force [F], read only
    /// \param f_ext   external force [F], overwritten
    template <typename ModelType>
    void apply(double p,
               petsc::Unknowns f_full,
               petsc::Unknowns f_ext,
               [[maybe_unused]] ModelType*) const
    {
        FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        FALL_N_PETSC_CHECK(VecScale(f_ext, p));
    }
};

/// Displacement control of one or more degrees of freedom, with an optional proportional load.
///
/// At pseudo-time p the law sets
///
///     prescribed value of target i = p · value_i,     f_ext = p · load_scale · f_full.
///
/// The law changes values only, not the section of the DMPlex, so each controlled degree of
/// freedom must have been constrained (Model::fix or Model::prescribe) before Model::setup().
///
/// \code
/// // One degree of freedom: pushover of node 42, DOF 0, to 0.01
/// DisplacementControl dc{{.node = 42, .dof = 0, .value = 0.01}};
///
/// // Two degrees of freedom with half the reference load
/// DisplacementControl dc2{{{.node = 10, .dof = 0, .value = 0.01},
///                          {.node = 11, .dof = 0, .value = 0.01}}, 0.5};
/// \endcode
struct DisplacementControl {
    /// One controlled degree of freedom and the value it reaches at p = 1.
    ///
    /// The fields follow the order of use: the node, its degree of freedom and the value.
    struct Target {
        /// User id of the node, the key of Domain::node(id); 0 by default.
        std::size_t node{0};
        /// Index of the degree of freedom within the node; 0 by default.
        std::size_t dof{0};
        /// Value at p = 1, [L] for a translation, [rad] for a rotation; 0 by default.
        double value{0.0};
    };

    std::vector<Target> targets; ///< controlled degrees of freedom
    double load_scale{0.0};      ///< factor of the proportional load; 0 applies no load [-]

    /// Controls one degree of freedom.
    ///
    /// \param target      degree of freedom and its value at p = 1
    /// \param load_scale  factor of the proportional load [-]; 0, the default, applies no load
    DisplacementControl(Target target, double load_scale = 0.0)
        : targets{target}, load_scale{load_scale}
    {
    }

    /// Controls several degrees of freedom.
    ///
    /// \param dofs        controlled degrees of freedom with their values at p = 1
    /// \param load_scale  factor of the proportional load [-]; 0, the default, applies no load
    DisplacementControl(std::vector<Target> dofs, double load_scale = 0.0)
        : targets{std::move(dofs)}, load_scale{load_scale}
    {
    }

    /// Sets f_ext = p · load_scale · f_full and the prescribed value p · value of every target.
    ///
    /// The values go through Model::queue_prescribed and one Model::flush_prescribed.
    ///
    /// \param p       pseudo-time [-]
    /// \param f_full  reference external force [F], read only
    /// \param f_ext   external force [F], overwritten
    /// \param model   model whose prescribed values change (borrowed)
    /// \throws fall_n::Error of kind usage from Model::queue_prescribed when a target was not
    ///         constrained before Model::setup()
    template <typename ModelType>
    void apply(double p, petsc::Unknowns f_full, petsc::Unknowns f_ext, ModelType* model)
    {
        // Scale the external force; it is zero when load_scale is 0.
        FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        FALL_N_PETSC_CHECK(VecScale(f_ext, p * load_scale));

        // Move each controlled degree of freedom to p times its target.
        for (const auto& [node, dof, target] : targets) {
            model->queue_prescribed(node, dof, p * target);
        }
        model->flush_prescribed();
    }
};

/// Control law given by a callable, called as function(p, f_full, f_ext, model).
///
/// \code
/// auto scheme = make_control([](double p, petsc::Unknowns f_full, petsc::Unknowns f_ext, auto* m) {
///     VecCopy(f_full, f_ext);
///     VecScale(f_ext, std::sqrt(p));
///     m->set_prescribed(42, 0, p * 0.01);
/// });
/// \endcode
///
/// \tparam F callable with signature void(double, petsc::Unknowns, petsc::Unknowns, ModelType*);
///           it should be absolute in p, as the Control concept asks
template <typename F>
struct CustomControl {
    F function; ///< the wrapped control law

    /// Calls function(p, f_full, f_ext, model).
    template <typename ModelType>
    void apply(double p, petsc::Unknowns f_full, petsc::Unknowns f_ext, ModelType* model)
    {
        function(p, f_full, f_ext, model);
    }
};

/// Deduces CustomControl<F> from the callable.
template <typename F>
CustomControl(F) -> CustomControl<F>;

/// Wraps a callable as a CustomControl, storing a decayed copy (or the moved callable).
///
/// \param f  control law callable as void(double p, petsc::Unknowns f_full, petsc::Unknowns f_ext,
///           ModelType* model)
/// \return CustomControl<std::decay_t<F>> holding f
template <typename F>
auto make_control(F&& f)
{
    return CustomControl<std::decay_t<F>>{std::forward<F>(f)};
}

/// Constraint that fixes the load correction δλ in the arc-length corrector of ArcLengthControl
/// and of solve::ArcLength.
///
/// With Δu, Δλ the increments accumulated in the step, δu = δu_r + δλ δu_f the correction,
/// ψ the load weight and f the reference load:
enum class ArcConstraint {
    /// Correction orthogonal to the accumulated increment in the ψ-weighted metric,
    /// Δuᵀ δu + ψ² ‖f‖² Δλ δλ = 0. Deviation from [Riks1979_IncrementalSnappingBuckling]: the
    /// plane is normal to the current accumulated increment instead of to the predictor (the
    /// updated normal-plane form attributed to Ramm).
    normal_plane,
    /// Sphere through the corrected point, ‖Δu + δu‖² + ψ² ‖f‖² (Δλ + δλ)² = Δℓ²
    /// [Crisfield1991_NLFEA_Vol1].
    spherical
};

/// Arc-length data and corrector formulas for load-proportional continuation; experimental.
///
/// The step solves r(u, λ) = f_int(u) − λ f = 0 together with the constraint
/// g = ‖Δu‖² + ψ² Δλ² ‖f‖² − Δℓ² = 0 [Crisfield1991_NLFEA_Vol1]. Each correction combines two
/// solves with K_T,
///
///     K_T δu_r = −r,   K_T δu_f = f,   δu = δu_r + δλ δu_f,
///
/// and compute_delta_lambda returns δλ from the variant of ArcConstraint.
///
/// Known limitations. Experimental in this release. apply sets λ = p on every call, so as a
/// Control the class acts as LoadControl; the arc-length path needs a caller that runs the
/// predictor and the corrector and keeps delta_u and delta_lambda_prev up to date, which this
/// class never writes after allocating delta_u.
struct ArcLengthControl {

    /// Arc length Δℓ of the step in the metric ‖Δu‖² + ψ² ‖f‖² Δλ² [L].
    double delta_ell{1.0};

    /// Weight ψ of the load term [L/F]; ψ = 0 gives the cylindrical constraint on u alone.
    double psi{1.0};

    /// Constraint that fixes δλ in compute_delta_lambda.
    ArcConstraint variant{ArcConstraint::normal_plane};

    /// Load factor λ [-]; apply sets it to p.
    double lambda{0.0};

    /// Accumulated displacement increment Δu of the step, owned; allocated and zeroed at the
    /// first apply, read by predictor_delta_lambda.
    Vec delta_u{nullptr};

    /// Load increment Δλ of the previous converged step [-]; 0 makes the predictor positive.
    double delta_lambda_prev{0.0};

    /// ‖f‖² of the reference load [F²], computed at the first apply.
    double f_ref_sq{0.0};

    /// True until the first apply has run.
    bool first_call{true};

    /// Sets λ = p and f_ext = λ f_full; the first call also stores ‖f‖² and allocates delta_u.
    ///
    /// \param p       pseudo-time, taken as the load factor [-]
    /// \param f_full  reference external force f [F], read only
    /// \param f_ext   external force [F], overwritten
    template <typename ModelType>
    void apply(double p,
               petsc::Unknowns f_full,
               petsc::Unknowns f_ext,
               [[maybe_unused]] ModelType* model)
    {
        if (first_call) {
            // Store ||f||^2 and allocate the accumulated increment.
            FALL_N_PETSC_CHECK(VecDot(f_full, f_full, &f_ref_sq));

            if (!delta_u) {
                FALL_N_PETSC_CHECK(VecDuplicate(f_full, &delta_u));
                FALL_N_PETSC_CHECK(VecSet(delta_u, 0.0));
            }

            lambda = p;
            first_call = false;
        } else {
            // The load factor follows p on every call.
            lambda = p;
        }

        // f_ext = lambda f_full
        FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        FALL_N_PETSC_CHECK(VecScale(f_ext, lambda));
    }

    /// Load correction δλ of one arc-length iteration; the caller forms δu = δu_r + δλ δu_f.
    ///
    /// normal_plane: δλ = −Δuᵀ δu_r / (Δuᵀ δu_f + ψ² Δλ ‖f‖²), and 0 when the denominator is at
    /// most 1e-30 in magnitude. spherical: δλ is a root of a δλ² + b δλ + c = 0 with
    ///
    ///     a = ‖δu_f‖² + ψ² ‖f‖²,   b = 2 (Δu + δu_r)ᵀ δu_f + 2 ψ² Δλ ‖f‖²,
    ///     c = ‖Δu + δu_r‖² + ψ² Δλ² ‖f‖² − Δℓ²
    ///
    /// [Crisfield1991_NLFEA_Vol1]. Deviation from [Crisfield1991_NLFEA_Vol1]: the root of smaller
    /// magnitude is taken instead of the one closer in direction to the previous increment, and
    /// a negative discriminant is set to 0 instead of calling for a shorter step.
    ///
    /// \param delta_u_R           δu_r, solution of K_T δu_r = −r [L]
    /// \param delta_u_f           δu_f, solution of K_T δu_f = f [L]
    /// \param delta_u_accum       Δu accumulated in the step [L]
    /// \param delta_lambda_accum  Δλ accumulated in the step [-]
    /// \return δλ [-]
    /// \pre for spherical, a > 0 (not checked)
    double compute_delta_lambda(petsc::Unknowns delta_u_R,
                                petsc::Unknowns delta_u_f,
                                petsc::Unknowns delta_u_accum,
                                double delta_lambda_accum) const
    {
        double du_f_sq;
        FALL_N_PETSC_CHECK(VecDot(delta_u_f, delta_u_f, &du_f_sq));

        double dlambda_corr = 0.0;

        if (variant == ArcConstraint::normal_plane) {
            // Normal plane: 2 du^T (du_R + dl du_f) + 2 psi^2 Dl dl ||f||^2 = 0, so
            //   dl = -du^T du_R / (du^T du_f + psi^2 Dl ||f||^2).

            double dU_dot_duR, dU_dot_duf;
            FALL_N_PETSC_CHECK(VecDot(delta_u_accum, delta_u_R, &dU_dot_duR));
            FALL_N_PETSC_CHECK(VecDot(delta_u_accum, delta_u_f, &dU_dot_duf));

            double denom = dU_dot_duf + psi * psi * delta_lambda_accum * f_ref_sq;
            if (std::abs(denom) > 1e-30)
                dlambda_corr = -dU_dot_duR / denom;

        } else {
            // Sphere: substituting du = du_R + dl du_f gives a dl^2 + b dl + c = 0 with
            //   a = du_f^T du_f + psi^2 ||f||^2
            //   b = 2 (Du + du_R)^T du_f + 2 psi^2 Dl ||f||^2
            //   c = (Du + du_R)^T (Du + du_R) + psi^2 Dl^2 ||f||^2 - Dell^2

            // v = Du + du_R
            Vec v;
            FALL_N_PETSC_CHECK(VecDuplicate(delta_u_R, &v));
            FALL_N_PETSC_CHECK(VecCopy(delta_u_accum, v));
            FALL_N_PETSC_CHECK(VecAXPY(v, 1.0, delta_u_R));

            double v_dot_v, v_dot_duf;
            FALL_N_PETSC_CHECK(VecDot(v, v, &v_dot_v));
            FALL_N_PETSC_CHECK(VecDot(v, delta_u_f, &v_dot_duf));

            FALL_N_PETSC_CHECK(VecDestroy(&v));

            double a = du_f_sq + psi * psi * f_ref_sq;
            double b = 2.0 * v_dot_duf + 2.0 * psi * psi * delta_lambda_accum * f_ref_sq;
            double c = v_dot_v + psi * psi * delta_lambda_accum * delta_lambda_accum * f_ref_sq -
                       delta_ell * delta_ell;

            double disc = b * b - 4.0 * a * c;
            if (disc < 0.0)
                disc = 0.0;

            double sq = std::sqrt(disc);
            double sol1 = (-b + sq) / (2.0 * a);
            double sol2 = (-b - sq) / (2.0 * a);

            // Root of smaller magnitude: the corrector is expected to be small.
            dlambda_corr = (std::abs(sol1) < std::abs(sol2)) ? sol1 : sol2;
        }

        return dlambda_corr;
    }

    /// Load increment Δλ of the predictor along δu_f at the start of a step.
    ///
    /// The magnitude puts Δu = Δλ δu_f on the constraint, |Δλ| = Δℓ / √(‖δu_f‖² + ψ² ‖f‖²),
    /// and is Δℓ when the radicand is at most 1e-30. The sign is + when delta_lambda_prev is 0;
    /// otherwise it is the sign of delta_uᵀ δu_f (+ for 0), so that the predicted displacement
    /// keeps the direction of the accumulated one, or the sign of delta_lambda_prev when
    /// delta_u is not allocated. The current stiffness parameter of Bergan is not used.
    ///
    /// \param delta_u_f  δu_f, solution of K_T δu_f = f [L]
    /// \return signed predictor Δλ [-]
    double predictor_delta_lambda(petsc::Unknowns delta_u_f) const
    {
        double duf_dot_duf;
        FALL_N_PETSC_CHECK(VecDot(delta_u_f, delta_u_f, &duf_dot_duf));

        // |Dl| from the constraint with Du = Dl du_f:
        //   Dl^2 (||du_f||^2 + psi^2 ||f||^2) = Dell^2
        double denom = duf_dot_duf + psi * psi * f_ref_sq;
        double abs_dlam = (denom > 1e-30) ? delta_ell / std::sqrt(denom) : delta_ell;

        // Sign from the direction of the accumulated increment (positive on the first step).
        double sign = 1.0;
        if (delta_lambda_prev != 0.0) {
            if (delta_u) {
                double dot;
                FALL_N_PETSC_CHECK(VecDot(delta_u, delta_u_f, &dot));
                sign = (dot >= 0.0) ? 1.0 : -1.0;
            } else {
                sign = (delta_lambda_prev > 0.0) ? 1.0 : -1.0;
            }
        }

        return sign * abs_dlam;
    }

    /// Destroys delta_u and sets it to null; safe to call twice.
    void destroy()
    {
        if (delta_u) {
            FALL_N_PETSC_CHECK(VecDestroy(&delta_u));
            delta_u = nullptr;
        }
    }

    /// Destroys delta_u.
    ~ArcLengthControl() { destroy(); }

    // Not copyable: the object owns the PETSc vector delta_u.
    ArcLengthControl(const ArcLengthControl&) = delete;
    ArcLengthControl& operator=(const ArcLengthControl&) = delete;

    /// Takes delta_u from o, which keeps a null vector.
    ArcLengthControl(ArcLengthControl&& o) noexcept
        : delta_ell{o.delta_ell},
          psi{o.psi},
          variant{o.variant},
          lambda{o.lambda},
          delta_u{std::exchange(o.delta_u, nullptr)},
          delta_lambda_prev{o.delta_lambda_prev},
          f_ref_sq{o.f_ref_sq},
          first_call{o.first_call}
    {
    }

    /// Destroys the own delta_u and takes the one of o, which keeps a null vector.
    ArcLengthControl& operator=(ArcLengthControl&& o) noexcept
    {
        if (this != &o) {
            destroy();
            delta_ell = o.delta_ell;
            psi = o.psi;
            variant = o.variant;
            lambda = o.lambda;
            delta_u = std::exchange(o.delta_u, nullptr);
            delta_lambda_prev = o.delta_lambda_prev;
            f_ref_sq = o.f_ref_sq;
            first_call = o.first_call;
        }
        return *this;
    }

    /// Arc length 1, ψ = 1, normal-plane constraint.
    ArcLengthControl() = default;
    /// Sets the arc length, the load weight and the constraint variant.
    ///
    /// \param dell     arc length Δℓ [L]
    /// \param psi_val  load weight ψ [L/F]
    /// \param var      constraint variant
    explicit ArcLengthControl(double dell,
                              double psi_val = 1.0,
                              ArcConstraint var = ArcConstraint::normal_plane)
        : delta_ell{dell}, psi{psi_val}, variant{var}
    {
    }
};

} // namespace fall_n::solve
