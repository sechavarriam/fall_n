// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Fiber section of a beam. mat::FiberSection<Space> integrates uniaxial laws over the fibers
/// of a cross-section under the plane-sections hypothesis, giving the axial force, the bending
/// moments and their tangent, and closes shear and torsion with elastic rigidities. mat::Fiber is
/// one fiber, mat::SectionReport the summary of the last evaluation, and mat::FiberSection3D and
/// mat::FiberSection2D the two Timoshenko instantiations. Follows the fiber sections of
/// [Spacone1996_FibreBeamColumnModel] and [Li2013_FiberSectionTimoshenkoElementOpenSees].

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <vector>
#include <iostream>
#include <algorithm>
#include <numeric>

#include <Eigen/Dense>

#include <fall_n/mat/spaces.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n::mat {

/// Position of a fiber in its cross-section, measured from the centroid along the local section
/// axes.
///
/// The fields follow the order of the axes, for example FiberPosition{.y = 0.1, .z = -0.2}. A
/// fiber of a 2D section gives y alone, FiberPosition{.y = 0.1}, and keeps z = 0.
struct FiberPosition {
    /// Coordinate y from the centroid along the local section axis [L]; 0 by default.
    double y{0.0};
    /// Coordinate z from the centroid along the local section axis [L]; 0 by default, the value
    /// of every fiber of a 2D section.
    double z{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const FiberPosition&) const = default;
};

/// One fiber of a cross-section: a tributary area at (y, z) with its own uniaxial law and history.
///
/// y and z are measured from the section centroid along the local section axes. The fiber owns
/// its law: copying a Fiber clones the law together with its history.
struct Fiber {
    double y; ///< Coordinate y from the centroid along the local section axis [L].
    double z; ///< Coordinate z from the centroid along the local section axis [L]; 0 in 2D.
    double A; ///< Tributary area of the fiber [L²].
    FiberRole role{
        FiberRole::unknown}; ///< Role: unconfined or confined concrete, steel, or unknown.

    Material<Uniaxial> material; ///< Uniaxial law with its history, owned and type-erased.

    /// Fiber at a position with area A and uniaxial law mat, for example
    /// Fiber{{.y = 0.1, .z = -0.2}, 4.0e-4, steel} in 3D or Fiber{{.y = 0.1}, 4.0e-4, steel} in
    /// 2D.
    ///
    /// \param position  coordinates y and z from the centroid [L]; z = 0 in 2D
    /// \param A_        tributary area [L²]
    /// \param mat       uniaxial law, moved into the fiber
    /// \param role      role of the fiber (concrete, steel), unknown by default
    Fiber(FiberPosition position,
          double A_,
          Material<Uniaxial> mat,
          FiberRole role = FiberRole::unknown)
        : y{position.y}, z{position.z}, A{A_}, role{role}, material{std::move(mat)}
    {
    }
};

/// Summary of the last section evaluation, for post-processing and diagnostics.
///
/// FiberSection::stress() and FiberSection::tangent() overwrite it on every call; commit() and
/// add_fiber() update num_fibers only. It is the state_type that mat::InelasticLaw requires, while
/// the fiber histories live in the Material of each fiber.
struct SectionReport {
    std::size_t num_fibers{0};  ///< Number of fibers of the section.
    double max_fiber_strain{0}; ///< Largest fiber strain of the last evaluation [-].
    double min_fiber_strain{0}; ///< Smallest fiber strain of the last evaluation [-].
    double axial_force{0};      ///< Axial force N of the last evaluation [F].
    double moment_y{0};         ///< Moment M_y in 3D, the in-plane moment M in 2D [F·L].
    double moment_z{0};         ///< Moment M_z in 3D, zero in 2D [F·L].
};

/// Elastic closure of a fiber section for the shear and torsion that the fibers do not resolve.
///
/// The fields follow the order of use: the shear modulus, the shear correction factors and the
/// torsional constant. The defaults are those of a fiber section without closure.
struct ShearTorsion {
    /// Shear modulus G [F/L²]; 0 by default.
    double G{0.0};
    /// Shear correction factor k_y [-]; 5/6 by default.
    double ky{5.0 / 6.0};
    /// Shear correction factor k_z [-], used in 3D only; 5/6 by default.
    double kz{5.0 / 6.0};
    /// Saint-Venant torsional constant J [L⁴], used in 3D only; 0 by default.
    double J{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const ShearTorsion&) const = default;

    /// Writes into the properties of a beam section those of the closure: the shear modulus, the
    /// shear correction factors and the torsional constant.
    ///
    /// \param beam  properties of the section
    void describe(BeamSnapshot& beam) const noexcept
    {
        beam.shear_modulus = G;
        beam.torsion_constant = J;
        beam.shear_factor_y = ky;
        beam.shear_factor_z = kz;
    }

    /// Writes the shear forces and the torque of a beam section into its resultants:
    /// V_y = k_y G A γ_y, V_z = k_z G A γ_z and T = G J θ' in 3D, V = k_y G A γ in a 2D section
    /// with shear, and nothing in a section without shear. The closure owns these components.
    ///
    /// \param e     generalized strain of the section
    /// \param area  area A of the section [L²]
    /// \param s     resultants of the section
    template <std::size_t N, std::size_t Dim>
        requires(N == 6 || N == 3 || N == 2)
    void complete_stress(const BeamStrain<N, Dim>& e,
                         double area,
                         Eigen::Vector<double, static_cast<int>(N)>& s) const
    {
        if constexpr (N == 6) {
            const double GA = G * area;
            s[3] = ky * GA * e[3];
            s[4] = kz * GA * e[4];
            s[5] = G * J * e[5];
        } else if constexpr (N == 3) {
            const double kGA = ky * G * area;
            s[2] = kGA * e[2];
        }
    }

    /// Writes the shear and torsion rigidities of a beam section into its tangent.
    ///
    /// \param area  area A of the section [L²]
    /// \param D     tangent of the section
    template <class TangentType>
        requires(TangentType::RowsAtCompileTime == 6 || TangentType::RowsAtCompileTime == 3 ||
                 TangentType::RowsAtCompileTime == 2)
    void complete_tangent(double area, TangentType& D) const
    {
        if constexpr (TangentType::RowsAtCompileTime == 6) {
            const double GA = G * area;
            D(3, 3) = ky * GA;
            D(4, 4) = kz * GA;
            D(5, 5) = G * J;
        } else if constexpr (TangentType::RowsAtCompileTime == 3) {
            D(2, 2) = ky * G * area;
        }
    }
};

/// Fiber section: integrates uniaxial fiber laws into the section resultants and their tangent.
///
/// Plane sections remain plane, so the fiber at (y, z) has the strain
///   ε_f = ε₀ − z κ_y + y κ_z = b e,   b = [1, −z, y, 0, 0, 0]   (3D, six components)
///   ε_f = ε₀ + y κ                                             (2D, three or two components)
/// Each fiber law returns σ_f and its tangent E_f = dσ_f/dε_f at ε_f, and the section sums
///   N = Σ σ_f A_f,   M_y = −Σ σ_f z_f A_f,   M_z = Σ σ_f y_f A_f,   D = Σ E_f A_f bᵀb
/// [Spacone1996_FibreBeamColumnModel], with M = Σ σ_f y_f A_f in 2D. The fibers do not resolve
/// shear or torsion, which close elastically on the remaining components:
/// V_y = k_y G A γ_y, V_z = k_z G A γ_z and T = G J θ' in 3D, V = k_y G A γ in 2D, with
/// A = Σ A_f. The two-component space has no shear component.
///
/// stress() and tangent() evaluate trial responses of the fibers from their committed histories
/// and leave the histories unchanged; commit() advances every fiber history to a section strain.
/// Each call integrates all fibers. stress() and tangent() overwrite the SectionReport and
/// fiber_field_snapshot() overwrites the fiber buffer; both are mutable members written by const
/// methods, so concurrent calls on one object are not safe.
///
/// \tparam Space  beam constitutive space mat::BeamSpace<N, Dim>: mat::Timoshenko3D (N = 6),
///                     mat::Timoshenko2D (N = 3) or mat::EulerBernoulli2D (N = 2). The fiber
///                     strain above holds for these three spaces only, and no other is accepted.
template <typename Space>
    requires(std::same_as<Space, Timoshenko3D> || std::same_as<Space, Timoshenko2D> ||
             std::same_as<Space, EulerBernoulli2D>)
class FiberSection {

public:
    /// Constitutive space of the section, the template argument.
    using space_type = Space;
    /// Generalized strain e of the section, Space::strain_type.
    using strain_type = typename Space::strain_type;
    /// Section resultants s, Space::stress_type.
    using stress_type = typename Space::stress_type;
    /// N × N section tangent D.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
    /// Summary that state() returns, SectionReport.
    using state_type = SectionReport;

    /// Number N of generalized strain components: 6, 3 or 2.
    static constexpr std::size_t num_components = strain_type::num_components;
    /// Spatial dimension Dim of the beam: 3 or 2.
    static constexpr std::size_t dim = strain_type::dim;

private:
    /// Fibers of the section, each owning its uniaxial law and history.
    std::vector<Fiber> fibers_;

    /// Shear modulus G of the elastic shear and torsion closure [F/L²].
    double G_{0.0};
    /// Shear correction factor k_y [-]; in 2D the single factor k.
    double ky_{5.0 / 6.0};
    /// Shear correction factor k_z [-], used in 3D only.
    double kz_{5.0 / 6.0};
    /// Saint-Venant torsional constant J [L⁴], used in 3D only.
    double J_{0.0};
    /// Total fiber area A = Σ A_f [L²], the area of the shear closure.
    double A_total_{0.0};
    /// Initial axial rigidity EA = Σ E_f A_f [F], with E_f from initial_axial_rigidity().
    double EA_{0.0};

    /// Summary of the last evaluation, written by the const evaluations.
    mutable SectionReport state_;
    /// Buffer behind the span that fiber_field_snapshot() returns.
    mutable std::vector<FiberSample> fiber_field_cache_;

    /// Initial axial rigidity E_f A_f of one fiber, with E_f the tangent of its law at the
    /// virgin point [F]. A fiber that enters with history keeps its virgin E_f.
    static double initial_axial_rigidity(const Fiber& fiber)
    {
        return fiber.material.tangent()(0, 0) * fiber.A;
    }

    /// Strain of the fiber at (y, z) under plane sections.
    ///
    /// ε_f = e[0] − z e[1] + y e[2] for N = 6 and ε_f = e[0] + y e[1] otherwise.
    ///
    /// \param e  section generalized strain
    /// \param y  fiber coordinate y [L]
    /// \param z  fiber coordinate z [L], unused unless N = 6
    /// \return   fiber strain ε_f [-]
    static double fiber_strain(const strain_type& e, double y, double z)
    {
        if constexpr (num_components == 6) {
            return e[0] - z * e[1] + y * e[2];
        } else if constexpr (num_components == 3) {
            return e[0] + y * e[1];
        } else {
            // Two components (Euler–Bernoulli): ε_f = ε₀ + y κ.
            return e[0] + y * e[1];
        }
    }

    /// Adds to D the term E_f A_f bᵀb of one fiber.
    ///
    /// D_ij = Σ E_f (∂ε_f/∂e_i)(∂ε_f/∂e_j) A_f, with b = ∂ε_f/∂e = [1, −z, y, 0, 0, 0] in 3D,
    /// [1, y, 0] in 2D and [1, y] for two components.
    ///
    /// \param fiber  the fiber, whose position and area enter
    /// \param Et     tangent modulus E_f of the fiber [F/L²]
    /// \param D      section tangent, updated in place
    static void add_fiber_tangent(const Fiber& fiber, double Et, tangent_type& D)
    {
        const double A = fiber.A;
        const double y = fiber.y;
        const double z = fiber.z;
        if constexpr (num_components == 6) {
            double EtA = Et * A;
            double EtAz = Et * A * z;
            double EtAy = Et * A * y;

            D(0, 0) += EtA;       // Σ Et·A
            D(0, 1) += -EtAz;     // Σ Et·(-z)·A
            D(0, 2) += EtAy;      // Σ Et·y·A
            D(1, 0) += -EtAz;     // symmetric
            D(1, 1) += EtAz * z;  // Σ Et·z²·A
            D(1, 2) += -EtAy * z; // Σ Et·(-yz)·A
            D(2, 0) += EtAy;      // symmetric
            D(2, 1) += -EtAy * z; // symmetric
            D(2, 2) += EtAy * y;  // Σ Et·y²·A
        } else {
            double EtA = Et * A;
            double EtAy = Et * A * y;

            D(0, 0) += EtA;      // Σ Et·A
            D(0, 1) += EtAy;     // Σ Et·y·A
            D(1, 0) += EtAy;     // symmetric
            D(1, 1) += EtAy * y; // Σ Et·y²·A
        }
    }

    /// Writes into D the elastic shear and torsion closure. The two-component space has none.
    ///
    /// \param D  section tangent, updated in place
    void add_closure_tangent(tangent_type& D) const
    {
        if constexpr (num_components == 6) {
            const double GA = G_ * A_total_;
            D(3, 3) = ky_ * GA;
            D(4, 4) = kz_ * GA;
            D(5, 5) = G_ * J_;
        } else if constexpr (num_components == 3) {
            D(2, 2) = ky_ * G_ * A_total_;
        }
    }

    /// Integrates all fibers at the section strain e into the resultants and the tangent.
    ///
    /// For each fiber: ε_f from e, then σ_f and E_f from the fiber law (const calls, trial
    /// responses), then the contributions A_f σ_f b and A_f E_f bᵀb. Adds the elastic shear and
    /// torsion terms and overwrites state_.
    ///
    /// \param e       section generalized strain
    /// \param forces  output: section resultants s
    /// \param D       output: section tangent, zeroed first
    void integrate_fibers(const strain_type& e, stress_type& forces, tangent_type& D) const
    {
        Eigen::Vector<double, num_components> f = Eigen::Vector<double, num_components>::Zero();
        D.setZero();

        // Start values of the strain extremes; with no fibers they stay in the report.
        double max_eps = -1e30;
        double min_eps = 1e30;

        for (const auto& fiber : fibers_) {
            double eps_f = fiber_strain(e, fiber.y, fiber.z);
            max_eps = std::max(max_eps, eps_f);
            min_eps = std::min(min_eps, eps_f);

            // Uniaxial strain object for the fiber law.
            Strain<1> strain_1d;
            strain_1d.set_components(eps_f);

            // Fiber stress σ_f, a scalar for Stress<1>.
            Stress<1> stress_1d = fiber.material.stress(strain_1d);
            double sig_f = stress_1d.components();

            // Fiber tangent modulus E_f.
            auto Et_mat = fiber.material.tangent(strain_1d);
            double Et = Et_mat(0, 0);

            double A = fiber.A;
            double y = fiber.y;
            double z = fiber.z;

            // Resultants N, M_y, M_z (3D) or N, M (2D); shear and torsion are added after the loop.
            if constexpr (num_components == 6) {
                f[0] += sig_f * A;      // N
                f[1] += -sig_f * z * A; // M_y  = Σ σ·(-z)·A
                f[2] += sig_f * y * A;  // M_z  = Σ σ·y·A
            } else if constexpr (num_components == 3) {
                f[0] += sig_f * A;     // N
                f[1] += sig_f * y * A; // M  = Σ σ·y·A
            } else {
                f[0] += sig_f * A;     // N
                f[1] += sig_f * y * A; // M
            }

            add_fiber_tangent(fiber, Et, D);
        }

        // Elastic shear and torsion closure.
        if constexpr (num_components == 6) {
            double GA = G_ * A_total_;
            f[3] = ky_ * GA * e[3]; // V_y = k_y·GA·γ_y
            f[4] = kz_ * GA * e[4]; // V_z = k_z·GA·γ_z
            f[5] = G_ * J_ * e[5];  // T   = GJ·θ'
        } else if constexpr (num_components == 3) {
            double kGA = ky_ * G_ * A_total_;
            f[2] = kGA * e[2]; // V = k·GA·γ
        }
        // Two components (Euler–Bernoulli): no shear component.
        add_closure_tangent(D);

        forces.set_components(f);

        // Section summary of this evaluation.
        state_.num_fibers = fibers_.size();
        state_.max_fiber_strain = max_eps;
        state_.min_fiber_strain = min_eps;
        state_.axial_force = f[0];
        if constexpr (num_components == 6) {
            state_.moment_y = f[1];
            state_.moment_z = f[2];
        } else {
            state_.moment_y = f[1];
            state_.moment_z = 0.0;
        }
    }

public:
    /// Section resultants s(e) from the trial responses of all fibers.
    ///
    /// Overwrites the SectionReport.
    ///
    /// \param e  section generalized strain
    /// \return   resultants s, in the component order of stress_type
    [[nodiscard]] stress_type stress(const strain_type& e) const
    {
        stress_type forces;
        tangent_type D;
        integrate_fibers(e, forces, D);
        return forces;
    }

    /// Section tangent D(e) = ∂s/∂e from the trial tangents of all fibers.
    ///
    /// Rows and columns follow the component order of strain_type (mat::BeamStrain): in 3D
    /// (ε, κ_y, κ_z, γ_y, γ_z, θ'), so D(1, 1) = ∂M_y/∂κ_y, and in 2D (ε, κ, γ) or (ε, κ), so
    /// D(1, 1) = ∂M/∂κ. The section has no named accessor for its rigidities.
    /// Overwrites the SectionReport.
    ///
    /// \param e  section generalized strain
    /// \return   N × N section tangent
    [[nodiscard]] tangent_type tangent(const strain_type& e) const
    {
        stress_type forces;
        tangent_type D;
        integrate_fibers(e, forces, D);
        return D;
    }

    /// Section tangent before any history, D₀ = Σ E_f A_f bᵀb with the elastic closure, where E_f
    /// is the tangent of the law of fiber f at its virgin point.
    ///
    /// mat::initial_tangent reads it, because the section keeps its history in the fibers. The
    /// committed histories do not enter, and the SectionReport is left alone. The components
    /// are in the order of tangent(e), so D₀(1, 1) = Σ E_f A_f z_f² is EI_y in 3D.
    ///
    /// \return   N × N section tangent at zero strain
    [[nodiscard]] tangent_type initial_tangent() const
    {
        tangent_type D = tangent_type::Zero();
        for (const auto& fiber : fibers_) {
            add_fiber_tangent(fiber, fiber.material.tangent()(0, 0), D);
        }
        add_closure_tangent(D);
        return D;
    }

    /// Commits the fiber strains of the section strain e to every fiber.
    ///
    /// Called once the global iteration has converged. Each fiber law then commits its internal
    /// variables (reversal points, plastic strains, damage) at ε_f(e). Only num_fibers of the
    /// SectionReport is updated.
    ///
    /// \param e  converged section generalized strain
    void commit(const strain_type& e)
    {
        for (auto& fiber : fibers_) {
            double eps_f = fiber_strain(e, fiber.y, fiber.z);
            Strain<1> strain_1d;
            strain_1d.set_components(eps_f);
            fiber.material.commit(strain_1d);
        }

        state_.num_fibers = fibers_.size();
    }

    /// Summary of the last evaluation, the state that mat::InelasticLaw requires.
    [[nodiscard]] const state_type& state() const { return state_; }

    /// Number of fibers.
    [[nodiscard]] std::size_t num_fibers() const noexcept { return fibers_.size(); }
    /// Total fiber area A = Σ A_f [L²].
    [[nodiscard]] double total_area() const noexcept { return A_total_; }
    /// Total fiber area A = Σ A_f [L²], the name that section snapshots read.
    [[nodiscard]] double area() const noexcept { return A_total_; }
    /// Axial modulus of the uncracked elastic section, E = EA/A = Σ E_f A_f / Σ A_f [F/L²]; zero
    /// without fibers.
    ///
    /// E_f is the tangent at zero strain of the law of fiber f when the fiber enters the section,
    /// so E does not change with the fiber histories. It satisfies N = E A ε₀ for a uniform
    /// elastic strain ε₀, and E ε is the elastic stress estimate that section snapshots export.
    /// In a section of several materials E is the modulus of none of them, and E/(2G) − 1 is not
    /// a Poisson's ratio.
    [[nodiscard]] double young_modulus() const noexcept
    {
        return A_total_ > 0.0 ? EA_ / A_total_ : 0.0;
    }
    /// Shear modulus G of the elastic shear and torsion closure [F/L²].
    [[nodiscard]] double shear_modulus() const noexcept { return G_; }
    /// Shear correction factor k_y of the closure V_y = k_y G A γ_y [-]; the single factor k in 2D.
    [[nodiscard]] double shear_correction_y() const noexcept { return ky_; }
    /// Shear correction factor k_z of the closure V_z = k_z G A γ_z [-]; the single factor k in 2D.
    [[nodiscard]] double shear_correction_z() const noexcept { return kz_; }
    /// Saint-Venant torsional constant J [L⁴].
    [[nodiscard]] double torsional_constant() const noexcept { return J_; }

    /// Fibers of the section, read-only: add_fiber() is the way to add one, so that the area and
    /// the axial rigidity stay the sums over the fibers.
    [[nodiscard]] const std::vector<Fiber>& fibers() const noexcept { return fibers_; }

    /// Strain, stress, tangent and internal fields of every fiber at the section strain e.
    ///
    /// The values are trial responses from the committed histories, which stay unchanged.
    ///
    /// \param e  section generalized strain
    /// \return   one FiberSample per fiber, in fiber order; the span views an internal buffer
    ///           and stays valid until the next call or until the section is modified or destroyed
    [[nodiscard]] std::span<const FiberSample> fiber_field_snapshot(const strain_type& e) const
    {
        if (fiber_field_cache_.size() != fibers_.size()) {
            fiber_field_cache_.resize(fibers_.size());
        }

        for (std::size_t i = 0; i < fibers_.size(); ++i) {
            const auto& fiber = fibers_[i];
            const double eps_f = fiber_strain(e, fiber.y, fiber.z);

            Strain<1> strain_1d;
            strain_1d.set_components(eps_f);
            const auto stress_1d = fiber.material.stress(strain_1d);
            const auto tangent_1d = fiber.material.tangent(strain_1d);

            fiber_field_cache_[i] = FiberSample{
                .fiber_index = i,
                .y = fiber.y,
                .z = fiber.z,
                .area = fiber.A,
                .role = fiber.role,
                .strain_xx = eps_f,
                .stress_xx = stress_1d.components(),
                .tangent_xx = tangent_1d(0, 0),
                .fields = fiber.material.field_snapshot(),
            };
        }
        return fiber_field_cache_;
    }

    /// Appends a fiber and adds its area and its initial axial rigidity to those of the section.
    ///
    /// \param fiber  fiber to append, moved into the section
    void add_fiber(Fiber fiber)
    {
        A_total_ += fiber.A;
        EA_ += initial_axial_rigidity(fiber);
        fibers_.push_back(std::move(fiber));
        state_.num_fibers = fibers_.size();
    }

    /// 3D section from its fibers and the elastic shear and torsion closure.
    ///
    /// \param closure  G, k_y, k_z and J of the closure
    /// \param fibers   fibers of the section, moved in; their areas sum to A
    FiberSection(const ShearTorsion& closure, std::vector<Fiber> fibers)
        : fibers_{std::move(fibers)}, G_{closure.G}, ky_{closure.ky}, kz_{closure.kz}, J_{closure.J}
    {
        for (const auto& f : fibers_) {
            A_total_ += f.A;
            EA_ += initial_axial_rigidity(f);
        }
        state_.num_fibers = fibers_.size();
    }

    /// 2D section with a single shear correction factor and no torsion (k_y = k_z = k, J = 0).
    ///
    /// \param G       shear modulus [F/L²]
    /// \param k       shear correction factor [-]
    /// \param fibers  fibers of the section, moved in; their areas sum to A
    FiberSection(double G, double k, std::vector<Fiber> fibers)
        : fibers_{std::move(fibers)}, G_{G}, ky_{k}, kz_{k}, J_{0.0}
    {
        for (const auto& f : fibers_) {
            A_total_ += f.A;
            EA_ += initial_axial_rigidity(f);
        }
        state_.num_fibers = fibers_.size();
    }

    /// Section with no fibers, to be filled with add_fiber().
    ///
    /// \param closure  G, k_y, k_z and J of the closure
    explicit FiberSection(const ShearTorsion& closure)
        : G_{closure.G}, ky_{closure.ky}, kz_{closure.kz}, J_{closure.J}
    {
    }

    /// Section with no fibers, G = J = 0 and k_y = k_z = 5/6.
    FiberSection() = default;
    /// Destructor.
    ~FiberSection() = default;

    /// Copy. Each Material clones its law and history, so the copy owns independent fiber
    /// histories, as every integration point of an element needs.
    FiberSection(const FiberSection&) = default;
    /// Move.
    FiberSection(FiberSection&&) noexcept = default;
    /// Copy assignment, with the same deep copy of the fibers.
    FiberSection& operator=(const FiberSection&) = default;
    /// Move assignment.
    FiberSection& operator=(FiberSection&&) noexcept = default;

    /// Writes the section properties and the position and area of every fiber to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_section_properties(std::ostream& os = std::cout) const
    {
        os << "=== Fiber Section ===" << std::endl;
        os << "Number of fibers: " << fibers_.size() << std::endl;
        os << "Total area:       " << A_total_ << std::endl;
        os << "G  = " << G_ << std::endl;
        os << "ky = " << ky_ << ",  kz = " << kz_ << std::endl;
        os << "J  = " << J_ << std::endl;
        os << std::endl;
        os << "Fibers (y, z, A):" << std::endl;
        for (std::size_t i = 0; i < fibers_.size(); ++i) {
            const auto& f = fibers_[i];
            os << "  [" << i << "] y=" << f.y << " z=" << f.z << " A=" << f.A << std::endl;
        }
    }
};

/// Fiber section of a 3D Timoshenko beam, six generalized strains.
using FiberSection3D = FiberSection<Timoshenko3D>;
/// Fiber section of a 2D Timoshenko beam, three generalized strains.
using FiberSection2D = FiberSection<Timoshenko2D>;

// Compile-time checks that both instantiations model mat::Law and mat::InelasticLaw.

static_assert(Law<FiberSection3D>, "FiberSection3D must satisfy Law");

static_assert(InelasticLaw<FiberSection3D>, "FiberSection3D must satisfy InelasticLaw");

static_assert(Law<FiberSection2D>, "FiberSection2D must satisfy Law");

static_assert(InelasticLaw<FiberSection2D>, "FiberSection2D must satisfy InelasticLaw");

} // namespace fall_n::mat
