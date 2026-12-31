// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::BeamBridge, the macro side of a two-scale (FE²) coupling on a beam model: it reads the
/// section kinematics that drive the local models (downscaling) and injects their homogenized
/// section law into the beam sections (homogenization); fe2::BlockSpan is the part of an element
/// that a local block takes, and fe2::LawSharing a beam whose section can answer in part with its
/// own law. Generalized strains in the convention of fe2::SectionKinematics,
/// Timoshenko kinematics [Timoshenko1921], FE² [FeyelChaboche2000_FE2].

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <mpi.h>

#include <fall_n/Error.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/detail/moment_feedback.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>

namespace fall_n::fe2 {

/// Part of a beam element that a local block takes, as the stations of its two faces.
///
/// The default is the whole element. A shorter span places the block on the part of the element
/// between the two stations, for instance on the end section of an element with several
/// section points.
struct BlockSpan {
    /// Station ξ of face A [-], in [−1, 1); −1, the first end of the element, by default.
    double xi_a{-1.0};
    /// Station ξ of face B [-], in (xi_a, 1]; +1, the second end of the element, by default.
    double xi_b{+1.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const BlockSpan&) const = default;
};

/// Beam whose section can answer in part with its own law while a homogenized response is imposed
/// on it, which Upscaling::moments needs.
///
/// override_law_share(gp, G) sets the share G of the law (elem::ImposedResponse::law_share), and
/// section_at(gp, e).tangent() gives the tangent of the virgin section. elem::Beam and
/// elem::TimoshenkoBeam with the space mat::Timoshenko3D model it.
///
/// \tparam Beam  beam element type
template <typename Beam>
concept LawSharing = requires(Beam& beam,
                              std::size_t gp,
                              const mat::Timoshenko3D::strain_type& strain,
                              const Eigen::Matrix<double, 6, 6>& share) {
    beam.override_law_share(gp, share);
    { beam.section_at(gp, strain).tangent() } -> std::convertible_to<Eigen::Matrix<double, 6, 6>>;
};

/// Bridge between a macro beam model and the local models of its sites.
///
/// Downscaling reads, for an element, the section states of the two faces of its block
/// (extract_ends, at the ends of the element unless set_span gave another span), of
/// any stations (extract_profile) or of one section point (extract). Homogenization injects the
/// affine section law of a SectionResponse,
///   s(e) = forces + tangent (e − strain_ref),
/// into the section of the site, where it replaces the law of that section until clear. Each
/// generalized strain e and its resultants s pair as the power sᵀė, in the component order
/// [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′] and [N, M_y, M_z, V_y, V_z, T].
///
/// On a model divided among several ranks an element is named by its place in the whole model
/// (Model::global_element_index). find_site and owners are then called on every rank, the
/// extractions on the rank that has the element, and inject and clear do nothing on the others.
///
/// On a model that stores its beams by value both template arguments deduce from the model,
/// and on a model of type-erased elements the beam type is written out:
///
/// \code
/// fe2::BeamBridge bridge{model};  // fe2::BeamBridge<decltype(model), element_type>
/// fe2::BeamBridge<FrameModel<3>, elem::Beam<mat::Timoshenko3D, 3>> frame_bridge{frame};
/// \endcode
///
/// \tparam ModelType  model with elements() and displacement() (petsc::DofField of the model):
///                      a Model of Beam, built from (domain, material) like any
///                      other model, or a model whose elements give as<T>(): one of
///                      type-erased elements, such as FrameModel<3>, or one of several types
/// \tparam Beam       beam element that models BeamInterpolable and provides num_points(),
///                            xi(gp), local_dofs(Vec), point_resultants, override_tangent,
///                            override_forces and clear_overrides; ModelType::element_type by
///                            default, which fits a model that stores its beams by value
template <typename ModelType, typename Beam = typename ModelType::element_type>
class BeamBridge {
    /// Macro model; not owned, never null.
    ModelType* model_{nullptr};
    /// Stations of the faces that extract_ends samples; the ends of the element by default.
    BlockSpan span_{};
    /// Index in model().elements() of the elements of this rank by their place in the whole model.
    /// Empty on a model that is not divided.
    std::optional<std::unordered_map<std::size_t, std::size_t>> positions_{};

    /// True when this rank has the element.
    [[nodiscard]] bool has_(std::size_t element_id) const
    {
        return !positions_ || positions_->contains(element_id);
    }

    /// Element element_id of the model as a Beam: the element itself when the model
    /// stores Beam, its downcast through as<Beam>() otherwise.
    ///
    /// \param element_id  index of the element in model().elements(), or its place in the whole
    ///                    model when it is divided among ranks
    /// \return the beam element
    /// \pre element_id < number of elements (not checked on a model that is not divided)
    /// \throws fall_n::Error of kind usage when a type-erased element does not hold a Beam, or
    ///         when the element is on another rank
    [[nodiscard]] Beam& beam_at(std::size_t element_id) const
    {
        if (!has_(element_id)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::fe2::BeamBridge: this rank does not have element {}",
                                    element_id)};
        }
        auto&& element = model_->elements()[positions_ ? positions_->at(element_id) : element_id];
        if constexpr (std::same_as<std::remove_cvref_t<decltype(element)>, Beam>) {
            return element;
        } else {
            auto* beam = element.template as<Beam>();
            if (!beam) {
                throw Error{ErrorKind::usage,
                            "fall_n::fe2::BeamBridge: requested element is not a compatible beam"};
            }
            return *beam;
        }
    }

public:
    /// Bridge on a macro model.
    ///
    /// \param model  macro model, not owned; must outlive the bridge
    explicit BeamBridge(ModelType& model) : model_{&model}
    {
        if constexpr (solve::detail::ElementNumbering<ModelType>) {
            if (petsc::detail::num_ranks(solve::detail::comm_of(model)) > 1) {
                positions_.emplace();
                for (std::size_t i = 0; i < model.elements().size(); ++i) {
                    positions_->emplace(model.global_element_index(i), i);
                }
            }
        }
    }

    /// Macro model of the bridge.
    [[nodiscard]] ModelType& model() const noexcept { return *model_; }

    /// Sets the part of every element that extract_ends samples.
    ///
    /// \param span  stations of the two faces
    /// \throws fall_n::Error of kind input unless −1 ≤ xi_a < xi_b ≤ 1
    void set_span(BlockSpan span)
    {
        if (!(span.xi_a >= -1.0 && span.xi_a < span.xi_b && span.xi_b <= 1.0)) {
            throw Error{ErrorKind::input,
                        "fall_n::fe2::BeamBridge::set_span: the stations must satisfy "
                        "-1 <= xi_a < xi_b <= 1."};
        }
        span_ = span;
    }

    /// Part of every element that extract_ends samples.
    [[nodiscard]] BlockSpan span() const noexcept { return span_; }

    /// Coupling site at the section point of an element nearest to a station.
    ///
    /// The section point with the smallest |ξ_g − preferred_xi| is chosen, the first one on a
    /// tie. The site records the element, the section point, its ξ_g and the rotation R of the
    /// last evaluated configuration of the element.
    ///
    /// \param element_id    index of the beam element
    /// \param preferred_xi  station ξ [-], in [−1, 1]; the element midpoint by default
    /// \return the site; on a model divided among ranks, the same on all of them
    /// \throws fall_n::Error of kind usage as beam_at, and when no rank has the element
    [[nodiscard]] Site find_site(std::size_t element_id, double preferred_xi = 0.0) const
    {
        if (!positions_) {
            return site_at_(element_id, preferred_xi);
        }
        const MPI_Comm comm = solve::detail::comm_of(*model_);
        Site site;
        petsc::detail::run_on_ranks(comm, [&] {
            if (has_(element_id)) {
                site = site_at_(element_id, preferred_xi);
            }
        });
        const int rank = owner_of_(element_id);
        MPI_Bcast(&site.section_point, 1, MPI_UNSIGNED_LONG_LONG, rank, comm);
        MPI_Bcast(&site.xi, 1, MPI_DOUBLE, rank, comm);
        MPI_Bcast(site.frame.data(), 9, MPI_DOUBLE, rank, comm);
        site.element_id = element_id;
        return site;
    }

    /// Rank that has the beam of each site, for RankExecutor{comm, owners}. Every rank of the
    /// communicator of the model makes the call, with the same sites.
    ///
    /// \param sites  coupling sites (find_site)
    /// \return one rank per site; 0 for all on a model that is not divided
    /// \throws fall_n::Error of kind usage when no rank has the element of a site
    [[nodiscard]] std::vector<int> owners(std::span<const Site> sites) const
    {
        std::vector<int> ranks(sites.size(), 0);
        if (positions_) {
            for (std::size_t i = 0; i < sites.size(); ++i) {
                ranks[i] = owner_of_(sites[i].element_id);
            }
        }
        return ranks;
    }

private:
    /// Rank that has an element, on every rank of the model.
    ///
    /// \throws fall_n::Error of kind usage when none has it
    [[nodiscard]] int owner_of_(std::size_t element_id) const
    {
        const MPI_Comm comm = solve::detail::comm_of(*model_);
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        int owner = has_(element_id) ? rank : -1;
        MPI_Allreduce(MPI_IN_PLACE, &owner, 1, MPI_INT, MPI_MAX, comm);
        if (owner < 0) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::fe2::BeamBridge: the model has no element {}", element_id)};
        }
        return owner;
    }

    /// find_site for an element of this rank.
    [[nodiscard]] Site site_at_(std::size_t element_id, double preferred_xi) const
    {
        auto& beam = beam_at(element_id);
        std::size_t best_gp = 0;
        double best_dist = std::numeric_limits<double>::infinity();

        for (std::size_t gp = 0; gp < beam.num_points(); ++gp) {
            const double xi = beam.xi(gp);
            const double dist = std::abs(xi - preferred_xi);
            if (dist < best_dist) {
                best_dist = dist;
                best_gp = gp;
            }
        }

        Site site;
        site.element_id = element_id;
        site.section_point = best_gp;
        site.xi = beam.xi(best_gp);
        site.frame = beam.rotation();
        return site;
    }

public:
    /// Section states of the two faces of the block of an element at the current macro
    /// displacement.
    ///
    /// face_a is the state at the station span().xi_a and face_b at span().xi_b
    /// (sample_section), ξ = −1 and ξ = +1 by default; point_a and point_b are the reference
    /// positions of those stations [L]; up is the local y axis of the reference configuration in
    /// global components, row 1 of its R, the direction with which mesh::BoxSpec::along places the
    /// block.
    /// local_site_index and z_over_l keep their defaults.
    ///
    /// \param element_id  index of the beam element
    /// \return the states of the two faces
    /// \throws fall_n::Error of kind usage as beam_at
    [[nodiscard]] BeamEnds extract_ends(std::size_t element_id) const
    {
        auto& beam = beam_at(element_id);
        const auto u_loc = beam.local_dofs(model_->trial_displacement());

        BeamEnds ek;
        ek.element_id = element_id;
        ek.face_a = sample_section(beam, u_loc, span_.xi_a);
        ek.face_b = sample_section(beam, u_loc, span_.xi_b);
        ek.point_a = beam.geometry().position(std::array{span_.xi_a});
        ek.point_b = beam.geometry().position(std::array{span_.xi_b});

        const auto up = beam.reference_rotation().transpose().col(1);
        ek.up = {up[0], up[1], up[2]};
        return ek;
    }

    /// Section states of one element at a list of stations, at the current macro displacement.
    ///
    /// Local models that clamp interior planes of their block to the macro kinematics use it;
    /// the two end faces come from extract_ends.
    ///
    /// \param element_id  index of the beam element
    /// \param stations    stations ξ [-], each in [−1, 1]
    /// \return one sample_section per station, in the order of stations
    /// \throws fall_n::Error of kind usage as beam_at
    [[nodiscard]] std::vector<SectionKinematics>
    extract_profile(std::size_t element_id, std::span<const double> stations) const
    {
        auto& beam = beam_at(element_id);
        const auto u_loc = beam.local_dofs(model_->trial_displacement());

        std::vector<SectionKinematics> kins;
        kins.reserve(stations.size());
        for (const double xi : stations) {
            kins.push_back(sample_section(beam, u_loc, xi));
        }
        return kins;
    }

    /// Generalized strain and resultants of the section of a site at the current macro
    /// displacement.
    ///
    /// The strain is B(ξ) u_loc at site.xi and the resultants are those of the section law at
    /// the section point, with its committed internal variables and any injected law; nothing
    /// changes. The returned site carries the rotation R of the last evaluated configuration.
    ///
    /// \param site  coupling site (find_site)
    /// \return strain [-, 1/L] and work-conjugate resultants [F, F·L]
    /// \pre site.xi is the ξ of site.section_point, as find_site sets it (not checked)
    /// \throws fall_n::Error of kind usage as beam_at
    [[nodiscard]] SectionState extract(const Site& site) const
    {
        auto& beam = beam_at(site.element_id);
        const auto u_loc = beam.local_dofs(model_->trial_displacement());

        SectionState state;
        state.site = site;
        state.site.frame = beam.rotation();
        auto strain = beam.strain_at(site.xi, u_loc);
        auto forces = beam.point_resultants(site.section_point, u_loc);
        state.strain = strain.components();
        state.forces = forces.components();
        return state;
    }

    /// Replaces the law of the section of response.site by the affine law of the response.
    ///
    /// The section returns D = response.tangent as its tangent and
    /// response.forces + D (e − response.strain_ref) as its resultants until clear. Nothing on a
    /// rank that does not have the element.
    ///
    /// With Upscaling::moments the law of the section keeps the forces. Split the resultants into
    /// F = (N, V_y, V_z) and M = (M_y, M_z, T), the strain into e_F and e_M, and D into blocks.
    /// With (F₀, M₀) the resultants and e_M⁰ the curvatures and the twist of the response, the
    /// section returns
    ///     F(e) = F_law(e),   M(e) = M₀ + S (e_M − e_M⁰) + C (F_law(e) − F₀),
    ///     S = D_MM − D_MF D_FF⁻¹ D_FM,   C = D_MF D_FF⁻¹,
    /// the moments of the affine law of the response at the forces F_law(e). The axial and shear
    /// strains of the response do not enter, so a local model solved at the macro forces may have
    /// others. When it carries those forces exactly the term in C vanishes at the solution, and
    /// what its solve leaves of them reaches the moments through C. D_FF is symmetrized, scaled by
    /// the stiffnesses EA, GA_y and GA_z of the virgin section, and its eigenvalues are raised to
    /// 10⁻³ before it is inverted.
    ///
    /// \param response  homogenized section law of a local model
    /// \throws fall_n::Error of kind usage as beam_at, and with Upscaling::moments when the beam
    ///         does not model LawSharing
    /// \throws std::out_of_range   when the section point does not exist
    void inject(const SectionResponse& response)
    {
        if (!has_(response.site.element_id)) {
            return;
        }
        auto& beam = beam_at(response.site.element_id);
        const std::size_t gp = response.site.section_point;
        if (response.upscaling == Upscaling::moments) {
            if constexpr (LawSharing<Beam>) {
                const Eigen::Matrix<double, 6, 6> virgin =
                    beam.section_at(gp, mat::Timoshenko3D::strain_type{}).tangent();
                const auto feedback = detail::moment_feedback(response.tangent, virgin);
                beam.override_tangent(gp, feedback.tangent);
                beam.override_forces(gp, response.forces, response.strain_ref);
                beam.override_law_share(gp, feedback.law_share);
                return;
            } else {
                throw Error{ErrorKind::usage,
                            "fall_n::fe2::BeamBridge: the response hands up its moments alone "
                            "(Upscaling::moments), and the section of this beam cannot keep its "
                            "own law for the forces (fe2::LawSharing)"};
            }
        }
        beam.override_tangent(gp, response.tangent);
        beam.override_forces(gp, response.forces, response.strain_ref);
    }

    /// Restores the own law of the section of a site, removing an injected law. Nothing on a rank
    /// that does not have the element.
    ///
    /// \param site  coupling site
    /// \throws fall_n::Error of kind usage as beam_at
    void clear(const Site& site)
    {
        if (!has_(site.element_id)) {
            return;
        }
        auto& beam = beam_at(site.element_id);
        beam.clear_overrides(site.section_point);
    }
};

} // namespace fall_n::fe2
