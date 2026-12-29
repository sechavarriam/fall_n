// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::BeamBridge, the macro side of a two-scale (FE²) coupling on a beam model: it reads the
/// section kinematics that drive the local models (downscaling) and injects their homogenized
/// section law into the beam sections (homogenization); fe2::BlockSpan is the part of an element
/// that a local block takes. Generalized strains in the convention of fe2::SectionKinematics,
/// Timoshenko kinematics [Timoshenko1921], FE² [FeyelChaboche2000_FE2].

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>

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

    /// Element element_id of the model as a Beam: the element itself when the model
    /// stores Beam, its downcast through as<Beam>() otherwise.
    ///
    /// \param element_id  index of the element in model().elements()
    /// \return the beam element
    /// \pre element_id < number of elements (not checked)
    /// \throws fall_n::Error of kind usage when a type-erased element does not hold a Beam
    [[nodiscard]] Beam& beam_at(std::size_t element_id) const
    {
        auto&& element = model_->elements()[element_id];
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
    explicit BeamBridge(ModelType& model) : model_{&model} {}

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
    /// \return the site
    /// \throws fall_n::Error of kind usage as beam_at
    [[nodiscard]] Site find_site(std::size_t element_id, double preferred_xi = 0.0) const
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

    /// Section states of the two faces of the block of an element at the current macro
    /// displacement.
    ///
    /// face_a is the state at the station span().xi_a and face_b at span().xi_b
    /// (sample_section), ξ = −1 and ξ = +1 by default; point_a and point_b are the reference
    /// positions of those stations [L]; up is the local y axis in global components, row 1 of R,
    /// the reference direction with which mesh::BoxSpec::along places the block.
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

        const auto up = beam.rotation().transpose().col(1);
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
    /// response.forces + D (e − response.strain_ref) as its resultants until clear.
    ///
    /// \param response  homogenized section law of a local model
    /// \throws fall_n::Error of kind usage as beam_at
    /// \throws std::out_of_range   when the section point does not exist
    void inject(const SectionResponse& response)
    {
        auto& beam = beam_at(response.site.element_id);
        beam.override_tangent(response.site.section_point, response.tangent);
        beam.override_forces(response.site.section_point, response.forces, response.strain_ref);
    }

    /// Restores the own law of the section of a site, removing an injected law.
    ///
    /// \param site  coupling site
    /// \throws fall_n::Error of kind usage as beam_at
    void clear(const Site& site)
    {
        auto& beam = beam_at(site.element_id);
        beam.clear_overrides(site.section_point);
    }
};

} // namespace fall_n::fe2
