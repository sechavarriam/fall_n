// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// What a reader sees of a section of an element that keeps its sections in one set:
/// elem::HostedSection, a view of one section at a generalized strain, and elem::HostedSections,
/// the sections of an element at a displacement. elem::ImposedResponse is the homogenized
/// response that the FE² coupling puts in the place of the law of a section.

#include <array>
#include <cstddef>
#include <iterator>
#include <optional>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/State.hh>
#include <fall_n/mat/detail/point_reads.hh>

namespace fall_n::elem {

/// A homogenized response in the place of the law of one section, for the FE² coupling.
///
/// With the resultants f₀ at the reference strain ε₀ and the tangent D_hom,
///     s(ε) = f₀ + D_hom (ε − ε₀),   ∂s/∂ε = D_hom,
/// which keeps the resultants of the macro Newton iteration consistent with the tangent. The
/// resultants alone give the constant f₀, and the tangent alone leaves the resultants to the law.
///
/// With a share G of the law, whose response at ε is s_law(ε) with the tangent D_law(ε),
///     s(ε) = f₀ + G (s_law(ε) − f₀) + D_hom (ε − ε₀),   ∂s/∂ε = G D_law(ε) + D_hom,
/// so a row of G equal to that of the identity, with a zero row of D_hom, leaves its resultant to
/// the law. The FE² coupling imposes the moments and leaves the forces to the law with it
/// (fe2::Upscaling::moments).
///
/// \tparam Space  constitutive space of the section
template <fall_n::mat::ConstitutiveSpace Space>
struct ImposedResponse {
    /// Number of generalized strain components of the section.
    static constexpr int num_components = static_cast<int>(Space::strain_type::num_components);
    /// Tangent D = ∂s/∂ε.
    using tangent_type = Eigen::Matrix<double, num_components, num_components>;
    /// Resultants or strains as a plain vector.
    using vector_type = Eigen::Vector<double, num_components>;

    /// Homogenized tangent D_hom.
    std::optional<tangent_type> tangent{};
    /// Homogenized resultants f₀.
    std::optional<vector_type> forces{};
    /// Generalized strain ε₀ at which the resultants were computed.
    std::optional<vector_type> strain_ref{};
    /// Share G of the law of the section in the response. It acts when the three other fields are
    /// set; empty, the default, for a response without the law.
    std::optional<tangent_type> law_share{};

    /// Lists the fields, for a checkpoint (StateListing).
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(tangent, forces, strain_ref, law_share);
    }

    /// Whether the law of the section takes part in the response.
    [[nodiscard]] bool uses_law() const noexcept
    {
        return law_share && tangent && forces && strain_ref;
    }

    /// Resultants f₀ + D_hom (k − ε₀), or f₀ alone without a tangent. \pre forces is set
    ///
    /// \param k  generalized strain of the section
    [[nodiscard]] typename Space::stress_type stress(const typename Space::strain_type& k) const
    {
        vector_type sigma_vec = *forces;
        if (tangent && strain_ref) {
            vector_type eps = k.components();
            sigma_vec += (*tangent) * (eps - *strain_ref);
        }
        typename Space::stress_type sigma;
        sigma.set_components(sigma_vec);
        return sigma;
    }

    /// Resultants G s_law + (f₀ − G f₀) + D_hom (k − ε₀). A resultant that is left to the law has
    /// the bits of the law. \pre uses_law()
    ///
    /// \param k           generalized strain of the section
    /// \param law_stress  resultants s_law of the law of the section at k
    [[nodiscard]] typename Space::stress_type
    stress(const typename Space::strain_type& k,
           const typename Space::stress_type& law_stress) const
    {
        const vector_type eps = k.components();
        const vector_type law_part = *law_share * law_stress.components();
        const vector_type offset = *forces - *law_share * *forces;
        const vector_type total = law_part + offset + *tangent * (eps - *strain_ref);
        typename Space::stress_type sigma;
        sigma.set_components(total);
        return sigma;
    }

    /// Tangent G D_law + D_hom. \pre uses_law()
    ///
    /// \param law_tangent  tangent D_law of the law of the section
    [[nodiscard]] tangent_type total_tangent(const tangent_type& law_tangent) const
    {
        return *law_share * law_tangent + *tangent;
    }

    /// Removes the tangent, the resultants, the reference strain and the share of the law.
    void clear() noexcept
    {
        tangent.reset();
        forces.reset();
        strain_ref.reset();
        law_share.reset();
    }
};

/// One section of an element, seen at a generalized strain.
///
/// It owns nothing: it refers to the set of sections of the element, to the integration point
/// of the station and to the imposed response of the station, and it holds the strain that the
/// element computed for it. A copy is the same section. It is valid while the element lives
/// and its sections stay in place.
///
/// \tparam PointsType  set of sections of the element, a mat::MaterialPoints
/// \tparam PointDim    dimension of the coordinates of the integration point
template <class PointsType, std::size_t PointDim>
class HostedSection {
public:
    /// Constitutive space of the section.
    using space_type = typename PointsType::space_type;
    /// Generalized strain of the section.
    using strain_type = typename space_type::strain_type;
    /// Stress resultants of the section.
    using stress_type = typename space_type::stress_type;
    /// Section tangent D = ∂s/∂ε.
    using tangent_type = fall_n::mat::SpaceTangent<space_type>;
    /// Dimension of the coordinates of the integration point.
    static constexpr std::size_t dim = PointDim;

    /// The section i of a set at a strain.
    ///
    /// \param points   sections of the element
    /// \param i        index of the section in the set
    /// \param place    integration point of the station
    /// \param strain   generalized strain of the section
    /// \param imposed  imposed response of the station, empty when the law answers
    HostedSection(const PointsType& points,
                  std::size_t i,
                  const fall_n::geom::IntegrationPoint<dim>& place,
                  const strain_type& strain,
                  const ImposedResponse<space_type>& imposed) noexcept
        : points_{&points}, index_{i}, place_{&place}, strain_{strain}, imposed_{&imposed}
    {
    }

    /// Index of the section in its element.
    [[nodiscard]] std::size_t index() const noexcept { return index_; }

    /// Generalized strain of the section, the one of the displacement it was asked at.
    [[nodiscard]] const strain_type& strain() const noexcept { return strain_; }

    /// Resultants at k: those of the imposed response when it has some, with the share of the law
    /// that it takes, and otherwise those of the law from the committed state. Nothing changes.
    [[nodiscard]] stress_type stress(const strain_type& k) const
    {
        if (imposed_->uses_law()) {
            return imposed_->stress(k, points_->stress(index_, k));
        }
        if (imposed_->forces) {
            return imposed_->stress(k);
        }
        return points_->stress(index_, k);
    }

    /// Tangent at k: the imposed one when there is one, with the share of the law that it takes,
    /// and otherwise that of the law from the committed state. Nothing changes.
    [[nodiscard]] tangent_type tangent(const strain_type& k) const
    {
        if (imposed_->uses_law()) {
            return tangent_type{imposed_->total_tangent(points_->tangent(index_, k))};
        }
        if (imposed_->tangent) {
            return tangent_type{*imposed_->tangent};
        }
        return points_->tangent(index_, k);
    }

    /// Tangent D₀ of the virgin section. Neither the history nor an imposed response enters.
    [[nodiscard]] tangent_type tangent() const
    {
        return fall_n::mat::detail::point_initial_tangent(*points_, index_);
    }

    /// True when the station has an imposed tangent; imposed resultants alone do not count.
    [[nodiscard]] bool has_override() const noexcept { return imposed_->tangent.has_value(); }

    /// Section properties and fiber samples at the strain of the view, from the committed state.
    [[nodiscard]] fall_n::mat::SectionSnapshot snapshot() const
    {
        return fall_n::mat::detail::point_section_snapshot(*points_, index_, strain_);
    }

    /// Physical position of the integration point [L].
    [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return place_->coord(); }
    /// Component i of the position [L].
    [[nodiscard]] double coord(std::size_t i) const noexcept { return place_->coord(i); }
    /// Reference weight of the quadrature rule [-], without the factor det J.
    [[nodiscard]] double weight() const noexcept { return place_->reference_weight(); }
    /// The integration point of the station.
    [[nodiscard]] const fall_n::geom::IntegrationPoint<dim>& integration_point() const noexcept
    {
        return *place_;
    }

private:
    const PointsType* points_;
    std::size_t index_;
    const fall_n::geom::IntegrationPoint<dim>* place_;
    strain_type strain_;
    const ImposedResponse<space_type>* imposed_;
};

/// The sections of an element at a displacement: a range of HostedSection built on demand.
///
/// It keeps the displacements u_e of the element and asks the element for each section.
///
/// \tparam ElementType  element with num_points() and section(i, u_e)
template <class ElementType>
class HostedSections {
public:
    /// The sections of an element at the displacements u_e.
    ///
    /// \param element  element, not owned; it must outlive the range
    /// \param u_e      element displacements, taken over
    HostedSections(const ElementType& element, Eigen::VectorXd u_e)
        : element_{&element}, u_e_{std::move(u_e)}
    {
    }

    /// Iterator that builds the view of a section when dereferenced.
    class Iterator {
    public:
        /// A view of one section.
        using value_type = decltype(std::declval<const ElementType&>().section(
            std::size_t{}, std::declval<const Eigen::VectorXd&>()));
        /// Distance between two iterators.
        using difference_type = std::ptrdiff_t;

        /// Iterator at section i of a range.
        Iterator(const HostedSections& range, std::size_t i) noexcept : range_{&range}, index_{i} {}

        /// The view of the section.
        [[nodiscard]] value_type operator*() const { return (*range_)[index_]; }
        /// Next section.
        Iterator& operator++() noexcept
        {
            ++index_;
            return *this;
        }
        /// Whether two iterators are at the same section.
        [[nodiscard]] bool operator==(const Iterator& other) const noexcept
        {
            return index_ == other.index_;
        }

    private:
        const HostedSections* range_;
        std::size_t index_;
    };

    /// Number of sections.
    [[nodiscard]] std::size_t size() const noexcept { return element_->num_points(); }
    /// Whether the element has no section.
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    /// The view of section i.
    [[nodiscard]] auto operator[](std::size_t i) const { return element_->section(i, u_e_); }
    /// The view of the first section. \pre !empty()
    [[nodiscard]] auto front() const { return (*this)[0]; }
    /// The view of the last section. \pre !empty()
    [[nodiscard]] auto back() const { return (*this)[size() - 1]; }
    /// First section.
    [[nodiscard]] Iterator begin() const noexcept { return {*this, 0}; }
    /// One past the last section.
    [[nodiscard]] Iterator end() const noexcept { return {*this, size()}; }

private:
    const ElementType* element_;
    Eigen::VectorXd u_e_;
};

} // namespace fall_n::elem
