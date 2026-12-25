// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// One material point of the state-based core, mat::PointBlock, with the members that the
/// holders of fall_n::Material read from an instance, and the stress update that drives it.

#include <concepts>
#include <cstddef>
#include <utility>

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/PointBlock.hh>

namespace fall_n::mat::detail {

/// Laws that fall_n::Material hosts on the state-based core: the ones that model
/// mat::ConstitutiveLaw and read no host context.
///
/// \tparam LawType  law type
template <class LawType>
concept PointHosted =
    Law<LawType> && ConstitutiveLaw<LawType> && std::same_as<HostContextOf<LawType>, Absent>;

/// One point of a law on the state-based core, read as an instance.
///
/// The block keeps the committed internal variables of the law and its trial. The instance
/// keeps the strain that strain() reports, because a point on its own has no host to give it.
/// state() and set_state exist for a law with internal variables.
///
/// \tparam LawType  the law
template <PointHosted LawType>
class PointInstance {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Strain type of the space.
    using strain_type = typename space_type::strain_type;
    /// Stress type of the space.
    using stress_type = typename space_type::stress_type;
    /// Tangent D = ∂σ/∂ε.
    using tangent_type = SpaceTangent<space_type>;

    /// A virgin point of a law.
    ///
    /// \param law  the law, copied and never changed afterwards
    explicit PointInstance(LawType law) : points_{std::move(law), 1} {}

    /// The law.
    [[nodiscard]] const LawType& law() const noexcept { return points_.law(); }

    /// Tangent D₀ of the virgin point, whatever the committed history. See mat::initial_tangent.
    [[nodiscard]] tangent_type initial_tangent() const
    {
        return fall_n::mat::initial_tangent(points_.law());
    }

    /// Strain of the last commit or set_strain.
    [[nodiscard]] const strain_type& strain() const noexcept { return strain_; }

    /// Stores the strain that strain() reports. The internal variables do not change.
    ///
    /// \param k  strain to store
    void set_strain(const strain_type& k) { strain_ = k; }

    /// Committed internal variables α of the point.
    [[nodiscard]] const VariablesOf<LawType>& state() const noexcept
        requires(!std::same_as<VariablesOf<LawType>, Absent>)
    {
        return points_.variables(0);
    }

    /// Replaces the committed α and discards the trial. The stored strain does not change.
    ///
    /// \param alpha  internal variables to copy
    void set_state(const VariablesOf<LawType>& alpha)
        requires(!std::same_as<VariablesOf<LawType>, Absent>)
    {
        points_.set_variables(0, alpha);
    }

    /// The block of one point.
    [[nodiscard]] PointBlock<LawType>& points() noexcept { return points_; }
    /// The block of one point, read-only.
    [[nodiscard]] const PointBlock<LawType>& points() const noexcept { return points_; }

private:
    PointBlock<LawType> points_;
    strain_type strain_{};
};

/// Stress update of a PointInstance: the verbs of its block.
///
/// stress and tangent evaluate from the committed variables and change nothing. commit accepts a
/// converged strain: the point keeps the variables of that strain and the strain itself. A commit
/// whose law has no solution keeps the last iterate of the law, and a law that throws leaves the
/// point as it was.
struct PointUpdate {
    /// Stress at a strain from the committed variables.
    ///
    /// \throws fall_n::DomainError when the law has no solution
    template <class LawType>
    [[nodiscard]] typename PointInstance<LawType>::stress_type
    stress(const PointInstance<LawType>& site,
           const typename PointInstance<LawType>::strain_type& k) const
    {
        return site.points().stress(0, k);
    }

    /// Tangent at a strain from the committed variables.
    ///
    /// \throws fall_n::DomainError when the law has no solution
    template <class LawType>
    [[nodiscard]] typename PointInstance<LawType>::tangent_type
    tangent(const PointInstance<LawType>& site,
            const typename PointInstance<LawType>::strain_type& k) const
    {
        return site.points().tangent(0, k);
    }

    /// Accepts a converged strain.
    template <class LawType>
    void commit(PointInstance<LawType>& site,
                const typename PointInstance<LawType>::strain_type& k) const
    {
        (void)site.points().commit(0, k);
        site.set_strain(k);
    }

    /// Discards the trial of the point. It does not undo a commit.
    template <class LawType>
    void revert(PointInstance<LawType>& site) const
    {
        site.points().revert();
    }

    /// Stress at the kinematic measures of a continuum point.
    ///
    /// \throws fall_n::DomainError when the law has no solution
    template <class LawType>
        requires(PointInstance<LawType>::space_type::is_continuum)
    [[nodiscard]] typename PointInstance<LawType>::stress_type
    stress(const PointInstance<LawType>& site,
           const fall_n::kin::Measures<PointInstance<LawType>::space_type::dim>& kin) const
    {
        return site.points().stress(0, kin);
    }

    /// Tangent at the kinematic measures of a continuum point.
    ///
    /// \throws fall_n::DomainError when the law has no solution
    template <class LawType>
        requires(PointInstance<LawType>::space_type::is_continuum)
    [[nodiscard]] typename PointInstance<LawType>::tangent_type
    tangent(const PointInstance<LawType>& site,
            const fall_n::kin::Measures<PointInstance<LawType>::space_type::dim>& kin) const
    {
        return site.points().tangent(0, kin);
    }

    /// Accepts the converged kinematic measures of a continuum point.
    template <class LawType>
        requires(PointInstance<LawType>::space_type::is_continuum)
    void commit(PointInstance<LawType>& site,
                const fall_n::kin::Measures<PointInstance<LawType>::space_type::dim>& kin) const
    {
        const LawCause<typename PointInstance<LawType>::space_type> cause{kin};
        (void)site.points().commit(0, cause);
        site.set_strain(cause.strain);
    }
};

} // namespace fall_n::mat::detail
