// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// A fiber section as a material of a beam space. SectionLayout describes it, the position, the
/// area and the material of each fiber with the elastic closure of shear and torsion, and has no
/// state. SectionPoints are the sections of one host with the state of their fibers. They
/// integrate the uniaxial responses under plane sections [Spacone1996_FibreBeamColumnModel].

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/spaces.hh>

namespace fall_n::mat {

/// One fiber of a section: where it is, its area and what it is made of.
struct SectionFiber {
    /// Position from the centroid [L].
    FiberPosition position{};
    /// Tributary area A_f [L²].
    double area{0.0};
    /// Material of the fiber. Fibers built from the same object share their law.
    Prototype<Uniaxial> material;
    /// Role of the fiber.
    FiberRole role{FiberRole::unknown};
};

/// What the source of a host context reads for a fiber: its section and the host of the section.
struct FiberHost {
    /// Host of the section, such as a beam element. Empty for a section on its own.
    AnyRef section_host;
    /// Fibers of the section in its order.
    const std::vector<SectionFiber>* fibers{nullptr};
    /// Index in the section of each fiber of the material that asks, the same at every station.
    const std::vector<std::size_t>* members{nullptr};

    /// The fiber of a point of this host.
    ///
    /// \param at  point whose host is this one
    [[nodiscard]] const SectionFiber& fiber(const HostPoint& at) const
    {
        return (*fibers)[(*members)[at.index() % members->size()]];
    }

    /// The station along the member of a point of this host.
    ///
    /// \param at  point whose host is this one
    [[nodiscard]] std::size_t station(const HostPoint& at) const
    {
        return at.index() / members->size();
    }
};

namespace detail {

/// The description that the sections of a layout share.
template <class Space>
struct SectionData {
    /// Fibers of one material, by index in the section.
    struct Group {
        Prototype<Uniaxial> material;
        std::vector<std::size_t> members;
        /// Number of fibers in the groups before this one.
        std::size_t offset{0};
    };
    /// Where a fiber lives: its group and its place in it.
    struct Place {
        std::size_t group{0};
        std::size_t slot{0};
    };

    std::vector<SectionFiber> fibers{};
    ShearTorsion closure{};
    double area{0.0};
    std::vector<Group> groups{};
    std::vector<Place> places{};
};

/// Strain of a fiber under plane sections: ε₀ − z κ_y + y κ_z in 3D and ε₀ + y κ in 2D.
template <class StrainType>
[[nodiscard]] Strain<1> fiber_strain(const StrainType& e, const FiberPosition& at)
{
    Strain<1> k;
    if constexpr (StrainType::num_components == 6) {
        k.set_components(e[0] - at.z * e[1] + at.y * e[2]);
    } else {
        k.set_components(e[0] + at.y * e[1]);
    }
    return k;
}

/// Adds the stress of a fiber to the resultants N, M_y, M_z in 3D and N, M in 2D.
template <int n>
void add_fiber_stress(const SectionFiber& fiber, double sigma, Eigen::Vector<double, n>& s)
{
    const double A = fiber.area;
    const double y = fiber.position.y;
    const double z = fiber.position.z;
    if constexpr (n == 6) {
        s[0] += sigma * A;
        s[1] += -sigma * z * A;
        s[2] += sigma * y * A;
    } else {
        s[0] += sigma * A;
        s[1] += sigma * y * A;
    }
}

/// Adds E_f A_f bᵀb to the section tangent, b = [1, −z, y, 0, 0, 0] in 3D and [1, y] in 2D.
template <class TangentType>
void add_fiber_tangent(const SectionFiber& fiber, double Et, TangentType& D)
{
    const double A = fiber.area;
    const double y = fiber.position.y;
    const double z = fiber.position.z;
    const double EtA = Et * A;
    const double EtAy = Et * A * y;
    if constexpr (TangentType::RowsAtCompileTime == 6) {
        const double EtAz = Et * A * z;
        D(0, 0) += EtA;
        D(0, 1) += -EtAz;
        D(0, 2) += EtAy;
        D(1, 0) += -EtAz;
        D(1, 1) += EtAz * z;
        D(1, 2) += -EtAy * z;
        D(2, 0) += EtAy;
        D(2, 1) += -EtAy * z;
        D(2, 2) += EtAy * y;
    } else {
        D(0, 0) += EtA;
        D(0, 1) += EtAy;
        D(1, 0) += EtAy;
        D(1, 1) += EtAy * y;
    }
}

} // namespace detail

/// The sections of one host, with the state of their fibers.
///
/// A point is a section, at a station along a member. Its state is its generalized strain e and
/// the state (ε_f, α_f) of each fiber. The fibers of one material share a Block, and the sums run
/// over the fibers in the order of the layout. Each fiber keeps its own trial, so a commit and a
/// linearize after respond evaluate no fiber again.
///
/// \tparam Space  beam space: Timoshenko3D, Timoshenko2D or EulerBernoulli2D
template <class Space>
    requires(std::same_as<Space, Timoshenko3D> || std::same_as<Space, Timoshenko2D> ||
             std::same_as<Space, EulerBernoulli2D>)
class SectionPoints {
public:
    /// Constitutive space of the section.
    using space_type = Space;
    /// Generalized strain e.
    using strain_type = typename Space::strain_type;
    /// Section resultants s.
    using stress_type = typename Space::stress_type;
    /// Section tangent D.
    using tangent_type = SpaceTangent<Space>;

    /// Virgin sections of a layout. SectionLayout::points builds them.
    ///
    /// \param data          description of the section
    /// \param num_stations  number of sections
    /// \param host          host of the sections, read during the call only
    SectionPoints(std::shared_ptr<const detail::SectionData<Space>> data,
                  std::size_t num_stations,
                  AnyRef host)
        : data_{std::move(data)},
          strains_(num_stations),
          eps_(data_->fibers.size()),
          sigma_(data_->fibers.size()),
          Et_(data_->fibers.size())
    {
        blocks_.reserve(data_->groups.size());
        for (const auto& group : data_->groups) {
            const FiberHost fiber_host{host, &data_->fibers, &group.members};
            blocks_.push_back(
                group.material.points(num_stations * group.members.size(), fiber_host));
        }
    }

    /// Number of sections.
    [[nodiscard]] std::size_t num_points() const noexcept { return strains_.size(); }

    /// Number of fibers of each section.
    [[nodiscard]] std::size_t num_fibers() const noexcept { return data_->fibers.size(); }

    /// Evaluates a trial of section i at the generalized strain k. See PointBlock::respond.
    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        spread(k.strain);
        LawStatus status = LawStatus::solved;
        for (std::size_t g = 0; g < blocks_.size(); ++g) {
            const auto [first, offset, count] = range(i, g);
            const std::span<FiberTangent> Et{Et_.data() + offset, tangent != nullptr ? count : 0};
            status =
                worst(status, blocks_[g].respond(first, std::span{eps_}.subspan(offset, count),
                                                 std::span{sigma_}.subspan(offset, count), Et));
        }
        Eigen::Vector<double, num_components> s = Eigen::Vector<double, num_components>::Zero();
        if (tangent != nullptr) {
            tangent->setZero();
        }
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            const std::size_t at = position(f);
            detail::add_fiber_stress(data_->fibers[f], sigma_[at].components(), s);
            if (tangent != nullptr) {
                detail::add_fiber_tangent(data_->fibers[f], Et_[at](0, 0), *tangent);
            }
        }
        add_closure_stress(k.strain, s);
        if (tangent != nullptr) {
            add_closure_tangent(*tangent);
        }
        stress.set_components(s);
        return status;
    }

    /// Writes the tangent of section i at k from the trials of its fibers.
    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent)
    {
        spread(k.strain);
        LawStatus status = LawStatus::solved;
        for (std::size_t g = 0; g < blocks_.size(); ++g) {
            const auto [first, offset, count] = range(i, g);
            status =
                worst(status, blocks_[g].linearize(first, std::span{eps_}.subspan(offset, count),
                                                   std::span{Et_}.subspan(offset, count)));
        }
        tangent.setZero();
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            detail::add_fiber_tangent(data_->fibers[f], Et_[position(f)](0, 0), tangent);
        }
        add_closure_tangent(tangent);
        return status;
    }

    /// Accepts the converged generalized strain k of section i in every fiber.
    LawStatus commit(std::size_t i, const LawCause<Space>& k)
    {
        spread(k.strain);
        LawStatus status = LawStatus::solved;
        for (std::size_t g = 0; g < blocks_.size(); ++g) {
            const auto [first, offset, count] = range(i, g);
            status =
                worst(status, blocks_[g].commit(first, std::span{eps_}.subspan(offset, count)));
        }
        strains_[i] = k.strain;
        return status;
    }

    /// Discards the trial of every fiber of every section.
    void revert()
    {
        for (auto& block : blocks_) {
            block.revert();
        }
    }

    /// Resultants of section i at k from the committed fibers. Nothing changes.
    ///
    /// \throws fall_n::DomainError when a fiber has no solution
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const
    {
        Eigen::Vector<double, num_components> s = Eigen::Vector<double, num_components>::Zero();
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            const SectionFiber& fiber = data_->fibers[f];
            const auto [block, slot] = locate(i, f);
            const auto eps = detail::fiber_strain(k.strain, fiber.position);
            detail::add_fiber_stress(fiber, blocks_[block].stress(slot, eps).components(), s);
        }
        add_closure_stress(k.strain, s);
        stress_type stress;
        stress.set_components(s);
        return stress;
    }

    /// Tangent of section i at k from the committed fibers. Nothing changes.
    ///
    /// \throws fall_n::DomainError when a fiber has no solution
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const
    {
        tangent_type D = tangent_type::Zero();
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            const SectionFiber& fiber = data_->fibers[f];
            const auto [block, slot] = locate(i, f);
            const auto eps = detail::fiber_strain(k.strain, fiber.position);
            detail::add_fiber_tangent(fiber, blocks_[block].tangent(slot, eps)(0, 0), D);
        }
        add_closure_tangent(D);
        return D;
    }

    /// Tangent D₀ of the virgin section at zero strain.
    [[nodiscard]] tangent_type initial_tangent() const
    {
        tangent_type D = tangent_type::Zero();
        for (const SectionFiber& fiber : data_->fibers) {
            detail::add_fiber_tangent(fiber, fiber.material.initial_tangent()(0, 0), D);
        }
        add_closure_tangent(D);
        return D;
    }

    /// Generalized strain of the last commit or set_strain of section i.
    [[nodiscard]] const strain_type& strain(std::size_t i) const noexcept { return strains_[i]; }

    /// Stores the generalized strain that strain(i) reports. The fibers do not change.
    void set_strain(std::size_t i, const strain_type& k) { strains_[i] = k; }

    /// Empty: the internal variables of a section are those of its fibers.
    [[nodiscard]] AnyRef variables_ref(std::size_t) const noexcept { return {}; }

    /// A section takes the variables of its fibers one by one, not as one object.
    ///
    /// \throws fall_n::Error of kind unsupported always
    void set_variables(std::size_t, AnyRef)
    {
        throw Error{ErrorKind::unsupported,
                    "fall_n::mat::SectionPoints: set the variables of each fiber instead"};
    }

    /// A section exports no field of its own: its fields are those of its fibers.
    void fields(std::size_t, FieldSink&) const noexcept {}

    /// Writes the fields that fiber f of section i exports.
    ///
    /// \param i    section
    /// \param f    fiber, in the order of the layout
    /// \param out  sink that receives the fields
    void fiber_fields(std::size_t i, std::size_t f, FieldSink& out) const
    {
        const auto [block, slot] = locate(i, f);
        blocks_[block].fields(slot, out);
    }

    /// Internal variables of fiber f of section i.
    [[nodiscard]] AnyRef fiber_variables(std::size_t i, std::size_t f) const
    {
        const auto [block, slot] = locate(i, f);
        return blocks_[block].variables_ref(slot);
    }

    /// Replaces the internal variables of fiber f of section i.
    ///
    /// \throws fall_n::Error of kind usage when alpha is not of the type of its law
    void set_fiber_variables(std::size_t i, std::size_t f, AnyRef alpha)
    {
        const auto [block, slot] = locate(i, f);
        blocks_[block].set_variables(slot, alpha);
    }

    /// Largest demand of the criteria of the fibers of section i.
    [[nodiscard]] double demand(std::size_t i) const
    {
        double largest = 0.0;
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            const auto [block, slot] = locate(i, f);
            largest = std::max(largest, blocks_[block].demand(slot));
        }
        return largest;
    }

private:
    using FiberTangent = SpaceTangent<Uniaxial>;
    static constexpr int num_components = static_cast<int>(strain_type::num_components);

    struct Address {
        std::size_t block;
        std::size_t slot;
    };

    /// Block and point of fiber f of section i.
    [[nodiscard]] Address locate(std::size_t i, std::size_t f) const noexcept
    {
        const auto& place = data_->places[f];
        return {place.group, i * data_->groups[place.group].members.size() + place.slot};
    }

    /// Points of section i in the block of a group, and where their work values start.
    struct Range {
        std::size_t first;
        std::size_t offset;
        std::size_t count;
    };
    [[nodiscard]] Range range(std::size_t i, std::size_t g) const noexcept
    {
        const auto& group = data_->groups[g];
        return {i * group.members.size(), group.offset, group.members.size()};
    }

    /// Index of fiber f in the work values, which are ordered by group.
    [[nodiscard]] std::size_t position(std::size_t f) const noexcept
    {
        const auto& place = data_->places[f];
        return data_->groups[place.group].offset + place.slot;
    }

    /// Writes the strain of every fiber at the generalized strain e, ordered by group.
    void spread(const strain_type& e)
    {
        for (std::size_t f = 0; f < num_fibers(); ++f) {
            eps_[position(f)] = detail::fiber_strain(e, data_->fibers[f].position);
        }
    }

    void add_closure_stress(const strain_type& e, Eigen::Vector<double, num_components>& s) const
    {
        const ShearTorsion& c = data_->closure;
        if constexpr (num_components == 6) {
            const double GA = c.G * data_->area;
            s[3] = c.ky * GA * e[3];
            s[4] = c.kz * GA * e[4];
            s[5] = c.G * c.J * e[5];
        } else if constexpr (num_components == 3) {
            const double kGA = c.ky * c.G * data_->area;
            s[2] = kGA * e[2];
        }
    }

    void add_closure_tangent(tangent_type& D) const
    {
        const ShearTorsion& c = data_->closure;
        if constexpr (num_components == 6) {
            const double GA = c.G * data_->area;
            D(3, 3) = c.ky * GA;
            D(4, 4) = c.kz * GA;
            D(5, 5) = c.G * c.J;
        } else if constexpr (num_components == 3) {
            D(2, 2) = c.ky * c.G * data_->area;
        }
    }

    std::shared_ptr<const detail::SectionData<Space>> data_;
    std::vector<Block<Uniaxial>> blocks_;
    std::vector<strain_type> strains_;
    // Work values of the fibers of one section, ordered by group. Every verb writes them first.
    std::vector<Strain<1>> eps_;
    std::vector<Stress<1>> sigma_;
    std::vector<FiberTangent> Et_;
};

/// A fiber section: its fibers and the elastic closure of shear and torsion.
///
/// It is a material of a beam space. It has no state, and the sections it makes have one, which
/// is the state of their fibers. Fibers whose material is the same object are evaluated together
/// over one law, so a section is built from a few materials and not from one per fiber.
///
/// \code
/// const Prototype steel{MenegottoPinto{bar}};
/// const Prototype concrete{KentPark{core}};
/// const Prototype column{SectionLayout<Timoshenko3D>{closure, fibers}};
/// \endcode
///
/// \tparam Space  beam space: Timoshenko3D, Timoshenko2D or EulerBernoulli2D
template <class Space>
class SectionLayout {
public:
    /// Constitutive space of the section.
    using space_type = Space;

    /// Section of some fibers.
    ///
    /// \param closure  elastic shear and torsion
    /// \param fibers   the fibers, in the order of the sums and of the output
    SectionLayout(const ShearTorsion& closure, std::vector<SectionFiber> fibers)
    {
        detail::SectionData<Space> data;
        data.fibers = std::move(fibers);
        data.closure = closure;
        for (std::size_t f = 0; f < data.fibers.size(); ++f) {
            const SectionFiber& fiber = data.fibers[f];
            data.area += fiber.area;
            auto group = std::ranges::find_if(
                data.groups, [&](const auto& g) { return g.material == fiber.material; });
            if (group == data.groups.end()) {
                data.groups.push_back({fiber.material, {}, 0});
                group = data.groups.end() - 1;
            }
            data.places.push_back(
                {static_cast<std::size_t>(group - data.groups.begin()), group->members.size()});
            group->members.push_back(f);
        }
        std::size_t offset = 0;
        for (auto& group : data.groups) {
            group.offset = offset;
            offset += group.members.size();
        }
        data_ = std::make_shared<const detail::SectionData<Space>>(std::move(data));
    }

    /// Virgin sections for a host.
    ///
    /// \param num_points  number of sections
    /// \param host        host of the sections, read during the call only
    [[nodiscard]] SectionPoints<Space> points(std::size_t num_points, AnyRef host) const
    {
        return SectionPoints<Space>{data_, num_points, host};
    }

    /// Fibers in the order of the section.
    [[nodiscard]] const std::vector<SectionFiber>& fibers() const noexcept { return data_->fibers; }

    /// Number of different materials among the fibers.
    [[nodiscard]] std::size_t num_materials() const noexcept { return data_->groups.size(); }

    /// Area A = Σ A_f [L²].
    [[nodiscard]] double area() const noexcept { return data_->area; }

private:
    std::shared_ptr<const detail::SectionData<Space>> data_;
};

} // namespace fall_n::mat
