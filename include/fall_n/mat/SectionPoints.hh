// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// A fiber section as a material of the space of its resultants. SectionLayout describes it:
/// families of fibers, each with the map that takes the strain of the section to the strain of
/// its fibers, and a closure for the components that no fiber resolves. It has no state.
/// SectionPoints are the sections of one host with the state of their fibers. AxialFibers and
/// ShearTorsion give the fiber section of a beam, which integrates uniaxial responses under
/// plane sections [Spacone1996_FibreBeamColumnModel].

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <string_view>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/spaces.hh>

namespace fall_n::mat {

/// The kinematics of one family of fibers in the sections of a space.
///
/// A map names the space of its fibers, fiber_space_type, and what places a fiber in the section,
/// place_type. From the strain e of the section it gives the strain of a fiber, k_f = B_f e, and
/// it adds the response of a fiber to that of the section: w_f B_fᵀ t_f to the resultants and
/// w_f B_fᵀ D_f B_f to the tangent. The map writes these sums with its own expressions, so it
/// fixes their rounding. measure(at) is what a fiber adds to the measure of the section that the
/// closure reads: the area of a fiber of a beam, the thickness of a layer of a shell.
///
/// \tparam MapType    the map
/// \tparam Space  space of the section
template <class MapType, class Space>
concept FiberMap =
    ConstitutiveSpace<Space> && std::copy_constructible<MapType> &&
    requires {
        typename MapType::fiber_space_type;
        typename MapType::place_type;
    } && ConstitutiveSpace<typename MapType::fiber_space_type> &&
    requires(const MapType& map,
             const typename MapType::place_type& at,
             const typename Space::strain_type& e,
             const typename MapType::fiber_space_type::stress_type& stress,
             const SpaceTangent<typename MapType::fiber_space_type>& tangent,
             Eigen::Vector<double, static_cast<int>(Space::strain_type::num_components)>& s,
             SpaceTangent<Space>& D) {
        { map.strain(at, e) } -> std::same_as<typename MapType::fiber_space_type::strain_type>;
        { map.measure(at) } -> std::convertible_to<double>;
        map.add_stress(at, stress, s);
        map.add_tangent(at, tangent, D);
    };

/// What completes the response of the sections of a space in the components that their fibers
/// do not resolve.
///
/// A closure is called after the sums over the fibers. It receives the measure of the section,
/// the sum of the measures of its fibers, and writes its part of the resultants and of the
/// tangent.
///
/// \tparam Closure  the closure
/// \tparam Space    space of the section
template <class Closure, class Space>
concept SectionClosure =
    ConstitutiveSpace<Space> && std::copy_constructible<Closure> &&
    requires(const Closure& closure,
             const typename Space::strain_type& e,
             double measure,
             Eigen::Vector<double, static_cast<int>(Space::strain_type::num_components)>& s,
             SpaceTangent<Space>& D) {
        closure.complete_stress(e, measure, s);
        closure.complete_tangent(measure, D);
    };

/// The closure of a section whose fibers resolve every component.
struct NoClosure {
    /// Leaves the resultants as the fibers gave them.
    template <class StrainType, class Resultants>
    void complete_stress(const StrainType&, double, Resultants&) const noexcept
    {
    }

    /// Leaves the tangent as the fibers gave it.
    template <class TangentType>
    void complete_tangent(double, TangentType&) const noexcept
    {
    }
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

/// Where an axial fiber is in the section of a beam, from the centroid along the local axes of
/// the section, and the area it takes. A fiber of a 2D section gives y alone and keeps z = 0.
struct AxialPlace {
    /// Coordinate y from the centroid [L].
    double y{0.0};
    /// Coordinate z from the centroid [L].
    double z{0.0};
    /// Tributary area A_f [L²].
    double area{0.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const AxialPlace&) const = default;
};

/// Fibers along a beam under plane sections, each in uniaxial stress.
///
/// The strain of a fiber is ε₀ − z κ_y + y κ_z in 3D and ε₀ + y κ in 2D. The fibers give the
/// axial force and the bending moments, and leave shear and torsion to the closure.
struct AxialFibers {
    /// Space of a fiber.
    using fiber_space_type = Uniaxial;
    /// What places a fiber.
    using place_type = AxialPlace;

    /// Strain of a fiber at the generalized strain of the section.
    ///
    /// \param at  the fiber
    /// \param e   generalized strain of the section
    template <std::size_t N, std::size_t Dim>
        requires(N == 6 || N == 3 || N == 2)
    [[nodiscard]] Strain<1> strain(const AxialPlace& at, const BeamStrain<N, Dim>& e) const
    {
        Strain<1> k;
        if constexpr (N == 6) {
            k.set_components(e[0] - at.z * e[1] + at.y * e[2]);
        } else {
            k.set_components(e[0] + at.y * e[1]);
        }
        return k;
    }

    /// Area of a fiber.
    [[nodiscard]] double measure(const AxialPlace& at) const noexcept { return at.area; }

    /// The record of a fiber for output: its place and its axial strain, stress and tangent.
    ///
    /// \param at       the fiber
    /// \param strain   strain of the fiber
    /// \param stress   stress of the fiber at that strain
    /// \param tangent  tangent of the fiber at that strain
    [[nodiscard]] FiberSample sample(const AxialPlace& at,
                                     const Strain<1>& strain,
                                     const Stress<1>& stress,
                                     const SpaceTangent<Uniaxial>& tangent) const
    {
        return {.y = at.y,
                .z = at.z,
                .area = at.area,
                .strain_xx = strain.components(),
                .stress_xx = stress.components(),
                .tangent_xx = tangent(0, 0)};
    }

    /// Adds the stress of a fiber to the resultants N, M_y, M_z in 3D and N, M in 2D.
    ///
    /// \param at      the fiber
    /// \param stress  stress of the fiber
    /// \param s       resultants of the section
    template <int n>
        requires(n == 6 || n == 3 || n == 2)
    void
    add_stress(const AxialPlace& at, const Stress<1>& stress, Eigen::Vector<double, n>& s) const
    {
        const double sigma = stress.components();
        const double A = at.area;
        const double y = at.y;
        const double z = at.z;
        if constexpr (n == 6) {
            s[0] += sigma * A;
            s[1] += -sigma * z * A;
            s[2] += sigma * y * A;
        } else {
            s[0] += sigma * A;
            s[1] += sigma * y * A;
        }
    }

    /// Adds E_f A_f bᵀb to the tangent, b = [1, −z, y, 0, 0, 0] in 3D and [1, y] in 2D.
    ///
    /// \param at       the fiber
    /// \param tangent  tangent of the fiber
    /// \param D        tangent of the section
    template <class TangentType>
        requires(TangentType::RowsAtCompileTime == 6 || TangentType::RowsAtCompileTime == 3 ||
                 TangentType::RowsAtCompileTime == 2)
    void
    add_tangent(const AxialPlace& at, const SpaceTangent<Uniaxial>& tangent, TangentType& D) const
    {
        const double Et = tangent(0, 0);
        const double A = at.area;
        const double y = at.y;
        const double z = at.z;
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
};

/// One fiber of a family: where it is and what it is made of.
///
/// \tparam MapType  map of the family
template <class MapType>
struct SectionFiber {
    /// Place of the fiber in the section.
    typename MapType::place_type place{};
    /// Material of the fiber. Fibers built from the same object share their law.
    Material<typename MapType::fiber_space_type> material;
    /// Role of the fiber.
    FiberRole role{FiberRole::unknown};
};

/// One family of fibers of a section: its map and its fibers, in the order of the sums.
///
/// \tparam MapType  map of the family
template <class MapType>
struct FiberFamily {
    /// Kinematics of the fibers.
    MapType map;
    /// The fibers.
    std::vector<SectionFiber<MapType>> fibers;
};

/// What the source of a host context reads for a fiber: its family and the host of the section.
///
/// \tparam MapType  map of the family of the fiber
template <class MapType>
struct FiberHost {
    /// Host of the section, such as a beam element. Empty for a section on its own.
    AnyRef section_host;
    /// Fibers of the family in its order.
    const std::vector<SectionFiber<MapType>>* fibers{nullptr};
    /// Index in the family of each fiber of the material that asks, the same at every station.
    const std::vector<std::size_t>* members{nullptr};

    /// The fiber of a point of this host.
    ///
    /// \param at  point whose host is this one
    [[nodiscard]] const SectionFiber<MapType>& fiber(const HostPoint& at) const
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

/// One family of a layout: its map, its fibers and how they group by material.
template <class MapType>
struct FamilyData {
    using map_type = MapType;
    using fiber_space_type = typename MapType::fiber_space_type;

    /// Fibers of one material, by index in the family.
    struct Group {
        Material<fiber_space_type> material;
        std::vector<std::size_t> members;
        /// Number of fibers in the groups before this one.
        std::size_t offset;
        /// Tangent of the virgin material.
        SpaceTangent<fiber_space_type> initial;
    };
    /// Where a fiber lives: its group and its place in it.
    struct Seat {
        std::size_t group;
        std::size_t slot;
    };

    [[no_unique_address]] MapType map;
    std::vector<SectionFiber<MapType>> fibers;
    std::vector<Group> groups{};
    std::vector<Seat> seats{};
};

/// Groups the fibers of a family by material. Two fibers share a group when their materials are
/// the same object.
template <class MapType>
[[nodiscard]] FamilyData<MapType> group_family(FiberFamily<MapType> family)
{
    FamilyData<MapType> data{.map = std::move(family.map), .fibers = std::move(family.fibers)};
    for (std::size_t f = 0; f < data.fibers.size(); ++f) {
        const SectionFiber<MapType>& fiber = data.fibers[f];
        auto group = std::ranges::find_if(
            data.groups, [&](const auto& g) { return g.material == fiber.material; });
        if (group == data.groups.end()) {
            data.groups.push_back({fiber.material, {}, 0, fiber.material.initial_tangent()});
            group = data.groups.end() - 1;
        }
        data.seats.push_back(
            {static_cast<std::size_t>(group - data.groups.begin()), group->members.size()});
        group->members.push_back(f);
    }
    std::size_t offset = 0;
    for (auto& group : data.groups) {
        group.offset = offset;
        offset += group.members.size();
    }
    return data;
}

/// The description that the sections of a layout share.
template <class Space, class Closure, class... MapTypes>
struct SectionData {
    [[no_unique_address]] Closure closure;
    std::tuple<FamilyData<MapTypes>...> families;
    /// Sum of the measures of the fibers, family by family.
    double measure{0.0};
    std::size_t num_fibers{0};
    std::size_t num_groups{0};
    /// Tangent of the virgin section.
    SpaceTangent<Space> initial{};
};

/// Whether a space is that of the section of a beam.
template <class Space>
inline constexpr bool is_beam_space = false;
template <std::size_t N, std::size_t Dim>
inline constexpr bool is_beam_space<BeamSpace<N, Dim>> = true;

/// Block and point of a fiber of a family in section i.
struct FiberAddress {
    std::size_t block;
    std::size_t slot;
};
template <class MapType>
[[nodiscard]] FiberAddress
fiber_address(const FamilyData<MapType>& family, std::size_t i, std::size_t f) noexcept
{
    const auto& seat = family.seats[f];
    return {seat.group, i * family.groups[seat.group].members.size() + seat.slot};
}

/// Points of section i in the block of a group, and where their work values start.
struct GroupRange {
    std::size_t first;
    std::size_t offset;
    std::size_t count;
};
template <class MapType>
[[nodiscard]] GroupRange
group_range(const FamilyData<MapType>& family, std::size_t i, std::size_t g) noexcept
{
    const auto& group = family.groups[g];
    return {i * group.members.size(), group.offset, group.members.size()};
}

/// Index of a fiber of a family in its work values, which are ordered by group.
template <class MapType>
[[nodiscard]] std::size_t work_index(const FamilyData<MapType>& family, std::size_t f) noexcept
{
    const auto& seat = family.seats[f];
    return family.groups[seat.group].offset + seat.slot;
}

/// The state of the fibers of one family in the sections of a host, and their work values.
template <class MapType>
struct FamilyPoints {
    using fiber_space_type = typename MapType::fiber_space_type;

    /// One block per material of the family, with the fibers of every section.
    std::vector<Block<fiber_space_type>> blocks{};
    // Work values of the fibers of one section, ordered by group. Every verb writes them first.
    std::vector<typename fiber_space_type::strain_type> strain{};
    std::vector<typename fiber_space_type::stress_type> stress{};
    std::vector<SpaceTangent<fiber_space_type>> tangent{};
};

/// Tangent of the virgin section: the sums of the virgin fibers and the closure.
template <class Space, class Closure, class... MapTypes>
[[nodiscard]] SpaceTangent<Space>
virgin_section_tangent(const SectionData<Space, Closure, MapTypes...>& data)
{
    SpaceTangent<Space> D = SpaceTangent<Space>::Zero();
    const auto add = [&](const auto& family) {
        for (std::size_t f = 0; f < family.fibers.size(); ++f) {
            family.map.add_tangent(family.fibers[f].place,
                                   family.groups[family.seats[f].group].initial, D);
        }
    };
    std::apply([&](const auto&... family) { (add(family), ...); }, data.families);
    data.closure.complete_tangent(data.measure, D);
    return D;
}

/// A closure that describes its part of a beam section, describe(beam).
template <class Closure>
concept DescribingClosure =
    requires(const Closure& closure, BeamSnapshot& beam) { closure.describe(beam); };

/// A family whose map gives the sample of a fiber from its place, strain, stress and tangent.
template <class Family, class Points>
concept SampledFamily = requires(const Family& family, const Points& points, std::size_t f) {
    {
        family.map.sample(family.fibers[f].place, points.strain[f], points.stress[f],
                          points.tangent[f])
    } -> std::same_as<FiberSample>;
};

} // namespace detail

/// The sections of one host, with the state of their fibers.
///
/// A point is a section, at a station along a member or at a point of a surface. Its state is
/// its generalized strain e and the state (k_f, α_f) of each fiber. The fibers of one material
/// of a family share a Block. The sums run family by family, and inside a family over the fibers
/// in the order of the layout. Each fiber keeps its own trial, so a commit and a linearize after
/// respond evaluate no fiber again. A fiber is named by its index in the section, which counts
/// the fibers of the families one after the other.
///
/// \tparam Space    space of the section
/// \tparam Closure  closure of the components that no fiber resolves
/// \tparam MapTypes     maps of the families of fibers
template <ConstitutiveSpace Space, class Closure, class... MapTypes>
    requires SectionClosure<Closure, Space> && (FiberMap<MapTypes, Space> && ...)
class SectionPoints {
    using Data = detail::SectionData<Space, Closure, MapTypes...>;

public:
    /// Constitutive space of the section.
    using space_type = Space;
    /// Generalized strain of the section.
    using strain_type = typename Space::strain_type;
    /// Stress resultants of the section.
    using stress_type = typename Space::stress_type;
    /// Section tangent D = ∂s/∂e.
    using tangent_type = SpaceTangent<Space>;
    /// Accepted history of the sections, that of their fibers. A mat::History holds it.
    using history_type = detail::BlocksHistory;

    /// Virgin sections of a layout.
    ///
    /// \param data          the layout
    /// \param num_stations  number of sections
    /// \param host          host of the sections, read during the call only
    SectionPoints(std::shared_ptr<const Data> data, std::size_t num_stations, AnyRef host)
        : data_{std::move(data)}, num_stations_{num_stations}
    {
        each_family(*this, [&](const auto& family, auto& points) {
            using MapType = typename std::remove_cvref_t<decltype(family)>::map_type;
            points.blocks.reserve(family.groups.size());
            for (const auto& group : family.groups) {
                const FiberHost<MapType> fiber_host{host, &family.fibers, &group.members};
                points.blocks.push_back(
                    group.material.points(num_stations * group.members.size(), fiber_host));
            }
            points.strain.resize(family.fibers.size());
            points.stress.resize(family.fibers.size());
            points.tangent.resize(family.fibers.size());
        });
    }

    /// Number of sections.
    [[nodiscard]] std::size_t num_points() const noexcept { return num_stations_; }

    /// Number of fibers of one section, over its families.
    [[nodiscard]] std::size_t num_fibers() const noexcept { return data_->num_fibers; }

    /// Evaluates section i at the generalized strain k from its committed fibers.
    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        Resultants s = Resultants::Zero();
        if (tangent != nullptr) {
            tangent->setZero();
        }
        LawStatus status = LawStatus::solved;
        each_family(*this, [&](const auto& family, auto& points) {
            spread(family, points, k.strain);
            for (std::size_t g = 0; g < points.blocks.size(); ++g) {
                const auto [first, offset, count] = detail::group_range(family, i, g);
                const std::span fiber_tangents{points.tangent.data() + offset,
                                               tangent != nullptr ? count : 0};
                status = worst(status, points.blocks[g].respond(
                                           first, std::span{points.strain}.subspan(offset, count),
                                           std::span{points.stress}.subspan(offset, count),
                                           fiber_tangents));
            }
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                const std::size_t at = detail::work_index(family, f);
                family.map.add_stress(family.fibers[f].place, points.stress[at], s);
                if (tangent != nullptr) {
                    family.map.add_tangent(family.fibers[f].place, points.tangent[at], *tangent);
                }
            }
        });
        data_->closure.complete_stress(k.strain, data_->measure, s);
        if (tangent != nullptr) {
            data_->closure.complete_tangent(data_->measure, *tangent);
        }
        stress.set_components(s);
        return status;
    }

    /// Tangent of section i at k, from the trial of each fiber when it has one there.
    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent)
    {
        tangent.setZero();
        LawStatus status = LawStatus::solved;
        each_family(*this, [&](const auto& family, auto& points) {
            spread(family, points, k.strain);
            for (std::size_t g = 0; g < points.blocks.size(); ++g) {
                const auto [first, offset, count] = detail::group_range(family, i, g);
                status = worst(status, points.blocks[g].linearize(
                                           first, std::span{points.strain}.subspan(offset, count),
                                           std::span{points.tangent}.subspan(offset, count)));
            }
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                family.map.add_tangent(family.fibers[f].place,
                                       points.tangent[detail::work_index(family, f)], tangent);
            }
        });
        data_->closure.complete_tangent(data_->measure, tangent);
        return status;
    }

    /// Accepts k as the converged strain of section i: each fiber commits its own strain.
    LawStatus commit(std::size_t i, const LawCause<Space>& k)
    {
        LawStatus status = LawStatus::solved;
        each_family(*this, [&](const auto& family, auto& points) {
            spread(family, points, k.strain);
            for (std::size_t g = 0; g < points.blocks.size(); ++g) {
                const auto [first, offset, count] = detail::group_range(family, i, g);
                status = worst(status, points.blocks[g].commit(
                                           first, std::span{points.strain}.subspan(offset, count)));
            }
        });
        return status;
    }

    /// Discards the trial of every fiber.
    void revert()
    {
        each_family(*this, [](const auto&, auto& points) {
            for (auto& block : points.blocks) {
                block.revert();
            }
        });
    }

    /// Resultants of section i at k from the committed fibers. Nothing changes.
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const
    {
        Resultants s = Resultants::Zero();
        each_family(*this, [&](const auto& family, const auto& points) {
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                const auto& place = family.fibers[f].place;
                const auto [block, slot] = detail::fiber_address(family, i, f);
                const auto fiber_strain = family.map.strain(place, k.strain);
                family.map.add_stress(place, points.blocks[block].stress(slot, fiber_strain), s);
            }
        });
        data_->closure.complete_stress(k.strain, data_->measure, s);
        stress_type stress;
        stress.set_components(s);
        return stress;
    }

    /// Tangent of section i at k from the committed fibers. Nothing changes.
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const
    {
        tangent_type D = tangent_type::Zero();
        each_family(*this, [&](const auto& family, const auto& points) {
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                const auto& place = family.fibers[f].place;
                const auto [block, slot] = detail::fiber_address(family, i, f);
                const auto fiber_strain = family.map.strain(place, k.strain);
                family.map.add_tangent(place, points.blocks[block].tangent(slot, fiber_strain), D);
            }
        });
        data_->closure.complete_tangent(data_->measure, D);
        return D;
    }

    /// Tangent of the virgin section, whatever the history of its fibers.
    [[nodiscard]] tangent_type initial_tangent() const { return data_->initial; }

    /// A section has no variables of its own: its state is in its fibers.
    [[nodiscard]] AnyRef variables_ref(std::size_t) const noexcept { return {}; }

    /// \throws fall_n::Error of kind unsupported always: see set_fiber_variables
    void set_variables(std::size_t, AnyRef)
    {
        throw Error{ErrorKind::unsupported,
                    "fall_n::mat::SectionPoints: set the variables of each fiber instead"};
    }

    /// Accepted history of the sections: that of every fiber. See mat::History.
    [[nodiscard]] history_type history() const
    {
        history_type out;
        history(out);
        return out;
    }

    /// The same into a value whose memory is used again.
    ///
    /// \param out  receives the history
    void history(history_type& out) const
    {
        out.count = num_stations_;
        out.blocks.resize(data_->num_groups);
        std::size_t at = 0;
        each_family(*this, [&](const auto&, const auto& points) {
            for (const auto& block : points.blocks) {
                block.history(out.blocks[at++]);
            }
        });
    }

    /// Whether take_history takes a history: the one of as many sections, whose fibers are in
    /// as many groups of the same sizes and materials of the same types. The places of the
    /// fibers are not compared: fiber f takes the history of fiber f.
    ///
    /// \param history  history of sections of fibers
    [[nodiscard]] bool can_take_history(const history_type& history) const
    {
        if (history.count != num_stations_ || history.blocks.size() != data_->num_groups) {
            return false;
        }
        bool all = true;
        std::size_t at = 0;
        each_family(*this, [&](const auto&, const auto& points) {
            for (const auto& block : points.blocks) {
                all = block.can_take_history(history.blocks[at++]) && all;
            }
        });
        return all;
    }

    /// Replaces the committed state of every fiber by the one of a history and discards the
    /// trials. The layout and the materials stay.
    ///
    /// \param history  history of sections of fibers
    /// \return  false, and no fiber changed, when can_take_history(history) is false
    [[nodiscard]] bool take_history(const history_type& history)
    {
        if (!can_take_history(history)) {
            return false;
        }
        std::size_t at = 0;
        each_family(*this, [&](const auto&, auto& points) {
            for (auto& block : points.blocks) {
                (void)block.take_history(history.blocks[at++]);
            }
        });
        return true;
    }

    /// A section exports through its fibers.
    void fields(std::size_t, FieldSink&) const noexcept {}

    /// The fields of fiber f of section i.
    void fiber_fields(std::size_t i, std::size_t f, FieldSink& out) const
    {
        at_fiber(*this, f, [&](const auto& family, const auto& points, std::size_t local) {
            const auto [block, slot] = detail::fiber_address(family, i, local);
            points.blocks[block].fields(slot, out);
        });
    }

    /// Committed variables of fiber f of section i.
    [[nodiscard]] AnyRef fiber_variables(std::size_t i, std::size_t f) const
    {
        AnyRef alpha;
        at_fiber(*this, f, [&](const auto& family, const auto& points, std::size_t local) {
            const auto [block, slot] = detail::fiber_address(family, i, local);
            alpha = points.blocks[block].variables_ref(slot);
        });
        return alpha;
    }

    /// Replaces the committed variables of fiber f of section i.
    void set_fiber_variables(std::size_t i, std::size_t f, AnyRef alpha)
    {
        at_fiber(*this, f, [&](const auto& family, auto& points, std::size_t local) {
            const auto [block, slot] = detail::fiber_address(family, i, local);
            points.blocks[block].set_variables(slot, alpha);
        });
    }

    /// Properties of the section and samples of its fibers at the strain e, from the committed
    /// fibers. Nothing changes.
    ///
    /// The section of a beam gives its area and its axial modulus EA/A of the virgin section,
    /// and its closure adds what it describes. A family gives one sample per fiber when its map
    /// has sample(), as AxialFibers has, each with the index of the fiber in the section.
    ///
    /// \param i  section
    /// \param e  generalized strain of the section
    [[nodiscard]] SectionSnapshot section_snapshot(std::size_t i, const strain_type& e) const
    {
        SectionSnapshot snapshot;
        if constexpr (detail::is_beam_space<Space>) {
            BeamSnapshot beam;
            beam.area = data_->measure;
            beam.young_modulus = data_->measure > 0.0 ? data_->initial(0, 0) / data_->measure : 0.0;
            if constexpr (detail::DescribingClosure<Closure>) {
                data_->closure.describe(beam);
            }
            snapshot.beam = beam;
        }
        std::size_t first = 0;
        each_family(*this, [&](const auto& family, const auto& points) {
            if constexpr (detail::SampledFamily<std::remove_cvref_t<decltype(family)>,
                                                std::remove_cvref_t<decltype(points)>>) {
                snapshot.fibers.reserve(snapshot.fibers.size() + family.fibers.size());
                for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                    const auto& fiber = family.fibers[f];
                    const auto [block, slot] = detail::fiber_address(family, i, f);
                    const auto k = family.map.strain(fiber.place, e);
                    FiberSample sample =
                        family.map.sample(fiber.place, k, points.blocks[block].stress(slot, k),
                                          points.blocks[block].tangent(slot, k));
                    sample.fiber_index = first + f;
                    sample.role = fiber.role;
                    sample.fields = points.blocks[block].named_fields(slot);
                    sample.demand = points.blocks[block].demand(slot);
                    sample.criterion = points.blocks[block].demand_name(slot);
                    snapshot.fibers.push_back(sample);
                }
            }
            first += family.fibers.size();
        });
        return snapshot;
    }

    /// Whether the fibers keep internal variables, so that a commit changes them.
    [[nodiscard]] bool has_memory() const
    {
        bool any = false;
        each_family(*this, [&](const auto&, const auto& points) {
            for (const auto& block : points.blocks) {
                any = any || block.has_memory();
            }
        });
        return any;
    }

    /// Whether promote() would accept the trials: every fiber of every section has the solved
    /// response of a respond that nothing discarded.
    [[nodiscard]] bool can_promote() const
    {
        bool all = true;
        each_family(*this, [&](const auto&, const auto& points) {
            for (const auto& block : points.blocks) {
                all = all && block.can_promote();
            }
        });
        return all;
    }

    /// Accepts the last trial of every fiber of every section as its committed state without
    /// evaluating a law. A host calls it when it commits at the kinematics of its last
    /// evaluation of all its sections.
    ///
    /// \return  whether the trials were accepted; when false no fiber changed
    [[nodiscard]] bool promote()
    {
        if (!can_promote()) {
            return false;
        }
        each_family(*this, [](const auto&, auto& points) {
            for (auto& block : points.blocks) {
                (void)block.promote();
            }
        });
        return true;
    }

    /// Largest demand of the criteria of the fibers of section i.
    [[nodiscard]] double demand(std::size_t i) const
    {
        double largest = 0.0;
        each_family(*this, [&](const auto& family, const auto& points) {
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                const auto [block, slot] = detail::fiber_address(family, i, f);
                largest = std::max(largest, points.blocks[block].demand(slot));
            }
        });
        return largest;
    }

    /// Name of the criterion that gives demand(i): the one of the fiber with the largest demand.
    /// Empty when that criterion declares none or no fiber has a demand.
    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        double largest = 0.0;
        std::string_view name{};
        each_family(*this, [&](const auto& family, const auto& points) {
            for (std::size_t f = 0; f < family.fibers.size(); ++f) {
                const auto [block, slot] = detail::fiber_address(family, i, f);
                const double demand = points.blocks[block].demand(slot);
                if (demand > largest) {
                    largest = demand;
                    name = points.blocks[block].demand_name(slot);
                }
            }
        });
        return name;
    }

private:
    static constexpr int num_components = static_cast<int>(strain_type::num_components);
    using Resultants = Eigen::Vector<double, num_components>;

    /// Calls visit(family of the layout, its points) for every family, in order.
    template <class Self, class Visit>
    static void each_family(Self& self, Visit&& visit)
    {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (visit(std::get<I>(self.data_->families), std::get<I>(self.families_)), ...);
        }(std::index_sequence_for<MapTypes...>{});
    }

    /// Calls visit(family, its points, index in the family) for fiber f of the section.
    template <class Self, class Visit>
    static void at_fiber(Self& self, std::size_t f, Visit&& visit)
    {
        std::size_t first = 0;
        bool found = false;
        each_family(self, [&](const auto& family, auto& points) {
            if (!found && f < first + family.fibers.size()) {
                visit(family, points, f - first);
                found = true;
            }
            first += family.fibers.size();
        });
    }

    /// Writes the strain of every fiber of a family at the strain e of the section, by group.
    template <class Family, class Points>
    static void spread(const Family& family, Points& points, const strain_type& e)
    {
        for (std::size_t f = 0; f < family.fibers.size(); ++f) {
            points.strain[detail::work_index(family, f)] =
                family.map.strain(family.fibers[f].place, e);
        }
    }

    std::shared_ptr<const Data> data_;
    std::tuple<detail::FamilyPoints<MapTypes>...> families_;
    std::size_t num_stations_{0};
};

/// A fiber section: its families of fibers and the closure of what they do not resolve.
///
/// It is a material of the space of its resultants. It has no state, and the sections it makes
/// have one, which is the state of their fibers. Each family has a map, which fixes the space of
/// its fibers, so a section can hold fibers of several spaces. Fibers of a family whose material
/// is the same object are evaluated together over one law, so a section is built from a few
/// materials and not from one per fiber.
///
/// \code
/// const Material steel{MenegottoPinto{bar}};
/// const Material concrete{KentPark{core}};
/// const SectionLayout<Timoshenko3D, ShearTorsion, AxialFibers> column{closure, fibers};
/// \endcode
///
/// \tparam Space    space of the section, such as Timoshenko3D
/// \tparam Closure  closure of the components that no fiber resolves, such as ShearTorsion
/// \tparam MapTypes     maps of the families of fibers, such as AxialFibers
template <ConstitutiveSpace Space, class Closure, class... MapTypes>
    requires SectionClosure<Closure, Space> && (FiberMap<MapTypes, Space> && ...) &&
             (sizeof...(MapTypes) > 0)
class SectionLayout {
    using Data = detail::SectionData<Space, Closure, MapTypes...>;

public:
    /// Constitutive space of the section.
    using space_type = Space;
    /// The sections that the layout makes.
    using points_type = SectionPoints<Space, Closure, MapTypes...>;

    /// Section of some families.
    ///
    /// \param closure   closure of the components that no fiber resolves
    /// \param families  the families, in the order of the sums and of the index of a fiber
    explicit SectionLayout(Closure closure, FiberFamily<MapTypes>... families)
        : data_{std::make_shared<const Data>(assemble(std::move(closure), std::move(families)...))}
    {
    }

    /// Section of some families whose maps need no value: one list of fibers per family.
    ///
    /// \param closure  closure of the components that no fiber resolves
    /// \param fibers   the fibers of each family, in the order of the sums and of the output
    explicit SectionLayout(Closure closure, std::vector<SectionFiber<MapTypes>>... fibers)
        requires(std::default_initializable<MapTypes> && ...)
        : SectionLayout{std::move(closure), FiberFamily<MapTypes>{MapTypes{}, std::move(fibers)}...}
    {
    }

    /// Virgin sections for a host.
    ///
    /// \param num_points  number of sections
    /// \param host        host of the sections, read during the call only
    [[nodiscard]] points_type points(std::size_t num_points, AnyRef host) const
    {
        return points_type{data_, num_points, host};
    }

    /// One virgin section on its own, with the types of its families visible. It keeps its
    /// strain.
    [[nodiscard]] MaterialPoint<Space, points_type> point() const
    {
        return MaterialPoint<Space, points_type>{points(1, AnyRef{})};
    }

    /// Tangent of the virgin section.
    [[nodiscard]] SpaceTangent<Space> initial_tangent() const { return data_->initial; }

    /// Fibers of family I in its order.
    template <std::size_t I = 0>
        requires(I < sizeof...(MapTypes))
    [[nodiscard]] const auto& fibers() const noexcept
    {
        return std::get<I>(data_->families).fibers;
    }

    /// Number of fibers, over the families.
    [[nodiscard]] std::size_t num_fibers() const noexcept { return data_->num_fibers; }

    /// Number of different materials among the fibers, counted family by family.
    [[nodiscard]] std::size_t num_materials() const noexcept { return data_->num_groups; }

    /// Sum of the measures of the fibers: the area A = Σ A_f of the section of a beam [L²].
    [[nodiscard]] double measure() const noexcept { return data_->measure; }

    /// The closure.
    [[nodiscard]] const Closure& closure() const noexcept { return data_->closure; }

private:
    [[nodiscard]] static Data assemble(Closure closure, FiberFamily<MapTypes>... families)
    {
        Data data{.closure = std::move(closure),
                  .families = std::make_tuple(detail::group_family(std::move(families))...)};
        const auto count = [&](const auto& family) {
            for (const auto& fiber : family.fibers) {
                data.measure += family.map.measure(fiber.place);
            }
            data.num_fibers += family.fibers.size();
            data.num_groups += family.groups.size();
        };
        std::apply([&](const auto&... family) { (count(family), ...); }, data.families);
        data.initial = detail::virgin_section_tangent(data);
        return data;
    }

    std::shared_ptr<const Data> data_;
};

/// The fiber section of a space, with the closure and the maps of its families taken from the
/// arguments: the space is the one template argument to write.
///
/// \code
/// const auto column = make_section<Timoshenko3D>(ShearTorsion{.G = G, .J = J}, fibers);
/// \endcode
///
/// \tparam Space   space of the section, such as Timoshenko3D
/// \param closure  closure of the components that no fiber resolves
/// \param fibers   the fibers of each family, in the order of the sums and of the output
template <ConstitutiveSpace Space, class Closure, class... MapTypes>
    requires SectionClosure<Closure, Space> && (FiberMap<MapTypes, Space> && ...) &&
             (sizeof...(MapTypes) > 0) && (std::default_initializable<MapTypes> && ...)
[[nodiscard]] SectionLayout<Space, Closure, MapTypes...>
make_section(Closure closure, std::vector<SectionFiber<MapTypes>>... fibers)
{
    return SectionLayout<Space, Closure, MapTypes...>{std::move(closure), std::move(fibers)...};
}

} // namespace fall_n::mat
