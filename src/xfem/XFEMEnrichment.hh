#ifndef FALL_N_XFEM_ENRICHMENT_HH
#define FALL_N_XFEM_ENRICHMENT_HH

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fall_n/util/Label.hh>

namespace fall_n::xfem {

enum class Side {
    negative = -1,
    on_interface = 0,
    positive = 1
};

[[nodiscard]] constexpr double heaviside(
    double phi,
    double tolerance = 1.0e-12) noexcept
{
    if (phi > tolerance) {
        return 1.0;
    }
    if (phi < -tolerance) {
        return -1.0;
    }
    return 0.0;
}

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

[[nodiscard]] constexpr Side side_of(
    double phi,
    double tolerance = 1.0e-12) noexcept
{
    if (phi > tolerance) {
        return Side::positive;
    }
    if (phi < -tolerance) {
        return Side::negative;
    }
    return Side::on_interface;
}

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

struct PlaneLevelSet {
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::UnitX();

    PlaneLevelSet() = default;

    PlaneLevelSet(Eigen::Vector3d point_on_crack,
                       Eigen::Vector3d crack_normal)
        : point{std::move(point_on_crack)}
    {
        const double n = crack_normal.norm();
        if (n <= 1.0e-14) {
            throw std::invalid_argument(
                "PlaneCrackLevelSet requires a non-zero crack normal.");
        }
        normal = crack_normal / n;
    }

    [[nodiscard]] double signed_distance(
        const Eigen::Vector3d& x) const noexcept
    {
        return normal.dot(x - point);
    }

    [[nodiscard]] Side side(
        const Eigen::Vector3d& x,
        double tolerance = 1.0e-12) const noexcept
    {
        return detail::side_of(signed_distance(x), tolerance);
    }
};

enum class PlaneSource {
    unspecified = 0,
    prescribed = 1,
    automatic = 2,
    macro_inferred = 3
};

// Origin of a crack plane. Planes given as plain level sets carry no
// declared source and print as "unspecified".
[[nodiscard]] constexpr std::array<util::Label<PlaneSource>, 4> labels(PlaneSource) noexcept
{
    using enum PlaneSource;
    return {{{unspecified, "unspecified"},
             {prescribed, "prescribed"},
             {automatic, "automatic"},
             {macro_inferred, "macro_inferred"}}};
}
static_assert(util::is_complete(labels(PlaneSource{})));

[[nodiscard]] constexpr std::string_view to_string(PlaneSource source) noexcept
{
    return util::to_string(source);
}

[[nodiscard]] constexpr int source_id(PlaneSource source) noexcept
{
    return static_cast<int>(source);
}

struct CrackPlane {
    PlaneLevelSet level_set{};
    int id{1};
    int sequence{1};
    PlaneSource source{PlaneSource::unspecified};
    int activation_step{0};
    double activation_time{0.0};
    bool active{true};

    CrackPlane() = default;

    CrackPlane(PlaneLevelSet plane,
                   int id,
                   int sequence,
                   PlaneSource plane_source =
                       PlaneSource::prescribed,
                   int step = 0,
                   double time = 0.0,
                   bool is_active = true)
        : level_set{std::move(plane)},
          id{id},
          sequence{sequence},
          source{plane_source},
          activation_step{step},
          activation_time{time},
          active{is_active}
    {}
};

struct Enrichment {
    PlaneLevelSet level_set{};
    double atol{1.0e-12};

    [[nodiscard]] double operator()(
        const Eigen::Vector3d& x,
        const Eigen::Vector3d& enriched_node_position) const noexcept
    {
        // Shifted enrichment preserves the ordinary nodal interpolation value:
        // psi_I(x) = H(phi(x)) - H(phi(x_I)).
        return heaviside(level_set.signed_distance(x), atol) -
               heaviside(
                   level_set.signed_distance(enriched_node_position),
                   atol);
    }
};

[[nodiscard]] inline bool is_cut(
    std::span<const Eigen::Vector3d> nodes,
    std::span<const std::size_t> connectivity,
    const PlaneLevelSet& crack,
    double tolerance = 1.0e-12)
{
    bool has_positive = false;
    bool has_negative = false;
    bool has_interface_node = false;

    for (const std::size_t node_id : connectivity) {
        if (node_id >= nodes.size()) {
            throw std::out_of_range(
                "XFEM connectivity references a node outside the coordinate array.");
        }
        switch (crack.side(nodes[node_id], tolerance)) {
            case Side::positive:
                has_positive = true;
                break;
            case Side::negative:
                has_negative = true;
                break;
            case Side::on_interface:
                has_interface_node = true;
                break;
        }
    }

    return (has_positive && has_negative) ||
           (has_interface_node && (has_positive || has_negative));
}

[[nodiscard]] inline std::vector<bool> mark_enriched(
    std::span<const Eigen::Vector3d> nodes,
    std::span<const std::vector<std::size_t>> element_connectivity,
    const PlaneLevelSet& crack,
    double tolerance = 1.0e-12)
{
    std::vector<bool> enriched(nodes.size(), false);

    for (const auto& element : element_connectivity) {
        if (!is_cut(
                nodes,
                std::span<const std::size_t>{element.data(), element.size()},
                crack,
                tolerance)) {
            continue;
        }
        for (const std::size_t node_id : element) {
            if (node_id >= enriched.size()) {
                throw std::out_of_range(
                    "XFEM connectivity references a node outside the enrichment mask.");
            }
            enriched[node_id] = true;
        }
    }

    return enriched;
}

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_ENRICHMENT_HH
