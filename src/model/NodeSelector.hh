#ifndef FALL_N_NODE_SELECTOR_HH
#define FALL_N_NODE_SELECTOR_HH

/// \file
/// Node selectors of namespace fall_n::bc: the concept NodeSelector, the geometric predicates
/// PlaneSelector, BoxSelector and SphereSelector, the id list Ids, and the combinators
/// SelectorAnd, SelectorOr and SelectorNot with their builders select_and, select_or and
/// select_not. Model::constrain_where and Model::constrain_dof_where take any of them, or any
/// other callable from a node to bool, and constrain the nodes it selects.

#include <array>
#include <cmath>
#include <cstddef>
#include <concepts>
#include <vector>
#include <algorithm>
#include <initializer_list>
#include <utility>

namespace fall_n::bc {

/// Callable that tells whether a node is selected: s(n) converts to bool for a const S and a
/// const NodeT.
///
/// The selectors of this file model it for every node type with coord(i), and Ids for every
/// node type with id(). Lambdas and std::function objects model it too. Selectors are small
/// value types passed as template arguments, so a call involves no virtual dispatch.
/// Model::constrain_where and Model::constrain_dof_where take a selector by forwarding
/// reference and do not state this concept.
///
/// \code
/// model.constrain_dof_where(fall_n::bc::PlaneSelector{.axis = 0, .at = 0.0}, 0);  // u_x on x = 0
/// model.constrain_where([](const auto& n) { return n.coord(2) > 5.0; });       // nodes with z > 5
/// model.constrain_where(fall_n::bc::select_and(fall_n::bc::PlaneSelector{0, 0.0},
///                                              fall_n::bc::PlaneSelector{1, 0.0}));  // the z axis
/// \endcode
///
/// \tparam S      the selector type
/// \tparam NodeT  the node type, such as fall_n::Node<dim>
template <typename S, typename NodeT>
concept NodeSelector = requires(const S& s, const NodeT& n) {
    { s(n) } -> std::convertible_to<bool>;
};


/// Selects the nodes on the coordinate plane x_axis = at: |x_axis − at| < atol.
///
/// The test is strict, while BoxSelector and SphereSelector include their bound.
///
/// \code
/// fall_n::bc::PlaneSelector base{.axis = 2, .at = 0.0};                  // nodes with z = 0
/// fall_n::bc::PlaneSelector top{.axis = 2, .at = 3.2, .atol = 1.0e-4};   // nodes with z = 3.2
/// \endcode
struct PlaneSelector {
    /// Index of the coordinate axis normal to the plane: 0 = x, 1 = y, 2 = z. It must lie in
    /// 0 ≤ axis < dim of the node (not checked).
    int    axis;
    double at;  ///< coordinate of the plane along `axis` [L]
    /// Absolute tolerance on |x_axis − at| [L], 10⁻⁶ by default. It does not scale with the
    /// model: 10⁻⁶ is 1 µm when lengths are in meters. It must exceed the round-off of the
    /// coordinates and stay below the distance from the plane to the next layer of nodes.
    double atol = 1.0e-6;

    /// Tells whether the node lies on the plane.
    ///
    /// \tparam NodeT  node type with coord(i) [L], such as fall_n::Node<dim>
    /// \param node    the node; only read
    /// \return |node.coord(axis) − at| < atol
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        return std::abs(node.coord(axis) - at) < atol;
    }
};


/// Selects the nodes in the axis-aligned box with corners lo and hi, enlarged by atol on every
/// side: lo_i − atol ≤ x_i ≤ hi_i + atol for every i < dim.
///
/// \code
/// fall_n::bc::BoxSelector<3> slab{.lo = {0.0, 0.0, 0.0}, .hi = {2.0, 2.0, 0.5}};
/// \endcode
///
/// \tparam dim  number of coordinates tested, at most the dimension of the node
template <std::size_t dim>
struct BoxSelector {
    /// Corner with the lowest coordinates [L]. lo_i ≤ hi_i is expected (not checked); a box
    /// with lo_i > hi_i + 2 atol selects nothing.
    std::array<double, dim> lo;
    std::array<double, dim> hi;  ///< corner with the highest coordinates [L]
    double atol = 1.0e-6;  ///< absolute tolerance added on every side of the box [L]

    /// Tells whether the node lies in the enlarged box.
    ///
    /// \tparam NodeT  node type with coord(i) [L], such as fall_n::Node<dim>
    /// \param node    the node; only read
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        for (std::size_t i = 0; i < dim; ++i) {
            if (node.coord(i) < lo[i] - atol ||
                node.coord(i) > hi[i] + atol)
                return false;
        }
        return true;
    }
};


/// Selects the nodes in the closed ball of a given center and radius, enlarged by atol:
/// ‖x − center‖ ≤ radius + atol, with the Euclidean norm over the first dim coordinates.
///
/// \tparam dim  number of coordinates tested, at most the dimension of the node
template <std::size_t dim>
struct SphereSelector {
    std::array<double, dim> center;  ///< center of the ball [L]
    double radius;                   ///< radius of the ball [L], nonnegative
    double atol = 1.0e-6;            ///< absolute tolerance added to the radius [L]

    /// Tells whether the node lies in the enlarged ball.
    ///
    /// \tparam NodeT  node type with coord(i) [L], such as fall_n::Node<dim>
    /// \param node    the node; only read
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        double r2 = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            double d = node.coord(i) - center[i];
            r2 += d * d;
        }
        return std::sqrt(r2) <= radius + atol;
    }
};


/// Selects the nodes whose user id is in a list.
///
/// The call searches the list from the start; repeated ids are harmless.
struct Ids {
    std::vector<std::size_t> ids;  ///< user ids of the selected nodes, as Node::id() returns them

    /// Selector of the ids of a braced list, such as Ids{0, 5, 12}.
    ///
    /// \param id_list  the user ids; copied
    Ids(std::initializer_list<std::size_t> id_list)
        : ids(id_list) {}

    /// Selector of the ids held in a vector.
    ///
    /// \param id_vec  the user ids; moved into the selector
    explicit Ids(std::vector<std::size_t> id_vec)
        : ids(std::move(id_vec)) {}

    /// Tells whether the user id of the node is in the list.
    ///
    /// \tparam NodeT  node type with id(), such as fall_n::Node<dim>
    /// \param node    the node; only read
    template <typename NodeT>
    bool operator()(const NodeT& node) const {
        return std::find(ids.begin(), ids.end(), node.id()) != ids.end();
    }
};


/// Selects the nodes that both a and b select: a(n) && b(n), with b not called when a(n) is
/// false.
///
/// \tparam A, B  selector types, models of NodeSelector for the node type at hand
template <typename A, typename B>
struct SelectorAnd {
    A a;  ///< first selector, held by value
    B b;  ///< second selector, held by value

    /// Tells whether both selectors select the node.
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        return a(node) && b(node);
    }
};

/// Selects the nodes that a or b selects: a(n) || b(n), with b not called when a(n) is true.
///
/// \tparam A, B  selector types, models of NodeSelector for the node type at hand
template <typename A, typename B>
struct SelectorOr {
    A a;  ///< first selector, held by value
    B b;  ///< second selector, held by value

    /// Tells whether at least one of the selectors selects the node.
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        return a(node) || b(node);
    }
};

/// Selects the nodes that s does not select: !s(n).
///
/// \tparam S  selector type, a model of NodeSelector for the node type at hand
template <typename S>
struct SelectorNot {
    S s;  ///< the negated selector, held by value

    /// Tells whether the selector rejects the node.
    template <typename NodeT>
    constexpr bool operator()(const NodeT& node) const {
        return !s(node);
    }
};

/// Selector of the nodes that both a and b select.
///
/// \param a, b  the selectors; moved into the result
/// \return SelectorAnd<A, B>{a, b}
template <typename A, typename B>
constexpr auto select_and(A a, B b) {
    return SelectorAnd<A, B>{std::move(a), std::move(b)};
}

/// Selector of the nodes that a or b selects.
///
/// \param a, b  the selectors; moved into the result
/// \return SelectorOr<A, B>{a, b}
template <typename A, typename B>
constexpr auto select_or(A a, B b) {
    return SelectorOr<A, B>{std::move(a), std::move(b)};
}

/// Selector of the nodes that s does not select.
///
/// \param s  the selector; moved into the result
/// \return SelectorNot<S>{s}
template <typename S>
constexpr auto select_not(S s) {
    return SelectorNot<S>{std::move(s)};
}

}  // namespace fall_n::bc

#endif // FALL_N_NODE_SELECTOR_HH
