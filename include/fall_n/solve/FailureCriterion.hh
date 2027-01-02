// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Demand criteria of an element: FailureCriterion, the interface that gives the demand ratio
/// of an element and of its fibers (ElementDemand, FiberDemand), and CustomCriterion for a
/// measure of the element given as a callable, such as a drift. The criteria of the fibers
/// belong to their materials (mat::PointCriterion), and solve::PointDemand gathers their
/// demand. ElementCriterion is the concept of a criterion of one element type, the one that
/// pause_on_damage and io::DamageTracker take. io::DamageTracker ranks the elements by their
/// ratio during a run.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/Element.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/util/log.hh>

namespace fall_n::solve {

/// Demand of one element: its largest ratio and where it occurs.
struct ElementDemand {
    std::size_t element{0}; ///< index of the element in model.elements()
    /// Largest demand ratio over the fibers or the material points of the element [-], ≥ 0.
    double ratio{0.0};
    /// Index of the section station, or of the material point, with the largest ratio.
    std::size_t point_id{0};
    /// Index of the fiber of that station with the largest ratio; 0 for an element read by
    /// its material points.
    std::size_t fiber{0};
    /// Label of the limit that governs the ratio: for solve::PointDemand, the name of the
    /// criterion of the governing fiber. "unknown" when the criterion sets none.
    std::string trigger{"unknown"};

    /// Orders by ratio, larger first when used with std::greater.
    bool operator>(const ElementDemand& other) const noexcept { return ratio > other.ratio; }
};

/// Demand of one fiber, with the fiber state it was computed from.
struct FiberDemand {
    std::size_t element{0};  ///< index of the element in model.elements()
    std::size_t point_id{0}; ///< index of the section station in the element
    std::size_t fiber{0};    ///< index of the fiber in the section
    ///@{
    /// Centroid y and z on the local section axes [L] and area [L²].
    double y{0.0}, z{0.0}, area{0.0};
    ///@}
    mat::FiberRole role{mat::FiberRole::unknown}; ///< material role of the fiber
    double strain_xx{0.0};                        ///< axial strain ε of the fiber [-]
    double stress_xx{0.0};                        ///< axial stress σ of the fiber [F/L²]
    double ratio{0.0};                            ///< demand ratio of the fiber [-], ≥ 0
    std::string trigger{"unknown"};               ///< label of the limit that governs the ratio

    /// Orders by ratio, larger first when used with std::greater.
    bool operator>(const FiberDemand& other) const noexcept { return ratio > other.ratio; }
};

/// Interface of a demand criterion: maps the state of an element to a ratio ≥ 0, with 1 at the
/// limit of the criterion.
///
/// The interface takes the type-erased handle of a three-dimensional element, Element<3>.
/// solve::PointDemand reads its section_snapshots(), the fiber states that the element holds at
/// each section station, with the demand that the criteria of their materials gave at the last
/// accepted step, and the demand of its material points. CustomCriterion gives any other
/// measure of the element. A criterion of another element type needs no interface: see
/// ElementCriterion.
class FailureCriterion {
public:
    /// Virtual, so that an owner deletes a criterion through the base.
    virtual ~FailureCriterion() = default;

    /// Name of the criterion, written into Trigger::criterion and logged by DamageTracker.
    [[nodiscard]] virtual std::string name() const = 0;

    /// Largest demand ratio of one element and where it occurs.
    ///
    /// \param elem        the element, type-erased
    /// \param elem_index  index of the element in model.elements(), copied into the result
    /// \param u_local     displacement vector of the current state; not owned. pause_on_damage
    ///                    and io::DamageTracker pass the local vector Model::displacement(),
    ///                    with the prescribed values in it.
    /// \return the demand of the element; ratio 0 and indices 0 when no fiber has demand
    [[nodiscard]] virtual ElementDemand
    evaluate(const Element<3>& elem, std::size_t elem_index, petsc::DofField u_local) const = 0;

    /// Demand of every fiber of every section station of one element.
    ///
    /// The default returns an empty vector, for criteria without a fiber-level measure.
    ///
    /// \return one FiberDemand per fiber, by station and then by fiber
    [[nodiscard]] virtual std::vector<FiberDemand> evaluate_fibers(
        const Element<3>& /*elem*/, std::size_t /*elem_index*/, petsc::DofField /*u_local*/) const
    {
        return {};
    }

    /// Copy of the criterion with its parameters, for owners that store it polymorphically.
    [[nodiscard]] virtual std::unique_ptr<FailureCriterion> clone() const = 0;
};

/// Criterion defined by a callable, without subclassing.
///
/// \code
/// auto criterion = fall_n::solve::make_damage_criterion(
///     "drift_ratio",
///     [](const fall_n::Element<3>& elem, std::size_t idx, fall_n::petsc::DofField u) {
///         return fall_n::solve::ElementDemand{.element = idx, .ratio = 0.0};
///     });
/// \endcode
///
/// evaluate_fibers keeps the default of FailureCriterion (empty).
class CustomCriterion : public FailureCriterion {
    /// Signature of the callable: (element, index in model.elements(), displacement vector).
    using EvalFn = std::function<ElementDemand(const Element<3>&, std::size_t, petsc::DofField)>;
    std::string name_; ///< name returned by name()
    EvalFn fn_;        ///< the callable that evaluate forwards to

public:
    /// Criterion with a name and the callable that computes it.
    ///
    /// \param name  name of the criterion
    /// \param fn    callable that computes the demand of one element; must not be empty (not
    ///              checked)
    CustomCriterion(std::string name, EvalFn fn) : name_(std::move(name)), fn_(std::move(fn)) {}

    /// The name given to the constructor.
    [[nodiscard]] std::string name() const override { return name_; }

    /// Forwards the three arguments to the callable and returns its result.
    [[nodiscard]] ElementDemand
    evaluate(const Element<3>& elem, std::size_t elem_index, petsc::DofField u_local) const override
    {
        return fn_(elem, elem_index, u_local);
    }

    /// Copy with a copy of the callable.
    [[nodiscard]] std::unique_ptr<FailureCriterion> clone() const override
    {
        return std::make_unique<CustomCriterion>(*this);
    }
};

/// Builds a CustomCriterion from a name and a callable.
///
/// \tparam Fn   callable convertible to
///              std::function<ElementDemand(const Element<3>&, std::size_t, petsc::DofField)>
/// \param name  name of the criterion
/// \param fn    the callable, moved or copied into the criterion
/// \return the criterion, by value
template <typename Fn>
auto make_damage_criterion(std::string name, Fn&& fn)
{
    return CustomCriterion(std::move(name), std::forward<Fn>(fn));
}

/// Criterion of the elements of type E: an object with a name and the demand of one element.
///
/// \code
/// std::string name() const;
/// ElementDemand evaluate(const E& element, std::size_t index, petsc::DofField u_local) const;
/// \endcode
///
/// evaluate takes the element type itself. A criterion written for the handle Element<3> is a
/// criterion of the models of that handle, and an element of another type is not converted to
/// it. FailureCriterion and the classes derived from it model the concept for Element<3>,
/// solve::PointDemand also for every element that models elem::DemandReporting, and a class of
/// the user for the element type that its evaluate takes.
/// pause_on_damage and io::DamageTracker take any criterion of the element type of their model.
///
/// \tparam C  criterion type
/// \tparam E  element type, Model::element_type, or the read-only elem::ElementRef in a model of
///            several types
template <class C, class E>
concept ElementCriterion = requires(const C& criterion) {
    { criterion.name() } -> std::convertible_to<std::string>;
    static_cast<ElementDemand (C::*)(const E&, std::size_t, petsc::DofField) const>(&C::evaluate);
};

namespace detail {

/// What a const model gives for one element: its element type, or the read-only elem::ElementRef
/// of a model of several types.
template <typename ModelType>
using ReadElement =
    std::remove_cvref_t<decltype(std::declval<const ModelType&>().elements()[std::size_t{0}])>;

/// A criterion of the FailureCriterion interface on the element type of that interface.
/// pause_on_damage and io::DamageTracker keep a clone of it and call it through the interface;
/// they keep a copy of any other criterion and call it by its own type.
template <class C, class E>
concept InterfaceCriterion = std::derived_from<C, FailureCriterion> && std::same_as<E, Element<3>>;

} // namespace detail

} // namespace fall_n::solve
