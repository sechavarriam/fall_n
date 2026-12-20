// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Demand criteria for frame elements with fiber sections: FailureCriterion, the interface
/// that turns the fiber states of an element into a demand ratio (ElementDemand, FiberDemand);
/// the built-in strain ratios MaxStrain and FirstNonlinearity; CustomCriterion for a callable;
/// and DamageTracker, an observer that ranks the elements by their ratio during a run. The
/// built-in criteria compute strain demand ratios, not a damage variable.

#include <algorithm>
#include <cmath>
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
#include <fall_n/solve/Observer.hh>
#include <fall_n/util/log.hh>

namespace fall_n::solve {

/// Demand of one element: its largest ratio and where it occurs.
struct ElementDemand {
    std::size_t element{0}; ///< index of the element in model.elements()
    /// Largest demand ratio over the fibers of the element [-], ≥ 0.
    double ratio{0.0};
    std::size_t point_id{0}; ///< index of the section station with the largest ratio
    std::size_t fiber{0};    ///< index of the fiber of that station with the largest ratio
    /// Label of the limit that governs the ratio; "unknown" when the criterion sets none.
    std::string trigger{"unknown"};

    /// Orders by ratio, larger first when used with std::greater.
    bool operator>(const ElementDemand& other) const noexcept { return ratio > other.ratio; }
};

/// Demand of one fiber, with the fiber state it was computed from.
struct FiberDemand {
    std::size_t element{0};  ///< index of the element in model.elements()
    std::size_t point_id{0}; ///< index of the section station in the element
    std::size_t fiber{0};    ///< index of the fiber in the section
    /// Centroid y and z on the local section axes [L] and area [L²].
    double y{0.0}, z{0.0}, area{0.0};
    mat::FiberRole role{mat::FiberRole::unknown}; ///< material role of the fiber
    double strain_xx{0.0};                        ///< axial strain ε of the fiber [-]
    double stress_xx{0.0};                        ///< axial stress σ of the fiber [F/L²]
    double ratio{0.0};                            ///< demand ratio of the fiber [-], ≥ 0
    std::string trigger{"unknown"};               ///< label of the limit that governs the ratio

    /// Orders by ratio, larger first when used with std::greater.
    bool operator>(const FiberDemand& other) const noexcept { return ratio > other.ratio; }
};

/// Interface of a demand criterion: maps the fiber states of an element to a ratio ≥ 0, with
/// 1 at the limit of the criterion.
///
/// The criteria read StructuralElement::section_snapshots(), the fiber states that the
/// element holds at each section station; after the commit of a step these are the converged
/// states. An element without sections (a continuum element) has no snapshots and yields
/// ratio 0.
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
    /// \param u_local     displacement vector of the current state; not owned. The built-in
    ///                    criteria ignore it. pause_on_damage passes the local vector
    ///                    Model::displacement(), DamageTracker the global vector of the step.
    /// \return the demand of the element; ratio 0 and indices 0 when no fiber has demand
    [[nodiscard]] virtual ElementDemand
    evaluate(const elem::StructuralElement& elem, std::size_t elem_index, Vec u_local) const = 0;

    /// Demand of every fiber of every section station of one element.
    ///
    /// The default returns an empty vector, for criteria without a fiber-level measure.
    ///
    /// \return one FiberDemand per fiber, by station and then by fiber
    [[nodiscard]] virtual std::vector<FiberDemand> evaluate_fibers(
        const elem::StructuralElement& /*elem*/, std::size_t /*elem_index*/, Vec /*u_local*/) const
    {
        return {};
    }

    /// Copy of the criterion with its parameters, for owners that store it polymorphically.
    [[nodiscard]] virtual std::unique_ptr<FailureCriterion> clone() const = 0;
};

/// Strain ratio |ε| / ε_ref, maximized over all fibers of the element.
///
///     ratio = max over stations and fibers of |ε_fiber| / ε_ref
///
/// with ε_ref a reference strain, such as the yield strain ε_y = f_y / E of the steel. Every
/// fiber counts, whatever its role; a ratio above 1 means that some fiber exceeds ε_ref. The
/// criterion sets no trigger label.
class MaxStrain : public FailureCriterion {
    double eps_ref_; ///< reference strain ε_ref [-]

public:
    /// Criterion with the reference strain eps_ref.
    ///
    /// \param eps_ref  reference strain ε_ref [-], for example f_y / E
    /// \pre eps_ref > 0 (not checked)
    explicit MaxStrain(double eps_ref) : eps_ref_{eps_ref} {}

    /// "max_strain_ratio".
    [[nodiscard]] std::string name() const override { return "max_strain_ratio"; }

    /// Largest |ε| / ε_ref over the fibers of the element; u_local is not read.
    [[nodiscard]] ElementDemand evaluate(const elem::StructuralElement& elem,
                                         std::size_t elem_index,
                                         Vec /*u_local*/) const override
    {
        ElementDemand info{.element = elem_index};

        // After the commit of a step the snapshots hold the converged fiber states.
        auto snapshots = elem.section_snapshots();
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                const double d = std::abs(fibers[fi].strain_xx) / eps_ref_;
                if (d > info.ratio) {
                    info.ratio = d;
                    info.point_id = gp;
                    info.fiber = fi;
                }
            }
        }

        return info;
    }

    /// |ε| / ε_ref of every fiber, with its position, area, role, strain and stress; the trigger
    /// label stays "unknown".
    [[nodiscard]] std::vector<FiberDemand> evaluate_fibers(const elem::StructuralElement& elem,
                                                           std::size_t elem_index,
                                                           Vec /*u_local*/) const override
    {
        std::vector<FiberDemand> result;

        auto snapshots = elem.section_snapshots();
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                const auto& f = fibers[fi];
                result.push_back({.element = elem_index,
                                  .point_id = gp,
                                  .fiber = fi,
                                  .y = f.y,
                                  .z = f.z,
                                  .area = f.area,
                                  .role = f.role,
                                  .strain_xx = f.strain_xx,
                                  .stress_xx = f.stress_xx,
                                  .ratio = std::abs(f.strain_xx) / eps_ref_});
            }
        }

        return result;
    }

    /// Copy with the same ε_ref.
    [[nodiscard]] std::unique_ptr<FailureCriterion> clone() const override
    {
        return std::make_unique<MaxStrain>(*this);
    }
};

/// Reference strains at which the fibers of a reinforced-concrete section leave their linear
/// range, read by FirstNonlinearity.
///
/// The fields follow the order of use: the cracking strain of the concrete in tension, the
/// yield strain of the steel, then the reference compressive strain of the concrete.
struct OnsetStrains {
    /// Tensile cracking strain ε_cr of the concrete [-]; 10⁻⁴ by default.
    double cracking{1.0e-4};
    /// Yield strain ε_y of the reinforcing steel [-]; 2.1·10⁻³ by default.
    double yield{2.1e-3};
    /// Reference compressive strain ε_c of the concrete as a positive magnitude [-]; 2·10⁻³ by
    /// default, the strain at peak stress of unconfined concrete in
    /// [KentPark1971_FlexuralMembersConfinedConcrete].
    double compression{2.0e-3};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const OnsetStrains&) const = default;
};

/// Strain ratio against the first-nonlinearity strain of the fiber's material.
///
/// For each fiber, by role, with ε its axial strain:
///
///     steel:              |ε| / ε_y    label reinforcing_steel_yield
///     concrete, ε ≥ 0:     ε  / ε_cr   label <role>_concrete_tension_cracking
///     concrete, ε < 0:    |ε| / ε_c    label <role>_concrete_compression_reference
///     unknown role:        0           label unknown
///
/// where <role> is confined or unconfined, ε_y is the yield strain of the steel, ε_cr the
/// cracking strain of the concrete in tension and ε_c a reference compressive strain of the
/// concrete, 2·10⁻³ by default, the strain at peak stress of unconfined concrete in
/// [KentPark1971_FlexuralMembersConfinedConcrete]. A ratio of 1 marks the first departure of
/// that fiber from its linear range; the element ratio is the largest fiber ratio, with its
/// label.
class FirstNonlinearity : public FailureCriterion {
public:
    /// Reference strains of the first departure from the linear range.
    using parameters_type = OnsetStrains;

private:
    double cracking_strain_{1.0e-4}; ///< tensile cracking strain ε_cr of the concrete [-]
    /// Reference compressive strain ε_c of the concrete, magnitude [-].
    double compression_strain_{2.0e-3};
    double yield_strain_{2.1e-3}; ///< yield strain ε_y of the reinforcing steel [-]

public:
    /// Criterion with the cracking, yield and compressive reference strains, for example
    /// FirstNonlinearity{{.cracking = 1.0e-4, .yield = 2.1e-3}}.
    ///
    /// \param strains  ε_cr, ε_y and ε_c, each > 0 (not checked)
    explicit FirstNonlinearity(const OnsetStrains& strains)
        : cracking_strain_{strains.cracking},
          compression_strain_{strains.compression},
          yield_strain_{strains.yield}
    {
    }

    /// "first_material_nonlinearity".
    [[nodiscard]] std::string name() const override { return "first_material_nonlinearity"; }

    /// Tensile cracking strain ε_cr of the concrete [-].
    [[nodiscard]] double cracking_strain() const noexcept { return cracking_strain_; }

    /// Reference compressive strain ε_c of the concrete, as a positive magnitude [-].
    [[nodiscard]] double compression_strain() const noexcept { return compression_strain_; }

    /// Yield strain ε_y of the reinforcing steel [-].
    [[nodiscard]] double yield_strain() const noexcept { return yield_strain_; }

    /// Largest fiber ratio of the element, with its station, fiber and label; u_local is not
    /// read.
    [[nodiscard]] ElementDemand evaluate(const elem::StructuralElement& elem,
                                         std::size_t elem_index,
                                         Vec /*u_local*/) const override
    {
        ElementDemand info{.element = elem_index};

        auto snapshots = elem.section_snapshots();
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                const auto [d, trigger] = fiber_demand(fibers[fi]);
                if (d > info.ratio) {
                    info.ratio = d;
                    info.point_id = gp;
                    info.fiber = fi;
                    info.trigger = trigger;
                }
            }
        }

        return info;
    }

    /// Ratio and label of every fiber, with its position, area, role, strain and stress.
    [[nodiscard]] std::vector<FiberDemand> evaluate_fibers(const elem::StructuralElement& elem,
                                                           std::size_t elem_index,
                                                           Vec /*u_local*/) const override
    {
        std::vector<FiberDemand> result;

        auto snapshots = elem.section_snapshots();
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            const auto& fibers = snapshots[gp].fibers;
            for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                const auto& f = fibers[fi];
                const auto [d, trigger] = fiber_demand(f);
                result.push_back({.element = elem_index,
                                  .point_id = gp,
                                  .fiber = fi,
                                  .y = f.y,
                                  .z = f.z,
                                  .area = f.area,
                                  .role = f.role,
                                  .strain_xx = f.strain_xx,
                                  .stress_xx = f.stress_xx,
                                  .ratio = d,
                                  .trigger = trigger});
            }
        }

        return result;
    }

    /// Copy with the same three strains.
    [[nodiscard]] std::unique_ptr<FailureCriterion> clone() const override
    {
        return std::make_unique<FirstNonlinearity>(*this);
    }

private:
    /// Ratio and label of one fiber, by its role and the sign of its strain (see the class).
    [[nodiscard]] std::pair<double, std::string> fiber_demand(const mat::FiberSample& f) const
    {
        if (mat::is_steel(f.role)) {
            return {std::abs(f.strain_xx) / yield_strain_, "reinforcing_steel_yield"};
        }

        if (mat::is_concrete(f.role)) {
            if (f.strain_xx >= 0.0) {
                return {f.strain_xx / cracking_strain_,
                        f.role == mat::FiberRole::confined
                            ? "confined_concrete_tension_cracking"
                            : "unconfined_concrete_tension_cracking"};
            }

            return {std::abs(f.strain_xx) / compression_strain_,
                    f.role == mat::FiberRole::confined
                        ? "confined_concrete_compression_reference"
                        : "unconfined_concrete_compression_reference"};
        }

        return {0.0, "unknown"};
    }
};

/// Criterion defined by a callable, without subclassing.
///
/// \code
/// auto criterion = fall_n::solve::make_damage_criterion(
///     "drift_ratio",
///     [](const fall_n::elem::StructuralElement& elem, std::size_t idx, Vec u) {
///         return fall_n::solve::ElementDemand{.element = idx, .ratio = 0.0};
///     });
/// \endcode
///
/// evaluate_fibers keeps the default of FailureCriterion (empty).
class CustomCriterion : public FailureCriterion {
    /// Signature of the callable: (element, index in model.elements(), displacement vector).
    using EvalFn = std::function<ElementDemand(const elem::StructuralElement&, std::size_t, Vec)>;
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
    [[nodiscard]] ElementDemand evaluate(const elem::StructuralElement& elem,
                                         std::size_t elem_index,
                                         Vec u_local) const override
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
///              std::function<ElementDemand(const elem::StructuralElement&, std::size_t, Vec)>
/// \param name  name of the criterion
/// \param fn    the callable, moved or copied into the criterion
/// \return the criterion, by value
template <typename Fn>
auto make_damage_criterion(std::string name, Fn&& fn)
{
    return CustomCriterion(std::move(name), std::forward<Fn>(fn));
}

} // namespace fall_n::solve

namespace fall_n::io {

/// Observer that evaluates a criterion on every element during a run and ranks the elements.
///
/// Every interval steps it evaluates the criterion on all elements and keeps the elements with
/// a positive ratio, by decreasing ratio (current_ranking). It also keeps, for each element,
/// the evaluation with the largest ratio over the run (peak_ranking, the envelope). It logs
/// a header on on_start and the top_n elements of the envelope on on_end, at
/// util::Level::info.
///
/// It is not derived from Observer, so it goes in an Observers composite or directly to
/// set_observer, not in an ObserverList. It passes StepEvent::displacement, a global vector,
/// as u_local of the criterion.
///
/// \tparam ModelType  model type whose elements() bind to const elem::StructuralElement&
template <typename ModelType>
class DamageTracker {
public:
    /// Tracker of a clone of criterion, evaluated every interval steps.
    ///
    /// \param criterion  the criterion; the tracker keeps its own clone
    /// \param interval   steps between evaluations [-]; steps whose number is a multiple of it,
    ///                   step 0 included, are evaluated. Must be > 0 (not checked)
    /// \param top_n      number of elements logged by on_end and returned by
    ///                   top_damaged_elements [-]
    explicit DamageTracker(const solve::FailureCriterion& criterion,
                           int interval = 1,
                           std::size_t top_n = 10)
        : criterion_(criterion.clone()), interval_{interval}, top_n_{top_n}
    {
    }

    /// Logs the criterion, the interval and top_n at util::Level::info, and clears both
    /// rankings.
    void on_start(const ModelType& /*model*/)
    {
        util::info("io::DamageTracker", "Observer: DamageTracker ({}, every {} steps, top-{})",
                   criterion_->name(), interval_, top_n_);
        current_ranking_.clear();
        peak_ranking_.clear();
    }

    /// At steps whose number is a multiple of interval, ranks the elements and updates the
    /// envelope.
    void on_step(const solve::StepEvent& ev, const ModelType& model)
    {
        if (ev.step % interval_ != 0)
            return;

        current_ranking_.clear();
        const auto& elements = model.elements();
        for (std::size_t i = 0; i < elements.size(); ++i) {
            auto info = criterion_->evaluate(elements[i], i, ev.displacement);
            if (info.ratio > 0.0)
                current_ranking_.push_back(info);
        }

        // By decreasing ratio
        std::sort(current_ranking_.begin(), current_ranking_.end(), std::greater<>{});

        update_peak_ranking();
    }

    /// Logs the top_n elements of the envelope with their ratio, station and fiber at
    /// util::Level::info.
    void on_end(const ModelType& /*model*/)
    {
        if (!util::enabled(util::Level::info)) {
            return;
        }
        util::info("io::DamageTracker", "DamageTracker: Final ranking ({})", criterion_->name());
        const std::size_t n = std::min(top_n_, peak_ranking_.size());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& info = peak_ranking_[i];
            util::info("io::DamageTracker",
                       "#{}: element {} \u2014 damage_index = {:.6f} (GP {}, fiber {})", i + 1,
                       info.element, info.ratio, info.point_id, info.fiber);
        }
    }

    /// Elements with a positive ratio at the last evaluated step, by decreasing ratio.
    [[nodiscard]] std::span<const solve::ElementDemand> current_ranking() const noexcept
    {
        return current_ranking_;
    }

    /// Envelope: for each element ever ranked, its evaluation with the largest ratio, by
    /// decreasing ratio.
    [[nodiscard]] std::span<const solve::ElementDemand> peak_ranking() const noexcept
    {
        return peak_ranking_;
    }

    /// Indices in model.elements() of the first top_n elements of the envelope.
    [[nodiscard]] std::vector<std::size_t> top_elements() const
    {
        std::vector<std::size_t> indices;
        const std::size_t n = std::min(top_n_, peak_ranking_.size());
        indices.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            indices.push_back(peak_ranking_[i].element);
        return indices;
    }

    /// The criterion of the tracker, for example to call evaluate_fibers on a ranked element.
    [[nodiscard]] const solve::FailureCriterion& criterion() const noexcept { return *criterion_; }

private:
    std::unique_ptr<solve::FailureCriterion> criterion_; ///< owned clone of the criterion
    int interval_;                                       ///< steps between evaluations [-]
    /// Length of the logged and returned top list [-].
    std::size_t top_n_;
    std::vector<solve::ElementDemand> current_ranking_; ///< ranking of the last evaluated step
    std::vector<solve::ElementDemand> peak_ranking_;    ///< envelope ranking over the run

    /// Merges the current ranking into the envelope, keeping the larger ratio per element.
    void update_peak_ranking()
    {
        for (const auto& current : current_ranking_) {
            auto it = std::find_if(peak_ranking_.begin(), peak_ranking_.end(),
                                   [&](const auto& p) { return p.element == current.element; });
            if (it != peak_ranking_.end()) {
                if (current.ratio > it->ratio)
                    *it = current;
            } else {
                peak_ranking_.push_back(current);
            }
        }
        std::sort(peak_ranking_.begin(), peak_ranking_.end(), std::greater<>{});
    }
};

} // namespace fall_n::io
