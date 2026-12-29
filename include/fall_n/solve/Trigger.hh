// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Transition triggers between analysis phases: step directors that pause a run when a
/// response measure first exceeds a threshold (pause_on_displacement, pause_on_damage) and
/// record what fired in a Trigger; find_exceedance, which lists the nodes whose displacement
/// exceeds a threshold (Exceedance, NodeExceedance); and inject_dynamic_state, which starts
/// another DynamicAnalysis from the displacement, velocity and time of the pause.
///
/// On a model with several ranks a director is called on every rank and gives the same verdict on
/// all of them, so the analysis stops at the same step everywhere.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>

#include <petscvec.h>

#include <fall_n/mesh/detail/node_ranks.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/detail/demand_ranks.hh>

namespace fall_n::solve {

/// Record of a threshold director: whether it fired, when, and the measure at that step.
///
/// The director that owns it writes it once, at the first step whose measure exceeds the
/// threshold; before that, fired is false and the fields of the step are zero. The element
/// fields are written only by pause_on_damage.
struct Trigger {
    bool fired{false};     ///< true once the measure has exceeded the threshold
    double time{0.0};      ///< time of the step that fired, on the time axis of the engine
    PetscInt step{0};      ///< number of the step that fired [-]
    double value{0.0};     ///< measure at the step that fired, in the units of threshold
    double threshold{0.0}; ///< threshold of the director
    /// Name of the measure: "displacement_threshold" or FailureCriterion::name().
    std::string criterion;

    /// Index into model.elements() of the element with the largest ratio. On a model with several
    /// ranks, its place in the whole model (Model::global_element_index), which is not an index
    /// into the elements of a rank.
    std::size_t element{0};
    /// Index of the section station of that element with the largest ratio.
    std::size_t point_id{0};
    std::size_t fiber{0}; ///< index of the fiber of that station with the largest ratio
};

/// Director that pauses once, at the first step where ‖u‖_∞ of the global displacement exceeds
/// u_max.
///
/// The measure is VecNorm(NORM_INFINITY) of StepEvent::displacement, the largest absolute
/// entry over the free degrees of freedom; prescribed values are not in that vector, and on
/// frame and shell models rotations [rad] enter the same norm as displacements [L]. The test
/// is strict (‖u‖_∞ > u_max). After it fires, the director proceeds at every later step.
///
/// \code
/// auto [director, trigger] = fall_n::solve::pause_on_displacement<ModelType>(0.005);
/// analysis.step_until(10.0, director);
/// if (trigger->fired) { /* trigger->time, trigger->value */ }
/// \endcode
///
/// \tparam ModelType  model type of the analysis
/// \param u_max    threshold on ‖u‖_∞ [L]
/// \return the director and the shared Trigger it writes, with threshold = u_max and
///         criterion = "displacement_threshold"
template <typename ModelType>
auto pause_on_displacement(double u_max)
    -> std::pair<StepDirector<ModelType>, std::shared_ptr<Trigger>>
{
    auto report = std::make_shared<Trigger>();
    report->threshold = u_max;
    report->criterion = "displacement_threshold";

    auto director = [report, u_max](const StepEvent& ev,
                                    [[maybe_unused]] const ModelType& /*model*/) -> StepVerdict {
        if (report->fired)
            return StepVerdict::proceed; // fires once

        PetscReal norm_inf;
        FALL_N_PETSC_CHECK(VecNorm(ev.displacement, NORM_INFINITY, &norm_inf));

        if (norm_inf > u_max) {
            report->fired = true;
            report->time = ev.time;
            report->step = ev.step;
            report->value = norm_inf;
            return StepVerdict::pause;
        }
        return StepVerdict::proceed;
    };

    return {std::move(director), report};
}

/// Director that pauses once, at the first step where the largest demand ratio of a criterion
/// over the elements exceeds damage_limit.
///
/// At each step it evaluates the criterion on every element, with model.displacement() (the
/// local displacement of the model) as u_local, and keeps the element with the largest
/// ElementDemand::ratio. The test is strict (ratio > damage_limit); when it fires, the Trigger
/// records that element, its section station and fiber. After it fires, the director proceeds
/// at every later step. With solve::PointDemand the ratio is the demand of the criteria that
/// the materials of the fibers carry, such as a strain ratio, not a damage variable.
///
/// This overload takes a criterion through the FailureCriterion interface, which reads the
/// type-erased handle, so it serves a model of Element<3>. The overload for an ElementCriterion
/// evaluates the elements of any type, and it is the one that takes solve::PointDemand on a
/// model of continuum elements, bars or shells.
///
/// \tparam ModelType      model type of the analysis, whose element_type is Element<3>
/// \param criterion    the criterion; the director keeps its own clone
/// \param damage_limit threshold on the demand ratio [-]
/// \return the director and the shared Trigger it writes, with threshold = damage_limit and
///         criterion = criterion.name()
template <typename ModelType>
    requires std::same_as<typename ModelType::element_type, Element<3>>
auto pause_on_damage(const FailureCriterion& criterion, double damage_limit)
    -> std::pair<StepDirector<ModelType>, std::shared_ptr<Trigger>>
{
    auto report = std::make_shared<Trigger>();
    report->threshold = damage_limit;
    report->criterion = criterion.name();

    auto crit_clone = criterion.clone(); // own a copy
    // A shared_ptr keeps the lambda copy-constructible, as std::function requires.
    auto crit_shared = std::shared_ptr<FailureCriterion>(std::move(crit_clone));

    auto director = [report, damage_limit, crit = crit_shared](
                        const StepEvent& ev, const ModelType& model) mutable -> StepVerdict {
        if (report->fired)
            return StepVerdict::proceed;

        petsc::DofField u_local = model.displacement();

        ElementDemand worst{};
        petsc::detail::run_on_ranks(detail::comm_of(model), [&] {
            for (std::size_t e = 0; e < model.elements().size(); ++e) {
                auto info = crit->evaluate(model.elements()[e], e, u_local);
                if (info.ratio > worst.ratio) {
                    worst = std::move(info);
                }
            }
        });
        worst = detail::worst_of_ranks(model, std::move(worst));

        if (worst.ratio > damage_limit) {
            report->fired = true;
            report->time = ev.time;
            report->step = ev.step;
            report->value = worst.ratio;
            report->element = worst.element;
            report->point_id = worst.point_id;
            report->fiber = worst.fiber;
            return StepVerdict::pause;
        }
        return StepVerdict::proceed;
    };

    return {std::move(director), report};
}

/// Director that pauses once, at the first step where the largest demand ratio of a criterion
/// of the element type of the model exceeds damage_limit.
///
/// At each step it evaluates the criterion on every element of the model by its own type, with
/// model.displacement() as u_local, and keeps the element with the largest ElementDemand::ratio.
/// The test is strict (ratio > damage_limit); when it fires, the Trigger records that element,
/// its point and its fiber. After it fires, the director proceeds at every later step.
///
/// \code
/// using ModelType = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;
/// auto [director, trigger] = solve::pause_on_damage<ModelType>(solve::PointDemand{}, 1.0);
/// \endcode
///
/// \tparam ModelType   model type of the analysis
/// \tparam C           criterion type, a criterion of the element type of the model that is not
///                     taken through the FailureCriterion interface. In a model of several types
///                     it reads an elem::ElementRef, as solve::PointDemand does
/// \param criterion    the criterion; the director keeps a copy
/// \param damage_limit threshold on the demand ratio [-]
/// \return the director and the shared Trigger it writes, with threshold = damage_limit and
///         criterion = criterion.name()
template <typename ModelType, typename C>
    requires ElementCriterion<C, detail::ReadElement<ModelType>> &&
             (!detail::InterfaceCriterion<C, detail::ReadElement<ModelType>>) &&
             std::copy_constructible<C>
auto pause_on_damage(const C& criterion, double damage_limit)
    -> std::pair<StepDirector<ModelType>, std::shared_ptr<Trigger>>
{
    auto report = std::make_shared<Trigger>();
    report->threshold = damage_limit;
    report->criterion = criterion.name();

    auto director = [report, damage_limit, criterion](const StepEvent& ev,
                                                      const ModelType& model) -> StepVerdict {
        if (report->fired) {
            return StepVerdict::proceed;
        }

        petsc::DofField u_local = model.displacement();
        const auto& elements = model.elements();
        ElementDemand worst{};
        petsc::detail::run_on_ranks(detail::comm_of(model), [&] {
            for (std::size_t e = 0; e < elements.size(); ++e) {
                ElementDemand info = criterion.evaluate(elements[e], e, u_local);
                if (info.ratio > worst.ratio) {
                    worst = std::move(info);
                }
            }
        });
        worst = detail::worst_of_ranks(model, std::move(worst));

        if (worst.ratio > damage_limit) {
            report->fired = true;
            report->time = ev.time;
            report->step = ev.step;
            report->value = worst.ratio;
            report->element = worst.element;
            report->point_id = worst.point_id;
            report->fiber = worst.fiber;
            return StepVerdict::pause;
        }
        return StepVerdict::proceed;
    };

    return {std::move(director), report};
}

/// One node whose displacement norm exceeds the threshold of find_exceedance.
struct NodeExceedance {
    std::size_t node; ///< id of the node, Node::id()
    /// Euclidean norm of all degrees of freedom of the node; on frame and shell nodes the
    /// rotations [rad] enter the same norm as the displacements [L].
    double norm;
};

/// Nodes whose displacement norm exceeds a threshold, for choosing the region of the model to
/// refine after a transition.
struct Exceedance {
    double threshold;                  ///< threshold given to find_exceedance [L]
    std::vector<NodeExceedance> nodes; ///< nodes above the threshold, by decreasing norm
};

/// Lists the nodes whose displacement norm exceeds u_threshold, by decreasing norm.
///
/// It scatters u_global to a zeroed local vector of the DM attached to u_global, so the
/// constrained degrees of freedom read zero: prescribed values are not added. For each node
/// of the model it takes the Euclidean norm of the entries at the node's degrees of freedom
/// and keeps the node when the norm is strictly above u_threshold.
///
/// \tparam ModelType    model type with nodes(), whose nodes have dofs() and id(), as Model
/// \param model        the model of u_global, after its setup()
/// \param u_global     global displacement vector with its DM attached (one made by
///                     DMCreateGlobalVector); not owned
/// \param u_threshold  threshold on the nodal norm [L]
/// \param scope        the nodes of every rank, the same list on all of them, or those of this
///                     rank. The function communicates in both cases
/// \return the exceeding nodes and the threshold
template <typename ModelType>
Exceedance find_exceedance(const ModelType& model,
                           petsc::Unknowns u_global,
                           double u_threshold,
                           petsc::Scope scope = petsc::Scope::all_ranks)
{
    Exceedance report;
    report.threshold = u_threshold;

    // Scatter global → local so that the node DOF indices (local) apply.
    DM dm;
    FALL_N_PETSC_CHECK(VecGetDM(u_global, &dm));

    petsc::DMLocalVector u_local_lease{dm};
    const petsc::DofField u_local = u_local_lease;
    FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
    petsc::to_dof_field(dm, u_global, INSERT_VALUES, u_local);

    const PetscScalar* u_array;
    FALL_N_PETSC_CHECK(VecGetArrayRead(u_local, &u_array));

    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(dm));
    const bool gathers = scope == petsc::Scope::all_ranks && petsc::detail::num_ranks(comm) > 1;
    for (const auto& node : model.nodes()) {
        if (gathers && !mesh::detail::owns_node(model, node.id())) {
            continue; // its owner lists it
        }
        double norm_sq = 0.0;
        for (const PetscInt idx : node.dofs()) {
            const double val = u_array[idx];
            norm_sq += val * val;
        }
        double norm = std::sqrt(norm_sq);
        if (norm > u_threshold) {
            report.nodes.push_back({static_cast<std::size_t>(node.id()), norm});
        }
    }

    FALL_N_PETSC_CHECK(VecRestoreArrayRead(u_local, &u_array));

    if (gathers) {
        report.nodes =
            petsc::detail::gather_ranks(comm, std::span<const NodeExceedance>{report.nodes}).values;
    }

    // By decreasing norm
    std::sort(report.nodes.begin(), report.nodes.end(),
              [](const auto& a, const auto& b) { return a.norm > b.norm; });

    return report;
}

/// Starts another DynamicAnalysis from the displacement, velocity and time of a pause.
///
/// It copies u_global into the displacement of the target and v_global into its velocity
/// (set_initial_displacement and set_initial_velocity), and sets the TS time of the target to
/// t when t ≠ 0, so that loads and ground motions are evaluated at the time of the pause.
/// Before target.setup() the copies become the initial conditions; after it they overwrite the
/// live solution vectors of the TS, which TS2SetSolution registered by reference. The
/// acceleration is not transferred, because the TS integrator keeps it internally, and the
/// integrator is not restarted (no TSRestartStep), unlike in DynamicAnalysis::set_displacement.
///
/// \code
/// auto [director, trigger] = fall_n::solve::pause_on_displacement<ModelA>(u_lim);
/// coarse.step_until(t_end, director);
/// if (trigger->fired) {
///     fall_n::solve::inject_dynamic_state(fine, coarse.solution(), coarse.velocity(),
///                                         trigger->time);
///     fine.step_until(t_end);
/// }
/// \endcode
///
/// \tparam Analysis  a DynamicAnalysis, or a type with
///                   set_initial_displacement(petsc::Unknowns),
///                   set_initial_velocity(petsc::Unknowns) and ts()
/// \param target    the analysis that continues the run
/// \param u_global  global displacement vector [L], [rad] on the DM layout of the target; not owned
/// \param v_global  global velocity vector [L/T], [rad/T] on the DM layout of the target; not owned
/// \param t         time to start from [T]; 0 leaves the TS time of the target unchanged
/// \pre the source and target models share the DM layout (not checked)
template <typename Analysis>
void inject_dynamic_state(Analysis& target,
                          petsc::Unknowns u_global,
                          petsc::Unknowns v_global,
                          double t = 0.0)
{
    // Both setters create the vector before setup() and copy into the live TS vector after it.
    target.set_initial_displacement(u_global);
    target.set_initial_velocity(v_global);

    // Move the TS clock so that time functions (loads, ground motion) are evaluated at the
    // time of the restart.
    if (t != 0.0) {
        FALL_N_PETSC_CHECK(TSSetTime(target.ts(), static_cast<PetscReal>(t)));
    }
}

} // namespace fall_n::solve
