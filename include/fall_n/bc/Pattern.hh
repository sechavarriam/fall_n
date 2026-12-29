// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Time-dependent actions on a model, in namespace fall_n::bc: the scalar history TimeFunction
/// and its factories (constant, linear_ramp, harmonic, cosine, step, pulse, piecewise_linear,
/// exponential_decay), the nodal load NodalLoad, the prescribed value Prescribed, the uniform
/// base excitation UniformExcitation, the initial state InitialCondition, and Pattern, which
/// holds them and writes them into the PETSc vectors that DynamicAnalysis reads.

#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>
#include <array>
#include <algorithm>
#include <utility>
#include <string>
#include <iostream>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/mesh/detail/node_ranks.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::bc {

/// Scalar history v(t) that drives a load, a prescribed value or a ground acceleration.
///
/// The argument t is the time of the analysis [T]. The value has the dimension of the quantity
/// it drives: a force [F] in NodalLoad, a displacement [L] or a rotation [rad] in Prescribed, an
/// acceleration [L/T²] in UniformExcitation. The factories of this file return lambdas wrapped
/// in this type; sums, products and scalings of histories are written as lambdas as well.
///
/// An empty TimeFunction holds no callable, and calling it throws std::bad_function_call.
/// NodalLoad::evaluate and Pattern::evaluate_prescribed test for it and read it as zero.
/// UniformExcitation::acceleration is called without that test, so it must not be empty.
using TimeFunction = std::function<double(double)>;

/// Constant history, v(t) = val for every t.
///
/// \param val  the value, in the dimension of the quantity it drives
/// \return a TimeFunction that ignores its argument
inline TimeFunction constant(double val)
{
    return [val](double /*t*/) -> double { return val; };
}

/// Linear ramp from v0 at t0 to v1 at t1, held constant outside [t0, t1].
///
///     v(t) = v0                                  for t ≤ t0
///     v(t) = v0 + (v1 − v0) (t − t0)/(t1 − t0)    for t0 < t < t1
///     v(t) = v1                                  for t ≥ t1
///
/// \param t0, t1  start and end of the ramp [T], t0 < t1 expected (not checked). With
///                t0 ≥ t1 the result is a step from v0 to v1 just after t0, with no division by
///                zero.
/// \param v0, v1  values before and after the ramp
/// \return the ramp, which holds copies of the four arguments
inline TimeFunction linear_ramp(double t0, double t1, double v0, double v1)
{
    return [=](double t) -> double {
        if (t <= t0)
            return v0;
        if (t >= t1)
            return v1;
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0);
    };
}

/// Sine history, v(t) = A sin(ω t + φ).
///
/// \param amplitude  A, in the dimension of the quantity it drives
/// \param omega      circular frequency ω [rad/T]; a frequency f in cycles per unit time gives
///                   ω = 2π f
/// \param phase      phase angle φ [rad], 0 by default
inline TimeFunction harmonic(double amplitude, double omega, double phase = 0.0)
{
    return [=](double t) -> double { return amplitude * std::sin(omega * t + phase); };
}

/// Cosine history, v(t) = A cos(ω t + φ).
///
/// \param amplitude  A, in the dimension of the quantity it drives
/// \param omega      circular frequency ω [rad/T]
/// \param phase      phase angle φ [rad], 0 by default
inline TimeFunction cosine(double amplitude, double omega, double phase = 0.0)
{
    return [=](double t) -> double { return amplitude * std::cos(omega * t + phase); };
}

/// Step history: v_before for t < t_step and v_after for t ≥ t_step.
///
/// \param t_step    time of the jump [T]; the value at t_step itself is v_after
/// \param v_before  value before the jump, 0 by default
/// \param v_after   value from the jump on, 1 by default
inline TimeFunction step(double t_step, double v_before = 0.0, double v_after = 1.0)
{
    return [=](double t) -> double { return (t < t_step) ? v_before : v_after; };
}

/// Rectangular pulse: val on the closed interval [t_start, t_end] and 0 elsewhere.
///
/// \param t_start, t_end  ends of the pulse [T], both included. With t_start > t_end the
///                        function is zero everywhere (not checked).
/// \param val             value inside the pulse, 1 by default
inline TimeFunction pulse(double t_start, double t_end, double val = 1.0)
{
    return [=](double t) -> double { return (t >= t_start && t <= t_end) ? val : 0.0; };
}

/// Piecewise-linear interpolant of the points (t_i, v_i), held constant beyond the first and
/// the last point.
///
/// The points are sorted by time first, so they may come in any order. The sort is stable, so
/// points that share a time keep their input order: (t_j, high), (t_j, low) is a drop at t_j.
/// For t_i ≤ t ≤ t_{i+1} the value is (1 − α) v_i + α v_{i+1} with
/// α = (t − t_i)/(t_{i+1} − t_i). For t ≤ t_0 it is v_0 and for t ≥ t_last it is v_last.
///
/// \param data  the points (t_i [T], v_i), at least two; taken by value and moved into the
///              result
/// \return the interpolant, which owns the sorted points
/// \throws fall_n::Error of kind input if data holds fewer than two points
inline TimeFunction piecewise_linear(std::vector<std::pair<double, double>> data)
{
    if (data.size() < 2)
        throw Error{ErrorKind::input, "fall_n::bc::piecewise_linear: requires at least two points"};
    std::ranges::stable_sort(data, {}, &std::pair<double, double>::first);
    return [data = std::move(data)](double t) -> double {
        if (t <= data.front().first)
            return data.front().second;
        if (t >= data.back().first)
            return data.back().second;
        auto it = std::lower_bound(data.begin(), data.end(), t,
                                   [](const auto& p, double val) { return p.first < val; });
        if (it == data.begin())
            return data.front().second;
        auto prev = std::prev(it);
        double alpha = (t - prev->first) / (it->first - prev->first);
        return (1.0 - alpha) * prev->second + alpha * it->second;
    };
}

/// Exponential decay, v(t) = A exp(−α t).
///
/// \param amplitude   A, the value at t = 0
/// \param decay_rate  α [1/T]; a negative α gives exponential growth
inline TimeFunction exponential_decay(double amplitude, double decay_rate)
{
    return [=](double t) -> double { return amplitude * std::exp(-decay_rate * t); };
}

/// Time-dependent force on the first dim degrees of freedom of one node, a Neumann datum.
///
/// Component i acts along degree of freedom i of the node. On solid, frame and shell nodes the
/// first dim degrees of freedom are the translations along the global axes, so the components
/// are forces [F]. Pattern::evaluate_forces adds the loads into the force vector, so several
/// loads on one node sum.
///
/// \code
/// fall_n::bc::NodalLoad<3> load{
///     .node_id = 10,
///     .components = {fall_n::bc::harmonic(1.0e3, 2.0 * std::numbers::pi * 5.0), {}, {}}};
/// \endcode
///
/// \tparam dim  number of force components, the spatial dimension of the model
template <std::size_t dim>
struct NodalLoad {
    std::size_t node_id; ///< user id of the loaded node, the key of Domain::node(id)
    /// History of each component [F]: entry i acts along degree of freedom i of the node, and an
    /// empty entry contributes zero.
    std::array<TimeFunction, dim> components;

    /// Values of all components at time t.
    ///
    /// \param t  time [T]
    /// \return f_i = components[i](t), or 0 where components[i] is empty [F]
    std::array<double, dim> evaluate(double t) const
    {
        std::array<double, dim> f{};
        for (std::size_t i = 0; i < dim; ++i)
            f[i] = components[i] ? components[i](t) : 0.0;
        return f;
    }
};

/// Time-dependent value u_D(t) imposed on one degree of freedom of one node, a Dirichlet datum.
///
/// value is a displacement [L] when dof is a translation and a rotation [rad] when dof is a
/// rotation. The element formulation of the node decides which: the first dim degrees of
/// freedom are translations, and on frame and shell nodes the rotations follow them. value is
/// the total imposed value at time t, not an increment.
///
/// The degree of freedom must also be constrained in the Model (Model::fix or
/// Model::prescribe, on a node or on the nodes a predicate selects), so that the solver does
/// not treat it as an unknown as well (not checked). A rigid-base excitation is a
/// UniformExcitation instead.
struct Prescribed {
    std::size_t node_id; ///< user id of the node, the key of Domain::node(id)
    /// Local degree of freedom of the node, 0-based, below its num_dofs() (not checked).
    std::size_t dof;

    /// Imposed history u_D(t): a displacement [L] or a rotation [rad], as dof is a translation
    /// or a rotation. An empty function imposes zero.
    TimeFunction value;
    /// Its velocity u̇_D(t) [L/T], [rad/T]. Empty, the default, derives it from value.
    TimeFunction velocity{};
    /// Its acceleration ü_D(t) [L/T²], [rad/T²]. Empty, the default, derives it from value. Give
    /// it for a measured record: the second difference of a history with kinks, such as a
    /// piecewise linear one, has peaks of the order of 1/h.
    TimeFunction acceleration{};

    /// Velocity at time t: the one of the history velocity, or without it the central difference
    /// (u_D(t + h) − u_D(t − h)) / 2h, which is zero when h is not positive.
    [[nodiscard]] double velocity_at(double t, double h) const
    {
        if (velocity) {
            return velocity(t);
        }
        return (value && h > 0.0) ? (value(t + h) - value(t - h)) / (2.0 * h) : 0.0;
    }
    /// Acceleration at time t: the one of the history acceleration, or without it the central
    /// difference (u_D(t + h) − 2 u_D(t) + u_D(t − h)) / h², which is zero when h is not
    /// positive.
    [[nodiscard]] double acceleration_at(double t, double h) const
    {
        if (acceleration) {
            return acceleration(t);
        }
        return (value && h > 0.0) ? (value(t + h) - 2.0 * value(t) + value(t - h)) / (h * h) : 0.0;
    }
};

/// Uniform base excitation: a rigid ground acceleration a_g(t) along one global axis.
///
/// DynamicAnalysis solves for the displacement u relative to the moving base. It adds the
/// effective earthquake force to the right-hand side of the semi-discrete equation of motion,
///
///     M ü + C u̇ + f_int(u) = f_ext(t) − M ĝ_dir a_g(t),
///
/// where M is the mass matrix and ĝ_dir holds 1 at degree of freedom `axis` of every node that
/// has more than `axis` degrees of freedom, and 0 elsewhere. On solid, frame and shell nodes
/// that degree of freedom is the translation along the global axis, so ĝ_dir is a rigid
/// translation of the whole model. Excitations along several axes, or several along one axis,
/// add.
struct UniformExcitation {
    std::size_t axis; ///< index of the global axis of the motion: 0 = x, 1 = y, 2 = z
    /// Ground acceleration a_g(t) along `axis` [L/T²], in the units of the model; a record in g
    /// or in cm/s² is scaled by the factor of Pattern::add_excitation or of the
    /// Accelerogram factories. It must not be empty: DynamicAnalysis calls it without a test.
    TimeFunction acceleration;
};

/// Initial displacement and velocity of the first dim degrees of freedom of one node.
///
/// Pattern::fill_initial writes these values. Nodes without an InitialCondition start from
/// rest at zero displacement, because Model::initial_state zeroes both vectors before it
/// writes them.
///
/// \tparam dim  number of components, the spatial dimension of the model
template <std::size_t dim>
struct InitialCondition {
    std::size_t node_id; ///< user id of the node, the key of Domain::node(id)
    /// Initial displacement u_0 [L], entry i on degree of freedom i; zero by default.
    std::array<double, dim> displacement{};
    /// Initial velocity u̇_0 [L/T], entry i on degree of freedom i; zero by default.
    std::array<double, dim> velocity{};
};

/// Time-dependent actions of one analysis: nodal loads, prescribed values, uniform base
/// excitations and initial conditions, with the evaluators that write them into PETSc vectors.
///
/// A pattern groups actions that share the time axis t. Each list keeps the insertion order,
/// and the evaluators write in that order. Loads on one node add (ADD_VALUES). For prescribed
/// values and initial conditions the last entry of a degree of freedom wins (INSERT_VALUES).
///
/// A model keeps a copy of the pattern (Model::set_pattern) and evaluates its loads, its
/// prescribed values and its excitations at its time. Model::initial_state writes the initial
/// conditions, and a dynamic analysis of the model starts from them unless the program set
/// its initial displacement or velocity.
///
/// \code
/// fall_n::bc::Pattern<3> pattern;
/// pattern.add_load({.node_id = 10, .components = {fall_n::bc::constant(5.0e3), {}, {}}});
/// // record: an Accelerogram in g; the factor 9.81 gives m/s²
/// pattern.add_excitation({.axis = 0, .acceleration = record.as_time_function()}, 9.81);
/// pattern.add_initial_condition({.node_id = 7, .displacement = {0.01, 0.0, 0.0}});
/// model.set_pattern(pattern);  // the model keeps a copy, initial conditions included
/// \endcode
///
/// \tparam dim  spatial dimension of the model, the number of components of NodalLoad and of
///              InitialCondition
template <std::size_t dim>
class Pattern {

    std::vector<NodalLoad<dim>> loads_;                     ///< nodal loads
    std::vector<Prescribed> prescribed_;                    ///< prescribed values
    std::vector<UniformExcitation> excitations_;            ///< base excitations, factor applied
    std::vector<InitialCondition<dim>> initial_conditions_; ///< initial states of nodes

public:
    /// Appends a nodal load.
    ///
    /// \param bc  the load; moved into the pattern
    void add_load(NodalLoad<dim> bc) { loads_.push_back(std::move(bc)); }
    /// Appends a value u_D(t) imposed on one degree of freedom.
    ///
    /// \param bc  the prescribed value; moved into the pattern
    /// \pre the degree of freedom is constrained in the Model (not checked; see Prescribed)
    void prescribe(Prescribed bc) { prescribed_.push_back(std::move(bc)); }

    /// Appends a uniform base excitation, its acceleration multiplied by factor.
    ///
    /// With factor ≠ 1 the stored acceleration is t ↦ factor · a_g(t); with factor = 1 it is
    /// gm.acceleration itself. factor converts the units of a record to those of the model
    /// (9.81 for a record in g and a model in m and s, 0.01 for a record in cm/s²) or scales
    /// its intensity.
    ///
    /// \param gm      the excitation; moved into the pattern
    /// \param factor  multiplier of the acceleration [-], 1 by default
    /// \pre gm.acceleration is not empty (not checked; an empty one throws
    ///      std::bad_function_call when the analysis evaluates it)
    void add_excitation(UniformExcitation gm, double factor = 1.0)
    {
        if (factor != 1.0) {
            gm.acceleration = [factor, a = std::move(gm.acceleration)](double t) {
                return factor * a(t);
            };
        }
        excitations_.push_back(std::move(gm));
    }

    /// Appends the initial displacement and velocity of one node.
    ///
    /// \param ic  the initial state; moved into the pattern
    void add_initial_condition(InitialCondition<dim> ic)
    {
        initial_conditions_.push_back(std::move(ic));
    }

    /// Nodal loads, in insertion order. The reference is valid while the pattern lives.
    const auto& loads() const noexcept { return loads_; }
    /// Prescribed values, in insertion order.
    const auto& prescribed() const noexcept { return prescribed_; }
    /// Uniform base excitations, in insertion order, with the factor of add_excitation
    /// already applied to each acceleration.
    const auto& excitations() const noexcept { return excitations_; }
    /// Initial conditions, in insertion order.
    const auto& initial_conditions() const noexcept { return initial_conditions_; }

    /// Tells whether the pattern holds at least one uniform base excitation.
    bool has_excitation() const noexcept { return !excitations_.empty(); }
    /// Tells whether the pattern holds at least one prescribed value.
    bool has_prescribed() const noexcept { return !prescribed_.empty(); }

    /// Tells whether all four lists are empty.
    bool empty() const noexcept
    {
        return loads_.empty() && prescribed_.empty() && excitations_.empty() &&
               initial_conditions_.empty();
    }

    /// Writes values[0..n) at the first n degrees of freedom of node, n = min(dim, num_dofs()).
    ///
    /// The bc records hold one value per spatial direction, so on a node that also carries
    /// rotations (a frame or shell node) they set the translations and leave the rotations.
    template <typename NodeType>
    static void write_translations(petsc::DofField v,
                                   const NodeType& node,
                                   const std::array<double, dim>& values,
                                   InsertMode mode)
    {
        const auto dofs = node.dofs();
        for (std::size_t i = 0; i < dim && i < dofs.size(); ++i) {
            FALL_N_PETSC_CHECK(
                VecSetValueLocal(v, dofs[static_cast<PetscInt>(i)], values[i], mode));
        }
    }

    /// Writes the nodal loads at time t into a local force vector, f = Σ f_load(t).
    ///
    /// Sets f_local to zero, adds the components of every load at the indices of its node
    /// (ADD_VALUES) and assembles the vector. On several ranks the owner of a node adds its load.
    ///
    /// Each load sets the first min(dim, num_dofs()) degrees of freedom of its node: the
    /// translations, also on a frame or shell node, whose rotations get no load.
    ///
    /// \throws petsc::Error when a PETSc call fails
    ///
    /// \tparam ModelType  model type whose node(id) returns a Node, such as Model; no concept
    ///                 constrains it
    /// \param t        time [T]
    /// \param f_local  local vector of the DM of the model, overwritten with forces [F]; not owned
    /// \param model    the model whose nodes the loads name; only read
    /// \pre every load names an existing node (not checked)
    template <typename ModelType>
    void evaluate_forces(double t, petsc::DofField f_local, ModelType& model) const
    {
        FALL_N_PETSC_CHECK(VecSet(f_local, 0.0));

        for (const auto& bc : loads_) {
            if (mesh::detail::owns_node(model, bc.node_id)) {
                write_translations(f_local, model.node(bc.node_id), bc.evaluate(t), ADD_VALUES);
            }
        }

        FALL_N_PETSC_CHECK(VecAssemblyBegin(f_local));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(f_local));
    }

    /// Writes the prescribed values at time t into the vector of Model::prescribed().
    ///
    /// Sets every entry of u_imposed to zero, inserts u_D(t) of each prescribed value at the
    /// index of its degree of freedom (INSERT_VALUES) and assembles the vector. The analysis
    /// then adds u_imposed to the free solution to form the full displacement field. Because of
    /// the reset, an imposed value set by other means, such as Model::prescribe with a nonzero
    /// value, is lost: every nonzero imposed value must come from this pattern.
    ///
    /// \tparam ModelType    model type whose node(id) returns a Node, such as Model
    /// \param t          time [T]
    /// \param u_imposed  Model::prescribed(), a local vector of the DM of the model,
    ///                   overwritten with displacements [L] and rotations [rad]; not owned
    /// \param model      the model whose nodes the values name; only read
    /// \pre every entry names an existing node, and a dof below its num_dofs() that the Model
    ///      constrains (not checked)
    template <typename ModelType>
    void evaluate_prescribed(double t, petsc::DofField u_imposed, ModelType& model) const
    {
        FALL_N_PETSC_CHECK(VecSet(u_imposed, 0.0));

        for (const auto& bc : prescribed_) {
            if (!mesh::detail::has_node(model, bc.node_id)) {
                continue;
            }
            const PetscInt dof_idx = model.node(bc.node_id).dof(bc.dof);
            PetscScalar val = bc.value ? bc.value(t) : 0.0;

            FALL_N_PETSC_CHECK(VecSetValueLocal(u_imposed, dof_idx, val, INSERT_VALUES));
        }

        FALL_N_PETSC_CHECK(VecAssemblyBegin(u_imposed));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(u_imposed));
    }

    /// Writes the velocity and the acceleration of the prescribed values at time t into two
    /// local vectors, zero at every other degree of freedom (Prescribed::velocity_at,
    /// Prescribed::acceleration_at).
    ///
    /// \param t      time [T]
    /// \param h      step of the differences for a value without its own histories [T]
    /// \param v      local vector of the DM of the model, overwritten [L/T]; not owned
    /// \param a      local vector of the DM of the model, overwritten [L/T²]; not owned
    /// \param model  the model whose nodes the values name; only read
    template <typename ModelType>
    void evaluate_rates(
        double t, double h, petsc::DofField v, petsc::DofField a, const ModelType& model) const
    {
        FALL_N_PETSC_CHECK(VecSet(v, 0.0));
        FALL_N_PETSC_CHECK(VecSet(a, 0.0));
        for (const auto& bc : prescribed_) {
            if (!mesh::detail::has_node(model, bc.node_id)) {
                continue;
            }
            const PetscInt dof = model.node(bc.node_id).dof(bc.dof);
            FALL_N_PETSC_CHECK(VecSetValueLocal(v, dof, bc.velocity_at(t, h), INSERT_VALUES));
            FALL_N_PETSC_CHECK(VecSetValueLocal(a, dof, bc.acceleration_at(t, h), INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(v));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(v));
        FALL_N_PETSC_CHECK(VecAssemblyBegin(a));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(a));
    }

    /// Writes the initial displacements u_0 and velocities u̇_0 of the listed nodes into two
    /// local vectors.
    ///
    /// Inserts the values (INSERT_VALUES) at the first min(dim, num_dofs()) degrees of freedom
    /// of each node. It writes every displacement and assembles u_local, then writes every
    /// velocity and assembles v_local. Entries of other nodes keep their values; the caller
    /// zeroes the vectors first.
    ///
    /// \tparam ModelType   model type whose node(id) returns a Node, such as Model
    /// \param u_local  local vector of the DM of the model [L]; modified, not owned
    /// \param v_local  local vector of the DM of the model [L/T]; modified, not owned
    /// \param model    the model whose nodes the conditions name; only read
    /// \pre every condition names an existing node (not checked)
    template <typename ModelType>
    void fill_initial(petsc::DofField u_local, petsc::DofField v_local, ModelType& model) const
    {
        for (const auto& ic : initial_conditions_) {
            if (mesh::detail::has_node(model, ic.node_id)) {
                write_translations(u_local, model.node(ic.node_id), ic.displacement, INSERT_VALUES);
            }
        }

        FALL_N_PETSC_CHECK(VecAssemblyBegin(u_local));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(u_local));

        for (const auto& ic : initial_conditions_) {
            if (mesh::detail::has_node(model, ic.node_id)) {
                write_translations(v_local, model.node(ic.node_id), ic.velocity, INSERT_VALUES);
            }
        }

        FALL_N_PETSC_CHECK(VecAssemblyBegin(v_local));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(v_local));
    }
};

} // namespace fall_n::bc
