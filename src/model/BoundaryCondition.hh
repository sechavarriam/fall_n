#ifndef FN_BOUNDARY_CONDITION_HH
#define FN_BOUNDARY_CONDITION_HH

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
#include <stdexcept>
#include <utility>
#include <string>
#include <iostream>

#include <petsc.h>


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
inline TimeFunction constant(double val) {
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
inline TimeFunction linear_ramp(double t0, double t1, double v0, double v1) {
    return [=](double t) -> double {
        if (t <= t0) return v0;
        if (t >= t1) return v1;
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0);
    };
}

/// Sine history, v(t) = A sin(ω t + φ).
///
/// \param amplitude  A, in the dimension of the quantity it drives
/// \param omega      circular frequency ω [rad/T]; a frequency f in cycles per unit time gives
///                   ω = 2π f
/// \param phase      phase angle φ [rad], 0 by default
inline TimeFunction harmonic(double amplitude, double omega, double phase = 0.0) {
    return [=](double t) -> double {
        return amplitude * std::sin(omega * t + phase);
    };
}

/// Cosine history, v(t) = A cos(ω t + φ).
///
/// \param amplitude  A, in the dimension of the quantity it drives
/// \param omega      circular frequency ω [rad/T]
/// \param phase      phase angle φ [rad], 0 by default
inline TimeFunction cosine(double amplitude, double omega, double phase = 0.0) {
    return [=](double t) -> double {
        return amplitude * std::cos(omega * t + phase);
    };
}

/// Step history: v_before for t < t_step and v_after for t ≥ t_step.
///
/// \param t_step    time of the jump [T]; the value at t_step itself is v_after
/// \param v_before  value before the jump, 0 by default
/// \param v_after   value from the jump on, 1 by default
inline TimeFunction step(double t_step, double v_before = 0.0, double v_after = 1.0) {
    return [=](double t) -> double {
        return (t < t_step) ? v_before : v_after;
    };
}

/// Rectangular pulse: val on the closed interval [t_start, t_end] and 0 elsewhere.
///
/// \param t_start, t_end  ends of the pulse [T], both included. With t_start > t_end the
///                        function is zero everywhere (not checked).
/// \param val             value inside the pulse, 1 by default
inline TimeFunction pulse(double t_start, double t_end, double val = 1.0) {
    return [=](double t) -> double {
        return (t >= t_start && t <= t_end) ? val : 0.0;
    };
}

/// Piecewise-linear interpolant of the points (t_i, v_i), held constant beyond the first and
/// the last point.
///
/// The points are sorted first, so they may come in any order. For t_i ≤ t ≤ t_{i+1} the value
/// is (1 − α) v_i + α v_{i+1} with α = (t − t_i)/(t_{i+1} − t_i). For t ≤ t_0 it is v_0 and
/// for t ≥ t_last it is v_last.
///
/// Known limitation: the sort orders the pairs by time and then by value, so points that share
/// a time end up with the smaller value first, whatever their input order. A jump at such a
/// time always rises: a drop given as (t_j, high), (t_j, low) becomes a rise from low to high.
///
/// \param data  the points (t_i [T], v_i), at least two; taken by value and moved into the
///              result
/// \return the interpolant, which owns the sorted points
/// \throws std::invalid_argument if data holds fewer than two points
inline TimeFunction piecewise_linear(std::vector<std::pair<double, double>> data) {
    if (data.size() < 2)
        throw std::invalid_argument("time_fn::piecewise_linear requires ≥ 2 data points");
    std::sort(data.begin(), data.end());
    return [data = std::move(data)](double t) -> double {
        if (t <= data.front().first) return data.front().second;
        if (t >= data.back().first)  return data.back().second;
        auto it = std::lower_bound(data.begin(), data.end(), t,
            [](const auto& p, double val) { return p.first < val; });
        if (it == data.begin()) return data.front().second;
        auto prev = std::prev(it);
        double alpha = (t - prev->first) / (it->first - prev->first);
        return (1.0 - alpha) * prev->second + alpha * it->second;
    };
}

/// Exponential decay, v(t) = A exp(−α t).
///
/// \param amplitude   A, the value at t = 0
/// \param decay_rate  α [1/T]; a negative α gives exponential growth
inline TimeFunction exponential_decay(double amplitude, double decay_rate) {
    return [=](double t) -> double {
        return amplitude * std::exp(-decay_rate * t);
    };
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
///     .node = 10,
///     .components = {fall_n::bc::harmonic(1.0e3, 2.0 * std::numbers::pi * 5.0), {}, {}}};
/// \endcode
///
/// \tparam dim  number of force components, the spatial dimension of the model
template <std::size_t dim>
struct NodalLoad {
    std::size_t node;  ///< user id of the loaded node, the key of Domain::node(id)
    /// History of each component [F]: entry i acts along degree of freedom i of the node, and an
    /// empty entry contributes zero.
    std::array<TimeFunction, dim> components;

    /// Values of all components at time t.
    ///
    /// \param t  time [T]
    /// \return f_i = components[i](t), or 0 where components[i] is empty [F]
    std::array<double, dim> evaluate(double t) const {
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
/// The degree of freedom must also be constrained in the Model (Model::fix_node,
/// Model::constrain_dof or a node selector), so that the solver does not treat it as an
/// unknown as well (not checked). A rigid-base excitation is a UniformExcitation instead.
struct Prescribed {
    std::size_t  node;  ///< user id of the node, the key of Domain::node(id)
    /// Local degree of freedom of the node, 0-based, below its num_dofs() (not checked).
    std::size_t  dof;

    /// Imposed history u_D(t): a displacement [L] or a rotation [rad], as dof is a translation
    /// or a rotation. An empty function imposes zero.
    TimeFunction value;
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
    std::size_t  axis;  ///< index of the global axis of the motion: 0 = x, 1 = y, 2 = z
    /// Ground acceleration a_g(t) along `axis` [L/T²], in the units of the model; a record in g
    /// or in cm/s² is scaled by the factor of Pattern::add_ground_motion or of the
    /// Accelerogram factories. It must not be empty: DynamicAnalysis calls it without a test.
    TimeFunction acceleration;
};


/// Initial displacement and velocity of the first dim degrees of freedom of one node.
///
/// Pattern::apply_initial_displacement and apply_initial_velocity write these values. Nodes
/// without an InitialCondition start from rest at zero displacement, because
/// DynamicAnalysis::set_initial_conditions zeroes both vectors before it writes them.
///
/// \tparam dim  number of components, the spatial dimension of the model
template <std::size_t dim>
struct InitialCondition {
    std::size_t node;  ///< user id of the node, the key of Domain::node(id)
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
/// DynamicAnalysis::set_boundary_conditions keeps a reference to the pattern in its load and
/// prescribed-value evaluators, so the pattern must outlive the analysis; it copies the
/// excitations. DynamicAnalysis::set_initial_conditions applies the initial conditions once.
///
/// \code
/// fall_n::bc::Pattern<3> pattern;
/// pattern.add_load({.node = 10, .components = {fall_n::bc::constant(5.0e3), {}, {}}});
/// // record: an Accelerogram in g; the factor 9.81 gives m/s²
/// pattern.add_ground_motion({.axis = 0, .acceleration = record.as_time_function()}, 9.81);
/// pattern.add_initial_condition({.node = 7, .displacement = {0.01, 0.0, 0.0}});
/// analysis.set_boundary_conditions(pattern);  // analysis: a DynamicAnalysis
/// analysis.set_initial_conditions(pattern);
/// \endcode
///
/// \tparam dim  spatial dimension of the model, the number of components of NodalLoad and of
///              InitialCondition
template <std::size_t dim>
class Pattern {

    std::vector<NodalLoad<dim>>          loads_;               ///< nodal loads
    std::vector<Prescribed>               prescribed_;          ///< prescribed values
    std::vector<UniformExcitation>             excitations_;   ///< base excitations, factor applied
    std::vector<InitialCondition<dim>> initial_conditions_;  ///< initial states of nodes

    public:

    /// Appends a nodal load.
    ///
    /// \param bc  the load; moved into the pattern
    void add_load(NodalLoad<dim> bc)          { loads_.push_back(std::move(bc)); }
    /// Appends a value u_D(t) imposed on one degree of freedom.
    ///
    /// \param bc  the prescribed value; moved into the pattern
    /// \pre the degree of freedom is constrained in the Model (not checked; see Prescribed)
    void prescribe(Prescribed bc)           { prescribed_.push_back(std::move(bc)); }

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
    void add_ground_motion(UniformExcitation gm, double factor = 1.0) {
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
    void add_initial_condition(InitialCondition<dim> ic) { initial_conditions_.push_back(std::move(ic)); }


    /// Nodal loads, in insertion order. The reference is valid while the pattern lives.
    const auto& loads()             const noexcept { return loads_; }
    /// Prescribed values, in insertion order.
    const auto& prescribed()         const noexcept { return prescribed_; }
    /// Uniform base excitations, in insertion order, with the factor of add_ground_motion
    /// already applied to each acceleration.
    const auto& excitations()     const noexcept { return excitations_; }
    /// Initial conditions, in insertion order.
    const auto& initial_conditions() const noexcept { return initial_conditions_; }

    /// Tells whether the pattern holds at least one uniform base excitation.
    bool has_excitation() const noexcept { return !excitations_.empty(); }
    /// Tells whether the pattern holds at least one prescribed value.
    bool has_prescribed()    const noexcept { return !prescribed_.empty(); }

    /// Tells whether all four lists are empty.
    bool empty() const noexcept {
        return loads_.empty() && prescribed_.empty() &&
               excitations_.empty() && initial_conditions_.empty();
    }


    /// Writes the nodal loads at time t into a local force vector, f = Σ f_load(t).
    ///
    /// Sets f_local to zero, adds the components of every load at the indices of its node
    /// (ADD_VALUES) and assembles the vector.
    ///
    /// Known limitation: for each load the call passes node.num_dofs() values from an array of
    /// dim values. A node with fewer degrees of freedom drops the extra components, and a node
    /// with more, such as a frame or shell node with rotations, reads past the end of the array.
    ///
    /// \tparam ModelT  model type whose get_domain().node(id) returns a Node, such as Model; no
    ///                 concept constrains it
    /// \param t        time [T]
    /// \param f_local  local vector of the DM of the model, overwritten with forces [F]; not owned
    /// \param model    the model whose nodes the loads name; only read
    /// \pre every load names an existing node (not checked)
    template <typename ModelT>
    void evaluate_forces(double t, Vec f_local, ModelT& model) const
    {
        VecSet(f_local, 0.0);

        for (const auto& bc : loads_) {
            const auto& node = model.get_domain().node(bc.node);
            auto f = bc.evaluate(t);
            auto num_dofs = static_cast<PetscInt>(node.num_dofs());
            const auto* dofs = node.dofs().data();

            std::array<PetscScalar, dim> vals{};
            for (std::size_t i = 0; i < dim; ++i)
                vals[i] = f[i];

            VecSetValuesLocal(f_local, num_dofs, dofs, vals.data(), ADD_VALUES);
        }

        VecAssemblyBegin(f_local);
        VecAssemblyEnd(f_local);
    }


    /// Writes the prescribed values at time t into the imposed-solution vector of the model.
    ///
    /// Sets every entry of u_imposed to zero, inserts u_D(t) of each prescribed value at the
    /// index of its degree of freedom (INSERT_VALUES) and assembles the vector. The analysis
    /// then adds u_imposed to the free solution to form the full displacement field. Because of
    /// the reset, an imposed value set by other means, such as Model::constrain_dof with a
    /// nonzero value, is lost: every nonzero imposed value must come from this pattern.
    ///
    /// \tparam ModelT    model type whose get_domain().node(id) returns a Node, such as Model
    /// \param t          time [T]
    /// \param u_imposed  Model::imposed_solution(), a local vector of the DM of the model,
    ///                   overwritten with displacements [L] and rotations [rad]; not owned
    /// \param model      the model whose nodes the values name; only read
    /// \pre every entry names an existing node, and a dof below its num_dofs() that the Model
    ///      constrains (not checked)
    template <typename ModelT>
    void evaluate_prescribed(double t, Vec u_imposed, ModelT& model) const
    {
        VecSet(u_imposed, 0.0);

        for (const auto& bc : prescribed_) {
            const auto& node = model.get_domain().node(bc.node);
            PetscInt dof_idx = node.dofs()[bc.dof];
            PetscScalar val = bc.value ? bc.value(t) : 0.0;

            VecSetValueLocal(u_imposed, dof_idx, val, INSERT_VALUES);
        }

        VecAssemblyBegin(u_imposed);
        VecAssemblyEnd(u_imposed);
    }


    /// Writes the initial displacements u_0 of the listed nodes into a local vector.
    ///
    /// Inserts the values (INSERT_VALUES) and assembles the vector. Entries of other nodes keep
    /// their values; the caller zeroes the vector first. The known limitation of
    /// evaluate_forces applies: a node with more than dim degrees of freedom reads past the
    /// array of dim values.
    ///
    /// \tparam ModelT   model type whose get_domain().node(id) returns a Node, such as Model
    /// \param u_local  local vector of the DM of the model [L]; modified, not owned
    /// \param model    the model whose nodes the conditions name; only read
    /// \pre every condition names an existing node (not checked)
    template <typename ModelT>
    void apply_initial_displacement(Vec u_local, ModelT& model) const
    {
        for (const auto& ic : initial_conditions_) {
            const auto& node = model.get_domain().node(ic.node);
            auto num_dofs = static_cast<PetscInt>(node.num_dofs());
            const auto* dofs = node.dofs().data();

            std::array<PetscScalar, dim> vals{};
            for (std::size_t i = 0; i < dim; ++i)
                vals[i] = ic.displacement[i];

            VecSetValuesLocal(u_local, num_dofs, dofs, vals.data(), INSERT_VALUES);
        }

        VecAssemblyBegin(u_local);
        VecAssemblyEnd(u_local);
    }


    /// Writes the initial velocities u̇_0 of the listed nodes into a local vector.
    ///
    /// Same behavior and limitation as apply_initial_displacement.
    ///
    /// \tparam ModelT   model type whose get_domain().node(id) returns a Node, such as Model
    /// \param v_local  local vector of the DM of the model [L/T]; modified, not owned
    /// \param model    the model whose nodes the conditions name; only read
    /// \pre every condition names an existing node (not checked)
    template <typename ModelT>
    void apply_initial_velocity(Vec v_local, ModelT& model) const
    {
        for (const auto& ic : initial_conditions_) {
            const auto& node = model.get_domain().node(ic.node);
            auto num_dofs = static_cast<PetscInt>(node.num_dofs());
            const auto* dofs = node.dofs().data();

            std::array<PetscScalar, dim> vals{};
            for (std::size_t i = 0; i < dim; ++i)
                vals[i] = ic.velocity[i];

            VecSetValuesLocal(v_local, num_dofs, dofs, vals.data(), INSERT_VALUES);
        }

        VecAssemblyBegin(v_local);
        VecAssemblyEnd(v_local);
    }



};

}  // namespace fall_n::bc


#endif // FN_BOUNDARY_CONDITION_HH
