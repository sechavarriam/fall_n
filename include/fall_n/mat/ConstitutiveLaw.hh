// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The contract of a constitutive law, the incremental map (K_{n+1}, α_n) ↦ (T_{n+1}, α_{n+1},
/// D_{n+1}) of [SimoHughes1998_ComputationalInelasticity]. ConstitutiveLaw asks for one member,
/// respond(in, out), whose arguments LawInput and LawOutput hold only the parts that the law
/// declares. LinearizableLaw adds the tangent of a trial already solved, and FunctionLaw builds
/// a law from a callable.

#include <concepts>
#include <type_traits>
#include <utility>

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/mat/State.hh>

namespace fall_n::mat {

/// What a law says about the trial it evaluated.
enum class LawStatus : unsigned char {
    solved,      ///< the outputs are the response at the given strain
    no_solution, ///< the local problem has none; the outputs hold the last iterate
};

/// The status of two evaluations together: solved when both are.
[[nodiscard]] constexpr LawStatus worst(LawStatus a, LawStatus b) noexcept
{
    return a == LawStatus::solved ? b : a;
}

/// Memory class of a law whose response depends on the present strain only.
struct Memoryless {};

/// Memory class of a law whose response depends on the present strain and the committed α.
struct Markov {};

namespace detail {

/// Absent, the part a law does not declare.
template <class LawType>
struct VariablesTrait {
    using type = Absent;
};
template <class LawType>
    requires requires { typename LawType::variables_type; }
struct VariablesTrait<LawType> {
    using type = typename LawType::variables_type;
};

template <class LawType>
struct HostContextTrait {
    using type = Absent;
};
template <class LawType>
    requires requires { typename LawType::host_context_type; }
struct HostContextTrait<LawType> {
    using type = typename LawType::host_context_type;
};

template <class LawType>
struct TrialDataTrait {
    using type = Absent;
};
template <class LawType>
    requires requires { typename LawType::trial_data_type; }
struct TrialDataTrait<LawType> {
    using type = typename LawType::trial_data_type;
};

template <class LawType>
struct MeasuresTrait {
    using type = Absent;
};
template <class LawType>
    requires requires { typename LawType::measures_type; }
struct MeasuresTrait<LawType> {
    using type = typename LawType::measures_type;
};

/// True for Absent and const Absent.
template <class Part>
concept AbsentPart = std::same_as<std::remove_const_t<Part>, Absent>;

/// Member `variables` of an argument of a law, missing when the law declares none.
template <class Part>
struct VariablesPart {
    Part& variables;
    constexpr explicit VariablesPart(Part& part) noexcept : variables{part} {}
};
template <AbsentPart Part>
struct VariablesPart<Part> {
    constexpr explicit VariablesPart(Part&) noexcept {}
};

/// Member `host_context`, missing when the law declares none.
template <class Part>
struct HostContextPart {
    const Part& host_context;
    constexpr explicit HostContextPart(const Part& part) noexcept : host_context{part} {}
};
template <AbsentPart Part>
struct HostContextPart<Part> {
    constexpr explicit HostContextPart(const Part&) noexcept {}
};

/// Member `trial_data`, missing when the law declares none.
template <class Part>
struct TrialDataPart {
    Part& trial_data;
    constexpr explicit TrialDataPart(Part& part) noexcept : trial_data{part} {}
};
template <AbsentPart Part>
struct TrialDataPart<Part> {
    constexpr explicit TrialDataPart(Part&) noexcept {}
};

/// Member `measures`, missing when the law does not read the kinematic carrier.
template <class Part>
struct MeasuresPart {
    const Part* measures{nullptr};
    constexpr MeasuresPart() noexcept = default;
    constexpr explicit MeasuresPart(const Part* part) noexcept : measures{part} {}
};
template <AbsentPart Part>
struct MeasuresPart<Part> {
    constexpr MeasuresPart() noexcept = default;
};

/// Kinematic carrier of the points of a space, Absent when the space is not a continuum.
template <class Space>
struct CarrierTrait {
    using type = Absent;
};
template <class Space>
    requires(Space::is_continuum)
struct CarrierTrait<Space> {
    using type = fall_n::kin::Measures<Space::dim>;
};
template <class Space>
using CarrierOf = typename CarrierTrait<Space>::type;

} // namespace detail

/// Internal variables α of a law: LawType::variables_type, or Absent when it declares none.
template <class LawType>
using VariablesOf = typename detail::VariablesTrait<LawType>::type;

/// What a law reads from its host: LawType::host_context_type, or Absent.
template <class LawType>
using HostContextOf = typename detail::HostContextTrait<LawType>::type;

/// What a law keeps of a solved trial to linearize it: LawType::trial_data_type, or Absent.
template <class LawType>
using TrialDataOf = typename detail::TrialDataTrait<LawType>::type;

/// Kinematic carrier that a law reads besides the strain: LawType::measures_type, or Absent.
template <class LawType>
using MeasuresOf = typename detail::MeasuresTrait<LawType>::type;

/// Memory class of a law, deduced from whether it declares internal variables.
template <class LawType>
using MemoryOf = std::conditional_t<std::same_as<VariablesOf<LawType>, Absent>, Memoryless, Markov>;

/// State s = (K, α) of a point with this law.
template <class LawType>
using StateOf = State<typename LawType::space_type, VariablesOf<LawType>>;

/// The kinematics at which the laws of a space are evaluated.
///
/// It is built from a strain, or from the carrier kin::Measures of a continuum point. In the
/// second case strain is the active strain of the carrier, and `measures` points to the carrier
/// for the laws that read it. The carrier is not copied, so it has to outlive the call. A space
/// that is not a continuum has no member `measures`.
///
/// \tparam Space  constitutive space
template <ConstitutiveSpace Space>
struct LawCause : detail::MeasuresPart<detail::CarrierOf<Space>> {
    /// Strain K of the space.
    using strain_type = typename Space::strain_type;

    /// Strain K_{n+1}.
    strain_type strain;

    /// Evaluation at a strain.
    LawCause(const strain_type& k) : strain{k} {}

    /// Evaluation at the kinematics of a continuum point.
    ///
    /// \param kin  carrier of the point, not copied
    LawCause(const detail::CarrierOf<Space>& kin)
        requires(!detail::AbsentPart<detail::CarrierOf<Space>>)
        : detail::MeasuresPart<detail::CarrierOf<Space>>{&kin},
          strain{make_strain<strain_type>(kin)}
    {
    }
};

namespace detail {

/// The carrier of a cause as the law reads it, missing when the law does not declare it.
template <class LawType>
[[nodiscard]] MeasuresPart<MeasuresOf<LawType>>
carrier(const LawCause<typename LawType::space_type>& cause) noexcept
{
    if constexpr (std::same_as<MeasuresOf<LawType>, Absent>) {
        return {};
    } else {
        return MeasuresPart<MeasuresOf<LawType>>{cause.measures};
    }
}

/// Whether a cause carries more than its strain.
template <class Space>
[[nodiscard]] bool has_carrier(const LawCause<Space>& cause) noexcept
{
    if constexpr (std::same_as<CarrierOf<Space>, Absent>) {
        return false;
    } else {
        return cause.measures != nullptr;
    }
}

/// Whether the strain of a cause identifies the evaluation of a law. It does not when the law
/// receives a kinematic carrier, which holds more than the strain.
template <class LawType>
[[nodiscard]] bool strain_identifies(const LawCause<typename LawType::space_type>& cause) noexcept
{
    if constexpr (std::same_as<MeasuresOf<LawType>, Absent>) {
        return true;
    } else {
        return !has_carrier(cause);
    }
}

} // namespace detail

/// What a law reads in one evaluation.
///
/// Members, each present only when the law declares it, except strain:
///
/// - `strain`, the strain K_{n+1};
/// - `variables`, the committed internal variables α_n (variables_type);
/// - `host_context`, what the host of the point provides (host_context_type);
/// - `measures`, a pointer to the kinematic carrier, null when the law is evaluated at a strain
///   alone (measures_type).
///
/// The members are references. They are valid during the call.
///
/// \tparam LawType  law type
template <class LawType>
struct LawInput : detail::VariablesPart<const VariablesOf<LawType>>,
                  detail::HostContextPart<HostContextOf<LawType>>,
                  detail::MeasuresPart<MeasuresOf<LawType>> {
    /// Strain K of the space of the law.
    using strain_type = typename LawType::space_type::strain_type;

    /// Strain K_{n+1}.
    const strain_type& strain;

    /// Binds the parts. An Absent stands for a part the law does not declare.
    ///
    /// \param cause      kinematics of the evaluation
    /// \param variables  committed internal variables α_n
    /// \param context    context that the host provides
    LawInput(const LawCause<typename LawType::space_type>& cause,
             const VariablesOf<LawType>& variables,
             const HostContextOf<LawType>& context) noexcept
        : detail::VariablesPart<const VariablesOf<LawType>>{variables},
          detail::HostContextPart<HostContextOf<LawType>>{context},
          detail::MeasuresPart<MeasuresOf<LawType>>{detail::carrier<LawType>(cause)},
          strain{cause.strain}
    {
    }

    /// The input of another law with the same parts, for a law that wraps this one.
    ///
    /// \tparam OuterLaw  law with the same strain, variables, host context and measures
    /// \param outer  input of the wrapping law
    template <class OuterLaw>
        requires(!std::same_as<OuterLaw, LawType>)
    explicit LawInput(const LawInput<OuterLaw>& outer) noexcept
        : detail::VariablesPart<const VariablesOf<LawType>>{outer},
          detail::HostContextPart<HostContextOf<LawType>>{outer},
          detail::MeasuresPart<MeasuresOf<LawType>>{outer},
          strain{outer.strain}
    {
    }
};

/// Where a law writes the result of one evaluation.
///
/// Members, each present only when the law declares it, except stress and tangent:
///
/// - `stress`, the stress T_{n+1};
/// - `variables`, the internal variables α_{n+1} (variables_type);
/// - `trial_data`, what linearize reuses (trial_data_type);
/// - `tangent`, a pointer to D_{n+1}, null when the caller does not ask for it.
///
/// The law writes every member except a null tangent, whatever they held before. variables never
/// refers to the same object as the variables of the input.
///
/// \tparam LawType  law type
template <class LawType>
struct LawOutput : detail::VariablesPart<VariablesOf<LawType>>,
                   detail::TrialDataPart<TrialDataOf<LawType>> {
    /// Stress T of the space of the law.
    using stress_type = typename LawType::space_type::stress_type;
    /// Tangent D of the space of the law.
    using tangent_type = SpaceTangent<typename LawType::space_type>;

    /// Stress T_{n+1}.
    stress_type& stress;
    /// Tangent D_{n+1} = ∂T_{n+1}/∂K_{n+1}, or null.
    tangent_type* tangent;

    /// Binds the parts. An Absent stands for a part the law does not declare.
    ///
    /// \param t           stress to write
    /// \param variables   internal variables α_{n+1} to write
    /// \param trial_data  data for linearize to write
    /// \param d           tangent to write, or null
    LawOutput(stress_type& t,
              VariablesOf<LawType>& variables,
              TrialDataOf<LawType>& trial_data,
              tangent_type* d) noexcept
        : detail::VariablesPart<VariablesOf<LawType>>{variables},
          detail::TrialDataPart<TrialDataOf<LawType>>{trial_data},
          stress{t},
          tangent{d}
    {
    }

    /// The output of another law with the same parts, for a law that wraps this one.
    ///
    /// \tparam OuterLaw  law with the same stress, variables and trial data
    /// \param outer  output of the wrapping law
    template <class OuterLaw>
        requires(!std::same_as<OuterLaw, LawType>)
    explicit LawOutput(const LawOutput<OuterLaw>& outer) noexcept
        : detail::VariablesPart<VariablesOf<LawType>>{outer},
          detail::TrialDataPart<TrialDataOf<LawType>>{outer},
          stress{outer.stress},
          tangent{outer.tangent}
    {
    }
};

/// A solved trial, as linearize reads it.
///
/// Members, each present only when the law declares it: `variables`, the internal variables
/// α_{n+1} that respond wrote, and `trial_data`.
///
/// \tparam LawType  law type
template <class LawType>
struct LawTrial : detail::VariablesPart<const VariablesOf<LawType>>,
                  detail::TrialDataPart<const TrialDataOf<LawType>> {
    /// Binds the parts. An Absent stands for a part the law does not declare.
    ///
    /// \param variables   internal variables α_{n+1} of the trial
    /// \param trial_data  data that respond left for linearize
    LawTrial(const VariablesOf<LawType>& variables, const TrialDataOf<LawType>& trial_data) noexcept
        : detail::VariablesPart<const VariablesOf<LawType>>{variables},
          detail::TrialDataPart<const TrialDataOf<LawType>>{trial_data}
    {
    }

    /// The trial of another law with the same parts, for a law that wraps this one and passes
    /// the trial on to its linearize.
    ///
    /// \tparam OuterLaw  law with the same variables and trial data
    /// \param outer  trial of the wrapping law
    template <class OuterLaw>
        requires(!std::same_as<OuterLaw, LawType>)
    explicit LawTrial(const LawTrial<OuterLaw>& outer) noexcept
        : detail::VariablesPart<const VariablesOf<LawType>>{outer},
          detail::TrialDataPart<const TrialDataOf<LawType>>{outer}
    {
    }
};

/// A constitutive law, the map (K_{n+1}, α_n) ↦ (T_{n+1}, α_{n+1}, D_{n+1}).
///
/// LawType declares space_type and, when it has them, variables_type, host_context_type,
/// measures_type and trial_data_type. On a const law, respond(in, out) reads a LawInput, writes a
/// LawOutput and returns a LawStatus. A law holds parameters and no state. It is a pure function
/// of its input: it writes only the output, so one object serves every point of a material from
/// several threads. A law with a host context also gives neutral_host_context(), the context at
/// which the tangent of the virgin material is defined.
///
/// \tparam LawType  law type
template <class LawType>
concept ConstitutiveLaw =
    requires { typename LawType::space_type; } && ConstitutiveSpace<typename LawType::space_type> &&
    std::copy_constructible<LawType> && InternalVariables<VariablesOf<LawType>> &&
    std::semiregular<TrialDataOf<LawType>> && std::regular<HostContextOf<LawType>> &&
    (std::same_as<MeasuresOf<LawType>, Absent> ||
     std::same_as<MeasuresOf<LawType>, detail::CarrierOf<typename LawType::space_type>>) &&
    requires(const LawType& law, const LawInput<LawType>& in, LawOutput<LawType>& out) {
        { law.respond(in, out) } -> std::same_as<LawStatus>;
    } && (std::same_as<HostContextOf<LawType>, Absent> || requires(const LawType& law) {
        { law.neutral_host_context() } -> std::same_as<HostContextOf<LawType>>;
    });

/// A law that gives the tangent of a trial it already solved.
///
/// linearize(in, trial, D) writes in D the tangent that respond would write for the same input,
/// bit for bit, without solving the local problem again. The input is the one of that respond.
///
/// \tparam LawType  law type
template <class LawType>
concept LinearizableLaw =
    ConstitutiveLaw<LawType> && requires(const LawType& law,
                                         const LawInput<LawType>& in,
                                         const LawTrial<LawType>& trial,
                                         SpaceTangent<typename LawType::space_type>& tangent) {
        { law.linearize(in, trial, tangent) } -> std::same_as<void>;
    };

/// Context at which the tangent of the virgin material is defined, Absent for a law without one.
///
/// \param law  the law
template <ConstitutiveLaw LawType>
[[nodiscard]] HostContextOf<LawType> neutral_host_context(const LawType& law)
{
    if constexpr (std::same_as<HostContextOf<LawType>, Absent>) {
        return {};
    } else {
        return law.neutral_host_context();
    }
}

/// A law whose response is a callable f(in, out), such as a generic lambda.
///
/// f writes out as respond does. A callable that returns nothing always has a solution.
///
/// \tparam Space      constitutive space
/// \tparam Variables  internal variables α, Absent for a law without memory
/// \tparam Function   callable with a LawInput and a LawOutput of this law, const
template <ConstitutiveSpace Space, InternalVariables Variables, class Function>
class FunctionLaw {
public:
    /// Constitutive space of the law.
    using space_type = Space;
    /// Internal variables α.
    using variables_type = Variables;

    /// Takes the callable.
    ///
    /// \param function  response of the law
    explicit FunctionLaw(Function function) : function_{std::move(function)} {}

    /// Response of the law.
    ///
    /// \param in   strain and committed variables
    /// \param out  stress, variables and tangent to write
    /// \return  what the callable returns, or LawStatus::solved when it returns nothing
    LawStatus respond(const LawInput<FunctionLaw>& in, LawOutput<FunctionLaw>& out) const
    {
        if constexpr (std::same_as<decltype(function_(in, out)), LawStatus>) {
            return function_(in, out);
        } else {
            function_(in, out);
            return LawStatus::solved;
        }
    }

private:
    Function function_;
};

/// Builds a law from a callable f(in, out).
///
/// \tparam Space      constitutive space
/// \tparam Variables  internal variables α, Absent by default
/// \param function  response of the law
template <ConstitutiveSpace Space, InternalVariables Variables = Absent, class Function>
[[nodiscard]] FunctionLaw<Space, Variables, Function> make_law(Function function)
{
    return FunctionLaw<Space, Variables, Function>{std::move(function)};
}

} // namespace fall_n::mat
