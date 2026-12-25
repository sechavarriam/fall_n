// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Storage of the internal variables α of one material point, as an injectable policy. A policy
/// decides what is kept of a trial and what a commit has to evaluate again. TwoSlots keeps the
/// committed α and the last trial, OneSlot the committed α only, and NoSlots nothing, for a law
/// without memory. DefaultStorage picks one from the memory class of the law.

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <fall_n/mat/ConstitutiveLaw.hh>

namespace fall_n::mat {

/// Storage of α for one point of a law.
///
/// A value-initialized storage is a virgin point, and a copy is an independent point.
///
/// - variables() gives the committed α_n.
/// - respond(law, k, c, T, D) evaluates a trial at the kinematics k with the host context c, from
///   α_n. It writes the stress T and, when D is not null, the tangent.
/// - linearize(law, k, c, D) writes the tangent at k. A storage that kept the trial of (k, c) may
///   take it from there.
/// - commit(law, k, c) makes α the response to k from α_n, whatever was evaluated last. When the
///   law reports no solution its last iterate is kept.
/// - revert() discards the trial. It does not undo a commit.
/// - set_variables(α) replaces α_n and discards the trial.
///
/// Every evaluation starts from the committed α, and none changes it.
///
/// \tparam Storage  storage type
/// \tparam LawType  law whose variables it keeps
template <class Storage, class LawType>
concept StateStorage = ConstitutiveLaw<LawType> && std::semiregular<Storage> &&
                       requires(Storage& storage,
                                const Storage& stored,
                                const LawType& law,
                                const LawCause<typename LawType::space_type>& k,
                                const HostContextOf<LawType>& context,
                                const VariablesOf<LawType>& alpha,
                                typename LawType::space_type::stress_type& stress,
                                SpaceTangent<typename LawType::space_type>& tangent) {
                           { stored.variables() } -> std::same_as<const VariablesOf<LawType>&>;
                           {
                               storage.respond(law, k, context, stress, &tangent)
                           } -> std::same_as<LawStatus>;
                           {
                               storage.linearize(law, k, context, tangent)
                           } -> std::same_as<LawStatus>;
                           { storage.commit(law, k, context) } -> std::same_as<LawStatus>;
                           storage.revert();
                           storage.set_variables(alpha);
                       };

namespace detail {

/// Whether two strains have the same bits, component by component.
///
/// Zero and minus zero differ, so equal strains always give equal responses.
template <KinematicMeasure StrainType>
[[nodiscard]] bool same_bits(const StrainType& a, const StrainType& b) noexcept
{
    for (std::size_t i = 0; i < StrainType::num_components; ++i) {
        if (std::bit_cast<std::uint64_t>(double{a[i]}) !=
            std::bit_cast<std::uint64_t>(double{b[i]})) {
            return false;
        }
    }
    return true;
}

} // namespace detail

/// The committed α and the last trial.
///
/// A commit at the strain and context of the last trial takes its α without evaluating the law,
/// and linearize reuses the trial when the law is a LinearizableLaw. Any other commit evaluates
/// the law first. The trial of a law that received a kinematic carrier is never reused, because
/// its strain does not identify the evaluation.
///
/// \tparam LawType  law with internal variables
/// \ingroup state_storages
template <class LawType>
class TwoSlots {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<space_type>;
    /// Internal variables α.
    using variables_type = VariablesOf<LawType>;
    /// What the law reads from its host.
    using host_context_type = HostContextOf<LawType>;

    /// Committed internal variables α_n.
    [[nodiscard]] const variables_type& variables() const noexcept { return slots_[committed_]; }

    /// Evaluates a trial at k and keeps it.
    ///
    /// \param law      the law
    /// \param k        kinematics of the trial
    /// \param context  host context of the point
    /// \param stress   stress to write
    /// \param tangent  tangent to write, or null
    LawStatus respond(const LawType& law,
                      const LawCause<space_type>& k,
                      const host_context_type& context,
                      stress_type& stress,
                      tangent_type* tangent)
    {
        has_trial_ = false;
        evaluated_ = false;
        LawOutput<LawType> out{stress, slots_[1 - committed_], trial_data_, tangent};
        const LawStatus status =
            law.respond(LawInput<LawType>{k, slots_[committed_], context}, out);
        if (status == LawStatus::solved) {
            evaluated_ = true;
            if (detail::strain_identifies<LawType>(k)) {
                strain_ = k.strain;
                context_ = context;
                has_trial_ = true;
            }
        }
        return status;
    }

    /// Writes the tangent at k, from the kept trial when it is the one of (k, context).
    ///
    /// \param law      the law
    /// \param k        kinematics
    /// \param context  host context of the point
    /// \param tangent  tangent to write
    LawStatus linearize(const LawType& law,
                        const LawCause<space_type>& k,
                        const host_context_type& context,
                        tangent_type& tangent)
    {
        if constexpr (LinearizableLaw<LawType>) {
            if (holds(k, context)) {
                law.linearize(LawInput<LawType>{k, slots_[committed_], context},
                              LawTrial<LawType>{slots_[1 - committed_], trial_data_}, tangent);
                return LawStatus::solved;
            }
        }
        stress_type stress{};
        return respond(law, k, context, stress, &tangent);
    }

    /// Accepts k: evaluates the law unless the kept trial is the one of (k, context).
    ///
    /// \param law      the law
    /// \param k        converged kinematics
    /// \param context  host context of the point
    LawStatus
    commit(const LawType& law, const LawCause<space_type>& k, const host_context_type& context)
    {
        LawStatus status = LawStatus::solved;
        if (!holds(k, context)) {
            stress_type stress{};
            status = respond(law, k, context, stress, nullptr);
        }
        committed_ = 1 - committed_;
        has_trial_ = false;
        evaluated_ = false;
        return status;
    }

    /// Whether the trial slot holds the solved response of the last respond, and no commit,
    /// revert or set_variables came after it.
    [[nodiscard]] bool evaluated() const noexcept { return evaluated_; }

    /// Accepts the response of the last respond as the committed state, without evaluating the
    /// law. The host calls it when it commits at the kinematics of its last evaluation, which
    /// it identifies itself.
    ///
    /// \pre evaluated()
    void promote() noexcept
    {
        committed_ = 1 - committed_;
        has_trial_ = false;
        evaluated_ = false;
    }

    /// Discards the trial.
    void revert() noexcept
    {
        has_trial_ = false;
        evaluated_ = false;
    }

    /// Replaces the committed α_n and discards the trial.
    ///
    /// \param alpha  internal variables
    void set_variables(const variables_type& alpha)
    {
        slots_[committed_] = alpha;
        has_trial_ = false;
        evaluated_ = false;
    }

    /// Whether the kept trial was evaluated at the strain of k, bit for bit, with this context.
    ///
    /// \param k        kinematics
    /// \param context  host context
    [[nodiscard]] bool holds(const LawCause<space_type>& k,
                             const host_context_type& context) const noexcept
    {
        return has_trial_ && detail::strain_identifies<LawType>(k) &&
               detail::same_bits(strain_, k.strain) && context_ == context;
    }

private:
    variables_type slots_[2]{};
    typename space_type::strain_type strain_{};
    [[no_unique_address]] TrialDataOf<LawType> trial_data_{};
    [[no_unique_address]] host_context_type context_{};
    unsigned char committed_{0};
    bool has_trial_{false};
    bool evaluated_{false};
};

/// The committed α only. A commit evaluates the law again.
///
/// It suits a law whose internal variables are large. Trials are evaluated on the stack.
///
/// \tparam LawType  law with internal variables
/// \ingroup state_storages
template <class LawType>
class OneSlot {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<space_type>;
    /// Internal variables α.
    using variables_type = VariablesOf<LawType>;
    /// What the law reads from its host.
    using host_context_type = HostContextOf<LawType>;

    /// Committed internal variables α_n.
    [[nodiscard]] const variables_type& variables() const noexcept { return variables_; }

    /// Evaluates a trial at k and keeps nothing of it.
    ///
    /// \param law      the law
    /// \param k        kinematics of the trial
    /// \param context  host context of the point
    /// \param stress   stress to write
    /// \param tangent  tangent to write, or null
    LawStatus respond(const LawType& law,
                      const LawCause<space_type>& k,
                      const host_context_type& context,
                      stress_type& stress,
                      tangent_type* tangent) const
    {
        variables_type trial{};
        return evaluate(law, k, context, stress, trial, tangent);
    }

    /// Writes the tangent at k.
    ///
    /// \param law      the law
    /// \param k        kinematics
    /// \param context  host context of the point
    /// \param tangent  tangent to write
    LawStatus linearize(const LawType& law,
                        const LawCause<space_type>& k,
                        const host_context_type& context,
                        tangent_type& tangent) const
    {
        stress_type stress{};
        return respond(law, k, context, stress, &tangent);
    }

    /// Accepts k: evaluates the law and keeps its α.
    ///
    /// \param law      the law
    /// \param k        converged kinematics
    /// \param context  host context of the point
    LawStatus
    commit(const LawType& law, const LawCause<space_type>& k, const host_context_type& context)
    {
        stress_type stress{};
        variables_type trial{};
        const LawStatus status = evaluate(law, k, context, stress, trial, nullptr);
        variables_ = trial;
        return status;
    }

    /// Does nothing: no trial is kept.
    void revert() noexcept {}

    /// Replaces the committed α_n.
    ///
    /// \param alpha  internal variables
    void set_variables(const variables_type& alpha) { variables_ = alpha; }

private:
    LawStatus evaluate(const LawType& law,
                       const LawCause<space_type>& k,
                       const host_context_type& context,
                       stress_type& stress,
                       variables_type& trial,
                       tangent_type* tangent) const
    {
        TrialDataOf<LawType> trial_data{};
        LawOutput<LawType> out{stress, trial, trial_data, tangent};
        return law.respond(LawInput<LawType>{k, variables_, context}, out);
    }

    variables_type variables_{};
};

/// No storage, for a law without memory. A commit changes nothing.
///
/// \tparam LawType  law without internal variables
/// \ingroup state_storages
template <class LawType>
class NoSlots {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<space_type>;
    /// What the law reads from its host.
    using host_context_type = HostContextOf<LawType>;

    /// The law has no internal variables.
    [[nodiscard]] static constexpr const Absent& variables() noexcept { return absent; }

    /// Evaluates the law at k.
    ///
    /// \param law      the law
    /// \param k        kinematics
    /// \param context  host context of the point
    /// \param stress   stress to write
    /// \param tangent  tangent to write, or null
    static LawStatus respond(const LawType& law,
                             const LawCause<space_type>& k,
                             const host_context_type& context,
                             stress_type& stress,
                             tangent_type* tangent)
    {
        const Absent committed{};
        Absent trial{};
        TrialDataOf<LawType> trial_data{};
        LawOutput<LawType> out{stress, trial, trial_data, tangent};
        return law.respond(LawInput<LawType>{k, committed, context}, out);
    }

    /// Writes the tangent at k. A law that linearizes without trial data is asked for the tangent
    /// alone, and any other for a response with it.
    ///
    /// \param law      the law
    /// \param k        kinematics
    /// \param context  host context of the point
    /// \param tangent  tangent to write
    static LawStatus linearize(const LawType& law,
                               const LawCause<space_type>& k,
                               const host_context_type& context,
                               tangent_type& tangent)
    {
        if constexpr (LinearizableLaw<LawType> && std::same_as<TrialDataOf<LawType>, Absent>) {
            law.linearize(LawInput<LawType>{k, absent, context}, LawTrial<LawType>{absent, absent},
                          tangent);
            return LawStatus::solved;
        } else {
            stress_type stress{};
            return respond(law, k, context, stress, &tangent);
        }
    }

    /// Does nothing: there is no α to advance.
    static LawStatus
    commit(const LawType&, const LawCause<space_type>&, const host_context_type&) noexcept
    {
        return LawStatus::solved;
    }

    /// Does nothing: no trial is kept.
    static void revert() noexcept {}

    /// True: a law without memory has nothing to evaluate before a commit.
    [[nodiscard]] static constexpr bool evaluated() noexcept { return true; }

    /// Does nothing: there is no trial to accept.
    static void promote() noexcept {}

    /// Does nothing: there is no α to replace.
    static void set_variables(const Absent&) noexcept {}
};

/// Storage that the memory class of a law suggests: NoSlots for Memoryless, TwoSlots for Markov.
///
/// \tparam LawType  law type
template <class LawType>
using DefaultStorage = std::
    conditional_t<std::same_as<MemoryOf<LawType>, Memoryless>, NoSlots<LawType>, TwoSlots<LawType>>;

} // namespace fall_n::mat
