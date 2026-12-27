// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// One point of a law with the type of the law visible, for the tests of a law: the point that
// mat::LawMaterial::point() gives, with the response of a point that holds variables given by the
// caller on top of it.
#pragma once

#include <utility>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointBlock.hh>

namespace fall_n::test {

/// One point of the material of a law. It evaluates from its committed variables and changes
/// them only at a commit, as the points of an element do. A copy is an independent point.
template <mat::ConstitutiveLaw LawType>
class LawPoint {
public:
    using space_type = typename LawType::space_type;
    using cause_type = mat::LawCause<space_type>;
    using variables_type = mat::VariablesOf<LawType>;

    /// A virgin point of the material of a law.
    explicit LawPoint(LawType law) : point_{mat::LawMaterial<LawType>{std::move(law)}.point()} {}

    /// The law that the point evaluates.
    [[nodiscard]] const LawType& law() const noexcept { return point_.law(); }

    /// Stress at k from the committed variables. Nothing changes.
    [[nodiscard]] auto stress(const cause_type& k) const { return point_.stress(k); }

    /// Tangent at k from the committed variables. Nothing changes.
    [[nodiscard]] auto tangent(const cause_type& k) const { return point_.tangent(k); }

    /// Tangent D₀ of the virgin material at zero strain.
    [[nodiscard]] auto initial_tangent() const { return point_.initial_tangent(); }

    /// Accepts the converged cause k.
    mat::LawStatus commit(const cause_type& k) { return point_.commit(k); }

    /// Drops a pending trial.
    void revert() noexcept { point_.revert(); }

    /// The committed variables.
    [[nodiscard]] const variables_type& variables() const noexcept { return point_.variables(); }

    /// Replaces the committed variables.
    void set_variables(const variables_type& alpha) { point_.set_variables(alpha); }

    /// Stress at k of a point of this law whose committed variables are alpha.
    [[nodiscard]] auto stress(const cause_type& k, const variables_type& alpha) const
    {
        return with(alpha).stress(k);
    }

    /// Tangent at k of a point of this law whose committed variables are alpha.
    [[nodiscard]] auto tangent(const cause_type& k, const variables_type& alpha) const
    {
        return with(alpha).tangent(k);
    }

    /// Advances alpha to the converged cause k, as the commit of a point that holds alpha.
    mat::LawStatus commit(variables_type& alpha, const cause_type& k) const
    {
        LawPoint other = with(alpha);
        const mat::LawStatus status = other.commit(k);
        alpha = other.variables();
        return status;
    }

private:
    /// A copy of this point with the committed variables alpha.
    [[nodiscard]] LawPoint with(const variables_type& alpha) const
    {
        LawPoint other{*this};
        other.set_variables(alpha);
        return other;
    }

    mat::MaterialPoint<space_type, typename mat::LawMaterial<LawType>::points_type> point_;
};

/// A law with the parameters and the options of another and the tangent mode given, for a
/// point that is built from it.
template <mat::ConstitutiveLaw LawType, class Mode>
[[nodiscard]] LawType with_tangent(const LawType& law, Mode mode)
{
    auto options = law.options();
    options.tangent = mode;
    return LawType{law.parameters(), options};
}

/// Stress at k of a point of the law whose committed variables are alpha.
template <mat::ConstitutiveLaw LawType>
[[nodiscard]] auto stress(const LawType& law,
                          const mat::LawCause<typename LawType::space_type>& k,
                          const mat::VariablesOf<LawType>& alpha)
{
    return LawPoint<LawType>{law}.stress(k, alpha);
}

/// Tangent at k of a point of the law whose committed variables are alpha.
template <mat::ConstitutiveLaw LawType>
[[nodiscard]] auto tangent(const LawType& law,
                           const mat::LawCause<typename LawType::space_type>& k,
                           const mat::VariablesOf<LawType>& alpha)
{
    return LawPoint<LawType>{law}.tangent(k, alpha);
}

/// Advances alpha to the converged cause k, as the commit of a point of the law that holds alpha.
template <mat::ConstitutiveLaw LawType>
mat::LawStatus commit(const LawType& law,
                      mat::VariablesOf<LawType>& alpha,
                      const mat::LawCause<typename LawType::space_type>& k)
{
    return LawPoint<LawType>{law}.commit(alpha, k);
}

/// Stress and tangent of a law at k from the variables alpha, and the variables after the
/// increment, by one call of respond.
template <mat::ConstitutiveLaw LawType>
struct LawResponse {
    typename LawType::space_type::stress_type stress{};
    mat::SpaceTangent<typename LawType::space_type> tangent{};
    mat::VariablesOf<LawType> variables{};
    mat::LawStatus status{mat::LawStatus::solved};
};

/// Response of a law at k from the variables alpha, with its neutral host context when it reads
/// one.
template <mat::ConstitutiveLaw LawType>
[[nodiscard]] LawResponse<LawType> respond(const LawType& law,
                                           const mat::LawCause<typename LawType::space_type>& k,
                                           const mat::VariablesOf<LawType>& alpha)
{
    LawResponse<LawType> response;
    response.tangent.setZero();
    mat::TrialDataOf<LawType> unused{};
    mat::LawOutput<LawType> out{response.stress, response.variables, unused, &response.tangent};
    const mat::HostContextOf<LawType> context = mat::neutral_host_context(law);
    response.status = law.respond(mat::LawInput<LawType>{k, alpha, context}, out);
    return response;
}

} // namespace fall_n::test
