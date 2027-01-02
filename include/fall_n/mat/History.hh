// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::History, the accepted history of a set of material points as a value: the committed
/// internal variables of each point and what each of its failure criteria keeps. A set gives it with
/// history() and another one takes it with take_history(), which keeps the law, the parameters of
/// the criteria and the host context of the set that takes it. It serves to pass a history from an
/// element to another, to put back an accepted state, and to write that state as bytes.

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::mat {

namespace detail {

/// What a set of points gives as its history and what a History can hold.
///
/// - It converts to false when part of the points gave none, and then no set takes it.
/// - unwritable_law() names a law or a criterion whose variables have no form as bytes, or is empty.
/// - write(out) appends the bytes, and read(in) replaces the values with those of the bytes. The
///   value to read into comes from the history of the same points, which gives its form.
template <class Kept>
concept KeptHistory =
    std::semiregular<Kept> &&
    requires(Kept& kept, const Kept& stored, util::ByteWriter& out, util::ByteReader& in) {
        static_cast<bool>(stored);
        { stored.num_points() } -> std::convertible_to<std::size_t>;
        { stored.unwritable_law() } -> std::convertible_to<std::string_view>;
        stored.write(out);
        kept.read(in);
    };

/// Throws when a law or a criterion has no form as bytes.
inline void require_writable(std::string_view law)
{
    if (!law.empty()) {
        throw Error{ErrorKind::usage,
                    std::format("fall_n::mat::History: the variables of {} have no form as bytes. "
                                "List their fields in a member each_variable: see "
                                "fall_n::mat::Archivable.",
                                law)};
    }
}

/// Reads the head of a history and checks that it is the one expected.
inline void
read_head(util::ByteReader& in, std::uint64_t form, std::size_t count, std::string_view owner)
{
    std::uint64_t written_form = 0;
    std::uint64_t written_count = 0;
    in.read(written_form);
    in.read(written_count);
    if (written_form != form || written_count != std::uint64_t{count}) {
        throw Error{ErrorKind::io,
                    std::format("fall_n::mat::History: the bytes are not the history of {} points "
                                "of {}",
                                count, owner)};
    }
}

/// The history of a set that gives none.
struct NoHistory {
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return false; }
    [[nodiscard]] static constexpr std::size_t num_points() noexcept { return 0; }
    [[nodiscard]] static constexpr std::string_view unwritable_law() noexcept
    {
        return "a set of points without history()";
    }
    static void write(util::ByteWriter&) { require_writable(unwritable_law()); }
    static void read(util::ByteReader&) { require_writable(unwritable_law()); }
};

/// The committed internal variables of the points of one law.
template <class Variables>
struct VariablesHistory {
    /// α of each point.
    std::vector<Variables> variables{};
    /// Name of the law, for the text of an error.
    std::string_view law{};

    [[nodiscard]] explicit constexpr operator bool() const noexcept { return true; }
    [[nodiscard]] std::size_t num_points() const noexcept { return variables.size(); }
    [[nodiscard]] std::string_view unwritable_law() const noexcept
    {
        return Archivable<Variables> ? std::string_view{} : law;
    }

    void write(util::ByteWriter& out) const
    {
        if constexpr (Archivable<Variables>) {
            out.write(mix_form(hash_basis, Variables{}));
            out.write(std::uint64_t{variables.size()});
            if constexpr (copied_whole) {
                out.write_all(std::span<const Variables>{variables});
            } else {
                for (const Variables& alpha : variables) {
                    write_value(out, alpha);
                }
            }
        } else {
            require_writable(law);
        }
    }

    void read([[maybe_unused]] util::ByteReader& in)
    {
        if constexpr (Archivable<Variables>) {
            read_head(in, mix_form(hash_basis, Variables{}), variables.size(), law);
            if constexpr (copied_whole) {
                in.read_all(std::span<Variables>{variables});
            } else {
                for (std::size_t i = 0; i < variables.size(); ++i) {
                    Variables alpha{};
                    read_value(in, alpha);
                    variables[i] = alpha;
                }
            }
        } else {
            require_writable(law);
        }
    }

private:
    // The variables of all the points go in one copy when each one is its bytes. A vector of bool
    // has no contiguous values.
    static constexpr bool copied_whole = Serializable<Variables> && !ListsVariables<Variables> &&
                                         !FixedMatrix<Variables> && !std::same_as<Variables, bool>;
};

/// Points of a law without memory: only their number.
template <>
struct VariablesHistory<Absent> {
    /// Number of points.
    std::size_t count{0};
    /// Name of the law, for the text of an error.
    std::string_view law{};

    [[nodiscard]] explicit constexpr operator bool() const noexcept { return true; }
    [[nodiscard]] std::size_t num_points() const noexcept { return count; }
    [[nodiscard]] static constexpr std::string_view unwritable_law() noexcept { return {}; }

    void write(util::ByteWriter& out) const
    {
        out.write(mix_form(hash_basis, Absent{}));
        out.write(std::uint64_t{count});
    }
    void read(util::ByteReader& in) const
    {
        read_head(in, mix_form(hash_basis, Absent{}), count, law);
    }
};

/// The history of the points below a criterion and what the criterion keeps of each one. The type
/// of the criterion is part of it: the demand of a criterion means nothing to another.
template <KeptHistory Inner, class Criterion>
struct CriterionHistory {
    /// What the criterion keeps of a point.
    struct Kept {
        [[no_unique_address]] VariablesOf<Criterion> variables{};
        double demand{0.0};
    };

    /// History of the points that the criterion follows.
    Inner points{};
    /// Variables and demand of the criterion at each point.
    std::vector<Kept> kept{};

    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(points); }
    [[nodiscard]] std::size_t num_points() const noexcept { return kept.size(); }
    [[nodiscard]] std::string_view unwritable_law() const
    {
        if constexpr (!Archivable<VariablesOf<Criterion>>) {
            return util::type_name<Criterion>();
        } else {
            return points.unwritable_law();
        }
    }

    void write(util::ByteWriter& out) const
    {
        points.write(out);
        if constexpr (Archivable<VariablesOf<Criterion>>) {
            out.write(form());
            out.write(std::uint64_t{kept.size()});
            for (const Kept& record : kept) {
                write_value(out, record.variables);
                out.write(record.demand);
            }
        } else {
            require_writable(unwritable_law());
        }
    }

    void read(util::ByteReader& in)
    {
        points.read(in);
        if constexpr (Archivable<VariablesOf<Criterion>>) {
            read_head(in, form(), kept.size(), util::type_name<Criterion>());
            for (Kept& record : kept) {
                read_value(in, record.variables);
                in.read(record.demand);
            }
        } else {
            require_writable(unwritable_law());
        }
    }

private:
    [[nodiscard]] static std::uint64_t form()
    {
        return mix_form(mix(hash_basis, util::type_name<Criterion>()), VariablesOf<Criterion>{});
    }
};

/// A set of points that gives its history and takes one.
///
/// history(out) writes into a value that may come from an earlier call, whose memory it uses again.
/// take_history(h) returns false, and changes nothing, when can_take_history(h) is false.
template <class Points>
concept HistoryKeeping =
    requires { typename Points::history_type; } && KeptHistory<typename Points::history_type> &&
    requires(Points& points,
             const Points& stored,
             typename Points::history_type& out,
             const typename Points::history_type& history) {
        stored.history(out);
        { stored.can_take_history(history) } -> std::convertible_to<bool>;
        { points.take_history(history) } -> std::convertible_to<bool>;
    };

template <class Points>
struct HistoryTrait {
    using type = NoHistory;
};
template <HistoryKeeping Points>
struct HistoryTrait<Points> {
    using type = typename Points::history_type;
};

/// Type of the history of a set of points, NoHistory when it gives none.
template <class Points>
using HistoryOf = typename HistoryTrait<Points>::type;

/// A kept history behind virtual functions.
class HistoryInterface {
public:
    virtual ~HistoryInterface() = default;
    [[nodiscard]] virtual std::unique_ptr<HistoryInterface> clone() const = 0;
    /// Takes the values of another history of the same type. False, without a change, for any other.
    [[nodiscard]] virtual bool assign(const HistoryInterface& other) = 0;
    [[nodiscard]] virtual std::size_t num_points() const = 0;
    [[nodiscard]] virtual std::string_view unwritable_law() const = 0;
    virtual void write(util::ByteWriter& out) const = 0;
    virtual void read(util::ByteReader& in) = 0;

protected:
    HistoryInterface() = default;
    HistoryInterface(const HistoryInterface&) = default;
    HistoryInterface& operator=(const HistoryInterface&) = default;
};

/// A typed history behind HistoryInterface.
template <KeptHistory Kept>
class HistoryHolder final : public HistoryInterface {
public:
    [[nodiscard]] std::unique_ptr<HistoryInterface> clone() const override
    {
        return std::make_unique<HistoryHolder>(*this);
    }
    [[nodiscard]] bool assign(const HistoryInterface& other) override
    {
        if (typeid(other) != typeid(HistoryHolder)) {
            return false;
        }
        kept = static_cast<const HistoryHolder&>(other).kept;
        return true;
    }
    [[nodiscard]] std::size_t num_points() const override { return kept.num_points(); }
    [[nodiscard]] std::string_view unwritable_law() const override { return kept.unwritable_law(); }
    void write(util::ByteWriter& out) const override { kept.write(out); }
    void read(util::ByteReader& in) override { kept.read(in); }

    Kept kept{};
};

/// True when a history is there and is one of type Kept.
template <KeptHistory Kept>
[[nodiscard]] bool is_holder_of(const HistoryInterface* history) noexcept
{
    if (history == nullptr) {
        return false;
    }
    const HistoryInterface& held = *history;
    return typeid(held) == typeid(HistoryHolder<Kept>);
}

} // namespace detail

/// The accepted history of a set of material points, whatever their law.
///
/// It holds the committed internal variables α of each point and, for each failure criterion of the
/// material, its variables and its demand. It does not hold the law, the parameters of the criteria,
/// the host context or the trial of a point. mat::Block gives it, and the points of a section give
/// one with that of every fiber.
///
/// \code
/// const mat::History accepted = points.history();
/// ...
/// (void)points.take_history(accepted);  // back to the accepted state
/// (void)others.take_history(accepted);  // others keep their own law
/// \endcode
///
/// The set that takes it must have as many points, with internal variables of the same type and
/// criteria of the same type in the same order. The history says nothing of the strain, which is the
/// kinematics of the host, nor of the cell or the layout of fibers that the points stand on.
///
/// The bytes serve to resume the program that wrote them, on the same machine.
///
/// \code
/// util::ByteWriter out;
/// points.history().write(out);
/// ...
/// mat::History resumed = points.history();  // the form of these points
/// util::ByteReader in{out.bytes()};
/// resumed.read(in);
/// (void)points.take_history(resumed);
/// \endcode
///
/// A copy is independent. An empty history, the default one, is that of no set.
class History {
public:
    /// Empty history.
    History() noexcept = default;
    /// Copies the values.
    History(const History& other) : holder_{other.holder_ ? other.holder_->clone() : nullptr} {}
    /// Takes the values of other, which is left empty.
    History(History&&) noexcept = default;
    /// Copies the values, into the memory of this history when both are of points of one type.
    History& operator=(const History& other)
    {
        if (this == &other) {
            return *this;
        }
        if (!other.holder_) {
            holder_.reset();
        } else if (!holder_ || !holder_->assign(*other.holder_)) {
            holder_ = other.holder_->clone();
        }
        return *this;
    }
    /// Takes the values of other, which is left empty.
    History& operator=(History&&) noexcept = default;
    /// Destroys the values.
    ~History() = default;

    /// Whether it holds the history of some points.
    [[nodiscard]] explicit operator bool() const noexcept { return holder_ != nullptr; }

    /// Number of points, 0 when it is empty.
    [[nodiscard]] std::size_t num_points() const { return holder_ ? holder_->num_points() : 0; }

    /// Name of a law or a criterion whose variables have no form as bytes (mat::Archivable), so that
    /// write would throw. Empty when all of them have one. The text is in static storage.
    [[nodiscard]] std::string_view unwritable_law() const
    {
        return holder_ ? holder_->unwritable_law() : detail::NoHistory::unwritable_law();
    }

    /// Appends the bytes of the history.
    ///
    /// \param out  writer that receives them
    /// \throws fall_n::Error of kind usage when unwritable_law() is not empty, with its name
    void write(util::ByteWriter& out) const
    {
        detail::require_writable(unwritable_law());
        holder_->write(out);
    }

    /// Replaces the values with those of the bytes that write appended.
    ///
    /// The history has to come from the points that will take it, or from others of the same type,
    /// because the bytes do not say of what law they are: they carry a hash that is compared.
    ///
    /// \param in  reader at the first byte of the history
    /// \throws fall_n::Error of kind io when the bytes are of other points or end early, and of kind
    ///         usage when unwritable_law() is not empty. The values are then unspecified.
    void read(util::ByteReader& in)
    {
        detail::require_writable(unwritable_law());
        holder_->read(in);
    }

    /// The history as the type that a set of points gives, made when this one holds another. A set
    /// writes its history through it.
    ///
    /// \tparam Kept  type of the history of the set
    template <detail::KeptHistory Kept>
    [[nodiscard]] Kept& hold()
    {
        if (detail::is_holder_of<Kept>(holder_.get())) {
            return static_cast<detail::HistoryHolder<Kept>&>(*holder_).kept;
        }
        auto fresh = std::make_unique<detail::HistoryHolder<Kept>>();
        Kept& kept = fresh->kept;
        holder_ = std::move(fresh);
        return kept;
    }

    /// The history when it is of the type Kept, null otherwise.
    ///
    /// \tparam Kept  type of the history of a set
    template <detail::KeptHistory Kept>
    [[nodiscard]] const Kept* find() const noexcept
    {
        return detail::is_holder_of<Kept>(holder_.get())
                   ? &static_cast<const detail::HistoryHolder<Kept>&>(*holder_).kept
                   : nullptr;
    }

private:
    std::unique_ptr<detail::HistoryInterface> holder_{};
};

namespace detail {

/// The histories of several blocks that make one set, such as the fibers of its sections.
struct BlocksHistory {
    /// Number of points of the set, such as its sections.
    std::size_t count{0};
    /// History of each block.
    std::vector<History> blocks{};

    [[nodiscard]] explicit operator bool() const noexcept
    {
        for (const History& block : blocks) {
            if (!block) {
                return false;
            }
        }
        return true;
    }
    [[nodiscard]] std::size_t num_points() const noexcept { return count; }
    [[nodiscard]] std::string_view unwritable_law() const
    {
        for (const History& block : blocks) {
            if (const std::string_view name = block.unwritable_law(); !name.empty()) {
                return name;
            }
        }
        return {};
    }

    void write(util::ByteWriter& out) const
    {
        out.write(form());
        out.write(std::uint64_t{count});
        for (const History& block : blocks) {
            block.write(out);
        }
    }
    void read(util::ByteReader& in)
    {
        read_head(in, form(), count, "a set of several materials");
        for (History& block : blocks) {
            block.read(in);
        }
    }

private:
    [[nodiscard]] std::uint64_t form() const
    {
        return mix(mix(hash_basis, "blocks"), std::uint64_t{blocks.size()});
    }
};

} // namespace detail

} // namespace fall_n::mat
