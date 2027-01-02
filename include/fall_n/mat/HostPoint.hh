// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// How the host of a material point presents itself to the source of a host context. AnyRef is a
/// reference to an object of any type, checked when it is read, and HostPoint is the host with
/// the index of one of its points. An element shows itself through them without knowing which
/// context a law reads, so a context can be written outside the library.

#include <cstddef>
#include <string>
#include <typeinfo>

#include <fall_n/Error.hh>

namespace fall_n::mat {

/// Read-only reference to an object whose type is checked on access.
///
/// It does not own the object, which has to outlive every use. An empty reference refers to
/// nothing.
class AnyRef {
public:
    /// Empty reference.
    constexpr AnyRef() noexcept = default;

    /// Reference to value.
    ///
    /// \param value  object to refer to, not owned
    template <class T>
    [[nodiscard]] static AnyRef from(const T& value) noexcept
    {
        AnyRef ref;
        ref.data_ = &value;
        ref.type_ = &typeid(T);
        return ref;
    }

    /// The object when it is exactly a T, null otherwise.
    template <class T>
    [[nodiscard]] const T* find() const noexcept
    {
        return type_ != nullptr && *type_ == typeid(T) ? static_cast<const T*>(data_) : nullptr;
    }

    /// The object as a T.
    ///
    /// \throws fall_n::Error of kind usage when the reference is empty or holds another type
    template <class T>
    [[nodiscard]] const T& as() const
    {
        if (const T* const value = find<T>()) {
            return *value;
        }
        throw Error{ErrorKind::usage, std::string{"fall_n::mat::AnyRef::as: asked for a "} +
                                          typeid(T).name() + " and the reference holds " +
                                          (type_ != nullptr ? type_->name() : "nothing")};
    }

    /// Whether the reference refers to an object.
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    const void* data_{nullptr};
    const std::type_info* type_{nullptr};
};

/// One material point as its host shows it to the source of a host context.
///
/// \code
/// auto bands = [](const mat::HostPoint& at) {
///     const auto& cell = at.host<mesh::Cell<3>>();
///     return BandLengths{.crack = largest_side(cell), .crush = height(cell)};
/// };
/// \endcode
class HostPoint {
public:
    /// Point number index of a host.
    ///
    /// \param host   the host, not owned
    /// \param index  index of the point in the host
    constexpr HostPoint(AnyRef host, std::size_t index) noexcept : host_{host}, index_{index} {}

    /// The host as a HostType.
    ///
    /// \throws fall_n::Error of kind usage when the point has no host or one of another type
    template <class HostType>
    [[nodiscard]] const HostType& host() const
    {
        return host_.as<HostType>();
    }

    /// The host when it is a HostType, null otherwise, for a source that serves several hosts.
    template <class HostType>
    [[nodiscard]] const HostType* find_host() const noexcept
    {
        return host_.find<HostType>();
    }

    /// Index of the point in its host.
    [[nodiscard]] constexpr std::size_t index() const noexcept { return index_; }

private:
    AnyRef host_;
    std::size_t index_;
};

} // namespace fall_n::mat
