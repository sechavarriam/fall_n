// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Values as bytes in memory: util::ByteWriter appends them to a buffer and util::ByteReader takes
/// them back in the same order. The bytes are those of the machine that wrote them, with its byte
/// order and its layout, so they serve to resume a program and not to exchange data.

#include <concepts>
#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

#include <fall_n/Error.hh>

namespace fall_n::util {

/// A value whose bytes can be copied: trivially copyable and not a pointer. The members of a struct
/// are not looked at, so one that holds a pointer passes and its address means nothing to a reader.
///
/// \tparam T  value type
template <class T>
concept ByteCopyable =
    std::is_trivially_copyable_v<T> && std::copy_constructible<T> && !std::is_pointer_v<T>;

namespace detail {

/// Whether every byte of a T belongs to its value. A struct with a double says no, padded or not.
template <class T>
inline constexpr bool has_no_padding = std::has_unique_object_representations_v<T> ||
                                       std::same_as<T, float> || std::same_as<T, double>;

/// Sets to zero the bytes of a value that belong to none of its members, where the compiler can.
template <class T>
void clear_padding([[maybe_unused]] T& value) noexcept
{
#if __has_builtin(__builtin_clear_padding)
    __builtin_clear_padding(&value);
#endif
}

} // namespace detail

/// Appends the bytes of values to a buffer that it owns.
///
/// The bytes between the members of a struct are written as zeros, so that equal members give equal
/// bytes. GCC can clear them. A compiler that cannot, such as Clang 21, writes what they hold, and
/// two writes of one struct may then differ there. A reader gets the same values either way.
class ByteWriter {
public:
    /// Appends the bytes of a value.
    ///
    /// \param value  the value
    template <ByteCopyable T>
    void write(const T& value)
    {
        write_all(std::span<const T>{&value, 1});
    }

    /// Appends the bytes of values that are contiguous in memory.
    ///
    /// \param values  the values
    template <ByteCopyable T>
    void write_all(std::span<const T> values)
    {
        if constexpr (detail::has_no_padding<T>) {
            append(std::as_bytes(values));
        } else {
            for (const T& value : values) {
                T copy = value;
                detail::clear_padding(copy);
                append(std::as_bytes(std::span<const T>{&copy, 1}));
            }
        }
    }

    /// The bytes written so far. The view is valid until the next write or clear.
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }

    /// Forgets the bytes and keeps the memory of the buffer.
    void clear() noexcept { bytes_.clear(); }

private:
    void append(std::span<const std::byte> source)
    {
        bytes_.insert(bytes_.end(), source.begin(), source.end());
    }

    std::vector<std::byte> bytes_{};
};

/// Takes values from bytes that a ByteWriter wrote, in the order in which it wrote them.
class ByteReader {
public:
    /// Reads from the start of the bytes.
    ///
    /// \param bytes  bytes to read, not owned
    explicit ByteReader(std::span<const std::byte> bytes) noexcept : bytes_{bytes} {}

    /// Takes the next value.
    ///
    /// \param value  receives the value
    /// \throws fall_n::Error of kind io when the bytes end before it; value does not change
    template <ByteCopyable T>
    void read(T& value)
    {
        read_all(std::span<T>{&value, 1});
    }

    /// Takes the next values, contiguous in memory, in one copy.
    ///
    /// \param values  receives the values
    /// \throws fall_n::Error of kind io when the bytes end before the last one; none changes
    template <ByteCopyable T>
    void read_all(std::span<T> values)
    {
        const std::size_t count = values.size_bytes();
        if (count > bytes_.size()) {
            throw Error{ErrorKind::io, "fall_n::util::ByteReader: the bytes end before the value"};
        }
        if (count > 0) {
            std::memcpy(static_cast<void*>(values.data()), bytes_.data(), count);
            bytes_ = bytes_.subspan(count);
        }
    }

    /// Number of bytes that are left.
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size(); }

private:
    std::span<const std::byte> bytes_;
};

} // namespace fall_n::util
