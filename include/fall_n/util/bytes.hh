// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Values as bytes in memory: util::ByteWriter appends them to a buffer and util::ByteReader takes
/// them back in the same order. The bytes are those of the machine that wrote them, with its byte
/// order and its layout, so they serve to resume a program and not to exchange data.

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
concept ByteCopyable = std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>;

/// Appends the bytes of values to a buffer that it owns.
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

    /// Appends the bytes of values that are contiguous in memory, in one copy.
    ///
    /// \param values  the values
    template <ByteCopyable T>
    void write_all(std::span<const T> values)
    {
        const auto source = std::as_bytes(values);
        bytes_.insert(bytes_.end(), source.begin(), source.end());
    }

    /// The bytes written so far. The view is valid until the next write or clear.
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }

    /// Forgets the bytes and keeps the memory of the buffer.
    void clear() noexcept { bytes_.clear(); }

private:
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
