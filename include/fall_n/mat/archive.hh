// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Which internal variables can be written as bytes, for a checkpoint in a file, and how. Plain
/// numbers and structs of them need nothing. A type that holds anything else, such as a matrix,
/// lists its fields in an optional member each_variable, which serves to write and to read. A law
/// whose variables do neither works as any other in memory.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

#include <Eigen/Dense>

#include <fall_n/mat/State.hh>
#include <fall_n/mat/serialize.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::mat {

namespace detail {

/// A visitor of each_variable that takes any fields and does nothing with them.
struct AnyVisitor {
    template <class... Fields>
    void operator()(Fields&...) const noexcept
    {
    }
};

/// A type that lists its fields through each_variable(visit).
template <class T>
concept ListsVariables =
    requires(T& value, const AnyVisitor& visit) { value.each_variable(visit); };

template <class T>
struct MatrixTrait : std::false_type {};
template <Serializable Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
struct MatrixTrait<Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>>
    : std::bool_constant<Rows != Eigen::Dynamic && Cols != Eigen::Dynamic> {};
template <Serializable Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
struct MatrixTrait<Eigen::Array<Scalar, Rows, Cols, Options, MaxRows, MaxCols>>
    : std::bool_constant<Rows != Eigen::Dynamic && Cols != Eigen::Dynamic> {};

/// A matrix or array of Eigen with its size in its type.
template <class T>
concept FixedMatrix = MatrixTrait<T>::value;

template <class T>
struct ArrayTrait : std::false_type {};
template <class T, std::size_t N>
struct ArrayTrait<std::array<T, N>> : std::true_type {};

/// A std::array.
template <class T>
concept StdArray = ArrayTrait<T>::value;

/// Whether the value has a form as bytes. The fields that each_variable lists are checked where
/// they are written.
template <class T>
[[nodiscard]] consteval bool is_archivable()
{
    if constexpr (ListsVariables<T> || FixedMatrix<T> || Serializable<T>) {
        return true;
    } else if constexpr (StdArray<T>) {
        return is_archivable<typename T::value_type>();
    } else {
        return false;
    }
}

} // namespace detail

/// Internal variables, or one field of them, that can be written as bytes and read back.
///
/// - A number, an enumeration, or a struct of them that is mat::Serializable.
/// - A std::array of values that can be written, or a matrix of Eigen of fixed size.
/// - A type that lists its fields, each of one of these kinds, in a member
///
/// \code
/// template <class Visitor>
/// void each_variable(Visitor&& visit) { visit(kappa, eps_p, normals); }
/// \endcode
///
/// The list serves to write and to read, so it names every field once, in any fixed order. A type
/// that lists its fields is written by the list, whatever else it is. A derived type inherits the
/// list of its base, and lists its own fields too when it has some. mat::check_law reads back what
/// it writes, and reports a field that is missing (LawRule::archived).
///
/// \tparam T  type of the value
template <class T>
concept Archivable = detail::is_archivable<T>();

namespace detail {

/// Appends a value to the bytes.
template <Archivable T>
void write_value([[maybe_unused]] util::ByteWriter& out, [[maybe_unused]] const T& value)
{
    if constexpr (std::same_as<T, Absent>) {
        // Nothing is kept, so nothing is written.
    } else if constexpr (ListsVariables<T>) {
        T copy = value; // each_variable may be a member of a mutable object only
        const auto visit = [&out](const auto&... fields) {
            static_assert((Archivable<std::remove_cvref_t<decltype(fields)>> && ...),
                          "each_variable lists a field that has no form as bytes: see "
                          "fall_n::mat::Archivable.");
            (write_value(out, fields), ...);
        };
        copy.each_variable(visit);
    } else if constexpr (FixedMatrix<T>) {
        out.write_all(std::span<const typename T::Scalar>{value.data(),
                                                          static_cast<std::size_t>(value.size())});
    } else if constexpr (Serializable<T>) {
        out.write(value);
    } else {
        for (const auto& entry : value) {
            write_value(out, entry);
        }
    }
}

/// Takes a value from the bytes that write_value appended.
template <Archivable T>
void read_value([[maybe_unused]] util::ByteReader& in, [[maybe_unused]] T& value)
{
    if constexpr (std::same_as<T, Absent>) {
        // Nothing was written.
    } else if constexpr (ListsVariables<T>) {
        const auto visit = [&in](auto&... fields) { (read_value(in, fields), ...); };
        value.each_variable(visit);
    } else if constexpr (FixedMatrix<T>) {
        in.read_all(
            std::span<typename T::Scalar>{value.data(), static_cast<std::size_t>(value.size())});
    } else if constexpr (Serializable<T>) {
        in.read(value);
    } else {
        for (auto& entry : value) {
            read_value(in, entry);
        }
    }
}

/// 64-bit FNV-1a hash of a text, continued from h.
[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t h, std::string_view text) noexcept
{
    for (const char c : text) {
        h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
        h *= 0x00000100000001B3ull;
    }
    return h;
}

/// The same with a number.
[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t h, std::uint64_t number) noexcept
{
    for (int byte = 0; byte < 8; ++byte) {
        h ^= (number >> (8 * byte)) & 0xFFull;
        h *= 0x00000100000001B3ull;
    }
    return h;
}

/// Offset basis of the 64-bit FNV-1a hash.
inline constexpr std::uint64_t hash_basis = 0xCBF29CE484222325ull;

/// Hash of the form that a value has as bytes: the names of its types, their sizes and the order
/// of the fields. A reader compares it before it takes the bytes of another law for its own.
template <Archivable T>
[[nodiscard]] std::uint64_t mix_form(std::uint64_t h, [[maybe_unused]] const T& value)
{
    h = mix(h, util::type_name<T>());
    if constexpr (std::same_as<T, Absent>) {
        return h;
    } else if constexpr (ListsVariables<T>) {
        T copy = value;
        const auto visit = [&h](const auto&... fields) { ((h = mix_form(h, fields)), ...); };
        copy.each_variable(visit);
        return h;
    } else {
        return mix(h, std::uint64_t{sizeof(T)});
    }
}

} // namespace detail

} // namespace fall_n::mat
