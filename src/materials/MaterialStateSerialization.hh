#ifndef FALL_N_SRC_MATERIALS_MATERIAL_STATE_SERIALIZATION_HH
#define FALL_N_SRC_MATERIALS_MATERIAL_STATE_SERIALIZATION_HH

/// \file
/// Byte serialization of trivially copyable internal-variable states for checkpoints.
/// mat::serialize writes a detail::BlobHeader (magic word, format version, payload size, hash of
/// a type tag) followed by the bytes of the state, and mat::deserialize checks that header
/// before copying them back. It complements mat::StateRef (Material.hh), which injects a live
/// state by reference, and leaves the state types untouched.

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

namespace fall_n::mat {

/// A state whose object representation can be copied as bytes.
///
/// Trivially copyable, standard layout and not a pointer. The bytes are meaningful only to a
/// reader with the same type definition, ABI and byte order. Pointer members are not excluded
/// and would be copied as addresses.
///
/// \tparam T  internal-variable type
template <typename T>
concept Serializable =
    std::is_trivially_copyable_v<T> &&
    std::is_standard_layout_v<T> &&
    !std::is_pointer_v<T>;

/// A state that names itself through a static T::serialization_tag convertible to
/// std::string_view.
///
/// serialize and deserialize take the tag as an argument. This concept lets a caller find it.
///
/// \tparam T  internal-variable type
template <typename T>
concept HasSerializationTag = requires {
    { T::serialization_tag } -> std::convertible_to<std::string_view>;
};

}  // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Header written before every serialized state, in native byte order.
struct BlobHeader {
    /// Magic word 0x464E5330, the ASCII text "FNS0" read as a big-endian word.
    static constexpr std::uint32_t magic_value   = 0x464E5330u;
    /// Layout version of header and payload.
    static constexpr std::uint32_t format_version = 1u;

    /// Magic word of the blob, magic_value.
    std::uint32_t magic{magic_value};
    /// Format version of the blob, format_version.
    std::uint32_t version{format_version};
    /// Size of the payload in bytes, sizeof(T).
    std::uint32_t payload_bytes{0};
    /// 32-bit FNV-1a hash of the tag given to serialize. An empty tag hashes to 0x811C9DC5.
    std::uint32_t type_hash{0};
};

/// 32-bit FNV-1a hash of s.
///
/// h₀ = 0x811C9DC5, then for every byte c of s, h ← (h XOR c) · 0x01000193 modulo 2³².
///
/// \param s  text to hash
/// \return  the hash
[[nodiscard]] constexpr std::uint32_t
fnv1a(std::string_view s) noexcept
{
    std::uint32_t h = 0x811C9DC5u;
    for (char c : s) {
        h ^= static_cast<std::uint32_t>(static_cast<unsigned char>(c));
        h *= 0x01000193u;
    }
    return h;
}

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Bytes serialize<T> writes, sizeof(detail::BlobHeader) + sizeof(T).
///
/// \tparam T  internal-variable type modeling Serializable
template <Serializable T>
[[nodiscard]] constexpr std::size_t serialized_size() noexcept
{
    return sizeof(detail::BlobHeader) + sizeof(T);
}

/// Writes a header and the bytes of state into dst.
///
/// \tparam T  internal-variable type modeling Serializable
/// \param state  state to write
/// \param dst  destination buffer, not owned
/// \param tag  type tag hashed into the header. deserialize must receive the same tag
/// \return  the bytes written, serialized_size<T>(), or 0 when dst is too small. Nothing is
///          written in that case
template <Serializable T>
std::size_t serialize(const T& state,
                                  std::span<std::byte> dst,
                                  std::string_view tag = {}) noexcept
{
    constexpr std::size_t total = sizeof(detail::BlobHeader) + sizeof(T);
    if (dst.size() < total) return 0;

    detail::BlobHeader hdr{};
    hdr.payload_bytes = static_cast<std::uint32_t>(sizeof(T));
    hdr.type_hash     = detail::fnv1a(tag);

    std::memcpy(dst.data(), &hdr, sizeof(hdr));
    std::memcpy(dst.data() + sizeof(hdr), &state, sizeof(T));
    return total;
}

/// Reads a state that serialize wrote.
///
/// \tparam T  internal-variable type modeling Serializable
/// \param src  source buffer, not owned
/// \param out  receives the state on success. Untouched on failure
/// \param tag  type tag the writer used
/// \return  true when src is long enough and magic word, version, payload size sizeof(T) and tag
///          hash all match. false otherwise
template <Serializable T>
bool deserialize(std::span<const std::byte> src,
                             T& out,
                             std::string_view tag = {}) noexcept
{
    constexpr std::size_t total = sizeof(detail::BlobHeader) + sizeof(T);
    if (src.size() < total) return false;

    detail::BlobHeader hdr{};
    std::memcpy(&hdr, src.data(), sizeof(hdr));
    if (hdr.magic != detail::BlobHeader::magic_value)   return false;
    if (hdr.version != detail::BlobHeader::format_version) return false;
    if (hdr.payload_bytes != sizeof(T))                  return false;
    if (hdr.type_hash != detail::fnv1a(tag))             return false;

    std::memcpy(&out, src.data() + sizeof(hdr), sizeof(T));
    return true;
}

}  // namespace fall_n::mat

#endif  // FALL_N_SRC_MATERIALS_MATERIAL_STATE_SERIALIZATION_HH
