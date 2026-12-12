// Tests for the LocalModelKind helpers and the byte serialization round trip of a
// trivially copyable material state, including rejection of a mismatched type tag.

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "doctest.h"

#include "src/materials/MaterialStateSerialization.hh"
#include "src/reconstruction/LocalModelKind.hh"

namespace {

struct DummyMenegottoState {
    static constexpr std::string_view serialization_tag =
        "fall_n::DummyMenegottoState/v1";

    double  eps_p{0.0};
    double  alpha{0.0};
    double  R{20.0};
    int32_t branch{0};
    bool    has_yielded{false};
};
static_assert(fall_n::materials::TriviallySerializableState<DummyMenegottoState>);
static_assert(fall_n::materials::HasSerializationTag<DummyMenegottoState>);

}  // namespace

TEST_CASE("local model kind labels and enrichment predicate") {
    using fall_n::LocalModelKind;
    using fall_n::local_model_kind_label;
    using fall_n::local_model_kind_supports_enrichment_activation;

    CHECK(local_model_kind_label(LocalModelKind::xfem_shifted_heaviside) ==
          "xfem_shifted_heaviside");
    CHECK(local_model_kind_label(LocalModelKind::continuum_smeared) ==
          "continuum_smeared");

    CHECK(local_model_kind_supports_enrichment_activation(
              LocalModelKind::xfem_shifted_heaviside));
    CHECK(!local_model_kind_supports_enrichment_activation(
              LocalModelKind::continuum_smeared));
    CHECK(!local_model_kind_supports_enrichment_activation(
              LocalModelKind::external_solver_control));
}

TEST_CASE("trivially serializable state round trip") {
    DummyMenegottoState in{
        .eps_p = 1.25e-3,
        .alpha = 0.42,
        .R = 14.7,
        .branch = 3,
        .has_yielded = true,
    };

    constexpr std::size_t total =
        fall_n::materials::serialized_size_of<DummyMenegottoState>();
    std::array<std::byte, total> buf{};

    const auto written = fall_n::materials::serialize_state_bytes(
        in, std::span<std::byte>{buf}, DummyMenegottoState::serialization_tag);
    CHECK(written == total);

    DummyMenegottoState out{};
    const bool ok = fall_n::materials::deserialize_state_bytes(
        std::span<const std::byte>{buf}, out,
        DummyMenegottoState::serialization_tag);
    CHECK(ok);

    CHECK(out.eps_p == in.eps_p);
    CHECK(out.alpha == in.alpha);
    CHECK(out.R == in.R);
    CHECK(out.branch == in.branch);
    CHECK(out.has_yielded == in.has_yielded);

    // Tag mismatch must be rejected.
    DummyMenegottoState out2{};
    const bool wrong_tag = fall_n::materials::deserialize_state_bytes(
        std::span<const std::byte>{buf}, out2, "not_my_tag/v1");
    CHECK(!wrong_tag);
}
