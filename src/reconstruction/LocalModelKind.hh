#ifndef FALL_N_SRC_RECONSTRUCTION_LOCAL_MODEL_KIND_HH
#define FALL_N_SRC_RECONSTRUCTION_LOCAL_MODEL_KIND_HH

// Runtime LocalModelKind enum.
//
// Lightweight tag consumable in the multiscale hot path (e.g.
// `MultiscaleAnalysis::step()`) to dispatch behaviour for guarded
// activation of XFEM enrichment, external solver control, or plain
// continuum smearing without runtime type queries on the evolver.
//
// This is an additive primitive: it does NOT yet replace the existing
// concept-based `LocalModelAdapter` template machinery used at the
// type-erasure boundary. It complements it by offering an
// O(1) enum-tag the orchestrator can consult before deciding which
// upscaling/downscaling path to invoke.
//
// The taxonomy mirrors the catalog disposition language already used in
// `ReducedRCLocalModelPromotionCatalog.hh`:
//   - `continuum_smeared`            — TL/UL solid kernel, no enrichment.
//   - `xfem_shifted_heaviside`       — XFEM with shifted-Heaviside basis +
//                                      bounded dowel-x bridging law.
//   - `external_solver_control`      — opaque external driver
//                                      (e.g. OpenSees) used as oracle.
//   - `unspecified`                  — sentinel used during construction.

#include <array>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

enum class LocalModelKind {
    unspecified = 0,
    continuum_smeared,
    xfem_shifted_heaviside,
    external_solver_control,
};

[[nodiscard]] constexpr std::array<util::Label<LocalModelKind>, 4> labels(LocalModelKind) noexcept
{
    using enum LocalModelKind;
    return {{{unspecified, "unspecified"},
             {continuum_smeared, "continuum_smeared"},
             {xfem_shifted_heaviside, "xfem_shifted_heaviside"},
             {external_solver_control, "external_solver_control"}}};
}
static_assert(util::is_complete(labels(LocalModelKind{})));

[[nodiscard]] constexpr std::string_view
local_model_kind_label(LocalModelKind k) noexcept
{
    return util::to_string(k);
}

/// True iff the kind admits enriched-DOF activation under guarded policy
/// (the `enriched_fe2_guarded_smoke` path).
[[nodiscard]] constexpr bool
local_model_kind_supports_enrichment_activation(LocalModelKind k) noexcept
{
    return k == LocalModelKind::xfem_shifted_heaviside;
}

}  // namespace fall_n::fe2

#endif  // FALL_N_SRC_RECONSTRUCTION_LOCAL_MODEL_KIND_HH
