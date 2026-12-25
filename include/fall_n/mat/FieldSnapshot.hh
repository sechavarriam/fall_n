// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// FieldSnapshot, the internal fields of a material point (plastic strain, damage, smeared
/// cracks, fracturing history, update report, uniaxial concrete history) returned by value
/// through the type-erased Material interface [Cleeland1997_ExternalPolymorphism] for export;
/// elem::PointRecord, the self-contained record of one integration point; the concept
/// FieldSource and the helpers set_plastic_strain, set_cracks and set_fracture_history with
/// which constitutive states fill a snapshot [Ko-Bathe2026_NewConcreteMaterialModel].

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>

#include <fall_n/mat/branches.hh>

namespace fall_n::mat {

/// Internal fields of one material point, each present only when the constitutive state has it.
///
/// Every member is optional and empty by default, so a law fills the fields it owns and leaves
/// the rest empty; an elastic law leaves all of them empty. A field that a further law needs is
/// added as one more optional member, which leaves the existing laws unchanged.
struct FieldSnapshot {

    /// Plastic strain ε^p in Voigt notation with engineering shear [-].
    ///
    /// A view into the storage of the constitutive state that wrote it, valid while that state
    /// exists and is not modified. A copy that must outlive the state needs its own storage
    /// (elem::PointRecord keeps one).
    std::optional<std::span<const double>> plastic_strain{};

    /// Equivalent plastic strain ε̄ᵖ, as the law that writes it defines it [-].
    std::optional<double> eps_bar_p{};

    /// Scalar damage indicator d as the law that writes it defines it, 0 for intact material
    /// [-]: a damage variable, the largest directional damage of a crack-band law, or another
    /// measure that the law documents.
    std::optional<double> damage{};

    /// Number of smeared cracks at the point, 0 to 3.
    std::optional<int> num_cracks{};

    /// Fields of one smeared crack; a field is empty when the law does not write it.
    struct CrackFields {
        /// Unit normal as (x, y, z) in the frame of the strain components; z = 0 for a plane
        /// state.
        std::optional<std::array<double, 3>> normal{};
        std::optional<double> strain{}; ///< opening strain, normal to the faces [-]
        /// Largest opening strain reached [-]. Exported for inspection only; the current
        /// opening strain is the value used for coloring and for the work-conjugate reading of
        /// the crack.
        std::optional<double> max_strain{};
        std::optional<double> closed{}; ///< closure flag: 1.0 closed, 0.0 open
    };
    /// Cracks 1 to 3; the third is present only for a three-dimensional law.
    std::array<CrackFields, 3> cracks{};

    /// First fracturing history invariant [F/L²]; peak_measure says which one.
    ///
    /// For PeakMeasure::octahedral_peak it is the most compressive octahedral normal stress
    /// reached, min σ_o ≤ 0, with σ_o = (σ₁ + σ₂ + σ₃)/3. For PeakMeasure::principal_peak it
    /// is the largest tensile principal stress reached, max(σ₁, 0) with σ₁ the largest
    /// principal stress.
    std::optional<double> peak_normal{};
    /// Second fracturing history invariant [F/L²]: the largest octahedral shear stress τ_o
    /// reached (octahedral_peak) or the largest Tresca radius (σ₁ − σ₃)/2 reached
    /// (principal_peak), with σ₃ the smallest principal stress.
    std::optional<double> peak_shear{};
    /// Which pair of invariants peak_normal and peak_shear hold.
    std::optional<PeakMeasure> peak_measure{};

    /// Path taken by the last stress update of the Ko–Bathe 3D law
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    std::optional<KoBatheMode> solution_mode{};
    /// σ_o − σ_id of the trial stress of the last Ko–Bathe 3D update, before its plastic return;
    /// its sign gives the solution mode [F/L²].
    std::optional<double> trial_sigma_o{};
    /// Octahedral shear stress τ_o of that same stress [F/L²].
    std::optional<double> trial_tau_o{};
    /// Branch of the Kent–Park uniaxial concrete law after the last commit
    /// [KentPark1971_FlexuralMembersConfinedConcrete].
    std::optional<KentParkBranch> kent_park_branch{};
    /// History of a uniaxial concrete law; a field is empty when the law does not write it.
    struct UniaxialHistory {
        std::optional<double> min_strain{}; ///< most compressive strain reached, ε_min ≤ 0 [-]
        std::optional<double> min_stress{}; ///< envelope stress at ε_min [F/L²]
        /// Closure strain ε_min − σ(ε_min)/E_c: where the unloading line from ε_min with the
        /// initial modulus E_c reaches zero stress [-].
        std::optional<double> closure_strain{};
        std::optional<double> max_tensile_strain{}; ///< largest tensile strain reached [-]
        /// Tension envelope stress at the largest tensile strain reached [F/L²].
        std::optional<double> max_tensile_stress{};
        std::optional<double> committed_strain{}; ///< strain at the last commit [-]
        std::optional<double> committed_stress{}; ///< stress at the last commit [F/L²]
        /// True once the tensile strain has reached the cracking strain of the law.
        std::optional<bool> cracked{};
    };
    /// History of the Kent–Park uniaxial concrete law.
    UniaxialHistory uniaxial{};

    /// True if plastic_strain is present.
    [[nodiscard]] bool has_plastic_strain() const noexcept { return plastic_strain.has_value(); }
    /// True if eps_bar_p is present.
    [[nodiscard]] bool has_eps_bar_p() const noexcept { return eps_bar_p.has_value(); }
    /// True if damage is present.
    [[nodiscard]] bool has_damage() const noexcept { return damage.has_value(); }
    /// True if the smeared-crack fields are present (num_cracks is set, possibly to zero).
    [[nodiscard]] bool has_cracks() const noexcept { return num_cracks.has_value(); }
    /// True if the fracturing history invariants are present.
    [[nodiscard]] bool has_fracture_history() const noexcept { return peak_normal.has_value(); }
    /// True if any field of the uniaxial concrete history is present.
    [[nodiscard]] bool has_uniaxial() const noexcept
    {
        return kent_park_branch.has_value() || uniaxial.closure_strain.has_value() ||
               uniaxial.max_tensile_strain.has_value();
    }
};

/// A constitutive state that exports internal fields.
///
/// Such a state declares fields(state, snapshot) next to its definition and writes the members
/// it owns; the function field_snapshot of Material.hh finds it by argument-dependent lookup.
/// Each such state asserts FieldSource in its own header, so a renamed member is a
/// compile error instead of a field that silently disappears from the export.
///
/// \tparam Variables  internal variables of a law.
template <class Variables>
concept FieldSource = requires(const Variables& s, FieldSnapshot& out) { fields(s, out); };

/// Stores in out a view of the plastic strain eps_p in Voigt notation.
///
/// \tparam Components  contiguous vector with data() and size(), for example an Eigen vector.
/// \param out    snapshot to fill.
/// \param eps_p  plastic strain components with engineering shear [-].
/// \post out.plastic_strain views eps_p and is valid while eps_p exists unchanged (not
///       checked).
template <class Components>
void set_plastic_strain(FieldSnapshot& out, const Components& eps_p)
{
    out.plastic_strain = std::span<const double>(eps_p.data(), eps_p.size());
}

/// Copies the smeared cracks of a state into out, up to three cracks.
///
/// Normals of a plane law (two components) are written as (x, y, 0) for the glyph export. The
/// third crack is written only when the state holds three normals.
///
/// \tparam Variables  internal variables with num_cracks (int) and the arrays crack_normals (Eigen vectors of
///                two or three components), crack_strain, crack_strain_max and crack_closed.
/// \param out  snapshot to fill.
/// \param s    constitutive state.
/// \pre s.num_cracks does not exceed the length of the crack arrays (not checked).
template <class Variables>
void set_cracks(FieldSnapshot& out, const Variables& s)
{
    out.num_cracks = s.num_cracks;
    using Normal = std::remove_cvref_t<decltype(s.crack_normals[0])>;
    auto normal = [&](std::size_t i) -> std::array<double, 3> {
        if constexpr (Normal::SizeAtCompileTime >= 3) {
            return {s.crack_normals[i][0], s.crack_normals[i][1], s.crack_normals[i][2]};
        } else {
            return {s.crack_normals[i][0], s.crack_normals[i][1], 0.0};
        }
    };
    if (s.num_cracks >= 1) {
        out.cracks[0].normal = normal(0);
        out.cracks[0].strain = s.crack_strain[0];
        out.cracks[0].max_strain = s.crack_strain_max[0];
        out.cracks[0].closed = s.crack_closed[0] ? 1.0 : 0.0;
    }
    if (s.num_cracks >= 2) {
        out.cracks[1].normal = normal(1);
        out.cracks[1].strain = s.crack_strain[1];
        out.cracks[1].max_strain = s.crack_strain_max[1];
        out.cracks[1].closed = s.crack_closed[1] ? 1.0 : 0.0;
    }
    if constexpr (std::tuple_size_v<std::remove_cvref_t<decltype(s.crack_normals)>> >= 3) {
        if (s.num_cracks >= 3) {
            out.cracks[2].normal = normal(2);
            out.cracks[2].strain = s.crack_strain[2];
            out.cracks[2].max_strain = s.crack_strain_max[2];
            out.cracks[2].closed = s.crack_closed[2] ? 1.0 : 0.0;
        }
    }
}

/// Stores the two fracturing history invariants of a state and the measure they refer to.
///
/// Each law names its peaks by what they measure and passes them here with the PeakMeasure
/// that identifies the pair.
///
/// \param out      snapshot to fill.
/// \param normal   first invariant, stored as peak_normal [F/L²].
/// \param shear    second invariant, stored as peak_shear [F/L²].
/// \param measure  pair of invariants that normal and shear are.
inline void
set_fracture_history(FieldSnapshot& out, double normal, double shear, PeakMeasure measure)
{
    out.peak_normal = normal;
    out.peak_shear = shear;
    out.peak_measure = measure;
}

} // namespace fall_n::mat
