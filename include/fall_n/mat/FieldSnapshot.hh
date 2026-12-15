#pragma once

/// \file
/// FieldSnapshot, the internal fields of a material point (plastic strain, damage, smeared
/// cracks, fracturing history, update report, uniaxial concrete history) returned by value
/// through the type-erased Material interface [Cleeland1997_ExternalPolymorphism] for export;
/// GaussFieldRecord, the self-contained record of one integration point; the concept
/// FieldSource and the helpers set_plastic_strain, set_cracks and set_fracture_history with
/// which constitutive states fill a snapshot [Ko-Bathe2026_NewConcreteMaterialModel].

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>

#include <fall_n/mat/Branch.hh>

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
    /// (GaussFieldRecord keeps one).
    std::optional<std::span<const double>> plastic_strain{};

    /// Equivalent plastic strain ε̄ᵖ, as the law that writes it defines it [-].
    std::optional<double> eps_bar_p{};

    /// Scalar damage indicator d as the law that writes it defines it, 0 for intact material
    /// [-]: a damage variable, the largest directional damage of a crack-band law, or another
    /// measure that the law documents.
    std::optional<double> damage{};

    /// Number of smeared cracks at the point, 0 to 3.
    std::optional<int> num_cracks{};

    /// Unit normal of crack 1 as (x, y, z) in the frame of the strain components; z = 0 for a
    /// plane state.
    std::optional<std::array<double, 3>> crack_normal_1{};
    /// Unit normal of crack 2 as (x, y, z); z = 0 for a plane state.
    std::optional<std::array<double, 3>> crack_normal_2{};
    /// Unit normal of crack 3 as (x, y, z); present only for a three-dimensional law.
    std::optional<std::array<double, 3>> crack_normal_3{};

    /// Opening strain of crack 1, normal to its faces [-].
    std::optional<double> crack_strain_1{};
    /// Opening strain of crack 2, normal to its faces [-].
    std::optional<double> crack_strain_2{};
    /// Opening strain of crack 3, normal to its faces [-].
    std::optional<double> crack_strain_3{};

    /// Largest opening strain that crack 1 has reached [-]. Exported for inspection only; the
    /// current opening crack_strain_1 is the value used for coloring and for the work-conjugate
    /// reading of the crack.
    std::optional<double> crack_strain_max_1{};
    /// Largest opening strain that crack 2 has reached [-].
    std::optional<double> crack_strain_max_2{};
    /// Largest opening strain that crack 3 has reached [-].
    std::optional<double> crack_strain_max_3{};

    /// Closure flag of crack 1: 1.0 closed, 0.0 open.
    std::optional<double> crack_closed_1{};
    /// Closure flag of crack 2: 1.0 closed, 0.0 open.
    std::optional<double> crack_closed_2{};
    /// Closure flag of crack 3: 1.0 closed, 0.0 open.
    std::optional<double> crack_closed_3{};

    /// First fracturing history invariant [F/L²]; fracture_history_measure says which one.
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
    std::optional<PeakMeasure> fracture_history_measure{};

    /// Path taken by the last stress update of the Ko–Bathe 3D law
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    std::optional<KoBathe3DSolutionMode> solution_mode{};
    /// Octahedral normal stress σ_o of the uncracked secant stress with which the last Ko–Bathe
    /// 3D update chose its path, before the crack and plastic corrections [F/L²].
    std::optional<double> trial_sigma_o{};
    /// Octahedral shear stress τ_o of that same stress [F/L²].
    std::optional<double> trial_tau_o{};
    /// Norm of the change of the plastic strain vector made by the last no-flow update
    /// (tension or unloading path) of the Ko–Bathe 3D law [-]; zero after a flow update.
    std::optional<double> no_flow_coupling_update_norm{};
    /// Relative residual ‖D εᵉ − σ‖ / ‖σ‖ of the elastic strain εᵉ that the last no-flow
    /// update recovered from the stress σ with the no-flow tangent D [-].
    std::optional<double> no_flow_recovery_residual{};
    /// Iterations of the last no-flow update over the crack state (one per evaluation of the
    /// crack state).
    std::optional<int> no_flow_stabilization_iterations{};
    /// Iterations of the last no-flow update in which the crack state (number of cracks or an
    /// open or closed flag) changed.
    std::optional<int> no_flow_crack_state_switches{};
    /// True when the crack state of the last no-flow update stopped changing within the
    /// iteration limit and the result was finite.
    std::optional<bool> no_flow_stabilized{};

    /// Branch of the Kent–Park uniaxial concrete law after the last commit
    /// [KentPark1971_FlexuralMembersConfinedConcrete].
    std::optional<KentParkBranch> kent_park_branch{};
    /// Most compressive strain reached, ε_min ≤ 0 [-].
    std::optional<double> history_min_strain{};
    /// Envelope stress at ε_min [F/L²].
    std::optional<double> history_min_stress{};
    /// Closure strain ε_min − σ(ε_min)/E_c: where the unloading line from ε_min with the
    /// initial modulus E_c reaches zero stress [-].
    std::optional<double> history_closure_strain{};
    /// Largest tensile strain reached [-].
    std::optional<double> history_max_tensile_strain{};
    /// Tension envelope stress at the largest tensile strain reached [F/L²].
    std::optional<double> history_max_tensile_stress{};
    /// Strain at the last commit [-].
    std::optional<double> history_committed_strain{};
    /// Stress at the last commit [F/L²].
    std::optional<double> history_committed_stress{};
    /// True once the tensile strain has reached the cracking strain of the law.
    std::optional<bool> history_cracked{};

    /// True if plastic_strain is present.
    [[nodiscard]] bool has_plastic_strain()            const noexcept { return plastic_strain.has_value(); }
    /// True if eps_bar_p is present.
    [[nodiscard]] bool has_equivalent_plastic_strain()  const noexcept { return eps_bar_p.has_value(); }
    /// True if damage is present.
    [[nodiscard]] bool has_damage()                     const noexcept { return damage.has_value(); }
    /// True if the smeared-crack fields are present (num_cracks is set, possibly to zero).
    [[nodiscard]] bool has_cracks()                     const noexcept { return num_cracks.has_value(); }
    /// True if the fracturing history invariants are present.
    [[nodiscard]] bool has_fracture_history()            const noexcept { return peak_normal.has_value(); }
    /// True if the report of a Ko–Bathe 3D no-flow update is present.
    [[nodiscard]] bool has_report()         const noexcept {
        return no_flow_stabilization_iterations.has_value()
            || no_flow_stabilized.has_value();
    }
    /// True if any field of the uniaxial concrete history is present.
    [[nodiscard]] bool has_uniaxial()    const noexcept {
        return kent_park_branch.has_value()
            || history_closure_strain.has_value()
            || history_max_tensile_strain.has_value();
    }
};


/// Field data of one integration point for export, self-contained.
///
/// Elements fill it in collect_gauss_fields through the type-erased element interface. The
/// span plastic_strain of the snapshot views pstrain_storage, so the record does not depend on
/// the constitutive state. A copy views its own storage and a move hands the storage over, so
/// the record is valid after its source is destroyed. A view of other storage is copied as it is.
struct GaussFieldRecord {
    /// Stress at the point in Voigt notation as the element reports it [F/L²]; a truss writes
    /// six components with the axial stress first.
    std::vector<double>     stress;
    /// Strain at the point in Voigt notation with engineering shear [-]; a truss writes six
    /// components with the axial strain first.
    std::vector<double>     strain;
    /// Owned copy of the plastic strain components, viewed by snapshot.plastic_strain [-].
    std::vector<double>     pstrain_storage;
    /// Internal fields of the material point.
    FieldSnapshot   snapshot;

    /// Empty record.
    GaussFieldRecord() = default;
    /// Destructor.
    ~GaussFieldRecord() = default;

    /// Copies the data. A plastic strain view of the storage of other becomes a view of the
    /// storage of the copy.
    GaussFieldRecord(const GaussFieldRecord& other)
        : stress(other.stress),
          strain(other.strain),
          pstrain_storage(other.pstrain_storage),
          snapshot(other.snapshot)
    {
        auto& view = snapshot.plastic_strain;
        if (view && view->data() == other.pstrain_storage.data()) {
            view = std::span<const double>{pstrain_storage.data(), view->size()};
        }
    }
    /// Copies the data as the copy constructor does.
    GaussFieldRecord& operator=(const GaussFieldRecord& other) {
        if (this != &other) {
            *this = GaussFieldRecord{other};
        }
        return *this;
    }

    /// Takes the storage of the source, which the view keeps pointing at.
    GaussFieldRecord(GaussFieldRecord&&) noexcept = default;
    /// Takes the storage of the source, which the view keeps pointing at.
    GaussFieldRecord& operator=(GaussFieldRecord&&) noexcept = default;
};


/// A constitutive state that exports internal fields.
///
/// Such a state declares fields(state, snapshot) next to its definition and writes the members
/// it owns; the function field_snapshot of Material.hh finds it by argument-dependent lookup.
/// Each such state asserts FieldSource<State> in its own header, so a renamed member is a
/// compile error instead of a field that silently disappears from the export.
///
/// \tparam State  constitutive state type.
template <class State>
concept FieldSource = requires(const State& s, FieldSnapshot& out) { fields(s, out); };



/// Stores in out a view of the plastic strain eps_p in Voigt notation.
///
/// \tparam Vector  contiguous vector with data() and size(), for example an Eigen vector.
/// \param out    snapshot to fill.
/// \param eps_p  plastic strain components with engineering shear [-].
/// \post out.plastic_strain views eps_p and is valid while eps_p exists unchanged (not
///       checked).
template <class Vector>
void set_plastic_strain(FieldSnapshot& out, const Vector& eps_p)
{
    out.plastic_strain = std::span<const double>(eps_p.data(), eps_p.size());
}

/// Copies the smeared cracks of a state into out, up to three cracks.
///
/// Normals of a plane law (two components) are written as (x, y, 0) for the glyph export. The
/// third crack is written only when the state holds three normals.
///
/// \tparam State  state with num_cracks (int) and the arrays crack_normals (Eigen vectors of
///                two or three components), crack_strain, crack_strain_max and crack_closed.
/// \param out  snapshot to fill.
/// \param s    constitutive state.
/// \pre s.num_cracks does not exceed the length of the crack arrays (not checked).
template <class State>
void set_cracks(FieldSnapshot& out, const State& s)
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
        out.crack_normal_1 = normal(0);
        out.crack_strain_1 = s.crack_strain[0];
        out.crack_strain_max_1 = s.crack_strain_max[0];
        out.crack_closed_1 = s.crack_closed[0] ? 1.0 : 0.0;
    }
    if (s.num_cracks >= 2) {
        out.crack_normal_2 = normal(1);
        out.crack_strain_2 = s.crack_strain[1];
        out.crack_strain_max_2 = s.crack_strain_max[1];
        out.crack_closed_2 = s.crack_closed[1] ? 1.0 : 0.0;
    }
    if constexpr (std::tuple_size_v<std::remove_cvref_t<decltype(s.crack_normals)>> >= 3) {
        if (s.num_cracks >= 3) {
            out.crack_normal_3 = normal(2);
            out.crack_strain_3 = s.crack_strain[2];
            out.crack_strain_max_3 = s.crack_strain_max[2];
            out.crack_closed_3 = s.crack_closed[2] ? 1.0 : 0.0;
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
inline void set_fracture_history(FieldSnapshot& out, double normal, double shear,
                                 PeakMeasure measure)
{
    out.peak_normal = normal;
    out.peak_shear = shear;
    out.fracture_history_measure = measure;
}



}  // namespace fall_n::mat
