// The output schema: every label table, VTK legend, CSV column list, option
// prefix and schema id that the library writes, compared line by line with
// tests/data/schema.txt.
//
// A failure here means an output string changed. If the change is intended,
// update tests/data/schema.txt in the same commit; the file then records the
// declared change. On a mismatch the test writes the printed schema to
// output_schema.actual.txt in the working directory.
//
// Layout of the file: UTF-8, LF, one tab-separated line per value with the
// columns family, owner, value. Lines are sorted by family, then owner; the
// labels of one owner keep their table order, so line k of an owner is the
// code k written to integer arrays. Lines starting with '#' are comments.

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "doctest.h"

#include <fall_n/util/Label.hh>

#include "src/analysis/BorderedMixedControlNewton.hh"
#include "src/analysis/FiberHysteresisRecorder.hh"
#include "src/analysis/MixedControlArcLengthContinuation.hh"
#include "src/analysis/MultiscaleMaterialHistoryTransfer.hh"
#include "src/analysis/MultiscaleTypes.hh"
#include "src/analysis/NonlinearSolvePolicy.hh"
#include "src/analysis/Observers.hh"
#include "src/continuum/ContinuumSemantics.hh"
#include "src/fracture/CrackShearTransferLaw.hh"
#include "src/materials/MaterialBranch.hh"
#include "src/materials/RCSectionLayout.hh"
#include "src/materials/SectionConstitutiveSnapshot.hh"
#include "src/model/PrismaticDomainBuilder.hh"
#include "src/numerics/numerical_integration/BeamAxisQuadrature.hh"
#include "src/post-processing/VTK/VTKConstitutiveCurveWriter.hh"
#include "src/post-processing/VTK/VTKLabelArrays.hh"
#include "src/post-processing/VTK/VTKModelExporter.hh"
#include "src/reconstruction/LocalModelKind.hh"
#include "src/reconstruction/LocalVTKOutputProfile.hh"
#include "src/reconstruction/SubModelSolver.hh"
#include "src/xfem/ShiftedHeavisideCohesiveKinematics.hh"
#include "src/xfem/ShiftedHeavisideSolidElement.hh"
#include "src/xfem/XFEMEnrichment.hh"

namespace {

namespace util = fall_n::util;

struct Line {
    std::string family;
    std::string owner;
    std::string value;
};

// Calls visit.template operator()<E>(owner) once per label table.
template <class Visit>
void for_each_table(Visit&& visit)
{
    // analysis
    visit.template operator()<fall_n::BorderedMixedControlNewtonStatus>("fall_n::BorderedMixedControlNewtonStatus");
    visit.template operator()<fall_n::CondensedTangentStatus>("fall_n::CondensedTangentStatus");
    visit.template operator()<fall_n::CouplingFeedbackSource>("fall_n::CouplingFeedbackSource");
    visit.template operator()<fall_n::CouplingMode>("fall_n::CouplingMode");
    visit.template operator()<fall_n::CouplingRegime>("fall_n::CouplingRegime");
    visit.template operator()<fall_n::CouplingTerminationReason>("fall_n::CouplingTerminationReason");
    visit.template operator()<fall_n::FiberMaterialClass>("fall_n::FiberMaterialClass");
    visit.template operator()<fall_n::HomogenizationOperator>("fall_n::HomogenizationOperator");
    visit.template operator()<fall_n::MaterialHistoryMeasureKind>("fall_n::MaterialHistoryMeasureKind");
    visit.template operator()<fall_n::MaterialHistorySeedPolicy>("fall_n::MaterialHistorySeedPolicy");
    visit.template operator()<fall_n::MaterialHistorySiteRole>("fall_n::MaterialHistorySiteRole");
    visit.template operator()<fall_n::MaterialHistoryTransferDirection>("fall_n::MaterialHistoryTransferDirection");
    visit.template operator()<fall_n::MixedControlArcLengthStatus>("fall_n::MixedControlArcLengthStatus");
    visit.template operator()<fall_n::NodalComponent>("fall_n::NodalComponent");
    visit.template operator()<fall_n::NonlinearLineSearchKind>("fall_n::NonlinearLineSearchKind");
    visit.template operator()<fall_n::NonlinearSolveMethodKind>("fall_n::NonlinearSolveMethodKind");
    visit.template operator()<fall_n::RegularizationPolicyKind>("fall_n::RegularizationPolicyKind");
    visit.template operator()<fall_n::ResponseStatus>("fall_n::ResponseStatus");
    visit.template operator()<fall_n::TangentComputationMode>("fall_n::TangentComputationMode");
    visit.template operator()<fall_n::TangentLinearizationScheme>("fall_n::TangentLinearizationScheme");
    visit.template operator()<fall_n::TangentValidationNormKind>("fall_n::TangentValidationNormKind");
    visit.template operator()<fall_n::TangentValidationStatus>("fall_n::TangentValidationStatus");
    visit.template operator()<fall_n::TwoWayFailureRecoveryMode>("fall_n::TwoWayFailureRecoveryMode");
    visit.template operator()<fall_n::TwoWayTangentRegularizationMode>("fall_n::TwoWayTangentRegularizationMode");

    // local models
    visit.template operator()<fall_n::LocalModelKind>("fall_n::LocalModelKind");
    visit.template operator()<fall_n::LocalVTKCrackFilterMode>("fall_n::LocalVTKCrackFilterMode");
    visit.template operator()<fall_n::LocalVTKGaussFieldProfile>("fall_n::LocalVTKGaussFieldProfile");
    visit.template operator()<fall_n::LocalVTKOutputProfile>("fall_n::LocalVTKOutputProfile");
    visit.template operator()<fall_n::LocalVTKPlacementFrame>("fall_n::LocalVTKPlacementFrame");
    visit.template operator()<fall_n::SubModelFailureCause>("fall_n::SubModelFailureCause");
    visit.template operator()<fall_n::SubModelSolveStage>("fall_n::SubModelSolveStage");

    // model, sections and materials
    visit.template operator()<fall_n::LongitudinalBiasLocation>("fall_n::LongitudinalBiasLocation");
    visit.template operator()<fall_n::RCSectionMaterialRole>("fall_n::RCSectionMaterialRole");
    visit.template operator()<fall_n::RCSectionZoneKind>("fall_n::RCSectionZoneKind");
    visit.template operator()<fall_n::RebarLineInterpolation>("fall_n::RebarLineInterpolation");
    visit.template operator()<fall_n::fracture::CrackShearTransferLawKind>("fall_n::fracture::CrackShearTransferLawKind");
    visit.template operator()<::fall_n::gauss::BeamAxisQuadratureFamily>("BeamAxisQuadratureFamily");
    visit.template operator()<::FiberSectionMaterialRole>("FiberSectionMaterialRole");
    visit.template operator()<::FractureHistoryMeasure>("FractureHistoryMeasure");
    visit.template operator()<::KentParkBranch>("KentParkBranch");
    visit.template operator()<::KoBathe3DSolutionMode>("KoBathe3DSolutionMode");
    visit.template operator()<continuum::FormulationKind>("continuum::FormulationKind");
    visit.template operator()<continuum::StrainMeasureKind>("continuum::StrainMeasureKind");
    visit.template operator()<continuum::StressMeasureKind>("continuum::StressMeasureKind");

    // VTK
    visit.template operator()<fall_n::vtk::CrackState>("fall_n::vtk::CrackState");
    visit.template operator()<fall_n::vtk::MaterialFieldProjection>("fall_n::vtk::MaterialFieldProjection");
    visit.template operator()<fall_n::vtk::SectionRole>("fall_n::vtk::SectionRole");
    visit.template operator()<fall_n::vtk::StationRole>("fall_n::vtk::StationRole");
    visit.template operator()<fall_n::vtk::StructuralFamily>("fall_n::vtk::StructuralFamily");

    // xfem
    visit.template operator()<fall_n::xfem::ShiftedHeavisideCohesiveSurfaceMeasureKind>("fall_n::xfem::ShiftedHeavisideCohesiveSurfaceMeasureKind");
    visit.template operator()<fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind>("fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind");
    visit.template operator()<fall_n::xfem::ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode>("fall_n::xfem::ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode");
    visit.template operator()<fall_n::xfem::XFEMCrackPlaneSource>("fall_n::xfem::XFEMCrackPlaneSource");
}

template <util::Labelled E>
void add_labels(std::vector<Line>& out, std::string_view family, std::string_view owner)
{
    for (const auto& label : labels(E{})) {
        out.push_back({std::string(family), std::string(owner), std::string(label.text)});
    }
}

template <std::size_t n>
void add_columns(std::vector<Line>& out,
                 std::string_view owner,
                 const std::array<std::string_view, n>& columns)
{
    for (const auto column : columns) {
        out.push_back({"csv_column", std::string(owner), std::string(column)});
    }
}

std::vector<Line> schema_lines()
{
    std::vector<Line> out;

    for_each_table([&]<class E>(std::string_view owner) {
        add_labels<E>(out, "enum", owner);
    });

    add_labels<fall_n::vtk::StationRole>(out, "legend", "vtk.frame:station_role");
    add_labels<fall_n::vtk::SectionRole>(out, "legend", "vtk.frame:section_role");
    add_labels<fall_n::vtk::StructuralFamily>(out, "legend", "vtk.frame:structural_family");
    add_labels<fall_n::vtk::CrackState>(out, "legend", "vtk.local:crack_state");
    add_labels<fall_n::xfem::XFEMCrackPlaneSource>(out, "legend", "vtk.local:crack_source");

    add_columns(out, "csv.fiber", fall_n::fiber_csv_columns);
    out.push_back({"csv_column", "csv.recorder.node", "time"});
    for (std::size_t dof = 0; dof <= util::label_count<fall_n::NodalComponent>; ++dof) {
        out.push_back({"csv_column", "csv.recorder.node",
                       fall_n::node_recorder_column(0, dof)});
    }

    out.push_back({"option_prefix", "solve.newton_l2_gmres_asm",
                   fall_n::make_newton_l2_gmres_asm_profile()
                       .linear_tuning.petsc_options_prefix});

    out.push_back({"schema", "csv.curve", std::string(fall_n::vtk::curve_csv_schema_id)});
    out.push_back({"schema", "csv.fiber", std::string(fall_n::fiber_csv_schema_id)});
    out.push_back({"schema", "csv.recorder", std::string(fall_n::recorder_csv_schema_id)});
    out.push_back({"schema", "vtk.curve", std::string(fall_n::vtk::curve_schema_id)});
    out.push_back({"schema", "vtk.frame", std::string(fall_n::vtk::frame_schema_id)});
    out.push_back({"schema", "vtk.local", std::string(fall_n::vtk::local_schema_id)});
    out.push_back({"schema", "vtk.model", std::string(fall_n::vtk::model_schema_id)});

    std::stable_sort(out.begin(), out.end(), [](const Line& a, const Line& b) {
        if (a.family != b.family) {
            return a.family < b.family;
        }
        return a.owner < b.owner;
    });
    return out;
}

std::string render(const std::vector<Line>& lines)
{
    std::string text;
    for (const auto& line : lines) {
        text += line.family + '\t' + line.owner + '\t' + line.value + '\n';
    }
    return text;
}

std::filesystem::path schema_file()
{
#ifdef FALL_N_SOURCE_DIR
    return std::filesystem::path(FALL_N_SOURCE_DIR) / "tests" / "data" / "schema.txt";
#else
    return std::filesystem::path(__FILE__).parent_path() / "data" / "schema.txt";
#endif
}

// The expected lines: the file without its comment lines.
std::string expected_schema()
{
    std::ifstream in(schema_file(), std::ios::binary);
    std::string text;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line.front() == '#') {
            continue;
        }
        text += line + '\n';
    }
    return text;
}

template <util::Labelled E>
void check_round_trip(std::string_view owner)
{
    INFO("table " << std::string(owner));
    const auto table = labels(E{});
    for (std::size_t i = 0; i < table.size(); ++i) {
        const auto value = table[i].value;
        const auto text = table[i].text;
        CHECK(util::to_string(value) == text);
        CHECK(util::from_string<E>(text) == std::optional<E>{value});
        CHECK(util::code_of(value) == static_cast<int>(i));
    }
    CHECK_FALSE(util::from_string<E>("not_a_label").has_value());
    CHECK(util::label_texts<E>().size() == table.size());
}

} // namespace

TEST_CASE("every label table converts both ways without aliases")
{
    for_each_table([]<class E>(std::string_view owner) {
        check_round_trip<E>(owner);
    });

    // The single fallback for a value outside a table.
    CHECK(util::to_string(static_cast<fall_n::CouplingTerminationReason>(99)) == "unknown");
    CHECK(util::code_of(static_cast<fall_n::CouplingTerminationReason>(99)) == -1);
    // Parsers accept the labels and nothing else.
    CHECK(fall_n::parse_local_vtk_output_profile("padded") ==
          fall_n::LocalVTKOutputProfile::Publication);
    CHECK_THROWS_AS(static_cast<void>(fall_n::parse_local_vtk_output_profile("publication")),
                    std::invalid_argument);
}

TEST_CASE("the printed schema equals tests/data/schema.txt")
{
    const auto actual = render(schema_lines());
    const auto expected = expected_schema();
    REQUIRE_FALSE(expected.empty());

    if (actual != expected) {
        std::ofstream("output_schema.actual.txt", std::ios::binary) << actual;

        std::istringstream a{actual};
        std::istringstream e{expected};
        std::string la;
        std::string le;
        std::size_t line = 0;
        while (true) {
            const bool more_a = static_cast<bool>(std::getline(a, la));
            const bool more_e = static_cast<bool>(std::getline(e, le));
            ++line;
            if (!more_a && !more_e) {
                break;
            }
            if (!more_a || !more_e || la != le) {
                INFO("first difference at data line " << line);
                INFO("printed:  " << (more_a ? la : std::string{"<end>"}));
                INFO("expected: " << (more_e ? le : std::string{"<end>"}));
                CHECK(la == le);
                break;
            }
        }
    }
    CHECK(actual == expected);
}
