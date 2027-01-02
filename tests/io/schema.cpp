// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The output schema: every label table, VTK legend, CSV column list, option
// prefix and schema id that the library writes, compared line by line with
// tests/data/schema.txt.
//
// A failure here means an output string changed. If the change is intended,
// update tests/data/schema.txt in the same commit; the file then records the
// declared change. On a mismatch the test writes the printed schema to
// test_output/io.schema/output_schema.actual.txt under the working directory.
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
#include <string>
#include <string_view>
#include <vector>

#include "check.hh"
#include "doctest.h"
#include "paths.hh"

#include <fall_n/util/Label.hh>

#include <fall_n/solve/bordered/detail/dense.hh>
#include <fall_n/io/FiberRecorder.hh>
#include <fall_n/solve/adapt_steps.hh>
#include <fall_n/fe2/history/Sample.hh>
#include <fall_n/fe2/AnalysisOptions.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/mat/ShearRetention.hh>
#include <fall_n/mat/branches.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/rc/reinforced_box.hh>
#include <fall_n/gauss/Family.hh>
#include <fall_n/io/vtk/CurveWriter.hh>
#include <fall_n/io/vtk/legend.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/fe2/LocalKind.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/LocalVariant.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/io/vtk/output_options.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/xfem/surface.hh>
#include <fall_n/xfem/Continuum.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>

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
    visit.template operator()<fall_n::solve::bordered::NewtonStatus>(
        "solve::bordered::NewtonStatus");
    visit.template operator()<fall_n::fe2::CondensationStatus>("fe2::CondensationStatus");
    visit.template operator()<fall_n::fe2::Feedback>("fe2::Feedback");
    visit.template operator()<fall_n::fe2::Coupling>("fe2::Coupling");
    visit.template operator()<fall_n::fe2::Regime>("fe2::Regime");
    visit.template operator()<fall_n::fe2::StopReason>("fe2::StopReason");
    visit.template operator()<fall_n::io::FiberMaterialClass>("io::FiberMaterialClass");
    visit.template operator()<fall_n::fe2::Homogenization>("fe2::Homogenization");
    visit.template operator()<fall_n::fe2::history::Measure>("fe2::history::Measure");
    visit.template operator()<fall_n::fe2::history::Seeding>("fe2::history::Seeding");
    visit.template operator()<fall_n::fe2::history::Role>("fe2::history::Role");
    visit.template operator()<fall_n::fe2::history::Direction>("fe2::history::Direction");
    visit.template operator()<fall_n::solve::AdaptiveStatus>("solve::AdaptiveStatus");
    visit.template operator()<fall_n::io::NodalComponent>("io::NodalComponent");
    visit.template operator()<fall_n::solve::LineSearch>("solve::LineSearch");
    visit.template operator()<fall_n::solve::Method>("solve::Method");
    visit.template operator()<fall_n::fe2::Correction>("fe2::Correction");
    visit.template operator()<fall_n::fe2::ResponseStatus>("fe2::ResponseStatus");
    visit.template operator()<fall_n::fe2::TangentMode>("fe2::TangentMode");
    visit.template operator()<fall_n::fe2::TangentScheme>("fe2::TangentScheme");
    visit.template operator()<fall_n::fe2::Norm>("fe2::Norm");
    visit.template operator()<fall_n::fe2::CheckStatus>("fe2::CheckStatus");
    visit.template operator()<fall_n::fe2::Regularizer>("fe2::Regularizer");
    visit.template operator()<fall_n::fe2::ExchangeStart>("fe2::ExchangeStart");
    visit.template operator()<fall_n::fe2::Upscaling>("fe2::Upscaling");

    // local models
    visit.template operator()<fall_n::fe2::LocalKind>("fe2::LocalKind");
    visit.template operator()<fall_n::io::vtk::CrackFilter>("io::vtk::CrackFilter");
    visit.template operator()<fall_n::io::vtk::FieldSet>("io::vtk::FieldSet");
    visit.template operator()<fall_n::io::vtk::OutputLevel>("io::vtk::OutputLevel");
    visit.template operator()<fall_n::io::vtk::Placement>("io::vtk::Placement");
    visit.template operator()<fall_n::fe2::FailureCause>("fe2::FailureCause");
    visit.template operator()<fall_n::fe2::SolveRoute>("fe2::SolveRoute");
    visit.template operator()<fall_n::fe2::Downscaling>("fe2::Downscaling");
    visit.template operator()<fall_n::fe2::Station>("fe2::Station");
    visit.template operator()<fall_n::fe2::DualForm>("fe2::DualForm");
    visit.template operator()<fall_n::fe2::DualAnchor>("fe2::DualAnchor");
    visit.template operator()<fall_n::fe2::LocalFamily>("fe2::LocalFamily");
    visit.template operator()<fall_n::fe2::CellKinematics>("fe2::CellKinematics");

    // model, sections and materials
    visit.template operator()<fall_n::mesh::BiasEnd>("mesh::BiasEnd");
    visit.template operator()<fall_n::rc::Zone>("rc::Zone");
    visit.template operator()<fall_n::rc::BarDegree>("rc::BarDegree");
    visit.template operator()<fall_n::mat::RetentionKind>("mat::RetentionKind");
    visit.template operator()<::fall_n::gauss::Family>("gauss::Family");
    visit.template operator()<::fall_n::mat::FiberRole>("mat::FiberRole");
    visit.template operator()<::fall_n::mat::PeakMeasure>("mat::PeakMeasure");
    visit.template operator()<::fall_n::mat::KentParkBranch>("mat::KentParkBranch");
    visit.template operator()<::fall_n::mat::KoBatheMode>("mat::KoBatheMode");
    visit.template operator()<fall_n::kin::FormulationKind>("kin::FormulationKind");
    visit.template operator()<fall_n::kin::StrainMeasure>("kin::StrainMeasure");
    visit.template operator()<fall_n::kin::StressMeasure>("kin::StressMeasure");

    // VTK
    visit.template operator()<fall_n::io::vtk::CrackState>("io::vtk::CrackState");
    visit.template operator()<fall_n::io::vtk::Projection>("io::vtk::Projection");
    visit.template operator()<fall_n::io::vtk::SectionRole>("io::vtk::SectionRole");
    visit.template operator()<fall_n::io::vtk::StationRole>("io::vtk::StationRole");
    visit.template operator()<fall_n::io::vtk::StructuralFamily>("io::vtk::StructuralFamily");

    // xfem
    visit.template operator()<fall_n::xfem::SurfaceMeasure>("xfem::SurfaceMeasure");
    visit.template operator()<fall_n::xfem::TractionMeasure>("xfem::TractionMeasure");
    visit.template operator()<fall_n::xfem::SurfaceTangent>("xfem::SurfaceTangent");
    visit.template operator()<fall_n::xfem::PlaneSource>("xfem::PlaneSource");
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

    for_each_table([&]<class E>(std::string_view owner) { add_labels<E>(out, "enum", owner); });

    add_labels<fall_n::io::vtk::StationRole>(out, "legend", "vtk.frame:station_role");
    add_labels<fall_n::io::vtk::SectionRole>(out, "legend", "vtk.frame:section_role");
    add_labels<fall_n::io::vtk::StructuralFamily>(out, "legend", "vtk.frame:structural_family");
    add_labels<fall_n::io::vtk::CrackState>(out, "legend", "vtk.local:crack_state");
    add_labels<fall_n::xfem::PlaneSource>(out, "legend", "vtk.local:crack_source");

    add_columns(out, "csv.fiber", fall_n::io::fiber_csv_columns);
    add_columns(out, "csv.xfem_cells", fall_n::fe2::cell_volume_columns);
    add_columns(out, "csv.xfem_planes", fall_n::fe2::plane_record_columns);
    out.push_back({"csv_column", "csv.recorder.node", "time"});
    for (std::size_t dof = 0; dof <= util::label_count<fall_n::io::NodalComponent>; ++dof) {
        out.push_back(
            {"csv_column", "csv.recorder.node", fall_n::io::node_recorder_column(0, dof)});
    }

    out.push_back({"option_prefix", "solve.newton_l2_gmres_asm",
                   fall_n::solve::Profile::newton_gmres_asm().linear_tuning.prefix});
    out.push_back(
        {"option_prefix", "solve.predictor", std::string(fall_n::solve::predictor_options_prefix)});
    out.push_back({"option_prefix", "fe2.local", std::string(fall_n::solve::local_options_prefix)});

    out.push_back({"schema", "csv.curve", std::string(fall_n::io::vtk::curve_csv_schema)});
    out.push_back({"schema", "csv.fiber", std::string(fall_n::io::fiber_schema)});
    out.push_back({"schema", "csv.recorder", std::string(fall_n::io::recorder_schema)});
    out.push_back({"schema", "vtk.curve", std::string(fall_n::io::vtk::curve_schema_id)});
    out.push_back({"schema", "vtk.frame", std::string(fall_n::io::vtk::frame_schema_id)});
    out.push_back({"schema", "vtk.local", std::string(fall_n::io::vtk::local_schema_id)});
    out.push_back({"schema", "vtk.model", std::string(fall_n::io::vtk::model_schema_id)});
    out.push_back({"schema", "csv.xfem_cells", std::string(fall_n::fe2::cell_volume_schema)});
    out.push_back({"schema", "csv.xfem_planes", std::string(fall_n::fe2::plane_record_schema)});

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
    return fall_n::test::data("schema.txt");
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
    for_each_table([]<class E>(std::string_view owner) { check_round_trip<E>(owner); });

    // The single fallback for a value outside a table.
    CHECK(util::to_string(static_cast<fall_n::fe2::StopReason>(99)) == "unknown");
    CHECK(util::code_of(static_cast<fall_n::fe2::StopReason>(99)) == -1);
    // Parsers accept the labels and nothing else.
    CHECK(fall_n::io::vtk::parse_output_level("padded") == fall_n::io::vtk::OutputLevel::padded);
    CHECK_THROWS_KIND(static_cast<void>(fall_n::io::vtk::parse_output_level("publication")),
                      fall_n::ErrorKind::input);
}

TEST_CASE("the printed schema equals tests/data/schema.txt")
{
    const auto actual = render(schema_lines());
    const auto expected = expected_schema();
    REQUIRE_FALSE(expected.empty());

    if (actual != expected) {
        std::ofstream(fall_n::test::out_dir("io.schema") / "output_schema.actual.txt",
                      std::ios::binary)
            << actual;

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
