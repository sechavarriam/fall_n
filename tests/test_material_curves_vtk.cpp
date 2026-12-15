// Tests constitutive protocol sampling for three uniaxial materials and the VTK table
// bundle that VTKConstitutiveCurveWriter writes for them.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <vtkDataArray.h>
#include <vtkTable.h>
#include <vtkXMLTableReader.h>

#include "doctest.h"

#include "header_files.hh"

namespace {

constexpr bool approx(double a, double b, double tol = 1.0e-9) {
    return std::abs(a - b) <= tol * (1.0 + std::abs(b));
}

std::filesystem::path repo_root() {
    return std::filesystem::path(__FILE__).parent_path().parent_path();
}

template <typename StrainT>
void append_linear_segment(std::vector<StrainT>& out,
                           double start,
                           double end,
                           int subdivisions)
{
    CHECK(subdivisions > 0);
    for (int i = 0; i <= subdivisions; ++i) {
        if (!out.empty() && i == 0) {
            continue;
        }

        const double t = static_cast<double>(i) / static_cast<double>(subdivisions);
        StrainT strain;
        strain.set_components(start + (end - start) * t);
        out.push_back(strain);
    }
}

std::vector<fall_n::mat::Strain<1>> make_uniaxial_protocol(const std::vector<double>& anchors,
                                              int subdivisions_per_segment)
{
    CHECK(anchors.size() >= 2);
    std::vector<fall_n::mat::Strain<1>> protocol;
    for (std::size_t i = 1; i < anchors.size(); ++i) {
        append_linear_segment(protocol,
                              anchors[i - 1],
                              anchors[i],
                              subdivisions_per_segment);
    }
    return protocol;
}

double strain_scalar(const fall_n::mat::Strain<1>& strain) {
    return strain.components();
}

double stress_scalar(const fall_n::mat::Stress<1>& stress) {
    return stress.components();
}

std::vector<fall_n::mat::ConstitutiveCurveSample> sample_menegotto_curve() {
    fall_n::mat::MaterialInstance<fall_n::mat::MenegottoPintoSteel, fall_n::mat::CommittedState> steel{
        200000.0, 420.0, 0.01
    };

    const auto protocol = make_uniaxial_protocol(
        {0.0, 0.012, -0.010, 0.018, -0.006, 0.0},
        20);

    return fall_n::mat::sample_constitutive_protocol(
        steel, protocol, strain_scalar, stress_scalar);
}

std::vector<fall_n::mat::ConstitutiveCurveSample> sample_kent_park_curve() {
    fall_n::mat::MaterialInstance<fall_n::mat::KentParkConcrete, fall_n::mat::CommittedState> concrete{30.0, 3.0};

    const auto protocol = make_uniaxial_protocol(
        {0.0, -0.0045, -0.0010, 0.0003, -0.0060, 0.0},
        20);

    return fall_n::mat::sample_constitutive_protocol(
        concrete, protocol, strain_scalar, stress_scalar);
}

std::vector<fall_n::mat::ConstitutiveCurveSample> sample_j2_curve() {
    fall_n::mat::MaterialInstance<J2PlasticityRelation<fall_n::mat::UniaxialMaterial>, fall_n::mat::CommittedState> j2{
        200000.0, 0.0, 420.0, 5000.0
    };

    const auto protocol = make_uniaxial_protocol(
        {0.0, 0.0008, 0.0018, 0.0035, 0.0050},
        20);

    return fall_n::mat::sample_constitutive_protocol(
        j2, protocol, strain_scalar, stress_scalar);
}

} // namespace

TEST_CASE("material protocol sampling") {
    const auto steel_curve = sample_menegotto_curve();
    const auto concrete_curve = sample_kent_park_curve();
    const auto j2_curve = sample_j2_curve();

    REQUIRE(!steel_curve.empty());
    REQUIRE(!concrete_curve.empty());
    REQUIRE(!j2_curve.empty());

    // the cyclic steel curve reaches both signs of stress
    double steel_min = steel_curve.front().ordinate;
    double steel_max = steel_curve.front().ordinate;
    for (const auto& sample : steel_curve) {
        steel_min = std::min(steel_min, sample.ordinate);
        steel_max = std::max(steel_max, sample.ordinate);
    }
    CHECK(steel_min < 0.0);
    CHECK(steel_max > 0.0);

    // the concrete curve reaches compression and its maximum is not below zero
    double concrete_min = concrete_curve.front().ordinate;
    double concrete_max = concrete_curve.front().ordinate;
    for (const auto& sample : concrete_curve) {
        concrete_min = std::min(concrete_min, sample.ordinate);
        concrete_max = std::max(concrete_max, sample.ordinate);
    }
    CHECK(concrete_min < 0.0);
    CHECK(concrete_max >= -1.0e-6);

    // the hardening J2 backbone ends above where it starts
    CHECK(j2_curve.back().ordinate > j2_curve.front().ordinate);
}

TEST_CASE("VTK curve writer round trip") {
    const auto output_dir = repo_root() / "data" / "output" / "material_curves";
    const auto prefix = output_dir / "material_hysteresis_curves";
    const auto index_path = output_dir / "material_hysteresis_curves_index.csv";
    const auto chart_script_path =
        output_dir / "material_hysteresis_curves_paraview_chart.py";
    const auto geometric_bundle_path = output_dir / "material_hysteresis_curves.vtm";

    std::vector<fall_n::vtk::ConstitutiveCurveSeries> curves;
    curves.push_back({
        .name = "menegotto_cyclic",
        .abscissa_name = "strain",
        .ordinate_name = "stress",
        .samples = sample_menegotto_curve(),
    });
    curves.push_back({
        .name = "kent_park_cyclic",
        .abscissa_name = "strain",
        .ordinate_name = "stress",
        .samples = sample_kent_park_curve(),
    });
    curves.push_back({
        .name = "j2_backbone",
        .abscissa_name = "strain",
        .ordinate_name = "stress",
        .samples = sample_j2_curve(),
    });

    // Remove earlier outputs, including geometric .vtm/.vtp sidecars, so the
    // directory holds only the table bundle this test writes and checks.
    std::filesystem::remove(geometric_bundle_path);
    std::filesystem::remove(output_dir / "material_hysteresis_curves_menegotto_cyclic.vtp");
    std::filesystem::remove(output_dir / "material_hysteresis_curves_kent_park_cyclic.vtp");
    std::filesystem::remove(output_dir / "material_hysteresis_curves_j2_backbone.vtp");
    std::filesystem::remove(output_dir / "material_hysteresis_curves_menegotto_cyclic.vtt");
    std::filesystem::remove(output_dir / "material_hysteresis_curves_kent_park_cyclic.vtt");
    std::filesystem::remove(output_dir / "material_hysteresis_curves_j2_backbone.vtt");
    std::filesystem::remove(index_path);
    std::filesystem::remove(chart_script_path);

    fall_n::vtk::VTKConstitutiveCurveWriter writer;
    writer.write_table_bundle(curves, prefix.string());

    CHECK(std::filesystem::exists(index_path));
    CHECK(std::filesystem::exists(chart_script_path));
    const auto steel_path = output_dir / "material_hysteresis_curves_menegotto_cyclic.vtt";
    const auto concrete_path = output_dir / "material_hysteresis_curves_kent_park_cyclic.vtt";
    const auto j2_path = output_dir / "material_hysteresis_curves_j2_backbone.vtt";
    CHECK(std::filesystem::exists(steel_path));
    CHECK(std::filesystem::exists(concrete_path));
    CHECK(std::filesystem::exists(j2_path));

    vtkNew<vtkXMLTableReader> reader;
    reader->SetFileName(steel_path.string().c_str());
    reader->Update();

    auto* table = vtkTable::SafeDownCast(reader->GetOutputDataObject(0));
    REQUIRE(table != nullptr);
    CHECK(table->GetNumberOfRows() == static_cast<vtkIdType>(curves[0].samples.size()));
    CHECK(table->GetNumberOfColumns() == 4);

    auto* strain = vtkDataArray::SafeDownCast(table->GetColumnByName("strain"));
    auto* stress = vtkDataArray::SafeDownCast(table->GetColumnByName("stress"));
    auto* step = vtkDataArray::SafeDownCast(table->GetColumnByName("step"));
    auto* path_parameter =
        vtkDataArray::SafeDownCast(table->GetColumnByName("path_parameter"));
    REQUIRE(strain != nullptr);
    REQUIRE(stress != nullptr);
    REQUIRE(step != nullptr);
    REQUIRE(path_parameter != nullptr);

    CHECK(approx(strain->GetComponent(0, 0), curves[0].samples.front().abscissa));
    CHECK(approx(stress->GetComponent(0, 0), curves[0].samples.front().ordinate));
    CHECK(approx(step->GetComponent(table->GetNumberOfRows() - 1, 0),
                 static_cast<double>(curves[0].samples.back().step)));
    CHECK(approx(path_parameter->GetComponent(0, 0),
                 curves[0].samples.front().path_parameter));

    std::ifstream chart_script(chart_script_path);
    CHECK(static_cast<bool>(chart_script));
    const std::string script_text{
        std::istreambuf_iterator<char>(chart_script),
        std::istreambuf_iterator<char>()
    };
    CHECK(script_text.find("CreateView('XYChartView')") != std::string::npos);
    CHECK(script_text.find("material_hysteresis_curves_menegotto_cyclic.vtt")
          != std::string::npos);
    CHECK(script_text.find("SeriesVisibility = [curve['y']]") != std::string::npos);

    // the index names the .vtt files that the bundle wrote
    std::ifstream index_file(index_path);
    CHECK(static_cast<bool>(index_file));
    const std::string index_text{
        std::istreambuf_iterator<char>(index_file),
        std::istreambuf_iterator<char>()
    };
    CHECK(index_text.find("name,file,abscissa,ordinate,num_samples") == 0);
    CHECK(index_text.find("material_hysteresis_curves_menegotto_cyclic.vtt")
          != std::string::npos);
}
