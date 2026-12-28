// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Extension witness: everything a researcher adds to the library to try a law of their own is
// written in this file, and no header of the library knows it. The file declares a damage law
// of a solid with internal variables, a host context (the band over which a crack is smeared),
// the source that computes that context from the cell, a failure criterion with memory and the
// output fields of the law. It then checks the law with mat::check_law, runs it in a model
// with the points typed by the law and behind the type-erased block, to the same bits, and
// follows the criterion through a checkpoint.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>
#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/check_law.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>

namespace {

namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;

using Space = mat::Solid3D;
using Voigt = Eigen::Vector<double, 6>;
using Tangent = Eigen::Matrix<double, 6, 6>;

// ───────────────────────────── what the researcher writes ─────────────────────────────────────

/// Width over which the law smears a crack, read from the cell that hosts the point [mm].
struct BandLength {
    double value{1.0};
    bool operator==(const BandLength&) const = default;
};

/// Internal variables of the law: the largest equivalent strain reached and its damage.
struct DamageHistory {
    double kappa{0.0};
    double damage{0.0};
    bool operator==(const DamageHistory&) const = default;
};

/// Output fields of the law: the damage, which the library already names, and a field of its own.
void fields(const DamageHistory& a, mat::FieldSink& out)
{
    out.scalar("damage", a.damage);
    out.scalar("history_strain", a.kappa);
}

/// Isotropic damage with exponential softening, whose softening strain follows the fracture
/// energy and the band length of the host: ε_f = ε_0 + G_f / (f_t h). Units: mm, N, MPa.
struct SofteningSolid {
    using space_type = Space;
    using variables_type = DamageHistory;
    using host_context_type = BandLength;

    double E{30000.0};
    double nu{0.2};
    double ft{3.0};
    double Gf{0.09};

    [[nodiscard]] BandLength neutral_host_context() const { return {100.0}; }

    [[nodiscard]] Tangent elastic() const
    {
        const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        const double G = E / (2.0 * (1.0 + nu));
        Tangent D = Tangent::Zero();
        D.topLeftCorner<3, 3>().setConstant(lambda);
        for (int i = 0; i < 3; ++i) {
            D(i, i) += 2.0 * G;
            D(3 + i, 3 + i) = G;
        }
        return D;
    }

    mat::LawStatus respond(const mat::LawInput<SofteningSolid>& in,
                           mat::LawOutput<SofteningSolid>& out) const
    {
        const Voigt e = in.strain.components();
        Voigt weighted = e; // ε : ε with engineering shears
        weighted.tail<3>() *= 0.5;
        const double equivalent = std::sqrt(e.dot(weighted));
        const double onset = ft / E;
        const double softening = Gf / (ft * in.host_context.value);
        const double kappa = std::max(in.variables.kappa, equivalent);

        double damage = 0.0;
        double slope = 0.0; // d(damage)/d(kappa)
        if (kappa > onset) {
            const double decay = std::exp(-(kappa - onset) / softening);
            damage = 1.0 - onset / kappa * decay;
            slope = onset / kappa * decay * (1.0 / kappa + 1.0 / softening);
        }

        const Tangent D0 = elastic();
        const Voigt undamaged = D0 * e;
        out.stress.set_components((1.0 - damage) * undamaged);
        out.variables = DamageHistory{kappa, damage};
        if (out.tangent != nullptr) {
            Tangent D = (1.0 - damage) * D0;
            if (equivalent > in.variables.kappa && kappa > onset) {
                D -= slope * undamaged * (weighted / equivalent).transpose();
            }
            *out.tangent = D;
        }
        return mat::LawStatus::solved;
    }
};

/// The source of the context: the width of the cell along x.
BandLength cell_width(const mat::HostPoint& at)
{
    const auto& cell = at.host<mesh::Cell<3>>();
    double low = cell.node(0).coord(0);
    double high = low;
    for (std::size_t i = 1; i < cell.num_nodes(); ++i) {
        low = std::min(low, cell.node(i).coord(0));
        high = std::max(high, cell.node(i).coord(0));
    }
    return {high - low};
}

/// A criterion with memory: the largest normal strain along z ever accepted, over a limit.
struct PeakStrain {
    using space_type = Space;
    struct Variables {
        double peak{0.0};
        bool operator==(const Variables&) const = default;
    };
    using variables_type = Variables;

    double limit{2.0e-4};

    void advance(const mat::CriterionInput<PeakStrain>& in,
                 mat::CriterionOutput<PeakStrain>& out) const
    {
        out.variables.peak = std::max(in.variables.peak, in.strain.components()[2]);
        out.demand = out.variables.peak / limit;
    }
};

static_assert(mat::ConstitutiveLaw<SofteningSolid>);
static_assert(mat::PointCriterion<PeakStrain>);

// ───────────────────────────── the model that hosts it ────────────────────────────────────────

constexpr double height = 100.0;
constexpr std::array<double, 3> stations{0.0, 100.0, 150.0}; // two cells, 100 and 50 mm wide

std::size_t node_id(std::size_t i, std::size_t j, std::size_t k)
{
    return (k * 2 + j) * stations.size() + i;
}

/// Two hexahedra side by side along x, clamped at z = 0 and pulled at z = height.
void build_pair(fall_n::Domain<3>& domain)
{
    for (std::size_t k = 0; k < 2; ++k)
        for (std::size_t j = 0; j < 2; ++j)
            for (std::size_t i = 0; i < stations.size(); ++i)
                domain.add_node(node_id(i, j, k), stations[i], 100.0 * static_cast<double>(j),
                                height * static_cast<double>(k));
    for (std::size_t c = 0; c < 2; ++c) {
        std::array<PetscInt, 8> nodes{};
        for (std::size_t n = 0; n < 8; ++n)
            nodes[n] = static_cast<PetscInt>(node_id(c + (n & 1), (n >> 1) & 1, (n >> 2) & 1));
        domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, c,
                                                    nodes.data());
    }
    domain.build();
}

std::vector<double> solution(Vec u)
{
    PetscInt n = 0;
    REQUIRE(VecGetLocalSize(u, &n) == PETSC_SUCCESS);
    const PetscScalar* values = nullptr;
    REQUIRE(VecGetArrayRead(u, &values) == PETSC_SUCCESS);
    std::vector<double> copy(values, values + n);
    REQUIRE(VecRestoreArrayRead(u, &values) == PETSC_SUCCESS);
    return copy;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
{
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

/// Stretches a model of the pair to `stretch` mm in `steps` equal steps of an analysis.
template <class ModelType>
class Pull {
public:
    Pull(ModelType& model, double stretch, int steps) : analysis_{model}
    {
        analysis_.set_log(fall_n::solve::Trace::off);
        auto control =
            fall_n::solve::make_control([stretch](double p, fall_n::petsc::Unknowns f_full,
                                                  fall_n::petsc::Unknowns f_ext, ModelType* pair) {
                FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
                for (std::size_t j = 0; j < 2; ++j)
                    for (std::size_t i = 0; i < stations.size(); ++i)
                        pair->queue_prescribed(node_id(i, j, 1), 2, p * stretch);
                pair->flush_prescribed();
            });
        analysis_.begin_incremental({.count = steps, .max_bisections = 4}, std::move(control));
    }

    void advance(int steps)
    {
        for (int k = 0; k < steps; ++k) {
            REQUIRE(analysis_.step());
            REQUIRE(analysis_.report().converged);
        }
    }

private:
    fall_n::NonlinearAnalysis<ModelType> analysis_;
};

template <class ModelType>
void support(ModelType& model)
{
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.prescribe(fall_n::bc::OnPlane{.axis = 2, .at = height}, 2, 0.0);
    model.setup();
}

/// Mean damage over the points of an element whose points give the variables of the law.
template <class ElementType>
double mean_damage(const ElementType& element)
{
    double sum = 0.0;
    for (std::size_t g = 0; g < element.num_points(); ++g)
        sum += element.points().variables_ref(g).template as<DamageHistory>().damage;
    return sum / static_cast<double>(element.num_points());
}

constexpr double stretch = 0.06; // 6 ε_0 over the height
constexpr int steps = 12;

} // namespace

TEST_CASE("a law written outside the library passes the checks of a law")
{
    const SofteningSolid law;
    const auto strain = [](double ezz, double gxz) {
        Space::strain_type k;
        Voigt e = Voigt::Zero();
        e[0] = e[1] = -0.2 * ezz;
        e[2] = ezz;
        e[4] = gxz;
        k.set_components(e);
        return k;
    };
    // Below the onset, past it, unloading, back to zero, compression and reloading further.
    const std::vector<Space::strain_type> path{strain(0.5e-4, 0.0),    strain(2.0e-4, 0.5e-4),
                                               strain(5.0e-4, 1.0e-4), strain(3.0e-4, 0.5e-4),
                                               strain(0.0, 0.0),       strain(-2.0e-4, 0.0),
                                               strain(4.0e-4, 0.0),    strain(8.0e-4, 2.0e-4)};
    for (const double band : {100.0, 50.0}) {
        CAPTURE(band);
        const auto report = mat::check_law(law, path, {.tangent_rtol = 1.0e-5}, BandLength{band});
        INFO(report.message());
        CHECK(report.passed());
    }
}

TEST_CASE("a law with a host context runs typed and type-erased in a model, to the same bits")
{
    const SofteningSolid law;

    // The points typed by the law, each with the band length of its cell.
    const mat::LawMaterial typed_material{law, &cell_width};
    using TypedElement =
        elem::Continuum<Space, kin::SmallStrain, mat::PointsOf<decltype(typed_material)>>;
    fall_n::Domain<3> typed_domain;
    build_pair(typed_domain);
    fall_n::Model<TypedElement> typed{typed_domain, typed_material};
    support(typed);

    for (std::size_t g = 0; g < typed.elements()[0].num_points(); ++g) {
        CHECK(typed.elements()[0].points().host_context(g).value == 100.0);
        CHECK(typed.elements()[1].points().host_context(g).value == 50.0);
    }

    Pull pull_typed{typed, stretch, steps};
    pull_typed.advance(steps);

    // Both cells follow the same stretch: the one with the longer band softens faster.
    const double wide = mean_damage(typed.elements()[0]);
    const double narrow = mean_damage(typed.elements()[1]);
    CHECK(narrow > 0.5);
    CHECK(wide > narrow);

    // The same law and source behind the type-erased block, through a Material.
    const fall_n::Material<Space> erased_material{law, &cell_width};
    fall_n::Domain<3> erased_domain;
    build_pair(erased_domain);
    fall_n::Model erased{erased_domain, erased_material};
    static_assert(
        std::same_as<decltype(erased), fall_n::Model<elem::Continuum<Space, kin::SmallStrain>>>);
    support(erased);
    Pull pull_erased{erased, stretch, steps};
    pull_erased.advance(steps);

    CHECK(same_bits(solution(typed.displacement()), solution(erased.displacement())));
    CHECK(mean_damage(erased.elements()[0]) == wide);
    CHECK(mean_damage(erased.elements()[1]) == narrow);

    // The fields of the law reach a reader of the sink: the one the library names and the one
    // it does not.
    mat::FieldSink sink;
    erased.elements()[1].points().fields(0, sink);
    CHECK(sink.num_fields() == 2);
    CHECK(sink.find("damage").has_value());
    REQUIRE(sink.find("history_strain").has_value());
    CHECK(sink.find("history_strain")->front() ==
          erased.elements()[1].points().variables_ref(0).as<DamageHistory>().kappa);
}

TEST_CASE("the fields of a law outside the library reach the named record and the output file")
{
    const SofteningSolid law;
    const mat::LawMaterial material{law, &cell_width};
    using TypedElement =
        elem::Continuum<Space, kin::SmallStrain, mat::PointsOf<decltype(material)>>;

    fall_n::Domain<3> typed_domain;
    build_pair(typed_domain);
    fall_n::Model<TypedElement> typed{typed_domain, material};
    support(typed);
    Pull pull_typed{typed, stretch, steps};
    pull_typed.advance(steps);

    // The same elements behind the type-erased handle, which exports through records.
    using Handles = fall_n::Model<fall_n::Element, Space, 3>;
    fall_n::Domain<3> handle_domain;
    build_pair(handle_domain);
    Handles::container_type elements;
    for (std::size_t c = 0; c < 2; ++c) {
        elements.emplace_back(TypedElement{&handle_domain.cell(c), material});
    }
    Handles handles{handle_domain, std::move(elements)};
    support(handles);
    Pull pull_handles{handles, stretch, steps};
    pull_handles.advance(steps);
    REQUIRE(same_bits(solution(typed.displacement()), solution(handles.displacement())));

    const auto& element = typed.elements()[1];
    const std::size_t num_points = element.num_points();
    const DamageHistory alpha = element.points().variables_ref(0).as<DamageHistory>();
    REQUIRE(alpha.damage > 0.0);

    // The damage, which the law writes only into a sink, is the damage of the named record.
    CHECK(element.material_points(typed.displacement())[0].snapshot().damage == alpha.damage);
    const auto snapshots = handles.elements()[1].point_snapshots(handles.displacement());
    REQUIRE(snapshots.size() == num_points);
    CHECK(snapshots[0].has_damage);
    CHECK(snapshots[0].damage == alpha.damage);

    // A record carries both: the field that the record names and the one that it does not.
    for (const auto& records : {element.fields(typed.displacement()),
                                handles.elements()[1].fields(handles.displacement())}) {
        REQUIRE(records.size() == num_points);
        CHECK(records[0].fields.damage == alpha.damage);
        REQUIRE(records[0].extra.num_fields() == 1);
        CHECK(records[0].extra.field(0).name == "history_strain");
        CHECK(records[0].extra.field(0).values.front() == alpha.kappa);
    }

    // The exporter writes both arrays without knowing the law, from views and from records.
    const auto cloud_of = [](auto& model, const char* name) {
        fall_n::io::vtk::ModelExporter exporter{model};
        exporter.set_displacement();
        exporter.compute_material_fields();
        const auto path = fall_n::test::out_dir("api.extension") / name;
        exporter.write_gauss_points(path.string());
        vtkNew<vtkXMLUnstructuredGridReader> reader;
        reader->SetFileName(path.string().c_str());
        reader->Update();
        vtkNew<vtkUnstructuredGrid> grid;
        grid->DeepCopy(reader->GetOutput());
        return grid;
    };
    const auto from_views = cloud_of(typed, "views.vtu");
    const auto from_records = cloud_of(handles, "records.vtu");
    for (vtkUnstructuredGrid* grid : {from_views.Get(), from_records.Get()}) {
        REQUIRE(grid->GetNumberOfPoints() == static_cast<vtkIdType>(2 * num_points));
        vtkDataArray* damage = grid->GetPointData()->GetArray("qp_damage");
        vtkDataArray* history = grid->GetPointData()->GetArray("qp_history_strain");
        REQUIRE(damage != nullptr);
        REQUIRE(history != nullptr);
        CHECK(history->GetNumberOfComponents() == 1);
        CHECK(history->GetNumberOfTuples() == static_cast<vtkIdType>(2 * num_points));
        // Point 0 of the second element follows the points of the first.
        const auto at = static_cast<vtkIdType>(num_points);
        CHECK(damage->GetComponent(at, 0) == alpha.damage);
        CHECK(history->GetComponent(at, 0) == alpha.kappa);
    }
}

TEST_CASE("a criterion with memory follows the points of a model through a checkpoint")
{
    const SofteningSolid law;
    const auto followed = mat::LawMaterial{law, &cell_width}.with(PeakStrain{});
    using Element = elem::Continuum<Space, kin::SmallStrain, mat::PointsOf<decltype(followed)>>;
    fall_n::Domain<3> domain;
    build_pair(domain);
    fall_n::Model<Element> model{domain, followed};
    support(model);

    const auto largest_demand = [&model] {
        double largest = 0.0;
        for (const auto& element : model.elements())
            for (std::size_t g = 0; g < element.num_points(); ++g)
                largest = std::max(largest, element.points().demand(g));
        return largest;
    };
    CHECK(largest_demand() == 0.0);

    Pull pull{model, stretch, steps};
    pull.advance(4); // ε_zz = 2 ε_0 = 2e-4, the limit of the criterion
    const double saved_demand = largest_demand();
    CHECK(saved_demand > 0.9);
    const double saved_damage = mean_damage(model.elements()[0]);
    const auto saved = model.checkpoint();

    pull.advance(4);
    CHECK(largest_demand() > 1.5 * saved_demand);
    CHECK(mean_damage(model.elements()[0]) > saved_damage);

    // The variables of the criterion live in the points: they come back with them.
    model.restore(saved);
    CHECK(largest_demand() == saved_demand);
    CHECK(mean_damage(model.elements()[0]) == saved_damage);
}
