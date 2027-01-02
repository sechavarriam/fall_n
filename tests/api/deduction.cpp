// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Class template argument deduction of the construction chain: Material from a law, Model from
// a domain and a material, a law or pre-built elements, the analyses from their model, and the
// FE² bridge, coupled model and analysis from their parts. Every guide is checked on the type
// it deduces, the forms that must not deduce are checked to fail, and the shortest spelling of
// a solid model and of a beam model is built and solved once.

#include <array>
#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Element.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/ArcLength.hh>

namespace {

namespace mat = fall_n::mat;
namespace elem = fall_n::elem;
namespace fe2 = fall_n::fe2;
namespace kin = fall_n::kin;

// ── Material(L) ──────────────────────────────────────────────────────────────────

/// Type that Material{L} deduces.
template <typename L>
using MaterialOf = decltype(fall_n::Material{std::declval<L>()});

static_assert(std::same_as<MaterialOf<mat::LinearElastic3D>, fall_n::Material<mat::Solid3D>>);
using J2Solid = mat::J2Plasticity<mat::Solid3D>;
static_assert(std::same_as<MaterialOf<J2Solid>, fall_n::Material<mat::Solid3D>>);
static_assert(std::same_as<MaterialOf<mat::KoBathe3D>, fall_n::Material<mat::Solid3D>>);
static_assert(std::same_as<MaterialOf<mat::MenegottoPinto>, fall_n::Material<mat::Uniaxial>>);
static_assert(std::same_as<MaterialOf<mat::KentPark>, fall_n::Material<mat::Uniaxial>>);
static_assert(std::same_as<MaterialOf<mat::ElasticSection3D>, fall_n::Material<mat::Timoshenko3D>>);

/// True when Material{args...} deduces a class template argument and constructs.
template <typename... Args>
concept DeducesMaterial = requires(Args... args) { fall_n::Material{args...}; };

static_assert(DeducesMaterial<mat::LinearElastic3D>);
// A material point is not a material.
static_assert(!DeducesMaterial<mat::MaterialPoint<mat::Solid3D>>);
// A law of another space does not convert to a material of a given space.
static_assert(!std::is_constructible_v<fall_n::Material<mat::Solid3D>, mat::MenegottoPinto>);
// The constructor from a law is explicit.
static_assert(!std::is_convertible_v<mat::LinearElastic3D, fall_n::Material<mat::Solid3D>>);

// ── Model ──────────────────────────────────────────────────────────────────────

/// Type that Model{domain, args...} deduces on a domain of dimension d.
template <std::size_t d, typename... Args>
using ModelOf =
    decltype(fall_n::Model{std::declval<fall_n::Domain<d>&>(), std::declval<Args>()...});

using SolidModel = fall_n::Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>;
using TotalContinuum = elem::Continuum<mat::Solid3D, kin::TotalLagrangian>;
using Beam = elem::Beam<mat::Timoshenko3D, 3>;
using BeamModel = fall_n::Model<Beam>;

// Model(Domain<d>&, const Material<S>&) for a continuum space S of dimension d.
static_assert(std::same_as<ModelOf<3, const fall_n::Material<mat::Solid3D>&>, SolidModel>);
static_assert(std::same_as<ModelOf<3, fall_n::Material<mat::Solid3D>&>, SolidModel>);
static_assert(std::same_as<ModelOf<2, const fall_n::Material<mat::Plane2D>&>,
                           fall_n::Model<elem::Continuum<mat::Plane2D, kin::SmallStrain>>>);
// Model(Domain<d>&, L) for a law of a continuum space of dimension d: the points of the
// elements are typed by the law.
template <class L>
using TypedSolidModel =
    fall_n::Model<elem::Continuum<typename L::space_type, kin::SmallStrain, mat::PointBlock<L>>>;
static_assert(
    std::same_as<ModelOf<3, mat::LinearElastic3D>, TypedSolidModel<mat::LinearElastic3D>>);
static_assert(std::same_as<ModelOf<3, mat::J2Plasticity<mat::Solid3D>>,
                           TypedSolidModel<mat::J2Plasticity<mat::Solid3D>>>);
static_assert(!std::same_as<TypedSolidModel<mat::LinearElastic3D>, SolidModel>);
// The typed material of a law builds the element whose points have the type of that law, and no
// other element.
static_assert(mat::detail::PointsLaw<mat::LinearElastic3D,
                                     TypedSolidModel<mat::LinearElastic3D>::element_type,
                                     fall_n::mesh::Cell<3>*>);
static_assert(!mat::detail::PointsLaw<mat::LinearElastic3D,
                                      SolidModel::element_type,
                                      fall_n::mesh::Cell<3>*>);
static_assert(
    !mat::detail::PointsLaw<mat::LinearElastic3D,
                            TypedSolidModel<mat::J2Plasticity<mat::Solid3D>>::element_type,
                            fall_n::mesh::Cell<3>*>);
static_assert(!mat::detail::PointsLaw<int,
                                      TypedSolidModel<mat::LinearElastic3D>::element_type,
                                      fall_n::mesh::Cell<3>*>);
// A model named by its element type keeps the element it names.
static_assert(std::constructible_from<SolidModel, fall_n::Domain<3>&, mat::LinearElastic3D>);
static_assert(std::constructible_from<TypedSolidModel<mat::LinearElastic3D>,
                                      fall_n::Domain<3>&,
                                      mat::LinearElastic3D>);
static_assert(std::constructible_from<TypedSolidModel<mat::LinearElastic3D>,
                                      fall_n::Domain<3>&,
                                      const mat::LawMaterial<mat::LinearElastic3D>&>);
static_assert(!std::constructible_from<TypedSolidModel<mat::LinearElastic3D>,
                                       fall_n::Domain<3>&,
                                       const fall_n::Material<mat::Solid3D>&>);
static_assert(
    !std::constructible_from<TypedSolidModel<mat::LinearElastic3D>, fall_n::Domain<3>&, int>);
// Model(Domain<d>&, std::vector<E>) for pre-built elements, concrete or behind the handle.
static_assert(std::same_as<ModelOf<3, std::vector<TotalContinuum>>, fall_n::Model<TotalContinuum>>);
static_assert(std::same_as<ModelOf<3, std::vector<Beam>>, BeamModel>);
static_assert(
    std::same_as<ModelOf<3, std::vector<fall_n::Element<3>>>, fall_n::Model<fall_n::Element<3>>>);
static_assert(std::same_as<ModelOf<2, std::vector<fall_n::Element<2>>>, fall_n::FrameModel<2>>);
static_assert(std::same_as<ModelOf<3, std::vector<elem::TimoshenkoBeam<2>>>,
                           fall_n::Model<elem::TimoshenkoBeam<2>>>);

/// True when Model{args...} deduces a class template argument and constructs.
template <typename... Args>
concept DeducesModel = requires(Args... args) { fall_n::Model{args...}; };

static_assert(DeducesModel<fall_n::Domain<3>&, const fall_n::Material<mat::Solid3D>&>);
// Beam and shell materials name their element type: no guide makes them continuum models.
static_assert(!DeducesModel<fall_n::Domain<3>&, const fall_n::Material<mat::Timoshenko3D>&>);
static_assert(!DeducesModel<fall_n::Domain<3>&, const fall_n::Material<mat::Shell3D>&>);
static_assert(!DeducesModel<fall_n::Domain<3>&, mat::ElasticSection3D>);
// A uniaxial law is a continuum law of dimension 1, not a solid on a 3D domain.
static_assert(!DeducesModel<fall_n::Domain<3>&, mat::MenegottoPinto>);
// A solid material on a plane domain does not deduce either.
static_assert(!DeducesModel<fall_n::Domain<2>&, const fall_n::Material<mat::Solid3D>&>);
// Pre-built elements belong to the dimension of the domain.
static_assert(DeducesModel<fall_n::Domain<3>&, std::vector<fall_n::Element<3>>>);
static_assert(!DeducesModel<fall_n::Domain<3>&, std::vector<fall_n::Element<2>>>);

// ── Analyses ─────────────────────────────────────────────────────────────────────

// The implicit guide of the constructor from ModelType& deduces every analysis.
static_assert(std::same_as<decltype(fall_n::LinearAnalysis{std::declval<SolidModel&>()}),
                           fall_n::LinearAnalysis<SolidModel>>);
static_assert(std::same_as<decltype(fall_n::NonlinearAnalysis{std::declval<SolidModel&>()}),
                           fall_n::NonlinearAnalysis<SolidModel>>);
static_assert(std::same_as<decltype(fall_n::DynamicAnalysis{std::declval<SolidModel&>()}),
                           fall_n::DynamicAnalysis<SolidModel>>);
static_assert(std::same_as<decltype(fall_n::solve::ArcLength{std::declval<SolidModel&>()}),
                           fall_n::solve::ArcLength<SolidModel>>);
static_assert(
    std::same_as<decltype(fall_n::NonlinearAnalysis{std::declval<fall_n::FrameModel<3>&>()}),
                 fall_n::NonlinearAnalysis<fall_n::FrameModel<3>>>);
static_assert(std::same_as<fall_n::NonlinearAnalysis<BeamModel>::model_type::element_type, Beam>);

/// True when A is built only from a model reference: no default constructor, no pointer
/// constructor, neither copyable nor movable.
template <typename A, typename M>
inline constexpr bool model_built_v =
    std::is_constructible_v<A, M&> && !std::is_constructible_v<A, M*> &&
    !std::is_default_constructible_v<A> && !std::is_copy_constructible_v<A> &&
    !std::is_move_constructible_v<A> && !std::is_copy_assignable_v<A> &&
    !std::is_move_assignable_v<A>;

static_assert(model_built_v<fall_n::LinearAnalysis<SolidModel>, SolidModel>);
static_assert(model_built_v<fall_n::NonlinearAnalysis<SolidModel>, SolidModel>);
static_assert(model_built_v<fall_n::DynamicAnalysis<SolidModel>, SolidModel>);
static_assert(model_built_v<fall_n::solve::ArcLength<SolidModel>, SolidModel>);

// ── FE² ────────────────────────────────────────────────────────────────────────

using Bridge = fe2::BeamBridge<BeamModel, Beam>;
using Coupled = fe2::CoupledModel<Bridge, fe2::AffineLocal>;

// fe2::BeamBridge{model} takes its beam type from the element type of the model.
static_assert(std::same_as<decltype(fe2::BeamBridge{std::declval<BeamModel&>()}), Bridge>);
static_assert(std::same_as<fe2::BeamBridge<BeamModel>, Bridge>);
// fe2::CoupledModel{bridge, locals} deduces the bridge and the local model.
static_assert(
    std::same_as<decltype(fe2::CoupledModel{
                     std::declval<Bridge&>(),
                     std::declval<std::vector<std::pair<fe2::Site, fe2::AffineLocal>>>()}),
                 Coupled>);
// fe2::Analysis{macro, sites} and fe2::Analysis{macro, sites, options} deduce the macro solver,
// the bridge and the local model, with SerialExecutor; an executor argument sets the fourth.
using CoupledAnalysis = fe2::
    Analysis<fall_n::NonlinearAnalysis<BeamModel>, Bridge, fe2::AffineLocal, fe2::SerialExecutor>;
static_assert(
    std::same_as<decltype(fe2::Analysis{std::declval<fall_n::NonlinearAnalysis<BeamModel>&>(),
                                        std::declval<Coupled>()}),
                 CoupledAnalysis>);
static_assert(
    std::same_as<decltype(fe2::Analysis{std::declval<fall_n::NonlinearAnalysis<BeamModel>&>(),
                                        std::declval<Coupled>(),
                                        fe2::AnalysisOptions{.coupling = fe2::Coupling::one_way}}),
                 CoupledAnalysis>);
static_assert(
    std::same_as<decltype(fe2::Analysis{std::declval<fall_n::NonlinearAnalysis<BeamModel>&>(),
                                        std::declval<Coupled>(), fe2::AnalysisOptions{},
                                        fe2::OpenMPExecutor{}}),
                 fe2::Analysis<fall_n::NonlinearAnalysis<BeamModel>,
                               Bridge,
                               fe2::AffineLocal,
                               fe2::OpenMPExecutor>>);
// The options are a constructor argument, read back through options(); the analysis is neither
// copied nor moved.
static_assert(std::same_as<CoupledAnalysis::options_type, fe2::AnalysisOptions>);
static_assert(!std::is_copy_constructible_v<CoupledAnalysis> &&
              !std::is_move_constructible_v<CoupledAnalysis>);

// ── Construction rows ──────────────────────────────────────────────────────────

constexpr double E = 200.0; // Young's modulus [MPa]
constexpr double nu = 0.3;  // Poisson's ratio of the beam section [-]

/// Unit cube [0, 1]³ of one Hex8 cell with 2 × 2 × 2 Gauss points.
void unit_cube(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.build();
}

} // namespace

TEST_CASE("a cube of Hex8 cells deduces its material, model and analysis, and solves")
{
    // Row 1: a cube with Hex8 cells.
    fall_n::Domain<3> domain;
    unit_cube(domain);

    // Row 2: material from a law. With ν = 0 the clamp at x = 0 does not restrain the
    // uniaxial field, so the cube stretches uniformly.
    fall_n::Material steel{mat::LinearElastic3D{E, 0.0}};
    static_assert(std::same_as<decltype(steel), fall_n::Material<mat::Solid3D>>);

    // Row 3: model from a domain and a material.
    fall_n::Model model{domain, steel};
    static_assert(std::same_as<decltype(model), SolidModel>);
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    for (const std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        model.add_load(id, 0.25, 0.0, 0.0);
    }

    // Row 4: nonlinear analysis from a model.
    fall_n::NonlinearAnalysis nl{model};
    static_assert(std::same_as<decltype(nl), fall_n::NonlinearAnalysis<SolidModel>>);
    CHECK(&nl.model() == &model);
    nl.set_log(fall_n::solve::Trace::off);
    CHECK(nl.solve());

    // A unit traction on a unit cube with free lateral faces stretches it by 1 / E.
    PetscReal norm = 0.0;
    VecNorm(model.displacement(), NORM_INFINITY, &norm);
    CHECK(norm == doctest::Approx(1.0 / E).epsilon(1.0e-8));
}

TEST_CASE("a beam model names its element type and takes a section material from its law")
{
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    std::array<PetscInt, 2> conn{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, conn.data());
    domain.build();

    // Row 5: beam model.
    const double G = E / (2.0 * (1.0 + nu));
    fall_n::Material section{mat::ElasticSection3D{{.E = E,
                                                    .G = G,
                                                    .A = 1.0,
                                                    .Iy = 0.1,
                                                    .Iz = 0.1,
                                                    .J = 0.1,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}}};
    static_assert(std::same_as<decltype(section), fall_n::Material<mat::Timoshenko3D>>);
    fall_n::Model<elem::TimoshenkoBeam<2>> beam{domain, section};
    CHECK(beam.num_elements() == 1);

    fall_n::LinearAnalysis analysis{beam};
    static_assert(std::same_as<decltype(analysis),
                               fall_n::LinearAnalysis<fall_n::Model<elem::TimoshenkoBeam<2>>>>);
    CHECK(&analysis.model() == &beam);
}
