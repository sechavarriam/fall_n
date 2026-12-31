// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive and negative cases of the named capability concepts: every concept that the library
// tests in an `if constexpr` holds for a typical model and fails for a type without the
// member. A rename of a member then fails here at compile time instead of switching a branch
// off. Non-template models assert their concepts at the end of their own headers; this file
// covers the templates at typical instantiations, and mocks where the library has no
// model. tools/lint/branch_concepts.py checks that every such concept has its negative case
// here and a positive one here or in a header.

#include <array>
#include <string>

#include <petsc.h>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Element.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/LocalVariant.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/RankExecutor.hh>
#include <fall_n/fe2/XfemLocal.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/ReturnMapping.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/StrainLimit.hh>
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/ReferenceCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/geom/SpectralCell.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mesh/Spectral.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/EnergyMinimizer.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/PointDemand.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>
#include <fall_n/xfem/EnrichedRebarTie.hh>

namespace {

namespace elem = fall_n::elem;
namespace fe2 = fall_n::fe2;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace solve = fall_n::solve;

/// A type with no member at all: the negative case of every capability.
struct Bare {};

// A response that says whether its local solve was accepted.
struct Verdict {
    bool accepted{true};
};

// ── Mocks for capabilities that no library type offers ───────────────────────────────────────────

/// A law that gives the tangent of a solved trial.
struct LinearizedSpring {
    using space_type = mat::Uniaxial;
    mat::LawStatus respond(const mat::LawInput<LinearizedSpring>&,
                           mat::LawOutput<LinearizedSpring>&) const;
    void linearize(const mat::LawInput<LinearizedSpring>&,
                   const mat::LawTrial<LinearizedSpring>&,
                   mat::SpaceTangent<mat::Uniaxial>&) const;
};

/// Local solve result with a residual norm only.
struct ResidualOnly {
    double residual_norm{0.0};
};

/// Hardening state with a back stress.
struct ShiftedState {
    Eigen::Vector<double, 6> backstress{Eigen::Vector<double, 6>::Zero()};
};

/// Damage driver without the gradient of its driving force.
struct RoughDriver {
    double operator()(const fall_n::kin::Measures<3>&) const { return 0.0; }
};
static_assert(mat::DamageDriver<RoughDriver, 3>);

/// Damage evolution without its derivatives.
struct RoughEvolution {
    double threshold() const { return 0.0; }
    double damage(double) const { return 0.0; }
    double degradation(double) const { return 1.0; }
};
static_assert(mat::DamageEvolution<RoughEvolution>);

using SolidElement = elem::Continuum<mat::Solid3D>;
using Truss3 = elem::Truss<3, 2>;
using Beam3 = elem::Beam<mat::Timoshenko3D, 3>;
using Shell = elem::MITC4<>;
using SolidModel = fall_n::Model<SolidElement>;

using J2 = mat::J2Plasticity<mat::Solid3D>;
using Damage = mat::NeoHookeanDamage<3>;
using DamageContext = mat::DamageProblem::context_type<Damage>;

using FrameBeam = elem::Beam<mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;
using FrameSolver = fall_n::NonlinearAnalysis<fall_n::FrameModel<3>>;
using DynamicSolver = fall_n::DynamicAnalysis<SolidModel>;
using FrameBridge = fe2::BeamBridge<fall_n::FrameModel<3>, FrameBeam>;
using ContinuumLocal = fe2::ContinuumLocal<fall_n::kin::SmallStrain>;
using ConjugateLocal = fe2::ConjugateLocal<ContinuumLocal>;

} // namespace

// ── kin: continuum formulations ──────────────────────────────────────────────────────────────────

static_assert(fall_n::kin::NodewiseFormulation<fall_n::kin::SmallStrain>);
static_assert(!fall_n::kin::NodewiseFormulation<fall_n::kin::TotalLagrangian>);

// ── geom: reference cells ────────────────────────────────────────────────────────────────────────

static_assert(fall_n::geom::ReferenceCell<fall_n::geom::LagrangeCell<2, 3>>);
static_assert(fall_n::geom::ReferenceCell<fall_n::geom::SerendipityCell<3, 2>>);
static_assert(fall_n::geom::ReferenceCell<fall_n::geom::SimplexCell<3, 2>>);
static_assert(fall_n::geom::ReferenceCell<fall_n::geom::SpectralCell<4, 4, 4>>);
static_assert(!fall_n::geom::ReferenceCell<Bare>);

// ── mesh: bound cells ────────────────────────────────────────────────────────────────────────────

static_assert(mesh::Manifold<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::Manifold<mesh::Simplex<3, 2, 1>>);
static_assert(!mesh::Manifold<Bare>);
static_assert(mesh::Parametric<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::Parametric<mesh::Serendipity<3, 3, 2>>);
static_assert(!mesh::Parametric<Bare>);
static_assert(mesh::Faceted<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(!mesh::Faceted<Bare>);
static_assert(mesh::FaceTyped<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::FaceTyped<mesh::Serendipity<3, 3, 2>>);
static_assert(mesh::FaceTyped<mesh::Simplex<3, 2, 1>>);
static_assert(mesh::FaceTyped<mesh::Spectral<3, 4, 4>>);
static_assert(!mesh::FaceTyped<mesh::Lagrange<3, 2>>); // the faces of a line are points
static_assert(!mesh::FaceTyped<mesh::Spectral<3, 4>>);
static_assert(mesh::Latticed<mesh::Lagrange<3, 2, 3>>);
static_assert(mesh::Latticed<mesh::Spectral<3, 4, 4, 4>>);
static_assert(!mesh::Latticed<mesh::Serendipity<3, 3, 2>>);
static_assert(!mesh::Latticed<mesh::Simplex<3, 2, 1>>);
static_assert(mesh::BoxCell<mesh::Lagrange<3, 3, 3, 3>>);
static_assert(mesh::BoxCell<mesh::Spectral<3, 5, 5, 5>>);
static_assert(!mesh::BoxCell<mesh::Spectral<3, 5, 5, 4>>);
static_assert(!mesh::BoxCell<mesh::Serendipity<3, 3, 2>>);
static_assert(!mesh::BoxCell<mesh::Lagrange<3, 2, 2>>);
static_assert(mesh::BasisMapped<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::BasisMapped<mesh::Serendipity<3, 3, 2>>);
static_assert(mesh::BasisMapped<mesh::Simplex<3, 2, 1>>);
static_assert(mesh::BasisMapped<mesh::Spectral<3, 4, 4, 4>>);
static_assert(!mesh::BasisMapped<Bare>);
static_assert(mesh::detail::SerendipityFamily<mesh::Serendipity<3, 3, 2>>);
static_assert(!mesh::detail::SerendipityFamily<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::detail::SimplexFamily<mesh::Simplex<3, 2, 1>>);
static_assert(!mesh::detail::SimplexFamily<mesh::Lagrange<3, 2, 2, 2>>);

// The formulations of the library read a point through its gradients and through its cell.
static_assert(fall_n::kin::GradientFormulation<fall_n::kin::SmallStrain>);
static_assert(!fall_n::kin::GradientFormulation<Bare>);
static_assert(fall_n::kin::CellFormulation<fall_n::kin::SmallStrain>);
static_assert(!fall_n::kin::CellFormulation<Bare>);

// ── mat: laws and points ─────────────────────────────────────────────────────────────────────────

static_assert(mat::LinearizableLaw<LinearizedSpring>);
static_assert(!mat::LinearizableLaw<Bare>);
static_assert(mat::DemandPoints<mat::Block<mat::Uniaxial>>);
static_assert(!mat::DemandPoints<Bare>);
static_assert(mat::detail::NamedCriterion<mat::StrainLimit>);
static_assert(!mat::detail::NamedCriterion<Bare>);
static_assert(mat::FieldWriter<mat::FieldSnapshot>);
static_assert(!mat::FieldWriter<double>);
static_assert(mat::FieldSource<J2::variables_type>);
static_assert(!mat::FieldSource<Bare>);

// Section properties; the elastic sections assert theirs in their headers.
static_assert(!mat::BeamSectionLaw<mat::LinearElastic3D>);
static_assert(mat::ShellSectionLaw<mat::ElasticShellSection>);
static_assert(!mat::ShellSectionLaw<mat::ElasticSection3D>);
static_assert(mat::detail::InertiaY<mat::ElasticSection3D>);
static_assert(!mat::detail::InertiaY<mat::ElasticSection2D>);
static_assert(mat::detail::Inertia<mat::ElasticSection2D>);
static_assert(!mat::detail::Inertia<mat::ElasticSection3D>);
static_assert(mat::detail::InertiaZ<mat::ElasticSection3D>);
static_assert(!mat::detail::InertiaZ<mat::ElasticSection2D>);
static_assert(!mat::detail::TorsionConstant<mat::ElasticSection2D>);
static_assert(!mat::detail::ShearCorrectionY<mat::ElasticShellSection>);
static_assert(!mat::detail::ShearCorrectionZ<mat::ElasticShellSection>);
static_assert(mat::detail::ShearFactor<mat::ElasticShellSection>);
static_assert(!mat::detail::ShearFactor<mat::ElasticSection3D>);
static_assert(!mat::detail::ShearModulus<Bare>);

// Results of a local solve.
static_assert(mat::ConvergenceReport<mat::PointReport<double>>);
static_assert(!mat::ConvergenceReport<ResidualOnly>);
static_assert(mat::ResidualReport<mat::PointReport<double>>);
static_assert(mat::ResidualReport<ResidualOnly>);
static_assert(!mat::ResidualReport<Bare>);
static_assert(mat::StallReport<mat::PointReport<Eigen::Vector2d>>);
static_assert(!mat::StallReport<ResidualOnly>);
static_assert(mat::IterationReport<mat::PointReport<double>>);
static_assert(!mat::IterationReport<ResidualOnly>);

// Damage drivers: PositiveStrainNorm reads a six-component strain and a kin::Measures.
static_assert(mat::StrainDamageDriver<mat::PositiveStrainNorm<3>, mat::Strain<6>>);
static_assert(!mat::StrainDamageDriver<mat::PositiveStrainNorm<3>, mat::Strain<3>>);
static_assert(mat::VoigtGradientDriver<mat::PositiveStrainNorm<3>, mat::Strain<6>>);
static_assert(mat::VoigtGradientDriver<mat::PositiveStrainNorm<3>, fall_n::kin::Measures<3>>);
static_assert(!mat::VoigtGradientDriver<Bare, fall_n::kin::Measures<3>>);
static_assert(mat::TensorGradientDriver<mat::PositiveStrainNorm<3>, fall_n::kin::Measures<3>>);
static_assert(!mat::TensorGradientDriver<Bare, fall_n::kin::Measures<3>>);

// Strain setters of make_strain.
static_assert(mat::ScalarSettable<mat::Strain<1>>);
static_assert(!mat::ScalarSettable<mat::Strain<6>>);
static_assert(mat::StrainSettable<mat::Strain<6>>);
static_assert(!mat::StrainSettable<Bare>);
static_assert(mat::ComponentSettable<mat::Strain<6>>);
static_assert(!mat::ComponentSettable<Bare>);

// Local problems: the consistency problem scales its residual by σ_y and keeps Δγ ≥ 0.
static_assert(mat::ScaledProblem<mat::ConsistencyProblem<>, J2, mat::ConsistencyContext<J2>>);
static_assert(!mat::ScaledProblem<mat::DamageProblem, J2, mat::ConsistencyContext<J2>>);
static_assert(mat::ProjectedProblem<mat::ConsistencyProblem<>, double>);
static_assert(!mat::ProjectedProblem<mat::ConsistencyProblem<>, Eigen::Vector2d>);

static_assert(mat::ContinuumProblem<mat::DamageProblem, Damage>);
static_assert(!mat::ContinuumProblem<mat::ConsistencyProblem<>, J2>);
static_assert(mat::ProblemSolver<mat::Newton<>, mat::DamageProblem, Damage, DamageContext>);
static_assert(!mat::ProblemSolver<Bare, mat::DamageProblem, Damage, DamageContext>);
static_assert(mat::detail::Scalar<const double&>);
static_assert(!mat::detail::Scalar<Eigen::Vector2d>);

// The damage term of the tangent needs the derivatives of the driver and of the evolution.
static_assert(mat::SmoothDamageDriver<mat::PositiveStrainNorm<3>, 3>);
static_assert(!mat::SmoothDamageDriver<RoughDriver, 3>);
static_assert(mat::SmoothEvolution<mat::ExponentialDamage>);
static_assert(!mat::SmoothEvolution<RoughEvolution>);

static_assert(mat::detail::HasBackstress<ShiftedState>);
static_assert(!mat::detail::HasBackstress<mat::IsotropicVariables>);

static_assert(mat::TolerantReturn<mat::NewtonReturn<>, J2>);
static_assert(!mat::TolerantReturn<mat::RadialReturn, J2>);

static_assert(mat::EquivalentPlasticStrain<J2::variables_type>);
static_assert(!mat::EquivalentPlasticStrain<mat::Strain<6>>);

// ── elem: element capabilities ───────────────────────────────────────────────────────────────────

static_assert(elem::Dimensional<Truss3>);
static_assert(!elem::Dimensional<Bare>);
static_assert(elem::detail::SpaceDimensional<SolidElement>);
static_assert(!elem::detail::SpaceDimensional<Bare>);

static_assert(fall_n::elem::KernelEvaluating<SolidElement>);
static_assert(!fall_n::elem::KernelEvaluating<Bare>);
static_assert(elem::Gathering<SolidElement>);
static_assert(elem::Gathering<const Beam3>);
static_assert(!elem::Gathering<Bare>);
static_assert(fall_n::elem::ForceEvaluating<SolidElement>);
static_assert(!fall_n::elem::ForceEvaluating<Bare>);
static_assert(fall_n::elem::TangentEvaluating<SolidElement>);
static_assert(!fall_n::elem::TangentEvaluating<Bare>);
static_assert(elem::DofIndexed<SolidElement>);
static_assert(!elem::DofIndexed<Bare>);
static_assert(elem::HistoryTaking<SolidElement>);
static_assert(elem::HistoryTaking<Beam3>);
static_assert(elem::HistoryTaking<fall_n::Element<3>>);
static_assert(!elem::HistoryTaking<Bare>);
// The handle and a reference of a closed list give an element back by its type.
static_assert(elem::detail::Unwrapping<fall_n::Element<3>, SolidElement>);
static_assert(elem::detail::Unwrapping<elem::ElementRef<SolidElement, Beam3>, Beam3>);
static_assert(!elem::detail::Unwrapping<SolidElement, SolidElement>);

static_assert(elem::Inertial<const SolidElement>);
static_assert(!elem::Inertial<const Bare>);
static_assert(elem::DensitySettable<SolidElement>);
static_assert(!elem::DensitySettable<const SolidElement>);
static_assert(elem::MassAssembling<SolidElement>);
static_assert(elem::GeometricAssembling<SolidElement>);
static_assert(!elem::MassAssembling<Bare>);
static_assert(!elem::GeometricAssembling<Bare>);
static_assert(elem::BodyLoadable<SolidElement>);
static_assert(!elem::BodyLoadable<Bare>);
static_assert(elem::LumpingSettable<elem::TimoshenkoBeam<3>>);
static_assert(!elem::LumpingSettable<Bare>);
static_assert(elem::LumpingReadable<const elem::TimoshenkoBeam<3>>);
static_assert(!elem::LumpingReadable<const Bare>);
static_assert(elem::InertiaSettable<elem::TimoshenkoBeam<3>>);
static_assert(!elem::InertiaSettable<SolidElement>);

static_assert(elem::FieldReporting<const SolidElement>);
static_assert(!elem::FieldReporting<const Bare>);
static_assert(elem::MaterialPointed<const SolidElement>);
static_assert(!elem::MaterialPointed<const fall_n::Element<3>>);
static_assert(elem::DisplacementPointed<const SolidElement>);
static_assert(!elem::DisplacementPointed<const fall_n::Element<3>>);
static_assert(elem::CellBound<const SolidElement>);
static_assert(!elem::CellBound<const fall_n::Element<3>>);
static_assert(
    elem::StressReporting<const elem::Continuum<mat::Solid3D, fall_n::kin::UpdatedLagrangian>>);
static_assert(elem::StressReporting<const SolidElement>);
static_assert(!elem::StressReporting<const fall_n::Element<3>>);
static_assert(elem::Sectioned<const Beam3>);
static_assert(elem::Sectioned<const elem::TimoshenkoBeam<3>>);
static_assert(elem::HostedSectioned<const elem::TimoshenkoBeam<3>>);
static_assert(elem::HostedSectioned<const Beam3>);
static_assert(elem::HostedSectioned<const Shell>);
static_assert(!elem::HostedSectioned<const SolidElement>);
static_assert(!elem::Sectioned<const SolidElement>);
static_assert(elem::SectionReporting<const fall_n::Element<3>>);
static_assert(!elem::SectionReporting<const SolidElement>);
static_assert(elem::detail::SnapshotReporting<const fall_n::Element<3>>);
static_assert(!elem::detail::SnapshotReporting<const SolidElement>);

// A finite element is a residual term bound to a cell. The type-erased handle of an element is
// a residual term too, and the handle of a term is no finite element.
static_assert(elem::ResidualTerm<SolidElement>);
static_assert(elem::ResidualTerm<Truss3>);
static_assert(elem::ResidualTerm<Beam3>);
static_assert(elem::ResidualTerm<Shell>);
static_assert(elem::ResidualTerm<fall_n::Element<3>>);
static_assert(elem::ResidualTerm<elem::Term>);
static_assert(!elem::ResidualTerm<Bare>);
// The penalty ties are residual terms without a cell. They model the concept by their members
// alone: rc stands below elem and names no header of it.
static_assert(elem::ResidualTerm<fall_n::rc::RebarTie>);
static_assert(elem::ResidualTerm<fall_n::rc::DofTie>);
static_assert(elem::ResidualTerm<fall_n::xfem::EnrichedRebarTie>);
// A tie reads the indices of its unknowns from the map of the model. The operation is optional.
static_assert(elem::DofIndexing<fall_n::rc::RebarTie>);
static_assert(elem::DofIndexing<fall_n::rc::DofTie>);
static_assert(elem::DofIndexing<fall_n::xfem::EnrichedRebarTie>);
static_assert(elem::DofIndexing<elem::Term>);
static_assert(!elem::DofIndexing<Bare>);
// A tie lists the unknowns that each of its couplings relates, for the pattern of the matrix.
static_assert(elem::DofCoupling<fall_n::rc::RebarTie>);
static_assert(elem::DofCoupling<fall_n::rc::DofTie>);
static_assert(elem::DofCoupling<fall_n::xfem::EnrichedRebarTie>);
static_assert(elem::DofCoupling<elem::Term>);
static_assert(!elem::DofCoupling<Bare>);
static_assert(!fall_n::FiniteElement<fall_n::rc::RebarTie>);
// The fields of unknowns: a type with a name and a positive number of components.
struct NamelessField {
    static constexpr std::size_t num_components = 1;
};
struct EmptyField {
    static constexpr std::string_view name = "empty";
    static constexpr std::size_t num_components = 0;
};
struct PlainField {
    static constexpr std::string_view name = "plain";
    static constexpr std::size_t num_components = 1;
};
static_assert(fall_n::mesh::Field<elem::Displacement<2>>);
static_assert(fall_n::mesh::Field<elem::Rotation<3>>);
static_assert(fall_n::mesh::Field<fall_n::xfem::EnrichedDisplacement<3>>);
static_assert(!fall_n::mesh::Field<NamelessField>);
static_assert(!fall_n::mesh::Field<EmptyField>);
static_assert(fall_n::mesh::Field<PlainField>);
static_assert(fall_n::mesh::detail::OrderedField<elem::Rotation<3>>);
static_assert(!fall_n::mesh::detail::OrderedField<PlainField>);
static_assert(fall_n::mesh::field_order<elem::Rotation<3>>() <
              fall_n::mesh::field_order<PlainField>());
static_assert(fall_n::mesh::field_order<elem::Displacement<3>>() <
              fall_n::mesh::field_order<elem::Rotation<3>>());
static_assert(fall_n::mesh::field_order<elem::Rotation<3>>() <
              fall_n::mesh::field_order<fall_n::xfem::EnrichedDisplacement<3>>());
static_assert(fall_n::FiniteElement<SolidElement>);
static_assert(fall_n::FiniteElement<fall_n::Element<3>>);
static_assert(!fall_n::FiniteElement<elem::Term>);

// The demand of the points of an element: through its set of points, or forwarded by the
// element itself. Typed points without a criterion give none.
using TypedSolid =
    elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain, mat::PointBlock<mat::LinearElastic3D>>;
static_assert(elem::detail::DemandHosting<const SolidElement>);
static_assert(!elem::detail::DemandHosting<const TypedSolid>);
static_assert(!elem::detail::DemandHosting<const fall_n::Element<3>>);
static_assert(elem::detail::DemandForwarding<const fall_n::Element<3>>);
static_assert(!elem::detail::DemandForwarding<const SolidElement>);
static_assert(elem::DemandReporting<const SolidElement>);
static_assert(elem::DemandReporting<const Truss3>);
static_assert(elem::DemandReporting<const Beam3>);
static_assert(elem::DemandReporting<const Shell>);
static_assert(elem::DemandReporting<const fall_n::Element<3>>);
static_assert(!elem::DemandReporting<const TypedSolid>);

// A criterion of one element type: its evaluate takes that type itself, so a criterion of the
// FailureCriterion interface is no criterion of a continuum element.
static_assert(solve::ElementCriterion<solve::FailureCriterion, fall_n::Element<3>>);
static_assert(solve::ElementCriterion<solve::PointDemand, fall_n::Element<3>>);
static_assert(solve::ElementCriterion<solve::PointDemand, SolidElement>);
static_assert(solve::ElementCriterion<solve::PointDemand, fall_n::Element<2>>);
static_assert(!solve::ElementCriterion<solve::PointDemand, TypedSolid>);
static_assert(solve::ElementCriterion<solve::CustomCriterion, fall_n::Element<3>>);
static_assert(!solve::ElementCriterion<solve::CustomCriterion, fall_n::Element<2>>);
static_assert(!solve::ElementCriterion<solve::CustomCriterion, SolidElement>);
static_assert(!solve::ElementCriterion<Bare, SolidElement>);

// The capabilities of a discrete problem, one concept per operation. A problem offers the ones
// whose members it has, and an analysis asks only for the ones it uses.
struct StaticProblem {
    using checkpoint_type = int;
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const;
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const;
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r);
    void assemble_K_T(fall_n::petsc::Unknowns u, Mat K);
    void set_trial(fall_n::petsc::Unknowns u);
    void commit(fall_n::petsc::Unknowns u);
    void revert();
    void unknowns(fall_n::petsc::Unknowns u) const;
    [[nodiscard]] checkpoint_type checkpoint() const;
    void restore(const checkpoint_type& kept);
    void set_load_factor(double lambda);
    [[nodiscard]] double load_factor() const;
    [[nodiscard]] double trial_load_factor() const;
    void reference_force(fall_n::petsc::Unknowns f) const;
};
struct InertialProblem {
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const;
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const;
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r);
    void assemble_K(Mat K);
    void assemble_M(Mat M);
    void lumped_mass(fall_n::petsc::Unknowns m);
    void assemble_C(Mat C);
    void assemble_K_sigma(fall_n::petsc::Unknowns u, Mat K);
    void set_trial(fall_n::petsc::Unknowns u);
    void commit(fall_n::petsc::Unknowns u);
    void revert();
    void unknowns(fall_n::petsc::Unknowns u) const;
    void set_time(double t);
    void initial_state(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns v);
    void setup();
    [[nodiscard]] DM dm() const;
    [[nodiscard]] MPI_Comm comm() const;
    [[nodiscard]] bool has_damping() const;
    [[nodiscard]] bool offers(solve::Capability capability) const;
};
/// A problem that commits and reverts and does not report its accepted state: the state in
/// two slots asks for the four operations.
struct HalfState {
    void commit(fall_n::petsc::Unknowns u);
    void revert();
};
static_assert(solve::ResidualAssembling<StaticProblem>);
static_assert(solve::TangentAssembling<StaticProblem>);
static_assert(solve::HistoryCommitting<StaticProblem>);
static_assert(solve::StateCheckpointing<StaticProblem>);
static_assert(solve::LoadScalable<StaticProblem>);
static_assert(!solve::StiffnessAssembling<StaticProblem>);
static_assert(!solve::MassAssembling<StaticProblem>);
static_assert(!solve::MassLumping<StaticProblem>);
static_assert(!solve::DampingAssembling<StaticProblem>);
static_assert(!solve::GeometricAssembling<StaticProblem>);
static_assert(!solve::TimeDependent<StaticProblem>);
static_assert(!solve::StateInitializing<StaticProblem>);
static_assert(!solve::HistoryCommitting<HalfState>);

// What an analysis treats as optional: the setup, the DM, the damping set at run time and the
// capabilities that a problem of erased type reports.
static_assert(solve::detail::Preparable<InertialProblem>);
static_assert(!solve::detail::Preparable<StaticProblem>);
static_assert(solve::detail::DMHosted<InertialProblem>);
static_assert(!solve::detail::DMHosted<StaticProblem>);
static_assert(fall_n::mesh::detail::NodeHosting<SolidModel>);
static_assert(!fall_n::mesh::detail::NodeHosting<StaticProblem>);
static_assert(solve::detail::ElementNumbering<SolidModel>);
static_assert(!solve::detail::ElementNumbering<StaticProblem>);
static_assert(solve::detail::CommHosted<InertialProblem>);
static_assert(!solve::detail::CommHosted<StaticProblem>);
static_assert(solve::detail::Damped<InertialProblem>);
static_assert(!solve::detail::Damped<StaticProblem>);
static_assert(solve::detail::DampingReporting<InertialProblem>);
static_assert(!solve::detail::DampingReporting<StaticProblem>);
static_assert(solve::detail::CapabilityReporting<InertialProblem>);
static_assert(!solve::detail::CapabilityReporting<StaticProblem>);
static_assert(solve::StateInitializing<InertialProblem>);
static_assert(solve::detail::LoadReporting<SolidModel>);
static_assert(solve::RigidMoving<SolidModel>);
static_assert(solve::detail::StepTimed<SolidModel>);
static_assert(!solve::detail::StepTimed<InertialProblem>);
static_assert(!solve::RigidMoving<StaticProblem>);
static_assert(solve::RigidMotionListing<SolidModel>);
static_assert(!solve::RigidMotionListing<StaticProblem>);
static_assert(!solve::detail::LoadReporting<StaticProblem>);

static_assert(solve::ResidualAssembling<InertialProblem>);
static_assert(solve::StiffnessAssembling<InertialProblem>);
static_assert(solve::MassAssembling<InertialProblem>);
static_assert(solve::MassLumping<InertialProblem>);
static_assert(solve::DampingAssembling<InertialProblem>);
static_assert(solve::GeometricAssembling<InertialProblem>);
static_assert(solve::HistoryCommitting<InertialProblem>);
static_assert(solve::TimeDependent<InertialProblem>);
static_assert(!solve::TangentAssembling<InertialProblem>);
static_assert(!solve::StateCheckpointing<InertialProblem>);
static_assert(!solve::LoadScalable<InertialProblem>);

static_assert(!solve::ResidualAssembling<Bare>);
static_assert(!solve::TangentAssembling<Bare>);
static_assert(!solve::StiffnessAssembling<Bare>);
static_assert(!solve::MassAssembling<Bare>);
static_assert(!solve::MassLumping<Bare>);
static_assert(!solve::DampingAssembling<Bare>);
static_assert(!solve::GeometricAssembling<Bare>);
static_assert(!solve::HistoryCommitting<Bare>);
static_assert(!solve::StateCheckpointing<Bare>);
static_assert(!solve::LoadScalable<Bare>);
static_assert(!solve::TimeDependent<Bare>);
static_assert(!solve::StateInitializing<Bare>);

// A model offers the operators of a static problem: the linear stiffness, the mass, the
// residual and the tangent at its load factor, and the commit and the checkpoint of its state.
static_assert(solve::ResidualAssembling<SolidModel>);
static_assert(solve::TangentAssembling<SolidModel>);
static_assert(solve::LoadScalable<SolidModel>);
static_assert(solve::ResidualAssembling<fall_n::FrameModel<3>>);
static_assert(solve::TangentAssembling<fall_n::FrameModel<3>>);
static_assert(solve::LoadScalable<fall_n::FrameModel<3>>);
// Its actions in time, its damping in the two forms and its base excitations.
static_assert(solve::TimeDependent<SolidModel>);
static_assert(solve::DampingAssembling<SolidModel>);
static_assert(solve::OperatorDamped<SolidModel>);
static_assert(solve::MassExcited<SolidModel>);
static_assert(solve::OperatorDamped<fall_n::FrameModel<3>>);
static_assert(solve::MassExcited<fall_n::FrameModel<3>>);
// A problem that builds its damping by itself offers one form and not the other.
static_assert(solve::DampingAssembling<InertialProblem>);
static_assert(!solve::OperatorDamped<InertialProblem>);
static_assert(!solve::MassExcited<InertialProblem>);
// A model has load cases with a name, which the default load control moves all together. A
// problem with one load factor does not.
static_assert(solve::detail::CaseLoaded<SolidModel>);
static_assert(solve::detail::CaseLoaded<fall_n::FrameModel<3>>);
static_assert(!solve::detail::CaseLoaded<StaticProblem>);
static_assert(!solve::detail::CaseLoaded<Bare>);
static_assert(!solve::OperatorDamped<Bare>);
static_assert(!solve::MassExcited<Bare>);
static_assert(solve::StiffnessAssembling<SolidModel>);
static_assert(solve::MassAssembling<SolidModel>);
static_assert(solve::HistoryCommitting<SolidModel>);
static_assert(solve::StateCheckpointing<SolidModel>);
static_assert(solve::StiffnessAssembling<fall_n::FrameModel<3>>);
static_assert(solve::MassAssembling<fall_n::FrameModel<3>>);
static_assert(solve::HistoryCommitting<fall_n::FrameModel<3>>);
static_assert(solve::StateCheckpointing<fall_n::FrameModel<3>>);
// An arc-length analysis takes a problem with a tangent, a checkpoint and a load factor.
template <typename P>
inline constexpr bool has_path_v = requires { typename solve::ArcLength<P>; };
static_assert(has_path_v<StaticProblem>);
static_assert(has_path_v<SolidModel>);
static_assert(has_path_v<fall_n::FrameModel<3>>);
static_assert(!has_path_v<InertialProblem>);
static_assert(!has_path_v<Bare>);
static_assert(solve::detail::InterfaceCriterion<solve::PointDemand, fall_n::Element<3>>);
static_assert(!solve::detail::InterfaceCriterion<solve::PointDemand, SolidElement>);
static_assert(!solve::detail::InterfaceCriterion<solve::PointDemand, fall_n::Element<2>>);
static_assert(!solve::detail::InterfaceCriterion<Bare, fall_n::Element<3>>);
static_assert(elem::DisplacementSource<const Beam3, double>);
static_assert(elem::DisplacementSource<const Shell, std::array<double, 2>>);
static_assert(!elem::DisplacementSource<const Shell, double>);
static_assert(elem::Grouped<SolidElement>);
static_assert(!elem::Grouped<Bare>);

// ── solve: step-size interface and backends ──────────────────────────────────────────────────────

static_assert(solve::StepSizeReadable<FrameSolver>);
static_assert(solve::StepSizeReadable<DynamicSolver>);
static_assert(!solve::StepSizeReadable<Bare>);
static_assert(solve::StepSizeSettable<FrameSolver>);
static_assert(!solve::StepSizeSettable<Bare>);
static_assert(solve::StepSizeControllable<FrameSolver>);
static_assert(solve::StepSizeControllable<DynamicSolver>);
static_assert(!solve::StepSizeControllable<Bare>);

// The energy adapter adds the incremental potential to the backend of a nonlinear analysis.
static_assert(solve::EnergyBackend<solve::EnergyAdapter<fall_n::NonlinearAnalysis<SolidModel>>>);
static_assert(!solve::EnergyBackend<solve::AnalysisAdapter<fall_n::NonlinearAnalysis<SolidModel>>>);

// ── fe2: macro solver, bridge and local models ───────────────────────────────────────────────────

// The static macro solver reports its Newton iteration; the dynamic one counts its steps and
// can silence its observers.
static_assert(fe2::ReasonReporting<FrameSolver>);
static_assert(!fe2::ReasonReporting<DynamicSolver>);
static_assert(fe2::IterationReporting<FrameSolver>);
static_assert(!fe2::IterationReporting<DynamicSolver>);
static_assert(fe2::ResidualReporting<FrameSolver>);
static_assert(!fe2::ResidualReporting<DynamicSolver>);
static_assert(fe2::StepCounting<FrameSolver>);
static_assert(fe2::StepCounting<DynamicSolver>);
static_assert(!fe2::StepCounting<Bare>);
static_assert(fe2::Silenceable<DynamicSolver>);
static_assert(fe2::Silenceable<FrameSolver>);
static_assert(!fe2::Silenceable<Bare>);

static_assert(fe2::ProfileBridge<FrameBridge>);
static_assert(!fe2::ProfileBridge<Bare>);

// A beam whose section keeps its own law for part of an imposed response.
static_assert(fe2::LawSharing<Beam3>);
static_assert(fe2::LawSharing<elem::TimoshenkoBeam<3>>);
static_assert(!fe2::LawSharing<Truss3>);

// The executor that divides the sites among ranks says which rank has each one.
static_assert(fe2::SiteOwning<fe2::RankExecutor>);
static_assert(!fe2::SiteOwning<fe2::SerialExecutor>);
static_assert(!fe2::SiteOwning<fe2::OpenMPExecutor>);

static_assert(fe2::MacroAware<ConjugateLocal>);
static_assert(!fe2::MacroAware<ContinuumLocal>);
static_assert(fe2::GuessKeeping<ContinuumLocal>);
static_assert(fe2::GuessKeeping<ConjugateLocal>);
static_assert(fe2::GuessKeeping<fe2::LocalVariant>);
static_assert(!fe2::GuessKeeping<fe2::XfemLocal>);
static_assert(!fe2::GuessKeeping<fe2::AffineLocal>);
static_assert(fe2::TangentSelectable<ContinuumLocal>);
static_assert(fe2::TangentSelectable<ConjugateLocal>);
static_assert(!fe2::TangentSelectable<Bare>);
static_assert(fe2::FdTangentSettable<fe2::XfemLocal>);
static_assert(!fe2::FdTangentSettable<ContinuumLocal>);
static_assert(fe2::LayerDriven<ContinuumLocal>);
static_assert(!fe2::LayerDriven<fe2::XfemLocal>);

static_assert(!fe2::Sampling<const ContinuumLocal>);
static_assert(!fe2::SampleCommitting<const ContinuumLocal>);
static_assert(!fe2::Patched<const ContinuumLocal>);
static_assert(!fe2::TransitionReporting<const ContinuumLocal>);
static_assert(!fe2::PlaneRecording<const ContinuumLocal>);
static_assert(!fe2::VolumeWriting<const ContinuumLocal>);
static_assert(!fe2::PlaneCounting<const ContinuumLocal>);
static_assert(!fe2::PlaneTracking<const ContinuumLocal>);
static_assert(fe2::TrialCrackReporting<const ContinuumLocal>);
static_assert(!fe2::TrialCrackReporting<const fe2::XfemLocal>);
static_assert(!fall_n::fe2::OutputRootSettable<ContinuumLocal>);
static_assert(fall_n::fe2::OutputSettable<ContinuumLocal>);
static_assert(fall_n::fe2::OutputSettable<fe2::XfemLocal>);
static_assert(!fall_n::fe2::OutputSettable<Bare>);

// The reads that a set of points may offer beyond mat::MaterialPoints, and the other members
// that select a branch of the library. A typed set shows its variables by type and the erased
// one does not; a closure without shear has nothing to describe.
using TypedPoints = mat::PointBlock<mat::MenegottoPinto>;
using ErasedPoints = mat::Block<mat::Uniaxial>;
using SectionStrain = mat::Timoshenko3D::strain_type;
static_assert(mat::detail::SectionSnapshots<mat::Block<mat::Timoshenko3D>, SectionStrain>);
static_assert(!mat::detail::SectionSnapshots<Bare, SectionStrain>);
static_assert(mat::detail::PointTangents<ErasedPoints>);
static_assert(!mat::detail::PointTangents<Bare>);
static_assert(mat::detail::NamedFields<ErasedPoints>);
static_assert(!mat::detail::NamedFields<Bare>);
static_assert(mat::detail::TakesVariables<TypedPoints>);
static_assert(!mat::detail::TakesVariables<Bare>);
static_assert(mat::detail::TellsMemory<TypedPoints>);
static_assert(!mat::detail::TellsMemory<Bare>);
static_assert(mat::detail::TellsPromotion<TypedPoints>);
static_assert(!mat::detail::TellsPromotion<Bare>);
static_assert(mat::detail::PromotesTrials<TypedPoints>);
static_assert(!mat::detail::PromotesTrials<Bare>);
static_assert(mat::detail::ShowsVariables<TypedPoints>);
static_assert(!mat::detail::ShowsVariables<ErasedPoints>);
static_assert(mat::detail::PromotingStorage<TypedPoints::storage_type>);
static_assert(!mat::detail::PromotingStorage<Bare>);
static_assert(mat::detail::HistoryKeeping<TypedPoints>);
static_assert(mat::detail::HistoryKeeping<ErasedPoints>);
static_assert(!mat::detail::HistoryKeeping<Bare>);
static_assert(mat::Archivable<mat::MenegottoPintoVariables>);
static_assert(!mat::Archivable<std::string>);
static_assert(mat::Serializable<mat::MenegottoPintoVariables>);
static_assert(!mat::Serializable<std::string>);
static_assert(mat::detail::ListsVariables<mat::PlasticVariables<6, double>>);
static_assert(!mat::detail::ListsVariables<Bare>);
static_assert(mat::detail::FixedMatrix<Eigen::Vector3d>);
static_assert(!mat::detail::FixedMatrix<Eigen::VectorXd>);
static_assert(mat::detail::StdArray<std::array<double, 3>>);
static_assert(!mat::detail::StdArray<Bare>);

// The state of an element or a term as one value, and the checkpoints that go to a restart file.
struct ConstListed {
    double memory{0.0};
    template <class Visitor>
    void each_variable(Visitor&& visit) const
    {
        visit(memory);
    }
};
static_assert(elem::StateListing<SolidElement>);
static_assert(!elem::StateListing<Bare>);
static_assert(elem::StateSaving<fall_n::Element<3>>);
static_assert(!elem::StateSaving<SolidElement>);
static_assert(elem::StateLoading<elem::Term>);
static_assert(!elem::StateLoading<SolidElement>);
static_assert(elem::detail::ListsConst<ConstListed>);
static_assert(!elem::detail::ListsConst<SolidElement>);
static_assert(elem::detail::Reverting<SolidElement>);
static_assert(!elem::detail::Reverting<Bare>);
static_assert(solve::ArchivableCheckpoint<SolidModel::checkpoint_type>);
static_assert(!solve::ArchivableCheckpoint<fe2::XfemLocal::checkpoint_type>);
static_assert(solve::StateArchiving<SolidModel>);
static_assert(solve::StateArchiving<ContinuumLocal>);
static_assert(solve::StateArchiving<ConjugateLocal>);
static_assert(solve::StateArchiving<fe2::LocalVariant>);
static_assert(!solve::StateArchiving<fe2::XfemLocal>);
static_assert(mat::detail::MakesLoosePoints<mat::LawMaterial<mat::MenegottoPinto>>);
static_assert(!mat::detail::MakesLoosePoints<Bare>);
static_assert(mat::detail::GivesVirginTangent<mat::LawMaterial<mat::MenegottoPinto>>);
static_assert(!mat::detail::GivesVirginTangent<Bare>);
static_assert(mat::detail::ReportsAcceptance<Verdict>);
static_assert(!mat::detail::ReportsAcceptance<Bare>);
static_assert(mat::detail::DescribingClosure<mat::ShearTorsion>);
static_assert(!mat::detail::DescribingClosure<mat::NoClosure>);
static_assert(mat::detail::SampledFamily<mat::detail::FamilyData<mat::AxialFibers>,
                                         mat::detail::FamilyPoints<mat::AxialFibers>>);
static_assert(!mat::detail::SampledFamily<Bare, Bare>);
static_assert(mat::detail::StrainCommitting<mat::MaterialPoint<mat::Uniaxial>, mat::Strain<1>>);
static_assert(!mat::detail::StrainCommitting<Bare, mat::Strain<1>>);
static_assert(mat::detail::WritesFields<mat::MaterialPoint<mat::Uniaxial>>);
static_assert(!mat::detail::WritesFields<Bare>);
static_assert(elem::detail::StrainSectioned<Beam3, Eigen::Vector<double, 12>>);
static_assert(!elem::detail::StrainSectioned<Bare, Eigen::Vector<double, 12>>);

TEST_CASE("the capability concepts hold at compile time")
{
    // The checks of this unit are the static assertions above; reaching here means they hold.
    CHECK(fall_n::elem::KernelEvaluating<SolidElement>);
}
