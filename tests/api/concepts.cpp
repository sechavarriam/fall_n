// Positive and negative cases of the named capability concepts: every concept that the library
// tests in an `if constexpr` holds for a representative model and fails for a type without the
// member. A rename of a member then fails here at compile time instead of switching a branch
// off. Non-template models assert their concepts at the end of their own headers; this file
// covers the templates at representative instantiations, and mocks where the library has no
// model.

#include <array>

#include <petsc.h>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Element.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Capabilities.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/fe2/XfemLocal.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/ReturnMapping.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/solve/EnergyMinimizer.hh>
#include <fall_n/solve/RegularizedNewton.hh>
#include <fall_n/solve/Steppable.hh>

namespace {

namespace elem = fall_n::elem;
namespace fe2 = fall_n::fe2;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace solve = fall_n::solve;

/// A type with no member at all: the negative case of every capability.
struct Bare {};

// ── Mocks for capabilities that no library type offers ───────────────────────────────────────────

/// Law that returns its internal variables to a given α.
struct RevertingLaw {
    void revert(double& alpha);
};

/// Instance of a RevertingLaw that stores α.
struct SiteWithRevert {
    RevertingLaw& law();
    double& algorithmic_state();
};

/// Local solve result with a residual norm only.
struct ResidualOnly {
    double residual_norm{0.0};
};

using SolidElement = elem::Continuum<mat::Solid3D>;
using Truss3 = elem::Truss<3, 2>;
using Beam3 = elem::Beam<mat::Timoshenko3D, 3>;
using Shell = elem::MITC4<>;
using SolidModel = fall_n::Model<SolidElement>;

using Solid = mat::Instance<mat::LinearElastic3D>;
using Section3 = mat::Instance<mat::ElasticSection3D>;
using Steel = mat::Instance<mat::MenegottoPinto>;
using Fibers = mat::FiberSection<mat::Timoshenko3D>;
using J2 = mat::J2Plasticity<mat::Solid3D>;

using FrameBeam = elem::Beam<mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;
using FrameSolver = fall_n::NonlinearAnalysis<fall_n::FrameModel>;
using DynamicSolver = fall_n::DynamicAnalysis<SolidModel>;
using FrameBridge = fe2::BeamBridge<fall_n::FrameModel, FrameBeam>;
using ContinuumLocal = fe2::ContinuumLocal<fall_n::kin::SmallStrain>;
using ConjugateLocal = fe2::ConjugateLocal<ContinuumLocal>;

}  // namespace

// ── mesh: bound cells ────────────────────────────────────────────────────────────────────────────

static_assert(mesh::Manifold<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::Manifold<mesh::Simplex<3, 2, 1>>);
static_assert(!mesh::Manifold<Bare>);
static_assert(mesh::Parametric<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(mesh::Parametric<mesh::Serendipity<3, 3, 2>>);
static_assert(!mesh::Parametric<Bare>);
static_assert(mesh::Faceted<mesh::Lagrange<3, 2, 2, 2>>);
static_assert(!mesh::Faceted<Bare>);

// ── mat: laws and instances ──────────────────────────────────────────────────────────────────────

static_assert(mat::Stateful<const mat::MenegottoPinto>);
static_assert(mat::Stateful<const Steel>);
static_assert(!mat::Stateful<const mat::LinearElastic3D>);

static_assert(mat::Committing<mat::MenegottoPinto, mat::MenegottoPinto::strain_type>);
static_assert(mat::Committing<Steel, Steel::strain_type>);
static_assert(!mat::Committing<mat::LinearElastic3D, mat::Strain<6>>);

static_assert(mat::InitialTangentLaw<Fibers>);
static_assert(!mat::InitialTangentLaw<mat::LinearElastic3D>);

static_assert(mat::CommittableStorage<mat::TrialStrain<mat::Strain<6>>>);
static_assert(!mat::CommittableStorage<mat::LastStrain<mat::Strain<6>>>);
static_assert(mat::RevertibleStorage<mat::TrialStrain<mat::Strain<6>>>);
static_assert(!mat::RevertibleStorage<mat::LastStrain<mat::Strain<6>>>);

// The stress updates read a kin::Measures only for a continuum instance.
static_assert(mat::KinematicStress<mat::ElasticUpdate, Solid, 3>);
static_assert(!mat::KinematicStress<mat::ElasticUpdate, Section3, 3>);
static_assert(mat::KinematicTangent<mat::ElasticUpdate, Solid, 3>);
static_assert(!mat::KinematicTangent<mat::ElasticUpdate, Section3, 3>);
static_assert(mat::KinematicCommit<mat::ElasticUpdate, Solid, 3>);
static_assert(!mat::KinematicCommit<mat::ElasticUpdate, Section3, 3>);

static_assert(mat::RevertingSite<SiteWithRevert>);
static_assert(!mat::RevertingSite<Steel>);

// Section properties; the elastic sections assert theirs in their headers.
static_assert(mat::BeamSectionLaw<Fibers>);
static_assert(!mat::BeamSectionLaw<mat::LinearElastic3D>);
static_assert(mat::ShellSectionLaw<mat::ElasticShellSection>);
static_assert(!mat::ShellSectionLaw<mat::ElasticSection3D>);
static_assert(mat::FiberSampledLaw<Fibers, Fibers::strain_type>);
static_assert(!mat::FiberSampledLaw<mat::ElasticSection3D, mat::ElasticSection3D::strain_type>);
static_assert(mat::detail::InertiaY<mat::ElasticSection3D>);
static_assert(!mat::detail::InertiaY<mat::ElasticSection2D>);
static_assert(mat::detail::Inertia<mat::ElasticSection2D>);
static_assert(!mat::detail::Inertia<mat::ElasticSection3D>);
static_assert(mat::detail::InertiaZ<mat::ElasticSection3D>);
static_assert(!mat::detail::InertiaZ<mat::ElasticSection2D>);
static_assert(mat::detail::TorsionConstant<Fibers>);
static_assert(!mat::detail::TorsionConstant<mat::ElasticSection2D>);
static_assert(mat::detail::ShearCorrectionY<Fibers>);
static_assert(!mat::detail::ShearCorrectionY<mat::ElasticShellSection>);
static_assert(mat::detail::ShearCorrectionZ<Fibers>);
static_assert(!mat::detail::ShearCorrectionZ<mat::ElasticShellSection>);
static_assert(mat::detail::ShearFactor<mat::ElasticShellSection>);
static_assert(!mat::detail::ShearFactor<mat::ElasticSection3D>);
static_assert(mat::detail::ShearModulus<Fibers>);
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

static_assert(mat::TolerantReturn<mat::NewtonReturn<>, J2>);
static_assert(!mat::TolerantReturn<mat::RadialReturn, J2>);

static_assert(mat::EquivalentPlasticStrain<J2::state_type>);
static_assert(!mat::EquivalentPlasticStrain<mat::Strain<6>>);

// ── elem: element capabilities ───────────────────────────────────────────────────────────────────

static_assert(elem::Dimensional<Truss3>);
static_assert(!elem::Dimensional<Bare>);
static_assert(elem::FamilyTagged<SolidElement>);
static_assert(elem::FamilyTagged<Beam3>);
static_assert(elem::FamilyTagged<Shell>);
static_assert(!elem::FamilyTagged<elem::FEM_Element>);

static_assert(elem::LocalKernel<SolidElement>);
static_assert(!elem::LocalKernel<Bare>);
static_assert(elem::Gathering<SolidElement>);
static_assert(elem::Gathering<const Beam3>);
static_assert(!elem::Gathering<Bare>);
static_assert(elem::LocalForce<SolidElement>);
static_assert(!elem::LocalForce<Bare>);
static_assert(elem::LocalTangent<SolidElement>);
static_assert(!elem::LocalTangent<Bare>);
static_assert(elem::DofIndexed<SolidElement>);
static_assert(!elem::DofIndexed<Bare>);

static_assert(elem::Inertial<const SolidElement>);
static_assert(!elem::Inertial<const Bare>);
static_assert(elem::DensitySettable<SolidElement>);
static_assert(!elem::DensitySettable<const SolidElement>);
static_assert(elem::MassAssembling<SolidElement>);
static_assert(!elem::MassAssembling<Bare>);
static_assert(elem::LumpingSettable<elem::TimoshenkoBeam<3>>);
static_assert(!elem::LumpingSettable<Bare>);
static_assert(elem::LumpingReadable<const elem::TimoshenkoBeam<3>>);
static_assert(!elem::LumpingReadable<const Bare>);

static_assert(elem::FieldReporting<const SolidElement>);
static_assert(!elem::FieldReporting<const Bare>);
static_assert(elem::MaterialPointed<const SolidElement>);
static_assert(!elem::MaterialPointed<const elem::FEM_Element>);
static_assert(elem::CellBound<const SolidElement>);
static_assert(!elem::CellBound<const elem::FEM_Element>);
static_assert(elem::StressReporting<const elem::Continuum<mat::Solid3D,
                                                         fall_n::kin::UpdatedLagrangian>>);
static_assert(elem::StressReporting<const SolidElement>);
static_assert(!elem::StressReporting<const elem::FEM_Element>);
static_assert(elem::Sectioned<const Beam3>);
static_assert(!elem::Sectioned<const SolidElement>);
static_assert(elem::SectionReporting<const elem::StructuralElement>);
static_assert(!elem::SectionReporting<const SolidElement>);
static_assert(elem::DisplacementSource<const Beam3, double>);
static_assert(elem::DisplacementSource<const Shell, std::array<double, 2>>);
static_assert(!elem::DisplacementSource<const Shell, double>);
static_assert(elem::Grouped<SolidElement>);
static_assert(!elem::Grouped<Bare>);
static_assert(elem::StrainUpdating<SolidElement, SolidModel>);
static_assert(!elem::StrainUpdating<elem::FEM_Element, fall_n::Model<elem::FEM_Element,
                                                                    mat::Solid3D, 3>>);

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
static_assert(!fe2::Silenceable<FrameSolver>);

static_assert(fe2::ProfileBridge<FrameBridge>);
static_assert(!fe2::ProfileBridge<Bare>);

static_assert(fe2::InstanceTaxonomy<fe2::XfemLocal>);
static_assert(!fe2::InstanceTaxonomy<ContinuumLocal>);
static_assert(fe2::TypeTaxonomy<fe2::XfemLocal>);
static_assert(!fe2::TypeTaxonomy<ContinuumLocal>);

static_assert(fe2::MacroAware<ConjugateLocal>);
static_assert(!fe2::MacroAware<ContinuumLocal>);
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
static_assert(!fe2::VtkRootSettable<ContinuumLocal>);
static_assert(fe2::CrackFilterSettable<ContinuumLocal>);
static_assert(!fe2::CrackFilterSettable<Bare>);
static_assert(fe2::PointFieldSettable<ContinuumLocal>);
static_assert(!fe2::PointFieldSettable<Bare>);
static_assert(fe2::PlacementSettable<ContinuumLocal>);
static_assert(!fe2::PlacementSettable<Bare>);
static_assert(fe2::VolumeFieldSettable<ContinuumLocal>);
static_assert(!fe2::VolumeFieldSettable<Bare>);

TEST_CASE("the capability concepts hold at compile time") {
    // The checks of this unit are the static assertions above; reaching here means they hold.
    CHECK(elem::LocalKernel<SolidElement>);
}
