// =============================================================================
//  header_files.hh
// =============================================================================
//
//  Legacy repository umbrella header.
//
//  Status:
//    - kept for backward compatibility with older tests and examples,
//    - no longer used as the shared project-wide precompiled header,
//    - should be treated as transitional and progressively replaced by
//      module-local includes or narrower umbrellas.
//
//  New code should prefer direct includes or focused module umbrellas.
//  To surface uses intentionally during migration work, define
//  FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS before including this header.
//
// =============================================================================

#if defined(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS)
  #pragma message("fall_n: header_files.hh is deprecated; prefer direct includes or module-local umbrellas.")
#endif

#include <Eigen/Dense>
#include <petsc.h>

#include <cstddef>
#include <array>
#include <concepts>
#include <functional>
#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <ranges>
#include <tuple>
#include <utility>

#include <charconv>
#include <string>
#include <string_view>
#include <fstream>
#include <filesystem>
    
//================================================================================
// Geometry Module
//================================================================================

#include <fall_n/math/Embeddable.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/Vertex.hh>

//================================================================================
// Elements Module
//================================================================================

#include <fall_n/Node.hh>

#include <fall_n/Element.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/detail/ShellElement.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/detail/ElementPolicy.hh>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>


// =================================================================================
// Numerics Module
// =================================================================================

#include <fall_n/geom/LagrangeBasis.hh>

#include <fall_n/gauss/detail/PointTable.hh>
#include <fall_n/gauss/detail/legendre.hh>
#include <fall_n/gauss/detail/lobatto.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/detail/radau.hh>
#include <fall_n/gauss/Radau.hh>
#include <fall_n/gauss/Family.hh>
#include <fall_n/gauss/detail/simplex.hh>
#include <fall_n/gauss/ConicalProduct.hh>

// =================================================================================
// Material Module
// =================================================================================

// --- Low-level types (Voigt notation, beam measures) ---
#include <fall_n/mat/VoigtVector.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>

#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/BeamResultants.hh>

#include <fall_n/mat/ShellStrain.hh>
#include <fall_n/mat/ShellResultants.hh>

// --- Policy / State infrastructure ---
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/detail/MaterialState.hh>
#include <fall_n/mat/detail/ConstitutiveState.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mat/LinearSolver.hh>
#include <fall_n/mat/StepControl.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/SectionSnapshot.hh>

// --- Concept hierarchy ---
#include <fall_n/mat/Law.hh>

// --- Concrete constitutive relations (elastic) ---
#include <fall_n/mat/detail/LinearElastic.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>

// --- Plasticity building blocks ---
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/VonMises.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/AssociatedFlow.hh>
#include <fall_n/mat/YieldFunction.hh>
#include <fall_n/mat/ConsistencyResidual.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/mat/ReturnMapping.hh>

// --- Composed plasticity relation + backward-compat aliases ---
#include <fall_n/mat/Plasticity.hh>

// --- Uniaxial cyclic materials (Phase 2) ---
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/KentPark.hh>

// --- Fiber section (Phase 3) ---
#include <fall_n/mat/FiberSection.hh>

// --- Material instance (MaterialInstance<R, StatePolicy>) + aliases ---
#include <fall_n/mat/Instance.hh>

// --- Integration strategies (ElasticUpdate, InelasticUpdate) ---

// --- Type-erased wrapper (Material<Policy>) ---
#include <fall_n/Material.hh>

// --- Arena allocator for bulk Material creation (Phase 6) ---

// --- Section property utilities ---
#include <fall_n/rc/SectionProperties.hh>

// --- Fiber section factory (patch/rebar helpers + uniaxial material factories) ---
#include <fall_n/rc/sections.hh>

// --- RC section builders (column/beam) ---


// =================================================================================
// Model Module
// =================================================================================

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/detail/scope.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>

#include <fall_n/mesh/DofStorage.hh>
#include <fall_n/bc/Selector.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>

// --- Load application utilities ---

// --- Building domain + structural model builders (Phase 3) ---
#include <fall_n/mesh/building.hh>
#include <fall_n/elem/FrameBuilder.hh>

// --- Prismatic hex mesh builder (Phase 3) ---
#include <fall_n/mesh/box.hh>

// --- Ground motion record parser (seismic analysis) ---
#include <fall_n/bc/Accelerogram.hh>

// =================================================================================
// Reconstruction Module
// =================================================================================

#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/io/vtk/Recovery.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SolveReport.hh>
#include "src/reconstruction/SubModelEvolver.hh"
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/detail/average.hh>
#include <fall_n/fe2/LocalModel.hh>
#include "src/reconstruction/MaterialFactory.hh"

// =================================================================================
// Utils Module
// =================================================================================

#include <fall_n/util/Timer.hh>
#include <fall_n/bc/Cyclic.hh>

// =================================================================================
// Analysis Module
// =================================================================================

#include <fall_n/solve.hh>
#include "src/analysis/ComputationalModelSliceAudit.hh"
#include "src/analysis/ComputationalScopeAudit.hh"
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/io/Progress.hh>
#include <fall_n/io/vtk/Recorder.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/ElementRecorder.hh>
#include <fall_n/io/EnergyRecorder.hh>
#include <fall_n/io/PeakTracker.hh>
#include <fall_n/io/FiberRecorder.hh>

// --- Multiscale coordinator (Phase 5) ---
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/Analysis.hh>

// =================================================================================
// Mesh Module
// =================================================================================
#include <fall_n/mesh/Plex.hh>

#include <fall_n/mesh/msh/detail/Reader.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>

// =================================================================================
// Post-processing Module
// =================================================================================

#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/CurveWriter.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/query.hh>
