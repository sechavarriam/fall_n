#pragma once

/// \file
/// Every public header of the library, in dependency order, for the tests that exercise
/// several modules at once. A test that needs only a few modules includes them directly.
/// This header gives way to the umbrella headers of each namespace when they exist.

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
    

#include <fall_n/math/Embeddable.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/Vertex.hh>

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

#include <fall_n/mat/VoigtVector.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>

#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/BeamResultants.hh>

#include <fall_n/mat/ShellStrain.hh>
#include <fall_n/mat/ShellResultants.hh>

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

#include <fall_n/mat/Law.hh>

#include <fall_n/mat/detail/LinearElastic.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>

#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/VonMises.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/AssociatedFlow.hh>
#include <fall_n/mat/YieldFunction.hh>
#include <fall_n/mat/ConsistencyResidual.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/mat/ReturnMapping.hh>

#include <fall_n/mat/Plasticity.hh>

#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/KentPark.hh>

#include <fall_n/mat/FiberSection.hh>

#include <fall_n/mat/Instance.hh>

#include <fall_n/Material.hh>

#include <fall_n/rc/SectionProperties.hh>

#include <fall_n/rc/sections.hh>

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

#include <fall_n/mesh/building.hh>
#include <fall_n/elem/FrameBuilder.hh>

#include <fall_n/mesh/box.hh>

#include <fall_n/bc/Accelerogram.hh>

#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/io/vtk/Recovery.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/detail/average.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/rc/detail/LocalMaterialFactory.hh>
#include <fall_n/rc/detail/LocalMaterialDefaults.hh>

#include <fall_n/util/Timer.hh>
#include <fall_n/bc/Cyclic.hh>

#include <fall_n/solve.hh>
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/io/Progress.hh>
#include <fall_n/io/vtk/Recorder.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/ElementRecorder.hh>
#include <fall_n/io/EnergyRecorder.hh>
#include <fall_n/io/PeakTracker.hh>
#include <fall_n/io/FiberRecorder.hh>

#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/Analysis.hh>

#include <fall_n/mesh/Plex.hh>

#include <fall_n/mesh/msh/detail/Reader.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>

#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/CurveWriter.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/query.hh>
