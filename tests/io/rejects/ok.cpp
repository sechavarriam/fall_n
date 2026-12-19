// Positive control of io::vtk::FrameExporter: models of 3D beams (also with a corotational
// formulation and with condensed assembly), of isoparametric Timoshenko beams, of MITC shells
// and of the mixed handle elem::StructuralElement, with the default profiles and with a
// circular outline and five samples through the thickness. The exporter reads only
// element_type from the model at class scope.

#include <fall_n/Element.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>

namespace {

// Not `vtk`, which VTK itself declares as a namespace.
namespace exporter = fall_n::io::vtk;

struct BeamModel {
    using element_type = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;
};

struct CondensedBeamModel {
    using element_type = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3,
                                            fall_n::kin::beam::SmallRotation,
                                            assembly::CondensedAssembly>;
};

struct CorotationalBeamModel {
    using element_type =
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational>;
};

struct MixedModel {
    using element_type = fall_n::elem::StructuralElement;
};

struct TimoshenkoModel {
    using element_type = fall_n::elem::TimoshenkoBeam<3>;
};

struct ShellModel {
    using element_type = fall_n::elem::MITC4<>;
};

}  // namespace

static_assert(sizeof(exporter::FrameExporter<BeamModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<CondensedBeamModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<CorotationalBeamModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<MixedModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<TimoshenkoModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<ShellModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<BeamModel, exporter::CircularSectionProfile<>,
                                             exporter::ThicknessSamples<5>>) > 0);
