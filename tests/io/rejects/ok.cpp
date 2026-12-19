// Positive control of io::vtk::FrameExporter: models of 3D beams, of isoparametric Timoshenko
// beams and of MITC shells, with the default profiles and with a circular outline and five
// samples through the thickness. The exporter reads only element_type from the model at class
// scope.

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

struct TimoshenkoModel {
    using element_type = fall_n::elem::TimoshenkoBeam<3>;
};

struct ShellModel {
    using element_type = fall_n::elem::MITC4<>;
};

}  // namespace

static_assert(sizeof(exporter::FrameExporter<BeamModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<TimoshenkoModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<ShellModel>) > 0);
static_assert(sizeof(exporter::FrameExporter<BeamModel, exporter::CircularSectionProfile<>,
                                             exporter::ThicknessSamples<5>>) > 0);
