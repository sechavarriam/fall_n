// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Prints the full names of six composite types of fall_n, as the compiler spells them.
//
// For each type the program prints the demangled name of typeid(T), with every default
// template argument written out and every alias resolved, and the same name with each
// "fall_n::" removed, each with its length in characters. The six types are the ones the
// naming record measures: a solid continuum model, the frame model, the nonlinear analysis of
// the frame model, the FE² analysis of examples/fe2_cantilever, the fiber section of a beam and
// the XFEM continuum element. The program only prints; it sets no length budget.
//
// Usage: tool_type_names (CTest runs it as tools.type_names).

#include <cxxabi.h>

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/xfem/Continuum.hh>

namespace {

namespace elem = fall_n::elem;
namespace fe2 = fall_n::fe2;
namespace mat = fall_n::mat;

/// Solid model as Model{domain, material} deduces it from a material of mat::Solid3D.
using SolidModel = decltype(fall_n::Model{std::declval<fall_n::Domain<3>&>(),
                                          std::declval<const fall_n::Material<mat::Solid3D>&>()});

/// Macro model, solver and FE² analysis of examples/fe2_cantilever.
using CantileverBeam = elem::Beam<mat::Timoshenko3D, 3>;
using CantileverModel = fall_n::Model<CantileverBeam>;
using CantileverAnalysis = fe2::Analysis<fall_n::NonlinearAnalysis<CantileverModel>,
                                         fe2::BeamBridge<CantileverModel>,
                                         fe2::ConjugateLocal<fe2::ContinuumLocal<>>>;

/// Fiber section of a 3D beam, the material that rc::make_section builds.
using FiberSectionMaterial =
    mat::SectionLayout<mat::Timoshenko3D, mat::ShearTorsion, mat::AxialFibers>;

/// Demangled name of typeid(T); the mangled name when demangling fails.
template <typename T>
std::string full_name()
{
    const char* mangled = typeid(T).name();
    int status = 0;
    const std::unique_ptr<char, decltype(&std::free)> demangled{
        abi::__cxa_demangle(mangled, nullptr, nullptr, &status), &std::free};
    return status == 0 && demangled ? std::string{demangled.get()} : std::string{mangled};
}

/// name with every occurrence of "fall_n::" removed.
std::string without_namespace(std::string name)
{
    constexpr std::string_view prefix = "fall_n::";
    for (std::size_t at = name.find(prefix); at != std::string::npos; at = name.find(prefix, at)) {
        name.erase(at, prefix.size());
    }
    return name;
}

/// Prints the label and the two spellings of T with their lengths.
template <typename T>
void print_type(std::string_view label)
{
    const std::string full = full_name<T>();
    const std::string bare = without_namespace(full);
    std::println("{}", label);
    std::println("  full     ({:4}): {}", full.size(), full);
    std::println("  stripped ({:4}): {}", bare.size(), bare);
}

} // namespace

int main()
{
    print_type<SolidModel>("solid continuum model, Model{domain, material}");
    print_type<fall_n::FrameModel<3>>("frame model, FrameModel<3>");
    print_type<fall_n::NonlinearAnalysis<fall_n::FrameModel<3>>>(
        "nonlinear analysis of the frame model, NonlinearAnalysis<FrameModel<3>>");
    print_type<CantileverAnalysis>("FE2 analysis of examples/fe2_cantilever");
    print_type<FiberSectionMaterial>(
        "fiber section of a 3D beam, SectionLayout<Timoshenko3D, ShearTorsion, AxialFibers>");
    print_type<fall_n::xfem::Continuum<mat::Solid3D>>(
        "XFEM continuum element, xfem::Continuum<mat::Solid3D>");
    return 0;
}
