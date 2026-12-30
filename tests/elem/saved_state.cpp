// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of elem::SavedState, the accepted state of elements and terms as a value. An element that
// went on after its state was saved takes it back and answers with the same bits as when it was
// saved, and so does a virgin twin that reads the bytes: a solid with Ko-Bathe concrete, a bar, beams
// with fibers, a corotated beam and a crack-crossing bar. The law and the data of an element stay.
// A term lists nested fields of any length, one without a list is kept as a copy, which has no form
// as bytes, and the state of other objects is refused.

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "dofs.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/xfem/RebarBridge.hh>

using namespace fall_n;

namespace {

/// Vector with one entry per degree of freedom, filled with the values of u.
petsc::OwnedDofField field_of(const Eigen::VectorXd& u)
{
    petsc::OwnedDofField v;
    FALL_N_PETSC_CHECK(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(u.size()), v.ptr()));
    PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArray(v, &values));
    for (Eigen::Index i = 0; i < u.size(); ++i) {
        values[i] = u[i];
    }
    FALL_N_PETSC_CHECK(VecRestoreArray(v, &values));
    return v;
}

/// Internal force of an element at u, from its accepted state.
template <typename ElementType>
Eigen::VectorXd force_at(ElementType& element, const Eigen::VectorXd& u)
{
    const petsc::OwnedDofField f = field_of(Eigen::VectorXd::Zero(u.size()));
    element.add_internal_force(field_of(u), f);
    FALL_N_PETSC_CHECK(VecAssemblyBegin(f));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(f));
    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(f, &values));
    Eigen::VectorXd out(u.size());
    for (Eigen::Index i = 0; i < u.size(); ++i) {
        out[i] = values[i];
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(f, &values));
    return out;
}

/// Bytes of a state.
std::vector<std::byte> bytes_of(const elem::SavedState& state)
{
    util::ByteWriter out;
    state.write(out);
    return {out.bytes().begin(), out.bytes().end()};
}

/// The state of one object.
template <typename Object>
elem::SavedState state_of(const Object& object)
{
    elem::SavedState state;
    state.save(object);
    return state;
}

/// An element and a virgin copy of it on the same cell, and two displacements of its path.
template <typename ElementType>
void check_round_trip(Domain<3>& domain,
                      ElementType element,
                      const Eigen::VectorXd& u_1,
                      const Eigen::VectorXd& u_2)
{
    ElementType twin = element;
    const auto map = test::number_dofs(DofMap{domain}, element, twin);
    REQUIRE(static_cast<Eigen::Index>(map.num_dofs()) == u_1.size());

    element.commit(field_of(u_1));
    const elem::SavedState accepted = state_of(element);
    CHECK(accepted.num_objects() == 1);
    CHECK_FALSE(accepted.has_copies());
    CHECK(accepted.unwritable_type().empty());
    const Eigen::VectorXd force = force_at(element, u_2);
    CHECK((force_at(twin, u_2) - force).norm() > 0.0); // the history weighs on the answer

    // Back in memory, after another accepted step and with a trial that was not accepted.
    element.commit(field_of(u_2));
    static_cast<void>(force_at(element, u_1));
    elem::StateReader{accepted}.load(element);
    CHECK((force_at(element, u_2) - force).norm() == 0.0);

    // To a virgin twin, through the bytes. A handle gives the same ones, where the compiler can
    // clear the padding of the variables.
    const std::vector<std::byte> bytes = bytes_of(accepted);
#if __has_builtin(__builtin_clear_padding)
    CHECK(bytes == bytes_of(state_of(Element<3>{element})));
#endif
    elem::SavedState read = state_of(twin);
    util::ByteReader in{bytes};
    read.read(in);
    CHECK(in.remaining() == 0);
    Element<3> handle{twin};
    elem::StateReader{read}.load(handle);
    CHECK((force_at(handle, u_2) - force).norm() == 0.0);
}

void build_line(Domain<3>& domain, std::size_t nodes, double length)
{
    for (std::size_t i = 0; i < nodes; ++i) {
        domain.add_node(static_cast<PetscInt>(i), 0.0, 0.0,
                        length * static_cast<double>(i) / static_cast<double>(nodes - 1));
    }
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    if (nodes == 2) {
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, 0, conn.data());
    } else {
        domain.add_cell<mesh::Lagrange<3, 4>>(gauss::Legendre<3>{}, 0, conn.data());
    }
    domain.build();
}

void build_cube(Domain<3>& domain)
{
    for (int node = 0; node < 8; ++node) {
        domain.add_node(node, node % 2 == 0 ? 0.0 : 1.0, (node / 2) % 2 == 0 ? 0.0 : 1.0,
                        node < 4 ? 0.0 : 1.0);
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    domain.build();
}

/// Nodal values of u_z = e z, with the other DOFs at zero.
Eigen::VectorXd axial_field(const Domain<3>& domain, int dofs_per_node, double e)
{
    Eigen::VectorXd u =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dofs_per_node * domain.num_nodes()));
    for (std::size_t i = 0; i < domain.num_nodes(); ++i) {
        u[dofs_per_node * static_cast<Eigen::Index>(i) + 2] = e * domain.vertex(i).coord(2);
    }
    return u;
}

/// Rigid rotation by the rotation vector w: u_I = (R − I) x_I, θ_I = w.
Eigen::VectorXd rigid_rotation(const Domain<3>& domain, const Eigen::Vector3d& w)
{
    const Eigen::Matrix3d R = Eigen::AngleAxisd{w.norm(), w.normalized()}.toRotationMatrix();
    Eigen::VectorXd u(static_cast<Eigen::Index>(6 * domain.num_nodes()));
    for (std::size_t i = 0; i < domain.num_nodes(); ++i) {
        const auto& node = domain.vertex(i);
        const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
        u.segment<3>(6 * static_cast<Eigen::Index>(i)) = R * x - x;
        u.segment<3>(6 * static_cast<Eigen::Index>(i) + 3) = w;
    }
    return u;
}

Material<mat::Uniaxial> steel()
{
    return Material<mat::Uniaxial>{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}};
}

Material<mat::Timoshenko3D> column_section()
{
    return rc::make_section(rc::ColumnSpec{.b = 0.5,
                                           .h = 0.5,
                                           .cover = 0.04,
                                           .bar_diameter = 0.020,
                                           .tie_spacing = 0.10,
                                           .fpc = 35.0,
                                           .nu = 0.20,
                                           .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
                                           .tie_fy = 420.0});
}

/// A crack with its opening, as a program would write it.
struct Crack {
    double opening{0.0};
    Eigen::Vector3d normal{Eigen::Vector3d::Zero()};

    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(opening, normal);
    }
};

/// A term whose memory grows.
struct Cracked {
    std::vector<Crack> cracks{};
    std::optional<double> peak{};
    double limit{1.0}; // data, not state
    int num_reverts{0};

    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(cracks, peak);
    }
    void revert() { ++num_reverts; }
};

/// A term that says nothing of its memory.
struct Opaque {
    std::vector<double> memory{};
};

/// Kind of the error that a call throws.
template <typename Call>
ErrorKind error_of(Call&& call)
{
    try {
        call();
    } catch (const Error& error) {
        MESSAGE(std::string{error.what()});
        return error.kind();
    }
    FAIL("no error");
    return ErrorKind::domain;
}

static_assert(elem::StateListing<elem::Truss<3>> && elem::StateListing<Cracked>);
static_assert(!elem::StateListing<Opaque>);
static_assert(elem::StateSaving<Element<3>> && elem::StateLoading<Element<3>>);

} // namespace

TEST_CASE("an element takes back its saved state, and a virgin twin takes its bytes")
{
    Domain<3> domain;
    SUBCASE("hexahedron, Ko-Bathe concrete")
    {
        build_cube(domain);
        check_round_trip(domain,
                         elem::Continuum<mat::Solid3D>{
                             &domain.cell(0), Material<mat::Solid3D>{mat::KoBathe3D{30.0}}},
                         axial_field(domain, 3, -2.0e-3), axial_field(domain, 3, 1.0e-3));
    }
    SUBCASE("bar, Menegotto-Pinto steel")
    {
        build_line(domain, 2, 2.0);
        check_round_trip(domain, elem::Truss<3>{&domain.cell(0), steel(), 5.0e-4},
                         axial_field(domain, 3, 6.0e-3), axial_field(domain, 3, 1.0e-3));
    }
    SUBCASE("two-node beam, section of fibers")
    {
        build_line(domain, 2, 3.2);
        check_round_trip(domain,
                         elem::Beam<mat::Timoshenko3D, 3>{&domain.cell(0), column_section()},
                         axial_field(domain, 6, -2.5e-3), axial_field(domain, 6, -1.0e-3));
    }
    SUBCASE("four-node beam, section of fibers")
    {
        build_line(domain, 4, 3.2);
        check_round_trip(domain, elem::TimoshenkoBeam<4>{&domain.cell(0), column_section()},
                         axial_field(domain, 6, -2.5e-3), axial_field(domain, 6, -1.0e-3));
    }
    SUBCASE("corotated beam, after two rotations about different axes")
    {
        build_line(domain, 2, 3.2);
        const Material<mat::Timoshenko3D> section{mat::ElasticSection3D{{.E = 30000.0,
                                                                         .G = 12500.0,
                                                                         .A = 0.25,
                                                                         .Iy = 5.2e-3,
                                                                         .Iz = 5.2e-3,
                                                                         .J = 8.8e-3,
                                                                         .ky = 5.0 / 6.0,
                                                                         .kz = 5.0 / 6.0}}};
        check_round_trip(
            domain,
            elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>{&domain.cell(0), section},
            rigid_rotation(domain, Eigen::Vector3d{0.6, 0.0, 0.0}),
            rigid_rotation(domain, Eigen::Vector3d{0.6, 0.5, 0.0}));
    }
    SUBCASE("crack-crossing bar with a slip law")
    {
        build_cube(domain);
        const std::array<double, 3> center{0.0, 0.0, 0.0};
        const xfem::SlipParameters bond{
            .stiffness = 2.0, .yield_force = 1.0e-4, .hardening_ratio = 0.1};
        check_round_trip(domain,
                         xfem::RebarBridge{&domain.cell(0), center, Eigen::Vector3d::UnitZ(),
                                           1.0e-4, 0.10, bond},
                         Eigen::VectorXd::Constant(48, 1.0e-3), Eigen::VectorXd::Zero(48));
    }
    SUBCASE("crack-crossing bar with a steel law")
    {
        build_cube(domain);
        const std::array<double, 3> center{0.0, 0.0, 0.0};
        check_round_trip(domain,
                         xfem::RebarBridge{&domain.cell(0), steel(), center,
                                           Eigen::Vector3d::UnitZ(), 1.0e-4, 0.10},
                         Eigen::VectorXd::Constant(48, 1.0e-3), Eigen::VectorXd::Zero(48));
    }
}

TEST_CASE("the law and the data of an element stay when it takes a state")
{
    Domain<3> domain;
    build_line(domain, 2, 2.0);
    elem::Truss<3> bar{&domain.cell(0), steel(), 5.0e-4};
    const auto map = test::number_dofs(DofMap{domain}, bar);
    const elem::SavedState virgin = state_of(bar);
    bar.commit(field_of(axial_field(domain, 3, 6.0e-3)));
    bar.set_density(7.85e-9);
    elem::StateReader{virgin}.load(bar);
    CHECK(bar.density() == 7.85e-9);
    CHECK(force_at(bar, axial_field(domain, 3, 0.0)).norm() == 0.0);
}

TEST_CASE("a term lists fields of any length, and its trial is discarded")
{
    const Cracked full{.cracks = {{0.1, Eigen::Vector3d::UnitX()}, {0.2, Eigen::Vector3d::UnitY()}},
                       .peak = 3.5};
    const elem::SavedState state = state_of(full);
    CHECK_FALSE(state.has_copies());

    elem::SavedState read = state_of(Cracked{});
    const std::vector<std::byte> bytes = bytes_of(state);
    util::ByteReader in{bytes};
    read.read(in);
    Cracked term{.limit = 7.0};
    elem::StateReader{read}.load(term);
    REQUIRE(term.cracks.size() == 2);
    CHECK(term.cracks[0].opening == 0.1);
    CHECK(term.cracks[1].opening == 0.2);
    CHECK(term.cracks[1].normal == Eigen::Vector3d::UnitY());
    CHECK(term.peak == 3.5);
    CHECK(term.limit == 7.0);
    CHECK(term.num_reverts == 1);

    // Back to nothing.
    elem::StateReader{state_of(Cracked{})}.load(term);
    CHECK(term.cracks.empty());
    CHECK_FALSE(term.peak.has_value());
}

TEST_CASE("an object without a list is kept as a copy, which has no form as bytes")
{
    const Opaque term{.memory = {1.0, 2.0}};
    const elem::SavedState state = state_of(term);
    CHECK(state.has_copies());
    CHECK(state.unwritable_type().find("Opaque") != std::string_view::npos);
    CHECK(error_of([&] { static_cast<void>(bytes_of(state)); }) == ErrorKind::usage);

    Opaque other;
    elem::StateReader{state}.load(other);
    CHECK(other.memory == term.memory);
}

TEST_CASE("the state of other objects is refused")
{
    Domain<3> domain;
    build_cube(domain);
    elem::Continuum<mat::Solid3D> solid{&domain.cell(0),
                                        Material<mat::Solid3D>{mat::KoBathe3D{30.0}}};
    const elem::SavedState state = state_of(solid);
    SUBCASE("another type, in memory")
    {
        Opaque term;
        CHECK(error_of([&] { elem::StateReader{state}.load(term); }) == ErrorKind::usage);
        Cracked listed{.peak = 2.0};
        CHECK(error_of([&] { elem::StateReader{state}.load(listed); }) == ErrorKind::usage);
        CHECK(listed.peak == 2.0);
    }
    SUBCASE("another type, in bytes")
    {
        elem::SavedState read = state_of(Cracked{});
        const std::vector<std::byte> bytes = bytes_of(state);
        util::ByteReader in{bytes};
        CHECK(error_of([&] { read.read(in); }) == ErrorKind::io);
    }
    SUBCASE("more objects than the state has")
    {
        elem::StateReader reader{state};
        reader.load(solid);
        CHECK(reader.num_loaded() == 1);
        CHECK(error_of([&] { reader.load(solid); }) == ErrorKind::usage);
    }
    SUBCASE("bytes that end early")
    {
        std::vector<std::byte> bytes = bytes_of(state);
        bytes.resize(bytes.size() / 2);
        elem::SavedState read = state_of(solid);
        util::ByteReader in{bytes};
        CHECK(error_of([&] { read.read(in); }) == ErrorKind::io);
    }
}
