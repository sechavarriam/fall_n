// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the continuum constitutive interface: constitutive kinematics per formulation,
// direct continuum and spatial overloads of hyperelastic relations and erased materials,
// formulation traits, and configuration point semantics.

#include <cmath>
#include <cstddef>

#include "doctest.h"

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/HyperelasticRelation.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>

using namespace fall_n::mat;

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10)
{
    return std::abs(a - b) <= tol;
}

template <typename VecA, typename VecB>
double max_abs_diff(const VecA& a, const VecB& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}

template <typename MatA, typename MatB>
double max_matrix_diff(const MatA& a, const MatB& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}

} // namespace

TEST_CASE("constitutive kinematics for small strain")
{
    fall_n::kin::Evaluation<3> gp;
    gp.strain << 0.01, -0.02, 0.03, 0.04, -0.06, 0.02;
    gp.F = fall_n::math::Tensor2<3>::identity();
    gp.detF = 1.0;

    auto kin = fall_n::kin::make_measures<fall_n::kin::SmallStrain>(gp);

    CHECK(kin.strain_measure == fall_n::kin::StrainMeasure::infinitesimal);
    CHECK(kin.stress_measure == fall_n::kin::StressMeasure::cauchy);
    CHECK(kin.kind == fall_n::kin::FormulationKind::small_strain);
    CHECK(kin.description_kind == fall_n::kin::DescriptionKind::linearized);
    CHECK(kin.work_configuration == fall_n::kin::ConfigurationKind::reference);
    CHECK(kin.has_conjugate_pair());
    CHECK(kin.compatibility == fall_n::kin::CompatibilityKind::linear_limit);
    CHECK(!kin.has_exact_work());
    CHECK(max_abs_diff(kin.active_strain_voigt(), gp.strain) < 1e-14);
    CHECK(max_abs_diff(kin.infinitesimal.voigt_engineering(), gp.strain) < 1e-14);
    CHECK(max_abs_diff(kin.green_lagrange.voigt_engineering(), gp.strain) < 1e-14);
}

TEST_CASE("constitutive kinematics for total Lagrangian")
{
    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.10;
    F(0, 1) = 0.02;
    F(0, 2) = -0.01;
    F(1, 0) = 0.01;
    F(1, 1) = 0.97;
    F(1, 2) = 0.03;
    F(2, 0) = -0.02;
    F(2, 1) = 0.01;
    F(2, 2) = 1.04;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();

    auto kin = fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    CHECK(kin.strain_measure == fall_n::kin::StrainMeasure::green_lagrange);
    CHECK(kin.stress_measure == fall_n::kin::StressMeasure::second_piola);
    CHECK(kin.kind == fall_n::kin::FormulationKind::total);
    CHECK(kin.description_kind == fall_n::kin::DescriptionKind::material);
    CHECK((kin.strain_configuration == fall_n::kin::ConfigurationKind::reference &&
           kin.stress_configuration == fall_n::kin::ConfigurationKind::reference));
    CHECK(kin.has_conjugate_pair());
    CHECK(kin.has_exact_work());
    CHECK(max_abs_diff(kin.green_lagrange.voigt_engineering(), E.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.active_strain_voigt(), E.voigt_engineering()) < 1e-14);
    CHECK(approx(kin.detF, F.determinant(), 1e-14));
}

TEST_CASE("constitutive kinematics for updated Lagrangian")
{
    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.07;
    F(0, 1) = 0.04;
    F(0, 2) = -0.01;
    F(1, 0) = 0.02;
    F(1, 1) = 0.96;
    F(1, 2) = 0.03;
    F(2, 0) = -0.01;
    F(2, 1) = 0.01;
    F(2, 2) = 1.02;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::almansi(F).voigt_engineering();

    auto kin = fall_n::kin::make_measures<fall_n::kin::UpdatedLagrangian>(gp);
    auto e = fall_n::math::almansi(F);
    auto E = fall_n::math::green_lagrange(F);

    CHECK(kin.strain_measure == fall_n::kin::StrainMeasure::almansi);
    CHECK(kin.stress_measure == fall_n::kin::StressMeasure::cauchy);
    CHECK(kin.kind == fall_n::kin::FormulationKind::updated);
    CHECK(kin.description_kind == fall_n::kin::DescriptionKind::spatial);
    CHECK((kin.strain_configuration == fall_n::kin::ConfigurationKind::current &&
           kin.stress_configuration == fall_n::kin::ConfigurationKind::current));
    CHECK(kin.has_conjugate_pair());
    CHECK(kin.has_exact_work());
    CHECK(max_abs_diff(kin.almansi.voigt_engineering(), e.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.active_strain_voigt(), e.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.green_lagrange.voigt_engineering(), E.voigt_engineering()) < 1e-14);
}

TEST_CASE("hyperelastic relations through the direct continuum interface")
{
    static_assert(DeformationLaw<fall_n::mat::SVKRelation<3>>);
    static_assert(DeformationLaw<fall_n::mat::NeoHookeanRelation<3>>);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    auto nh_model = NeoHookean<3>::from_E_nu(21000.0, 0.25);

    fall_n::mat::SVKRelation<3> svk{svk_model};
    fall_n::mat::NeoHookeanRelation<3> nh{nh_model};

    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.08;
    F(0, 1) = 0.03;
    F(0, 2) = -0.01;
    F(1, 0) = 0.02;
    F(1, 1) = 0.98;
    F(1, 2) = 0.015;
    F(2, 0) = -0.01;
    F(2, 1) = 0.00;
    F(2, 2) = 1.05;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    auto kin = fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);

    fall_n::mat::Strain<6> voigt_strain;
    voigt_strain.set_strain(kin.active_strain_voigt());

    auto svk_voigt = svk.stress(voigt_strain);
    auto svk_kin = svk.stress(kin);
    auto nh_voigt = nh.stress(voigt_strain);
    auto nh_kin = nh.stress(kin);

    auto C_svk_voigt = svk.tangent(voigt_strain);
    auto C_svk_kin = svk.tangent(kin);
    auto C_nh_voigt = nh.tangent(voigt_strain);
    auto C_nh_kin = nh.tangent(kin);

    // the kinematics overload matches the Voigt strain overload
    CHECK(max_abs_diff(svk_voigt.components(), svk_kin.components()) < 1e-12);
    CHECK(max_abs_diff(nh_voigt.components(), nh_kin.components()) < 1e-10);
    CHECK(max_matrix_diff(C_svk_voigt, C_svk_kin) < 1e-12);
    CHECK(max_matrix_diff(C_nh_voigt, C_nh_kin) < 1e-10);
}

TEST_CASE("hyperelastic relations through the direct spatial interface")
{
    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    auto nh_model = NeoHookean<3>::from_E_nu(21000.0, 0.25);

    fall_n::mat::SVKRelation<3> svk{svk_model};
    fall_n::mat::NeoHookeanRelation<3> nh{nh_model};

    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.06;
    F(0, 1) = 0.02;
    F(0, 2) = -0.01;
    F(1, 0) = 0.01;
    F(1, 1) = 0.99;
    F(1, 2) = 0.025;
    F(2, 0) = -0.02;
    F(2, 1) = 0.00;
    F(2, 2) = 1.03;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::almansi(F).voigt_engineering();
    auto kin = fall_n::kin::make_measures<fall_n::kin::UpdatedLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    auto S_svk = svk_model.second_piola_kirchhoff(E);
    auto sigma_svk = fall_n::math::cauchy_stress(S_svk, F);
    auto c_svk = fall_n::math::spatial_tangent(svk_model.material_tangent(E), F);

    auto S_nh = nh_model.second_piola_kirchhoff(E);
    auto sigma_nh = fall_n::math::cauchy_stress(S_nh, F);
    auto c_nh = fall_n::math::spatial_tangent(nh_model.material_tangent(E), F);

    auto svk_spatial = svk.stress(kin);
    auto nh_spatial = nh.stress(kin);

    auto svk_tangent = svk.tangent(kin);
    auto nh_tangent = nh.tangent(kin);

    CHECK(max_abs_diff(svk_spatial.components(), sigma_svk.voigt()) < 1e-12);
    CHECK(max_abs_diff(nh_spatial.components(), sigma_nh.voigt()) < 1e-10);
    CHECK(max_matrix_diff(svk_tangent, c_svk.matrix()) < 1e-12);
    CHECK(max_matrix_diff(nh_tangent, c_nh.matrix()) < 1e-10);
}

TEST_CASE("erased material continuum overload")
{
    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    Instance<fall_n::mat::SVKRelation<3>> site{svk_model};
    fall_n::Material<Solid3D> mat{site, fall_n::mat::ElasticUpdate{}};

    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.03;
    F(0, 1) = 0.01;
    F(0, 2) = 0.00;
    F(1, 0) = 0.00;
    F(1, 1) = 0.99;
    F(1, 2) = 0.02;
    F(2, 0) = 0.00;
    F(2, 1) = 0.00;
    F(2, 2) = 1.01;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::green_lagrange(F).voigt_engineering();
    auto kin = fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(gp);

    fall_n::mat::Strain<6> voigt_strain;
    voigt_strain.set_strain(kin.active_strain_voigt());

    auto s_mat = mat.stress(kin);
    auto s_voigt = mat.stress(voigt_strain);

    // the kinematics overload matches the Voigt strain overload
    CHECK(max_abs_diff(s_mat.components(), s_voigt.components()) < 1e-12);
    CHECK(max_matrix_diff(mat.tangent(kin), mat.tangent(voigt_strain)) < 1e-12);
}

TEST_CASE("erased material spatial overload")
{
    auto nh_model = NeoHookean<3>::from_E_nu(21000.0, 0.25);
    Instance<fall_n::mat::NeoHookeanRelation<3>> site{nh_model};
    fall_n::Material<Solid3D> mat{site, fall_n::mat::ElasticUpdate{}};

    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.05;
    F(0, 1) = 0.02;
    F(0, 2) = 0.00;
    F(1, 0) = 0.01;
    F(1, 1) = 0.97;
    F(1, 2) = 0.03;
    F(2, 0) = 0.00;
    F(2, 1) = 0.00;
    F(2, 2) = 1.02;

    fall_n::kin::Evaluation<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain = fall_n::math::almansi(F).voigt_engineering();
    auto kin = fall_n::kin::make_measures<fall_n::kin::UpdatedLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    auto sigma_ref = fall_n::math::cauchy_stress(nh_model.second_piola_kirchhoff(E), F);
    auto c_ref = fall_n::math::spatial_tangent(nh_model.material_tangent(E), F);
    auto sigma_mat = mat.stress(kin);

    CHECK(max_abs_diff(sigma_mat.components(), sigma_ref.voigt()) < 1e-10);
    CHECK(max_matrix_diff(mat.tangent(kin), c_ref.matrix()) < 1e-10);
}

TEST_CASE("kinematic formulation traits")
{
    CHECK((fall_n::kin::FormulationTraits<fall_n::kin::SmallStrain>::conjugate_pair
               .is_work_conjugate() &&
           fall_n::kin::FormulationTraits<fall_n::kin::TotalLagrangian>::conjugate_pair
               .is_work_conjugate() &&
           fall_n::kin::FormulationTraits<fall_n::kin::UpdatedLagrangian>::conjugate_pair
               .is_work_conjugate()));
    CHECK((fall_n::kin::FormulationTraits<fall_n::kin::SmallStrain>::compatibility ==
               fall_n::kin::CompatibilityKind::linear_limit &&
           fall_n::kin::FormulationTraits<fall_n::kin::TotalLagrangian>::compatibility ==
               fall_n::kin::CompatibilityKind::exact &&
           fall_n::kin::FormulationTraits<fall_n::kin::UpdatedLagrangian>::compatibility ==
               fall_n::kin::CompatibilityKind::exact &&
           fall_n::kin::FormulationTraits<fall_n::kin::detail::Corotational>::compatibility ==
               fall_n::kin::CompatibilityKind::unverified));
    CHECK(
        (fall_n::kin::make_work_semantics(fall_n::kin::FormulationKind::total).is_exact() &&
         fall_n::kin::make_work_semantics(fall_n::kin::FormulationKind::updated).is_exact() &&
         !fall_n::kin::make_work_semantics(fall_n::kin::FormulationKind::small_strain).is_exact() &&
         !fall_n::kin::make_work_semantics(fall_n::kin::FormulationKind::corotational).is_exact()));
}

TEST_CASE("configuration points and motion semantics")
{
    fall_n::kin::BodyPoint<3> body_point{0.10, 0.20, 0.30};
    fall_n::kin::ReferencePoint<3> reference_point{1.0, 2.0, 3.0};
    fall_n::kin::CurrentPoint<3> current_point{1.08, 1.97, 3.04};

    fall_n::math::Tensor2<3> F;
    F(0, 0) = 1.08;
    F(0, 1) = 0.01;
    F(0, 2) = 0.00;
    F(1, 0) = 0.00;
    F(1, 1) = 0.97;
    F(1, 2) = 0.02;
    F(2, 0) = 0.00;
    F(2, 1) = 0.00;
    F(2, 2) = 1.04;

    fall_n::kin::CurrentPlacement<3> placement{body_point, current_point, F};

    fall_n::kin::MotionSnapshot<3> snapshot;
    snapshot.time = 1.25;
    snapshot.body_point = body_point;
    snapshot.reference_point = reference_point;
    snapshot.current_point = current_point;
    snapshot.deformation_gradient = F;
    snapshot.jacobian = F.determinant();

    CHECK(fall_n::kin::BodyPoint<3>::configuration_kind ==
          fall_n::kin::ConfigurationKind::material_body);
    CHECK(fall_n::kin::ReferencePoint<3>::configuration_kind ==
          fall_n::kin::ConfigurationKind::reference);
    CHECK(fall_n::kin::CurrentPoint<3>::configuration_kind ==
          fall_n::kin::ConfigurationKind::current);
    CHECK(fall_n::kin::CurrentPlacement<3>::to_configuration ==
          fall_n::kin::ConfigurationKind::current);
    CHECK(approx(placement.jacobian, F.determinant(), 1e-14));
    CHECK(placement.has_positive_jacobian(1e-14));
    CHECK(snapshot.is_locally_invertible(1e-14));
    CHECK(approx(snapshot.time, 1.25, 1e-14));
}
