// Tests the Newton L2 line-search profile with FGMRES and an additive Schwarz preconditioner.

#include "doctest.h"

#include "src/analysis/NonlinearSolvePolicy.hh"

TEST_CASE("Newton L2 GMRES ASM profile declares the general AIJ scaling path") {
    const auto profile =
        fall_n::make_newton_l2_gmres_asm_profile("probe_l2_asm");

    CHECK(profile.label == "probe_l2_asm");
    CHECK(profile.method_kind ==
          fall_n::solve::NonlinearSolveMethodKind::newton_line_search);
    CHECK(profile.linesearch_kind == fall_n::solve::NonlinearLineSearchKind::l2);
    CHECK(profile.ksp_type == KSPFGMRES);
    CHECK(profile.pc_type == PCASM);
    CHECK(profile.linear_tuning.ksp_rtol == 1.0e-8);
    CHECK(profile.linear_tuning.ksp_atol == 1.0e-12);
    CHECK(profile.linear_tuning.ksp_dtol == PETSC_UNLIMITED);
    CHECK(profile.linear_tuning.ksp_max_iterations == 1000);
    CHECK(profile.linear_tuning.pc_asm_overlap == 1);
    CHECK(profile.linear_tuning.pc_asm_type_enabled);
    CHECK(profile.linear_tuning.pc_asm_type == PC_ASM_BASIC);
    CHECK(profile.linear_tuning.petsc_options_prefix == "fall_n_asm_");
    CHECK(profile.linear_tuning.pc_sub_ksp_type == KSPPREONLY);
    CHECK(profile.linear_tuning.pc_sub_pc_type == PCLU);
}

TEST_CASE("ASM profile does not use a factor preconditioner") {
    const auto profile = fall_n::make_newton_l2_gmres_asm_profile();

    CHECK(!fall_n::profile_uses_factor_preconditioner(profile));
    CHECK(profile.pc_type != PCLU);
    CHECK(profile.pc_type != PCCHOLESKY);
    CHECK(profile.pc_type != PCILU);
}
