// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the Newton L2 line-search profile with FGMRES and an additive Schwarz preconditioner.

#include "doctest.h"

#include <fall_n/solve/Profile.hh>

TEST_CASE("Newton L2 GMRES ASM profile declares the general AIJ scaling path")
{
    const auto profile = fall_n::solve::Profile::newton_gmres_asm("probe_l2_asm");

    CHECK(profile.label == "probe_l2_asm");
    CHECK(profile.method == fall_n::solve::Method::newton);
    CHECK(profile.line_search == fall_n::solve::LineSearch::l2);
    CHECK(profile.ksp_type == KSPFGMRES);
    CHECK(profile.pc_type == PCASM);
    CHECK(profile.linear_tuning.rtol == 1.0e-8);
    CHECK(profile.linear_tuning.atol == 1.0e-12);
    CHECK(profile.linear_tuning.dtol == PETSC_UNLIMITED);
    CHECK(profile.linear_tuning.max_iter == 1000);
    CHECK(profile.linear_tuning.overlap == 1);
    CHECK(profile.linear_tuning.use_asm_type);
    CHECK(profile.linear_tuning.asm_type == PC_ASM_BASIC);
    CHECK(profile.linear_tuning.prefix == "asm_");
    CHECK(profile.linear_tuning.subdomain.ksp_type == KSPPREONLY);
    CHECK(profile.linear_tuning.subdomain.pc_type == PCLU);
}

TEST_CASE("ASM profile does not use a factor preconditioner")
{
    const auto profile = fall_n::solve::Profile::newton_gmres_asm();

    CHECK(!profile.has_factorization());
    CHECK(profile.pc_type != PCLU);
    CHECK(profile.pc_type != PCCHOLESKY);
    CHECK(profile.pc_type != PCILU);
}
