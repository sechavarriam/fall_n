// Summary of the cracks of a local model, mat::accumulate on mat::CrackReport.

#include <fall_n/mat/CrackRecord.hh>

#include "doctest.h"

#include <cmath>

namespace {

using fall_n::mat::accumulate;
using fall_n::mat::CrackRecord;
using fall_n::mat::CrackReport;

}  // namespace

TEST_CASE("the report separates the current opening from the largest one reached")
{
    CrackRecord closing;
    closing.num_cracks = 2;
    closing.opening_1 = 1.0e-4;
    closing.opening_max_1 = 9.0e-4;
    closing.opening_2 = -3.0e-4;
    closing.opening_max_2 = 2.0e-4;
    closing.opening_3 = 5.0;  // beyond num_cracks, not read
    CrackRecord opening;
    opening.num_cracks = 1;
    opening.opening_1 = 2.0e-4;
    opening.opening_max_1 = 2.0e-4;

    CrackReport report;
    accumulate(report, closing);
    accumulate(report, opening);
    accumulate(report, CrackRecord{});

    CHECK(report.num_cracked_points == 2);
    CHECK(report.num_cracks == 3);
    CHECK(report.max_current_opening == 3.0e-4);
    CHECK(report.max_opening == 9.0e-4);
    CHECK_FALSE(report.damage_scalar_available);
    CHECK(std::isnan(report.max_damage_scalar));
    CHECK_FALSE(report.fracture_history_available);
}

TEST_CASE("damage and fracture history count only where the record carries them")
{
    CrackRecord bare;
    bare.num_cracks = 1;
    bare.damage = 0.9;
    bare.peak_normal = -50.0;
    bare.peak_shear = 50.0;
    CrackRecord carrying = bare;
    carrying.damage_scalar_available = true;
    carrying.fracture_history_available = true;
    carrying.damage = 0.2;
    carrying.peak_normal = -3.0;
    carrying.peak_shear = 4.0;

    CrackReport report;
    accumulate(report, bare);
    accumulate(report, carrying);

    CHECK(report.max_damage_scalar == 0.2);
    CHECK(report.most_compressive_sigma_o_max == -3.0);
    CHECK(report.max_tau_o_max == 4.0);
}
