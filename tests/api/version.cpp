// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fall_n::version() and the FALL_N_VERSION macros describe the same version.

#include "doctest.h"

#include <fall_n/version.hh>

#include <string>

TEST_CASE("version string and macros agree")
{
    const std::string expected = std::to_string(FALL_N_VERSION_MAJOR) + "." +
                                 std::to_string(FALL_N_VERSION_MINOR) + "." +
                                 std::to_string(FALL_N_VERSION_PATCH);
    CHECK(fall_n::version() == expected);
    CHECK(FALL_N_VERSION ==
          FALL_N_VERSION_MAJOR * 10000 + FALL_N_VERSION_MINOR * 100 + FALL_N_VERSION_PATCH);
    static_assert(!fall_n::version().empty());
}
