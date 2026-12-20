// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Runtime skip for tests that need optional data. The common main turns a skip into exit
// code 77, which CTest reports as skipped (SKIP_RETURN_CODE 77). Only tests labelled `data`
// may skip.
#pragma once

#include "doctest.h"

#include <string>

namespace fall_n::test {

inline bool& skip_flag()
{
    static bool flag = false;
    return flag;
}

/// Mark the run as skipped. The test case returns right after calling it.
inline void skip(const std::string& reason)
{
    skip_flag() = true;
    MESSAGE("skipped: " << reason);
}

inline bool skipped()
{
    return skip_flag();
}

} // namespace fall_n::test
