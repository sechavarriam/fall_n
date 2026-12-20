// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Where tests read their data and write their output.
//
// Output goes under test_output/<name>/ in the working directory, which CTest sets to the
// build directory, so no test writes into the source tree or into a directory shared with
// another test. The first call for a name in a process empties that directory, so a test
// never reads a file that an earlier run or another test left behind.
//
// Shipped inputs live in tests/data/; CTest passes their root in FALL_N_TEST_DATA.
// Optional inputs that the repository does not ship (recorded ground motions) live under
// the directory named by FALL_N_DATA_DIR, which is never inside the source tree; a test that
// needs them carries the label `data` and skips when they are missing.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace fall_n::test {

/// Empty output directory of a test, test_output/<name>/ under the working directory.
/// \param name  the CTest name of the test, for example "io.curve_writer"
inline std::filesystem::path out_dir(std::string_view name)
{
    static std::set<std::string, std::less<>> emptied;
    const auto dir = std::filesystem::path{"test_output"} / std::string{name};
    if (emptied.insert(std::string{name}).second) {
        std::filesystem::remove_all(dir);
    }
    std::filesystem::create_directories(dir);
    return dir;
}

/// Path of a file shipped under tests/data/.
/// \param rel  path relative to tests/data, for example "records/knet_sine.EW"
inline std::filesystem::path data(std::string_view rel)
{
    if (const char* root = std::getenv("FALL_N_TEST_DATA"); root != nullptr && *root != '\0') {
        return std::filesystem::path{root} / std::string{rel};
    }
#ifdef FALL_N_SOURCE_DIR
    return std::filesystem::path{FALL_N_SOURCE_DIR} / "tests" / "data" / std::string{rel};
#else
    return std::filesystem::path{"tests"} / "data" / std::string{rel};
#endif
}

/// Path of an optional file under FALL_N_DATA_DIR, or nothing when the variable is unset or
/// the file does not exist.
/// \param rel  path relative to FALL_N_DATA_DIR
inline std::optional<std::filesystem::path> external_data(std::string_view rel)
{
    const char* root = std::getenv("FALL_N_DATA_DIR");
    if (root == nullptr || *root == '\0')
        return std::nullopt;
    auto path = std::filesystem::path{root} / std::string{rel};
    if (!std::filesystem::exists(path))
        return std::nullopt;
    return path;
}

} // namespace fall_n::test
