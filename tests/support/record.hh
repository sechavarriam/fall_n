// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

// Verification records. Each verification test reports every quantity it checks against a
// reference as one JSON object per line in verification/<test>.jsonl, under the working
// directory of the test. A script gathers those files into the verification table of the
// documentation, so the table always shows what the last run measured.
//
// The first record a test executable writes truncates its file; later records append.

#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <string>
#include <string_view>

namespace fall_n::test {

/// One checked quantity. `pass` is |observed - reference| <= tol.
struct Record {
    std::string_view test;     ///< verification id, `<namespace>.<topic>`, for example "solve.mms"
    std::string_view quantity; ///< what was measured, for example "hex8 order in h, L2 error"
    double observed;
    double reference;
    double tol;              ///< absolute tolerance on |observed - reference|
    std::string_view source; ///< where the reference comes from: a citation or "exact"
};

namespace detail {

inline std::string json_string(std::string_view s)
{
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out + '"';
}

inline std::string json_number(double x)
{
    return std::isfinite(x) ? std::format("{:.17g}", x) : std::string{"null"};
}

} // namespace detail

/// Appends `r` to verification/<r.test>.jsonl and returns whether it passed.
inline bool record(const Record& r)
{
    static std::set<std::string, std::less<>> opened;
    const bool first = opened.insert(std::string{r.test}).second;

    std::filesystem::create_directories("verification");
    const auto path = std::filesystem::path{"verification"} / (std::string{r.test} + ".jsonl");
    std::ofstream out{path, first ? std::ios::trunc : std::ios::app};

    const bool pass = std::abs(r.observed - r.reference) <= r.tol;
    out << "{\"test\": " << detail::json_string(r.test)
        << ", \"quantity\": " << detail::json_string(r.quantity)
        << ", \"observed\": " << detail::json_number(r.observed)
        << ", \"reference\": " << detail::json_number(r.reference)
        << ", \"tol\": " << detail::json_number(r.tol)
        << ", \"pass\": " << (pass ? "true" : "false")
        << ", \"source\": " << detail::json_string(r.source) << "}\n";
    return pass;
}

} // namespace fall_n::test
