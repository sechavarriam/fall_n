// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fall_n::Error carries its kind and message, is caught as std::exception, std::runtime_error
// and fall_n::Error, and is the base of petsc::Error and fall_n::DomainError, which keep their
// own kinds.

#include <array>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/petsc/check.hh>

namespace {

using fall_n::DomainError;
using fall_n::Error;
using fall_n::ErrorKind;

constexpr std::array kinds{ErrorKind::input, ErrorKind::usage, ErrorKind::unsupported,
                           ErrorKind::io,    ErrorKind::petsc, ErrorKind::domain};

// Throws ex and returns what a handler for Base saw: the message, or "not caught".
template <class Base, class Thrown>
std::string caught_as(const Thrown& ex)
{
    try {
        throw ex;
    } catch (const Base& caught) {
        return caught.what();
    } catch (...) {
        return "not caught";
    }
}

} // namespace

TEST_CASE("an Error keeps its kind and its message")
{
    for (const auto kind : kinds) {
        const std::string message = "fall_n::example::call: the reason";
        const Error from_string{kind, message};
        const Error from_literal{kind, "fall_n::example::call: the reason"};
        CHECK(from_string.kind() == kind);
        CHECK(from_literal.kind() == kind);
        CHECK(std::string_view{from_string.what()} == message);
        CHECK(std::string_view{from_literal.what()} == message);
    }
}

TEST_CASE("the kinds have one label each")
{
    CHECK(fall_n::util::to_string(ErrorKind::input) == "input");
    CHECK(fall_n::util::to_string(ErrorKind::usage) == "usage");
    CHECK(fall_n::util::to_string(ErrorKind::unsupported) == "unsupported");
    CHECK(fall_n::util::to_string(ErrorKind::io) == "io");
    CHECK(fall_n::util::to_string(ErrorKind::petsc) == "petsc");
    CHECK(fall_n::util::to_string(ErrorKind::domain) == "domain");
    for (const auto kind : kinds) {
        CHECK(fall_n::util::from_string<ErrorKind>(fall_n::util::to_string(kind)) == kind);
    }
}

TEST_CASE("an Error is caught as std::exception, std::runtime_error and fall_n::Error")
{
    const Error error{ErrorKind::usage, "fall_n::example::call: called before setup()"};
    CHECK(caught_as<std::exception>(error) == error.what());
    CHECK(caught_as<std::runtime_error>(error) == error.what());
    CHECK(caught_as<Error>(error) == error.what());
    // It is not one of the standard exceptions that the library threw before.
    CHECK(caught_as<std::logic_error>(error) == "not caught");
    CHECK(caught_as<std::invalid_argument>(error) == "not caught");
    CHECK(caught_as<std::out_of_range>(error) == "not caught");
}

TEST_CASE("a DomainError is a fall_n::Error of kind domain")
{
    const DomainError error{"fall_n::example::update: the return mapping did not converge"};
    CHECK(error.kind() == ErrorKind::domain);
    CHECK(caught_as<Error>(error) == error.what());
    CHECK(caught_as<std::runtime_error>(error) == error.what());
    try {
        throw error;
    } catch (const Error& caught) {
        CHECK(caught.kind() == ErrorKind::domain);
    }
    CHECK_THROWS_KIND(throw error, ErrorKind::domain);
}

TEST_CASE("a petsc::Error is a fall_n::Error of kind petsc that keeps its code")
{
    const fall_n::petsc::Error error{PETSC_ERR_ARG_OUTOFRANGE, "file.cpp", 7, "VecCreate(x)"};
    CHECK(error.kind() == ErrorKind::petsc);
    CHECK(error.code() == PETSC_ERR_ARG_OUTOFRANGE);
    CHECK(caught_as<Error>(error) == error.what());
    CHECK(caught_as<std::runtime_error>(error) == error.what());
    try {
        FALL_N_PETSC_CHECK(PETSC_ERR_ARG_OUTOFRANGE);
        FAIL("FALL_N_PETSC_CHECK did not throw");
    } catch (const Error& caught) {
        CHECK(caught.kind() == ErrorKind::petsc);
        CHECK(std::string_view{caught.what()}.starts_with("PETSc error in "));
    }
}

TEST_CASE("CHECK_THROWS_KIND tells the kinds apart")
{
    const auto thrown = fall_n::test::thrown_by(
        [] { throw Error{ErrorKind::io, "fall_n::example::write: cannot open 'out.csv'"}; });
    REQUIRE(thrown.kind.has_value());
    CHECK(*thrown.kind == ErrorKind::io);
    CHECK(thrown.what == "fall_n::example::write: cannot open 'out.csv'");
    CHECK_FALSE(fall_n::test::thrown_by([] {}).kind.has_value());
    CHECK_FALSE(fall_n::test::thrown_by([] { throw std::logic_error("std"); }).kind.has_value());
    CHECK_THROWS_WITH_KIND(throw Error(ErrorKind::input, "fall_n::example::set: negative"),
                           "fall_n::example::set: negative", ErrorKind::input);
}
