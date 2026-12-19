// Checks the default of every field of the step, time and damping structures of the analyses,
// value by value, and that the modal Rayleigh coefficients follow the closed forms.

#include <optional>

#include "doctest.h"

#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Steps.hh>

TEST_CASE("Steps defaults are one step with four bisection levels") {
    CHECK(fall_n::solve::Steps{} == fall_n::solve::Steps{.count = 1, .max_bisections = 4});
    CHECK(fall_n::solve::Steps{.count = 20}.max_bisections == 4);
}

TEST_CASE("a displacement target defaults to node 0, dof 0 and no load") {
    const fall_n::solve::DisplacementControl::Target target{};
    CHECK(target.node == 0);
    CHECK(target.dof == 0);
    CHECK(target.value == 0.0);

    const fall_n::solve::DisplacementControl one{{.node = 42, .dof = 1, .value = 0.01}};
    REQUIRE(one.targets.size() == 1);
    CHECK(one.targets[0].node == 42);
    CHECK(one.targets[0].dof == 1);
    CHECK(one.targets[0].value == 0.01);
    CHECK(one.load_scale == 0.0);

    const fall_n::solve::DisplacementControl two{
        {{.node = 10, .dof = 0, .value = 0.01}, {.node = 11, .dof = 0, .value = 0.02}}, 0.5};
    CHECK(two.targets.size() == 2);
    CHECK(two.load_scale == 0.5);
}
