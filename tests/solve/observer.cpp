// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the composite observer solve::Observers: make_composite_observer builds it from a
// progress printer and a node recorder, NonlinearAnalysis::set_observer attaches it, and each
// part receives on_start, one on_step per converged load step and on_end.

#include <array>
#include <cstddef>
#include <sstream>
#include <string>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/Progress.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Observer.hh>

namespace {

// Unit cube of one Hex8 cell; nodes 1, 3, 5 and 7 lie on the face x = 1.
void make_unit_cube(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        nodes.data());
    domain.build();
}

// Number of non-overlapping occurrences of word in text.
std::size_t count(const std::string& text, const std::string& word)
{
    std::size_t n = 0;
    for (auto at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
        ++n;
    return n;
}

} // namespace

TEST_CASE("a composite observer hands every converged step to each of its parts")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::Material material{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    fall_n::Model model{domain, material};
    using ModelType = decltype(model);
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    for (const std::size_t id : std::array<std::size_t, 4>{1, 3, 5, 7})
        model.add_load(id, 0.01, 0.0, 0.0);

    std::ostringstream lines;
    fall_n::io::Progress<ModelType> progress{1, lines};
    fall_n::io::NodeRecorder<ModelType> recorder{{{.node = 7, .dof = 0}}};

    fall_n::NonlinearAnalysis analysis{model};
    auto obs = fall_n::solve::make_composite_observer<ModelType>(progress, recorder);
    analysis.set_observer(obs); // obs must outlive the analysis run
    REQUIRE(analysis.solve_incremental({.count = 4}));

    // The composite holds copies of its parts, so the results are read through get.
    const auto& recorded = obs.get<1>();
    REQUIRE(recorded.num_samples() == 4);
    CHECK(recorded.times().back() == doctest::Approx(1.0));
    CHECK(fall_n::io::translation(model, 7)[0] > 0.0);
    CHECK(recorder.num_samples() == 0);

    // on_start prints a header, on_step one line per step and on_end a closing line.
    const std::string text = lines.str();
    CHECK(count(text, "[step") == 4);
    CHECK(count(text, "analysis finished") == 1);
}
