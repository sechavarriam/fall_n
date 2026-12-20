// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The corotational continuum formulation is experimental (known limitation). Model::setup
// logs one warning through util::Log for a model whose elements use it: once per model, also
// when the elements sit behind fall_n::Element, never for the verified formulations, and not
// when the level is above warning.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/util/log.hh>

namespace {

namespace util = fall_n::util;

using CorotationalSolid =
    fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::detail::Corotational>;
using SmallStrainSolid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using MixedModel = fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, 3>;

static_assert(fall_n::elem::Experimental<CorotationalSolid>);
static_assert(!fall_n::elem::Experimental<SmallStrainSolid>);
static_assert(!fall_n::elem::Experimental<fall_n::Element>);

fall_n::Material<fall_n::mat::Solid3D> steel()
{
    return fall_n::Material<fall_n::mat::Solid3D>{fall_n::mat::LinearElastic3D{200.0, 0.3}};
}

// A built block of two Hex8 cells, 1 × 1 × 2.
std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> block()
{
    return fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                        .height = 1.0,
                                                        .length = 2.0,
                                                        .num_cells_x = 1,
                                                        .num_cells_y = 1,
                                                        .num_cells_z = 2});
}

// One element of type E per cell of the domain, each behind an fall_n::Element.
template <typename E>
std::vector<fall_n::Element> handles(fall_n::Domain<3>& domain)
{
    std::vector<fall_n::Element> elements;
    for (auto& cell : domain.cells()) {
        elements.emplace_back(E{&cell, steel()});
    }
    return elements;
}

// One delivered message, with its views copied.
struct Captured {
    util::Level level;
    std::string source;
    std::string text;
};

// Installs a sink that records every message; restores the default sink and level when it
// goes out of scope, so that the cases do not depend on each other.
class Capture {
public:
    Capture()
    {
        util::set_sink([this](const util::Message& m) {
            messages.push_back({m.level, std::string{m.source}, std::string{m.text}});
        });
    }
    ~Capture()
    {
        util::set_sink({});
        util::set_level(util::Level::warning);
    }
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

    std::vector<Captured> messages;
};

} // namespace

TEST_CASE("a model of corotational continuum elements warns once, at setup")
{
    Capture capture;
    auto [domain, grid] = block();
    fall_n::Model<CorotationalSolid> model{domain, steel()};
    CHECK(capture.messages.empty());

    model.setup();
    model.setup();
    REQUIRE(capture.messages.size() == 1);
    const auto& message = capture.messages.front();
    CHECK(message.level == util::Level::warning);
    CHECK(message.source == "Model");
    CHECK(message.text.find("experimental") != std::string::npos);
    CHECK(message.text.find("not verified in fall_n 0.1") != std::string::npos);
    CHECK(message.text.find("Known limitations in CHANGELOG.md") != std::string::npos);
}

TEST_CASE("corotational continuum elements behind FEM_Element warn as well")
{
    Capture capture;
    auto [domain, grid] = block();
    MixedModel model{domain, handles<CorotationalSolid>(domain)};
    CHECK(model.elements().front().experimental());

    model.setup();
    REQUIRE(capture.messages.size() == 1);
    CHECK(capture.messages.front().source == "Model");
    CHECK(capture.messages.front().text.find("Known limitations in CHANGELOG.md") !=
          std::string::npos);
}

TEST_CASE("each model warns for itself")
{
    Capture capture;
    auto [first_domain, first_grid] = block();
    auto [second_domain, second_grid] = block();
    fall_n::Model<CorotationalSolid> first{first_domain, steel()};
    fall_n::Model<CorotationalSolid> second{second_domain, steel()};

    first.setup();
    second.setup();
    CHECK(capture.messages.size() == 2);
}

TEST_CASE("models of verified formulations do not warn")
{
    Capture capture;
    auto [domain, grid] = block();
    fall_n::Model<SmallStrainSolid> model{domain, steel()};
    model.setup();

    auto [mixed_domain, mixed_grid] = block();
    MixedModel mixed{mixed_domain, handles<SmallStrainSolid>(mixed_domain)};
    CHECK_FALSE(mixed.elements().front().experimental());
    mixed.setup();

    CHECK(capture.messages.empty());
}

TEST_CASE("a level above warning silences the warning")
{
    Capture capture;
    util::set_level(util::Level::error);
    auto [domain, grid] = block();
    fall_n::Model<CorotationalSolid> model{domain, steel()};
    model.setup();
    CHECK(capture.messages.empty());
}
