// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// rc::OnsetStrains, the strains at which the fibers of a reinforced-concrete section leave their
/// linear range. rc::make_section takes them to put a strain limit on each material of the
/// section.

namespace fall_n::rc {

/// Reference strains at which the fibers of a reinforced-concrete section leave their linear
/// range.
///
/// The fields follow the order of use: the cracking strain of the concrete in tension, the
/// yield strain of the steel, then the reference compressive strain of the concrete.
struct OnsetStrains {
    /// Tensile cracking strain ε_cr of the concrete [-]; 10⁻⁴ by default.
    double cracking{1.0e-4};
    /// Yield strain ε_y of the reinforcing steel [-]; 2.1·10⁻³ by default.
    double yield{2.1e-3};
    /// Reference compressive strain ε_c of the concrete as a positive magnitude [-]; 2·10⁻³ by
    /// default, the strain at peak stress of unconfined concrete in
    /// [KentPark1971_FlexuralMembersConfinedConcrete].
    double compression{2.0e-3};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const OnsetStrains&) const = default;
};

} // namespace fall_n::rc
