// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Constants fall_n::mat::CrackBandParameters of the smeared crack-band concrete laws
/// fall_n::mat::CyclicCrackBand3D and fall_n::mat::FixedCrackBand3D: strengths and moduli, the
/// fracture energy and band width of the softening branch [BazantOh1983_CrackBandConcrete], the
/// Kent–Park compression envelope [KentPark1971_FlexuralMembersConfinedConcrete] and the shear
/// retention of a crack.

#include <optional>

#include <fall_n/mat/ShearRetention.hh>

namespace fall_n::mat {

/// Constants of the smeared crack-band concrete laws CyclicCrackBand3D and FixedCrackBand3D.
///
/// The fields follow the order of use: the strengths and moduli, the fracture energy and the band
/// width, the tension and compression constants, then the shear retention of a crack. The
/// defaults describe a concrete of f'c = 30 MPa in the N–mm–MPa system named by the fields; f'c
/// must be in MPa because Z comes from an empirical formula in MPa. The laws floor or clamp each
/// value as its field says.
struct CrackBandParameters {
    /// Peak compressive strength f'c > 0, in MPa [F/L²]; 30 by default, floored at 10⁻¹².
    double fc{30.0};
    /// Elastic modulus E > 0 of the undamaged material [F/L²]; 30000 by default, floored at
    /// 10⁻¹².
    double E{30000.0};
    /// Poisson's ratio ν that sets G = E/(2(1 + ν)) only [-]; 0.20 by default, clamped to
    /// [−0.99, 0.49]. The normal stresses have no Poisson coupling.
    double nu{0.20};
    /// Tensile strength f_t > 0 [F/L²]; 0.6 by default, floored at 10⁻¹².
    double ft{0.6};
    /// Fracture energy G_f > 0 [F/L]; 0.06 by default, floored at 10⁻¹².
    double Gf{0.06};
    /// Crack-band width h > 0, the characteristic length of the element [L]; 100 by default,
    /// floored at 10⁻⁹. It is the band of a point whose host gives none: with a source,
    /// Material{law, source}, each point reads its own mat::BandLength.
    double band_width{100.0};
    /// Lower bound r_t of the retained tensile stiffness fraction 1 − d [-]; 10⁻⁶ by default,
    /// clamped to [10⁻⁸, 1].
    double tension_floor{1.0e-6};
    /// Fraction ρ of the compressive stress carried across a fully open crack [-]; 0.05 by
    /// default, clamped to [10⁻⁶, 1].
    double compression_transfer{0.05};
    /// Strain at the peak compressive stress ε_c0 < 0 [-]; −0.002 by default. Its magnitude is
    /// used, floored at 10⁻¹².
    double peak_strain{-0.002};
    /// Residual compressive strength as a fraction r_c of f'c [-]; 0.20 by default, clamped to
    /// [10⁻⁸, 1].
    double residual_strength{0.20};
    /// Slope Z of the descending compression branch [-]; empty, the default, selects the
    /// unconfined Kent–Park slope from f'c and ε_c0. A value that is not positive and finite
    /// selects it as well.
    std::optional<double> z_slope{};
    /// Shear retention of a crack, clamped by admissible(). The default decays exponentially
    /// from β₀ = 0.20 to β_∞ = 0.20, that is, keeps 0.20. closure_scale is also the lower bound m
    /// of the closure strain ε_cl in units of ε_cr. FixedCrackBand3D reads no strut strain, so
    /// the strut shield does not act there.
    ShearRetention shear{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const CrackBandParameters&) const = default;
};

} // namespace fall_n::mat
