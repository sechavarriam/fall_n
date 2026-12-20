// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Default materials of the continuum local models of fe2: Ko–Bathe 3D concrete for the cells
/// [Ko-Bathe2026_NewConcreteMaterialModel] and Menegotto–Pinto steel for the embedded bars
/// [MenegottoPinto1973_SteelHysteresis], each built once from its parameters. A local model
/// copies the material once per element, and a copy of a Material is deep, so every element
/// starts from the same virgin state and keeps its own history.

#include <optional>
#include <utility>

#include <fall_n/Material.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StressUpdate.hh>

namespace fall_n::rc::detail {

/// Ko–Bathe 3D concrete of a continuum local model, as make_concrete builds it.
///
/// fc_MPa, ft_ratio, Gf_Nmm and lb_mm are the fields of mat::KoBatheSpec, in its units (MPa,
/// N/mm, mm). The fields follow the order of use: the input of the law, then its crack
/// stabilization, its material tangent and its options.
struct KoBatheConcrete {
    /// f'c, compressive strength [F/L²] in MPa; 0 by default, which the caller must replace.
    double fc_MPa{0.0};
    /// Tensile ratio t_p = f_t/f'c [-]; empty, the default, selects the automatic ratio of
    /// mat::KoBatheParameters.
    std::optional<double> ft_ratio{};
    /// G_f, fracture energy [F/L] in N/mm; 0.06 by default.
    double Gf_Nmm{0.06};
    /// l_b, crack band length [L] in mm; 100 by default.
    double lb_mm{100.0};
    /// Crack stabilization of the law; CrackStabilization::stabilized_default() by
    /// default.
    mat::CrackStabilization stabilization{mat::CrackStabilization::stabilized_default()};
    /// Material tangent of the law; mat::Tangent::secant by default.
    /// mat::Tangent::central_fallback selects the adaptive numerical tangent.
    mat::Tangent tangent{mat::Tangent::secant};
    /// Options of the law; mat::KoBathe3DOptions{} by default.
    mat::KoBathe3DOptions options{};
};

/// Parameters of the default bars of a continuum local model: E_s = 200000 MPa, f_y = 420 MPa,
/// b = 0.01, and the defaults of mat::MenegottoPintoParameters for the rest (R₀ = 20,
/// c_R1 = 18.5, c_R2 = 0.15, no isotropic hardening).
inline constexpr mat::MenegottoPintoParameters local_steel{.E = 200000.0, .fy = 420.0, .b = 0.01};

/// Parameters of the Ko–Bathe law of `concrete`.
///
/// \param concrete  concrete of the local model
/// \return mat::KoBatheParameters for f'c, t_p, G_f and l_b
[[nodiscard]] inline mat::KoBatheParameters parameters(const KoBatheConcrete& concrete)
{
    return mat::KoBatheParameters{mat::KoBatheSpec{.fc_MPa = concrete.fc_MPa,
                                                   .ft_ratio = concrete.ft_ratio,
                                                   .Gf_Nmm = concrete.Gf_Nmm,
                                                   .lb_mm = concrete.lb_mm}};
}

/// Ko–Bathe 3D concrete with the inelastic stress update, at its virgin state.
///
/// \param concrete  parameters, stabilization, tangent and options of the law
/// \return the material that every concrete cell copies
[[nodiscard]] inline Material<mat::Solid3D> make_concrete(const KoBatheConcrete& concrete)
{
    mat::KoBathe3D law{parameters(concrete), concrete.stabilization, concrete.options};
    law.set_tangent_mode(concrete.tangent);
    mat::InelasticMaterial<mat::KoBathe3D> instance{std::move(law)};
    return Material<mat::Solid3D>{instance, mat::InelasticUpdate{}};
}

/// Menegotto–Pinto steel with the inelastic stress update, at its virgin state.
///
/// \param steel  parameters of the law; local_steel by default
/// \return the material that every bar cell copies
[[nodiscard]] inline Material<mat::Uniaxial>
make_steel(const mat::MenegottoPintoParameters& steel = local_steel)
{
    mat::InelasticMaterial<mat::MenegottoPinto> instance{mat::MenegottoPinto{steel}};
    return Material<mat::Uniaxial>{std::move(instance), mat::InelasticUpdate{}};
}

} // namespace fall_n::rc::detail
