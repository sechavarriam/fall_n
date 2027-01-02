// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::fe2::CoupledModel, the data of a two-scale FE² problem: the bridge to the macro model
/// and, for every coupling site, the Site and the local model that represents it. fe2::Analysis
/// owns one and drives it [FeyelChaboche2000_FE2].

#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/LocalModel.hh>

namespace fall_n::fe2 {

/// Bridge that samples the section kinematics of a macro beam at any stations through
/// extract_profile(element_id, stations), convertible to std::vector<SectionKinematics>.
///
/// fe2::Analysis drives a LayerDriven local model with that profile when its bridge models it.
/// BeamBridge models it.
///
/// \tparam B  bridge type
template <typename B>
concept ProfileBridge = requires(B& bridge, std::span<const double> stations) {
    {
        bridge.extract_profile(std::size_t{}, stations)
    } -> std::convertible_to<std::vector<SectionKinematics>>;
};

/// Bridge to the macro model, coupling sites and local models of a two-scale FE² problem.
///
/// Site i (sites()[i]) is the section integration point of a macro beam that the local model
/// local(i) represents. add(site, model) keeps the model of the site, and add(site) is for a site
/// whose model lives on another rank (fe2::RankExecutor). locals() are the models of this rank,
/// all of them unless some site was added without one; the non-const accessors let a caller
/// change one sequence without the other (not checked).
///
/// fe2::Analysis calls four members of the bridge: extract(site), which returns the
/// fe2::SectionState (generalized strain and resultants) of a site; inject(response) and
/// clear(site), which set and remove the homogenized section law at a site; and
/// extract_ends(element_id), which returns the fe2::BeamEnds of a macro beam.
/// extract_profile(element_id, stations) is used when the bridge has it (ProfileBridge).
/// fe2::BeamBridge provides all five.
///
/// \tparam Bridge  bridge to the macro model with the members above; held by value
/// \tparam Local   local model type; models fe2::LocalModel
template <typename Bridge, LocalModel Local>
class CoupledModel {
    Bridge macro_bridge_;               ///< bridge to the macro model, owned
    std::vector<Site> sites_{};         ///< coupling sites, those of every rank
    std::vector<Local> local_models_{}; ///< local models of this rank, owned, in site order
    /// Index into local_models_ of the model of each site, or npos_ when this rank has none.
    std::vector<std::size_t> local_index_{};

    static constexpr std::size_t npos_ = static_cast<std::size_t>(-1); ///< site without a model

public:
    using bridge_type = Bridge; ///< type of the bridge to the macro model
    using local_type = Local;   ///< type of the local models

    /// Coupled model with no site.
    ///
    /// \param macro_bridge  bridge to the macro model, moved in
    explicit CoupledModel(Bridge macro_bridge) : macro_bridge_{std::move(macro_bridge)} {}

    /// Coupled model with one site per entry of locals, in the order of locals.
    ///
    /// Each entry pairs the coupling site with the local model that represents it, as add()
    /// takes them. Both template arguments deduce:
    ///
    /// \code
    /// std::vector<std::pair<fe2::Site, Local>> locals;
    /// locals.emplace_back(bridge.find_site(element_id), std::move(local));
    /// fe2::CoupledModel sites{bridge, std::move(locals)};
    /// \endcode
    ///
    /// \param macro_bridge  bridge to the macro model, moved in
    /// \param locals        site and local model of every coupling site, moved in
    CoupledModel(Bridge macro_bridge, std::vector<std::pair<Site, Local>> locals)
        : macro_bridge_{std::move(macro_bridge)}
    {
        sites_.reserve(locals.size());
        local_models_.reserve(locals.size());
        for (auto& [site, model] : locals) {
            add(std::move(site), std::move(model));
        }
    }

    /// Appends a coupling site and the local model that represents it.
    ///
    /// \param site   section integration point of the macro beam, moved in
    /// \param model  local model of the site, moved in
    /// \post num_sites() is one larger (not checked)
    void add(Site site, Local model)
    {
        sites_.push_back(std::move(site));
        local_index_.push_back(local_models_.size());
        local_models_.push_back(std::move(model));
    }

    /// Appends a coupling site whose local model lives on another rank.
    ///
    /// \param site  section integration point of the macro beam, moved in
    void add(Site site)
    {
        sites_.push_back(std::move(site));
        local_index_.push_back(npos_);
    }

    /// Number of sites [-], those of every rank.
    [[nodiscard]] std::size_t num_sites() const noexcept { return sites_.size(); }

    /// Local model of a site, or null when it lives on another rank.
    ///
    /// \param site  index of the site [-]
    /// \pre site < num_sites() (not checked)
    [[nodiscard]] Local* local(std::size_t site) noexcept
    {
        const std::size_t i = local_index_[site];
        return i == npos_ ? nullptr : &local_models_[i];
    }
    /// The same, read-only.
    [[nodiscard]] const Local* local(std::size_t site) const noexcept
    {
        const std::size_t i = local_index_[site];
        return i == npos_ ? nullptr : &local_models_[i];
    }

    /// Position in locals() of the local model of a site.
    ///
    /// \param site  index of a site whose local model is on this rank (not checked)
    [[nodiscard]] std::size_t local_index(std::size_t site) const noexcept
    {
        return local_index_[site];
    }

    /// Bridge to the macro model.
    [[nodiscard]] auto& bridge() noexcept { return macro_bridge_; }
    /// Bridge to the macro model, read-only.
    [[nodiscard]] const auto& bridge() const noexcept { return macro_bridge_; }

    /// Local models of this rank, in site order.
    [[nodiscard]] auto& locals() noexcept { return local_models_; }
    /// Local models of this rank, in site order, read-only.
    [[nodiscard]] const auto& locals() const noexcept { return local_models_; }

    /// Coupling sites, those of every rank.
    [[nodiscard]] auto& sites() noexcept { return sites_; }
    /// Coupling sites, those of every rank, read-only.
    [[nodiscard]] const auto& sites() const noexcept { return sites_; }

    /// Coupling site i.
    ///
    /// \param i  index of the site [-]
    /// \pre i < sites().size() (checked: at() throws std::out_of_range, and because the function
    ///      is noexcept the throw terminates the program)
    [[nodiscard]] Site& site(std::size_t i) noexcept { return sites_.at(i); }

    /// Coupling site i, read-only.
    ///
    /// \param i  index of the site [-]
    /// \pre i < sites().size() (checked: an index out of range terminates the program)
    [[nodiscard]] const Site& site(std::size_t i) const noexcept { return sites_.at(i); }
};

} // namespace fall_n::fe2
