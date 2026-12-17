#pragma once

/// \file
/// io::ElementRecorder, an observer that records section resultants of chosen elements.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/solve/Observer.hh>
#include "../post-processing/StateQuery.hh"
#include "../post-processing/VTK/PVDWriter.hh"
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io {

// ═════════════════════════════════════════════════════════════════════════════
//  4. ElementRecorder
// ═════════════════════════════════════════════════════════════════════════════
//
//  Records per-element section resultants (axial force, shear, moments)
//  at each time step for selected elements.  Works with any element that
//  exposes sections() → vector<MaterialSection>, each with section_snapshot().
//
//  For beam elements, records:  N, Vy, Vz, Mx, My, Mz  (from snapshot)
//  For shell elements, records: Nxx, Nyy, Nxy, Mxx, Myy, Mxy (TODO)

template <typename ModelT>
class ElementRecorder : public solve::Observer<ModelT> {
public:
    /// Single record at one time instant for one element's first section.
    struct SectionRecord {
        double E;               // Young's modulus
        double G;               // Shear modulus
        double area;            // Cross-section area
        double Iy;              // Moment of inertia Iy
        double Iz;              // Moment of inertia Iz
        double J;               // Torsion constant
    };

private:
    std::vector<std::size_t>                    element_indices_;  // indices into model.elements()
    std::vector<std::vector<SectionRecord>>     data_;             // data_[elem_idx][sample]
    std::vector<double>                         times_;
    int                                         interval_;

public:
    explicit ElementRecorder(std::vector<std::size_t> element_indices,
                             int interval = 1)
        : element_indices_(std::move(element_indices))
        , data_(element_indices_.size())
        , interval_{interval}
    {}

    void on_start([[maybe_unused]] const ModelT& model) override {
        std::println("  ── Observer: ElementRecorder ({} elements, every {} steps) ──",
                     element_indices_.size(), interval_);
    }

    void on_step(const solve::StepEvent& ev,
                 const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        times_.push_back(ev.time);

        const auto& elements = model.elements();

        for (std::size_t i = 0; i < element_indices_.size(); ++i) {
            std::size_t eidx = element_indices_[i];
            SectionRecord rec{};

            if (eidx < elements.size()) {
                const auto& elem = elements[eidx];
                auto snapshots = elem.section_snapshots();

                if (!snapshots.empty() && snapshots[0].has_beam()) {
                    const auto& sec = *snapshots[0].beam;
                    rec.E    = sec.young_modulus;
                    rec.G    = sec.shear_modulus;
                    rec.area = sec.area;
                    rec.Iy   = sec.moment_y;
                    rec.Iz   = sec.moment_z;
                    rec.J    = sec.torsion_constant;
                }
            }

            data_[i].push_back(rec);
        }
    }

    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── ElementRecorder: {} samples × {} elements ──",
                     times_.size(), element_indices_.size());
    }

    [[nodiscard]] std::span<const double> times() const noexcept { return times_; }
    [[nodiscard]] std::span<const SectionRecord> history(std::size_t elem) const { return data_.at(elem); }

    void write_csv(const std::string& filename) const {
        std::ofstream ofs(filename);
        if (!ofs) return;

        ofs << "time";
        for (std::size_t i = 0; i < element_indices_.size(); ++i)
            ofs << std::format(",elem{}_E,elem{}_A,elem{}_Iy,elem{}_Iz",
                               element_indices_[i], element_indices_[i],
                               element_indices_[i], element_indices_[i]);
        ofs << '\n';

        for (std::size_t s = 0; s < times_.size(); ++s) {
            ofs << std::format("{:.8e}", times_[s]);
            for (std::size_t i = 0; i < element_indices_.size(); ++i) {
                const auto& r = data_[i][s];
                ofs << std::format(",{:.8e},{:.8e},{:.8e},{:.8e}",
                                   r.E, r.area, r.Iy, r.Iz);
            }
            ofs << '\n';
        }
    }
};

}  // namespace fall_n::io
