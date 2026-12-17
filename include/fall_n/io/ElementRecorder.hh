#pragma once

/// \file
/// io::ElementRecorder, an observer that samples the elastic properties of the first section
/// station of chosen beam elements (E, G, A, I_y, I_z, J) and writes part of them as CSV.
/// Known limitation: it records no section resultants, and it does not compile once
/// instantiated (see the class comment).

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
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io {

/// Observer that samples, every interval steps, the elastic properties of the first section
/// station of chosen elements.
///
/// At each recorded step it reads section_snapshots() of every chosen element and copies the
/// mat::BeamSnapshot of the first station into a SectionRecord; an element without a beam
/// snapshot, or an index past the end of model.elements(), records zeros.
///
/// Known limitation: it records section properties, which do not follow the state of the
/// section (for a fiber section E is the area-weighted mean of the initial fiber moduli),
/// and not the section resultants N, V_y, V_z, M_x, M_y, M_z; the recorded history is flat.
/// Known limitation: on_step reads the members moment_y and moment_z of mat::BeamSnapshot,
/// which declares inertia_y and inertia_z instead, so the class does not compile once it is
/// instantiated.
///
/// \tparam ModelT  model type of the analysis whose elements() have section_snapshots(), such
///                 as a model of elem::StructuralElement
template <typename ModelT>
class ElementRecorder : public solve::Observer<ModelT> {
public:
    /// Elastic properties of the first section station of one element at one sample, copied
    /// from mat::BeamSnapshot; all zero when the element has no beam snapshot.
    struct SectionRecord {
        double E;               ///< Young's modulus E [F/L²]
        double G;               ///< shear modulus G [F/L²]; not written by write_csv
        double area;            ///< cross-section area A [L²]
        double Iy;              ///< second moment of area I_y about the local y axis [L⁴]
        double Iz;              ///< second moment of area I_z about the local z axis [L⁴]
        double J;               ///< Saint-Venant torsion constant J [L⁴]; not written by write_csv
    };

private:
    std::vector<std::size_t>                    element_indices_;  ///< positions in model.elements()
    std::vector<std::vector<SectionRecord>>     data_;             ///< data_[i][s], element i at sample s
    std::vector<double>                         times_;            ///< time of each sample, [T] or [-]
    int                                         interval_;         ///< recording period in steps [-]

public:
    /// Recorder of the given elements, sampled every interval steps.
    ///
    /// \param element_indices  positions in model.elements() of the recorded elements
    /// \param interval         recording period in steps [-]
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    explicit ElementRecorder(std::vector<std::size_t> element_indices,
                             int interval = 1)
        : element_indices_(std::move(element_indices))
        , data_(element_indices_.size())
        , interval_{interval}
    {}

    /// Prints a header line with the number of elements and the interval. The batch entry
    /// points of the analyses call it once before the first step.
    void on_start([[maybe_unused]] const ModelT& model) override {
        std::println("  ── Observer: ElementRecorder ({} elements, every {} steps) ──",
                     element_indices_.size(), interval_);
    }

    /// Records the time and one SectionRecord per element when the step number is a multiple
    /// of interval. The analyses call it after every converged step, once the model holds the
    /// converged state.
    ///
    /// \param ev     step number and time of the step
    /// \param model  the model at the converged state, read only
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

    /// Prints the number of samples and elements. The batch entry points of the analyses call
    /// it once when the run ends.
    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── ElementRecorder: {} samples × {} elements ──",
                     times_.size(), element_indices_.size());
    }

    /// Time of each sample: physical time [T] under DynamicAnalysis, load parameter [-] under
    /// NonlinearAnalysis.
    [[nodiscard]] std::span<const double> times() const noexcept { return times_; }
    /// Records of one element, in the order of times().
    ///
    /// \param elem  position of the element in the list given to the constructor
    /// \throws std::out_of_range when elem is not below that list's size
    [[nodiscard]] std::span<const SectionRecord> history(std::size_t elem) const { return data_.at(elem); }

    /// Writes the records as CSV.
    ///
    /// The header is `time`, then `elem<i>_E,elem<i>_A,elem<i>_Iy,elem<i>_Iz` for every
    /// element, with i its position in model.elements(); G and J are not written. Each row
    /// holds one sample in the format {:.8e}. Known limitation: when the file cannot be opened
    /// the function returns without writing and without an error.
    ///
    /// \param filename  path of the file; its directory must exist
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
