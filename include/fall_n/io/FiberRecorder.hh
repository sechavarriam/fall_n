// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::FiberRecorder, an observer that records the axial strain and stress history of the
/// fibers of chosen fiber-section elements [Spacone1996_FibreBeamColumnModel] and writes, per
/// material class, the histories of the fibers with the largest demand ratio; FiberMaterialClass
/// and FiberClassifier, the class of a fiber and the callable that assigns it; and fiber_schema
/// and fiber_csv_columns, the layout of its CSV files.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>
#include <fall_n/io/detail/output_file.hh>
#include <fall_n/Element.hh>
#include <fall_n/util/Label.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io {

/// Material class of a fiber, as a FiberClassifier assigns it; it selects the CSV file of the
/// fiber.
enum class FiberMaterialClass {
    concrete, ///< concrete fiber, written to `<basename>_concrete.csv`
    steel,    ///< reinforcing steel fiber, written to `<basename>_steel.csv`
    unknown   ///< unclassified fiber; recorded but never written
};

/// Label table of FiberMaterialClass: "concrete", "steel" and "unknown", the values of the
/// role column of the fiber CSV. Found by argument-dependent lookup (util::Labelled).
[[nodiscard]] constexpr std::array<util::Label<FiberMaterialClass>, 3>
labels(FiberMaterialClass) noexcept
{
    using enum FiberMaterialClass;
    return {{{concrete, "concrete"}, {steel, "steel"}, {unknown, "unknown"}}};
}
static_assert(util::is_complete(labels(FiberMaterialClass{})));

/// Label of a material class, as listed by labels(FiberMaterialClass).
[[nodiscard]] constexpr std::string_view to_string(FiberMaterialClass material_class) noexcept
{
    return util::to_string(material_class);
}

/// Version id of the layout of the fiber CSV files: long format, one row per recorded step
/// and fiber, with the columns fiber_csv_columns. The number after the slash grows when a
/// column name or meaning changes. The files do not carry the id; tests/data/schema.txt
/// lists it with the columns.
inline constexpr std::string_view fiber_schema{"fall_n.csv.fiber/1"};

/// Columns of the fiber CSV files, in order: time, the time of the step, [T] or the load
/// parameter [-]; element, the position of the element in model.elements(); point, the index
/// of the section station in the element; fiber, the index of the fiber in the station; role,
/// the label of FiberMaterialClass; y and z, the fiber centroid in the section frame [L];
/// area, the fiber area [L²]; strain_xx, the axial strain ε [-]; stress_xx, the axial stress
/// σ [F/L²].
inline constexpr std::array<std::string_view, 10> fiber_csv_columns{
    "time", "element", "point", "fiber", "role", "y", "z", "area", "strain_xx", "stress_xx"};

/// Callable that assigns a FiberMaterialClass to a fiber.
///
/// The recorder calls it once per fiber, when it discovers the fibers, with the position of
/// the element in model.elements(), the index of the section station in the element, the
/// index of the fiber in the station, the fiber centroid y and z in the section frame [L] and
/// the fiber area [L²]. The library provides no default; a caller can classify, for example,
/// by fiber area.
using FiberClassifier = std::function<FiberMaterialClass(std::size_t element_index,
                                                         std::size_t gp_index,
                                                         std::size_t fiber_index,
                                                         double y,
                                                         double z,
                                                         double area)>;

/// Observer that records the axial strain and stress history of the fibers of chosen elements
/// and reports, per material class, the fibers with the largest demand ratio.
///
/// On the first recorded step of a run it enumerates every fiber of every section station of
/// the target elements, read from section_snapshots(), and classifies each fiber with the
/// classifier. The tracked fibers are then fixed for the run. Every recorded step appends the time, the
/// strain ε and the stress σ to every tracked fiber. on_end evaluates the demand criterion
/// once, on the final state, stores the ratio of each fiber in FiberTrack::peak, and logs
/// the top fibers at util::Level::info; top() and write_hysteresis_csv rank by that value.
///
/// Known limitation: every fiber of every target element is kept in memory for every recorded
/// step, not only the top_n of each class.
/// peak is the ratio at the final state. With solve::PointDemand and materials that carry
/// mat::Envelope it is the envelope over the run, and without the envelope it is the demand of
/// the last step. It stays 0 for a criterion without fiber ratios
/// (FailureCriterion::evaluate_fibers returns none by default); the ranking of equal ratios is
/// unspecified.
///
/// The class does not derive from solve::Observer. Its three hooks have the signatures of that
/// protocol, so it can be a part of solve::Observers or be wrapped by
/// solve::detail::make_callbacks, but solve::ObserverList does not accept it.
///
/// On a model with several ranks the elements are named by their place in the whole model,
/// Model::global_element_index. Each rank records the fibers of its elements and on_end gives
/// every rank the tracks of all, so top() and tracks() are those of the whole model after the run,
/// and rank 0 writes the files. With the scope petsc::Scope::this_rank the elements are those of
/// the rank, named by their index in model.elements(), and each rank writes what it is asked for.
///
/// \tparam ModelType  model type of the analysis whose elements() are Element<3>, the handle
///                 with section_snapshots() that FailureCriterion::evaluate_fibers takes
template <typename ModelType>
class FiberRecorder {

    // ── Per-fiber history ────────────────────────────────────────

    /// Position, class, ratio and history of one tracked fiber.
    struct FiberTrack {
        std::size_t element{0};           ///< the element, named as the class says
        std::size_t point_id{0};          ///< index of the section station in the element
        std::size_t fiber{0};             ///< index of the fiber in the station
        double y{0.0}, z{0.0}, area{0.0}; ///< centroid y, z [L] and area [L²] at discovery
        FiberMaterialClass role{FiberMaterialClass::unknown}; ///< class from the classifier
        double peak{0.0};               ///< demand ratio at the final state [-], set by on_end
        std::vector<double> times{};    ///< time of each recorded step, [T] or [-]
        std::vector<double> strains{};  ///< axial strain ε at each recorded step [-]
        std::vector<double> stresses{}; ///< axial stress σ at each recorded step [F/L²]
    };

    // ── Configuration ────────────────────────────────────────────

    std::unique_ptr<solve::FailureCriterion>
        criterion_;                            ///< the demand criterion, a clone owned here
    FiberClassifier classifier_;               ///< assigns the class of each fiber
    std::vector<std::size_t> target_elements_; ///< elements to monitor; empty for every one
    std::size_t top_n_;                        ///< fibers per class reported and written [-]
    int interval_;                             ///< recording period in steps [-]
    petsc::Scope scope_;                       ///< whose elements are named

    // ── State ────────────────────────────────────────────────────

    /// An element that this rank records.
    struct Target {
        std::size_t position; ///< index in model.elements()
        std::size_t name;     ///< the element in the tracks
    };

    std::vector<Target> targets_;             ///< the monitored elements of this rank
    std::vector<FiberTrack> all_tracks_;      ///< every fiber found on this rank, in that order
    std::vector<FiberTrack> gathered_tracks_; ///< those of every rank after a run on several
    bool tracks_frozen_{false};               ///< true once the fibers of the run are known
    bool is_writer_{true};                    ///< this rank writes the files

public:
    /// Recorder that ranks the fibers of the target elements with a clone of criterion.
    ///
    /// \param criterion        demand criterion that ranks the fibers; the recorder keeps a clone
    /// \param classifier       callable that assigns the material class of each fiber
    /// \param target_elements  the monitored elements, by their index in model.elements() or, on
    ///                         several ranks, by their place in the whole model; empty selects
    ///                         every element, and an element without fibers adds no track
    /// \param top_n            number of fibers per material class reported and written [-]
    /// \param interval         recording period in steps [-]
    /// \param scope            the elements of every rank of the model, or those of this rank
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    FiberRecorder(const solve::FailureCriterion& criterion,
                  FiberClassifier classifier,
                  std::vector<std::size_t> target_elements = {},
                  std::size_t top_n = 5,
                  int interval = 1,
                  petsc::Scope scope = petsc::Scope::all_ranks)
        : criterion_{criterion.clone()},
          classifier_{std::move(classifier)},
          target_elements_{std::move(target_elements)},
          top_n_{top_n},
          interval_{interval},
          scope_{scope}
    {
    }

    /// Logs a header line at util::Level::info and drops the tracks of an earlier run. The batch entry points of the analyses call it once before the first step.
    ///
    /// \param model  the model of the analysis, read only
    void on_start([[maybe_unused]] const ModelType& model)
    {
        util::info("io::FiberRecorder", "Observer: FiberRecorder (top-{}/material, every {} steps)",
                   top_n_, interval_);
        all_tracks_.clear();
        gathered_tracks_.clear();
        tracks_frozen_ = false;
    }

    /// When the step number is a multiple of interval, discovers the fibers if this is the
    /// first recorded step of the run, then appends the strain and stress of every tracked
    /// fiber. The analyses call it after every converged step, once the model holds the
    /// converged state.
    ///
    /// \param ev     step number and time of the step
    /// \param model  the model at the converged state, read only
    void on_step(const solve::StepEvent& ev, const ModelType& model)
    {
        if (ev.step % interval_ != 0)
            return;

        const auto& elements = model.elements();

        gathered_tracks_.clear(); // a run that goes on after on_end
        if (!tracks_frozen_) {
            // First recorded step of the run: enumerate and classify the fibers.
            find_targets(model);
            discover_fibers(elements, model.displacement());
            tracks_frozen_ = true;
        }

        // Record (ε, σ) for all tracked fibers
        record_step(ev.time, elements, model.displacement());
    }

    /// Sets the peak of every fiber from the criterion at the final state and logs the top
    /// concrete and steel fibers at util::Level::info. The batch entry points of the analyses call it once when the
    /// run ends.
    ///
    /// \param model  the model at the final state, read only
    void on_end(const ModelType& model)
    {
        // Ratio of each fiber at the final state
        update_peak_damage(model.elements(), model.displacement());
        gather_tracks(model);

        auto top_concrete = top(FiberMaterialClass::concrete);
        auto top_steel = top(FiberMaterialClass::steel);

        util::info("io::FiberRecorder", "FiberRecorder: final report");
        util::info("io::FiberRecorder", "Tracked {} fibers total", tracks().size());
        log_top_fibers("Concrete", top_concrete);
        log_top_fibers("Steel", top_steel);
    }

    // ── Query API ────────────────────────────────────────────────

    /// The fibers of one material class with the largest peak, in decreasing order of peak.
    ///
    /// \param mat  material class
    /// \return at most top_n pointers into tracks(), valid until the next on_start
    [[nodiscard]] std::vector<const FiberTrack*> top(FiberMaterialClass mat) const
    {
        std::vector<const FiberTrack*> result;
        for (const auto& t : tracks())
            if (t.role == mat)
                result.push_back(&t);

        std::sort(result.begin(), result.end(),
                  [](const auto* a, const auto* b) { return a->peak > b->peak; });

        if (result.size() > top_n_)
            result.resize(top_n_);

        return result;
    }

    /// Every tracked fiber, in discovery order: by target element, then station, then fiber.
    [[nodiscard]] const std::vector<FiberTrack>& tracks() const noexcept
    {
        return gathered_tracks_.empty() ? all_tracks_ : gathered_tracks_;
    }

    // ── CSV export ───────────────────────────────────────────────

    /// Writes the top concrete and steel fibers to `<basename>_concrete.csv` and
    /// `<basename>_steel.csv`, in the layout fiber_schema.
    ///
    /// Each file has the header fiber_csv_columns and one row per recorded step and fiber,
    /// steps outer and fibers in ranking order; time, strain and stress in the format {:.8e},
    /// y, z and area in {:.6e}. A class without fibers writes no file, and Unknown
    /// fibers are never written.
    ///
    /// \param basename  path prefix of the two files; its directory is created when missing
    /// \throws fall_n::Error of kind io when a file cannot be written
    void write_hysteresis_csv(const std::string& basename) const
    {
        if (!is_writer_) {
            return;
        }
        write_material_csv(basename + "_concrete.csv", FiberMaterialClass::concrete);
        write_material_csv(basename + "_steel.csv", FiberMaterialClass::steel);
    }

private:
    /// Creates one track per fiber of every station of the target elements and classifies it.
    void discover_fibers(const auto& elements, petsc::DofField u_local)
    {
        for (const auto& [position, idx] : targets_) {
            auto snapshots = elements[position].section_snapshots(u_local);
            for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
                const auto& fibers = snapshots[gp].fibers;
                for (std::size_t fi = 0; fi < fibers.size(); ++fi) {
                    const auto& f = fibers[fi];
                    FiberTrack track;
                    track.element = idx;
                    track.point_id = gp;
                    track.fiber = fi;
                    track.y = f.y;
                    track.z = f.z;
                    track.area = f.area;
                    track.role = classifier_(idx, gp, fi, f.y, f.z, f.area);
                    all_tracks_.push_back(std::move(track));
                }
            }
        }
    }

    /// Appends the time and the strain and stress of every tracked fiber; a fiber whose
    /// element, station or fiber is not found records 0 for both.
    void record_step(double time, const auto& elements, petsc::DofField u_local)
    {
        // Section snapshots of each target element, taken once per step.
        struct ElementSnapshot {
            std::size_t elem_idx;                    ///< the element in the tracks
            std::vector<mat::SectionSnapshot> snaps; ///< one snapshot per section station
        };
        std::vector<ElementSnapshot> snap_cache;
        snap_cache.reserve(targets_.size());
        for (const auto& [position, idx] : targets_) {
            snap_cache.push_back({idx, elements[position].section_snapshots(u_local)});
        }

        for (auto& track : all_tracks_) {
            double strain = 0.0, stress = 0.0;

            // Find the snapshot for this track's element
            for (const auto& es : snap_cache) {
                if (es.elem_idx != track.element)
                    continue;
                if (track.point_id < es.snaps.size()) {
                    const auto& fibers = es.snaps[track.point_id].fibers;
                    if (track.fiber < fibers.size()) {
                        strain = fibers[track.fiber].strain_xx;
                        stress = fibers[track.fiber].stress_xx;
                    }
                }
                break;
            }

            track.times.push_back(time);
            track.strains.push_back(strain);
            track.stresses.push_back(stress);

            // peak is set by on_end, from the final state.
        }
    }

    /// Sets the peak of every track to the ratio that the criterion gives for its fiber at
    /// the current state; a track without a matching fiber ratio keeps its value.
    void update_peak_damage(const auto& elements, petsc::DofField u_local)
    {
        for (const auto& [position, idx] : targets_) {
            const auto demands = criterion_->evaluate_fibers(elements[position], idx, u_local);
            for (auto& track : all_tracks_) {
                if (track.element != idx) {
                    continue;
                }
                const auto match = std::ranges::find_if(demands, [&track](const auto& demand) {
                    return demand.point_id == track.point_id && demand.fiber == track.fiber;
                });
                if (match != demands.end()) {
                    track.peak = match->ratio;
                }
            }
        }
    }

    /// Finds the elements of this rank to record, in the order of the target elements or, without
    /// them, in that of the model.
    void find_targets(const ModelType& model)
    {
        const auto name_of = [&](std::size_t i) {
            return scope_ == petsc::Scope::all_ranks ? solve::detail::element_place(model, i) : i;
        };
        targets_.clear();
        const std::size_t count = model.elements().size();
        if (target_elements_.empty()) {
            for (std::size_t i = 0; i < count; ++i) {
                targets_.push_back({i, name_of(i)});
            }
            return;
        }
        std::map<std::size_t, std::size_t> position;
        for (std::size_t i = 0; i < count; ++i) {
            position.emplace(name_of(i), i);
        }
        for (const std::size_t name : target_elements_) {
            if (const auto found = position.find(name); found != position.end()) {
                targets_.push_back({found->second, name});
            }
        }
    }

    /// Position, class and length of a track, which travel among the ranks as bytes.
    struct TrackHead {
        std::uint64_t element;
        std::uint64_t point_id;
        std::uint64_t fiber;
        double y;
        double z;
        double area;
        double peak;
        FiberMaterialClass role;
        std::uint64_t num_samples;
    };

    /// Gives every rank the tracks of all, in the order of the target elements or of the whole
    /// model, and the files to rank 0. Nothing on one rank or in the scope this_rank.
    void gather_tracks(const ModelType& model)
    {
        const MPI_Comm comm = solve::detail::comm_of(model);
        if (scope_ == petsc::Scope::this_rank || petsc::detail::num_ranks(comm) == 1) {
            return;
        }
        is_writer_ = petsc::detail::is_first_rank(comm);

        std::vector<TrackHead> heads;
        std::vector<double> samples;
        for (const auto& t : all_tracks_) {
            heads.push_back({.element = t.element,
                             .point_id = t.point_id,
                             .fiber = t.fiber,
                             .y = t.y,
                             .z = t.z,
                             .area = t.area,
                             .peak = t.peak,
                             .role = t.role,
                             .num_samples = t.times.size()});
            for (const auto* series : {&t.times, &t.strains, &t.stresses}) {
                samples.insert(samples.end(), series->begin(), series->end());
            }
        }
        const auto all_heads = petsc::detail::gather_ranks(comm, std::span<const TrackHead>{heads});
        const auto values = petsc::detail::gather_ranks(comm, std::span<const double>{samples});

        gathered_tracks_.clear();
        auto next = values.values.begin();
        for (const auto& head : all_heads.values) {
            FiberTrack track;
            track.element = static_cast<std::size_t>(head.element);
            track.point_id = static_cast<std::size_t>(head.point_id);
            track.fiber = static_cast<std::size_t>(head.fiber);
            track.y = head.y;
            track.z = head.z;
            track.area = head.area;
            track.peak = head.peak;
            track.role = head.role;
            for (auto* series : {&track.times, &track.strains, &track.stresses}) {
                const auto end = next + static_cast<std::ptrdiff_t>(head.num_samples);
                series->assign(next, end);
                next = end;
            }
            gathered_tracks_.push_back(std::move(track));
        }
        const auto place = [this](const FiberTrack& track) {
            const auto found = std::ranges::find(target_elements_, track.element);
            return target_elements_.empty()
                       ? track.element
                       : static_cast<std::size_t>(found - target_elements_.begin());
        };
        std::ranges::stable_sort(gathered_tracks_, {}, place);
    }

    /// Logs the rank, element, station, fiber, centroid and peak of each fiber in the list at
    /// util::Level::info.
    void log_top_fibers(const char* label, const std::vector<const FiberTrack*>& fibers) const
    {
        if (!util::enabled(util::Level::info)) {
            return;
        }
        util::info("io::FiberRecorder", "Top {} {} fibers:", fibers.size(), label);
        for (std::size_t i = 0; i < fibers.size(); ++i) {
            const auto* t = fibers[i];
            util::info("io::FiberRecorder",
                       "#{}: elem {} GP {} fiber {} (y={:.4f}, z={:.4f}) damage={:.4f}", i + 1,
                       t->element, t->point_id, t->fiber, t->y, t->z, t->peak);
        }
    }

    /// Writes the CSV of one material class; see write_hysteresis_csv.
    void write_material_csv(const std::string& filename, FiberMaterialClass mat) const
    {
        auto fibers = top(mat);
        if (fibers.empty())
            return;

        constexpr std::string_view caller{"fall_n::io::FiberRecorder::write_hysteresis_csv"};
        std::ofstream ofs = detail::open_text(filename, caller);

        // One row per (time, fiber).
        for (std::size_t c = 0; c < fiber_csv_columns.size(); ++c) {
            ofs << (c == 0 ? "" : ",") << fiber_csv_columns[c];
        }
        ofs << '\n';
        const std::size_t n_steps = fibers[0]->times.size();
        for (std::size_t s = 0; s < n_steps; ++s) {
            for (const auto* t : fibers) {
                ofs << std::format("{:.8e},{},{},{},{},{:.6e},{:.6e},{:.6e},{:.8e},{:.8e}\n",
                                   t->times[s], t->element, t->point_id, t->fiber,
                                   to_string(t->role), t->y, t->z, t->area, t->strains[s],
                                   t->stresses[s]);
            }
        }
        detail::close_text(ofs, filename, caller);
    }
};

} // namespace fall_n::io
