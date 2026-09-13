#ifndef FALL_N_REDUCED_RC_COLUMN_PROTOCOL_CSV_HH
#define FALL_N_REDUCED_RC_COLUMN_PROTOCOL_CSV_HH

// =============================================================================
//  ReducedRCColumnProtocolCsv.hh
// =============================================================================
//
//  Reader for prescribed displacement histories driving the reduced RC
//  column benchmarks. The primary format is the PEER SPD digitized-history
//  layout used by the F1 experimental campaign:
//
//      "Tanaka 90, Specimen 6"        <- title line (ignored)
//      782                            <- sample count line (ignored)
//      0	0                          <- tab-separated  disp  force
//      0.10915	14.697
//      ...
//
//  Any line whose first two tokens parse as numbers contributes its FIRST
//  token as a displacement sample; every other line is skipped. Tokens may
//  be separated by tabs, commas, or spaces. An optional stride subsamples
//  long histories, always keeping the final sample.
//
// =============================================================================

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fall_n::validation_reboot {

[[nodiscard]] inline std::vector<double>
read_prescribed_displacement_history(const std::string& path,
                                     double unit_scale_to_m,
                                     int stride)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(
            "Cannot open prescribed protocol file: " + path);
    }

    std::vector<double> samples_m;
    std::string line;
    while (std::getline(in, line)) {
        for (char& c : line) {
            if (c == '\t' || c == ',') {
                c = ' ';
            }
        }
        std::istringstream tokens(line);
        double displacement = 0.0;
        double second = 0.0;
        if (tokens >> displacement && tokens >> second) {
            samples_m.push_back(displacement * unit_scale_to_m);
        }
    }

    if (samples_m.size() < 2u) {
        throw std::runtime_error(
            "Prescribed protocol file yielded fewer than two samples: " +
            path);
    }

    if (stride > 1) {
        std::vector<double> reduced;
        reduced.reserve(samples_m.size() / static_cast<std::size_t>(stride) +
                        2u);
        for (std::size_t i = 0; i < samples_m.size();
             i += static_cast<std::size_t>(stride)) {
            reduced.push_back(samples_m[i]);
        }
        if (reduced.back() != samples_m.back()) {
            reduced.push_back(samples_m.back());
        }
        samples_m = std::move(reduced);
    }

    return samples_m;
}

} // namespace fall_n::validation_reboot

#endif // FALL_N_REDUCED_RC_COLUMN_PROTOCOL_CSV_HH
