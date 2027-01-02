// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// An element that kept gather(Vec), the signature of fall_n 0.2, would lose elem::Gathering
// without a diagnostic. fall_n::Model rejects it with a message that names the members.

#include <cstddef>

#include <petsc.h>

#include <Eigen/Dense>

#include <fall_n/Model.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/petsc/vec.hh>

namespace {

struct RawGatherer {
    using space_type = fall_n::mat::Solid3D;
    static constexpr std::size_t ndof = 3;
    Eigen::VectorXd gather(Vec) const { return {}; }
};

} // namespace

using Rejected = fall_n::Model<RawGatherer>;

static_assert(sizeof(Rejected) > 0);
