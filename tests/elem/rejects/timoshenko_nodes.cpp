// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// elem::TimoshenkoBeam needs at least two nodes (requires N >= 2): its N - 1 tying points of the
// transverse shear are the integration stations.

#include <fall_n/elem/TimoshenkoBeam.hh>

using Rejected = fall_n::elem::TimoshenkoBeam<1>;

static_assert(sizeof(Rejected) > 0);
