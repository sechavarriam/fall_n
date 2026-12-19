// elem::Truss supports planar and spatial models only; a one-dimensional space is rejected.

#include <fall_n/elem/Truss.hh>

static_assert(sizeof(fall_n::elem::Truss<1>) > 0);
