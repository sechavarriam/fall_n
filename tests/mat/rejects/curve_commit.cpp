// mat::commit_protocol_step advances a site along a strain path through site.commit(k); a site
// without commit is rejected.

#include <fall_n/mat/sample_curve.hh>

namespace fall_n_test::mat_rejects {

struct ReadOnlySite {};

void advance(ReadOnlySite& site)
{
    fall_n::mat::commit_protocol_step(site, 1.0e-3);
}

}  // namespace fall_n_test::mat_rejects
