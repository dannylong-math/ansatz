#include <boost/ut.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/linalg/basis.hpp>
#include <ansatz/linalg/vector.hpp>

#include "ring.hpp"

#include <cstddef>
#include <vector>

namespace {
using namespace boost::ut;
namespace linalg = ansatz::linalg;

const suite<"basis on several ranks"> basis_ranks_suite = [] {
  tag("fn:ansatz::linalg::Basis::operator[]") / "a basis vector gets ghost values of its own"_test = [] {
    const Ring ring(false);
    linalg::Basis basis = ring.layout().create_basis<float>(3);
    auto x = ring.create_vector<double>();
    const std::vector<int> own = ring.owned(ring.rank());
    std::size_t next = 0;
    for (double& value : x.owned_values()) { value = own[next++ / 2]; }
    for (int j = 0; j < 3; ++j) { basis.set(j, j + 1, x); }
    basis[1].refresh_ghosts();
    const std::vector<int> ghosts = ring.ghosts(ring.rank());
    for (std::size_t i = 0; i != 2 * ghosts.size(); ++i) {
      const std::size_t place = x.owned_values().size() + i;
      expect(that % basis[1].values()[place] == static_cast<float>(2 * ghosts[i / 2])) << "i=" << i;
      expect(that % basis[0].values()[place] == 0.0F) << "the others are left alone, i=" << i;
      expect(that % basis[2].values()[place] == 0.0F) << "the others are left alone, i=" << i;
    }
  };
};
}  // namespace
