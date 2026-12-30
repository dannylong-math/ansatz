// What every mesh has to do, beyond having the members that phys::Topology lists.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/phys/concepts.hpp>

// The cells of this rank, then its ghost cells, are numbered from 0 without gaps.
template <ansatz::phys::Topology M>
void check_topology(const M& mesh) {
  using boost::ut::expect;
  using boost::ut::that;
  const auto [owned_begin, owned_end] = mesh.owned_cells();
  const auto [ghost_begin, ghost_end] = mesh.ghost_cells();
  expect(that % owned_begin == 0);
  expect(that % owned_end >= owned_begin);
  expect(that % ghost_begin == owned_end);
  expect(that % ghost_end >= ghost_begin);
}
