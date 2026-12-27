// Shared by the tests that compare several ranks with one.
#pragma once

#include <boost/ut.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/mpi.hpp>
#include <ansatz/mesh/cartesian.hpp>

#include "../mesh/cartesian_checks.hpp"
#include "../mesh/ranks_checks.hpp"
#include "../pretended_nodes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

// The same ranks on one pretended node, so that everything is only compiled for one type.
inline PretendedNodes pretend(const ansatz::core::comm::Mpi& /*ranks*/) {
  return PretendedNodes(1);
}
inline PretendedNodes pretend(const PretendedNodes& ranks) { return ranks; }

// The degree of the polynomials.
template <int Dimension, int Order>
struct Case {
  static constexpr int dimension = Dimension;
  static constexpr int order = Order;
};

template <int D>
ansatz::mesh::CartesianBox<D> box_with(const std::array<ansatz::core::GlobalIndex, 3>& cells) {
  ansatz::mesh::CartesianBox<D> box{};
  std::copy_n(cells.begin(), D, box.cells.begin());
  return box;
}

// The values of all ranks, in the order of the nodes on a regular grid, with the components of each
// node next to each other.
template <int D>
std::vector<double> collect(const auto& context, const auto& cells, const auto& space,
                            const NodeGrid<D>& grid, const auto& vector) {
  std::vector<double> all(grid.size() * static_cast<std::size_t>(space.shape().components));
  for_each_owned_value(cells, space, grid, [&](std::size_t here, std::size_t global) {
    all.at(global) = vector.values()[here];
  });
  context.communication().sum(all);
  return all;
}

inline void expect_close(const std::vector<double>& got, const std::vector<double>& want,
                         double tolerance, const std::string& what) {
  boost::ut::expect(boost::ut::that % got.size() == want.size()) << what << boost::ut::fatal;
  for (std::size_t i = 0; i < want.size(); ++i) {
    boost::ut::expect(boost::ut::approx(got[i], want[i], tolerance)) << what << "value" << i;
  }
}
