#include <boost/ut.hpp>
#include <ansatz/linalg/idr.hpp>

#include "krylov_problems.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace {
using namespace boost::ut;
using ansatz::linalg::Idr;

constexpr std::array all_s{1, 2, 4, 8};

const suite<"IDR(s)"> idr_suite = [] {
  tag("fn:ansatz::linalg::Idr::solve") / "takes as many steps as the published algorithm"_test = [] {
    // Counted with a program in Python that follows Algorithm 913 of the ACM and has the same random
    // vectors. Without rounding errors, a system of n equations takes at most n + n / s steps.
    constexpr std::array expected{93, 74, 62, 56};
    constexpr double tolerance = 1e-10;
    for (std::size_t j = 0; j != all_s.size(); ++j) {
      Matrix a = transport(50);
      System system(50);
      Idr solver({.s = all_s.at(j)}, system.layout);
      system.connect(solver);
      system.set(system.b, std::vector(50, 1.0));
      expect(bool(solver.solve(a, system.b, system.x, tolerance))) << fatal;
      const auto& statistics = solver.last_statistics();
      // Rounding errors may move the end a little on another computer.
      expect(approx(statistics.step, expected.at(j), 2)) << "s=" << all_s.at(j);
      expect(that % a.residual(system.b, system.x) <= 1.0001 * tolerance);
    }
  };
};
}  // namespace
