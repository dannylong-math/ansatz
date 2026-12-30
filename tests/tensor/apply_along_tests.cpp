#include <boost/ut.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/tensor/apply_along.hpp>

#include <array>
#include <cstddef>
#include <span>

namespace {
using namespace boost::ut;
using ansatz::core::Simd;
using ansatz::linalg::SmallMatrix;
using ansatz::tensor::apply_along;

constexpr SmallMatrix<double, 3, 2> matrix({{1, 0}, {1, 1}, {0, 10}});

const suite<"apply along"> apply_along_suite = [] {
  // The array has 2 places along x, 2 along y and 2 along z:
  //   z = 0:  1 2    z = 1:  5 6
  //           3 4            7 8
  constexpr std::array<double, 8> in{1, 2, 3, 4, 5, 6, 7, 8};

  tag("fn:ansatz::tensor::apply_along") / "works along each direction"_test = [=] {
    std::array<double, 12> out{};
    const auto store = [&](std::size_t place, double number) { out[place] = number; };
    apply_along<1, 4>(matrix, std::span(in), store);
    expect(that % out == std::array<double, 12>{1, 3, 20, 3, 7, 40, 5, 11, 60, 7, 15, 80});
    apply_along<2, 2>(matrix, std::span(in), store);
    expect(that % out == std::array<double, 12>{1, 2, 4, 6, 30, 40, 5, 6, 12, 14, 70, 80});
    apply_along<4, 1>(matrix, std::span(in), store);
    expect(that % out == std::array<double, 12>{1, 2, 3, 4, 6, 8, 10, 12, 50, 60, 70, 80});
  };

  tag("fn:ansatz::tensor::apply_along") / "takes a matrix of plain numbers for Simd"_test = [] {
    using Real = Simd<float, 4>;
    const Real lanes([](int lane) { return static_cast<float>(lane); });
    const std::array<Real, 2> lines{lanes, Real(2)};
    std::array<Real, 3> sums{Real(1), Real(1), Real(1)};
    apply_along<1, 1>(SmallMatrix<float, 3, 2>(matrix), std::span(lines),
                      [&](std::size_t place, const Real& number) { sums[place] += number; });
    expect(that % sums[1][0] == 3.0F);
    expect(that % sums[1][3] == 6.0F);
    expect(that % sums[2][3] == 21.0F);
  };
};
}  // namespace
