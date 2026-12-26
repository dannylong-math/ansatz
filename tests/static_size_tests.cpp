#include <boost/ut.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/static_size.hpp>

#include <array>
#include <cstddef>
#include <tuple>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;

// Tells its size through a function, as a class template can do without a change to std.
template <class T, std::size_t N>
class Point {
 public:
  using value_type = T;
  static constexpr std::size_t size() { return N; }
  T& operator[](std::size_t i) { return values_[i]; }
  const T& operator[](std::size_t i) const { return values_[i]; }

 private:
  std::array<T, N> values_{};
};

// Has a size that is only known when the program runs.
struct Window {
  std::size_t count;
  [[nodiscard]] constexpr std::size_t size() const { return count; }
};

template <class A>
concept HasStaticSize = requires { core::static_size<A>; };
static_assert(HasStaticSize<Point<double, 3>>);
static_assert(HasStaticSize<std::array<double, 3>>);
static_assert(not HasStaticSize<std::vector<double>>);
static_assert(not HasStaticSize<Window>);
static_assert(not HasStaticSize<double>);

static_assert(core::NumberArray<Point<double, 3>>);
static_assert(core::NumberArray<Point<core::Simd<float, 4>, 3>>);
static_assert(core::NumberArray<std::array<double, 3>>);
static_assert(not core::NumberArray<Point<int, 3>>);
static_assert(not core::NumberArray<std::vector<double>>);

const suite<"static size"> static_size_suite = [] {
  tag("fn:ansatz::core::static_size") / "is what the type or std::tuple_size says"_test = [] {
    expect(that % core::static_size<Point<double, 3>> == 3);
    expect(that % core::static_size<const Point<double, 3>> == 3);
    expect(that % core::static_size<std::array<float, 5>> == 5);
    expect(that % core::static_size<std::tuple<int, double>> == 2);
  };
};
}  // namespace
