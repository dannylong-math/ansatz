#include <boost/ut.hpp>
#include <ansatz/core/vector_operators.hpp>

#include "vector_archetypes.hpp"

#include <string>
#include <vector>

namespace {
using namespace boost::ut;

const suite<"vector operators"> vector_operators_suite = [] {
  tag("fn:ansatz::core::VectorOperators") / "each statement calls one named function"_test = [] {
    using Calls = std::vector<std::string>;
    archetype::Vector y({1, 2, 3, 4});
    const archetype::Vector x({1, 0, 0, 0});
    const archetype::Vector z({0, 1, 0, 0});
    const auto calls = [](const auto& statement) {
      archetype::calls.clear();
      statement();
      return archetype::calls;
    };
    expect(that % calls([&] { y = 2 * x; }) == Calls{"set_linear_combination of 1"});
    expect(that % calls([&] { y = 2 * x + 3 * z; }) == Calls{"set_linear_combination of 2"});
    expect(that % calls([&] { y = y - x + 3 * z - y; }) == Calls{"set_linear_combination of 4"});
    expect(that % calls([&] { y += 2 * x + 3 * z; }) == Calls{"set_linear_combination of 3"});
    expect(that % calls([&] { y -= 2 * x + 3 * z; }) == Calls{"set_linear_combination of 3"});
    expect(that % calls([&] { y += 2 * x; }) == Calls{"add_scaled"});
    expect(that % calls([&] { y -= 2 * x; }) == Calls{"add_scaled"});
    expect(that % calls([&] { y -= x; }) == Calls{"add_scaled"});
    expect(that % calls([&] { y *= 2; }) == Calls{"scale"});
  };

  tag("fn:ansatz::core::VectorOperators") / "a sum of any number of terms is computed"_test = [] {
    archetype::Vector y({1, 2, 3, 4});
    const archetype::Vector x({3, 0, -4, 0});
    y = 2 * x - y + 3 * y - x;
    expect(that % y.numbers[0] == 5.0);
    expect(that % y.numbers[1] == 4.0);
    expect(that % y.numbers[2] == 2.0);
  };

  tag("fn:ansatz::core::LinearCombination") /
      "can be kept, and uses the values at the assignment"_test = [] {
    archetype::Vector y({0, 0, 0, 0});
    archetype::Vector x({1, 0, 0, 0});
    double a = 2;
    const auto sum = a * x + x;
    a = 100;
    x.numbers = {0, 1, 0, 0};
    y = sum;
    expect(that % y.numbers[0] == 0.0);
    expect(that % y.numbers[1] == 3.0);
  };
};
}  // namespace
