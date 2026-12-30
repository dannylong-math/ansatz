// Shows what faster versions of exp and log would gain in a point function and its derivatives.
//
//   reaction_O3_native            times and errors, as Markdown tables
//   reaction_O3_native --check    only checks that the errors are small
#include "libraries.hpp"
#include "reaction.hpp"
#include "timing.hpp"
#include "values.hpp"

#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/with_derivative.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using namespace ansatz::benchmarks;
namespace core = ansatz::core;

// The functions that Clang has for whole registers. It knows their derivatives, and calls the
// vector functions of glibc for them if it is told to with -fveclib=libmvec.
//
// Do not copy this flag into a program: Clang 22 gives wrong numbers with it if a batch is wider
// than a register, such as 4 doubles without AVX2. With AVX-512 it still calls exp for each lane.
template <class T> struct AnsatzWithClang : AnsatzBatch<T> {
  static constexpr const char* name = "ansatz, exp and log of Clang";
  using Batch = core::Simd<T>;
  using Register = T __attribute__((ext_vector_type(Batch::size)));
  static Batch exp(Batch x) {
    return std::bit_cast<Batch>(__builtin_elementwise_exp(std::bit_cast<Register>(x)));
  }
  static Batch log(Batch x) {
    return std::bit_cast<Batch>(__builtin_elementwise_log(std::bit_cast<Register>(x)));
  }
};

// Functions of another library, whose derivative has to be stated.
template <class T> struct AnsatzWithXsimd : AnsatzBatch<T> {
  static constexpr const char* name = "ansatz, exp and log of xsimd";
  using Batch = core::Simd<T>;
  using Register = xsimd::batch<T>;
  struct Exp {
    Batch operator()(const Batch& x) const {
      return std::bit_cast<Batch>(xsimd::exp(std::bit_cast<Register>(x)));
    }
    Batch derivative(const Batch& /*x*/, const Batch& dx, const Batch& value) const {
      return value * dx;
    }
  };
  struct Log {
    Batch operator()(const Batch& x) const {
      return std::bit_cast<Batch>(xsimd::log(std::bit_cast<Register>(x)));
    }
    Batch derivative(const Batch& x, const Batch& dx) const { return dx / x; }
  };
  static Batch exp(Batch x) { return core::WithDerivative{Exp()}(x); }
  static Batch log(Batch x) { return core::WithDerivative{Log()}(x); }
};

template <class Math> struct Rate {
  using Batch = Math::Batch;
  Batch operator()(const std::array<Batch, 5>& x) const {
    return reaction_rate<Math, Batch>(x[0], x[1], x[2], x[3], x[4]);
  }
};

// What is calculated for each value. Both derivatives are those in the direction of the state
// itself, so that they are one number and equal.

struct Value {
  static constexpr const char* name = "reaction rate";
  template <class Math, class Batch> static Batch at(const std::array<Batch, 5>& x) {
    return Rate<Math>()(x);
  }
};

struct Jvp {
  static constexpr const char* name = "with a directional derivative";
  template <class Math, class Batch> static Batch at(const std::array<Batch, 5>& x) {
    return core::jvp(Rate<Math>(), x, x).derivative;
  }
};

struct Gradient {
  static constexpr const char* name = "with all 5 derivatives";
  template <class Math, class Batch> static Batch at(const std::array<Batch, 5>& x) {
    const std::array<Batch, 5> gradient = core::gradient(Rate<Math>(), x);
    Batch along = gradient[0] * x[0];
    for (std::size_t i = 1; i < 5; ++i) along = along + gradient[i] * x[i];
    return along;
  }
};

template <class T> using States = std::array<Values<T>, 5>;

template <class Math, class Kernel, class T>
[[gnu::noinline]] void run(const States<T>& states, T* __restrict out) {
  for (std::size_t i = 0; i < value_count; i += Math::lanes) {
    std::array<typename Math::Batch, 5> x{};
    for (std::size_t j = 0; j < 5; ++j) x[j] = Math::load(states[j].data() + i);
    Math::store(out + i, Kernel::template at<Math>(x));
  }
}

// The value, or a central difference for the derivatives, with more digits.
template <class Kernel, class T> long double expected(const States<T>& states, std::size_t i) {
  const auto rate = [&](long double scale) {
    std::array<long double, 5> x{};
    for (std::size_t j = 0; j < 5; ++j) x[j] = scale * states[j][i];
    return Rate<Plain<long double>>()(x);
  };
  if constexpr (std::same_as<Kernel, Value>) {
    return rate(1);
  } else {
    constexpr long double step = 1e-5L;
    return (rate(1 + step) - rate(1 - step)) / (2 * step);
  }
}

// One row for each kernel. Returns whether all relative errors are at most `accepted_error`.
template <class T> bool compare(std::string_view type, bool only_check, double accepted_error) {
  using All = std::tuple<Plain<T>, Ansatz<T>, AnsatzWithClang<T>, AnsatzWithXsimd<T>>;
  auto states = std::make_unique<States<T>>();
  fill_random(*states, reaction_ranges, 1);
  auto out = std::make_unique<Values<T>>();

  std::cout << "\n| " << type;
  std::apply([]<class... Math>(Math...) { ((std::cout << " | " << Math::name), ...); }, All());
  std::cout << " |\n| --- | --- | --- | --- | --- |\n";

  constexpr double infinity = std::numeric_limits<double>::infinity();
  double largest_error = 0;
  const auto add_row = [&]<class Kernel>(Kernel) {
    std::vector<Variant> variants;
    const auto add = [&]<class Math>(Math) {
      variants.push_back({.name = Math::name, .run = [&] {
                            run<Math, Kernel>(*states, out->data());
                            keep(out->data());
                          }});
      variants.back().run();
      for (std::size_t i = 0; i < value_count; ++i) {
        const long double exact = expected<Kernel>(*states, i);
        const auto here = static_cast<double>(std::abs(((*out)[i] - exact) / exact));
        largest_error = std::max(largest_error, std::isnan(here) ? infinity : here);
      }
    };
    std::apply([&](auto... math) { (add(math), ...); }, All());
    const Repeats repeats{.rounds = only_check ? 1UZ : 1000UZ};
    print_row(std::cout, Kernel::name, time_in_turns(variants, repeats), value_count);
  };
  add_row(Value());
  add_row(Jvp());
  add_row(Gradient());
  std::cout << "\nLargest relative error: " << std::scientific << largest_error << '\n';
  return largest_error <= accepted_error;
}

} // namespace

int main(int argc, char** argv) {
  const bool only_check = argc == 2 && std::string_view(argv[1]) == "--check";
  if (argc > 1 && !only_check) {
    std::cerr << "Use " << argv[0] << " [--check]\n";
    return 2;
  }
  std::cout << "Clang " << __clang_version__ << ", " << BENCHMARK_OPTIONS
            << "\n\nTime per value [ns], best (median):\n";
  const bool is_accurate = compare<double>("double", only_check, 1e-8);
  return compare<float>("float", only_check, 1e-5) && is_accurate ? 0 : 1;
}
