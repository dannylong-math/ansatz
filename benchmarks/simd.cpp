// Compares core::Simd with the SIMD types of other libraries, and with plain numbers.
//
//   simd_O3_native            times and errors of all kernels, as Markdown tables
//   simd_O3_native --check    only checks that the errors are small, in less than a second
#include "libraries.hpp"
#include "reaction.hpp"
#include "timing.hpp"
#include "values.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace ansatz::benchmarks;

template <class T, std::size_t Count> using Inputs = std::array<Values<T>, Count>;

// What is calculated for each value: a name, the range of each input, the largest error that the
// check accepts, in units of the last digit, and the calculation for one batch.

struct Polynomial {
  static constexpr const char* name = "polynomial of degree 7";
  static constexpr std::array ranges{Range(0, 1)};
  static constexpr double accepted_error = 3;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 1>& x) {
    Batch y = Library::number(1.0 / 5040);
    for (const double c : {1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 1.0 / 2, 1.0, 1.0}) {
      y = Library::multiply_add(y, x[0], Library::number(c));
    }
    return y;
  }
};

struct Quotient {
  static constexpr const char* name = "(a + b) / (a * b)";
  static constexpr std::array ranges{Range(1, 2), Range(1, 2)};
  static constexpr double accepted_error = 3;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 2>& x) {
    return (x[0] + x[1]) / (x[0] * x[1]);
  }
};

struct SquareRoot {
  static constexpr const char* name = "sqrt";
  static constexpr std::array ranges{Range(1, 1000)};
  static constexpr double accepted_error = 0.51;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 1>& x) {
    return Library::sqrt(x[0]);
  }
};

struct Exponential {
  static constexpr const char* name = "exp";
  static constexpr std::array ranges{Range(-80, 80)};
  static constexpr double accepted_error = 4;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 1>& x) {
    return Library::exp(x[0]);
  }
};

struct Logarithm {
  static constexpr const char* name = "log";
  static constexpr std::array ranges{Range(2, 1000)};
  static constexpr double accepted_error = 4;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 1>& x) {
    return Library::log(x[0]);
  }
};

// Where the result is close to 0, which is harder.
struct LogarithmNearOne {
  static constexpr const char* name = "log between 0.9 and 1.1";
  static constexpr std::array ranges{Range(0.9, 1.1)};
  static constexpr double accepted_error = 4;
  template <class Library, class Batch> static Batch at(const std::array<Batch, 1>& x) {
    return Library::log(x[0]);
  }
};

struct Reaction {
  static constexpr const char* name = "reaction rate";
  static constexpr std::array ranges = reaction_ranges;
  static constexpr double accepted_error = 20; // exp makes the errors of its arguments larger
  template <class Library, class Batch> static Batch at(const std::array<Batch, 5>& x) {
    return reaction_rate<Library, Batch>(x[0], x[1], x[2], x[3], x[4]);
  }
};

template <class Library, class Kernel, class T, std::size_t Count>
[[gnu::noinline]] void run(const Inputs<T, Count>& inputs, T* __restrict out) {
  using Batch = Library::Batch;
  for (std::size_t i = 0; i < value_count; i += Library::lanes) {
    const auto x = [&]<std::size_t... I>(std::index_sequence<I...> /*inputs*/) {
      return std::array<Batch, Count>{Library::load(inputs[I].data() + i)...};
    }(std::make_index_sequence<Count>());
    Library::store(out + i, Kernel::template at<Library, Batch>(x));
  }
}

template <class T> using Libraries =
    std::tuple<Plain<T>, Ansatz<T>, Xsimd<T>, Highway<T>, EigenArray<T>, Alpaka<T>>;

template <class T, class F> void for_each_library(const F& f) {
  [&]<class... Library>(std::type_identity<std::tuple<Library...>> /*all*/) {
    (f.template operator()<Library>(), ...);
  }(std::type_identity<Libraries<T>>());
}

template <class T, class Kernel> auto random_inputs(int seed) {
  auto inputs = std::make_unique<Inputs<T, Kernel::ranges.size()>>();
  fill_random(*inputs, Kernel::ranges, static_cast<std::uint64_t>(seed));
  return inputs;
}

// Distance to the exact value, in units of the last digit of a T.
template <class T> double error_in_last_digit(T value, long double exact) {
  const T nearest = std::abs(static_cast<T>(exact));
  const T digit = std::nextafter(nearest, std::numeric_limits<T>::infinity()) - nearest;
  return static_cast<double>(std::abs(value - exact) / digit);
}

// Largest error of each library, next to the same calculation with more digits.
template <class T, class Kernel> std::vector<double> largest_errors(int repeats) {
  constexpr double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> errors(std::tuple_size_v<Libraries<T>>);
  for (int repeat = 0; repeat < repeats; ++repeat) {
    const auto inputs = random_inputs<T, Kernel>(repeat);
    std::array<long double, value_count> exact{};
    for (std::size_t i = 0; i < value_count; ++i) {
      std::array<long double, Kernel::ranges.size()> x{};
      for (std::size_t j = 0; j < x.size(); ++j) x[j] = (*inputs)[j][i];
      exact[i] = Kernel::template at<Plain<long double>, long double>(x);
    }
    std::size_t library = 0;
    for_each_library<T>([&]<class Library> {
      Values<T> out;
      run<Library, Kernel>(*inputs, out.data());
      double& error = errors[library++];
      for (std::size_t i = 0; i < value_count; ++i) {
        const double here = error_in_last_digit(out[i], exact[i]);
        error = std::max(error, std::isnan(here) ? infinity : here);
      }
    });
  }
  return errors;
}

template <class T, class Kernel> std::vector<Timing> times() {
  const auto inputs = random_inputs<T, Kernel>(0);
  auto out = std::make_unique<Values<T>>();
  std::vector<Variant> variants;
  for_each_library<T>([&]<class Library> {
    variants.push_back({.name = Library::name, .run = [&inputs, &out] {
                          run<Library, Kernel>(*inputs, out->data());
                          keep(out->data());
                        }});
  });
  return time_in_turns(variants, Repeats());
}

template <class F> void for_each_kernel(const F& f) {
  f.template operator()<Polynomial>();
  f.template operator()<Quotient>();
  f.template operator()<SquareRoot>();
  f.template operator()<Exponential>();
  f.template operator()<Logarithm>();
  f.template operator()<LogarithmNearOne>();
  f.template operator()<Reaction>();
}

template <class T> void print_header(std::string_view type) {
  std::cout << "\n| " << type;
  for_each_library<T>([]<class Library> {
    std::cout << " | " << Library::name << " x" << Library::lanes;
  });
  std::cout << " |\n|";
  for (std::size_t i = 0; i <= std::tuple_size_v<Libraries<T>>; ++i) std::cout << " --- |";
  std::cout << '\n';
}

template <class T> void print_times(std::string_view type) {
  print_header<T>(type);
  for_each_kernel([]<class Kernel> {
    print_row(std::cout, Kernel::name, times<T, Kernel>(), value_count);
  });
}

// Returns whether all errors are as small as the kernels demand.
template <class T> bool print_errors(std::string_view type, int repeats) {
  print_header<T>(type);
  bool is_accurate = true;
  for_each_kernel([&]<class Kernel> {
    std::cout << "| " << Kernel::name;
    for (const double error : largest_errors<T, Kernel>(repeats)) {
      std::cout << " | " << error;
      if (error > Kernel::accepted_error) {
        std::cout << " (too large)";
        is_accurate = false;
      }
    }
    std::cout << " |\n";
  });
  return is_accurate;
}

} // namespace

int main(int argc, char** argv) {
  const bool only_check = argc == 2 && std::string_view(argv[1]) == "--check";
  if (argc > 1 && !only_check) {
    std::cerr << "Use " << argv[0] << " [--check]\n";
    return 2;
  }
  std::cout << "Clang " << __clang_version__ << ", " << BENCHMARK_OPTIONS << '\n';
  if (!only_check) {
    std::cout << "\nTime per value [ns], best (median):\n";
    print_times<double>("double");
    print_times<float>("float");
  }
  std::cout << "\nLargest error in units of the last digit:\n";
  const int repeats = only_check ? 20 : 2000;
  const bool is_accurate = print_errors<double>("double", repeats);
  return print_errors<float>("float", repeats) && is_accurate ? 0 : 1;
}
