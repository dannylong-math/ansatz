#include <boost/ut.hpp>
#include <ansatz/sbp/quadrature.hpp>

#include "all_sizes.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace {
using namespace boost::ut;
using namespace ansatz::sbp;
using sbp_support::for_each_size;

// Rounding errors, also where long double has no more digits than double.
constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();

// Two nodes are needed for the two ends.
static_assert(not QuadratureRule<Lobatto, 1>);
static_assert(QuadratureRule<Lobatto, 2>);
static_assert(QuadratureRule<Radau, 1>);
static_assert(QuadratureRule<Gauss, 1>);
static_assert(not QuadratureRule<Gauss, 0>);
static_assert(not QuadratureRule<int, 2>);

// Each is evaluated by the compiler within its default limits.
template <class Rule, std::size_t N>
constexpr Quadrature<N> compiled = Rule::template quadrature<N>();

template <std::size_t N>
void expect_values(const Quadrature<N>& got, const std::array<std::array<double, 2>, N>& want) {
  for (std::size_t i = 0; i < N; ++i) {
    expect(approx(got.nodes[i], want[i][0], tolerance)) << "node" << i;
    expect(approx(got.weights[i], want[i][1], tolerance)) << "weight" << i;
  }
}

template <std::size_t N>
double integral_of_power(const Quadrature<N>& rule, int power) {
  double sum = 0;
  for (std::size_t i = 0; i < N; ++i) { sum += rule.weights[i] * std::pow(rule.nodes[i], power); }
  return sum;
}

// Highest degree that is integrated exactly, from the theory of these rules.
template <class Rule>
constexpr int exact_degree(int n) {
  if (std::is_same_v<Rule, Lobatto>) { return 2 * n - 3; }
  if (std::is_same_v<Rule, Radau>) { return 2 * n - 2; }
  return 2 * n - 1;
}

const suite<"quadrature"> quadrature_suite = [] {
  tag("fn:ansatz::sbp::Gauss::quadrature") / "Gauss has the known nodes and weights"_test = [] {
    const double a = std::sqrt(3.0 / 5.0) / 2;
    expect_values<1>(compiled<Gauss, 1>, {{{0.5, 1}}});
    expect_values<3>(compiled<Gauss, 3>,
                     {{{0.5 - a, 5.0 / 18}, {0.5, 4.0 / 9}, {0.5 + a, 5.0 / 18}}});
  };

  // The nodes and weights of the Radau IIA methods.
  tag("fn:ansatz::sbp::Radau::quadrature") / "Radau has the known nodes and weights"_test = [] {
    const double a = std::sqrt(6.0);
    expect_values<1>(compiled<Radau, 1>, {{{1, 1}}});
    expect_values<2>(compiled<Radau, 2>, {{{1.0 / 3, 3.0 / 4}, {1, 1.0 / 4}}});
    expect_values<3>(compiled<Radau, 3>, {{{(4 - a) / 10, (16 - a) / 36},
                                           {(4 + a) / 10, (16 + a) / 36},
                                           {1, 1.0 / 9}}});
  };

  tag("fn:ansatz::sbp::Lobatto::quadrature") / "Lobatto has the known nodes and weights"_test = [] {
    const double a = std::sqrt(1.0 / 5.0) / 2;
    expect_values<2>(compiled<Lobatto, 2>, {{{0, 1.0 / 2}, {1, 1.0 / 2}}});
    expect_values<3>(compiled<Lobatto, 3>, {{{0, 1.0 / 6}, {0.5, 2.0 / 3}, {1, 1.0 / 6}}});
    expect_values<4>(
        compiled<Lobatto, 4>,
        {{{0, 1.0 / 12}, {0.5 - a, 5.0 / 12}, {0.5 + a, 5.0 / 12}, {1, 1.0 / 12}}});
  };

  // Calculated with 60 digits in Python: the roots of the exact polynomials by bisection, and the
  // weights as integrals of the Lagrange polynomials.
  tag("fn:ansatz::sbp::Gauss::quadrature") / tag("fn:ansatz::sbp::Radau::quadrature") /
      tag("fn:ansatz::sbp::Lobatto::quadrature") / "16 nodes are as accurate as few"_test = [] {
    expect_values<16>(compiled<Gauss, 16>,
                      {{
                          {0.00529953250417503370, 0.01357622970587704742},
                          {0.02771248846338371196, 0.03112676196932394643},
                          {0.06718439880608412805, 0.04757925584124639240},
                          {0.12229779582249848305, 0.06231448562776693602},
                          {0.19106187779867812577, 0.07479799440828836604},
                          {0.27099161117138630682, 0.08457825969750126909},
                          {0.35919822461037054338, 0.09130170752246179443},
                          {0.45249374508118127990, 0.09472530522753424814},
                          {0.54750625491881872009, 0.09472530522753424814},
                          {0.64080177538962945661, 0.09130170752246179443},
                          {0.72900838882861369317, 0.08457825969750126909},
                          {0.80893812220132187422, 0.07479799440828836604},
                          {0.87770220417750151694, 0.06231448562776693602},
                          {0.93281560119391587194, 0.04757925584124639240},
                          {0.97228751153661628803, 0.03112676196932394643},
                          {0.99470046749582496629, 0.01357622970587704742},
                      }});
    expect_values<16>(compiled<Radau, 16>,
                      {{
                          {0.00564068897251170975, 0.01444856950840716424},
                          {0.02948229864794248663, 0.03309475430506821737},
                          {0.07141295311515884005, 0.05049783981089195436},
                          {0.12983102555359105597, 0.06596284996653406672},
                          {0.20249275505010404756, 0.07889346090210101014},
                          {0.28660608625752705998, 0.08879239637636975594},
                          {0.37893868864697803810, 0.09527914712767754441},
                          {0.47594230846323486057, 0.09810439411951584113},
                          {0.57388916090668588067, 0.09715954485578392167},
                          {0.66901519502995987653, 0.09248089074433267978},
                          {0.75766473903134271199, 0.08424819892496124501},
                          {0.83643096060561012397, 0.07277777261010112143},
                          {0.90228670067937802663, 0.05851017655193002851},
                          {0.95270040990583331433, 0.04199264072248258900},
                          {0.98573054526317422526, 0.02385111347384286023},
                          {1.00000000000000000000, 0.00390625000000000000},
                      }});
    expect_values<16>(compiled<Lobatto, 16>,
                      {{
                          {0.00000000000000000000, 0.00416666666666666666},
                          {0.01521597686489103352, 0.02542518050295995270},
                          {0.05039973345326395350, 0.04469684866296540049},
                          {0.10399585406909246803, 0.06212769106625704917},
                          {0.17380564855875345526, 0.07701349040358214040},
                          {0.25697028905643119410, 0.08874595669585206265},
                          {0.35008476554961839595, 0.09684501191260179215},
                          {0.44933686323902527607, 0.10097915408911493574},
                          {0.55066313676097472392, 0.10097915408911493574},
                          {0.64991523445038160404, 0.09684501191260179215},
                          {0.74302971094356880589, 0.08874595669585206265},
                          {0.82619435144124654473, 0.07701349040358214040},
                          {0.89600414593090753196, 0.06212769106625704917},
                          {0.94960026654673604649, 0.04469684866296540049},
                          {0.98478402313510896647, 0.02542518050295995270},
                          {1.00000000000000000000, 0.00416666666666666666},
                      }});
  };

  for_each_size([]<class Rule, std::size_t N>(const char* name) {
    const Quadrature<N>& rule = compiled<Rule, N>;

    tag("fn:ansatz::sbp::QuadratureRule") / "integrates polynomials exactly"_test = [&] {
      const int degree = exact_degree<Rule>(static_cast<int>(N));
      for (int k = 0; k <= degree; ++k) {
        expect(approx(integral_of_power(rule, k), 1.0 / (k + 1), tolerance)) << name << N << k;
      }
      if (N <= 4) { // the error of the next degree is too small to see with more nodes
        const double next = integral_of_power(rule, degree + 1);
        expect(that % std::abs(next - 1.0 / (degree + 2)) > 1e-5) << name << N;
      }
    };

    tag("fn:ansatz::sbp::QuadratureRule") / "nodes increase, and weights are positive"_test = [&] {
      expect(that % rule.nodes[0] >= 0.0) << name << N;
      expect(that % rule.nodes[N - 1] <= 1.0) << name << N;
      for (std::size_t i = 0; i < N; ++i) {
        expect(that % rule.weights[i] > 0.0) << name << N << i;
        if (i > 0) { expect(that % rule.nodes[i] > rule.nodes[i - 1]) << name << N << i; }
      }
    };

    tag("fn:ansatz::sbp::QuadratureRule") / "ends are nodes, exactly"_test = [&] {
      expect(that % (rule.nodes[0] == 0.0) == std::is_same_v<Rule, Lobatto>) << name << N;
      expect(that % (rule.nodes[N - 1] == 1.0) == not std::is_same_v<Rule, Gauss>) << name << N;
    };

    tag("fn:ansatz::sbp::QuadratureRule") / "Gauss and Lobatto are symmetric"_test = [&] {
      if (std::is_same_v<Rule, Radau>) {
        expect(true);
        return;
      }
      for (std::size_t i = 0; i < N; ++i) {
        expect(approx(rule.nodes[i] + rule.nodes[N - 1 - i], 1.0, tolerance)) << name << N << i;
        expect(approx(rule.weights[i], rule.weights[N - 1 - i], tolerance)) << name << N << i;
      }
    };

    // Also lets the sanitizers see the calculation.
    tag("fn:ansatz::sbp::QuadratureRule") / "is the same when calculated in the run"_test = [&] {
      const Quadrature<N> now = Rule::template quadrature<N>();
      for (std::size_t i = 0; i < N; ++i) {
        expect(approx(now.nodes[i], rule.nodes[i], tolerance)) << name << N << i;
        expect(approx(now.weights[i], rule.weights[i], tolerance)) << name << N << i;
      }
    };
  });
};
}  // namespace
