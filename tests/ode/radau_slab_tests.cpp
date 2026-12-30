#include <boost/ut.hpp>
#include <ansatz/ode/time_stepper.hpp>

#include "implicit_setup.hpp"

#include <cstddef>
#include <string_view>

namespace {
using namespace boost::ut;
using namespace std::string_view_literals;
namespace ode = ansatz::ode;

constexpr auto radau_slab = ode::Method::radau_slab;

// u' = a u
auto linear_residual(double a) {
  return implicit_entrywise<double>([a](double, double u, double u_dot) { return u_dot - a * u; });
}
auto linear_jvp(double a) {
  return jvp_entrywise<double>([a](double, double, double v, double v_dot) { return v_dot - a * v; });
}

const suite<"Radau slab"> radau_slab_suite = [] {
  // For u' = a u, a step multiplies by a known function of z = a dt, that of the method Radau IIA.
  tag("fn:ansatz::ode::TimeStepper::solve") / "takes the step of Radau IIA for a linear equation"_test = [] {
    const auto two = [](double z) { return (1 + z / 3) / (1 - 2 * z / 3 + z * z / 6); };
    const auto three = [](double z) {
      return (1 + 2 * z / 5 + z * z / 20) / (1 - 3 * z / 5 + 3 * z * z / 20 - z * z * z / 60);
    };
    for (const double z : {-0.25, -4.0, -1000.0, -1e8, 0.5}) {
      for (const int nodes : {2, 3}) {
        // A step is solved to about 1e-12, as Newton's method multiplies the tolerances by 6e-6.
        SlabSetup<double> s({.end_time = 0.25,
                             .time_step = 0.25,
                             .method = radau_slab,
                             .slab_nodes = nodes,
                             .relative_tolerance = 1e-7,
                             .absolute_tolerance = 1e-7});
        s.stepper.add_implicit_residual(linear_residual(z / 0.25)).add_jvp(linear_jvp(z / 0.25));
        s.connect_and_start(1, -3);
        expect(static_cast<bool>(s.stepper.solve(s.u))) << "z=" << z << fatal;
        const double factor = nodes == 2 ? two(z) : three(z);
        constexpr double tolerance = 1e-11;
        expect(approx(s.u.owned_values()[0], factor, tolerance)) << "z=" << z << "nodes=" << nodes;
        expect(approx(s.u.owned_values()[1], -3 * factor, tolerance)) << "z=" << z << "nodes=" << nodes;
      }
    }
  };

  tag("fn:ansatz::ode::TimeStepper::solve") / "needs a solver for all nodes"_test = [] {
    ImplicitSetup<double> s;
    ode::TimeStepper stepper({.end_time = 1, .time_step = 1, .method = radau_slab}, s.layout);
    stepper.add_implicit_residual(linear_residual(1)).add_jvp(linear_jvp(1));
    s.connect_and_start(stepper, 1, 1);
    expect(that % fatal_message([&] { stepper.solve(s.u).ignore(); }) ==
           "the method radau_slab needs a solver for all nodes of a slab: call add_nonlinear_solver "
           "with one that was created with slab_layout() before solve"sv);
  };

  tag("fn:ansatz::ode::TimeStepper::TimeStepper") / "takes slabs with 1 to 5 nodes"_test = [] {
    const auto message = [](ode::Method method, int nodes) {
      return fatal_message([&] {
        const Setup<double> s;
        const ode::TimeStepper stepper(
            {.end_time = 1, .time_step = 1, .method = method, .slab_nodes = nodes}, s.layout);
        const bool is_slab = method == radau_slab;
        expect(that % stepper.slab_layout().blocks().size() ==
               (is_slab ? static_cast<std::size_t>(nodes) : 1U));
      });
    };
    for (const int nodes : {-1, 0, 6}) {
      expect(that % message(radau_slab, nodes) == "a slab has to have between 1 and 5 nodes"sv);
      expect(that % message(ode::Method::backward_euler, nodes) == ""sv) << "it is not used";
    }
    for (const int nodes : {1, 5}) { expect(that % message(radau_slab, nodes) == ""sv); }
  };
};
}  // namespace
