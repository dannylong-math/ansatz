// A residual after a change of its mesh. The method has a field on the vertices, while the state is
// quadratic, and needs the length of a cell.
#include <boost/ut.hpp>
#include <ansatz/core/combine.hpp>
#include <ansatz/core/context.hpp>
#include <ansatz/core/error.hpp>
#include <ansatz/core/index.hpp>
#include <ansatz/core/memory.hpp>
#include <ansatz/core/result.hpp>
#include <ansatz/linalg/vector.hpp>
#include <ansatz/mesh/cartesian.hpp>
#include <ansatz/mesh/function_space.hpp>
#include <ansatz/phys/cell_residual.hpp>
#include <ansatz/phys/steps.hpp>

#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace boost::ut;
namespace core = ansatz::core;
namespace linalg = ansatz::linalg;
namespace mesh = ansatz::mesh;
namespace phys = ansatz::phys;
using core::EvaluationError;
using phys::field::output;
using phys::field::state;
using Vector = linalg::Vector<double>;
using LinearSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<1>>;
using QuadraticSpace = mesh::FunctionSpace<1, mesh::ContinuousNodes<2>>;

mesh::CartesianMesh<1> line(core::GlobalIndex cells) {
  return mesh::CartesianMesh<1>(core::comm::Single(), {.cells = {cells}});
}

// The value in the middle of a cell, for both vertices.
struct Middle {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u] = in;
    out.fill(u[1]);
    return EvaluationError::none;
  }
};

// The differences between the state and the values at the vertices, multiplied by the length.
struct Compare {
  EvaluationError operator()(const auto& /*batch*/, const auto& in, auto& out) const {
    const auto& [u, vertices, length] = in;
    out[0] = length[0] * (u[0] - vertices[0]);
    out[1] = length[1] * (u[1] - vertices[0] * vertices[1]);
    out[2] = length[2] * (u[2] - vertices[1]);
    return EvaluationError::none;
  }
};

struct AtVertices {};
struct Length {};

class Method {
public:
  using value_type = double;
  static constexpr int component_count = 1;
  static constexpr int lanes = 4;

  explicit Method(const mesh::CartesianMesh<1>& cells)
      : length_(cells.cell_size()[0]), vertices_(std::make_shared<LinearSpace>(cells)) {}

  [[nodiscard]] auto auxiliary_fields() const {
    return std::tuple(phys::auxiliary_field(AtVertices(), *vertices_), phys::auxiliary_field(Length()));
  }
  [[nodiscard]] auto setup_steps() const {
    return std::tuple(phys::field_operation(
        [length = length_](Vector& lengths) -> core::Result<void, EvaluationError> {
          for (double& value : lengths.owned_values()) { value = length; }
          return core::ok();
        },
        phys::reads(), Length()));
  }
  [[nodiscard]] static auto explicit_residual_steps() {
    return std::tuple(
        phys::cell_pass<core::Combine::max>(Middle(), phys::reads(state), AtVertices()),
        phys::cell_pass<core::Combine::add>(Compare(), phys::reads(state, AtVertices(), Length()),
                                            output));
  }

private:
  double length_;
  std::shared_ptr<const LinearSpace> vertices_; // at another place in each new method
};

// Does not convert anything, as the tests write new values.
constexpr auto no_transfer = []<class T>(std::span<const T> /*from*/, std::span<T> /*to*/) {};

struct Problem {
  core::Context<> context;
  QuadraticSpace space;
  core::MemoryRegistry<> registry{context};
  linalg::Layout<> layout{registry.create_layout(space.shape())};
  Vector u = layout.create_vector<double>(core::Lifetime::persistent);
  Vector out = layout.create_vector<double>(core::Lifetime::scratch);
  phys::CellResidual<Method, QuadraticSpace> residual;

  explicit Problem(const mesh::CartesianMesh<1>& cells)
      : space(cells), residual(Method(cells), space, layout) {
    registry.connect(residual);
    registry.allocate();
  }

  std::vector<double> compute() {
    const std::span<double> values = u.values();
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = std::sin(1.0 + 2.7 * static_cast<double>(i));
    }
    expect(static_cast<bool>(residual(0.0, u, out)));
    return {out.values().begin(), out.values().end()};
  }
};

const suite<"resize"> resize_suite = [] {
  tag("fn:ansatz::phys::CellResidual") /
      "after a change of the size, equals a residual created for it"_test = [](int cells) {
        Problem changed(line(8));
        changed.compute();
        const mesh::CartesianMesh<1> after = line(cells);
        changed.space = QuadraticSpace(after);
        changed.residual.replace_physics(Method(after));
        changed.registry.resize(changed.layout, changed.space.shape(), no_transfer);
        // Exactly equal, as both do the same operations.
        expect(that % changed.compute() == Problem(after).compute());
      } | std::vector{16, 3, 4000};

  tag("fn:ansatz::phys::CellResidual") / "new physics can be given at any time"_test = [] {
    const mesh::CartesianMesh<1> longer(core::comm::Single(), {.cells = {8}, .upper = {3}});
    const std::vector<double> want = Problem(longer).compute();

    Problem after_a_call(line(8));
    after_a_call.compute();
    after_a_call.residual.replace_physics(Method(longer));
    expect(that % after_a_call.compute() == want);

    const QuadraticSpace space(longer);
    phys::CellResidual unconnected(Method(line(8)), space, after_a_call.layout);
    unconnected.replace_physics(Method(longer));
    after_a_call.registry.connect(unconnected);
    expect(static_cast<bool>(unconnected(0.0, after_a_call.u, after_a_call.out)));
    const std::span<const double> got = std::as_const(after_a_call.out).values();
    expect(that % std::vector<double>(got.begin(), got.end()) == want);
  };

  tag("fn:ansatz::phys::CellResidual") / "stops if only a part follows a change of the size"_test = [] {
    const auto fails = [](const auto& change) {
      Problem problem(line(8));
      problem.compute();
      change(problem, line(4000));
      return throws<core::FatalError>([&] {
        [[maybe_unused]] const bool is_good =
            static_cast<bool>(problem.residual(0.0, problem.u, problem.out));
      });
    };
    const auto resize = [](Problem& problem, const mesh::CartesianMesh<1>& cells) {
      problem.registry.resize(problem.layout, QuadraticSpace(cells).shape(), no_transfer);
    };
    expect(fails([&](Problem& problem, const auto& cells) { resize(problem, cells); }))
        << "neither the space nor the physics";
    expect(fails([](Problem& problem, const auto& cells) { problem.space = QuadraticSpace(cells); }))
        << "only the space";
    expect(fails([&](Problem& problem, const auto& cells) {
      problem.space = QuadraticSpace(cells);
      resize(problem, cells);
    })) << "all but the physics";
    expect(fails([&](Problem& problem, const auto& cells) {
      problem.space = QuadraticSpace(cells);
      resize(problem, cells);
      problem.residual.replace_physics(Method(cells));
    })) << "the physics too late";
  };

  tag("fn:ansatz::phys::CellResidual") / "stops at vectors of another layout"_test = [] {
    Problem problem(line(8));
    const linalg::Layout other(problem.registry.create_layout({.owned = 4}));
    linalg::Vector vector = other.create_vector<double>(core::Lifetime::scratch);
    const auto call = [&](const Vector& u, Vector& out) {
      return [&] {
        [[maybe_unused]] const bool is_good = static_cast<bool>(problem.residual(0.0, u, out));
      };
    };
    expect(nothrow(call(problem.u, problem.out)));
    expect(throws<core::FatalError>(call(vector, problem.out)));
    expect(throws<core::FatalError>(call(problem.u, vector)));
  };
};
}  // namespace
