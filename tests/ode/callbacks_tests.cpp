#include <boost/ut.hpp>
#include <ansatz/ode/callbacks.hpp>

#include "../vector_archetypes.hpp"

#include <functional>

namespace {
using namespace boost::ut;
namespace ode = ansatz::ode;
using Vector = archetype::DistributedVector;

// Only their types matter, so none of them is defined.
struct Residual {
  ode::EvaluationResult operator()(double t, const Vector& u, Vector& u_dot);
};
struct WithoutResult {
  void operator()(double t, const Vector& u, Vector& u_dot) const;
};
struct ChangesState {
  ode::EvaluationResult operator()(double t, Vector& u, Vector& u_dot) const;
};
struct WithoutTime {
  ode::EvaluationResult operator()(const Vector& u, Vector& u_dot) const;
};

static_assert(ode::ExplicitResidual<Residual, Vector>);
static_assert(ode::ExplicitResidual<std::reference_wrapper<Residual>, Vector>);
static_assert(not ode::ExplicitResidual<WithoutResult, Vector>);
static_assert(not ode::ExplicitResidual<ChangesState, Vector>);
static_assert(not ode::ExplicitResidual<WithoutTime, Vector>);
static_assert(not ode::ExplicitResidual<Residual, archetype::Vector<>>);

struct Limiter {
  ode::EvaluationResult operator()(double t, Vector& u);
};
struct Output {
  ode::EvaluationResult operator()(double t, const Vector& u);
};
struct OutputWithoutResult {
  void operator()(double t, const Vector& u) const;
};

static_assert(ode::StatePostprocessor<Limiter, Vector>);
static_assert(ode::StatePostprocessor<Output, Vector>);
static_assert(ode::StatePostprocessor<std::reference_wrapper<Limiter>, Vector>);
static_assert(not ode::StatePostprocessor<OutputWithoutResult, Vector>);
static_assert(ode::Postprocessor<Output, Vector>);
static_assert(not ode::Postprocessor<Limiter, Vector>, "it must not change the state");
static_assert(not ode::Postprocessor<OutputWithoutResult, Vector>);
static_assert(not ode::Postprocessor<Output, archetype::Vector<>>);

struct Limit {
  ode::EvaluationResult operator()(double t, const Vector& u, double& dt_max);
};
struct ReturnsLimit {
  double operator()(double t, const Vector& u) const;
};
static_assert(ode::TimeStepLimit<Limit, Vector>);
static_assert(not ode::TimeStepLimit<ReturnsLimit, Vector>);
static_assert(not ode::TimeStepLimit<Residual, Vector>);

static_assert(ode::OutputMode<ode::Accumulate>);
static_assert(ode::OutputMode<ode::Overwrite>);
static_assert(not ode::OutputMode<Residual>);

const suite<"callbacks"> callbacks_suite = [] {
  tag("fn:ansatz::ode::ExplicitResidual") / "tells which functions a stepper takes"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::TimeStepLimit") / "tells which functions can limit a step"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::StatePostprocessor") / tag("fn:ansatz::ode::Postprocessor") /
      "tell which functions may change the state"_test = [] {
    expect(true) << "or this does not compile";
  };
};
}  // namespace
