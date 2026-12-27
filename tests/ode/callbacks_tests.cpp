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

struct ImplicitResidual {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, Vector& out);
};
struct ChangesDerivative {
  ode::EvaluationResult operator()(double t, const Vector& u, Vector& u_dot, Vector& out) const;
};
struct ImplicitWithoutResult {
  void operator()(double t, const Vector& u, const Vector& u_dot, Vector& out) const;
};
static_assert(ode::ImplicitResidual<ImplicitResidual, Vector>);
static_assert(ode::ImplicitResidual<std::reference_wrapper<ImplicitResidual>, Vector>);
static_assert(not ode::ImplicitResidual<ChangesDerivative, Vector>);
static_assert(not ode::ImplicitResidual<ImplicitWithoutResult, Vector>);
static_assert(not ode::ImplicitResidual<Residual, Vector>);
static_assert(not ode::ExplicitResidual<ImplicitResidual, Vector>);
static_assert(not ode::ImplicitResidual<ImplicitResidual, archetype::Vector<>>);

struct Setup {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot);
};
struct SetupWithoutResult {
  void operator()(double t, const Vector& u, const Vector& u_dot) const;
};
static_assert(ode::JacobianVectorProductSetup<Setup, Vector>);
static_assert(not ode::JacobianVectorProductSetup<SetupWithoutResult, Vector>);
static_assert(not ode::JacobianVectorProductSetup<Residual, Vector>, "it must not change u_dot");

struct Jvp {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, const Vector& v,
                                   const Vector& v_dot, Vector& out);
};
struct JvpWithShift {
  ode::EvaluationResult operator()(double t, const Vector& u, const Vector& u_dot, const Vector& v,
                                   double shift, Vector& out) const;
};
static_assert(ode::JacobianVectorProduct<Jvp, Vector>);
static_assert(ode::JacobianVectorProduct<std::reference_wrapper<Jvp>, Vector>);
static_assert(not ode::JacobianVectorProduct<JvpWithShift, Vector>);
static_assert(not ode::JacobianVectorProduct<ImplicitResidual, Vector>);

struct Weights {
  ode::EvaluationResult operator()(const Vector& u, Vector& weights);
};
struct ResidualScale {
  ode::EvaluationResult operator()(double dt, const Vector& u, const Vector& weights, Vector& scale);
};
static_assert(ode::ErrorWeights<Weights, Vector>);
static_assert(ode::ErrorWeights<std::reference_wrapper<Weights>, Vector>);
static_assert(not ode::ErrorWeights<Residual, Vector>);
static_assert(ode::ResidualScale<ResidualScale, Vector>);
static_assert(not ode::ResidualScale<Weights, Vector>);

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

struct Fixed {
  ode::EvaluationResult apply(const Vector& r, Vector& z);
};
struct WithUpdates : Fixed {
  ode::EvaluationResult update_state(double t, const Vector& u, const Vector& u_dot);
  ode::EvaluationResult update_shift(double shift);
};
struct WrongStateUpdate : Fixed {
  void update_state(double t, const Vector& u, const Vector& u_dot);
};
struct WrongShiftUpdate : Fixed {
  bool update_shift(double shift);
};
struct WithoutRate : Fixed {
  ode::EvaluationResult update_state(double t, const Vector& u);
};
struct UpdateChangesState : Fixed {
  ode::EvaluationResult update_state(double t, Vector& u, const Vector& u_dot);
};
struct ShiftOfVector : Fixed {
  ode::EvaluationResult update_shift(const Vector& shift);
};
static_assert(ode::Preconditioner<Fixed, Vector>);
static_assert(not ode::HasStateUpdate<Fixed, Vector>);
static_assert(not ode::HasShiftUpdate<Fixed>);
static_assert(ode::Preconditioner<WithUpdates, Vector>);
static_assert(ode::HasStateUpdate<WithUpdates, Vector>);
static_assert(ode::HasShiftUpdate<WithUpdates>);
static_assert(not ode::Preconditioner<WrongStateUpdate, Vector>,
              "or it would be left out silently");
static_assert(not ode::Preconditioner<WrongShiftUpdate, Vector>);
static_assert(not ode::Preconditioner<WithoutRate, Vector>);
static_assert(not ode::Preconditioner<UpdateChangesState, Vector>);
static_assert(not ode::Preconditioner<ShiftOfVector, Vector>);
static_assert(not ode::Preconditioner<Residual, Vector>);
static_assert(not ode::Preconditioner<Fixed, archetype::Vector<>>);

static_assert(ode::OutputMode<ode::Accumulate>);
static_assert(ode::OutputMode<ode::Overwrite>);
static_assert(not ode::OutputMode<Residual>);

const suite<"callbacks"> callbacks_suite = [] {
  tag("fn:ansatz::ode::ExplicitResidual") / "tells which functions a stepper takes"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::ImplicitResidual") / tag("fn:ansatz::ode::JacobianVectorProduct") /
      tag("fn:ansatz::ode::JacobianVectorProductSetup") /
      "tell which functions an implicit method takes"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::ErrorWeights") / tag("fn:ansatz::ode::ResidualScale") /
      "tell which functions can scale the equation of a step"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::TimeStepLimit") / "tells which functions can limit a step"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::StatePostprocessor") / tag("fn:ansatz::ode::Postprocessor") /
      "tell which functions may change the state"_test = [] {
    expect(true) << "or this does not compile";
  };
  tag("fn:ansatz::ode::Preconditioner") / tag("fn:ansatz::ode::HasStateUpdate") /
      tag("fn:ansatz::ode::HasShiftUpdate") / "tell what a preconditioner can update"_test = [] {
    expect(true) << "or this does not compile";
  };
};
}  // namespace
