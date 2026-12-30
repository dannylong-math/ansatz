// Mistakes that must not compile. ../CMakeLists.txt compiles this file once for each of them,
// with its name defined, and once without any, which has to succeed.
#include <ansatz/core/result.hpp>

namespace core = ansatz::core;
using core::EvaluationError;

core::Result<int, EvaluationError> evaluate();
core::Result<void, EvaluationError> update();
EvaluationError kernel();

core::Result<void, EvaluationError> use() {
  evaluate().ignore();
  update().ignore();

#ifdef DROP_VALUE
  evaluate();
#endif
#ifdef DROP_STATUS
  update();
#endif
#ifdef DROP_CHAINED
  update().and_then(update);
#endif
#ifdef DROP_FAILURE
  core::recoverable(EvaluationError::other, "forgot to return it");
#endif
#ifdef DROP_CODE
  kernel();
#endif
#ifdef VALUE_WITHOUT_RESULT
  const int value = evaluate();
#endif
#ifdef RESULT_IN_RESULT
  core::Result<core::Result<int, EvaluationError>, EvaluationError>(evaluate()).ignore();
#endif
#ifdef TRANSFORM_TO_RESULT
  evaluate().transform([](int) { return update(); }).ignore();
#endif
#ifdef TRANSFORM_TO_FAILURE
  update().transform([] { return core::recoverable(EvaluationError::other, ""); }).ignore();
#endif
#ifdef TRANSFORM_TO_OK
  evaluate().transform([](int) { return core::ok(); }).ignore();
#endif
#ifdef TRANSFORM_TO_CODE
  update().transform(kernel).ignore();
#endif
#ifdef RECOVER_WITH_VALUE
  evaluate().or_else([](const auto&) { return 7; }).ignore();
#endif
#ifdef PLAIN_ENUM
  enum Plain { failed };
  core::recoverable(failed, "a plain enum");
#endif

  return core::ok();
}
