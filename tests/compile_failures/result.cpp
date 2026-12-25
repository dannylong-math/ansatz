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
#ifdef PLAIN_ENUM
  enum Plain { failed };
  core::recoverable(failed, "a plain enum");
#endif

  return core::ok();
}
