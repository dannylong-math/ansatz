#pragma once

#include <type_traits>

// Enzyme finds these by name in the compiled code; they are never defined.
// NOLINTBEGIN(bugprone-reserved-identifier)
extern int enzyme_const;
extern int enzyme_out;

template<class Result, class... Args>
Result __enzyme_autodiff(void*, Args...);
// NOLINTEND(bugprone-reserved-identifier)

namespace ansatz {

namespace detail {

// Takes `f` as void*, because the type of a lambda cannot appear in the signature of
// __enzyme_autodiff: that has no definition, and a lambda's type is local to its file.
template<class F>
double call(const void* f, double x) {
  return (*static_cast<const F*>(f))(x);
}

} // namespace detail

/// The derivative of `f` at `x`, for a lambda or other function object that takes and
/// returns a double. Wrap a plain function in a lambda: Enzyme has to know at compile time
/// which function to differentiate, and a function pointer does not tell.
template<class F>
  requires std::is_class_v<F> && std::is_invocable_r_v<double, const F&, double>
double derivative(const F& f, double x) {
  return __enzyme_autodiff<double>(reinterpret_cast<void*>(&detail::call<F>), enzyme_const,
                                   static_cast<const void*>(&f), enzyme_out, x);
}

} // namespace ansatz
