/// @file
/// Everything that names Enzyme, which takes the derivatives. Kernels include
/// `ansatz/core/derivatives.hpp` instead.
///
/// Enzyme is a plugin of the compiler, which the CMake target `ansatz::derivatives` loads. Without
/// it, a program that takes a derivative does not link. The marker below needs no plugin.
#pragma once

#include <concepts>
#include <cstddef>

/// Marks a function without any influence on results, such as a counter, so that differentiating
/// its callers leaves it alone.
#define ANSATZ_NOT_DIFFERENTIATED __attribute__((annotate("enzyme_inactive")))

/// Marks a function that starts a loop through another library. Together with `[[gnu::noinline]]`,
/// it keeps Enzyme from following that library's code, which can take it more than minutes.
///
/// Call `ansatz::core::detail::refuse_derivatives` before such a function. Otherwise a derivative
/// of its caller would silently count what the loop calculates as constant.
#define ANSATZ_HIDDEN_FROM_ENZYME                                                                  \
  __attribute__((annotate("enzyme_inactive"), annotate("enzyme_ta_norecur"),                       \
                 annotate("enzyme_nofree")))

// Enzyme finds these by name in the compiled code; they are never defined. Each is followed by
// the arguments that it describes.
// NOLINTBEGIN(bugprone-reserved-identifier)
extern int enzyme_const; // held constant: one argument
extern int enzyme_dup;   // differentiated: the argument, and a pointer to its derivative

// Without an argument: lets Enzyme decide while the program runs, where it has to, whether data is
// constant. A function can choose between a pointer to a captured vector and one to a vector that
// it has calculated, or keep both in one array. Enzyme otherwise takes the captured vector for its
// own derivative, so that `gradient` changes the captured numbers. Forward mode has the same
// problem, but this would make it fail wherever Enzyme does not know the type of a copied `Simd`.
extern int enzyme_runtime_activity;

namespace ansatz::core::detail {

// Pointers to void, because these have no definition: the type of a lambda, which is local to
// its file, may not appear in their signatures.
void __enzyme_fwddiff(void* call, int, const void* f, int, const void* x, const void* dx, int,
                      void* y, void* dy);
void __enzyme_autodiff(void* call, int, int, const void* f, int, const void* x, void* x_bar,
                       int, void* y, void* y_bar);

// Tell Enzyme that `size` bytes hold numbers of this type, where it cannot see that by itself. It
// recognizes them by the beginning of the name and removes the calls. They have a body, for
// programs that are built without the plugin.
[[gnu::noinline]] inline void __enzyme_float_numbers(const void* /*x*/, std::size_t /*size*/) {}
[[gnu::noinline]] inline void __enzyme_double_numbers(const void* /*x*/, std::size_t /*size*/) {}

// Makes Enzyme call other functions instead of differentiating Rule::value(in, y), which has to be
// `noinline` and `used`. Enzyme finds the arrays by the beginning of their name. They take effect
// where the address of one is taken.
//
//   forward(in, in_dot, y, y_dot)   y = f(in) and y_dot = f'(in) in_dot
//   record(in, in_bar, y, y_bar)    y = f(in), when a gradient runs forward through the call
//   reverse(in, in_bar, y, y_bar)   adds f'(in)^T y_bar to in_bar and sets y_bar to zero, when the
//                                   gradient comes back. The caller may have changed in and y
//
// The memory of in_bar starts at zero, and is the same each time the same variable is passed.
//
// Where there is no derivative, Enzyme can pass the variable itself in its place: in_bar == in if
// `in` does not depend on what is differentiated by, and y_bar == y if the output does not depend
// on y. Such memory holds no derivative and must not be written to.
template <class Rule> struct Registration {
  [[gnu::used]] inline static void* __enzyme_register_derivative_rule[] = {
      reinterpret_cast<void*>(&Rule::value), reinterpret_cast<void*>(&Rule::forward)};
  [[gnu::used]] inline static void* __enzyme_register_gradient_rule[] = {
      reinterpret_cast<void*>(&Rule::value), reinterpret_cast<void*>(&Rule::record),
      reinterpret_cast<void*>(&Rule::reverse)};
};

template <class Rule> void register_rule() {
  static_cast<void>(&Registration<Rule>::__enzyme_register_derivative_rule);
  static_cast<void>(&Registration<Rule>::__enzyme_register_gradient_rule);
}
// NOLINTEND(bugprone-reserved-identifier)

// Marks an object that holds nothing but numbers of type T.
template <std::floating_point T, class V> void mark_numbers(const V& numbers) {
  if constexpr (std::same_as<T, float>) {
    __enzyme_float_numbers(&numbers, sizeof(V));
  } else {
    __enzyme_double_numbers(&numbers, sizeof(V));
  }
}

// Stops the compiler if Enzyme differentiates the caller. Backends call it for each loop and copy.
// What a loop writes to an array that the differentiated function captures counts as constant, so
// the derivative of a whole loop could silently be zero.
//
// Enzyme does not know the derivative of assembly code, even if it is just a comment, and its error
// shows the comment. It only looks at code that writes a number which is not known to be constant,
// so `unused` is an output and has no initial value.
inline void refuse_derivatives() {
  double unused;
  asm volatile("/* ansatz: take derivatives inside a loop, not of a loop */" : "=m"(unused));
}

// The function that Enzyme differentiates: y = f(x). As y overlaps with neither f nor x, Enzyme
// does not have to keep a copy of what it reads from them. It is inlined, as Enzyme otherwise does
// not find the derivatives that a long f takes itself.
template <class F, class X, class Y>
void call(const void* __restrict f, const void* __restrict x, void* __restrict y) {
  [[clang::always_inline]] *static_cast<Y*>(y) =
      (*static_cast<const F*>(f))(*static_cast<const X*>(x));
}

// Forward mode: y = f(x) and dy = f'(x) dx.
template <class F, class X, class Y>
void differentiate_forward(const F& f, const X& x, const X& dx, Y& y, Y& dy) {
  __enzyme_fwddiff(reinterpret_cast<void*>(&call<F, X, Y>), enzyme_const, &f, enzyme_dup, &x, &dx,
                   enzyme_dup, &y, &dy);
}

// Reverse mode: y = f(x), and f'(x)^T y_bar is added to x_bar. Overwrites y_bar.
template <class F, class X, class Y>
void differentiate_reverse(const F& f, const X& x, X& x_bar, Y& y, Y& y_bar) {
  __enzyme_autodiff(reinterpret_cast<void*>(&call<F, X, Y>), enzyme_runtime_activity, enzyme_const,
                    &f, enzyme_dup, &x, &x_bar, enzyme_dup, &y, &y_bar);
}

} // namespace ansatz::core::detail
