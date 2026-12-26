/// @file
/// Everything that names Enzyme, which takes the derivatives. Kernels include
/// `ansatz/core/derivatives.hpp` instead.
///
/// Enzyme is a plugin of the compiler, which the CMake target `ansatz::derivatives` loads. Without
/// it, a program that takes a derivative does not link. The marker below needs no plugin.
#pragma once

/// Marks a function without any influence on results, such as a counter, so that differentiating
/// its callers leaves it alone.
#define ANSATZ_NOT_DIFFERENTIATED __attribute__((annotate("enzyme_inactive")))

// Enzyme finds these by name in the compiled code; they are never defined. Each is followed by
// the arguments that it describes.
// NOLINTBEGIN(bugprone-reserved-identifier)
extern int enzyme_const; // held constant: one argument
extern int enzyme_dup;   // differentiated: the argument, and a pointer to its derivative

namespace ansatz::core::detail {

// Pointers to void, because these have no definition: the type of a lambda, which is local to
// its file, may not appear in their signatures.
void __enzyme_fwddiff(void* call, int, const void* f, int, const void* x, const void* dx, int,
                      void* y, void* dy);
void __enzyme_autodiff(void* call, int, const void* f, int, const void* x, void* x_bar, int,
                       void* y, void* y_bar);
// NOLINTEND(bugprone-reserved-identifier)

// The function that Enzyme differentiates: y = f(x). As y overlaps with neither f nor x, Enzyme
// does not have to keep a copy of what it reads from them.
template <class F, class X, class Y>
void call(const void* __restrict f, const void* __restrict x, void* __restrict y) {
  *static_cast<Y*>(y) = (*static_cast<const F*>(f))(*static_cast<const X*>(x));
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
  __enzyme_autodiff(reinterpret_cast<void*>(&call<F, X, Y>), enzyme_const, &f, enzyme_dup, &x,
                    &x_bar, enzyme_dup, &y, &y_bar);
}

} // namespace ansatz::core::detail
