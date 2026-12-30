/// @file
/// Derivatives of functions that are evaluated at one point.
///
/// They are exact, not finite differences. Link to the CMake target `ansatz::derivatives` to use
/// them, and build with `-O1` or higher. At `-O0` the compiler can crash, and at `-Os` second
/// derivatives do not compile. At `-O1`, too, it can crash if one function holds many Jacobians:
/// use `-O2`, or put them into functions of their own that are not inlined.
///
/// | Function | Result | Use it for |
/// | --- | --- | --- |
/// | `jvp(f, x, dx)` | \f$f(x)\f$ and \f$f'(x)\,dx\f$ | One direction, any number of results |
/// | `gradient(f, x)` | \f$\nabla f(x)\f$ | One result, any number of inputs |
/// | `value_and_gradient(f, x)` | \f$f(x)\f$ and \f$\nabla f(x)\f$ | The same, if the value is needed too |
/// | `jacobian(f, x)` | \f$\partial f_i / \partial x_j\f$ | Small matrices |
///
/// `f` is a lambda or another function object. It takes one number, or a small array
/// or matrix of them. What it captures is held constant:
///
/// ```cpp
/// // Derivative of the energy by temperature, at constant density.
/// auto energy = [&](Real T) { return helmholtz(rho, T); };
/// Real dT = core::gradient(energy, T);
/// ```
///
/// For a second derivative, `f` takes a derivative itself. There, what the inner function
/// captures does take part in the outer derivative:
///
/// ```cpp
/// auto slope = [&](Real T) { return core::gradient(energy, T); };
/// Real second = core::jvp(slope, T, Real(1)).derivative;
/// ```
///
/// With `Simd`, each lane is a point of its own.
///
/// In a loop over many points, take the derivative at each point, inside the body. The derivative of
/// a function that runs a loop or a pass itself does not compile:
///
/// ```cpp
/// return core::for_each(context, {0, points}, [=](core::LocalIndex i) {
///   pressure_slope[i] = core::gradient([&](double T) { return pressure(rho[i], T); }, T[i]);
///   return core::EvaluationError::none;
/// });
/// ```
///
/// Where a derivative is infinite, limit the argument with `max`. Choosing the result with
/// `select` is not enough, and gives NaN, because the unused side is differentiated too:
///
/// | Instead of | Write |
/// | --- | --- |
/// | `core::select(c > 0, c * core::log(c), Real(0))` | `c * core::log(core::max(c, Real(1e-30)))` |
///
/// In `float`, use a limit of `1e-18` instead. Second derivatives divide by the square of the
/// argument, and the square of 1e-30 is 0 there, which gives NaN again.
///
/// Do not write `core::log(core::select(c > 0, c, Real(1)))` inside that `select` either: the
/// compiler sees that the inner choice changes nothing, and removes it.
///
/// To check a derivative, use `is_finite` and `is_nan` of `ansatz::core`. The compiler takes for
/// granted that derivatives are finite, so ordinary checks mean nothing in the function that takes
/// the derivative, nor in those that are inlined with it:
///
/// | Instead of | Write |
/// | --- | --- |
/// | `std::isfinite(slope)`, `slope - slope == 0`, `slope < infinity` | `core::is_finite(slope)` |
/// | `std::isnan(slope)`, `slope != slope` | `core::is_nan(slope)` |
///
/// With `-ffast-math` or `-ffinite-math-only` for the whole program, these two mean nothing either.
///
/// A function that should not be differentiated by looking inside it, such as an iterative solve,
/// can state its derivative: see `WithDerivative`.
///
/// In `f`, choose between numbers with `select` of `ansatz::core` or `ansatz::linalg`, not with
/// `?:` or `if`:
///
/// | Instead of | Write |
/// | --- | --- |
/// | `velocity > 0 ? inflow[i] : u[i]` | `core::select(velocity > 0, inflow[i], u[i])` |
///
/// If `inflow` is captured and `u` is the argument, `jvp` and `jacobian` of the left side can be
/// wrong with any options of the compiler: they take the numbers of `inflow` for its derivative,
/// which is 0. The same goes for a reference or pointer that leads to either of them. `gradient`
/// gets these right.
///
/// `gradient` can be wrong for a loop that writes to the same numbers in each step, such as an
/// elimination or an iteration. Nothing warns of it. State the derivative instead, as
/// `ansatz::linalg::SmallLU` does.
///
/// The compiler prints warnings about derivatives:
///
/// | Warning | Meaning |
/// | --- | --- |
/// | "Mismatched activity" | Wrong choices as above give it, but so do functions whose derivatives are right. Test the derivative. |
/// | "Cannot deduce type of", as a warning | Enzyme names the type that it assumes, and is right if `f` calculates in it. As an error, the derivative does not compile. |
/// | "caching call" | Harmless. |
///
/// Test every derivative with the options that the program is built with, in a direction `dx` of
/// different numbers. These three have to agree, the last one up to the error of a difference:
///
/// ```cpp
/// core::gradient(f, x).dot(dx);
/// core::jvp(f, x, dx).derivative;
/// (f(x + h * dx) - f(x - h * dx)) / (2 * h);
/// ```
///
/// The compiler has to see the body of every function that `f` calls. It also inlines them all,
/// so do not mark one as `noinline`: with registers wider than 16 bytes, its local arrays of
/// `Simd` can then crash the program in `gradient`.
#pragma once

#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/core/static_size.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace ansatz::core {

namespace detail {

template <class T>
concept OnlyNumbers =
    Number<typename T::value_type> && std::is_trivially_copyable_v<T> &&
    std::default_initializable<T> && (static_size<T> > 0) &&
    sizeof(T) == static_size<T> * sizeof(typename T::value_type);

} // namespace detail

/// A small array of numbers with a size known at compile time, such as `std::array<double, 3>`.
///
/// Another class qualifies if it holds nothing but its numbers, names their type `value_type`,
/// has an `operator[]` and tells its size as described at `ansatz::core::static_size`.
template <class T>
concept NumberArray =
    detail::OnlyNumbers<T> && requires(T x) {
      { x[std::size_t{0}] } -> std::same_as<typename T::value_type&>;
    };

/// A small matrix of numbers with a size known at compile time.
///
/// It is like a `NumberArray`, but `a[i, j]` is the number in row `i` and column `j`. Its
/// `ansatz::core::static_size` counts all numbers.
template <class T>
concept NumberMatrix =
    detail::OnlyNumbers<T> && requires(T a) {
      { a[std::size_t{0}, std::size_t{0}] } -> std::same_as<typename T::value_type&>;
    };

namespace detail {

template <class X> struct NumberIn;
template <Number X> struct NumberIn<X> {
  using type = X;
};
template <OnlyNumbers X> struct NumberIn<X> {
  using type = typename X::value_type;
};

template <class F, class X>
using ValueAt = std::remove_cvref_t<std::invoke_result_t<const F&, const X&>>;

} // namespace detail

/// What a function at one point takes and returns: a number, or a small array or matrix of them.
template <class T>
concept PointValue = Number<T> || NumberArray<T> || NumberMatrix<T>;

/// A function that can be differentiated at a point `X`.
///
/// It is a lambda or another function object, whose result is made of the same type of number as
/// `X`. Wrap a plain function in a lambda: a pointer does not tell the compiler which function to
/// differentiate.
///
/// @tparam F Type of the function.
/// @tparam X Type of its argument.
template <class F, class X>
concept PointFunction =
    PointValue<X> && std::is_class_v<F> && std::invocable<const F&, const X&> &&
    PointValue<detail::ValueAt<F, X>> &&
    std::same_as<typename detail::NumberIn<X>::type,
                 typename detail::NumberIn<detail::ValueAt<F, X>>::type>;

/// Whether all numbers in a small array or matrix are finite. It also works for derivatives.
///
/// For the result of `jacobian`, pass one row at a time, or an `ansatz::linalg::SmallMatrix` of it.
///
/// @param x Small array or matrix, for example a gradient.
/// @return `true` if no number is infinite or NaN. For numbers of type `Simd`, a `SimdMask` with
///   one answer for each lane.
template <class X>
  requires NumberArray<X> || NumberMatrix<X>
ANSATZ_FUNCTION auto is_finite(const X& x) {
  using T = typename X::value_type;
  const auto numbers = std::bit_cast<std::array<T, static_size<X>>>(x);
  auto finite = is_finite(numbers[0]);
  for (std::size_t i = 1; i < numbers.size(); ++i) finite = finite && is_finite(numbers[i]);
  return finite;
}

/// Value of a function and its derivative along a direction.
/// @tparam Y Type of the function's result.
template <PointValue Y> struct ValueAndDerivative {
  /// Value \f$f(x)\f$.
  Y value;

  /// Derivative \f$f'(x)\,dx\f$.
  Y derivative;
};

/// Value of `f` and its derivative along the direction `dx`.
///
/// It costs a small multiple of evaluating `f`, however many numbers `x` and the result have.
///
/// @param f Function of one argument. What it captures is held constant.
///   Choose between numbers with `select` in it, not with `?:`, which can give wrong derivatives.
/// @param x Point where to take the derivative.
/// @param dx Direction. For a plain number, 1 gives the ordinary derivative.
/// @return Value \f$f(x)\f$ and derivative \f$f'(x)\,dx\f$.
template <class X, PointFunction<X> F>
ANSATZ_FUNCTION ValueAndDerivative<detail::ValueAt<F, X>>
jvp(const F& f, const X& x, const std::type_identity_t<X>& dx) {
  ValueAndDerivative<detail::ValueAt<F, X>> result{};
  detail::differentiate_forward(f, x, dx, result.value, result.derivative);
  return result;
}

/// Value of a function and its derivatives by each of the inputs.
/// @tparam Y Type of the function's result.
/// @tparam X Type of its argument.
template <Number Y, PointValue X> struct ValueAndGradient {
  /// Value \f$f(x)\f$.
  Y value;

  /// Derivative by each number in the argument.
  X gradient;
};

/// Value of `f` and its derivatives by each of the inputs.
///
/// It costs the same as `gradient`, which has to calculate the value in any case.
///
/// @param f Function that returns one number. What it captures is held constant.
///   Choose between numbers with `select` in it, not with `?:`, which can give wrong derivatives.
/// @param x Point where to take the derivatives.
/// @return Value \f$f(x)\f$, and the derivative by each number in `x`.
template <class X, PointFunction<X> F>
  requires Number<detail::ValueAt<F, X>>
ANSATZ_FUNCTION ValueAndGradient<detail::ValueAt<F, X>, X> value_and_gradient(const F& f,
                                                                             const X& x) {
  ValueAndGradient<detail::ValueAt<F, X>, X> result{};
  detail::ValueAt<F, X> seed = 1;
  detail::differentiate_reverse(f, x, result.gradient, result.value, seed);
  return result;
}

/// Derivatives of one number by each of the inputs.
///
/// It costs a small multiple of evaluating `f`, however many inputs there are.
///
/// @param f Function that returns one number. What it captures is held constant.
///   Choose between numbers with `select` in it, not with `?:`, which can give wrong derivatives.
/// @param x Point where to take the derivatives.
/// @return Derivative by each number in `x`, in the same type as `x`.
template <class X, PointFunction<X> F>
  requires Number<detail::ValueAt<F, X>>
ANSATZ_FUNCTION X gradient(const F& f, const X& x) {
  return value_and_gradient(f, x).gradient;
}

/// Derivatives of each result by each of the inputs.
///
/// It evaluates the derivative of `f` once for each input.
///
/// @param f Function that takes and returns a small array. What it captures is held constant.
///   Choose between numbers with `select` in it, not with `?:`, which can give wrong derivatives.
/// @param x Point where to take the derivatives.
/// @return Matrix, one row for each result: `J[i][j]` is \f$\partial f_i / \partial x_j\f$.
// TODO(benchmarks): let Enzyme calculate all columns at once, or use reverse mode if there are
// fewer results than inputs.
template <NumberArray X, PointFunction<X> F>
  requires NumberArray<detail::ValueAt<F, X>>
ANSATZ_FUNCTION auto jacobian(const F& f, const X& x) {
  constexpr std::size_t columns = static_size<X>;
  constexpr std::size_t rows = static_size<detail::ValueAt<F, X>>;
  std::array<std::array<typename X::value_type, columns>, rows> matrix{};
  for (std::size_t j = 0; j < columns; ++j) {
    X direction{};
    direction[j] = 1;
    const auto column = jvp(f, x, direction).derivative;
    for (std::size_t i = 0; i < rows; ++i) {
      matrix[i][j] = column[i];
    }
  }
  return matrix;
}

} // namespace ansatz::core
