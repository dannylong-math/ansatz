/// @file
/// Functions that state their own derivative.
///
/// Some functions should not be differentiated by looking inside them. The derivative of an
/// iterative solve follows from the equation that it solves, whatever the number of iterations, and
/// a fast `exp` built from bit manipulation has none that a compiler could find. Such a function is
/// a class with a second member function, `derivative`. This temperature solves
/// \f$e = c_1 T + c_2 T^2\f$, so that \f$dT = de / (c_1 + 2 c_2 T)\f$:
///
/// ```cpp
/// struct Temperature {
///   template <class Real> Real operator()(Real e) const; // iterates
///   template <class Real> Real derivative(Real e, Real de, Real T) const {
///     return de / (Real(c_1) + 2 * Real(c_2) * T);
///   }
/// };
/// constexpr core::WithDerivative temperature{Temperature{}};
///
/// Real T = temperature(e);
/// ```
///
/// `jvp`, `gradient` and `jacobian` then use `derivative` wherever `temperature` is called, also
/// deep inside another function. Nothing compares the two, so test them against each other.
///
/// `gradient` finds the derivative by each number of the argument with a call of `derivative` of its
/// own. A function of many numbers can state all of them at once, in a third member function
/// `transposed_derivative(x, weights, value)`: the gradient of the sum of its results, each
/// multiplied by its weight. For the solution of a linear system by its right side, that is one
/// solve with the transposed matrix.
///
/// Second derivatives differentiate `derivative`. There, `T` is again the result of `temperature`,
/// with the derivative that it states. They do not compile if `derivative` itself calls `jvp` or
/// `gradient`: write its formula out where second derivatives are needed. In nested derivatives,
/// let `jvp` be the outer one, as `gradient` of a function that takes derivatives often does not
/// compile.
///
/// Code that only calls such functions needs neither Enzyme nor an optimized build, unless
/// `derivative` calls `jvp` or `gradient`.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/derivatives.hpp>
#include <ansatz/core/enzyme.hpp>
#include <ansatz/core/static_size.hpp>

#include <cassert>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace ansatz::core {

/// A function that states its derivative at a point `X`.
///
/// It has a member function `derivative(x, dx)`, or `derivative(x, dx, value)` if it needs the
/// value of the function at `x`. This returns the derivative along the direction `dx`, in the type
/// of the function's result, and is linear in `dx`.
///
/// It can also have `transposed_derivative(x, weights)` or `transposed_derivative(x, weights,
/// value)`. This returns \f$f'(x)^T w\f$ for the weights \f$w\f$, in the type of `X`, and saves
/// `gradient` time.
///
/// The function is trivially copyable, as kernels are copied to where they run.
///
/// @tparam F Type of the function.
/// @tparam X Type of its argument.
template <class F, class X>
concept StatesDerivative =
    PointFunction<F, X> && std::is_trivially_copyable_v<F> &&
    (requires(const F& f, const X& x) {
      { f.derivative(x, x) } -> std::same_as<detail::ValueAt<F, X>>;
    } || requires(const F& f, const X& x, const detail::ValueAt<F, X>& value) {
      { f.derivative(x, x, value) } -> std::same_as<detail::ValueAt<F, X>>;
    });

namespace detail {

template <class N> struct Lane {
  using type = N;
  using all = N;
};
template <class T, int N> struct Lane<Simd<T, N>> {
  using type = T;
  using all = T __attribute__((ext_vector_type(N)));
};

template <PointValue V> void mark_point(const V& v) {
  mark_numbers<typename Lane<typename NumberIn<V>::type>::type>(v);
}

// Number i of a plain number, which has one, or of an array.
template <Number V> V& number_at(V& v, std::size_t /*i*/) { return v; }
template <NumberArray V> auto& number_at(V& v, std::size_t i) { return v[i]; }
// TODO: a `NumberMatrix` is not supported yet, and gives a compile error in `gradient`.
template <PointValue V> constexpr std::size_t number_count() {
  if constexpr (Number<V>) {
    return 1;
  } else {
    return static_size<V>;
  }
}

// A copy of the function that holds constants only. Otherwise a second derivative would take what
// it points to for a derivative: the function lies beside `x` in memory, and Enzyme cannot tell
// which pointers there lead to one.
template <class F>
ANSATZ_NOT_DIFFERENTIATED [[gnu::noinline]] F constant_copy_out_of_sight(const F& f) {
  return f;
}
template <class F> F constant_copy(const F& f) {
  if constexpr (std::is_empty_v<F>) {
    return f;
  } else {
    return constant_copy_out_of_sight(f);
  }
}

template <class F, class X, class Y>
Y stated_derivative(const F& function, const X& x, const X& dx, const Y& value) {
  const F f = constant_copy(function);
  if constexpr (requires { f.derivative(x, dx, value); }) {
    return f.derivative(x, dx, value);
  } else {
    return f.derivative(x, dx);
  }
}

// Copies number by number, with `volatile` on the side of the memory that a rule uses, as the
// optimizer and Enzyme otherwise misunderstand each other there:
// - After Enzyme, the compiler can take what one call wrote for the result of the next call too,
//   if both use the same memory. It never does so for a `volatile` load.
// - Before Enzyme, the compiler can turn constants into integers of the same bits, which Enzyme then
//   takes for their own derivatives. It never does so for a `volatile` store.
template <PointValue V> void copy_numbers(const auto* from, auto* to) {
  for (std::size_t i = 0; i < sizeof(V) / sizeof(*to); ++i) to[i] = from[i];
}
template <PointValue V> using LanesOf = typename Lane<typename NumberIn<V>::type>::all;
template <PointValue V> V read_from_memory(const V& v) {
  V copy{};
  copy_numbers<V>(reinterpret_cast<const volatile LanesOf<V>*>(&v),
                  reinterpret_cast<LanesOf<V>*>(&copy));
  return copy;
}
template <PointValue V> void write_to_memory(const V& v, V& memory) {
  copy_numbers<V>(reinterpret_cast<const LanesOf<V>*>(&v),
                  reinterpret_cast<volatile LanesOf<V>*>(&memory));
}

// Whether F states the transposed derivative too, and whether that uses the value.
template <class F, class X>
concept TransposesWithValue =
    requires(const F& f, const X& x, const ValueAt<F, X>& y) { f.transposed_derivative(x, y, y); };
template <class F, class X>
concept TransposesWithoutValue =
    requires(const F& f, const X& x, const ValueAt<F, X>& y) { f.transposed_derivative(x, y); };
template <class F, class X>
concept StatesTransposedDerivative = TransposesWithValue<F, X> || TransposesWithoutValue<F, X>;

template <class F, class X, class Y>
X stated_transposed_derivative(const F& function, const X& x, const Y& weights, const Y& value) {
  const F f = constant_copy(function);
  if constexpr (TransposesWithValue<F, X>) {
    return f.transposed_derivative(x, weights, value);
  } else {
    return f.transposed_derivative(x, weights);
  }
}

// A call that a gradient has passed on its way forward, and needs again on its way back.
template <class F, class X> struct RecordedCall {
  F f;
  X x;
  ValueAt<F, X> value;
  RecordedCall* previous;
};

// Sets a pointer to null, but not the one that Enzyme keeps for derivatives beside it.
template <class T> ANSATZ_NOT_DIFFERENTIATED [[gnu::noinline]] void set_null_unnoticed(T*& p) {
  p = nullptr;
}

template <class F, class X> struct RuleInput {
  // Takes the point by value. With a reference, the compiler copies two `float`s as one integer,
  // whose second derivative Enzyme cannot handle. The function is copied as a constant, as Enzyme
  // cannot tell the type of what a plain copy of several numbers holds.
  RuleInput(const F& function, X point) : f(constant_copy(function)) {
    write_to_memory(point, x);
    set_null_unnoticed(last_call);
  }

  F f;
  X x;

  // Only used in the memory for derivatives that Enzyme adds to this object. It starts at null
  // there, and must keep its value when a loop creates this object again.
  RecordedCall<F, X>* last_call;
};

// What Enzyme calls instead of looking inside `F`, see enzyme.hpp.
template <class F, class X> struct DerivativeRule {
  using Y = ValueAt<F, X>;
  using Input = RuleInput<F, X>;

  [[gnu::noinline, gnu::used]] static void value(const void* __restrict in, void* __restrict y) {
    const auto& input = *static_cast<const Input*>(in);
    *static_cast<Y*>(y) = input.f(input.x);
  }

  static void forward(const void* in, const void* in_dot, void* y, void* y_dot) {
    const auto& input = *static_cast<const Input*>(in);
    const auto& direction = static_cast<const Input*>(in_dot)->x;
    value(in, y);
    *static_cast<Y*>(y_dot) =
        stated_derivative(input.f, input.x, direction, *static_cast<const Y*>(y));
  }

  // Enzyme could pass a pointer from here to `reverse`, but then prints the code of both functions
  // during the build. The calls come back in the opposite order, so a list does the same.
  static void record(const void* in, void* in_bar, void* y, void* y_bar) {
    value(in, y);
    if (in_bar == in || y_bar == y) {
      return;
    }
    const auto& input = *static_cast<const Input*>(in);
    auto& last_call = static_cast<Input*>(in_bar)->last_call;
    last_call = new RecordedCall<F, X>{input.f, input.x, *static_cast<const Y*>(y), last_call};
  }

  static void reverse(const void* in, void* in_bar, const void* y, void* y_bar) {
    if (y_bar == y) {
      return;
    }
    Y weights = *static_cast<Y*>(y_bar);
    *static_cast<Y*>(y_bar) = Y{};
    if (in_bar == in) {
      return;
    }
    auto& input_bar = *static_cast<Input*>(in_bar);
    assert(input_bar.last_call != nullptr);
    const RecordedCall<F, X>& call = *input_bar.last_call;
    if constexpr (StatesTransposedDerivative<F, X>) {
      X slopes = stated_transposed_derivative(call.f, call.x, weights, call.value);
      for (std::size_t j = 0; j < number_count<X>(); ++j) {
        number_at(input_bar.x, j) += number_at(slopes, j);
      }
    } else {
      for (std::size_t j = 0; j < number_count<X>(); ++j) {
        X direction{};
        number_at(direction, j) = 1;
        Y column = stated_derivative(call.f, call.x, direction, call.value);
        for (std::size_t i = 0; i < number_count<Y>(); ++i) {
          number_at(input_bar.x, j) += number_at(column, i) * number_at(weights, i);
        }
      }
    }
    input_bar.last_call = call.previous;
    delete &call;
  }
};

} // namespace detail

/// A function whose stated derivative is used, instead of one found by looking inside it.
///
/// Call it like the function itself. It can also be passed to `jvp`, `gradient` and `jacobian`.
///
/// What the function holds or points to is constant in every derivative, also in nested ones where
/// a lambda's captures would take part. So the argument has to contain all that a derivative is
/// taken by: a temperature from energy and density takes both, in one array.
///
/// `gradient` calls `derivative` once for each number in the argument, or `transposed_derivative`
/// once if the function has it. It remembers each call on the heap until then, so it does not work
/// on a GPU.
///
/// The compiler does not inline the function, so it suits work that takes longer than a call.
///
/// @tparam F Type of the function, deduced from the constructor's argument.
template <class F> class WithDerivative {
public:
  /// Wraps a function.
  /// @param f Function with a member function `derivative`, see `StatesDerivative`.
  constexpr explicit WithDerivative(const F& f) : f_(f) {}

  /// Value of the function.
  /// @param x Point, a number or a small array.
  /// @return Value at `x`.
  template <PointValue X>
    requires StatesDerivative<F, X>
  ANSATZ_FUNCTION detail::ValueAt<F, X> operator()(const X& x) const {
    using Rule = detail::DerivativeRule<F, X>;
    detail::register_rule<Rule>();
    typename Rule::Input input(f_, x);
    typename Rule::Y y{};
    detail::mark_point(input.x);
    detail::mark_point(y);
    Rule::value(&input, &y);
    // Without this, Enzyme can delay the call until a gradient comes back, although the result is
    // read before. It never delays a call that is followed by code it does not know.
    asm volatile("");
    return detail::read_from_memory(y);
  }

private:
  F f_; ///< Function that is wrapped.
};

} // namespace ansatz::core
