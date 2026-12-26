/// @file
/// Which parts of a field to evaluate, and the results at the points of a cell.
///
/// What to evaluate is a sum of tags from `ansatz::tensor::eval`. The same tags say what a result
/// is multiplied with when it is integrated: the values, gradients or divergence of the test
/// functions \f$\varphi\f$.
///
/// | Tag | Read at a point | Store at a point | Term it adds |
/// | --- | --- | --- | --- |
/// | `eval::value` | `value(q)` | `set_source(q, s)` | \f$\int s \cdot \varphi\f$ |
/// | `eval::gradient` | `gradient(q)` | `set_flux(q, f)` | \f$\int f : \nabla \varphi\f$ |
/// | `eval::divergence` | `divergence(q)` | `set_pressure(q, p)` | \f$\int p \, \nabla \cdot \varphi\f$ |
///
/// Reading or storing what was not asked for does not compile.
#pragma once

#include <ansatz/core/annotations.hpp>
#include <ansatz/core/simd.hpp>
#include <ansatz/linalg/small_matrix.hpp>
#include <ansatz/linalg/small_vector.hpp>

#include <array>
#include <cassert>
#include <cstddef>
#include <span>
#include <type_traits>

namespace ansatz::tensor {

/// The parts of a field that can be asked for.
namespace eval {

/// A set of parts, known at compile time.
///
/// Add `ansatz::tensor::eval::value`, `ansatz::tensor::eval::gradient` and
/// `ansatz::tensor::eval::divergence` to get one. Neither their order nor repetition matters.
///
/// @tparam Mask One bit for each part.
template <unsigned Mask> struct Targets {
  /// Whether all of some parts are in this set.
  /// @param other The parts to look for.
  /// @return `true` if none is missing.
  template <unsigned Other>
  [[nodiscard]] static consteval bool contains([[maybe_unused]] Targets<Other> other) {
    return (Mask & Other) == Other;
  }

  /// The parts of both sets.
  /// @param a First set.
  /// @param b Second set.
  /// @return Their union.
  template <unsigned Other>
  friend consteval Targets<Mask | Other> operator+([[maybe_unused]] Targets a,
                                                   [[maybe_unused]] Targets<Other> b) {
    return {};
  }
};

/// Values.
inline constexpr Targets<1U << 0U> value;

/// Derivatives by each physical coordinate.
inline constexpr Targets<1U << 1U> gradient;

/// The sum of the derivatives of each component along its own direction.
///
/// It needs as many components as directions. It can also be read off the gradient, but takes less
/// memory: one number for each point instead of nine in 3D.
inline constexpr Targets<1U << 2U> divergence;

} // namespace eval

namespace detail {

template <class T> inline constexpr bool is_target_set = false;
template <unsigned Mask> inline constexpr bool is_target_set<eval::Targets<Mask>> = true;

// Takes the place of an array that is not needed. Each has a type of its own, as two empty members
// of the same type cannot share an address.
template <int Tag> struct Missing {};

template <bool Needed, class Real, std::size_t Size, int Tag>
using Stored = std::conditional_t<Needed, std::array<Real, Size>, Missing<Tag>>;

} // namespace detail

namespace eval {

/// Any `Targets`.
template <class T>
concept TargetSet = detail::is_target_set<std::remove_const_t<T>>;

} // namespace eval

namespace detail {

// Parts of a field at one point, in a single array, as `core::PointValue` asks for.
template <core::Number Real, int Dimension, int Components, auto Parts> class PointNumbers {
public:
  using value_type = Real;

  ANSATZ_FUNCTION static constexpr std::size_t size() { return divergence_place + has_divergence; }

  ANSATZ_FUNCTION constexpr Real& operator[](std::size_t i) {
    assert(i < size());
    return numbers_[i];
  }
  ANSATZ_FUNCTION constexpr const Real& operator[](std::size_t i) const {
    assert(i < size());
    return numbers_[i];
  }

protected:
  static constexpr auto component_count = static_cast<std::size_t>(Components);
  static constexpr auto dimension = static_cast<std::size_t>(Dimension);
  static constexpr std::size_t has_divergence = Parts.contains(eval::divergence) ? 1 : 0;

  // The values come first, then the gradient row by row, then the divergence.
  static constexpr std::size_t gradient_place = Parts.contains(eval::value) ? component_count : 0;
  static constexpr std::size_t divergence_place =
      gradient_place + (Parts.contains(eval::gradient) ? component_count * dimension : 0);

private:
  std::array<Real, divergence_place + has_divergence> numbers_{};
};

} // namespace detail

/// What a function at one point works with: the parts of a field that were evaluated there.
///
/// It is a copy, so storing a result does not change it. It is also a small array of numbers, a
/// `core::PointValue`, so `ansatz::core::jvp` can take the derivative of the function by all parts
/// together.
///
/// @tparam Real Type of the numbers.
/// @tparam Dimension Number of directions.
/// @tparam Components Number of components of the field.
/// @tparam Read The parts, an `ansatz::tensor::eval::Targets`.
template <core::Number Real, int Dimension, int Components, eval::TargetSet auto Read>
class PointInput : public detail::PointNumbers<Real, Dimension, Components, Read> {
  using Numbers = detail::PointNumbers<Real, Dimension, Components, Read>; ///< Holds the numbers.
  using Numbers::component_count;
  using Numbers::dimension;

public:
  /// The values of all components.
  /// @return One number for each component.
  [[nodiscard]] ANSATZ_FUNCTION constexpr linalg::SmallVector<Real, Components> value() const
    requires(decltype(Read)::contains(eval::value))
  {
    linalg::SmallVector<Real, Components> result;
    for (std::size_t c = 0; c < component_count; ++c) result[c] = (*this)[c];
    return result;
  }

  /// The derivatives of all components by the physical coordinates.
  /// @return One row for each component and one column for each direction.
  [[nodiscard]] ANSATZ_FUNCTION constexpr linalg::SmallMatrix<Real, Components, Dimension>
  gradient() const
    requires(decltype(Read)::contains(eval::gradient))
  {
    linalg::SmallMatrix<Real, Components, Dimension> result;
    for (std::size_t c = 0; c < component_count; ++c) {
      for (std::size_t d = 0; d < dimension; ++d) {
        result[c, d] = (*this)[Numbers::gradient_place + c * dimension + d];
      }
    }
    return result;
  }

  /// The divergence.
  /// @return The sum of the diagonal of the gradient.
  [[nodiscard]] ANSATZ_FUNCTION constexpr Real divergence() const
    requires(decltype(Read)::contains(eval::divergence))
  {
    return (*this)[Numbers::divergence_place];
  }
};

/// What a function at one point returns: what the test functions are multiplied with there.
///
/// All of it is 0 until it is set, so what a function leaves out adds nothing to the integral. Like
/// `ansatz::tensor::PointInput`, it is a `core::PointValue`.
///
/// @tparam Real Type of the numbers.
/// @tparam Dimension Number of directions.
/// @tparam Components Number of components of the field.
/// @tparam Write The parts of the test functions, an `ansatz::tensor::eval::Targets`.
template <core::Number Real, int Dimension, int Components, eval::TargetSet auto Write>
class PointOutput : public detail::PointNumbers<Real, Dimension, Components, Write> {
  using Numbers = detail::PointNumbers<Real, Dimension, Components, Write>; ///< Holds the numbers.
  using Numbers::component_count;
  using Numbers::dimension;

public:
  /// Sets what the test functions are multiplied with.
  /// @param source One number for each component.
  ANSATZ_FUNCTION constexpr void set_source(const linalg::SmallVector<Real, Components>& source)
    requires(decltype(Write)::contains(eval::value))
  {
    for (std::size_t c = 0; c < component_count; ++c) (*this)[c] = source[c];
  }

  /// Sets what the gradients of the test functions are multiplied with.
  /// @param flux One row for each component and one column for each direction.
  ANSATZ_FUNCTION constexpr void
  set_flux(const linalg::SmallMatrix<Real, Components, Dimension>& flux)
    requires(decltype(Write)::contains(eval::gradient))
  {
    for (std::size_t c = 0; c < component_count; ++c) {
      for (std::size_t d = 0; d < dimension; ++d) {
        (*this)[Numbers::gradient_place + c * dimension + d] = flux[c, d];
      }
    }
  }

  /// Sets what the divergence of the test functions is multiplied with.
  /// @param pressure The number.
  ANSATZ_FUNCTION constexpr void set_pressure(const Real& pressure)
    requires(decltype(Write)::contains(eval::divergence))
  {
    (*this)[Numbers::divergence_place] = pressure;
  }
};

/// Parts of a field at the points of a cell, and what is integrated afterwards.
///
/// An evaluator fills it. A function that works at one point then takes what was evaluated there,
/// and returns what to integrate:
///
/// ```cpp
/// using Fields = Evaluator::Fields<eval::value + eval::gradient>;
/// evaluator.for_each_point(fields, [&](const Fields::Input& in) {
///   Fields::Output out;
///   out.set_flux(outer(in.value(), velocity) - diffusivity * in.gradient());
///   out.set_source(source(in.value()));
///   return out;
/// });
/// ```
///
/// The other way is to read and store with the number of a point, for example if a function needs
/// several fields:
///
/// ```cpp
/// evaluator.for_each_point([&](std::size_t q) {
///   const auto u = fields.value(q);
///   const auto slope = fields.gradient(q);
///   fields.set_flux(q, outer(u, velocity) - diffusivity * slope);
///   fields.set_source(q, source(u));
/// });
/// ```
///
/// @warning In this second way, what is stored replaces what was read: `set_source` overwrites
/// `value` at that point, `set_flux` the gradient and `set_pressure` the divergence. This keeps the
/// memory small. So read all that a point needs before storing anything there, and store something
/// for each part that is integrated.
///
/// It is large for many points and components, for example 80 kB for 5 components at 512 points in
/// `double`. It can be part of the scratch memory of a kernel, see `ansatz::core::KernelScratch`.
///
/// @tparam Real Type of the numbers. With `Simd`, each lane is a cell of its own.
/// @tparam Dimension Number of directions.
/// @tparam Components Number of components of the field.
/// @tparam Points Number of points.
/// @tparam Read What can be read, an `ansatz::tensor::eval::Targets`.
/// @tparam Write What can be stored for the integration.
template <core::Number Real, int Dimension, int Components, int Points, eval::TargetSet auto Read,
          eval::TargetSet auto Write = Read>
  requires(Dimension > 0 && Components > 0 && Points > 0 &&
           (Components == Dimension || !(Read + Write).contains(eval::divergence)))
class PointFields {
public:
  static constexpr auto read_targets = Read;    ///< What can be read.
  static constexpr auto write_targets = Write;  ///< What can be stored.
  static constexpr auto targets = Read + Write; ///< What can be read or stored.

  /// All that can be read at one point.
  using Input = PointInput<Real, Dimension, Components, Read>;

  /// All that can be stored at one point.
  using Output = PointOutput<Real, Dimension, Components, Write>;

  /// Copies all that can be read at a point.
  /// @param q Number of the point.
  /// @return The copy.
  [[nodiscard]] ANSATZ_FUNCTION constexpr Input read(std::size_t q) const {
    assert(q < point_count);
    Input in;
    copy_point<Read>(*this, q, [&](std::size_t i, const Real& stored) { in[i] = stored; });
    return in;
  }

  /// Stores all that is integrated at a point, also the parts that are 0.
  /// @param q Number of the point.
  /// @param out What to store.
  /// @post What could be read at the point is overwritten, if it shares memory with this.
  ANSATZ_FUNCTION constexpr void store(std::size_t q, const Output& out) {
    assert(q < point_count);
    copy_point<Write>(*this, q, [&](std::size_t i, Real& stored) { stored = out[i]; });
  }

  /// The values of all components.
  /// @param q Number of the point.
  /// @return One number for each component.
  /// @pre `q` is less than `Points`, here and in all other functions.
  [[nodiscard]] ANSATZ_FUNCTION constexpr linalg::SmallVector<Real, Components>
  value(std::size_t q) const
    requires(decltype(Read)::contains(eval::value))
  {
    assert(q < point_count);
    linalg::SmallVector<Real, Components> result;
    for (std::size_t c = 0; c < component_count; ++c) result[c] = values_[c * point_count + q];
    return result;
  }

  /// The derivatives of all components by the physical coordinates.
  /// @param q Number of the point.
  /// @return One row for each component and one column for each direction.
  [[nodiscard]] ANSATZ_FUNCTION constexpr linalg::SmallMatrix<Real, Components, Dimension>
  gradient(std::size_t q) const
    requires(decltype(Read)::contains(eval::gradient))
  {
    assert(q < point_count);
    linalg::SmallMatrix<Real, Components, Dimension> result;
    for (std::size_t c = 0; c < component_count; ++c) {
      for (std::size_t d = 0; d < dimension; ++d) result[c, d] = derivatives_[start(c, d) + q];
    }
    return result;
  }

  /// The divergence.
  /// @param q Number of the point.
  /// @return The sum of the diagonal of the gradient.
  [[nodiscard]] ANSATZ_FUNCTION constexpr Real divergence(std::size_t q) const
    requires(decltype(Read)::contains(eval::divergence))
  {
    assert(q < point_count);
    return divergences_[q];
  }

  /// Stores what the test functions are multiplied with.
  /// @param q Number of the point.
  /// @param source One number for each component.
  /// @post `value(q)` is overwritten.
  ANSATZ_FUNCTION constexpr void set_source(std::size_t q,
                                            const linalg::SmallVector<Real, Components>& source)
    requires(decltype(Write)::contains(eval::value))
  {
    assert(q < point_count);
    for (std::size_t c = 0; c < component_count; ++c) values_[c * point_count + q] = source[c];
  }

  /// Stores what the gradients of the test functions are multiplied with.
  /// @param q Number of the point.
  /// @param flux One row for each component and one column for each direction.
  /// @post `gradient(q)` is overwritten.
  ANSATZ_FUNCTION constexpr void
  set_flux(std::size_t q, const linalg::SmallMatrix<Real, Components, Dimension>& flux)
    requires(decltype(Write)::contains(eval::gradient))
  {
    assert(q < point_count);
    for (std::size_t c = 0; c < component_count; ++c) {
      for (std::size_t d = 0; d < dimension; ++d) derivatives_[start(c, d) + q] = flux[c, d];
    }
  }

  /// Stores what the divergence of the test functions is multiplied with.
  /// @param q Number of the point.
  /// @param pressure The number.
  /// @post `divergence(q)` is overwritten.
  ANSATZ_FUNCTION constexpr void set_pressure(std::size_t q, const Real& pressure)
    requires(decltype(Write)::contains(eval::divergence))
  {
    assert(q < point_count);
    divergences_[q] = pressure;
  }

  /// @name Arrays over all points
  /// For evaluators, which fill and integrate them. A function that works at one point does not
  /// need them.
  /// @{

  /// One component at all points.
  /// @param self These results. If they are constant, the numbers can only be read.
  /// @param c The component.
  /// @return One number for each point.
  template <class Self>
    requires(targets.contains(eval::value))
  [[nodiscard]] ANSATZ_FUNCTION constexpr auto values(this Self& self, std::size_t c) {
    assert(c < component_count);
    return std::span(self.values_).subspan(c * point_count).template first<point_count>();
  }

  /// One derivative of one component at all points.
  /// @param self These results. If they are constant, the numbers can only be read.
  /// @param c The component.
  /// @param d The direction.
  /// @return One number for each point.
  template <class Self>
    requires(targets.contains(eval::gradient))
  [[nodiscard]] ANSATZ_FUNCTION constexpr auto derivatives(this Self& self, std::size_t c,
                                                           std::size_t d) {
    assert(c < component_count && d < dimension);
    return std::span(self.derivatives_).subspan(start(c, d)).template first<point_count>();
  }

  /// The divergence at all points.
  /// @param self These results. If they are constant, the numbers can only be read.
  /// @return One number for each point.
  template <class Self>
    requires(targets.contains(eval::divergence))
  [[nodiscard]] ANSATZ_FUNCTION constexpr auto divergences(this Self& self) {
    return std::span(self.divergences_);
  }

  /// @}

private:
  static constexpr auto point_count = static_cast<std::size_t>(Points);         ///< `Points`.
  static constexpr auto component_count = static_cast<std::size_t>(Components); ///< `Components`.
  static constexpr auto dimension = static_cast<std::size_t>(Dimension);        ///< `Dimension`.

  /// Goes through the numbers of a point, in the order of `PointInput` and `PointOutput`.
  /// @tparam Parts The parts to go through.
  /// @param self The fields.
  /// @param q Number of the point.
  /// @param copy Called with the place in that order, and the number.
  template <auto Parts, class Self, class Copy>
  ANSATZ_FUNCTION static constexpr void copy_point(Self& self, std::size_t q, const Copy& copy) {
    std::size_t i = 0;
    if constexpr (Parts.contains(eval::value)) {
      for (std::size_t c = 0; c < component_count; ++c) {
        copy(i++, self.values_[c * point_count + q]);
      }
    }
    if constexpr (Parts.contains(eval::gradient)) {
      for (std::size_t k = 0; k < component_count * dimension; ++k) {
        copy(i++, self.derivatives_[k * point_count + q]);
      }
    }
    if constexpr (Parts.contains(eval::divergence)) copy(i, self.divergences_[q]);
  }

  /// Where the derivatives of one component along one direction start.
  /// @param c The component.
  /// @param d The direction.
  /// @return Place of that at the first point.
  ANSATZ_FUNCTION static constexpr std::size_t start(std::size_t c, std::size_t d) {
    return (c * dimension + d) * point_count;
  }

  /// The type of an array, or an empty one if it is not needed.
  template <bool Needed, std::size_t Size, int Tag>
  using Stored = detail::Stored<Needed, Real, Size, Tag>;

  /// All points for the first component, then for the next.
  [[no_unique_address]] Stored<targets.contains(eval::value), component_count * point_count, 0>
      values_{};
  /// All points for the first component and direction, then for the next direction.
  [[no_unique_address]] Stored<targets.contains(eval::gradient),
                               component_count * dimension * point_count, 1>
      derivatives_{};
  /// One number for each point.
  [[no_unique_address]] Stored<targets.contains(eval::divergence), point_count, 2> divergences_{};
};

} // namespace ansatz::tensor
