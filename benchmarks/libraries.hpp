/// @file
/// The same few functions for each SIMD library, so that one kernel runs with all of them.
///
/// Each class has the type `Batch`, the number of `lanes`, and the functions that the kernels need.
/// They call what the library offers for it, as its users would.
#pragma once

#include <ansatz/core/math.hpp>
#include <ansatz/core/simd.hpp>

#include <Eigen/Core>
#include <alpaka/alpaka.hpp>
#include <hwy/highway.h>
// Highway wants this one after the other.
#include <hwy/contrib/math/math-inl.h>
#include <xsimd/xsimd.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ansatz::benchmarks {

/// Plain numbers, which the compiler turns into SIMD by itself where it can.
template <class T> struct Plain {
  static constexpr const char* name = "plain numbers";
  using Batch = T;
  static constexpr std::size_t lanes = 1;
  static Batch load(const T* p) { return *p; }
  static void store(T* p, Batch x) { *p = x; }
  static Batch number(double x) { return static_cast<T>(x); }
  static Batch multiply_add(Batch a, Batch b, Batch c) { return a * b + c; }
  static Batch sqrt(Batch x) { return std::sqrt(x); }
  static Batch exp(Batch x) { return std::exp(x); }
  static Batch log(Batch x) { return std::log(x); }
};

/// `ansatz::core::Simd` without its math functions.
template <class T> struct AnsatzBatch {
  using Batch = core::Simd<T>;
  static constexpr std::size_t lanes = Batch::size;
  static Batch load(const T* p) {
    return Batch([&](int lane) { return p[lane]; });
  }
  static void store(T* p, Batch x) {
    for (int lane = 0; lane < Batch::size; ++lane) p[lane] = x[lane];
  }
  static Batch number(double x) { return Batch(x); }
  static Batch multiply_add(Batch a, Batch b, Batch c) { return a * b + c; }
};

/// `ansatz::core::Simd`.
template <class T> struct Ansatz : AnsatzBatch<T> {
  static constexpr const char* name = "ansatz";
  using Batch = core::Simd<T>;
  static Batch sqrt(Batch x) { return core::sqrt(x); }
  static Batch exp(Batch x) { return core::exp(x); }
  static Batch log(Batch x) { return core::log(x); }
};

/// xsimd.
template <class T> struct Xsimd {
  static constexpr const char* name = "xsimd";
  using Batch = xsimd::batch<T>;
  static constexpr std::size_t lanes = Batch::size;
  static Batch load(const T* p) { return Batch::load_aligned(p); }
  static void store(T* p, Batch x) { x.store_aligned(p); }
  static Batch number(double x) { return Batch(static_cast<T>(x)); }
  static Batch multiply_add(Batch a, Batch b, Batch c) { return xsimd::fma(a, b, c); }
  static Batch sqrt(Batch x) { return xsimd::sqrt(x); }
  static Batch exp(Batch x) { return xsimd::exp(x); }
  static Batch log(Batch x) { return xsimd::log(x); }
};

/// Google Highway, compiled for one processor. Its `log` of 0, negative numbers and NaN is finite.
template <class T> struct Highway {
  static constexpr const char* name = "Highway";
  using Tag = hwy::HWY_NAMESPACE::ScalableTag<T>;
  using Batch = hwy::HWY_NAMESPACE::Vec<Tag>;
  static constexpr std::size_t lanes = hwy::HWY_NAMESPACE::MaxLanes(Tag());
  static Batch load(const T* p) { return hwy::HWY_NAMESPACE::Load(Tag(), p); }
  static void store(T* p, Batch x) { hwy::HWY_NAMESPACE::Store(x, Tag(), p); }
  static Batch number(double x) { return hwy::HWY_NAMESPACE::Set(Tag(), static_cast<T>(x)); }
  static Batch multiply_add(Batch a, Batch b, Batch c) {
    return hwy::HWY_NAMESPACE::MulAdd(a, b, c);
  }
  static Batch sqrt(Batch x) { return hwy::HWY_NAMESPACE::Sqrt(x); }
  static Batch exp(Batch x) { return hwy::HWY_NAMESPACE::Exp(Tag(), x); }
  static Batch log(Batch x) { return hwy::HWY_NAMESPACE::Log(Tag(), x); }
};

/// Arrays of Eigen with one register each. Eigen's arrays have no function for `a * b + c`.
template <class T> struct EigenArray {
  static constexpr const char* name = "Eigen";
  static constexpr std::size_t lanes = Ansatz<T>::lanes;
  using Batch = Eigen::Array<T, static_cast<int>(lanes), 1>;
  static Batch load(const T* p) { return Eigen::Map<const Batch, Eigen::AlignedMax>(p); }
  static void store(T* p, const Batch& x) {
    Eigen::Map<Batch, Eigen::AlignedMax> to(p);
    to = x;
  }
  static Batch number(double x) { return Batch::Constant(static_cast<T>(x)); }
  static Batch multiply_add(const Batch& a, const Batch& b, const Batch& c) { return a * b + c; }
  static Batch sqrt(const Batch& x) { return x.sqrt(); }
  static Batch exp(const Batch& x) { return x.exp(); }
  static Batch log(const Batch& x) { return x.log(); }
};

/// alpaka's SIMD type, which uses `std::experimental::simd` where the standard library has it.
template <class T> struct Alpaka {
  static constexpr const char* name = "alpaka";
  static constexpr std::size_t lanes = Ansatz<T>::lanes;
  using Batch = alpaka::Simd<T, static_cast<std::uint32_t>(lanes)>;
  using Alignment = alpaka::Alignment<static_cast<std::uint32_t>(sizeof(T) * lanes)>;
  static Batch load(const T* p) {
    Batch x;
    x.copyFrom(p, Alignment());
    return x;
  }
  static void store(T* p, const Batch& x) { x.copyTo(p, Alignment()); }
  static Batch number(double x) { return Batch::fill(static_cast<T>(x)); }
  static Batch multiply_add(const Batch& a, const Batch& b, const Batch& c) { return a * b + c; }
  static Batch sqrt(const Batch& x) { return alpaka::math::sqrt(x); }
  static Batch exp(const Batch& x) { return alpaka::math::exp(x); }
  static Batch log(const Batch& x) { return alpaka::math::log(x); }
};

} // namespace ansatz::benchmarks
