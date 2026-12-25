// Complex numbers for derivatives by the complex step method: f'(x) = Im f(x + ih) / h with a tiny h.
//
// Functions and comparisons that are not analytic follow the real part.  Eigen treats the type as real, so that
// transposes and dot products do not conjugate.
#pragma once
#include <Eigen/Core>
#include <cmath>
#include <complex>

namespace gf {

struct Complex {
  std::complex<double> z;

  Complex() : z(0) {}
  Complex(double x) : z(x) {}
  Complex(double re, double im) : z(re, im) {}
  Complex(const std::complex<double>& x) : z(x) {}

  Complex& operator+=(const Complex& o) { z += o.z; return *this; }
  Complex& operator-=(const Complex& o) { z -= o.z; return *this; }
  Complex& operator*=(const Complex& o) { z *= o.z; return *this; }
  Complex& operator/=(const Complex& o) { z /= o.z; return *this; }
  friend Complex operator+(const Complex& a, const Complex& b) { return a.z + b.z; }
  friend Complex operator-(const Complex& a, const Complex& b) { return a.z - b.z; }
  friend Complex operator*(const Complex& a, const Complex& b) { return a.z * b.z; }
  friend Complex operator/(const Complex& a, const Complex& b) { return a.z / b.z; }
  friend Complex operator-(const Complex& a) { return -a.z; }

  friend bool operator<(const Complex& a, const Complex& b) { return a.z.real() < b.z.real(); }
  friend bool operator>(const Complex& a, const Complex& b) { return a.z.real() > b.z.real(); }
  friend bool operator<=(const Complex& a, const Complex& b) { return a.z.real() <= b.z.real(); }
  friend bool operator>=(const Complex& a, const Complex& b) { return a.z.real() >= b.z.real(); }
  friend bool operator==(const Complex& a, const Complex& b) { return a.z == b.z; }
  friend bool operator!=(const Complex& a, const Complex& b) { return a.z != b.z; }

  friend Complex sqrt(const Complex& a) { return std::sqrt(a.z); }
  friend Complex sin(const Complex& a) { return std::sin(a.z); }
  friend Complex cos(const Complex& a) { return std::cos(a.z); }
  friend Complex abs(const Complex& a) { return a.z.real() < 0 ? -a.z : a.z; }
};

inline double value(const Complex& x) { return x.z.real(); }

}  // namespace gf

namespace Eigen {
template <> struct NumTraits<gf::Complex> : NumTraits<double> {
  using Real = gf::Complex;
  using NonInteger = gf::Complex;
  using Nested = gf::Complex;
  using Literal = gf::Complex;
  enum { IsComplex = 0, IsInteger = 0, IsSigned = 1, RequireInitialization = 1, ReadCost = 2, AddCost = 2, MulCost = 6 };
};
template <typename Op> struct ScalarBinaryOpTraits<gf::Complex, double, Op> { using ReturnType = gf::Complex; };
template <typename Op> struct ScalarBinaryOpTraits<double, gf::Complex, Op> { using ReturnType = gf::Complex; };
}  // namespace Eigen
