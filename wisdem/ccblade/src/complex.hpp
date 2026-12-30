// Complex numbers for derivatives by the complex step method: f'(x) = Im f(x + ih) / h with a tiny h.
//
// Functions and comparisons that are not analytic follow the real part, as in openmdao.utils.cs_safe.
#pragma once
#include <cmath>
#include <complex>

namespace ccb {

struct Complex {
  std::complex<double> z;

  Complex() : z(0) {}
  Complex(double x) : z(x) {}
  Complex(double re, double im) : z(re, im) {}
  Complex(const std::complex<double>& x) : z(x) {}

  Complex& operator+=(const Complex& o) { z += o.z; return *this; }
  Complex& operator-=(const Complex& o) { z -= o.z; return *this; }
  Complex& operator*=(const Complex& o) { z *= o.z; return *this; }
  friend Complex operator+(const Complex& a, const Complex& b) { return a.z + b.z; }
  friend Complex operator-(const Complex& a, const Complex& b) { return a.z - b.z; }
  friend Complex operator*(const Complex& a, const Complex& b) { return a.z * b.z; }
  friend Complex operator/(const Complex& a, const Complex& b) { return a.z / b.z; }
  friend Complex operator-(const Complex& a) { return -a.z; }

  friend Complex sqrt(const Complex& a) { return std::sqrt(a.z); }
  friend Complex sin(const Complex& a) { return std::sin(a.z); }
  friend Complex cos(const Complex& a) { return std::cos(a.z); }
  friend Complex exp(const Complex& a) { return std::exp(a.z); }
  friend Complex log(const Complex& a) { return std::log(a.z); }
  friend Complex pow(const Complex& a, double p) { return std::pow(a.z, p); }
  friend Complex pow(const Complex& a, const Complex& p) { return std::exp(p.z * std::log(a.z)); }
  friend Complex abs(const Complex& a) { return a.z.real() < 0 ? -a.z : a.z; }
  // the formulas for general complex numbers lose tiny imaginary parts
  friend Complex acos(const Complex& a) { const double x = a.z.real(); return {std::acos(x), -a.z.imag() / std::sqrt(1 - x * x)}; }
  friend Complex atan2(const Complex& y, const Complex& x) {
    const double a = y.z.real(), b = y.z.imag(), c = x.z.real(), d = x.z.imag();
    return {std::atan2(a, c), (c * b - a * d) / (a * a + c * c)};
  }
};

inline double value(const Complex& x) { return x.z.real(); }

}  // namespace ccb
