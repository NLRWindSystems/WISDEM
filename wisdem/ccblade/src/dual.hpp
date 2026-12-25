// Forward-mode dual number with a fixed number of derivative lanes.
#pragma once
#include <cmath>

namespace ccb {

template <int N>
struct Dual {
  double v;
  double d[N];

  Dual() : v(0) { for (int i = 0; i < N; ++i) d[i] = 0; }
  Dual(double x) : v(x) { for (int i = 0; i < N; ++i) d[i] = 0; }

  Dual& operator+=(const Dual& o) { v += o.v; for (int i = 0; i < N; ++i) d[i] += o.d[i]; return *this; }
  Dual& operator-=(const Dual& o) { v -= o.v; for (int i = 0; i < N; ++i) d[i] -= o.d[i]; return *this; }
  Dual& operator*=(const Dual& o) { return *this = *this * o; }
  Dual& operator/=(const Dual& o) { return *this = *this / o; }

  friend Dual operator+(Dual a, const Dual& b) { a += b; return a; }
  friend Dual operator-(Dual a, const Dual& b) { a -= b; return a; }
  friend Dual operator-(Dual a) { a.v = -a.v; for (int i = 0; i < N; ++i) a.d[i] = -a.d[i]; return a; }
  friend Dual operator*(const Dual& a, const Dual& b) {
    Dual r; r.v = a.v * b.v;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return r;
  }
  friend Dual operator/(const Dual& a, const Dual& b) {
    Dual r; const double q = 1.0 / b.v; r.v = a.v * q;
    for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * q;
    return r;
  }
  friend Dual operator+(Dual a, double b) { a.v += b; return a; }
  friend Dual operator+(double b, Dual a) { a.v += b; return a; }
  friend Dual operator-(Dual a, double b) { a.v -= b; return a; }
  friend Dual operator-(double b, const Dual& a) { Dual r = -a; r.v += b; return r; }
  friend Dual operator*(Dual a, double b) { a.v *= b; for (int i = 0; i < N; ++i) a.d[i] *= b; return a; }
  friend Dual operator*(double b, Dual a) { return a * b; }
  friend Dual operator/(Dual a, double b) { return a * (1.0 / b); }
  friend Dual operator/(double b, const Dual& a) { return Dual(b) / a; }

  friend bool operator<(const Dual& a, const Dual& b) { return a.v < b.v; }
  friend bool operator>(const Dual& a, const Dual& b) { return a.v > b.v; }
  friend bool operator<=(const Dual& a, const Dual& b) { return a.v <= b.v; }
  friend bool operator>=(const Dual& a, const Dual& b) { return a.v >= b.v; }
  friend bool operator==(const Dual& a, const Dual& b) { return a.v == b.v; }
  friend bool operator!=(const Dual& a, const Dual& b) { return a.v != b.v; }

  friend Dual sqrt(const Dual& a) {
    Dual r; r.v = std::sqrt(a.v); const double q = 0.5 / r.v;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual sin(const Dual& a) {
    Dual r; r.v = std::sin(a.v); const double q = std::cos(a.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual cos(const Dual& a) {
    Dual r; r.v = std::cos(a.v); const double q = -std::sin(a.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual abs(const Dual& a) { return a.v < 0 ? -a : a; }
  // f(a) given its value and derivative
  friend Dual chain(const Dual& a, double f, double df) {
    Dual r; r.v = f;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * df;
    return r;
  }
  friend Dual exp(const Dual& a) { const double e = std::exp(a.v); return chain(a, e, e); }
  friend Dual log(const Dual& a) { return chain(a, std::log(a.v), 1.0 / a.v); }
  friend Dual acos(const Dual& a) { return chain(a, std::acos(a.v), -1.0 / std::sqrt(1.0 - a.v * a.v)); }
  friend Dual pow(const Dual& a, double p) { return chain(a, std::pow(a.v, p), p * std::pow(a.v, p - 1)); }
  friend Dual pow(const Dual& a, const Dual& p) { return exp(p * log(a)); }
  friend Dual atan2(const Dual& y, const Dual& x) {
    Dual r; r.v = std::atan2(y.v, x.v); const double q = 1.0 / (x.v * x.v + y.v * y.v);
    for (int i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * q;
    return r;
  }
};

inline double value(double x) { return x; }
template <int N> double value(const Dual<N>& x) { return x.v; }

}  // namespace ccb
