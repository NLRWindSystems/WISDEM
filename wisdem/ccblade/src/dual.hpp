// Forward-mode dual number with a fixed number of derivative lanes.  For second derivatives the scalar S is itself a dual
// number: the values of the lanes are then the first derivatives, and their lanes the second.
#pragma once
#include <cmath>
#include <type_traits>

namespace ccb {

inline double value(double x) { return x; }
template <int N, class S = double> struct Dual;
template <int N, class S> double value(const Dual<N, S>& x) { return value(x.v); }

template <int N, class S>
struct Dual {
  S v;
  S d[N];

  Dual() : v(0.0) { for (int i = 0; i < N; ++i) d[i] = S(0.0); }
  Dual(const S& x) : v(x) { for (int i = 0; i < N; ++i) d[i] = S(0.0); }
  template <class U, std::enable_if_t<std::is_arithmetic<U>::value, int> = 0>
  Dual(U x) : v(double(x)) { for (int i = 0; i < N; ++i) d[i] = S(0.0); }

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
    Dual r; const S q = 1.0 / b.v; r.v = a.v * q;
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

  friend bool operator<(const Dual& a, const Dual& b) { return value(a.v) < value(b.v); }
  friend bool operator>(const Dual& a, const Dual& b) { return value(a.v) > value(b.v); }
  friend bool operator<=(const Dual& a, const Dual& b) { return value(a.v) <= value(b.v); }
  friend bool operator>=(const Dual& a, const Dual& b) { return value(a.v) >= value(b.v); }
  friend bool operator==(const Dual& a, const Dual& b) { return value(a.v) == value(b.v); }
  friend bool operator!=(const Dual& a, const Dual& b) { return value(a.v) != value(b.v); }

  friend Dual sqrt(const Dual& a) {
    Dual r; using std::sqrt; r.v = sqrt(a.v); const S q = 0.5 / r.v;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual sin(const Dual& a) {
    Dual r; using std::sin; r.v = sin(a.v); using std::cos; const S q = cos(a.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual cos(const Dual& a) {
    Dual r; using std::cos; r.v = cos(a.v); using std::sin; const S q = -sin(a.v);
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * q;
    return r;
  }
  friend Dual abs(const Dual& a) { return value(a.v) < 0 ? -a : a; }
  // f(a) given its value and derivative
  friend Dual chain(const Dual& a, const S& f, const S& df) {
    Dual r; r.v = f;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * df;
    return r;
  }
  friend Dual exp(const Dual& a) { using std::exp; const S e = exp(a.v); return chain(a, e, e); }
  friend Dual log(const Dual& a) { using std::log; return chain(a, log(a.v), 1.0 / a.v); }
  friend Dual acos(const Dual& a) { using std::acos; using std::sqrt; return chain(a, acos(a.v), -1.0 / sqrt(1.0 - a.v * a.v)); }
  friend Dual pow(const Dual& a, double p) { using std::pow; return chain(a, pow(a.v, p), p * pow(a.v, p - 1)); }
  friend Dual pow(const Dual& a, const Dual& p) { return exp(p * log(a)); }
  friend Dual atan2(const Dual& y, const Dual& x) {
    Dual r; using std::atan2; r.v = atan2(y.v, x.v); const S q = 1.0 / (x.v * x.v + y.v * y.v);
    for (int i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * q;
    return r;
  }
};


}  // namespace ccb
