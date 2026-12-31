// Blade element momentum equations for one blade section.
//
// Follows Ning (2014), doi:10.1002/we.1636, and Ning (2021), doi:10.1007/s00158-021-02883-6:
// one unknown, the inflow angle phi.  The equations are written in terms of
//
//   A = cn s / (4 F |sin phi|),  T = ct s / (4 F |sin phi|),  s = B c / (2 pi r),
//
// which gives  Vy sin(phi) (1 - A / sin(phi)) = Vx (cos(phi) + T)  in the momentum region.
// This form has no poles, so hover (Vx = 0), a parked rotor (Vy = 0) and reversed flow need
// no special equations.  |sin phi| makes the wake swirl oppose the torque for either
// direction of flow through the disk.
//
// Internally the propeller convention is used: the rotor adds u to Vx and cn > 0 is thrust.
// Turbine results change sign on input and output.
#pragma once
#include "airfoil.hpp"

namespace ccb {

struct Options {
  int B = 3;
  bool turbine = true, tip_loss = true, hub_loss = true, swirl = true, drag = true, induction = true;
  bool inverse = false;          // the twist input holds the wanted angle of attack
  bool buhl_with_loss = true;    // tip loss inside Buhl's fit, or only in the loading (CCBlade.jl)
  int re_iterations = 1;         // above 1: Reynolds and Mach numbers include induction
  bool mach_correction = false;  // Prandtl-Glauert
  double re_ref = 0, re_exp = 0; // cd (re_ref / Re)^re_exp
  bool rotation = false;         // Du-Selig lift, Eggers drag
  double du_a = 1, du_b = 1, du_d = 1;
  int npts = 20;                 // scan points per quadrant
  double skew = 0;               // factor K of the skewed wake correction, 15 pi / 32 after Pitt and Peters
};

enum Lane { kR, kChord, kTwist, kRhub, kRtip, kVx, kVy, kPitch, kRho, kMu, kSound, kDcl, kDcd, kDcm, kSlope, kAlpha0, kAlong, kSkew2, kInputs };
enum Out { oNp, oTp, oMp, oA, oAp, oU, oV, oPhi, oAlpha, oW, oRe, oMach, oCl, oCd, oCm, oCn, oCt, oF, oTwist, kOutputs };

// Skewed wake: relative change of the axial induction a, K tan(chi / 2) cos(psi - psi0) r / R with the angle of the wake
// chi = (1 + 0.6 a) chi0.  Written with the component of the wind's direction along the blade, sin(chi0) cos(psi - psi0), and
// q = sin(chi0)^2, because psi0 has no value without skew.
template <class T>
T skewed_wake(const T& a, const T& along, const T& q, double K) {
  using std::atan2; using std::cos; using std::sin; using std::sqrt;
  const T k = 0.5 * (1.0 + 0.6 * a);
  if (value(q) < 1e-5) return K * along * k * (1.0 + q * (k * k / 3.0 + 1.0 / 6));
  const T s = sqrt(q), half = k * atan2(s, T(sqrt(1.0 - q + 1e-30)));
  if (value(half) >= kPi / 4) return K * along / s;  // limit as in AeroDyn
  return K * along / s * sin(half) / cos(half);
}

template <class T> T prandtl(const T& f) { return (2.0 / kPi) * acos(exp(-f)); }

// Residual at phi, and with q != nullptr all section results.
template <class T>
T section(const T& phi, const T* x, const AirfoilData& af, const Options& o, T* q) {
  using std::abs; using std::acos; using std::atan2; using std::cos; using std::exp; using std::log; using std::pow; using std::sin; using std::sqrt;
  const T &r = x[kR], &c = x[kChord], &Vx = x[kVx], &Vy = x[kVy];
  const double side = o.turbine ? -1.0 : 1.0;
  const T sp = sin(phi), cp = cos(phi);
  T alpha = o.inverse ? x[kTwist] : o.turbine ? T(phi - x[kTwist] - x[kPitch]) : T(x[kTwist] + x[kPitch] - phi);

  T F(1.0);
  if (o.tip_loss) F = F * prandtl(T(o.B / 2.0 * (x[kRtip] - r) / (r * abs(sp))));
  if (o.hub_loss && value(x[kRhub]) > 0) F = F * prandtl(T(o.B / 2.0 * (r - x[kRhub]) / (x[kRhub] * abs(sp))));

  const T W0 = sqrt(Vx * Vx + Vy * Vy);
  T W = W0, Re, Mach, cl, cd, cm, cn, ct, R;
  const auto air = [&]() {  // coefficients at alpha and W
    Re = x[kRho] * W * c / x[kMu];
    Mach = W / x[kSound];
    T k[3]; lookup(af, alpha, Re, Mach, k);
    cl = k[0] + x[kDcl]; cd = k[1] + x[kDcd]; cm = k[2] + x[kDcm];
    if (o.re_exp != 0) cd = cd * pow(o.re_ref / Re, o.re_exp);
    if (o.mach_correction) cl = cl / sqrt(1.0 - Mach * Mach);
    if (o.rotation && std::abs(value(x[kSlope])) > 1) {
      const T vt = Vy * x[kRtip] / r, lam = abs(vt) / sqrt(Vx * Vx + vt * vt), cr = c / r;
      if (value(lam) > 1e-2) {
        const T e = pow(cr, T(o.du_d * x[kRtip] / (lam * r)));
        const T gain = (1.6 * cr / 0.1267 * (o.du_a - e) / (o.du_b + e) - 1.0) / x[kSlope];
        const double top = std::atan(1 / 0.12) - 5 * kPi / 180, full = 30 * kPi / 180;
        const T aa = abs(alpha);
        T fade(1.0);
        if (value(aa) >= top) fade = T(0.0);
        else if (value(aa) > full) { fade = (top - aa) / (top - full); fade = fade * fade; }
        const T dcl = fade * gain * (x[kSlope] * (alpha - x[kAlpha0]) - cl);
        cl = cl + dcl;
        // over alpha, as in AirfoilPrep; over phi (CCBlade.jl) this has a pole near 97 deg
        cd = cd + dcl * (sin(alpha) - 0.12 * cos(alpha)) / (cos(alpha) + 0.12 * sin(alpha));
      }
    }
  };
  for (int it = 0; it < o.re_iterations; ++it) {
    air();
    const T lp = side * cl;
    cn = lp * cp - cd * sp; ct = lp * sp + cd * cp;
    if (!o.induction) { R = Vy * sp - Vx * cp; continue; }

    const T s = o.B * c / (2 * kPi * r) / (4.0 * F * abs(sp));
    const T A = (o.drag ? cn : T(lp * cp)) * s, S = o.swirl ? T((o.drag ? ct : T(lp * sp)) * s) : T(0.0);
    const T kappa = A / sp;
    T D = 1.0 - kappa;                       // 1 / (1 + u / Vx)
    if (value(kappa) < -2.0 / 3) {           // high induction: Buhl's fit instead of momentum
      const T L = o.buhl_with_loss ? F : T(1.0);
      const T z = -2.0 * kappa * L, g1 = z - 10.0 / 9 + L, g2 = sqrt(z - (4.0 / 3 - L) * L);
      const T a = value(g1) > 0 ? T((z - 4.0 / 9) / (g1 + g2)) : T((g1 - g2) / (z - 25.0 / 9 + 2.0 * L));
      D = 1.0 / (1.0 - a);
    }
    const T den = cp + S;
    R = Vy * sp * D - Vx * den;
    if (it + 1 < o.re_iterations || q) {     // at the solution both expressions are equal
      W = std::abs(value(Vy)) >= std::abs(value(Vx)) ? T(Vy / den) : T(Vx / (sp * D));
      if (it + 1 < o.re_iterations && !(value(W) > 0.05 * value(W0) && value(W) < 20 * value(W0))) W = W0;
    }
  }
  if (!q) return R;

  T u = W * sp - Vx;
  const T v = Vy - W * cp;
  // Loads carry the tip loss, velocities do not: G gives the wake velocity with the same thrust
  T arg = Vx * Vx + 4.0 * u * (Vx + u) * F;
  if (!(value(arg) > 1e-12 * value(W0) * value(W0))) arg = T(1e-12 * value(W0) * value(W0));
  T root = sqrt(arg); if (value(W * sp) < 0) root = -root;
  const T bottom = Vx + root;
  const T G = !o.induction || value(bottom) == 0 ? T(1.0) : T(2.0 * (Vx + u) * F / bottom);
  T angle = phi;
  if (o.skew != 0 && o.induction && !o.inverse && value(Vx) != 0) {  // the axial induction changes, the tangential one does not
    u = u * (1.0 + skewed_wake(T(side * u / Vx), x[kAlong], x[kSkew2], o.skew) * r / x[kRtip]);
    const T axial = Vx + u, around = Vy - v;
    angle = atan2(axial, around);
    W = sqrt(axial * axial + around * around);
    alpha = alpha + side * (phi - angle);
    if (o.re_iterations == 1) { const T full = W; W = W0; air(); W = full; } else air();
    const T lp = side * cl, sa = axial / W, ca = around / W;
    cn = lp * ca - cd * sa; ct = lp * sa + cd * ca;
  }
  const T load = 0.5 * x[kRho] * W * W * c;
  q[oNp] = side * cn * load; q[oTp] = side * ct * load; q[oMp] = cm * load * c;
  q[oA] = value(Vx) == 0 ? T(0.0) : T(side * u / Vx);
  q[oAp] = value(Vy) == 0 ? T(0.0) : T(side * v / Vy);
  q[oU] = side * u * G; q[oV] = side * v * G;
  q[oPhi] = angle; q[oAlpha] = alpha; q[oW] = W;
  q[oRe] = x[kRho] * W * c / x[kMu]; q[oMach] = W / x[kSound];
  q[oCl] = cl; q[oCd] = cd; q[oCm] = cm; q[oCn] = side * cn; q[oCt] = side * ct; q[oF] = F;
  q[oTwist] = o.inverse ? (o.turbine ? T(angle - alpha - x[kPitch]) : T(alpha + angle - x[kPitch])) : x[kTwist];
  return R;
}

// kUndisturbed: no momentum solution because nothing drives flow through the disk, such as a cylinder in hover
enum Status { kSolved = 0, kEnd = 1, kNoFlow = 2, kFailed = 3, kUndisturbed = 4 };

// Inflow angle at which the residual vanishes.
inline Status solve_phi(const double* x, const AirfoilData& af, const Options& o, double& phi) {
  const double Vx = x[kVx], Vy = x[kVy], V = std::hypot(Vx, Vy), tol = 1e-9 * x[kRtip];
  phi = 0;
  if ((o.tip_loss && std::abs(x[kRtip] - x[kR]) < tol) || (o.hub_loss && std::abs(x[kR] - x[kRhub]) < tol)) return kEnd;
  if (!(V > 0)) return kNoFlow;
  if (!o.induction) { phi = std::atan2(Vx, Vy); return kSolved; }

  auto f = [&](double p) { return section<double>(p, x, af, o, nullptr); };
  const double eps = 1e-6, h = kPi / 2;
  // each quadrant is scanned away from the plane of rotation, or towards it when there is
  // hardly any rotation, so that the root next to the undisturbed inflow is found first
  const double from[4] = {eps, -eps, kPi - eps, -kPi + eps};
  int order[4] = {0, 1, 2, 3};
  const bool hover = std::abs(Vx) < 1e-9 * V, still = std::abs(Vy) < 1e-9 * V;
  const double th = o.inverse ? 1.0 : x[kTwist] + x[kPitch];
  const bool up = hover ? th > 0 : Vx > 0, ahead = still ? std::abs(th) < h : Vy > 0;
  const int q1 = (ahead ? 0 : 2) + (up ? 0 : 1);
  order[0] = q1; order[1] = q1 ^ 1; order[2] = q1 ^ 2; order[3] = q1 ^ 3;
  // with more wind than rotation the solution is near 90 deg and may be just beyond it
  const bool windy = std::abs(Vx) > std::abs(Vy);
  if (windy) { order[1] = q1 ^ 2; order[2] = q1 ^ 1; }
  for (int k = 0; k < 4; ++k) {
    double a = from[order[k]], b = a > 0 ? h : -h;
    if (still || (windy && k == 1)) std::swap(a, b);
    double pa = a, fa = f(a);
    for (int i = 1; i < o.npts; ++i) {
      const double pb = a + (b - a) * i / (o.npts - 1), fb = f(pb);
      if (fa * fb <= 0) {  // Brent's method
        double x0 = pa, x1 = pb, y0 = fa, y1 = fb, xc = x0, yc = y0, d = x1 - x0, e = d;
        for (int it = 0; it < 100; ++it) {
          if ((y1 > 0) == (yc > 0)) { xc = x0; yc = y0; d = e = x1 - x0; }
          if (std::abs(yc) < std::abs(y1)) { x0 = x1; x1 = xc; xc = x0; y0 = y1; y1 = yc; yc = y0; }
          const double t = 1e-15 + 2e-16 * std::abs(x1), m = 0.5 * (xc - x1);
          if (std::abs(m) <= t || y1 == 0) break;
          if (std::abs(e) >= t && std::abs(y0) > std::abs(y1)) {
            double p, q, s = y1 / y0;
            if (x0 == xc) { p = 2 * m * s; q = 1 - s; }
            else { const double u = y0 / yc, w = y1 / yc; p = s * (2 * m * u * (u - w) - (x1 - x0) * (w - 1)); q = (u - 1) * (w - 1) * (s - 1); }
            if (p > 0) q = -q; else p = -p;
            if (2 * p < std::min(3 * m * q - std::abs(t * q), std::abs(e * q))) { e = d; d = p / q; } else { d = m; e = m; }
          } else { d = m; e = m; }
          x0 = x1; y0 = y1;
          x1 += std::abs(d) > t ? d : (m > 0 ? t : -t);
          y1 = f(x1);
        }
        phi = x1;
        return kSolved;
      }
      pa = pb; fa = fb;
    }
  }
  // the residual jumps through zero in the plane of rotation: drag without thrust
  if (f(eps) * f(-eps) <= 0 || f(kPi - eps) * f(-kPi + eps) <= 0) { phi = std::atan2(Vx, Vy); return kUndisturbed; }
  return kFailed;
}

// The solution for complex inputs, from the one for their real parts: Newton's method in complex numbers.
inline Complex solve_phi(double phi, const Complex* x, const AirfoilData& af, const Options& o) {
  constexpr double h = 1e-40;
  Complex p(phi), real[kInputs];
  for (int i = 0; i < kInputs; ++i) real[i] = Complex(value(x[i]));
  // the difference leaves out imaginary parts of the airfoil tables
  const double slope = (section<Complex>(Complex(phi, h), real, af, o, nullptr).z.imag() -
                        section<Complex>(Complex(phi), real, af, o, nullptr).z.imag()) / h;
  for (int it = 0; it < 4; ++it) p -= section<Complex>(p, x, af, o, nullptr) / slope;
  return p;
}

// ---- wind and motion at the sections ---------------------------------------
// Results: normal and tangential velocity, and kAlong and kSkew2.
// r and precurve hold the station and its neighbours; there: bit 1 inner, bit 2 outer exists.
template <class T>
void inflow(const T r[3], const T pc[3], int there, const T& ps, const T& precone, const T& tilt, const T& yaw,
            const T& hub, const T& shear, const T& az, const T& U, const T& Omega, T q[4]) {
  using std::atan2; using std::cos; using std::log; using std::pow; using std::sin; using std::exp;
  const T sk = sin(precone), ck = cos(precone);
  T X[3], Z[3];
  for (int i = 0; i < 3; ++i) { X[i] = pc[i] * ck - r[i] * sk; Z[i] = r[i] * ck + pc[i] * sk; }
  T cone = precone;
  const bool in = there & 1, out = there & 2;
  if (in && out) cone = 0.5 * (atan2(T(X[0] - X[1]), T(Z[1] - Z[0])) + atan2(T(X[1] - X[2]), T(Z[2] - Z[1])));
  else if (in) cone = atan2(T(X[0] - X[1]), T(Z[1] - Z[0]));
  else if (out) cone = atan2(T(X[1] - X[2]), T(Z[2] - Z[1]));
  const T sc = sin(cone), cc = cos(cone), sy = sin(yaw), cy = cos(yaw), st = sin(tilt), ct = cos(tilt), sa = sin(az), ca = cos(az);
  const T height = (ps * sa + Z[1] * ca) * ct - X[1] * st;
  const T V = U * exp(shear * log(1.0 + height / hub));
  q[0] = V * ((cy * st * ca + sy * sa) * sc + cy * ct * cc) - Omega * ps * sc;
  q[1] = V * (cy * st * sa - sy * ca) + Omega * Z[1];
  // direction of the wind: component along the radius, and the square of that in the plane of rotation
  q[2] = cy * st * ca + sy * sa;
  q[3] = st * st * cy * cy + sy * sy;
}

// ---- integration along the blade -------------------------------------------
// Loads fall to zero at hub and tip.  Results: thrust, side force, vertical force (blade at
// azimuth 0), torque and root flap moment of one blade.
template <class T>
void integrate(int n, const T* Np, const T* Tp, const T* r, const T* pc, const T* ps, const T& precone, const T& Rhub,
               const T& Rtip, const T& pcT, const T& psT, T out[5]) {
  using std::atan2; using std::cos; using std::sin; using std::sqrt;
  const T sk = sin(precone), ck = cos(precone);
  const int m = n + 2;
  std::vector<T> X(m), Y(m), Z(m), N(m), P(m), ang(m - 1), ds(m - 1);
  for (int i = 0; i < m; ++i) {
    const T ri = i == 0 ? Rhub : i == n + 1 ? Rtip : r[i - 1];
    const T c = i == 0 ? T(0.0) : i == n + 1 ? pcT : pc[i - 1];
    Y[i] = i == 0 ? T(0.0) : i == n + 1 ? psT : ps[i - 1];
    X[i] = c * ck - ri * sk; Z[i] = ri * ck + c * sk;
    if (i > 0 && i <= n) { N[i] = Np[i - 1]; P[i] = Tp[i - 1]; }
  }
  for (int i = 0; i + 1 < m; ++i) {
    const T dx = X[i + 1] - X[i], dy = Y[i + 1] - Y[i], dz = Z[i + 1] - Z[i], d2 = dx * dx + dy * dy + dz * dz;
    const bool some = value(d2) > 1e-20 * value(Rtip) * value(Rtip);
    ds[i] = some ? T(sqrt(d2)) : T(0.0);
    ang[i] = some ? T(atan2(T(-dx), dz)) : precone;
  }
  std::vector<T> w[5]; for (auto& v : w) v.resize(m);
  for (int i = 1; i <= n; ++i) {
    const T cone = 0.5 * (ang[i - 1] + ang[i]);
    w[0][i] = N[i] * cos(cone); w[1][i] = P[i]; w[2][i] = N[i] * sin(cone); w[3][i] = P[i] * Z[i]; w[4][i] = N[i] * Z[i];
  }
  for (int k = 0; k < 5; ++k) {
    out[k] = T(0.0);
    for (int i = 0; i + 1 < m; ++i) out[k] += 0.5 * (w[k][i] + w[k][i + 1]) * ds[i];
  }
}

}  // namespace ccb
