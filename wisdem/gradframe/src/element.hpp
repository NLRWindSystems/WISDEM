// Element and nodal kernels, templated on the scalar type.
//
// The same code runs with `double` for analysis and with `Dual<N>` for exact
// partial derivatives, so there is a single definition of the physics.
//
// Beam element: 2 nodes, prismatic between nodes, arbitrary symmetric 6x6
// section law.  Stiffness and shape functions come from exact integration of
// the section compliance (force method), so there is no shear locking and the
// nodal solution of a linear prismatic beam is exact for any section coupling.
//
// Section ordering: [extension, shear-y, shear-z, twist, bend-y, bend-z], with
// x along the element.  Theory: Przemieniecki (1985); Hodges (2006), linearised.
#pragma once
#include "dual.hpp"
#include <Eigen/Core>
#include <vector>

namespace gf {

template <class T, int R, int C = 1> using Mat = Eigen::Matrix<T, R, C>;

enum class SectionKind { Isotropic, General };
constexpr int kIsoParams = 9;       // A Asy Asz J Iy Iz E G rho
constexpr int kGeneralParams = 42;  // K upper triangle (21), M upper triangle (21)
constexpr int kDistParams = 8;      // xi1 xi2 w1(3) w2(3)
constexpr int kPointParams = 7;     // xi F(3) M(3)
constexpr int kMassParams = 10;     // m, cg offset(3), inertia about cg xx yy zz xy xz yz
constexpr int kOffsetParams = 8;    // rigid end offsets(3+3, global), end radii(2)
constexpr int kElemMassParams = 11; // xi, then as kMassParams in element axes
constexpr int kArmParams = 6;       // offset(3), force(3)
constexpr int kNodeMatParams = 75;  // offset(3), K(36), M(36), row major

struct ElemFlags {
  SectionKind section = SectionKind::Isotropic;
  bool shear = true;           // include shear flexibility
  bool lumped = false;         // lumped instead of consistent mass
  bool geometric = false;      // include axial-force stiffness in equilibrium
  bool load_stiffness = true;  // spin softening and offset-load terms
  bool wagner = true;          // axial-force contribution to torsion
  bool has_ks = false, has_ma = false, rotating = false;
  bool linear_ks = false;      // foundation varies linearly from ks at the start to a second set at the end
  Eigen::Vector3d ref{0, 0, 1};
  std::vector<char> dist_global, point_global;
  bool offsets = false;        // rigid links between the nodes and the beam ends
  int n_mass = 0;              // rigid masses carried inside the element
  const std::vector<double>* stations = nullptr;
};

template <class T> struct ElemOut {
  Mat<T, 12, 1> Q;       // end forces on the element, local axes
  Mat<T, 12, 1> r;       // the same in global axes
  Mat<T, 12, 12> K0;     // elastic + foundation + load stiffness, global
  Mat<T, 12, 12> Kg;     // axial-force stiffness, global
  Mat<T, 12, 12> Kel;    // elastic only, global
  Mat<T, 12, 12> M;      // mass, global
  T mass;                // structural mass
  Mat<T, 3, 1> moment;   // structural first moment of mass about the origin
  std::vector<Mat<T, 6, 1>> sF, sD;  // section forces and displacements, local
};

template <class T> Mat<T, 3, 3> skew(const Mat<T, 3, 1>& a) {
  Mat<T, 3, 3> m;
  m << T(0.0), -a(2), a(1), a(2), T(0.0), -a(0), -a(1), a(0), T(0.0);
  return m;
}
template <class T> Mat<T, 3, 1> cross(const Mat<T, 3, 1>& a, const Mat<T, 3, 1>& b) {
  Mat<T, 3, 1> c;
  c << a(1) * b(2) - a(2) * b(1), a(2) * b(0) - a(0) * b(2), a(0) * b(1) - a(1) * b(0);
  return c;
}

// Inverse of a symmetric positive definite matrix by Gauss-Jordan.
template <class T, int N> Mat<T, N, N> spd_inverse(Mat<T, N, N> a) {
  Mat<T, N, N> b = Mat<T, N, N>::Identity();
  for (int k = 0; k < N; ++k) {
    const T p = T(1.0) / a(k, k);
    for (int j = 0; j < N; ++j) { a(k, j) *= p; b(k, j) *= p; }
    for (int i = 0; i < N; ++i) {
      if (i == k) continue;
      const T f = a(i, k);
      for (int j = 0; j < N; ++j) { a(i, j) -= f * a(k, j); b(i, j) -= f * b(k, j); }
    }
  }
  return T(0.5) * (b + b.transpose());
}

// P = -[w]x[w]x : centrifugal acceleration at r is P r.
template <class T> Mat<T, 3, 3> spin_tensor(const Mat<T, 3, 1>& w) {
  const Mat<T, 3, 3> s = skew(w);
  return -(s * s);
}

// ---- Rigid-body mass in an acceleration field -----------------------------
// (m, s, J): mass, first moment and second-moment tensor about the reference
// point.  `a` is the field at the reference point; it varies as P*(offset).
template <class T> struct RigidMass { T m; Mat<T, 3, 1> s; Mat<T, 3, 3> J; };

template <class T> RigidMass<T> rigid_mass(const Mat<T, 6, 6>& M) {
  RigidMass<T> r;
  r.m = (M(0, 0) + M(1, 1) + M(2, 2)) / 3.0;
  r.s << M(1, 5), M(2, 3), M(0, 4);
  const Mat<T, 3, 3> I = M.template block<3, 3>(3, 3);
  r.J = -I;
  const T h = 0.5 * (I(0, 0) + I(1, 1) + I(2, 2));
  for (int i = 0; i < 3; ++i) r.J(i, i) += h;
  return r;
}

// 6x6 matrix of a rigid body: m, centre offset(3), inertia about the centre xx yy zz xy xz yz.
template <class T> Mat<T, 6, 6> rigid_mass_matrix(const T* p) {
  Mat<T, 3, 3> I;
  I << p[4], p[7], p[8], p[7], p[5], p[9], p[8], p[9], p[6];
  const Mat<T, 3, 3> C = skew(Mat<T, 3, 1>(p[1], p[2], p[3]));
  Mat<T, 6, 6> M = Mat<T, 6, 6>::Zero();
  for (int i = 0; i < 3; ++i) M(i, i) = p[0];
  M.template block<3, 3>(0, 3) = -p[0] * C;
  M.template block<3, 3>(3, 0) = p[0] * C;
  M.template block<3, 3>(3, 3) = I - p[0] * (C * C);
  return M;
}

template <class T>
Mat<T, 6, 1> field_force(const RigidMass<T>& b, const Mat<T, 3, 1>& a, const Mat<T, 3, 3>& P) {
  Mat<T, 6, 1> f;
  const Mat<T, 3, 3> A = b.J * P;
  Mat<T, 3, 1> mo = cross<T>(b.s, a);
  mo(0) += A(1, 2) - A(2, 1);
  mo(1) += A(2, 0) - A(0, 2);
  mo(2) += A(0, 1) - A(1, 0);
  f.template head<3>() = b.m * a + P * b.s;
  f.template tail<3>() = mo;
  return f;
}

// Hessian of the field potential, including the second-order motion of offset
// mass under rotation (gives spin softening, propeller moment and pendulum terms).
template <class T>
Mat<T, 6, 6> field_stiffness(const RigidMass<T>& b, const Mat<T, 3, 1>& a, const Mat<T, 3, 3>& P,
                             bool rotating) {
  Mat<T, 6, 6> K = Mat<T, 6, 6>::Zero();
  Mat<T, 3, 3> A = a * b.s.transpose();
  if (rotating) {
    K.template block<3, 3>(0, 0) = -b.m * P;
    const Mat<T, 3, 3> C = P * skew(b.s);
    K.template block<3, 3>(0, 3) = C;
    K.template block<3, 3>(3, 0) = C.transpose();
    Mat<T, 3, 3> G[3];
    for (int m = 0; m < 3; ++m) {
      Mat<T, 3, 1> e = Mat<T, 3, 1>::Zero(); e(m) = T(1.0);
      G[m] = skew(e);
    }
    Mat<T, 3, 3> tt = Mat<T, 3, 3>::Zero();
    for (int m = 0; m < 3; ++m) for (int n = 0; n < 3; ++n) tt += b.J(m, n) * (G[m] * P * G[n]);
    K.template block<3, 3>(3, 3) += tt;
    A += P * b.J;
  }
  const T tr = A(0, 0) + A(1, 1) + A(2, 2);
  Mat<T, 3, 3> S = -0.5 * (A + A.transpose());
  for (int i = 0; i < 3; ++i) S(i, i) += tr;
  K.template block<3, 3>(3, 3) += S;
  return K;
}

// ---- Beam shape functions --------------------------------------------------
template <class T> struct Beam {
  T L;
  Mat<T, 6, 6> S, ES, SEt, ESEt;
  Mat<T, 6, 6> Kr;     // end-2 force from relative end displacement
  Mat<T, 6, 12> KB;    // end-2 force from end displacements
  Mat<T, 12, 12> Ke;

  static void add_Tr(Mat<T, 6, 6>& m, const T& a) { m(1, 5) += a; m(2, 4) -= a; }

  // integral_0^x Tr(x-s) S Tr(len-s)^T ds
  Mat<T, 6, 6> flex(const T& x, const T& len) const {
    const T x2 = 0.5 * x * x;
    return x * S + x2 * ES + (len * x - x2) * SEt + (len * x2 - x * x2 / 3.0) * ESEt;
  }
  Mat<T, 6, 6> dflex(const T& x, const T& len) const {
    return S + x * ES + (len - x) * SEt + (len * x - 0.5 * x * x) * ESEt;
  }
  void init(const T& length, const Mat<T, 6, 6>& compliance) {
    L = length; S = compliance;
    ES.setZero(); ES.row(1) = S.row(5); ES.row(2) = -S.row(4);
    SEt = ES.transpose();
    ESEt.setZero(); ESEt.row(1) = SEt.row(5); ESEt.row(2) = -SEt.row(4);
    Kr = spd_inverse<T, 6>(flex(L, L));
    Mat<T, 6, 12> B = Mat<T, 6, 12>::Zero();
    for (int i = 0; i < 6; ++i) { B(i, i) = T(-1.0); B(i, i + 6) = T(1.0); }
    B(1, 5) = -L; B(2, 4) = L;
    KB = Kr * B;
    Ke = B.transpose() * KB;
  }
  Mat<T, 6, 12> N(const T& x) const {
    Mat<T, 6, 12> n = flex(x, L) * KB;
    for (int i = 0; i < 6; ++i) n(i, i) += 1.0;
    n(1, 5) += x; n(2, 4) -= x;
    return n;
  }
  Mat<T, 6, 12> dN(const T& x) const {
    Mat<T, 6, 12> n = dflex(x, L) * KB;
    n(1, 5) += 1.0; n(2, 4) -= 1.0;
    return n;
  }
};

constexpr double kG3x[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
constexpr double kG3w[3] = {5.0 / 18, 8.0 / 18, 5.0 / 18};
constexpr double kG4x[4] = {0.06943184420297371, 0.3300094782075719, 0.6699905217924281, 0.9305681557970263};
constexpr double kG4w[4] = {0.17392742256872693, 0.32607257743127307, 0.32607257743127307, 0.17392742256872693};

template <class T> void unpack_sym(const T* p, Mat<T, 6, 6>& m) {
  for (int i = 0, k = 0; i < 6; ++i) for (int j = i; j < 6; ++j, ++k) m(i, j) = m(j, i) = p[k];
}

// Coefficients of the rotation matrix R = I + a [t] + b [t]^2 and of the spatial angular
// velocity w = (I + b [t] + c [t]^2) dt/dt, with first and second derivatives in s = |t|^2.
// The series is smooth at zero, unlike the trigonometric forms.
template <class T> struct RotationSeries { T a, b, c, a1, b1, a2, b2; };
template <class T> RotationSeries<T> rotation_series(const T& s) {
  RotationSeries<T> r{T(0.0), T(0.0), T(0.0), T(0.0), T(0.0), T(0.0), T(0.0)};
  double f = 1;  // (-1)^k / (2k + 1)!
  T p0(1.0), p1(0.0), p2(0.0);  // s^k and its derivatives
  for (int k = 0; k < 14; ++k) {
    const double fb = f / (2 * k + 2), fc = fb / (2 * k + 3);
    r.a += f * p0; r.b += fb * p0; r.c += fc * p0;
    r.a1 += f * p1; r.b1 += fb * p1; r.a2 += f * p2; r.b2 += fb * p2;
    p2 = p2 * s + 2.0 * p1; p1 = p1 * s + p0; p0 = p0 * s;
    f = -fc;
  }
  return r;
}

// Gradient and Hessian in the rotation vector t of  V = -F . R(t) c .
template <class T>
void offset_potential(const Mat<T, 3, 1>& c, const Mat<T, 3, 1>& F, const Mat<T, 3, 1>& t,
                      Mat<T, 3, 1>& g, Mat<T, 3, 3>& H) {
  using M3 = Mat<T, 3, 3>;
  auto dot = [](const Mat<T, 3, 1>& x, const Mat<T, 3, 1>& y) -> T { return x(0) * y(0) + x(1) * y(1) + x(2) * y(2); };
  const T s = dot(t, t), Fc = dot(F, c), Ft = dot(F, t), ct = dot(c, t);
  const RotationSeries<T> r = rotation_series(s);
  const Mat<T, 3, 1> g1 = cross<T>(c, F), g2 = F * ct + c * Ft - t * (2.0 * Fc);
  const T f1 = dot(t, g1), f2 = Ft * ct - s * Fc;
  const T q1 = r.a1 * f1 + r.b1 * f2, q2 = r.a2 * f1 + r.b2 * f2;
  g = -(g1 * r.a + g2 * r.b + t * (2.0 * q1));
  const M3 X = t * (g1 * (2.0 * r.a1) + g2 * (2.0 * r.b1)).transpose(), Y = F * c.transpose();
  H = -(X + X.transpose() + (Y + Y.transpose()) * r.b + (t * t.transpose()) * (4.0 * q2));
  for (int i = 0; i < 3; ++i) H(i, i) -= 2.0 * q1 - 2.0 * Fc * r.b;
}

// Value, gradient and Hessian in six variables.
template <class T> struct Jet {
  T v, g[6], h[21];
  static int at(int i, int j) { return i * (11 - i) / 2 + j; }  // i <= j
  Jet() : v(0.0) { for (T& x : g) x = T(0.0); for (T& x : h) x = T(0.0); }
  friend Jet operator+(Jet a, const Jet& b) {
    a.v += b.v; for (int i = 0; i < 6; ++i) a.g[i] += b.g[i]; for (int i = 0; i < 21; ++i) a.h[i] += b.h[i];
    return a;
  }
  friend Jet operator-(Jet a, const Jet& b) {
    a.v -= b.v; for (int i = 0; i < 6; ++i) a.g[i] -= b.g[i]; for (int i = 0; i < 21; ++i) a.h[i] -= b.h[i];
    return a;
  }
  friend Jet operator*(const Jet& a, const Jet& b) {
    Jet r; r.v = a.v * b.v;
    for (int i = 0; i < 6; ++i) r.g[i] = a.g[i] * b.v + a.v * b.g[i];
    for (int i = 0, k = 0; i < 6; ++i) for (int j = i; j < 6; ++j, ++k)
      r.h[k] = a.h[k] * b.v + a.v * b.h[k] + a.g[i] * b.g[j] + a.g[j] * b.g[i];
    return r;
  }
  // f(this) from f, f' and f''
  Jet chain(const T& f, const T& f1, const T& f2) const {
    Jet r; r.v = f;
    for (int i = 0; i < 6; ++i) r.g[i] = f1 * g[i];
    for (int i = 0, k = 0; i < 6; ++i) for (int j = i; j < 6; ++j, ++k) r.h[k] = f1 * h[k] + f2 * g[i] * g[j];
    return r;
  }
};

// Unit quaternion (scalar last) of a rotation vector.
template <class T> void quaternion(const Jet<T> t[3], Jet<T> q[4]) {
  const Jet<T> s = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
  T c[3] = {T(0.0), T(0.0), T(0.0)}, f[3] = {T(0.0), T(0.0), T(0.0)}, p0(1.0), p1(0.0), p2(0.0);
  double a = 1;  // (-1/4)^k / (2k)!
  for (int k = 0; k < 14; ++k) {
    const double b = 0.5 * a / (2 * k + 1);
    c[0] += a * p0; c[1] += a * p1; c[2] += a * p2;
    f[0] += b * p0; f[1] += b * p1; f[2] += b * p2;
    p2 = p2 * s.v + 2.0 * p1; p1 = p1 * s.v + p0; p0 = p0 * s.v;
    a *= -0.25 / ((2 * k + 1) * (2 * k + 2));
  }
  const Jet<T> v = s.chain(f[0], f[1], f[2]);
  for (int i = 0; i < 3; ++i) q[i] = t[i] * v;
  q[3] = s.chain(c[0], c[1], c[2]);
}

// Rotation vector of the turn from quaternion a to quaternion b, seen in the axes of a.
template <class T> void relative_rotation(const Jet<T> a[4], const Jet<T> b[4], Jet<T> t[3]) {
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    t[i] = a[3] * b[i] - b[3] * a[i] - a[j] * b[k] + a[k] * b[j];
  }
  const Jet<T> s = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
  T f[3] = {T(0.0), T(0.0), T(0.0)}, p0(1.0), p1(0.0), p2(0.0);
  double c = 2;  // series of 2 asin(x) / x in x^2
  for (int k = 0; k < 24; ++k) {
    const double b = c / (2 * k + 1);
    f[0] += b * p0; f[1] += b * p1; f[2] += b * p2;
    p2 = p2 * s.v + 2.0 * p1; p1 = p1 * s.v + p0; p0 = p0 * s.v;
    c *= (2 * k + 1.0) / (2 * k + 2.0);
  }
  const Jet<T> v = s.chain(f[0], f[1], f[2]);
  for (int i = 0; i < 3; ++i) t[i] = t[i] * v;
}

// Axes that turn with the element, by the mean A of the rotation vectors of its ends.  The
// end displacements seen in these axes stay small however far the element turns.
template <class T> struct Corotation {
  using V3 = Mat<T, 3, 1>;
  using M3 = Mat<T, 3, 3>;
  M3 E, A, W, W1, W2;   // undeformed axes (rows), mean rotation, spins from rotation-vector rates
  M3 A1;                // A - 1, without loss of digits
  V3 tm, chord;
  Mat<T, 12, 1> d;      // end displacements in the turned element axes
  Mat<T, 12, 12> J;     // derivative of d in the global end displacements
  Jet<T> th[2][3];

  static void spin(const V3& t, M3* R1, M3& W) {
    const RotationSeries<T> r = rotation_series(T(t(0) * t(0) + t(1) * t(1) + t(2) * t(2)));
    const M3 S = skew(t), S2 = S * S;
    if (R1) *R1 = S * r.a + S2 * r.b;
    W = M3::Identity() + S * r.b + S2 * r.c;
  }
  void init(const M3& axes, const V3& dx, const T* u) {
    E = axes;
    const V3 t1(u[3], u[4], u[5]), t2(u[9], u[10], u[11]);
    tm = 0.5 * (t1 + t2);
    const V3 du(u[6] - u[0], u[7] - u[1], u[8] - u[2]);
    chord = dx + du;
    spin(tm, &A1, W); A = M3::Identity() + A1; spin(t1, nullptr, W1); spin(t2, nullptr, W2);
    Jet<T> t[3][3], q[3][4];
    for (int i = 0; i < 3; ++i) {
      t[0][i].v = tm(i); t[0][i].g[i] = t[0][i].g[3 + i] = T(0.5);
      t[1][i].v = t1(i); t[1][i].g[i] = T(1.0);
      t[2][i].v = t2(i); t[2][i].g[3 + i] = T(1.0);
    }
    for (int k = 0; k < 3; ++k) quaternion(t[k], q[k]);
    J.setZero();
    const V3 c = A.transpose() * chord, p = 0.5 * (E * V3(A.transpose() * du + A1.transpose() * dx));
    const M3 Jc = 0.5 * (E * A.transpose()), Jt = 0.25 * (E * M3(skew(c) * W.transpose()));
    for (int k = 0; k < 2; ++k) {
      relative_rotation(q[0], q[1 + k], th[k]);
      V3 v; Mat<T, 3, 6> D;
      for (int i = 0; i < 3; ++i) { v(i) = th[k][i].v; for (int j = 0; j < 6; ++j) D(i, j) = th[k][i].g[j]; }
      const Mat<T, 3, 6> ED = E * D;
      const T sign(k ? 1.0 : -1.0);
      d.template segment<3>(6 * k) = p * sign;
      d.template segment<3>(6 * k + 3) = E * v;
      for (int h = 0; h < 2; ++h) {
        J.template block<3, 3>(6 * k, 6 * h) = Jc * (h ? sign : T(-sign));
        J.template block<3, 3>(6 * k, 6 * h + 3) = Jt * sign;
        J.template block<3, 3>(6 * k + 3, 6 * h + 3) = ED.template block<3, 3>(0, 3 * h);
      }
    }
  }
  // Second derivative of d weighted with the forces Q.
  Mat<T, 12, 12> curvature(const Mat<T, 12, 1>& Q) const {
    Mat<T, 12, 12> H = Mat<T, 12, 12>::Zero();
    const V3 F = 0.5 * (E.transpose() * V3(Q.template segment<3>(6) - Q.template segment<3>(0)));
    V3 g; M3 G;
    offset_potential<T>(F, chord, tm, g, G);
    const M3 X = -0.5 * (A * M3(skew(F) * W.transpose()));
    const V3 m[2] = {V3(E.transpose() * V3(Q.template segment<3>(3))), V3(E.transpose() * V3(Q.template segment<3>(9)))};
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
      const T sign(a ? 1.0 : -1.0);
      H.template block<3, 3>(6 * a, 6 * b + 3) += X * sign;
      H.template block<3, 3>(6 * b + 3, 6 * a) += X.transpose() * sign;
      for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        T h = -0.25 * G(i, j);
        const int r = 3 * a + i, c = 3 * b + j, at = r <= c ? Jet<T>::at(r, c) : Jet<T>::at(c, r);
        for (int k = 0; k < 2; ++k) for (int l = 0; l < 3; ++l) h += m[k](l) * th[k][l].h[at];
        H(6 * a + 3 + i, 6 * b + 3 + j) += h;
      }
    }
    return H;
  }
  // Force and moment from their components for the rotation vector to the turned element axes.
  M3 turn() const { return E * A.transpose(); }
  V3 moment(int end, const V3& m) const {
    M3 w = (end ? W2 : W1).transpose();  // solve w x = m
    const V3 a = w.col(0), b = w.col(1), c = w.col(2), bc = cross<T>(b, c);
    const T det = a(0) * bc(0) + a(1) * bc(1) + a(2) * bc(2);
    const V3 ca = cross<T>(c, a), ab = cross<T>(a, b);
    auto dot = [&](const V3& x) -> T { return (x(0) * m(0) + x(1) * m(1) + x(2) * m(2)) / det; };
    return V3(dot(bc), dot(ca), dot(ab));
  }
};

// Local parameter layout: x1 x2 roll sec ks(6) ks_end(6) ma(3) g om org e0(6) dist.. point.. mass.. u(12)
inline int section_size(SectionKind k) { return k == SectionKind::Isotropic ? kIsoParams : kGeneralParams; }
inline int elem_param_count(const ElemFlags& f) {
  return 7 + section_size(f.section) + 15 + 9 + 6 + kDistParams * int(f.dist_global.size()) +
         kPointParams * int(f.point_global.size()) + kElemMassParams * f.n_mass + 12;
}

// Work of the loads inside an element, whose position turns with the element:
//   u(x) = mean + (A - 1) e1 h + A u'(x),   rotation(x) = tm + t'(x) + tm x t'(x) / 2
// where the primed quantities belong to the end displacements d in the turned axes.
template <class T> struct InnerLoads {
  using V3 = Mat<T, 3, 1>;
  using M3 = Mat<T, 3, 3>;
  Mat<T, 12, 3> C[3], D[3];  // shape functions (columns) times each force or moment component
  V3 F, M, S;                // resultants, and first moment of the forces along the element
  Mat<T, 12, 1> gd;          // gradient of the work in d
  V3 gt;                     // and in the mean rotation tm
  M3 H;                      // second derivatives: in tm, and in d and tm
  Mat<T, 12, 3> Y;

  InnerLoads() { for (int i = 0; i < 3; ++i) { C[i].setZero(); D[i].setZero(); } F.setZero(); M.setZero(); S.setZero(); }
  void add(const Mat<T, 6, 12>& N, const Mat<T, 6, 1>& f, const T& h) {
    for (int j = 0; j < 3; ++j) {
      C[j] += N.template topRows<3>().transpose() * f(j);
      D[j] += N.template bottomRows<3>().transpose() * f(3 + j);
      F(j) += f(j); M(j) += f(3 + j); S(j) += h * f(j);
    }
  }
  void work(const Corotation<T>& co, const Mat<T, 12, 1>& d) {
    const M3 B = co.E * co.A * co.E.transpose();
    const V3 t = co.E * co.tm;
    gd.setZero(); Y.setZero();
    offset_potential<T>(V3(co.E.row(0).transpose()), V3(co.E.transpose() * S), co.tm, gt, H);
    gt = -gt; H = -H;
    for (int j = 0; j < 3; ++j) {
      const V3 Fj = co.E.row(j).transpose();
      V3 g; M3 h;
      offset_potential<T>(V3(co.E.transpose() * V3(C[j].transpose() * d)), Fj, co.tm, g, h);
      gt -= g; H -= h;
      gd += D[j].col(j);
      for (int i = 0; i < 3; ++i) {
        gd += C[j].col(i) * B(j, i);
        const V3 turned = co.A * V3(co.E.row(i).transpose());
        Y += C[j].col(i) * V3(co.W.transpose() * cross<T>(turned, Fj)).transpose();
      }
      const int k = (j + 1) % 3, l = (j + 2) % 3;  // (t x t')_j = t_k t'_l - t_l t'_k
      const V3 q = D[j].transpose() * d;
      gd += 0.5 * (D[j].col(l) * t(k) - D[j].col(k) * t(l));
      gt += 0.5 * (co.E.row(k).transpose() * q(l) - co.E.row(l).transpose() * q(k));
      Y += 0.5 * (D[j].col(l) * co.E.row(k) - D[j].col(k) * co.E.row(l));
    }
  }
};

template <class T> void beam_element(const T* p, const ElemFlags& f, ElemOut<T>& o) {
  using V3 = Mat<T, 3, 1>;
  using M3 = Mat<T, 3, 3>;
  using V6 = Mat<T, 6, 1>;
  using M6 = Mat<T, 6, 6>;
  using V12 = Mat<T, 12, 1>;
  using M12 = Mat<T, 12, 12>;

  const V3 x1(p[0], p[1], p[2]), x2(p[3], p[4], p[5]);
  const T roll = p[6];
  const T* sec = p + 7;
  const T* q = sec + section_size(f.section);
  const T* ks = q; const T* ma = q + 12;
  const V3 g(q[15], q[16], q[17]), om(q[18], q[19], q[20]), org(q[21], q[22], q[23]);
  V6 e0; for (int i = 0; i < 6; ++i) e0(i) = q[24 + i];
  const T* dl = q + 30;
  const int nd = int(f.dist_global.size()), np = int(f.point_global.size());
  const T* pl = dl + kDistParams * nd;
  const T* em = pl + kPointParams * np;
  const T* up = em + kElemMassParams * f.n_mass;

  // geometry
  V3 ex = x2 - x1;
  const T L = sqrt(ex(0) * ex(0) + ex(1) * ex(1) + ex(2) * ex(2));
  ex /= L;
  V3 y0 = cross<T>(V3(T(f.ref(0)), T(f.ref(1)), T(f.ref(2))), ex);
  y0 /= sqrt(y0(0) * y0(0) + y0(1) * y0(1) + y0(2) * y0(2));
  const V3 z0 = cross<T>(ex, y0);
  const T c = cos(roll), s = sin(roll);
  M3 R;
  R.row(0) = ex.transpose();
  R.row(1) = (y0 * c + z0 * s).transpose();
  R.row(2) = (z0 * c - y0 * s).transpose();

  // section
  M6 S = M6::Zero(), Ms = M6::Zero();
  T r2;  // squared radius for the axial-torsion geometric term
  if (f.section == SectionKind::Isotropic) {
    const T &A = sec[0], &Asy = sec[1], &Asz = sec[2], &J = sec[3], &Iy = sec[4], &Iz = sec[5];
    const T &E = sec[6], &G = sec[7], &rho = sec[8];
    S(0, 0) = 1.0 / (E * A);
    if (f.shear) { S(1, 1) = 1.0 / (G * Asy); S(2, 2) = 1.0 / (G * Asz); }
    S(3, 3) = 1.0 / (G * J); S(4, 4) = 1.0 / (E * Iy); S(5, 5) = 1.0 / (E * Iz);
    Ms(0, 0) = Ms(1, 1) = Ms(2, 2) = rho * A;
    Ms(3, 3) = rho * (Iy + Iz); Ms(4, 4) = rho * Iy; Ms(5, 5) = rho * Iz;
    r2 = (Iy + Iz) / A;
  } else {
    M6 Ks; unpack_sym(sec, Ks); unpack_sym(sec + 21, Ms);
    if (f.shear) {
      S = spd_inverse<T, 6>(Ks);
    } else {
      const int id[4] = {0, 3, 4, 5};
      Mat<T, 4, 4> k4; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) k4(i, j) = Ks(id[i], id[j]);
      const Mat<T, 4, 4> s4 = spd_inverse<T, 4>(k4);
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) S(id[i], id[j]) = s4(i, j);
    }
    r2 = (Ks(4, 4) + Ks(5, 5)) / Ks(0, 0);
  }
  Beam<T> bm; bm.init(L, S);

  V12 d;  // local end displacements
  for (int b = 0; b < 4; ++b) d.template segment<3>(3 * b) = R * V3(up[3 * b], up[3 * b + 1], up[3 * b + 2]);

  // body forces, foundation and load stiffness, mass
  const RigidMass<T> rm = rigid_mass(Ms);
  const M3 P = f.rotating ? spin_tensor(om) : M3(M3::Zero());
  const M3 Pl = R * P * R.transpose();
  const bool offset = value(rm.s(0)) != 0 || value(rm.s(1)) != 0 || value(rm.s(2)) != 0 ||
                      f.section == SectionKind::General;
  const bool lstiff = f.load_stiffness && (f.rotating || offset);
  M6 Kf1 = M6::Zero(), dKf = M6::Zero();  // foundation at the start, and its change to the end
  if (f.has_ks) {
    for (int b = 0; b < 2; ++b) {
      M3 D = M3::Zero(); for (int i = 0; i < 3; ++i) D(i, i) = ks[3 * b + i];
      Kf1.template block<3, 3>(3 * b, 3 * b) = R * D * R.transpose();
      if (!f.linear_ks) continue;
      for (int i = 0; i < 3; ++i) D(i, i) = ks[6 + 3 * b + i] - ks[3 * b + i];
      dKf.template block<3, 3>(3 * b, 3 * b) = R * D * R.transpose();
    }
  }
  auto foundation = [&](const T& x) -> M6 {
    if (!f.linear_ks) return Kf1;
    return Kf1 + dKf * (x / L);
  };
  M6 Mt = Ms;
  if (f.has_ma) for (int i = 0; i < 3; ++i) Mt(i, i) += ma[i];

  auto accel = [&](const T& x) -> V3 {
    V3 a = g;
    if (f.rotating) a += P * V3(x1 + ex * x - org);
    return R * a;
  };

  V12 feq = V12::Zero();
  InnerLoads<T> inner;
  auto add_load = [&](const T& x, const Mat<T, 6, 12>& N, const V6& w) {
    feq += N.transpose() * w;
    if (f.geometric) inner.add(N, w, x - 0.5 * L);
  };
  M12 Kx = M12::Zero(), Kl = M12::Zero(), Ml = M12::Zero();  // foundation, load stiffness, mass
  for (int i = 0; i < 4; ++i) {
    const T x = kG4x[i] * L, w = kG4w[i] * L;
    const Mat<T, 6, 12> N = bm.N(x);
    const V3 a = accel(x);
    add_load(x, N, w * field_force(rm, a, Pl));
    if (f.has_ks) Kx += N.transpose() * (w * foundation(x)) * N;
    if (lstiff) Kl += N.transpose() * (w * field_stiffness(rm, a, Pl, f.rotating)) * N;
    if (!f.lumped) Ml += N.transpose() * (w * Mt) * N;
  }
  if (f.lumped) {
    Ml.template block<6, 6>(0, 0) = (0.5 * L) * Mt;
    Ml.template block<6, 6>(6, 6) = (0.5 * L) * Mt;
  }

  // rigid masses at points inside the element (bulkheads, frames, equipment)
  struct EM { T x; M6 M; RigidMass<T> rm; V3 a; M6 k; };
  std::vector<EM> ems(f.n_mass);
  T extra_mass(0.0); V3 extra_moment = V3::Zero();
  for (int i = 0; i < f.n_mass; ++i) {
    const T* t = em + kElemMassParams * i;
    EM& e = ems[i];
    e.x = t[0] * L;
    e.M = rigid_mass_matrix(t + 1);
    e.rm = rigid_mass(e.M);
    e.a = accel(e.x);
    e.k = M6::Zero();
    if (f.load_stiffness) e.k = field_stiffness(e.rm, e.a, Pl, f.rotating);
    const Mat<T, 6, 12> N = bm.N(e.x);
    add_load(e.x, N, field_force(e.rm, e.a, Pl));
    if (f.load_stiffness) Kl += N.transpose() * e.k * N;
    if (f.lumped) {
      Ml.template block<6, 6>(0, 0) += (1.0 - t[0]) * e.M;
      Ml.template block<6, 6>(6, 6) += t[0] * e.M;
    } else {
      Ml += N.transpose() * e.M * N;
    }
    extra_mass += e.rm.m;
    extra_moment += e.rm.m * V3(x1 + ex * e.x) + R.transpose() * e.rm.s;
  }

  // element loads, brought to local axes
  struct DL { T a, b; V3 w1, w2; };
  std::vector<DL> dls(nd);
  for (int i = 0; i < nd; ++i) {
    const T* t = dl + kDistParams * i;
    DL& l = dls[i];
    l.a = t[0] * L; l.b = t[1] * L;
    l.w1 << t[2], t[3], t[4]; l.w2 << t[5], t[6], t[7];
    if (f.dist_global[i]) { l.w1 = R * l.w1; l.w2 = R * l.w2; }
    for (int k = 0; k < 3; ++k) {
      const T x = l.a + (l.b - l.a) * kG3x[k];
      V6 w = V6::Zero(); w.template head<3>() = l.w1 + (l.w2 - l.w1) * kG3x[k];
      add_load(x, bm.N(x), ((l.b - l.a) * kG3w[k]) * w);
    }
  }
  struct PL { T x; V6 F; };
  std::vector<PL> pls(np);
  for (int i = 0; i < np; ++i) {
    const T* t = pl + kPointParams * i;
    PL& l = pls[i];
    l.x = t[0] * L;
    for (int k = 0; k < 6; ++k) l.F(k) = t[1 + k];
    if (f.point_global[i]) {
      const V3 a = R * V3(l.F.template head<3>()), b = R * V3(l.F.template tail<3>());
      l.F << a, b;
    }
    add_load(l.x, bm.N(l.x), l.F);
  }
  const V12 fload = feq;
  V6 d0 = L * e0;  // free elongation / curvature from initial strain
  d0(1) += 0.5 * L * L * e0(5); d0(2) -= 0.5 * L * L * e0(4);
  feq += bm.KB.transpose() * d0;

  // Stiffness due to the internal force F and moment M: second-order part of the
  // strain energy  F.gamma + M.kappa  for a section turned by the rotation vector phi,
  //   gamma2 = -phi x u' + phi x (phi x e1) / 2,   kappa2 = -phi x phi' / 2.
  // Covers axial stiffening, lateral-torsional coupling and shear and torque effects.
  // The same second-order strains, integrated along the element, add e2 = G d / 2 to its
  // relative end displacement.  With them the equilibrium equations are the gradient of
  // an energy, and modes about a deflected state are correct to first order in the load.
  // With geometric stiffness this is applied in axes that turn with the element, where the
  // rotations are small, so that the element itself may turn by a large angle.
  Corotation<T> co;
  if (f.geometric) co.init(R, x2 - x1, up);
  const V12 de = f.geometric ? co.d : d;
  const V12 qlin = bm.Ke * de - feq;
  V12 qin = qlin;
  Mat<T, 6, 12> G2 = Mat<T, 6, 12>::Zero();
  if (f.geometric) {
    const V3 e1(T(1.0), T(0.0), T(0.0));
    for (int i = 0; i < 4; ++i) {
      const T x = kG4x[i] * L, w = kG4w[i] * L;
      const Mat<T, 6, 12> D = bm.dN(x), N = bm.N(x);
      const Mat<T, 3, 12> du = D.template topRows<3>(), dp = D.template bottomRows<3>(), ph = N.template bottomRows<3>();
      const V3 u1 = du * de, p1 = dp * de, p0 = ph * de;
      const M3 H = skew(u1) - 0.5 * (skew(cross<T>(p0, e1)) + skew(p0) * skew(e1));
      Mat<T, 3, 12> dg = H * ph - skew(p0) * du;
      if (f.wagner) dg.row(0) += (r2 * p1(0)) * dp.row(0);
      const Mat<T, 3, 12> dk = 0.5 * (skew(p1) * ph - skew(p0) * dp);
      dg.row(1) += (L - x) * dk.row(2); dg.row(2) -= (L - x) * dk.row(1);
      G2.template topRows<3>() += w * dg; G2.template bottomRows<3>() += w * dk;
    }
    const V6 e2 = 0.5 * (G2 * de);
    qin += bm.KB.transpose() * e2;
  }
  const V3 F1 = -qin.template segment<3>(0), F2 = qin.template segment<3>(6);
  const V3 M1 = -qin.template segment<3>(3), M2 = qin.template segment<3>(9);
  // Linear between the element ends, plus the quadratic part caused by a centrifugal
  // force that grows along the element and by the shear force that bends it.
  V3 slope = V3::Zero();
  if (f.rotating) for (int i = 0; i < 3; ++i) slope(i) = rm.m * Pl(i, 0);
  auto force = [&](const T& x) -> V3 { return F1 + (F2 - F1) * (x / L) + slope * (0.5 * x * (L - x)); };
  auto moment = [&](const T& x) -> V3 {
    V3 m = M1 + (M2 - M1) * (x / L);
    const T b = 0.5 * x * (L - x) / L;
    m(1) -= b * (F2(2) - F1(2)); m(2) += b * (F2(1) - F1(1));
    return m;
  };
  M12 Kgl = M12::Zero();
  for (int i = 0; i < 4; ++i) {
    const T x = kG4x[i] * L, w = kG4w[i] * L;
    const V3 Fx = force(x);
    const Mat<T, 6, 12> D = bm.dN(x), N = bm.N(x);
    const Mat<T, 3, 12> du = D.template topRows<3>(), dp = D.template bottomRows<3>(), ph = N.template bottomRows<3>();
    const M12 X = du.transpose() * (skew(Fx) * (-w)) * ph + dp.transpose() * (skew(moment(x)) * (-0.5 * w)) * ph;
    Kgl += X + X.transpose();
    M3 A = M3::Zero();
    for (int k = 0; k < 3; ++k) { A(0, k) += 0.5 * Fx(k); A(k, 0) += 0.5 * Fx(k); A(k, k) -= Fx(0); }
    Kgl += ph.transpose() * (A * w) * ph;
    if (f.wagner) { const Mat<T, 1, 12> dt = D.row(3); Kgl += dt.transpose() * ((w * Fx(0) * r2) * dt); }
  }

  // back to global axes
  auto to_global = [&](const M12& k) {
    M12 out;
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b)
      out.template block<3, 3>(3 * a, 3 * b) = R.transpose() * k.template block<3, 3>(3 * a, 3 * b) * R;
    return out;
  };
  o.Kel = to_global(bm.Ke);
  o.K0 = o.Kel;
  if (f.has_ks) o.K0 += to_global(Kx);
  auto to_axes = [&](const V12& v, const M3& X) { V12 w; for (int b = 0; b < 4; ++b) w.template segment<3>(3 * b) = X * v.template segment<3>(3 * b); return w; };
  const bool loads = lstiff || (f.n_mass && f.load_stiffness);  // stiffness proportional to the loads
  if (!f.geometric) {
    o.Q = qin + Kx * d;
    if (loads) Kgl += Kl;
    o.r = to_axes(o.Q, R.transpose());
    o.Kg = to_global(Kgl);
    o.M = to_global(Ml);
  } else {
    inner.work(co, de);
    const V12 q = qin + fload + Kgl * de - inner.gd;  // gradient of strain energy less work, in de
    const M12 X = G2.transpose() * bm.KB;
    const M12 K = bm.Ke + Kgl + X + X.transpose() + G2.transpose() * bm.Kr * G2;
    V12 rest = Kx * d;  // the foundation acts on the displacements themselves
    M12 Kc = co.J.transpose() * M12(K * co.J) + co.curvature(q);
    const Mat<T, 12, 3> JY = 0.5 * (co.J.transpose() * inner.Y);
    for (int b = 0; b < 2; ++b) {
      Kc.template block<12, 3>(0, 6 * b + 3) -= JY;
      Kc.template block<3, 12>(6 * b + 3, 0) -= JY.transpose();
      for (int h = 0; h < 2; ++h) Kc.template block<3, 3>(6 * b + 3, 6 * h + 3) -= 0.25 * inner.H;
    }
    o.Kg = Kc - o.Kel;
    if (loads) { rest += Kl * d; o.Kg += to_global(Kl); }
    o.r = co.J.transpose() * q + to_axes(rest, R.transpose());
    const V3 half = 0.5 * (R.transpose() * inner.F), turning = 0.5 * (inner.gt + R.transpose() * inner.M);
    for (int b = 0; b < 2; ++b) { o.r.template segment<3>(6 * b) -= half; o.r.template segment<3>(6 * b + 3) -= turning; }
    const M3 turn = co.turn();
    M12 V = M12::Zero();  // velocities in the turned axes
    for (int b = 0; b < 2; ++b) {
      V.template block<3, 3>(6 * b, 6 * b) = turn;
      V.template block<3, 3>(6 * b + 3, 6 * b + 3) = turn * (b ? co.W2 : co.W1);
      o.Q.template segment<3>(6 * b) = turn * o.r.template segment<3>(6 * b);
      o.Q.template segment<3>(6 * b + 3) = turn * co.moment(b, o.r.template segment<3>(6 * b + 3));
    }
    o.M = V.transpose() * M12(Ml * V);
  }
  o.mass = rm.m * L;
  o.moment = o.mass * V3(x1 + ex * (0.5 * L)) + L * (R.transpose() * rm.s) + extra_moment;
  o.mass += extra_mass;

  // section results along the element
  const int ns = f.stations ? int(f.stations->size()) : 0;
  o.sF.resize(ns); o.sD.resize(ns);
  auto transport = [&](const V6& F, const T& lever) {
    // resultant at a cut a distance `lever` beyond the point where F acts
    V6 r = F;  // moment about the cut: m - lever e1 x f
    r(4) += lever * F(2); r(5) -= lever * F(1);
    return r;
  };
  const V6 q1 = o.Q.template head<6>(), q1l = qlin.template head<6>();
  M3 to_turned = M3::Identity();
  if (f.geometric) to_turned = co.turn() * R.transpose();
  auto turned = [&](const V6& v) -> V6 {
    if (!f.geometric) return v;
    V6 w; w << to_turned * v.template head<3>(), to_turned * v.template tail<3>();
    return w;
  };
  for (int k = 0; k < ns; ++k) {
    const T x = (*f.stations)[k] * L;
    V6 F = transport(q1, x);
    V6 D = de.template head<6>();
    D(1) += x * de(5); D(2) -= x * de(4);
    D -= bm.flex(x, T(0.0)) * q1l;
    D += x * e0; D(1) += 0.5 * x * x * e0(5); D(2) -= 0.5 * x * x * e0(4);
    for (int i = 0; i < 4; ++i) {  // smooth body forces
      const T xi = kG4x[i] * x, w = kG4w[i] * x;
      const V3 a = accel(xi);
      const V6 fb = field_force(rm, a, Pl);
      D += bm.flex(x - xi, T(0.0)) * (-w * fb);
      V6 ft = fb;
      if (f.has_ks || (lstiff && f.geometric)) {
        M6 kk = foundation(xi);
        if (lstiff && f.geometric) kk += field_stiffness(rm, a, Pl, f.rotating);
        ft -= kk * (bm.N(xi) * d);
      }
      F += transport(turned(ft), x - xi) * w;
    }
    for (const DL& l : dls) {
      if (!(value(l.a) < value(x))) continue;
      const T hi = value(l.b) < value(x) ? l.b : x;
      for (int i = 0; i < 4; ++i) {
        const T xi = l.a + (hi - l.a) * kG4x[i];
        V6 w = V6::Zero();
        w.template head<3>() = (l.w1 + (l.w2 - l.w1) * ((xi - l.a) / (l.b - l.a))) * ((hi - l.a) * kG4w[i]);
        F += transport(turned(w), x - xi);
        D -= bm.flex(x - xi, T(0.0)) * w;
      }
    }
    for (const EM& e : ems) {
      if (!(value(e.x) < value(x))) continue;
      const V6 w = field_force(e.rm, e.a, Pl);
      V6 ft = w;
      if (f.geometric) ft -= e.k * (bm.N(e.x) * d);
      F += transport(turned(ft), x - e.x);
      D -= bm.flex(x - e.x, T(0.0)) * w;
    }
    for (const PL& l : pls) {
      if (!(value(l.x) < value(x))) continue;
      F += transport(turned(l.F), x - l.x);
      D -= bm.flex(x - l.x, T(0.0)) * l.F;
    }
    F = -F;
    if (f.geometric) {
      // moment of the internal force through the deflection from the turned axes
      V3 m = F.template tail<3>();
      for (int i = 0; i < 4; ++i) {
        const V6 du = bm.dN(kG4x[i] * x) * de;
        m -= cross<T>(V3(du.template head<3>()), force(kG4x[i] * x)) * (kG4w[i] * x);
      }
      F.template tail<3>() = m;
      // displacements with the rigid motion of the turned axes, along the undeformed axes
      const T h = x - 0.5 * L;
      const V3 move(0.5 * (up[0] + up[6]), 0.5 * (up[1] + up[7]), 0.5 * (up[2] + up[8]));
      const V3 a = to_turned.transpose() * D.template head<3>(), b = to_turned.transpose() * D.template tail<3>();
      const V3 arm = R * V3(co.A1 * ex) * h, tm = R * co.tm;
      const M3 S = skew(tm);
      D << a + R * move + arm, b - 0.5 * (S * b) + (S * V3(S * b)) / 12.0 + tm;  // turned back to rotation-vector components
    }
    o.sF[k] = F; o.sD[k] = D;
  }
}

// ---- Nodal kernels ---------------------------------------------------------
template <class T> struct NodeOut {
  Mat<T, 6, 1> r;
  Mat<T, 6, 6> K, Kg, M;  // Kg: proportional to the loads
  T mass;
  Mat<T, 3, 1> moment;
};

// Mass matrix of a body carried round by the rotation t, for rates of u and t.
template <class T> Mat<T, 6, 6> carried_mass(const Mat<T, 6, 6>& M, const Mat<T, 3, 1>& t) {
  using M3 = Mat<T, 3, 3>;
  const RotationSeries<T> r = rotation_series(T(t(0) * t(0) + t(1) * t(1) + t(2) * t(2)));
  const M3 S = skew(t), S2 = S * S;
  const M3 R = M3::Identity() + S * r.a + S2 * r.b, W = M3::Identity() + S * r.b + S2 * r.c;
  Mat<T, 6, 6> A = Mat<T, 6, 6>::Zero();
  A.template block<3, 3>(0, 0) = R.transpose();
  A.template block<3, 3>(3, 3) = R.transpose() * W;
  return A.transpose() * M * A;
}

// Beam joined to its nodes by rigid links.  Local layout: offsets(6), radii(2), then as in
// beam_element with node positions and node displacements.  The beam runs from
// x1 + o1 + r1 e to x2 + o2 - r2 e, where e is the direction from x1 + o1 to x2 + o2.
// Its end moves by u + (R(t) - I) c for a link c on a node with rotation t.
template <class T> void linked_element(const T* p, const ElemFlags& f, ElemOut<T>& o) {
  using V3 = Mat<T, 3, 1>;
  using M3 = Mat<T, 3, 3>;
  using M12 = Mat<T, 12, 12>;
  if (!f.offsets) { beam_element(p, f, o); return; }
  const int n = elem_param_count(f);
  std::vector<T> y(p + kOffsetParams, p + kOffsetParams + n);
  const V3 X[2] = {V3(y[0], y[1], y[2]), V3(y[3], y[4], y[5])};
  const V3 a = X[0] + V3(p[0], p[1], p[2]), b = X[1] + V3(p[3], p[4], p[5]);
  V3 e = b - a;
  e /= sqrt(e(0) * e(0) + e(1) * e(1) + e(2) * e(2));
  const V3 end[2] = {V3(a + e * p[6]), V3(b - e * p[7])};
  M12 A = M12::Identity();
  V3 c[2], t[2];
  for (int k = 0; k < 2; ++k) {
    c[k] = end[k] - X[k];
    T* u = y.data() + n - 12 + 6 * k;
    const V3 q(u[3], u[4], u[5]);
    t[k] = f.geometric ? q : V3(V3::Zero());
    for (int i = 0; i < 3; ++i) {
      V3 F = V3::Zero(), g; M3 H; F(i) = T(1.0);
      offset_potential<T>(c[k], F, t[k], g, H);
      A.template block<1, 3>(6 * k + i, 6 * k + 3) = -g.transpose();
    }
    V3 move = cross<T>(q, c[k]);
    if (f.geometric) {
      const RotationSeries<T> r = rotation_series(T(q(0) * q(0) + q(1) * q(1) + q(2) * q(2)));
      move = move * r.a + cross<T>(q, move) * r.b;
    }
    for (int i = 0; i < 3; ++i) { u[i] += move(i); y[3 * k + i] = end[k](i); }
  }
  beam_element(y.data(), f, o);
  auto congruent = [&](M12& m) { m = M12(A.transpose() * M12(m * A)); };
  congruent(o.K0); congruent(o.Kel); congruent(o.Kg); congruent(o.M);
  for (int k = 0; k < 2; ++k) {  // the beam's end force does work when the link turns
    V3 g; M3 H;
    offset_potential<T>(c[k], V3(o.r.template segment<3>(6 * k)), t[k], g, H);
    o.Kg.template block<3, 3>(6 * k + 3, 6 * k + 3) -= H;
  }
  o.r = Mat<T, 12, 1>(A.transpose() * o.r);
}

// Local layout: node position(3), mass params(10), g om org, u(6)
constexpr int kPointMassLocal = 3 + kMassParams + 9 + 6;
template <class T> void point_mass(const T* p, bool lstiff, bool geometric, bool rotating, NodeOut<T>& o) {
  using V3 = Mat<T, 3, 1>;
  using M3 = Mat<T, 3, 3>;
  const V3 x(p[0], p[1], p[2]);
  const T m = p[3];
  const V3 c(p[4], p[5], p[6]);
  const V3 g(p[13], p[14], p[15]), om(p[16], p[17], p[18]), org(p[19], p[20], p[21]);
  Mat<T, 6, 1> u; for (int i = 0; i < 6; ++i) u(i) = p[22 + i];

  o.M = rigid_mass_matrix(p + 3);

  const RigidMass<T> rm = rigid_mass(o.M);
  const M3 P = rotating ? spin_tensor(om) : M3(M3::Zero());
  V3 a = g; if (rotating) a += P * V3(x - org);
  o.K.setZero();
  o.Kg.setZero();
  if (lstiff && rotating) o.Kg = field_stiffness(rm, V3(V3::Zero()), P, true);
  o.r = -field_force(rm, a, P);
  if (geometric) o.r += o.Kg * u;
  if (lstiff) {  // the acceleration acting on the offset mass, for finite rotation
    const V3 t = geometric ? V3(u.template tail<3>()) : V3(V3::Zero());
    V3 gr; M3 H;
    offset_potential<T>(rm.s, a, t, gr, H);
    o.Kg.template block<3, 3>(3, 3) += H;
    if (geometric) o.r.template tail<3>() += gr + cross<T>(rm.s, a);
  }
  if (geometric) o.M = carried_mass<T>(o.M, V3(u.template tail<3>()));
  o.mass = m; o.moment = m * V3(x + c);
}

// Local layout: offset(3), force(3), u(6).  Force of fixed direction acting at the end of
// a rigid arm; when the arm turns, the force does work, which is a stiffness.
template <class T> void arm_force(const T* p, bool lstiff, bool geometric, NodeOut<T>& o) {
  const Mat<T, 3, 1> c(p[0], p[1], p[2]), F(p[3], p[4], p[5]);
  Mat<T, 6, 1> u; for (int i = 0; i < 6; ++i) u(i) = p[6 + i];
  o.K.setZero(); o.Kg.setZero(); o.M.setZero();
  o.r.template head<3>() = -F;
  o.r.template tail<3>() = -cross<T>(c, F);
  if (lstiff) {
    const Mat<T, 3, 1> t = geometric ? Mat<T, 3, 1>(u.template tail<3>()) : Mat<T, 3, 1>(Mat<T, 3, 1>::Zero());
    Mat<T, 3, 1> g; Mat<T, 3, 3> H;
    offset_potential<T>(c, F, t, g, H);
    o.Kg.template block<3, 3>(3, 3) = H;
    o.r.template tail<3>() = g;
  }
  o.mass = T(0.0); o.moment.setZero();
}

// Local layout: offset(3), K(36), M(36), u(6).  Matrices act at node + offset.
constexpr int kNodeMatLocal = kNodeMatParams + 6;
template <class T> void node_matrix(const T* p, bool geometric, NodeOut<T>& o) {
  Mat<T, 6, 6> A = Mat<T, 6, 6>::Identity(), K, M;
  A.template block<3, 3>(0, 3) = -skew(Mat<T, 3, 1>(p[0], p[1], p[2]));
  for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) { K(i, j) = p[3 + 6 * i + j]; M(i, j) = p[39 + 6 * i + j]; }
  o.K = A.transpose() * K * A;
  o.Kg.setZero();
  o.M = A.transpose() * M * A;
  Mat<T, 6, 1> u; for (int i = 0; i < 6; ++i) u(i) = p[75 + i];
  o.r = o.K * u;
  if (geometric) o.M = carried_mass<T>(o.M, Mat<T, 3, 1>(u.template tail<3>()));
  o.mass = T(0.0); o.moment.setZero();
}

}  // namespace gf
