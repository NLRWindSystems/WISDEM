#include "bem.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace ccb;

using In = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using OutArray = nb::ndarray<nb::numpy, double>;

static OutArray give(std::vector<double>&& v, std::initializer_list<size_t> shape) {
  auto* p = new std::vector<double>(std::move(v));
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<double>*>(q); });
  return OutArray(p->data(), shape, owner);
}
using Cx = std::complex<double>;
using InC = nb::ndarray<const Cx, nb::c_contig, nb::device::cpu>;
static nb::object give(const std::vector<Complex>& v, std::initializer_list<size_t> shape) {
  auto* p = new std::vector<Cx>(v.size());
  for (size_t i = 0; i < v.size(); ++i) (*p)[i] = v[i].z;
  nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<Cx>*>(q); });
  return nb::cast(nb::ndarray<nb::numpy, Cx>(p->data(), shape, owner));
}
static std::vector<Complex> copy(const InC& a) { return std::vector<Complex>(a.data(), a.data() + a.size()); }
static std::vector<double> copy(const In& a) { return std::vector<double>(a.data(), a.data() + a.size()); }
static void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(what); }

// Derivatives of the forces and the pitching moment with respect to the normal and tangential velocity and pitch, at a
// solution phi.  With T = Dual<kInputs + 1>, whose last lane is phi, they come with their own derivatives.
constexpr int kForces[3] = {oNp, oTp, oMp}, kMotions[3] = {kVx, kVy, kPitch};
template <class T>
static void sensitivities(const T& phi, const T* x, const AirfoilData& af, const Options& o, T out[9]) {
  using D = Dual<4, T>;
  D dx[kInputs], q[kOutputs], p(phi); p.d[3] = T(1.0);
  for (int k = 0; k < kInputs; ++k) dx[k] = D(x[k]);
  for (int a = 0; a < 3; ++a) dx[kMotions[a]].d[a] = T(1.0);
  const D R = section<D>(p, dx, af, o, q);
  for (int f = 0; f < 3; ++f) for (int a = 0; a < 3; ++a) out[3 * f + a] = q[kForces[f]].d[a] - q[kForces[f]].d[3] * (R.d[a] / R.d[3]);
}

// Loads at n sections for m cases.  Returns results (m, n, outputs), status (m, n) and, if
// wanted, derivatives (m, n, outputs, inputs) and those of the sensitivities (m, n, 9, inputs).
static nb::tuple sections(const Options& o, const std::vector<const AirfoilData*>& af, In r, In chord, In twist, double Rhub,
                          double Rtip, In Vx, In Vy, In skew, In pitch, double rho, double mu, double sound, bool derivatives, bool second) {
  const size_t n = r.size(), m = pitch.size();
  need(af.size() == n && chord.size() == n && twist.size() == n, "one airfoil, chord and twist per section are needed");
  need(Vx.size() == m * n && Vy.size() == m * n && skew.size() == 2 * m * n, "Vx, Vy and skew must have shape (cases, sections)");
  Options free = o; free.induction = false;
  std::vector<double> out(m * n * kOutputs), st(m * n), J(derivatives ? m * n * kOutputs * kInputs : 0), H(second ? m * n * 9 * kInputs : 0);
  const double *pr = r.data(), *pc = chord.data(), *pt = twist.data(), *px = Vx.data(), *py = Vy.data(), *pp = pitch.data(), *ps = skew.data();
  {
    nb::gil_scoped_release release;
    for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
      const size_t at = c * n + i;
      const double x[kInputs] = {pr[i], pc[i], pt[i], Rhub, Rtip, px[at], py[at], pp[c], rho, mu, sound, 0, 0, 0, af[i]->lift_slope, af[i]->alpha0, ps[2 * at], ps[2 * at + 1]};
      double phi; const Status s = solve_phi(x, *af[i], o, phi);
      st[at] = s;
      double* q = &out[at * kOutputs];
      q[oTwist] = o.inverse ? NAN : pt[i];
      if (s != kSolved && s != kUndisturbed) continue;
      const Options& use = s == kSolved ? o : free;
      if (!derivatives) { section<double>(phi, x, *af[i], use, q); continue; }
      using D = Dual<kInputs + 1>;  // the last lane is phi
      D dx[kInputs], dq[kOutputs], dp(phi); dp.d[kInputs] = 1;
      for (int k = 0; k < kInputs; ++k) { dx[k] = D(x[k]); dx[k].d[k] = 1; }
      const D R = section<D>(dp, dx, *af[i], use, dq);
      double* jj = &J[at * kOutputs * kInputs];
      for (int k = 0; k < kOutputs; ++k) {
        q[k] = dq[k].v;
        const double g = dq[k].d[kInputs] / R.d[kInputs];
        for (int l = 0; l < kInputs; ++l) jj[k * kInputs + l] = dq[k].d[l] - g * R.d[l];
      }
      if (!second) continue;
      D e[9]; sensitivities<D>(dp, dx, *af[i], use, e);
      for (int k = 0; k < 9; ++k) for (int l = 0; l < kInputs; ++l)
        H[(at * 9 + k) * kInputs + l] = e[k].d[l] - e[k].d[kInputs] * R.d[l] / R.d[kInputs];
    }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, n, size_t(kOutputs), size_t(kInputs)})) : nb::none();
  nb::object dh = second ? nb::cast(give(std::move(H), {m, n, size_t(9), size_t(kInputs)})) : nb::none();
  return nb::make_tuple(give(std::move(out), {m, n, size_t(kOutputs)}), give(std::move(st), {m, n}), dj, dh);
}

// ---- the same functions for complex numbers, without derivatives except the sensitivities (m, n, 9) ----
static nb::tuple sections_complex(const Options& o, const std::vector<const AirfoilData*>& af, InC r, InC chord, InC twist, Cx Rhub, Cx Rtip,
                                  InC Vx, InC Vy, InC skew, InC pitch, Cx rho, Cx mu, Cx sound, bool sensitive) {
  const size_t n = r.size(), m = pitch.size();
  need(af.size() == n && chord.size() == n && twist.size() == n, "one airfoil, chord and twist per section are needed");
  need(Vx.size() == m * n && Vy.size() == m * n && skew.size() == 2 * m * n, "Vx, Vy and skew must have shape (cases, sections)");
  Options free = o; free.induction = false;
  std::vector<Complex> out(m * n * kOutputs), S(sensitive ? m * n * 9 : 0); std::vector<double> st(m * n);
  for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
    const size_t at = c * n + i;
    const Complex x[kInputs] = {r.data()[i], chord.data()[i], twist.data()[i], Rhub, Rtip, Vx.data()[at], Vy.data()[at], pitch.data()[c], rho, mu, sound,
                                0.0, 0.0, 0.0, Complex(af[i]->lift_slope, af[i]->lift_slope_i), Complex(af[i]->alpha0, af[i]->alpha0_i),
                                skew.data()[2 * at], skew.data()[2 * at + 1]};
    double real[kInputs], phi;
    for (int k = 0; k < kInputs; ++k) real[k] = value(x[k]);
    const Status s = solve_phi(real, *af[i], o, phi);
    st[at] = s;
    Complex* q = &out[at * kOutputs];
    q[oTwist] = o.inverse ? Complex(NAN) : x[kTwist];
    if (s != kSolved && s != kUndisturbed) continue;
    const Options& use = s == kSolved ? o : free;
    const Complex p = solve_phi(phi, x, *af[i], use);
    section<Complex>(p, x, *af[i], use, q);
    if (sensitive) sensitivities<Complex>(p, x, *af[i], use, &S[at * 9]);
  }
  return nb::make_tuple(give(out, {m, n, size_t(kOutputs)}), give(std::move(st), {m, n}), sensitive ? give(S, {m, n, size_t(9)}) : nb::none());
}

static nb::object velocities_complex(InC r, InC precurve, InC presweep, Cx precone, Cx tilt, Cx yaw, Cx hub, Cx shear, InC azimuth, InC U, InC Omega) {
  const size_t n = r.size(), m = azimuth.size();
  need(precurve.size() == n && presweep.size() == n && U.size() == m * n && Omega.size() == m, "array sizes do not match");
  std::vector<Complex> V(m * n * 4);
  for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
    const size_t j[3] = {i ? i - 1 : i, i, i + 1 < n ? i + 1 : i};
    Complex rr[3], pc[3];
    for (int k = 0; k < 3; ++k) { rr[k] = r.data()[j[k]]; pc[k] = precurve.data()[j[k]]; }
    Complex* q = &V[(c * n + i) * 4];
    inflow<Complex>(rr, pc, (i ? 1 : 0) | (i + 1 < n ? 2 : 0), presweep.data()[i], precone, tilt, yaw, hub, shear, azimuth.data()[c],
                    U.data()[c * n + i], Omega.data()[c], q);
  }
  return give(V, {m, n, size_t(4)});
}

static nb::object totals_complex(InC Np, InC Tp, InC r, InC precurve, InC presweep, Cx precone, Cx Rhub, Cx Rtip, Cx pcT, Cx psT) {
  const size_t n = r.size(), m = n ? Np.size() / n : 0;
  need(Tp.size() == Np.size() && Np.size() == m * n && precurve.size() == n && presweep.size() == n, "array sizes do not match");
  const std::vector<Complex> N = copy(Np), P = copy(Tp), R = copy(r), C = copy(precurve), S = copy(presweep);
  std::vector<Complex> out(m * 5);
  for (size_t c = 0; c < m; ++c)
    integrate<Complex>(int(n), &N[c * n], &P[c * n], R.data(), C.data(), S.data(), precone, Rhub, Rtip, pcT, psT, &out[c * 5]);
  return give(out, {m, size_t(5)});
}

// Residual over phi for one section, for plots and tests.
static OutArray residual(const Options& o, const AirfoilData& af, In x, In phi) {
  need(x.size() == size_t(kInputs), "wrong number of section inputs");
  std::vector<double> v(phi.size());
  for (size_t i = 0; i < v.size(); ++i) v[i] = section<double>(phi.data()[i], x.data(), af, o, nullptr);
  const size_t n = v.size();
  return give(std::move(v), {n});
}

// Velocities and direction of the wind (m, n, 4), see `inflow`; derivatives (m, n, 4, 15) with respect to r and precurve of the inner,
// own and outer station, presweep, precone, tilt, yaw, hub height, shear, azimuth, U, Omega.
static nb::tuple velocities(In r, In precurve, In presweep, double precone, double tilt, double yaw, double hub, double shear,
                            In azimuth, In U, In Omega, bool derivatives) {
  const size_t n = r.size(), m = azimuth.size();
  need(precurve.size() == n && presweep.size() == n && U.size() == m * n && Omega.size() == m, "array sizes do not match");
  constexpr int L = 15; using D = Dual<L>;
  std::vector<double> V(m * n * 4), J(derivatives ? m * n * 4 * L : 0);
  for (size_t c = 0; c < m; ++c) for (size_t i = 0; i < n; ++i) {
    double v[L];
    for (int k = 0; k < 3; ++k) {
      const size_t j = k == 0 ? (i ? i - 1 : i) : k == 1 ? i : (i + 1 < n ? i + 1 : i);
      v[k] = r.data()[j]; v[3 + k] = precurve.data()[j];
    }
    const double rest[9] = {presweep.data()[i], precone, tilt, yaw, hub, shear, azimuth.data()[c], U.data()[c * n + i], Omega.data()[c]};
    for (int k = 0; k < 9; ++k) v[6 + k] = rest[k];
    const int there = (i ? 1 : 0) | (i + 1 < n ? 2 : 0);
    double* q = &V[(c * n + i) * 4];
    if (!derivatives) { inflow<double>(v, v + 3, there, v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], q); continue; }
    D d[L], a[4]; for (int k = 0; k < L; ++k) { d[k] = D(v[k]); d[k].d[k] = 1; }
    inflow<D>(d, d + 3, there, d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], a);
    double* jj = &J[(c * n + i) * 4 * L];
    for (int j = 0; j < 4; ++j) { q[j] = a[j].v; for (int k = 0; k < L; ++k) jj[j * L + k] = a[j].d[k]; }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, n, size_t(4), size_t(L)})) : nb::none();
  return nb::make_tuple(give(std::move(V), {m, n, size_t(4)}), dj);
}

// Blade totals (m, 5); derivatives (m, 5, 5 n + 5) with respect to Np, Tp, r, precurve,
// presweep, precone, Rhub, Rtip, precurve_tip, presweep_tip.
static nb::tuple totals(In Np, In Tp, In r, In precurve, In presweep, double precone, double Rhub, double Rtip, double pcT, double psT,
                        bool derivatives) {
  const size_t n = r.size(), m = n ? Np.size() / n : 0, k = 5 * n + 5;
  need(Tp.size() == Np.size() && Np.size() == m * n && precurve.size() == n && presweep.size() == n, "array sizes do not match");
  std::vector<double> out(m * 5), J(derivatives ? m * 5 * k : 0), v(k);
  const double* src[5] = {nullptr, nullptr, r.data(), precurve.data(), presweep.data()};
  const double rest[5] = {precone, Rhub, Rtip, pcT, psT};
  constexpr int L = 16; using D = Dual<L>;
  std::vector<D> d(k);
  for (size_t c = 0; c < m; ++c) {
    src[0] = Np.data() + c * n; src[1] = Tp.data() + c * n;
    for (int a = 0; a < 5; ++a) for (size_t i = 0; i < n; ++i) v[a * n + i] = src[a][i];
    for (int a = 0; a < 5; ++a) v[5 * n + a] = rest[a];
    integrate<double>(int(n), &v[0], &v[n], &v[2 * n], &v[3 * n], &v[4 * n], v[5 * n], v[5 * n + 1], v[5 * n + 2], v[5 * n + 3], v[5 * n + 4], &out[c * 5]);
    if (derivatives) for (size_t at = 0; at < k; at += L) {
      for (size_t i = 0; i < k; ++i) { d[i] = D(v[i]); if (i >= at && i < at + L) d[i].d[i - at] = 1; }
      D q[5];
      integrate<D>(int(n), &d[0], &d[n], &d[2 * n], &d[3 * n], &d[4 * n], d[5 * n], d[5 * n + 1], d[5 * n + 2], d[5 * n + 3], d[5 * n + 4], q);
      for (int a = 0; a < 5; ++a) for (size_t i = at; i < std::min(k, at + L); ++i) J[(c * 5 + a) * k + i] = q[a].d[i - at];
    }
  }
  nb::object dj = derivatives ? nb::cast(give(std::move(J), {m, size_t(5), k})) : nb::none();
  return nb::make_tuple(give(std::move(out), {m, size_t(5)}), dj);
}

NB_MODULE(_core, m) {
  nb::set_leak_warnings(false);  // models may still be cached when Python exits
  nb::class_<Options>(m, "Options").def(nb::init<>())
      .def_rw("B", &Options::B).def_rw("turbine", &Options::turbine).def_rw("tip_loss", &Options::tip_loss)
      .def_rw("hub_loss", &Options::hub_loss).def_rw("swirl", &Options::swirl).def_rw("drag", &Options::drag)
      .def_rw("induction", &Options::induction).def_rw("inverse", &Options::inverse)
      .def_rw("buhl_with_loss", &Options::buhl_with_loss).def_rw("re_iterations", &Options::re_iterations)
      .def_rw("mach_correction", &Options::mach_correction).def_rw("re_ref", &Options::re_ref).def_rw("re_exp", &Options::re_exp)
      .def_rw("rotation", &Options::rotation).def_rw("du_a", &Options::du_a).def_rw("du_b", &Options::du_b)
      .def_rw("du_d", &Options::du_d).def_rw("npts", &Options::npts).def_rw("skew", &Options::skew);
  nb::class_<AirfoilData>(m, "AirfoilData")
      .def("__init__", [](AirfoilData* t, In alpha, In re, In mach, bool log_re, std::vector<In> y, std::vector<In> s, double slope, double a0) {
        new (t) AirfoilData();
        t->alpha = copy(alpha); t->mach = copy(mach); t->log_re = log_re; t->lift_slope = slope; t->alpha0 = a0;
        for (double v : copy(re)) t->re.push_back(t->re_axis<double>(v));
        need(y.size() == 3 && s.size() == 3, "three tables are needed");
        for (int k = 0; k < 3; ++k) {
          t->y[k] = copy(y[k]); t->m[k] = copy(s[k]);
          need(t->y[k].empty() || t->y[k].size() == t->alpha.size() * t->re.size() * t->mach.size(), "table has the wrong size");
          need(t->y[k].size() == t->m[k].size(), "values and slopes must have the same size");
        }
      }, "alpha"_a, "Re"_a, "Mach"_a, "log_re"_a, "values"_a, "slopes"_a, "lift_slope"_a, "alpha0"_a)
      .def("evaluate", [](const AirfoilData& t, In a, In Re, In M) {
        const size_t n = a.size(); need(Re.size() == n && M.size() == n, "array sizes do not match");
        std::vector<double> v(n * 3), d(n * 9);
        for (size_t i = 0; i < n; ++i) t.eval(a.data()[i], Re.data()[i], M.data()[i], &v[3 * i], reinterpret_cast<double(*)[3]>(&d[9 * i]));
        return nb::make_tuple(give(std::move(v), {n, size_t(3)}), give(std::move(d), {n, size_t(3), size_t(3)}));
      })
      .def_prop_ro("complex", [](const AirfoilData& t) { return !t.yi[0].empty(); })
      .def("evaluate_complex", [](const AirfoilData& t, InC a, InC Re, InC M) {
        const size_t n = a.size(); need(Re.size() == n && M.size() == n, "array sizes do not match");
        std::vector<Complex> v(n * 3);
        for (size_t i = 0; i < n; ++i) lookup<Complex>(t, a.data()[i], Re.data()[i], M.data()[i], &v[3 * i]);
        return give(v, {n, size_t(3)});
      })
      .def("set_imaginary", [](AirfoilData& t, std::vector<In> y, std::vector<In> s, double slope, double a0) {
        need(y.size() == 3 && s.size() == 3, "three tables are needed");
        for (int k = 0; k < 3; ++k) {
          need(y[k].size() == t.y[k].size() && s[k].size() == t.y[k].size(), "table has the wrong size");
          t.yi[k] = copy(y[k]); t.mi[k] = copy(s[k]);
        }
        t.lift_slope_i = slope; t.alpha0_i = a0;
      })
      .def("axis_weights", [](const AirfoilData& t, In Re, In M) {  // (n, nRe), (n, nMach)
        const size_t n = Re.size(), a = t.re.size(), b = t.mach.size();
        std::vector<double> u(n * a), w(n * b);
        for (size_t i = 0; i < n; ++i) {
          const auto p = axis_weights(t.re, t.re_axis<double>(Re.data()[i])), q = axis_weights(t.mach, M.data()[i]);
          for (int k = 0; k < p.n; ++k) u[i * a + p.at[k]] = p.w[k];
          for (int k = 0; k < q.n; ++k) w[i * b + q.at[k]] = q.w[k];
        }
        return nb::make_tuple(give(std::move(u), {n, a}), give(std::move(w), {n, b}));
      });
  m.def("sections", &sections); m.def("residual", &residual); m.def("velocities", &velocities); m.def("totals", &totals);
  m.def("sections_complex", &sections_complex); m.def("velocities_complex", &velocities_complex); m.def("totals_complex", &totals_complex);
  nb::list names; for (const char* s : {"Np", "Tp", "Mp", "a", "ap", "u", "v", "phi", "alpha", "W", "Re", "Mach", "cl", "cd", "cm", "cn", "ct", "F", "twist"}) names.append(s);
  m.attr("OUTPUTS") = names;
}
