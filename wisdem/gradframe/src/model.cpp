#include "model.hpp"
#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <algorithm>
#include <functional>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace gf {

using Trip = Eigen::Triplet<double>;
using Ldlt = Eigen::SimplicialLDLT<SpMat>;
using Lu = Eigen::SparseLU<SpMat, Eigen::COLAMDOrdering<int>>;
constexpr int kLanes = 12;
using D12 = Dual<kLanes>;

// ---- set-up ----------------------------------------------------------------
Model::Model(const ModelDef& def) : d_(def) {
  const int nN = d_.n_nodes, nE = int(d_.conn.size());
  int n = 0;
  auto add = [&](const std::string& name, int size) {
    const int at = n;
    names_.push_back(name); ranges_[name] = {at, size}; n += size;
    return at;
  };
  o_.xyz = add("xyz", 3 * nN);
  o_.roll = add("roll", nE);
  o_.off = d_.use_offsets ? add("end_offset", 6 * nE) : kUnused;
  o_.rad = d_.use_offsets ? add("end_radius", 2 * nE) : kUnused;
  o_.sec = add("section", section_size(d_.section) * nE);
  o_.ks = d_.use_foundation ? add("foundation", (d_.linear_foundation ? 12 : 6) * nE) : kUnused;
  o_.ma = d_.use_added_mass ? add("added_mass", 3 * nE) : kUnused;
  o_.pm = add("point_mass", kMassParams * int(d_.mass_node.size()));
  o_.em = add("element_mass", kElemMassParams * int(d_.elem_mass.size()));
  mass_of_.resize(nE);
  for (size_t i = 0; i < d_.elem_mass.size(); ++i) mass_of_[d_.elem_mass[i]].push_back(int(i));
  o_.nm = add("node_matrix", kNodeMatParams * int(d_.matrix_node.size()));
  for (size_t k = 0; k < d_.cases.size(); ++k) {
    const auto& c = d_.cases[k];
    const std::string s = "case" + std::to_string(k) + ".";
    CaseOffsets o;
    o.g = add(s + "gravity", 3);
    o.om = c.rotating ? add(s + "omega", 3) : kUnused;
    o.org = c.rotating ? add(s + "origin", 3) : kUnused;
    o.F = add(s + "node_force", 6 * nN);
    o.disp = add(s + "node_disp", 6 * nN);
    o.e0 = add(s + "strain0", 6 * nE);
    o.dist = add(s + "dist_load", kDistParams * int(c.dist_elem.size()));
    o.point = add(s + "point_load", kPointParams * int(c.point_elem.size()));
    o.arm = add(s + "arm_force", kArmParams * int(c.arm_node.size()));
    oc_.push_back(o);
    dist_of_.resize(dist_of_.size() + nE);
    point_of_.resize(point_of_.size() + nE);
    for (size_t i = 0; i < c.dist_elem.size(); ++i) dist_of_[k * nE + c.dist_elem[i]].push_back(int(i));
    for (size_t i = 0; i < c.point_elem.size(); ++i) point_of_[k * nE + c.point_elem[i]].push_back(int(i));
  }
  p_ = Vec::Zero(n);
  to_free_.assign(6 * nN, -1);
  for (int i = 0; i < 6 * nN; ++i) if (!d_.fixed[i]) { to_free_[i] = int(free_.size()); free_.push_back(i); }
  static_.resize(d_.cases.size());
}

void Model::set_params(const Vec& p) {
  if (p.size() != p_.size()) throw std::invalid_argument("parameter vector has the wrong size");
  p_ = p;
  for (auto& s : static_) s.solved = false;
  modes_.solved = buckling_.solved = false;
}

void Model::set_axes(const Eigen::Vector3d& dir1, const Eigen::Vector3d& axis) {
  const Eigen::Vector3d a = axis.normalized();
  const Eigen::Vector3d d = (dir1 - dir1.dot(a) * a).normalized();
  axes_.row(0) = d; axes_.row(1) = a.cross(d); axes_.row(2) = a;
  modes_.solved = false;
}

ElemFlags Model::flags(int e, int lc) const {
  const auto& c = d_.cases[lc];
  const int nE = int(d_.conn.size());
  ElemFlags f;
  f.section = d_.section; f.shear = d_.shear; f.lumped = d_.lumped;
  f.load_stiffness = d_.load_stiffness; f.wagner = d_.wagner;
  f.geometric = c.geometric; f.rotating = c.rotating;
  f.has_ks = d_.use_foundation; f.linear_ks = d_.linear_foundation; f.has_ma = d_.use_added_mass;
  f.ref = d_.ref[e];
  for (int i : dist_of_[lc * nE + e]) f.dist_global.push_back(c.dist_global[i]);
  for (int i : point_of_[lc * nE + e]) f.point_global.push_back(c.point_global[i]);
  f.n_mass = int(mass_of_[e].size());
  f.offsets = d_.use_offsets;
  return f;
}

static void push(IVec& v, int at, int n, int unused) {
  for (int i = 0; i < n; ++i) v.push_back(at == unused ? unused : at + i);
}

// Global parameter index of each local kernel input; DOFs are stored as -1-dof.
IVec Model::elem_index(int e, int lc) const {
  const int nE = int(d_.conn.size()), ns = section_size(d_.section);
  const auto& o = oc_[lc];
  IVec v;
  if (d_.use_offsets) { push(v, o_.off + 6 * e, 6, kUnused); push(v, o_.rad + 2 * e, 2, kUnused); }
  push(v, o_.xyz + 3 * d_.conn[e][0], 3, kUnused);
  push(v, o_.xyz + 3 * d_.conn[e][1], 3, kUnused);
  push(v, o_.roll + e, 1, kUnused);
  push(v, o_.sec + ns * e, ns, kUnused);
  if (d_.linear_foundation) {
    push(v, o_.ks == kUnused ? kUnused : o_.ks + 12 * e, 12, kUnused);
  } else {
    push(v, o_.ks == kUnused ? kUnused : o_.ks + 6 * e, 6, kUnused);
    push(v, kUnused, 6, kUnused);
  }
  push(v, o_.ma == kUnused ? kUnused : o_.ma + 3 * e, 3, kUnused);
  push(v, o.g, 3, kUnused); push(v, o.om, 3, kUnused); push(v, o.org, 3, kUnused);
  push(v, o.e0 + 6 * e, 6, kUnused);
  for (int i : dist_of_[lc * nE + e]) push(v, o.dist + kDistParams * i, kDistParams, kUnused);
  for (int i : point_of_[lc * nE + e]) push(v, o.point + kPointParams * i, kPointParams, kUnused);
  for (int i : mass_of_[e]) push(v, o_.em + kElemMassParams * i, kElemMassParams, kUnused);
  for (int b = 0; b < 2; ++b) for (int i = 0; i < 6; ++i) v.push_back(-1 - (6 * d_.conn[e][b] + i));
  return v;
}
IVec Model::mass_index(int i, int lc) const {
  const auto& o = oc_[lc];
  const int node = d_.mass_node[i];
  IVec v;
  push(v, o_.xyz + 3 * node, 3, kUnused);
  push(v, o_.pm + kMassParams * i, kMassParams, kUnused);
  push(v, o.g, 3, kUnused); push(v, o.om, 3, kUnused); push(v, o.org, 3, kUnused);
  for (int k = 0; k < 6; ++k) v.push_back(-1 - (6 * node + k));
  return v;
}
IVec Model::matrix_index(int i) const {
  IVec v;
  push(v, o_.nm + kNodeMatParams * i, kNodeMatParams, kUnused);
  for (int k = 0; k < 6; ++k) v.push_back(-1 - (6 * d_.matrix_node[i] + k));
  return v;
}

IVec Model::arm_index(int i, int lc) const {
  IVec v;
  push(v, oc_[lc].arm + kArmParams * i, kArmParams, kUnused);
  for (int k = 0; k < 6; ++k) v.push_back(-1 - (6 * d_.cases[lc].arm_node[i] + k));
  return v;
}

template <class T> void Model::gather(const IVec& idx, const Vec& u, std::vector<T>& x) const {
  x.resize(idx.size());
  for (size_t i = 0; i < idx.size(); ++i)
    x[i] = T(idx[i] == kUnused ? 0.0 : idx[i] < 0 ? u(-1 - idx[i]) : p_(idx[i]));
}

// ---- assembly --------------------------------------------------------------
template <class M> static void scatter(std::vector<Trip>& t, const IVec& dof, const M& k) {
  for (int i = 0; i < k.rows(); ++i) for (int j = 0; j < k.cols(); ++j)
    if (k(i, j) != 0.0) t.emplace_back(dof[i], dof[j], k(i, j));
}
static IVec tail_dofs(const IVec& idx, int n) {
  IVec d(n);
  for (int i = 0; i < n; ++i) d[i] = -1 - idx[idx.size() - n + i];
  return d;
}

void Model::residual(int lc, const Vec& u, Vec& r, SpMat* tangent) const {
  const int nE = int(d_.conn.size());
  r = -p_.segment(oc_[lc].F, n_dof());
  std::vector<Trip> t;
  for (int e = 0; e < nE; ++e) {
    const ElemFlags f = flags(e, lc);
    const IVec idx = elem_index(e, lc), dof = tail_dofs(idx, 12);
    std::vector<double> x; gather(idx, u, x);
    ElemOut<double> o; linked_element(x.data(), f, o);
    for (int i = 0; i < 12; ++i) r(dof[i]) += o.r(i);
    // the forces are the gradient of an energy, so K0 + Kg is their exact derivative
    if (tangent) scatter(t, dof, f.geometric ? Mat<double, 12, 12>(o.K0 + o.Kg) : o.K0);
  }
  for (size_t i = 0; i < d_.mass_node.size(); ++i) {
    const IVec idx = mass_index(int(i), lc), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; point_mass(x.data(), d_.load_stiffness, d_.cases[lc].geometric, d_.cases[lc].rotating, o);
    for (int k = 0; k < 6; ++k) r(dof[k]) += o.r(k);
    if (tangent) scatter(t, dof, d_.cases[lc].geometric ? Mat<double, 6, 6>(o.K + o.Kg) : o.K);
  }
  for (size_t i = 0; i < d_.matrix_node.size(); ++i) {
    const IVec idx = matrix_index(int(i)), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; node_matrix(x.data(), d_.cases[lc].geometric, o);
    for (int k = 0; k < 6; ++k) r(dof[k]) += o.r(k);
    if (tangent) scatter(t, dof, o.K);
  }
  for (size_t i = 0; i < d_.cases[lc].arm_node.size(); ++i) {
    const IVec idx = arm_index(int(i), lc), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; arm_force(x.data(), d_.load_stiffness, d_.cases[lc].geometric, o);
    for (int k = 0; k < 6; ++k) r(dof[k]) += o.r(k);
    if (tangent && d_.cases[lc].geometric) scatter(t, dof, o.Kg);
  }
  if (tangent) { tangent->resize(n_dof(), n_dof()); tangent->setFromTriplets(t.begin(), t.end()); }
}

void Model::matrices(int lc, const Vec& u, SpMat* K0, SpMat* Kg, SpMat* M, SpMat* Kel, SpMat* Ksup) const {
  std::vector<Trip> t0, tg, tm, te, ts;
  for (int e = 0; e < int(d_.conn.size()); ++e) {
    const IVec idx = elem_index(e, lc), dof = tail_dofs(idx, 12);
    std::vector<double> x; gather(idx, u, x);
    ElemOut<double> o; linked_element(x.data(), flags(e, lc), o);
    scatter(t0, dof, o.K0); scatter(tg, dof, o.Kg); scatter(tm, dof, o.M); scatter(te, dof, o.Kel);
    if (d_.use_foundation) scatter(ts, dof, o.K0 - o.Kel);
  }
  for (size_t i = 0; i < d_.mass_node.size(); ++i) {
    const IVec idx = mass_index(int(i), lc), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; point_mass(x.data(), d_.load_stiffness, d_.cases[lc].geometric, d_.cases[lc].rotating, o);
    scatter(tg, dof, o.Kg); scatter(tm, dof, o.M);
  }
  for (size_t i = 0; i < d_.matrix_node.size(); ++i) {
    const IVec idx = matrix_index(int(i)), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; node_matrix(x.data(), d_.cases[lc].geometric, o);
    scatter(t0, dof, o.K); scatter(tm, dof, o.M); scatter(ts, dof, o.K);
  }
  for (size_t i = 0; i < d_.cases[lc].arm_node.size(); ++i) {
    const IVec idx = arm_index(int(i), lc), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, u, x);
    NodeOut<double> o; arm_force(x.data(), d_.load_stiffness, d_.cases[lc].geometric, o);
    scatter(tg, dof, o.Kg);
  }
  auto fill = [&](SpMat* a, std::vector<Trip>& t) {
    if (a) { a->resize(n_dof(), n_dof()); a->setFromTriplets(t.begin(), t.end()); }
  };
  fill(K0, t0); fill(Kg, tg); fill(M, tm); fill(Kel, te); fill(Ksup, ts);
}

SpMat Model::reduce(const SpMat& a) const {
  std::vector<Trip> t;
  for (int c = 0; c < a.outerSize(); ++c)
    for (SpMat::InnerIterator it(a, c); it; ++it)
      if (to_free_[it.row()] >= 0 && to_free_[it.col()] >= 0)
        t.emplace_back(to_free_[it.row()], to_free_[it.col()], it.value());
  SpMat r(free_.size(), free_.size());
  r.setFromTriplets(t.begin(), t.end());
  return r;
}

SpMat Model::stiffness(int lc) const {
  if (!static_[lc].solved) throw std::runtime_error("solve the load case first");
  SpMat K, G;
  matrices(lc, static_[lc].u, &K, &G, nullptr, nullptr, nullptr);
  return d_.cases[lc].geometric ? SpMat(K + G) : K;
}
SpMat Model::mass_matrix(int lc) const {
  if (lc >= 0 && !static_[lc].solved) throw std::runtime_error("solve the load case first");
  SpMat M;
  matrices(std::max(lc, 0), lc < 0 ? Vec(Vec::Zero(n_dof())) : static_[lc].u, nullptr, nullptr, &M, nullptr, nullptr);
  return M;
}

// ---- static analysis -------------------------------------------------------
static bool positive_definite(const SpMat& a, Ldlt& f) {
  f.compute(a);
  if (f.info() != Eigen::Success) return false;
  const Vec dv = f.vectorD();
  const Vec pd = f.permutationP() * Vec(a.diagonal());
  for (int i = 0; i < dv.size(); ++i) if (!(dv(i) > 1e-13 * std::abs(pd(i)))) return false;
  return true;
}
static SpMat symmetric_part(const SpMat& a) { return SpMat(0.5 * (a + SpMat(a.transpose()))); }
static bool is_symmetric(const SpMat& a) {
  const SpMat s = a - SpMat(a.transpose());
  double m = 0, n = 0;
  for (int c = 0; c < s.outerSize(); ++c) for (SpMat::InnerIterator it(s, c); it; ++it) m = std::max(m, std::abs(it.value()));
  for (int c = 0; c < a.outerSize(); ++c) for (SpMat::InnerIterator it(a, c); it; ++it) n = std::max(n, std::abs(it.value()));
  return m <= 1e-12 * n;
}

const StaticState& Model::solve_static(int lc, double tol, int max_iter) {
  StaticState& s = static_.at(lc);
  if (s.solved) return s;
  s = StaticState();
  const int n = n_dof(), nf = int(free_.size());
  s.u = Vec::Zero(n);
  for (int i = 0; i < n; ++i) if (d_.fixed[i]) s.u(i) = p_(oc_[lc].disp + i);

  // Newton's method; when it fails, approach the full load in steps by removing a
  // shrinking share of the initial out-of-balance force.
  const Vec start = s.u;
  Vec r, r0; SpMat K;
  residual(lc, start, r0, nullptr);
  auto on_free = [&](const Vec& v) { Vec w(nf); for (int i = 0; i < nf; ++i) w(i) = v(free_[i]); return w; };
  const Vec f0 = on_free(r0);
  const double ref = f0.norm();
  auto newton = [&](double removed, double goal) {
    // Only round-off is left when the last step was negligible, or when two steps in a
    // row did not reduce a small residual (very stiff elements; one step can increase it).
    bool small_step = false;
    double best = 0;
    int stalled = 0;
    for (int it = 0; it <= max_iter; ++it) {
      residual(lc, s.u, r, &K);
      const Vec rf = on_free(r) - removed * f0;
      const double norm = rf.norm();
      s.residual = ref > 0 ? norm / ref : 0;
      if (!std::isfinite(norm) || s.residual > 1e8) return false;
      stalled = it > 0 && s.residual > 0.5 * best ? stalled + 1 : 0;
      if (ref == 0 || (it > 0 && (s.residual < goal || ((small_step || stalled > 1) && s.residual < 1e-6)))) return true;
      best = it ? std::min(best, s.residual) : s.residual;
      if (it == max_iter) return false;
      const SpMat Kf = reduce(K);
      Lu lu; lu.compute(Kf);
      if (lu.info() != Eigen::Success) return false;
      Vec du = lu.solve(-rf);
      du += lu.solve(-rf - Kf * du);  // one step of iterative refinement
      for (int i = 0; i < nf; ++i) s.u(free_[i]) += du(i);
      small_step = !d_.cases[lc].geometric || du.norm() <= 1e-9 * s.u.norm();
      ++s.iterations;
    }
    return false;
  };
  s.converged = newton(0, tol);
  for (int steps = 4; !s.converged && d_.cases[lc].geometric && steps <= 64; steps *= 4) {
    s.u = start;
    bool ok = true;
    for (int k = 1; k <= steps && ok; ++k) ok = newton(1 - double(k) / steps, k < steps ? 1e-6 : tol);
    s.converged = ok;
  }
  residual(lc, s.u, r, nullptr);

  const int nE = int(d_.conn.size()), ns = int(d_.stations.size());
  s.end_forces.resize(nE, 12);
  s.section_forces.resize(nE * ns, 6); s.section_disp.resize(nE * ns, 6);
  for (int e = 0; e < nE; ++e) {
    ElemFlags f = flags(e, lc); f.stations = &d_.stations;
    std::vector<double> x; gather(elem_index(e, lc), s.u, x);
    ElemOut<double> o; linked_element(x.data(), f, o);
    s.end_forces.row(e) = o.Q.transpose();
    for (int k = 0; k < ns; ++k) {
      s.section_forces.row(e * ns + k) = o.sF[k].transpose();
      s.section_disp.row(e * ns + k) = o.sD[k].transpose();
    }
  }
  s.reactions = Vec::Zero(n);
  for (int i = 0; i < n; ++i) if (d_.fixed[i]) s.reactions(i) = r(i);
  for (size_t i = 0; i < d_.matrix_node.size(); ++i) {
    const IVec idx = matrix_index(int(i)), dof = tail_dofs(idx, 6);
    std::vector<double> x; gather(idx, s.u, x);
    NodeOut<double> o; node_matrix(x.data(), d_.cases[lc].geometric, o);
    for (int k = 0; k < 6; ++k) s.reactions(dof[k]) -= o.r(k);
  }
  s.solved = true;
  Ldlt chol;
  s.stable = nf == 0 || positive_definite(symmetric_part(reduce(stiffness(lc))), chol);
  return s;
}

// ---- eigenvalue analysis ---------------------------------------------------
namespace {

// Largest eigenvalues theta of  A^-1 B x = theta x  by block Krylov projection
// with full reorthogonalisation in the inner product of the SPD matrix S.
// For vibration S = M: unlike S = K it does not amplify round-off by cond(K).
// Blocks of eight catch repeated eigenvalues (up to six for a free body).
struct Pencil {
  const SpMat &A, &B, &S;
  bool symmetric;
  std::function<Matd(const Matd&)> solve;
};

bool block_krylov(const Pencil& p, int want, Vec& theta, Matd& X, int& n_complex) {
  const int n = int(p.A.rows()), b = std::min(8, n);
  want = std::min(want, n);
  const int maxdim = std::min(n, std::max(8 * b, 3 * want + 6 * b));
  Matd V(n, maxdim), SV(n, maxdim), W(n, maxdim);
  std::mt19937 gen(12345);
  std::normal_distribution<double> nd;
  Matd next(n, b);
  for (int j = 0; j < b; ++j) for (int i = 0; i < n; ++i) next(i, j) = nd(gen);
  next = p.solve(p.B * next);

  int m = 0;
  double previous = 1e300;
  for (int restart = 0; restart < 40; ++restart) {
    bool exhausted = false;
    while (true) {
      // orthonormalise the new block, dropping dependent directions
      int added = 0;
      for (int j = 0; j < next.cols() && m + added < maxdim; ++j) {
        Vec v = next.col(j);
        const double n0 = std::sqrt(std::abs(v.dot(p.S * v)));
        if (!(n0 > 0)) continue;
        v /= n0;
        double nv = 1;
        for (int pass = 0; pass < 3; ++pass) {
          v -= V.leftCols(m + added) * (SV.leftCols(m + added).transpose() * v);
          nv = std::sqrt(std::abs(v.dot(p.S * v)));
          if (pass == 0 && nv < 1e-11) break;
          v /= nv;
        }
        if (nv < 1e-11) continue;
        V.col(m + added) = v; SV.col(m + added) = p.S * v; ++added;
      }
      if (added == 0) { exhausted = true; }
      else {
        W.middleCols(m, added) = p.solve(p.B * V.middleCols(m, added));
        next = W.middleCols(m, added);
        m += added;
      }
      if (m < std::min(n, want + b) && !exhausted) continue;

      Matd T = SV.leftCols(m).transpose() * W.leftCols(m);
      Matd Y; Vec th;
      n_complex = 0;
      if (p.symmetric) {
        Eigen::SelfAdjointEigenSolver<Matd> es(0.5 * (T + T.transpose()));
        th = es.eigenvalues().reverse(); Y = es.eigenvectors().rowwise().reverse();
      } else {
        Eigen::EigenSolver<Matd> es(T);
        std::vector<int> id;
        const double big = es.eigenvalues().cwiseAbs().maxCoeff();
        for (int i = 0; i < m; ++i) {
          const auto z = es.eigenvalues()(i);
          if (std::abs(z.imag()) <= 1e-9 * std::abs(z)) id.push_back(i);
          else if (z.imag() > 0 && std::abs(z) > 1e-9 * big) ++n_complex;
        }
        std::sort(id.begin(), id.end(), [&](int a, int c) { return es.eigenvalues()(a).real() > es.eigenvalues()(c).real(); });
        th.resize(id.size()); Y.resize(m, id.size());
        for (size_t k = 0; k < id.size(); ++k) { th(k) = es.eigenvalues()(id[k]).real(); Y.col(k) = es.eigenvectors().col(id[k]).real(); }
      }
      const int k = std::min<int>(want, int(th.size()));
      const Matd X1 = V.leftCols(m) * Y.leftCols(k);
      const Matd R = W.leftCols(m) * Y.leftCols(k) - X1 * th.head(k).asDiagonal();
      const double top = th.cwiseAbs().maxCoeff();
      double worst = 0;
      for (int i = 0; i < k; ++i) {
        const double res = std::sqrt(std::abs(R.col(i).dot(p.S * R.col(i))));
        worst = std::max(worst, res / std::max(std::abs(th(i)), 1e-10 * top));
      }
      // The floor set by round-off depends on the conditioning of A, so stop when
      // the residual is small and no longer improving rather than at a fixed value.
      const bool ok = worst < 1e-13 || (worst < 1e-6 && worst > 0.3 * previous);
      previous = worst;
      if (ok || exhausted || m == n) { theta = th.head(k); X = X1; return true; }
      if (m + b > maxdim && maxdim < n) {  // with room for the whole space, run until it is exhausted
        // Thick restart: keep the leading Ritz vectors.  The new direction is the
        // part of the last block outside the whole old basis, so that the
        // compressed basis is still a Krylov space.
        const int keep = std::min<int>(int(th.size()), std::min(maxdim - 2 * b, want + b));
        for (int pass = 0; pass < 2; ++pass) next -= V.leftCols(m) * Matd(SV.leftCols(m).transpose() * next);
        const Matd Q = V.leftCols(m) * Y.leftCols(keep);
        m = 0;
        for (int j = 0; j < keep; ++j) {
          Vec v = Q.col(j);
          double nv = 1;
          for (int pass = 0; pass < 2; ++pass) {
            v -= V.leftCols(m) * (SV.leftCols(m).transpose() * v);
            nv = std::sqrt(std::abs(v.dot(p.S * v)));
            if (nv < 1e-11) break;
            v /= nv;
          }
          if (nv < 1e-11) continue;
          V.col(m) = v; SV.col(m) = p.S * v; ++m;
        }
        W.leftCols(m) = p.solve(p.B * V.leftCols(m));
        break;
      }
    }
  }
  return false;
}

// Real eigenpairs of A^-1 B and A^-T B^T with the largest eigenvalues, by dense QR.
void dense_nonsymmetric(const Matd& C, const Matd& D, int want, Vec& th, Matd& X, Matd& Y, int& n_complex) {
  n_complex = 0;
  auto real_pairs = [&](const Matd& T, Vec& t, Matd& Z, int& nc) {
    Eigen::EigenSolver<Matd> es(T);
    if (es.info() != Eigen::Success) throw std::runtime_error("the non-symmetric eigenvalue iteration did not converge");
    std::vector<int> id;
    const double big = es.eigenvalues().cwiseAbs().maxCoeff();
    for (int i = 0; i < T.rows(); ++i) {
      const auto z = es.eigenvalues()(i);
      if (std::abs(z.imag()) <= 1e-9 * std::abs(z)) id.push_back(i);
      else if (z.imag() > 0 && std::abs(z) > 1e-9 * big) ++nc;
    }
    std::sort(id.begin(), id.end(), [&](int a, int c) { return es.eigenvalues()(a).real() > es.eigenvalues()(c).real(); });
    const int k = std::min<int>(want, int(id.size()));
    t.resize(k); Z.resize(T.rows(), k);
    for (int i = 0; i < k; ++i) { t(i) = es.eigenvalues()(id[i]).real(); Z.col(i) = es.eigenvectors().col(id[i]).real(); }
  };
  Vec tl; int nd = 0;
  real_pairs(C, th, X, n_complex);
  real_pairs(D, tl, Y, nd);
}

int count_negative(const SpMat& a) {
  Ldlt f; f.compute(a);
  if (f.info() != Eigen::Success) return -1;
  return int((f.vectorD().array() < 0).count());
}

}  // namespace

// Modes:     K x = lam M x, lowest lam.   Buckling: K x = lam B x, smallest positive lam.
void Model::eigen(const SpMat& K, const SpMat& B, bool modal, int n_req, double group_rtol, EigenState& st) {
  const int n = int(K.rows());
  if (n == 0) throw std::runtime_error("the model has no free degrees of freedom");
  st.n_requested = std::min(n_req, n);
  st.symmetric = is_symmetric(K) && is_symmetric(B);
  const SpMat Ks = st.symmetric ? symmetric_part(K) : K, Bs = st.symmetric ? symmetric_part(B) : B;
  const int want = std::min(n, st.n_requested + 6);

  Ldlt chol;
  double s = 0;
  const SpMat Ksym = symmetric_part(Ks);
  auto find_shift = [&](double s0) {
    s = s0;
    for (int i = 0; i < 80; ++i) {
      const SpMat A = s == 0 ? Ksym : SpMat(Ksym + s * Bs);
      if (positive_definite(A, chol)) return true;
      if (s == 0) {
        double r = 0;
        for (int k = 0; k < n; ++k) if (Bs.coeff(k, k) > 0) r = std::max(r, std::abs(Ksym.coeff(k, k) / Bs.coeff(k, k)));
        s = 1e-14 * r;
      } else s *= 10;
      if (!(s > 0)) return false;
    }
    return false;
  };
  if (!modal) {
    if (!positive_definite(Ksym, chol)) throw std::runtime_error("buckling analysis needs a stable unloaded structure");
  } else if (!find_shift(0)) throw std::runtime_error("no shift makes the stiffness matrix positive definite");

  Ldlt mass_check;
  const SpMat Bsym = symmetric_part(Bs);
  const bool mass_metric = modal && positive_definite(Bsym, mass_check);
  Vec th; Matd X, Y;
  auto run = [&]() {
    const SpMat A = s == 0 ? Ks : SpMat(Ks + s * Bs);
    const SpMat S = mass_metric ? Bsym : s == 0 ? Ksym : SpMat(Ksym + s * Bs);
    int nc = 0;
    if (st.symmetric) {
      Pencil p{A, Bs, S, true, [&](const Matd& r) { Matd x = chol.solve(r); x += chol.solve(r - A * x); return x; }};
      if (!block_krylov(p, want, th, X, nc)) {
        Eigen::GeneralizedSelfAdjointEigenSolver<Matd> es(Matd{Bs}, Matd{A});
        th = es.eigenvalues().reverse().head(want); X = es.eigenvectors().rowwise().reverse().leftCols(want);
      }
      Y = X;
    } else {
      Lu lu; lu.compute(A);
      const SpMat At = A.transpose(), Bt = Bs.transpose();
      Lu lut; lut.compute(At);
      Pencil p{A, Bs, S, false, [&](const Matd& r) { return Matd(lu.solve(r)); }};
      Pencil q{At, Bt, S, false, [&](const Matd& r) { return Matd(lut.solve(r)); }};
      Vec tl; int nd = 0;
      const bool ok = block_krylov(p, want, th, X, nc) && block_krylov(q, want, tl, Y, nd) &&
                      th.size() == tl.size() && (th - tl).cwiseAbs().maxCoeff() <= 1e-6 * th.cwiseAbs().maxCoeff();
      if (!ok) dense_nonsymmetric(Matd(lu.solve(Matd(Bs))), Matd(lut.solve(Matd(Bt))), want, th, X, Y, nc);
      const int k = std::min(X.cols(), Y.cols());
      th.conservativeResize(k); X.conservativeResize(Eigen::NoChange, k); Y.conservativeResize(Eigen::NoChange, k);
      st.n_complex = nc;
    }
  };
  run();
  if (modal && s > 0) {  // re-shift to the scale of the first elastic mode
    double top = 0;
    for (int i = 0; i < th.size(); ++i) if (th(i) > 0) top = std::max(top, 1 / th(i) - s);
    double el = top;
    for (int i = 0; i < th.size(); ++i) if (th(i) > 0) { const double l = 1 / th(i) - s; if (l > 1e-7 * top) el = std::min(el, l); }
    if (el > s && find_shift(el)) run();
  }
  st.shift = s;

  // collect, sorted by eigenvalue
  std::vector<int> id;
  for (int i = 0; i < th.size(); ++i) if (th(i) > 1e-300) id.push_back(i);
  Vec lam(id.size());
  for (size_t k = 0; k < id.size(); ++k) lam(k) = 1 / th(id[k]) - s;
  std::vector<int> ord(id.size());
  for (size_t k = 0; k < ord.size(); ++k) ord[k] = int(k);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return lam(a) < lam(b); });

  const int have = int(ord.size());
  if (have == 0) { st.lam.resize(0); st.phi.resize(n_dof(), 0); st.psi = st.phi; st.residual.resize(0); st.n_requested = 0; st.count_ok = true; st.solved = true; return; }
  st.n_requested = std::min(st.n_requested, have);
  const double big = std::abs(lam(ord[have - 1]));
  auto same = [&](double a, double b) {
    if (std::max(std::abs(a), std::abs(b)) < 1e-8 * big) return true;  // rigid-body modes
    return std::abs(a - b) <= group_rtol * std::max(std::abs(a), std::abs(b));
  };
  std::vector<int> group(have, 0);
  for (int k = 1; k < have; ++k) group[k] = group[k - 1] + (same(lam(ord[k]), lam(ord[k - 1])) ? 0 : 1);
  int keep = st.n_requested;
  while (keep < have && group[keep] == group[keep - 1]) ++keep;

  st.lam.resize(keep); st.residual.resize(keep); st.group.assign(group.begin(), group.begin() + keep);
  st.phi = Matd::Zero(n_dof(), keep); st.psi = st.phi;
  for (int k = 0; k < keep; ++k) {
    const int j = id[ord[k]];
    Vec x = X.col(j), y = Y.col(j);
    x /= std::sqrt(std::abs(x.dot(Bs * x)));
    if (!st.symmetric) y /= y.dot(Bs * x); else y = x;
    st.lam(k) = lam(ord[k]);
    const Vec kx = Ks * x, rr = kx - st.lam(k) * (Bs * x);
    st.residual(k) = rr.norm() / std::max(kx.norm(), 1e-300);
    for (int i = 0; i < n; ++i) { st.phi(free_[i], k) = x(i); st.psi(free_[i], k) = y(i); }
  }

  if (!st.symmetric)  // left and right vectors of a repeated eigenvalue must be made biorthogonal
    for (int a = 0; a < keep;) {
      int b = a + 1;
      while (b < keep && st.group[b] == st.group[a]) ++b;
      if (b - a > 1) {
        Matd P(n, b - a), Q(n, b - a);
        for (int i = 0; i < n; ++i) { P.row(i) = st.phi.row(free_[i]).segment(a, b - a); Q.row(i) = st.psi.row(free_[i]).segment(a, b - a); }
        const Matd C = Q.transpose() * (Bs * P);
        const Eigen::FullPivLU<Matd> lu(C);
        if (lu.isInvertible()) {
          const Matd Z = Q * lu.inverse().transpose();
          for (int i = 0; i < n; ++i) st.psi.row(free_[i]).segment(a, b - a) = Z.row(i);
        }
      }
      a = b;
    }

  // independent check that nothing below the window was missed
  st.count_ok = true;
  if (modal && st.symmetric && have > keep) {
    int cut = keep; double best = -1;
    for (int k = keep; k < have; ++k) {
      const double gap = lam(ord[k]) - lam(ord[k - 1]);
      if (gap > best && k <= keep + 2) { best = gap; cut = k; }
    }
    const double sig = 0.5 * (lam(ord[cut]) + lam(ord[cut - 1]));
    st.count_ok = count_negative(SpMat(Ks - sig * Bs)) == cut;
  }
  st.solved = true;
}

// Within a repeated group any rotation of the vectors is a valid answer.  Pick
// the one that separates motion along dir1, dir2 and the axis, then fix signs.
void Model::align_groups(EigenState& st, const SpMat& M) const {
  const int nN = d_.n_nodes, nm = int(st.lam.size());
  const double w[6] = {1.0, 2.0, 3.0, 2.3, 1.3, 4.0};
  for (int a = 0; a < nm;) {
    int b = a + 1;
    while (b < nm && st.group[b] == st.group[a]) ++b;
    if (b - a > 1) {
      const int c = b - a;
      Matd C = Matd::Zero(c, c);
      for (int i = 0; i < nN; ++i) for (int h = 0; h < 2; ++h) {
        double m = 0; for (int k = 0; k < 3; ++k) m += M.coeff(6 * i + 3 * h + k, 6 * i + 3 * h + k) / 3;
        const Matd q = axes_ * st.phi.block(6 * i + 3 * h, a, 3, c);
        for (int k = 0; k < 3; ++k) C += (m * w[3 * h + k]) * q.row(k).transpose() * q.row(k);
      }
      Eigen::SelfAdjointEigenSolver<Matd> es(C);
      const Matd Q = es.eigenvectors();
      st.phi.middleCols(a, c) = Matd(st.phi.middleCols(a, c) * Q);
      st.psi.middleCols(a, c) = Matd(st.psi.middleCols(a, c) * Q);
      const Vec l = st.lam.segment(a, c);
      for (int k = 0; k < c; ++k) st.lam(a + k) = (Q.col(k).array().square() * l.array()).sum();
    }
    a = b;
  }
  for (int k = 0; k < nm; ++k) {
    double best = 0, val = 1;
    for (int h = 0; h < 2 && best == 0; ++h)
      for (int i = 0; i < nN; ++i) for (int c = 0; c < 3; ++c) {
        const double x = st.phi(6 * i + 3 * h + c, k);
        if (std::abs(x) > best * (1 + 1e-6)) { best = std::abs(x); val = x; }
      }
    if (val < 0) { st.phi.col(k) *= -1; st.psi.col(k) *= -1; }
  }
}

const EigenState& Model::solve_modes(int lc, int n_modes, double group_rtol) {
  solve_static(lc);
  if (modes_.solved && modes_.load_case == lc && modes_wanted_ == n_modes && modes_rtol_ == group_rtol) return modes_;
  modes_wanted_ = n_modes; modes_rtol_ = group_rtol;
  modes_ = EigenState(); modes_.load_case = lc;
  const SpMat K = stiffness(lc), M = mass_matrix(lc);
  eigen(reduce(K), reduce(M), true, n_modes, group_rtol, modes_);
  align_groups(modes_, M);
  return modes_;
}

const EigenState& Model::solve_buckling(int lc, int n_modes) {
  if (d_.cases[lc].geometric) throw std::invalid_argument("linear buckling needs a load case with geometric = false");
  solve_static(lc);
  buckling_ = EigenState(); buckling_.load_case = lc;
  SpMat K, G, M;
  matrices(lc, static_[lc].u, &K, &G, &M, nullptr, nullptr);
  eigen(reduce(K), reduce(SpMat(-G)), false, n_modes, 1e-6, buckling_);
  align_groups(buckling_, M);
  return buckling_;
}

// ---- mode description ------------------------------------------------------
Matd Model::rigid_mass_matrix() const {
  const SpMat M = mass_matrix();
  Matd R = Matd::Zero(n_dof(), 6);
  for (int i = 0; i < d_.n_nodes; ++i) {
    const Eigen::Vector3d x = p_.segment<3>(o_.xyz + 3 * i);
    R.block<3, 3>(6 * i, 0).setIdentity(); R.block<3, 3>(6 * i + 3, 3).setIdentity();
    R.block<3, 3>(6 * i, 3) = -skew(Mat<double, 3, 1>(x));
  }
  return R.transpose() * (M * R);
}

ModalInfo Model::modal_info() const {
  if (!modes_.solved) throw std::runtime_error("solve for modes first");
  const int nm = int(modes_.lam.size()), nN = d_.n_nodes, lc = modes_.load_case;
  SpMat K0, M, Kel, Ksup;
  matrices(lc, static_[lc].u, &K0, nullptr, &M, &Kel, &Ksup);
  ModalInfo info;
  info.energy = Matd::Zero(nm, 6); info.rigid = Matd::Zero(nm, 6); info.elastic = Vec::Zero(nm);

  // rigid-body basis about the centre of mass, in the mode-naming axes
  const Matd Mo = rigid_mass_matrix();
  const double m = Mo.block<3, 3>(0, 0).trace() / 3;
  Eigen::Vector3d cg(Mo(1, 5), Mo(2, 3), Mo(0, 4));
  cg = 0.5 * (cg + Eigen::Vector3d(-Mo(2, 4), -Mo(0, 5), -Mo(1, 3))) / m;
  Matd R = Matd::Zero(n_dof(), 6);
  for (int i = 0; i < nN; ++i) {
    Eigen::Vector3d x = p_.segment<3>(o_.xyz + 3 * i) - cg;
    if (d_.cases[lc].geometric) x += static_[lc].u.segment<3>(6 * i);
    R.block<3, 3>(6 * i, 0) = axes_.transpose();
    R.block<3, 3>(6 * i + 3, 3) = axes_.transpose();
    R.block<3, 3>(6 * i, 3) = -skew(Mat<double, 3, 1>(x)) * axes_.transpose();
    if (d_.cases[lc].geometric) {  // rotation-vector rates for a spin about the node axes
      const Mat<double, 3, 3> S = skew(Mat<double, 3, 1>(static_[lc].u.segment<3>(6 * i + 3)));
      R.block<3, 3>(6 * i + 3, 3) += (S * S / 12 - 0.5 * S) * axes_.transpose();
    }
  }
  const Matd MR = M * R, Mr = R.transpose() * MR;
  Eigen::LDLT<Matd> mr(Mr);
  for (int k = 0; k < nm; ++k) {
    const Vec x = modes_.phi.col(k), mx = M * x;
    for (int i = 0; i < nN; ++i) for (int h = 0; h < 2; ++h) {
      const Eigen::Vector3d a = axes_ * x.segment<3>(6 * i + 3 * h), b = axes_ * mx.segment<3>(6 * i + 3 * h);
      for (int c = 0; c < 3; ++c) info.energy(k, 3 * h + c) += a(c) * b(c);
    }
    const Vec q = mr.solve(MR.transpose() * x), f = Mr * q;
    info.rigid.row(k) = (q.array() * f.array()).matrix().transpose();
    const Vec y = x - R * q;  // rigid motion of a deflected beam is not free of linear strain
    const double el = y.dot(Kel * y), sup = std::abs(x.dot(Ksup * x));
    const double big = modes_.lam.cwiseAbs().maxCoeff();
    info.elastic(k) = std::abs(modes_.lam(k)) < 1e-8 * big ? 0.0 : el / std::max(el + sup, 1e-300);
  }
  return info;
}

Vec Model::mass_properties() const {
  Vec v = Vec::Zero(4);
  const Vec u = Vec::Zero(n_dof());
  for (int e = 0; e < int(d_.conn.size()); ++e) {
    std::vector<double> x; gather(elem_index(e, 0), u, x);
    ElemOut<double> o; linked_element(x.data(), flags(e, 0), o);
    v(0) += o.mass; v.tail<3>() += o.moment;
  }
  for (size_t i = 0; i < d_.mass_node.size(); ++i) {
    std::vector<double> x; gather(mass_index(int(i), 0), u, x);
    NodeOut<double> o; point_mass(x.data(), false, false, false, o);
    v(0) += o.mass; v.tail<3>() += o.moment;
  }
  return v;
}

// ---- derivatives -----------------------------------------------------------
// Local derivative storage: columns are the active kernel inputs.
struct Local {
  IVec dofs, cols;               // cols >= 0: parameter column; < 0: -1-dof
  Matd r, Q, sF, sD, mass;
  std::vector<Matd> G, H;        // per mode: d(A phi - lam B phi), d(B phi)
};

// The equations at the solution, whose derivatives and factors serve any number of products.
struct Linearization::Data {
  bool u, re, ef, sf, sd, m, lam, phi, cp, buck, need_state;
  int n, nE, ns, na, n_out = 0;
  size_t first_matrix = 0;       // kernels from here on are node matrices
  std::vector<Local> loc;
  IVec free, F, disp;            // F, disp: column of the nodal forces and prescribed displacements, or -1
  std::vector<char> fixed;
  SpMat KT, Kf;                  // tangent stiffness, and that of the free degrees of freedom
  Lu lu;
  EigenState es;
  struct Bordered { IVec group; double sc = 1; SpMat S; Lu lu; };
  std::vector<std::unique_ptr<Bordered>> mode;  // for the derivatives of eigenvectors
};

JacMap Model::jacobian(const std::vector<std::string>& outputs, int lc, const IVec& cols) {
  return linearize(outputs, lc, cols).product(nullptr);
}

Linearization Model::linearize(const std::vector<std::string>& outputs, int lc, const IVec& cols) {
  auto has = [&](const char* s) { return std::find(outputs.begin(), outputs.end(), s) != outputs.end(); };
  const bool w_u = has("u"), w_re = has("reactions"), w_ef = has("end_forces"), w_sf = has("section_forces"),
             w_sd = has("section_disp"), w_m = has("mass"), w_lam = has("lam"), w_phi = has("phi"),
             w_cp = has("mode_coupling"), w_b = has("lam_buckling");
  const bool w_modal = w_lam || w_phi || w_cp;
  if (w_modal && (!modes_.solved || modes_.load_case != lc)) throw std::runtime_error("solve for modes of this load case first");
  if (w_b && (!buckling_.solved || buckling_.load_case != lc)) throw std::runtime_error("solve for buckling of this load case first");
  if (w_modal && w_b) throw std::invalid_argument("request modal and buckling derivatives separately");
  const bool geo = d_.cases[lc].geometric;
  const bool need_state = w_u || w_re || w_ef || w_sf || w_sd || w_b || (w_modal && geo);
  const EigenState* es = w_modal ? &modes_ : w_b ? &buckling_ : nullptr;

  const StaticState& st = solve_static(lc);
  if (need_state && !st.converged) throw std::runtime_error("the static solution did not converge");
  const int n = n_dof(), nf = int(free_.size()), na = int(cols.size()), nE = int(d_.conn.size());
  const int ns = int(d_.stations.size());
  IVec colmap(p_.size(), -1);
  for (int j = 0; j < na; ++j) colmap[cols[j]] = j;

  // 1. differentiate every kernel with respect to its own inputs
  auto lanes_of = [&](const IVec& idx) {
    IVec l;
    for (size_t i = 0; i < idx.size(); ++i) {
      if (idx[i] == kUnused) continue;
      if (idx[i] < 0 ? need_state : colmap[idx[i]] >= 0) l.push_back(int(i));
    }
    return l;
  };
  auto data = std::make_shared<Linearization::Data>();
  std::vector<Local>& loc = data->loc;
  loc.reserve(nE + d_.mass_node.size() + d_.matrix_node.size() + d_.cases[lc].arm_node.size());
  const int nmode = es ? int(es->lam.size()) : 0;

  auto begin = [&](const IVec& idx, const IVec& lanes, int nd) -> Local& {
    loc.emplace_back(); Local& L = loc.back();
    L.dofs = tail_dofs(idx, nd);
    for (int i : lanes) L.cols.push_back(idx[i] < 0 ? idx[i] : colmap[idx[i]]);
    L.r = Matd::Zero(nd, lanes.size());
    if (w_m) L.mass = Matd::Zero(4, lanes.size());
    L.G.assign(nmode, Matd::Zero(nd, lanes.size())); L.H = L.G;
    return L;
  };
  auto run = [&](const IVec& idx, const IVec& lanes, auto&& eval) {
    std::vector<D12> x;
    for (size_t at = 0; at < lanes.size(); at += kLanes) {
      gather(idx, st.u, x);
      const int w = int(std::min<size_t>(kLanes, lanes.size() - at));
      for (int k = 0; k < w; ++k) x[lanes[at + k]].d[k] = 1.0;
      eval(x, int(at), w);
    }
  };
  // contribution of dA, dB (one lane) to the mode derivative terms
  auto modes_term = [&](Local& L, int col, auto&& dA, auto&& dB) {
    const int nd = int(L.dofs.size());
    for (int k = 0; k < nmode; ++k) {
      Vec ph(nd); for (int i = 0; i < nd; ++i) ph(i) = es->phi(L.dofs[i], k);
      const Vec b = dB * ph;
      L.G[k].col(col) = dA * ph - es->lam(k) * b;
      L.H[k].col(col) = b;
    }
  };

  for (int e = 0; e < nE; ++e) {
    const IVec idx = elem_index(e, lc), lanes = lanes_of(idx);
    Local& L = begin(idx, lanes, 12);
    if (w_ef) L.Q = Matd::Zero(12, lanes.size());
    if (w_sf) L.sF = Matd::Zero(6 * ns, lanes.size());
    if (w_sd) L.sD = Matd::Zero(6 * ns, lanes.size());
    ElemFlags f = flags(e, lc);
    if (w_sf || w_sd) f.stations = &d_.stations;
    run(idx, lanes, [&](std::vector<D12>& x, int at, int w) {
      ElemOut<D12> o; linked_element(x.data(), f, o);
      for (int k = 0; k < w; ++k) {
        const int c = at + k;
        for (int i = 0; i < 12; ++i) { L.r(i, c) = o.r(i).d[k]; if (w_ef) L.Q(i, c) = o.Q(i).d[k]; }
        for (int s = 0; s < ns; ++s) for (int i = 0; i < 6; ++i) {
          if (w_sf) L.sF(6 * s + i, c) = o.sF[s](i).d[k];
          if (w_sd) L.sD(6 * s + i, c) = o.sD[s](i).d[k];
        }
        if (w_m) { L.mass(0, c) = o.mass.d[k]; for (int i = 0; i < 3; ++i) L.mass(1 + i, c) = o.moment(i).d[k]; }
        if (es) {
          Mat<double, 12, 12> A, B;
          for (int i = 0; i < 12; ++i) for (int j = 0; j < 12; ++j) {
            A(i, j) = o.K0(i, j).d[k] + (w_modal && geo ? o.Kg(i, j).d[k] : 0.0);
            B(i, j) = w_modal ? o.M(i, j).d[k] : -o.Kg(i, j).d[k];
          }
          modes_term(L, c, A, B);
        }
      }
    });
  }
  auto node_lanes = [&](const IVec& idx, auto&& kernel, bool has_mass) {
    const IVec lanes = lanes_of(idx);
    Local& L = begin(idx, lanes, 6);
    run(idx, lanes, [&](std::vector<D12>& x, int at, int w) {
      NodeOut<D12> o; kernel(x.data(), o);
      for (int k = 0; k < w; ++k) {
        const int c = at + k;
        for (int i = 0; i < 6; ++i) L.r(i, c) = o.r(i).d[k];
        if (w_m && has_mass) { L.mass(0, c) = o.mass.d[k]; for (int i = 0; i < 3; ++i) L.mass(1 + i, c) = o.moment(i).d[k]; }
        if (es) {
          Mat<double, 6, 6> A, B;
          for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) {
            A(i, j) = o.K(i, j).d[k] + (w_modal && geo ? o.Kg(i, j).d[k] : 0.0);
            B(i, j) = w_modal ? o.M(i, j).d[k] : -o.Kg(i, j).d[k];
          }
          modes_term(L, c, A, B);
        }
      }
    });
  };
  for (size_t i = 0; i < d_.mass_node.size(); ++i)
    node_lanes(mass_index(int(i), lc), [&](const D12* x, NodeOut<D12>& o) { point_mass(x, d_.load_stiffness, d_.cases[lc].geometric, d_.cases[lc].rotating, o); }, true);
  for (size_t i = 0; i < d_.cases[lc].arm_node.size(); ++i)
    node_lanes(arm_index(int(i), lc), [&](const D12* x, NodeOut<D12>& o) { arm_force(x, d_.load_stiffness, d_.cases[lc].geometric, o); }, false);
  const size_t first_matrix = loc.size();
  for (size_t i = 0; i < d_.matrix_node.size(); ++i)
    node_lanes(matrix_index(int(i)), [&](const D12* x, NodeOut<D12>& o) { node_matrix(x, d_.cases[lc].geometric, o); }, false);

  // 2. factors for the derivatives of the displacements and of the eigenvectors
  Linearization::Data& D = *data;
  D.u = w_u; D.re = w_re; D.ef = w_ef; D.sf = w_sf; D.sd = w_sd; D.m = w_m; D.lam = w_lam; D.phi = w_phi; D.cp = w_cp; D.buck = w_b;
  D.need_state = need_state; D.n = n; D.nE = nE; D.ns = ns; D.na = na; D.first_matrix = first_matrix;
  D.free = free_; D.fixed = d_.fixed;
  D.F.resize(n); D.disp.resize(n);
  for (int i = 0; i < n; ++i) { D.F[i] = colmap[oc_[lc].F + i]; D.disp[i] = colmap[oc_[lc].disp + i]; }
  if (need_state) {
    std::vector<Trip> t;
    for (const Local& L : loc)
      for (int j = 0; j < L.r.cols(); ++j) if (L.cols[j] < 0) for (int i = 0; i < L.r.rows(); ++i)
        if (L.r(i, j) != 0.0) t.emplace_back(L.dofs[i], -1 - L.cols[j], L.r(i, j));
    D.KT.resize(n, n); D.KT.setFromTriplets(t.begin(), t.end());
    D.Kf = reduce(D.KT);
    D.lu.compute(D.Kf);
    if (D.lu.info() != Eigen::Success) throw std::runtime_error("singular tangent stiffness");
  }
  if (es) { D.es = *es; D.n_out = es->n_requested; }
  if (w_phi) {
    const SpMat Af = reduce(stiffness(lc)), Bf = reduce(mass_matrix(lc));
    for (int k = 0; k < D.n_out; ++k) {
      // bordered system: removes the null space of (K - lam M)
      D.mode.push_back(std::make_unique<Linearization::Data::Bordered>());
      auto& b = *D.mode.back();
      for (int j = 0; j < nmode; ++j) if (es->group[j] == es->group[k]) b.group.push_back(j);
      const int c = int(b.group.size());
      std::vector<Trip> t;
      const SpMat A = Af - es->lam(k) * Bf;
      double scale = 0;
      for (int o = 0; o < A.outerSize(); ++o) for (SpMat::InnerIterator it(A, o); it; ++it) { t.emplace_back(it.row(), it.col(), it.value()); scale = std::max(scale, std::abs(it.value())); }
      Matd P(nf, c);
      for (int j = 0; j < c; ++j) for (int i = 0; i < nf; ++i) P(i, j) = es->phi(free_[i], b.group[j]);
      const Matd BP = Bf * P;
      b.sc = scale / BP.cwiseAbs().maxCoeff();
      for (int j = 0; j < c; ++j) for (int i = 0; i < nf; ++i) if (BP(i, j) != 0.0) {
        t.emplace_back(i, nf + j, -b.sc * BP(i, j)); t.emplace_back(nf + j, i, -b.sc * BP(i, j));
      }
      b.S.resize(nf + c, nf + c); b.S.setFromTriplets(t.begin(), t.end());
      b.lu.compute(b.S);
      if (b.lu.info() != Eigen::Success) throw std::runtime_error("singular eigenvector derivative system");
    }
  }
  return Linearization(data);
}

int Linearization::n_cols() const { return d_->na; }

// Without a seed the directions are the parameters themselves, whose sparsity saves most of the products.
JacMap Linearization::product(const Matd* seed) const {
  const Data& D = *d_;
  if (seed && seed->rows() != D.na) throw std::invalid_argument("the seed needs a row for each parameter");
  const int n = D.n, nf = int(D.free.size()), nE = D.nE, ns = D.ns, na = seed ? int(seed->cols()) : D.na;
  Matd dU;
  std::vector<Matd> dx(seed ? D.loc.size() : 0);  // change of the inputs of each kernel
  auto apply = [&](size_t l, const Matd& J, auto&& row) {  // J (local) -> dense total rows
    const Local& L = D.loc[l];
    if (seed) {
      const Matd y = J * dx[l];
      for (int i = 0; i < y.rows(); ++i) row(i) += y.row(i);
      return;
    }
    for (int j = 0; j < J.cols(); ++j) {
      if (L.cols[j] >= 0) { for (int i = 0; i < J.rows(); ++i) row(i)(L.cols[j]) += J(i, j); }
      else if (dU.size()) for (int i = 0; i < J.rows(); ++i) if (J(i, j) != 0.0) row(i) += J(i, j) * dU.row(-1 - L.cols[j]);
    }
  };
  auto parameter = [&](Matd& J, int i, int col, double v) {  // J.row(i) += v * d parameter
    if (col < 0) return;
    if (seed) J.row(i) += v * seed->row(col); else J(i, col) += v;
  };
  for (size_t l = 0; l < dx.size(); ++l) {
    const Local& L = D.loc[l];
    dx[l] = Matd::Zero(L.cols.size(), na);
    for (size_t j = 0; j < L.cols.size(); ++j) if (L.cols[j] >= 0) dx[l].row(j) = seed->row(L.cols[j]);
  }

  // displacements from the converged equilibrium equations
  if (D.need_state) {
    Matd Rp = Matd::Zero(n, na);
    for (size_t l = 0; l < D.loc.size(); ++l) apply(l, D.loc[l].r, [&](int i) { return Rp.row(D.loc[l].dofs[i]); });
    for (int i = 0; i < n; ++i) parameter(Rp, i, D.F[i], -1.0);
    Matd du = Matd::Zero(n, na);
    for (int i = 0; i < n; ++i) if (D.fixed[i]) parameter(du, i, D.disp[i], 1.0);
    const Matd full = Rp + D.KT * du;
    Matd rhs(nf, na);
    for (int i = 0; i < nf; ++i) rhs.row(i) = -full.row(D.free[i]);
    Matd x = D.lu.solve(rhs);
    x += D.lu.solve(Matd(rhs - D.Kf * x));
    for (int i = 0; i < nf; ++i) du.row(D.free[i]) = x.row(i);
    dU = std::move(du);
    for (size_t l = 0; l < dx.size(); ++l)
      for (size_t j = 0; j < D.loc[l].cols.size(); ++j) if (D.loc[l].cols[j] < 0) dx[l].row(j) = dU.row(-1 - D.loc[l].cols[j]);
  }

  JacMap out;
  if (D.u) out["u"] = dU;
  if (D.re) {
    Matd J = Matd::Zero(n, na);
    for (size_t l = 0; l < D.loc.size(); ++l) {
      const Local& L = D.loc[l];
      Matd r = L.r;
      bool any = false;
      for (int i = 0; i < r.rows(); ++i) {
        const double keep = D.fixed[L.dofs[i]] ? 1.0 : 0.0;  // nodal springs report their own force
        const double f = l >= D.first_matrix ? keep - 1.0 : keep;
        r.row(i) *= f; any = any || f != 0.0;
      }
      if (any) apply(l, r, [&](int i) { return J.row(L.dofs[i]); });
    }
    for (int i = 0; i < n; ++i) if (D.fixed[i]) parameter(J, i, D.F[i], -1.0);
    out["reactions"] = J;
  }
  if (D.ef) {
    Matd J = Matd::Zero(12 * nE, na);
    for (int e = 0; e < nE; ++e) apply(e, D.loc[e].Q, [&](int i) { return J.row(12 * e + i); });
    out["end_forces"] = J;
  }
  if (D.sf) {
    Matd J = Matd::Zero(6 * ns * nE, na);
    for (int e = 0; e < nE; ++e) apply(e, D.loc[e].sF, [&](int i) { return J.row(6 * ns * e + i); });
    out["section_forces"] = J;
  }
  if (D.sd) {
    Matd J = Matd::Zero(6 * ns * nE, na);
    for (int e = 0; e < nE; ++e) apply(e, D.loc[e].sD, [&](int i) { return J.row(6 * ns * e + i); });
    out["section_disp"] = J;
  }
  if (D.m) {  // of the undeflected structure
    Matd J = Matd::Zero(4, na);
    for (const Local& L : D.loc)
      for (int j = 0; j < L.mass.cols(); ++j) if (L.cols[j] >= 0) for (int i = 0; i < 4; ++i) parameter(J, i, L.cols[j], L.mass(i, j));
    out["mass"] = J;
  }
  if (!D.lam && !D.phi && !D.cp && !D.buck) return out;

  // eigenvalues and eigenvectors
  const EigenState& es = D.es;
  Matd dlam = Matd::Zero(D.n_out, na), dphi, coup;
  if (D.phi) dphi = Matd::Zero(D.n_out * n, na);
  if (D.cp) coup = Matd::Zero(D.n_out, na);
  for (int k = 0; k < D.n_out; ++k) {
    if (!D.phi && !D.cp) {  // contract with the left vector first: far less work
      Vec by_dof = Vec::Zero(n);
      for (const Local& L : D.loc)
        for (int j = 0; j < L.G[k].cols(); ++j) {
          double v = 0;
          for (size_t i = 0; i < L.dofs.size(); ++i) v += es.psi(L.dofs[i], k) * L.G[k](i, j);
          if (L.cols[j] >= 0) parameter(dlam, k, L.cols[j], v); else by_dof(-1 - L.cols[j]) += v;
        }
      if (dU.size()) dlam.row(k) += by_dof.transpose() * dU;
      continue;
    }
    Matd G = Matd::Zero(n, na), H = Matd::Zero(n, na);
    for (size_t l = 0; l < D.loc.size(); ++l) {
      const Local& L = D.loc[l];
      apply(l, L.G[k], [&](int i) { return G.row(L.dofs[i]); });
      if (D.phi) apply(l, L.H[k], [&](int i) { return H.row(L.dofs[i]); });
    }
    dlam.row(k) = es.psi.col(k).transpose() * G;
    if (D.cp) for (int j = 0; j < int(es.group.size()); ++j)
      if (j != k && es.group[j] == es.group[k]) coup.row(k) = coup.row(k).cwiseMax((es.psi.col(j).transpose() * G).cwiseAbs());
    if (!D.phi) continue;
    const auto& b = *D.mode[k];
    const int c = int(b.group.size());
    Matd rhs(nf + c, na);
    for (int i = 0; i < nf; ++i) rhs.row(i) = -G.row(D.free[i]);
    for (int j = 0; j < c; ++j) rhs.row(nf + j) = 0.5 * b.sc * (es.phi.col(b.group[j]).transpose() * H);
    Matd x = b.lu.solve(rhs);
    x += b.lu.solve(Matd(rhs - b.S * x));
    for (int i = 0; i < nf; ++i) dphi.row(k * n + D.free[i]) = x.row(i);
  }
  if (D.lam) out["lam"] = dlam;
  if (D.buck) out["lam_buckling"] = dlam;
  if (D.phi) out["phi"] = dphi;
  if (D.cp) out["mode_coupling"] = coup;
  return out;
}

// ---- reverse mode ----------------------------------------------------------
Matd Model::reverse(int lc, const std::vector<JacMap>& weights, const IVec& cols) {
  const int n = n_dof(), nf = int(free_.size()), nE = int(d_.conn.size()), ns = int(d_.stations.size());
  const bool geo = d_.cases.at(lc).geometric;
  const std::map<std::string, std::pair<int, int>> shapes = {
      {"u", {n, 1}}, {"reactions", {n, 1}}, {"end_forces", {nE, 12}}, {"section_forces", {nE * ns, 6}}, {"section_disp", {nE * ns, 6}},
      {"mass", {4, 1}}, {"stiffness", {n, n}}, {"mass_matrix", {n, n}}, {"element_stiffness", {nE, 144}}, {"element_mass_matrix", {nE, 144}}};
  struct Set { const Matd *u, *re, *ef, *sf, *sd, *m, *K, *M, *Ke, *Me; };
  std::vector<Set> sets;
  for (const JacMap& map : weights) for (const auto& w : map) {
    const auto s = shapes.find(w.first);
    if (s == shapes.end()) throw std::invalid_argument("unknown output " + w.first);
    if (w.second.rows() != s->second.first || w.second.cols() != s->second.second) throw std::invalid_argument("wrong shape of the weights of " + w.first);
  }
  bool any_matrix = false, need_state = false, stations = false;
  for (const JacMap& map : weights) {
    auto get = [&](const char* s) -> const Matd* { const auto it = map.find(s); return it == map.end() ? nullptr : &it->second; };
    const Set w = {get("u"), get("reactions"), get("end_forces"), get("section_forces"), get("section_disp"),
                   get("mass"), get("stiffness"), get("mass_matrix"), get("element_stiffness"), get("element_mass_matrix")};
    const bool matrix = w.K || w.M || w.Ke || w.Me;
    any_matrix |= matrix;
    stations |= w.sf || w.sd;
    need_state |= w.u || w.re || w.ef || w.sf || w.sd || (matrix && geo);
    sets.push_back(w);
  }
  const int nw = int(sets.size());

  const StaticState& st = solve_static(lc);
  if (need_state && !st.converged) throw std::runtime_error("the static solution did not converge");
  std::vector<char> active(p_.size(), 0);
  for (int c : cols) active.at(c) = 1;

  // For each kernel, the derivatives of its share of the sums with respect to its own inputs: first the displacements, and
  // when their adjoint variables lam are known, the parameters.  The kernels are evaluated only once for all sets of weights.
  Matd lam = Matd::Zero(n, nw), by_dof = Matd::Zero(n, nw), out = Matd::Zero(p_.size(), nw);
  auto run = [&](const IVec& idx, bool states, auto&& kernel, auto&& share) {
    IVec lanes;
    for (size_t i = 0; i < idx.size(); ++i)
      if (idx[i] != kUnused && (idx[i] < 0 ? states : !states && active[idx[i]])) lanes.push_back(int(i));
    std::vector<D12> x;
    for (size_t at = 0; at < lanes.size(); at += kLanes) {
      gather(idx, st.u, x);
      const int w = int(std::min<size_t>(kLanes, lanes.size() - at));
      for (int k = 0; k < w; ++k) x[lanes[at + k]].d[k] = 1.0;
      const auto o = kernel(x.data());
      for (int q = 0; q < nw; ++q) {
        double g[kLanes] = {0};
        share(o, q, [&](const D12& y, double weight) { if (weight != 0.0) for (int k = 0; k < kLanes; ++k) g[k] += weight * y.d[k]; });
        for (int k = 0; k < w; ++k) { const int i = idx[lanes[at + k]]; if (i < 0) by_dof(-1 - i, q) += g[k]; else out(i, q) += g[k]; }
      }
    }
  };
  // weight of a residual: adjoint variable, and reactions, in which nodal springs do not count
  auto on_r = [&](int i, int q, bool spring) { return lam(i, q) + (sets[q].re ? (*sets[q].re)(i) * ((d_.fixed[i] ? 1.0 : 0.0) - (spring ? 1.0 : 0.0)) : 0.0); };
  auto kernels = [&](bool states) {
    for (int e = 0; e < nE; ++e) {
      const IVec idx = elem_index(e, lc), dof = tail_dofs(idx, 12);
      ElemFlags f = flags(e, lc);
      if (stations) f.stations = &d_.stations;
      using M12 = Mat<double, 12, 12>;
      std::vector<M12, Eigen::aligned_allocator<M12>> WK(any_matrix ? nw : 0, M12::Zero()), WM = WK;
      if (any_matrix) for (int q = 0; q < nw; ++q) for (int i = 0; i < 12; ++i) for (int j = 0; j < 12; ++j) {
        const Set& w = sets[q];
        if (w.K) WK[q](i, j) += (*w.K)(dof[i], dof[j]);
        if (w.Ke) WK[q](i, j) += (*w.Ke)(e, 12 * i + j);
        if (w.M) WM[q](i, j) += (*w.M)(dof[i], dof[j]);
        if (w.Me) WM[q](i, j) += (*w.Me)(e, 12 * i + j);
      }
      run(idx, states, [&](const D12* x) { ElemOut<D12> o; linked_element(x, f, o); return o; }, [&](const ElemOut<D12>& o, int q, auto&& add) {
        const Set& w = sets[q];
        for (int i = 0; i < 12; ++i) {
          add(o.r(i), on_r(dof[i], q, false));
          if (w.ef) add(o.Q(i), (*w.ef)(e, i));
          if (any_matrix) for (int j = 0; j < 12; ++j) {
            add(o.K0(i, j), WK[q](i, j)); add(o.M(i, j), WM[q](i, j));
            if (geo) add(o.Kg(i, j), WK[q](i, j));
          }
        }
        if (stations) for (int s = 0; s < ns; ++s) for (int i = 0; i < 6; ++i) {
          if (w.sf) add(o.sF[s](i), (*w.sf)(e * ns + s, i));
          if (w.sd) add(o.sD[s](i), (*w.sd)(e * ns + s, i));
        }
        if (w.m && !states) { add(o.mass, (*w.m)(0)); for (int i = 0; i < 3; ++i) add(o.moment(i), (*w.m)(1 + i)); }
      });
    }
    auto node = [&](const IVec& idx, bool spring, auto&& kernel) {
      const IVec dof = tail_dofs(idx, 6);
      run(idx, states, [&](const D12* x) { NodeOut<D12> o; kernel(x, o); return o; }, [&](const NodeOut<D12>& o, int q, auto&& add) {
        const Set& w = sets[q];
        for (int i = 0; i < 6; ++i) {
          add(o.r(i), on_r(dof[i], q, spring));
          for (int j = 0; j < 6; ++j) {
            if (w.K) { add(o.K(i, j), (*w.K)(dof[i], dof[j])); if (geo) add(o.Kg(i, j), (*w.K)(dof[i], dof[j])); }
            if (w.M) add(o.M(i, j), (*w.M)(dof[i], dof[j]));
          }
        }
        if (w.m && !spring && !states) { add(o.mass, (*w.m)(0)); for (int i = 0; i < 3; ++i) add(o.moment(i), (*w.m)(1 + i)); }
      });
    };
    const LoadCaseDef& c = d_.cases[lc];
    for (size_t i = 0; i < d_.mass_node.size(); ++i)
      node(mass_index(int(i), lc), false, [&](const D12* x, NodeOut<D12>& o) { point_mass(x, d_.load_stiffness, geo, c.rotating, o); });
    for (size_t i = 0; i < d_.matrix_node.size(); ++i)
      node(matrix_index(int(i)), true, [&](const D12* x, NodeOut<D12>& o) { node_matrix(x, geo, o); });
    for (size_t i = 0; i < c.arm_node.size(); ++i)
      node(arm_index(int(i), lc), false, [&](const D12* x, NodeOut<D12>& o) { arm_force(x, d_.load_stiffness, geo, o); });
  };

  if (need_state) {
    kernels(true);
    for (int q = 0; q < nw; ++q) if (sets[q].u) by_dof.col(q) += sets[q].u->col(0);
    Vec r; SpMat KT;
    residual(lc, st.u, r, &KT);
    if (nf) {
      const SpMat Kt = reduce(KT).transpose();
      Lu lu; lu.compute(Kt);
      if (lu.info() != Eigen::Success) throw std::runtime_error("singular tangent stiffness");
      Matd b(nf, nw); for (int i = 0; i < nf; ++i) b.row(i) = -by_dof.row(free_[i]);
      Matd x = lu.solve(b);
      x += lu.solve(Matd(b - Kt * x));
      for (int i = 0; i < nf; ++i) lam.row(free_[i]) = x.row(i);
    }
    const Matd through = KT.transpose() * lam;
    for (int q = 0; q < nw; ++q) for (int i = 0; i < n; ++i) {
      const int F = oc_[lc].F + i, d = oc_[lc].disp + i;
      if (active[F]) out(F, q) -= on_r(i, q, false);
      if (active[d] && d_.fixed[i]) out(d, q) += by_dof(i, q) + through(i, q);
    }
  }
  kernels(false);
  return out;
}

Matrices<Matd> Model::matrices(int lc) const {
  Matrices<Matd> m;
  m.K = Matd(stiffness(lc)); m.M_ = Matd(mass_matrix(lc));
  m.element_K.resize(d_.conn.size(), 144); m.element_M.resize(d_.conn.size(), 144);
  for (int e = 0; e < int(d_.conn.size()); ++e) {
    std::vector<double> x; gather(elem_index(e, lc), static_[lc].u, x);
    ElemOut<double> o; linked_element(x.data(), flags(e, lc), o);
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 12; ++j) {
      m.element_K(e, 12 * i + j) = o.K0(i, j) + (d_.cases[lc].geometric ? o.Kg(i, j) : 0.0);
      m.element_M(e, 12 * i + j) = o.M(i, j);
    }
  }
  return m;
}

// ---- complex step ----------------------------------------------------------
// The real solution is kept, and the imaginary parts follow from the equations in complex arithmetic.  They are linear
// in the imaginary parts of the input, because the step is tiny, so that a repeated correction is only refinement.
template <class F>
void Model::complex_kernels(int lc, const VecC& p, const VecC& u, const std::vector<double>* stations, F&& f) const {
  auto inputs = [&](const IVec& idx) {
    std::vector<Complex> x(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) x[i] = idx[i] == kUnused ? Complex(0.0) : Complex(idx[i] < 0 ? u(-1 - idx[i]) : p(idx[i]));
    return x;
  };
  const LoadCaseDef& c = d_.cases[lc];
  for (int e = 0; e < int(d_.conn.size()); ++e) {
    const IVec idx = elem_index(e, lc);
    ElemFlags fl = flags(e, lc); fl.stations = stations ? stations : fl.stations;
    ElemOut<Complex> o; linked_element(inputs(idx).data(), fl, o);
    f(e, tail_dofs(idx, 12), o);
  }
  auto node = [&](const IVec& idx, bool spring, auto&& kernel) {
    NodeOut<Complex> o; kernel(inputs(idx).data(), o);
    f(spring ? -2 : -1, tail_dofs(idx, 6), o);
  };
  for (size_t i = 0; i < d_.mass_node.size(); ++i)
    node(mass_index(int(i), lc), false, [&](const Complex* x, NodeOut<Complex>& o) { point_mass(x, d_.load_stiffness, c.geometric, c.rotating, o); });
  for (size_t i = 0; i < d_.matrix_node.size(); ++i)
    node(matrix_index(int(i)), true, [&](const Complex* x, NodeOut<Complex>& o) { node_matrix(x, c.geometric, o); });
  for (size_t i = 0; i < c.arm_node.size(); ++i)
    node(arm_index(int(i), lc), false, [&](const Complex* x, NodeOut<Complex>& o) { arm_force(x, d_.load_stiffness, c.geometric, o); });
}

namespace {
template <class T> const auto& elastic_part(const ElemOut<T>& o) { return o.K0; }
template <class T> const auto& elastic_part(const NodeOut<T>& o) { return o.K; }
}  // namespace

ComplexStatic Model::complex_static(int lc, const VecC& p) const {
  const StaticState& st = static_.at(lc);
  if (!st.solved || !st.converged) throw std::runtime_error("the static solution did not converge");
  const int n = n_dof(), nf = int(free_.size()), nE = int(d_.conn.size()), ns = int(d_.stations.size());
  const std::complex<double> I(0, 1);
  ComplexStatic s;
  s.u = st.u.cast<std::complex<double>>();
  for (int i = 0; i < n; ++i) if (d_.fixed[i]) s.u(i) += I * p(oc_[lc].disp + i).imag();
  Vec r0; SpMat KT;
  residual(lc, st.u, r0, &KT);
  const SpMat Kf = reduce(KT);
  Lu lu;
  if (nf) { lu.compute(Kf); if (lu.info() != Eigen::Success) throw std::runtime_error("singular tangent stiffness"); }
  VecC r, own;
  auto evaluate = [&]() {  // forces of all kernels, and those of nodal springs
    r = -p.segment(oc_[lc].F, n); own = VecC::Zero(n);
    complex_kernels(lc, p, s.u, nullptr, [&](int kind, const IVec& dof, const auto& o) {
      for (size_t i = 0; i < dof.size(); ++i) { r(dof[i]) += o.r(int(i)).z; if (kind == -2) own(dof[i]) += o.r(int(i)).z; }
    });
  };
  evaluate();
  double first = 0;
  for (int it = 0; it < 3 && nf; ++it) {  // linear equations, repeated only if rounding errors are left
    Vec b(nf); for (int i = 0; i < nf; ++i) b(i) = -r(free_[i]).imag();
    if (it == 0) first = b.norm();
    else if (b.norm() <= 1e-11 * first) break;
    const Vec x = lu.solve(b);
    for (int i = 0; i < nf; ++i) s.u(free_[i]) += I * x(i);
    evaluate();
  }
  s.reactions = -own;
  for (int i = 0; i < n; ++i) if (d_.fixed[i]) s.reactions(i) += r(i);
  s.end_forces.resize(nE, 12); s.section_forces.resize(nE * ns, 6); s.section_disp.resize(nE * ns, 6);
  complex_kernels(lc, p, s.u, &d_.stations, [&](int e, const IVec&, const auto& o) {
    if constexpr (std::is_same_v<std::decay_t<decltype(o)>, ElemOut<Complex>>) {
      for (int i = 0; i < 12; ++i) s.end_forces(e, i) = o.Q(i).z;
      for (int k = 0; k < ns; ++k) for (int i = 0; i < 6; ++i) { s.section_forces(e * ns + k, i) = o.sF[k](i).z; s.section_disp(e * ns + k, i) = o.sD[k](i).z; }
    }
  });
  return s;
}

ComplexModes Model::complex_modes(const VecC& p, bool buckling) const {
  const EigenState& es = buckling ? buckling_ : modes_;
  if (!es.solved) throw std::runtime_error("solve for modes first");
  const int lc = es.load_case, nf = int(free_.size()), nm = es.n_requested;
  const std::complex<double> I(0, 1);
  using SpC = Eigen::SparseMatrix<std::complex<double>>;
  std::vector<Eigen::Triplet<std::complex<double>>> ta, tb;
  auto add = [&](auto& t, const IVec& dof, const auto& a, double f) {
    for (int i = 0; i < a.rows(); ++i) for (int j = 0; j < a.cols(); ++j) {
      const int r = to_free_[dof[i]], c = to_free_[dof[j]];
      if (r >= 0 && c >= 0) t.emplace_back(r, c, f * a(i, j).z);
    }
  };
  const bool geo = d_.cases[lc].geometric;
  // without a static solution the matrices do not depend on the displacements
  const VecC u = static_[lc].converged ? complex_static(lc, p).u : VecC(static_[lc].u.cast<std::complex<double>>());
  complex_kernels(lc, p, u, nullptr, [&](int, const IVec& dof, const auto& o) {  // A x = lam B x
    add(ta, dof, elastic_part(o), 1.0);
    if (buckling) add(tb, dof, o.Kg, -1.0);
    else { if (geo) add(ta, dof, o.Kg, 1.0); add(tb, dof, o.M, 1.0); }
  });
  SpC A(nf, nf), B(nf, nf);
  A.setFromTriplets(ta.begin(), ta.end()); B.setFromTriplets(tb.begin(), tb.end());
  const SpMat Ar = A.real(), Br = B.real();

  auto part = [&](const Matd& full, int k) { Vec x(nf); for (int i = 0; i < nf; ++i) x(i) = full(free_[i], k); return x; };
  ComplexModes out;
  out.lam = es.lam.head(nm).cast<std::complex<double>>();
  out.phi = es.phi.leftCols(nm).cast<std::complex<double>>();
  for (int k = 0; k < nm; ++k) {
    // Unknowns are the imaginary parts of the vector and of the eigenvalue.  Vectors of a repeated eigenvalue are
    // held apart by the same conditions as in jacobian().
    IVec grp;
    for (int j = 0; j < int(es.lam.size()); ++j) if (es.group[j] == es.group[k]) grp.push_back(j);
    const int c = int(grp.size());
    const SpMat D = Ar - es.lam(k) * Br;
    std::vector<Trip> t;
    double scale = 0;
    for (int o = 0; o < D.outerSize(); ++o) for (SpMat::InnerIterator it(D, o); it; ++it) { t.emplace_back(it.row(), it.col(), it.value()); scale = std::max(scale, std::abs(it.value())); }
    Matd P(nf, c); for (int j = 0; j < c; ++j) P.col(j) = part(es.phi, grp[j]);
    const Matd BP = Br * P;
    const double sc = scale / BP.cwiseAbs().maxCoeff();
    for (int j = 0; j < c; ++j) for (int i = 0; i < nf; ++i) if (BP(i, j) != 0.0) { t.emplace_back(i, nf + j, -sc * BP(i, j)); t.emplace_back(nf + j, i, -sc * BP(i, j)); }
    SpMat S(nf + c, nf + c); S.setFromTriplets(t.begin(), t.end());
    Lu lu; lu.compute(S);
    if (lu.info() != Eigen::Success) throw std::runtime_error("singular eigenvector derivative system");
    const Vec x0 = part(es.phi, k), y = part(es.psi, k);
    std::complex<double> lam = es.lam(k);
    VecC x = x0.cast<std::complex<double>>();
    for (int it = 0; it < 3; ++it) {
      const VecC Bx = B * x;
      const Vec left = VecC(A * x - lam * Bx).imag();
      lam += I * y.dot(left) / y.dot(Br * x0);
      Vec rhs(nf + c);
      rhs.head(nf) = -Vec(VecC(A * x - lam * Bx).imag());
      for (int j = 0; j < c; ++j)  // x_j' B x_k stays 0 or 1; the change of B is shared by both vectors
        rhs(nf + j) = sc * (P.col(j).dot(Vec(Bx.imag())) - 0.5 * P.col(j).dot(Vec((B * x0.cast<std::complex<double>>()).imag())));
      const Vec dx = lu.solve(rhs);
      x += I * dx.head(nf);
    }
    out.lam(k) = lam;
    for (int i = 0; i < nf; ++i) out.phi(free_[i], k) = x(i);
  }
  return out;
}

Matrices<MatC> Model::complex_matrices(int lc, const VecC& p) const {
  const int n = n_dof(), nE = int(d_.conn.size());
  const bool geo = d_.cases[lc].geometric;
  Matrices<MatC> m;
  m.K = m.M_ = MatC::Zero(n, n); m.element_K = m.element_M = MatC::Zero(nE, 144);
  const VecC u = geo ? complex_static(lc, p).u : VecC(VecC::Zero(n));
  complex_kernels(lc, p, u, nullptr, [&](int e, const IVec& dof, const auto& o) {
    for (int i = 0; i < int(dof.size()); ++i) for (int j = 0; j < int(dof.size()); ++j) {
      const std::complex<double> k = elastic_part(o)(i, j).z + (geo ? o.Kg(i, j).z : 0.0);
      m.K(dof[i], dof[j]) += k; m.M_(dof[i], dof[j]) += o.M(i, j).z;
      if (e >= 0) { m.element_K(e, 12 * i + j) = k; m.element_M(e, 12 * i + j) = o.M(i, j).z; }
    }
  });
  return m;
}

VecC Model::complex_mass(const VecC& p) const {
  VecC v = VecC::Zero(4);
  complex_kernels(0, p, VecC::Zero(n_dof()), nullptr, [&](int kind, const IVec&, const auto& o) {
    if (kind == -2) return;  // platforms are no part of the structure
    v(0) += o.mass.z; for (int i = 0; i < 3; ++i) v(1 + i) += o.moment(i).z;
  });
  return v;
}

// ---- mode-shape polynomial -------------------------------------------------
PolyFit fit_polynomial(const Vec& s, const Vec& y) {
  const int n = int(s.size());
  if (n < 5 || y.size() != n) throw std::invalid_argument("polynomial fit needs at least five stations");
  const double tip = y(n - 1);
  if (!(std::abs(tip) > 1e-300)) throw std::invalid_argument("tip displacement is zero");
  const Vec z = y / tip;
  Matd A(n, 4), dA(n, 4); Vec b(n), db(n);
  for (int i = 0; i < n; ++i) {
    for (int k = 2; k < 6; ++k) {
      A(i, k - 2) = std::pow(s(i), k) - std::pow(s(i), 6);
      dA(i, k - 2) = k * std::pow(s(i), k - 1) - 6 * std::pow(s(i), 5);
    }
    b(i) = z(i) - std::pow(s(i), 6); db(i) = -6 * std::pow(s(i), 5);
  }
  Eigen::ColPivHouseholderQR<Matd> qr(A);
  const Vec c = qr.solve(b);
  PolyFit f;
  f.c.resize(5); f.c.head(4) = c; f.c(4) = 1 - c.sum();
  const Vec r = b - A * c;
  f.rms = std::sqrt(r.squaredNorm() / n);
  Eigen::JacobiSVD<Matd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Vec sv = svd.singularValues();
  f.cond = sv(0) / sv(3);
  const Matd V = svd.matrixV(), pinv = V * sv.cwiseInverse().asDiagonal() * svd.matrixU().transpose();
  const Matd Q = V * sv.array().square().inverse().matrix().asDiagonal() * V.transpose();
  Matd dcy(4, n), dcs(4, n);
  for (int i = 0; i < n; ++i) dcy.col(i) = pinv.col(i) / tip;
  dcy.col(n - 1) -= pinv * z / tip;
  for (int i = 0; i < n; ++i)
    dcs.col(i) = Q * dA.row(i).transpose() * r(i) + pinv.col(i) * (db(i) - dA.row(i).dot(c));
  f.dc_dy.resize(5, n); f.dc_ds.resize(5, n);
  f.dc_dy.topRows(4) = dcy; f.dc_dy.row(4) = -dcy.colwise().sum();
  f.dc_ds.topRows(4) = dcs; f.dc_ds.row(4) = -dcs.colwise().sum();
  return f;
}

}  // namespace gf
