#pragma once
#include "complex.hpp"
#include "element.hpp"
#include <Eigen/Sparse>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gf {

using Vec = Eigen::VectorXd;
using Matd = Eigen::MatrixXd;
using SpMat = Eigen::SparseMatrix<double>;
using IVec = std::vector<int>;

struct LoadCaseDef {
  bool geometric = false;
  bool rotating = false;
  IVec dist_elem, point_elem, arm_node;
  std::vector<char> dist_global, point_global;
};

struct ModelDef {
  int n_nodes = 0;
  std::vector<std::array<int, 2>> conn;
  std::vector<Eigen::Vector3d> ref;  // orientation reference vector per element
  std::vector<char> fixed;           // 6 * n_nodes
  SectionKind section = SectionKind::Isotropic;
  bool shear = true, lumped = false, load_stiffness = true, wagner = true;
  bool use_foundation = false, use_added_mass = false, use_offsets = false;
  bool linear_foundation = false;  // values at both ends of each element
  IVec mass_node, matrix_node, elem_mass;  // elem_mass: element carrying each inner mass
  std::vector<double> stations;
  std::vector<LoadCaseDef> cases;
};

struct StaticState {
  bool solved = false, converged = false, stable = false;
  int iterations = 0;
  double residual = 0;
  Vec u, reactions;
  Matd end_forces;                    // (nE, 12)
  Matd section_forces, section_disp;  // (nE * nS, 6)
};

struct EigenState {
  bool solved = false;
  int n_requested = 0;   // the rest are kept to complete a repeated group
  double shift = 0;
  bool count_ok = false;
  bool symmetric = true;
  int n_complex = 0;     // discarded complex eigenvalues (non-symmetric case)
  Vec lam;               // eigenvalues
  Matd phi;              // full DOF, B-normalised
  Matd psi;              // left vectors (equal to phi when symmetric)
  Vec residual;          // relative backward error
  std::vector<int> group;       // group id of each mode
  int load_case = 0;
};

struct ModalInfo {
  Matd energy;       // (nM, 6) kinetic energy fraction, translations then rotations
  Matd rigid;        // (nM, 6) rigid-body energy fraction about the centre of mass
  Vec elastic;       // elastic share of the strain energy
};

using JacMap = std::map<std::string, Matd>;

// Results for parameters with tiny imaginary parts.  Real parts are those of the real solution.
using VecC = Eigen::VectorXcd;
using MatC = Eigen::MatrixXcd;
struct ComplexStatic { VecC u, reactions; MatC end_forces, section_forces, section_disp; };
struct ComplexModes { VecC lam; MatC phi; };

// Stiffness (with that of the loads for geometric cases) and mass matrices.  Those of the elements are in global axes, with
// one row of 144 values, by rows, for each element; they leave out nodal masses and springs.
template <class M> struct Matrices { M K, M_, element_K, element_M; };

// Derivatives at the solution of one load case.  A product costs one solution of the factored linear equations for each
// direction, and far less than the Jacobian for models with many parameters.  It stays valid if the model changes.
class Linearization {
 public:
  // Derivatives of the outputs along the columns of the seed, which has a row for each parameter of linearize().
  JacMap product(const Matd* seed) const;
  int n_cols() const;

 private:
  friend class Model;
  struct Data;
  explicit Linearization(std::shared_ptr<const Data> d) : d_(std::move(d)) {}
  std::shared_ptr<const Data> d_;
};

class Model {
 public:
  explicit Model(const ModelDef& def);

  const std::vector<std::string>& names() const { return names_; }
  std::pair<int, int> range(const std::string& name) const { return ranges_.at(name); }
  int n_params() const { return int(p_.size()); }
  int n_dof() const { return 6 * d_.n_nodes; }
  const Vec& params() const { return p_; }
  void set_params(const Vec& p);

  const StaticState& solve_static(int lc, double tol = 1e-11, int max_iter = 60);
  const EigenState& solve_modes(int lc, int n_modes, double group_rtol = 1e-6);
  const EigenState& solve_buckling(int lc, int n_modes);
  ModalInfo modal_info() const;
  void set_axes(const Eigen::Vector3d& dir1, const Eigen::Vector3d& axis);
  Vec mass_properties() const;  // mass, first moment(3)
  Matd rigid_mass_matrix() const;

  // Total derivatives of the requested outputs with respect to the listed
  // parameter indices.  Outputs: u, reactions, end_forces, section_forces,
  // section_disp, mass, lam, phi, lam_buckling, mode_coupling.
  JacMap jacobian(const std::vector<std::string>& outputs, int lc, const IVec& cols);
  Linearization linearize(const std::vector<std::string>& outputs, int lc, const IVec& cols);

  // Derivatives of  sum(weight * output)  with respect to all parameters, or only those in cols, at the cost of about one
  // evaluation however many there are.  Several sets of weights give a column each and hardly take longer.  Outputs: u, reactions, end_forces, section_forces, section_disp, mass, stiffness,
  // mass_matrix (all degrees of freedom), element_stiffness, element_mass_matrix, in the shapes of StaticState and Matrices.
  Matd reverse(int lc, const std::vector<JacMap>& weights, const IVec& cols);
  Matrices<Matd> matrices(int lc) const;  // at the solved state
  Matrices<MatC> complex_matrices(int lc, const VecC& p) const;

  // The solved load case and modes for parameters p whose real part is that of the model.
  ComplexStatic complex_static(int lc, const VecC& p) const;
  ComplexModes complex_modes(const VecC& p, bool buckling) const;
  VecC complex_mass(const VecC& p) const;

  SpMat stiffness(int lc) const;  // full DOF, at the solved state
  SpMat mass_matrix(int lc = -1) const;  // lc < 0: undeflected

 private:
  static constexpr int kUnused = -2000000000;
  ElemFlags flags(int e, int lc) const;
  IVec elem_index(int e, int lc) const;
  IVec mass_index(int i, int lc) const;
  IVec matrix_index(int i) const;
  IVec arm_index(int i, int lc) const;
  template <class T> void gather(const IVec& idx, const Vec& u, std::vector<T>& x) const;
  // Residual and (optionally) exact tangent at u.
  void residual(int lc, const Vec& u, Vec& r, SpMat* tangent) const;
  void matrices(int lc, const Vec& u, SpMat* K0, SpMat* Kg, SpMat* M, SpMat* Kel, SpMat* Ksup) const;
  template <class F> void complex_kernels(int lc, const VecC& p, const VecC& u, const std::vector<double>* stations, F&& f) const;
  SpMat reduce(const SpMat& a) const;
  void eigen(const SpMat& K, const SpMat& B, bool modal, int n, double group_rtol, EigenState& st);
  void align_groups(EigenState& st, const SpMat& M) const;

  ModelDef d_;
  Vec p_;
  std::vector<std::string> names_;
  std::map<std::string, std::pair<int, int>> ranges_;
  struct { int xyz, roll, off, rad, sec, ks, ma, pm, em, nm; } o_;
  struct CaseOffsets { int g, om, org, F, disp, e0, dist, point, arm; };
  std::vector<CaseOffsets> oc_;
  std::vector<std::vector<int>> dist_of_, point_of_, mass_of_;  // [lc*nE+e] -> load ids
  IVec free_, to_free_;
  Eigen::Matrix3d axes_ = Eigen::Matrix3d::Identity();  // rows dir1, dir2, axis

  std::vector<StaticState> static_;
  EigenState modes_, buckling_;
  int modes_wanted_ = -1; double modes_rtol_ = 0;  // arguments of the last solve_modes
};

// Constrained sixth-order fit  y/y_tip ~ sum c_k s^k (k=2..6), sum c_k = 1.
struct PolyFit {
  Vec c;          // 5
  double rms = 0, cond = 0;
  Matd dc_dy, dc_ds;  // (5, n)
};
PolyFit fit_polynomial(const Vec& s, const Vec& y);

}  // namespace gf
