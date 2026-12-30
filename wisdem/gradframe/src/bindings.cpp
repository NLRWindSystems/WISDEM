#include "model.hpp"
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
using namespace gf;

NB_MODULE(_core, m) {
  nb::set_leak_warnings(false);  // models may still be cached when Python exits
  nb::class_<LoadCaseDef>(m, "LoadCaseDef")
      .def(nb::init<>())
      .def_rw("geometric", &LoadCaseDef::geometric)
      .def_rw("rotating", &LoadCaseDef::rotating)
      .def_rw("dist_elem", &LoadCaseDef::dist_elem)
      .def_rw("point_elem", &LoadCaseDef::point_elem)
      .def_rw("arm_node", &LoadCaseDef::arm_node)
      .def("set_frames", [](LoadCaseDef& c, const IVec& d, const IVec& p) {
        c.dist_global.assign(d.begin(), d.end()); c.point_global.assign(p.begin(), p.end());
      });
  nb::class_<ModelDef>(m, "ModelDef")
      .def(nb::init<>())
      .def_rw("n_nodes", &ModelDef::n_nodes)
      .def_rw("conn", &ModelDef::conn)
      .def_rw("shear", &ModelDef::shear)
      .def_rw("lumped", &ModelDef::lumped)
      .def_rw("load_stiffness", &ModelDef::load_stiffness)
      .def_rw("wagner", &ModelDef::wagner)
      .def_rw("use_foundation", &ModelDef::use_foundation)
      .def_rw("linear_foundation", &ModelDef::linear_foundation)
      .def_rw("use_added_mass", &ModelDef::use_added_mass)
      .def_rw("use_offsets", &ModelDef::use_offsets)
      .def_rw("mass_node", &ModelDef::mass_node)
      .def_rw("matrix_node", &ModelDef::matrix_node)
      .def_rw("elem_mass", &ModelDef::elem_mass)
      .def_rw("stations", &ModelDef::stations)
      .def_rw("cases", &ModelDef::cases)
      .def("set_general_section", [](ModelDef& d, bool g) { d.section = g ? SectionKind::General : SectionKind::Isotropic; })
      .def("set_ref", [](ModelDef& d, const Matd& r) { d.ref.clear(); for (int i = 0; i < r.rows(); ++i) d.ref.push_back(r.row(i).transpose()); })
      .def("set_fixed", [](ModelDef& d, const IVec& f) { d.fixed.assign(f.begin(), f.end()); });
  nb::class_<StaticState>(m, "StaticState")
      .def_ro("converged", &StaticState::converged)
      .def_ro("stable", &StaticState::stable)
      .def_ro("iterations", &StaticState::iterations)
      .def_ro("residual", &StaticState::residual)
      .def_ro("u", &StaticState::u)
      .def_ro("reactions", &StaticState::reactions)
      .def_ro("end_forces", &StaticState::end_forces)
      .def_ro("section_forces", &StaticState::section_forces)
      .def_ro("section_disp", &StaticState::section_disp);
  nb::class_<EigenState>(m, "EigenState")
      .def_ro("n_requested", &EigenState::n_requested)
      .def_ro("shift", &EigenState::shift)
      .def_ro("count_ok", &EigenState::count_ok)
      .def_ro("symmetric", &EigenState::symmetric)
      .def_ro("n_complex", &EigenState::n_complex)
      .def_ro("lam", &EigenState::lam)
      .def_ro("phi", &EigenState::phi)
      .def_ro("psi", &EigenState::psi)
      .def_ro("residual", &EigenState::residual)
      .def_ro("group", &EigenState::group);
  nb::class_<ModalInfo>(m, "ModalInfo")
      .def_ro("energy", &ModalInfo::energy)
      .def_ro("rigid", &ModalInfo::rigid)
      .def_ro("elastic", &ModalInfo::elastic);
  nb::class_<ComplexStatic>(m, "ComplexStatic")
      .def_ro("u", &ComplexStatic::u).def_ro("reactions", &ComplexStatic::reactions).def_ro("end_forces", &ComplexStatic::end_forces)
      .def_ro("section_forces", &ComplexStatic::section_forces).def_ro("section_disp", &ComplexStatic::section_disp);
  nb::class_<ComplexModes>(m, "ComplexModes").def_ro("lam", &ComplexModes::lam).def_ro("phi", &ComplexModes::phi);
  auto matrices = [&m](const char* name, auto type) {
    using M = decltype(type);
    nb::class_<M>(m, name).def_ro("K", &M::K).def_ro("M", &M::M_).def_ro("element_K", &M::element_K).def_ro("element_M", &M::element_M);
  };
  matrices("Matrices", Matrices<Matd>());
  matrices("ComplexMatrices", Matrices<MatC>());
  nb::class_<Linearization>(m, "Linearization")
      .def("product", [](const Linearization& a, const Matd& seed) { return a.product(&seed); }, "seed"_a)
      .def_prop_ro("n_cols", &Linearization::n_cols);
  nb::class_<Model>(m, "Model")
      .def(nb::init<const ModelDef&>())
      .def("names", &Model::names)
      .def("range", &Model::range)
      .def("n_params", &Model::n_params)
      .def("set_params", &Model::set_params)
      .def("set_axes", &Model::set_axes)
      .def("solve_static", &Model::solve_static, "case"_a, "tol"_a, "max_iter"_a, nb::rv_policy::copy)
      .def("solve_modes", &Model::solve_modes, "case"_a, "n_modes"_a, "group_rtol"_a, nb::rv_policy::copy)
      .def("solve_buckling", &Model::solve_buckling, "case"_a, "n_modes"_a, nb::rv_policy::copy)
      .def("modal_info", &Model::modal_info)
      .def("mass_properties", &Model::mass_properties)
      .def("rigid_mass_matrix", &Model::rigid_mass_matrix)
      .def("jacobian", &Model::jacobian, "outputs"_a, "case"_a, "cols"_a)
      .def("linearize", &Model::linearize, "outputs"_a, "case"_a, "cols"_a)
      .def("reverse", &Model::reverse, "case"_a, "weights"_a, "cols"_a)
      .def("matrices", nb::overload_cast<int>(&Model::matrices, nb::const_), "case"_a)
      .def("complex_matrices", &Model::complex_matrices, "case"_a, "params"_a)
      .def("complex_static", &Model::complex_static, "case"_a, "params"_a)
      .def("complex_modes", &Model::complex_modes, "params"_a, "buckling"_a)
      .def("complex_mass", &Model::complex_mass, "params"_a)
      .def("stiffness", &Model::stiffness)
      .def("mass_matrix", &Model::mass_matrix, "case"_a = -1);
  nb::class_<PolyFit>(m, "PolyFit")
      .def_ro("c", &PolyFit::c).def_ro("rms", &PolyFit::rms).def_ro("cond", &PolyFit::cond)
      .def_ro("dc_dy", &PolyFit::dc_dy).def_ro("dc_ds", &PolyFit::dc_ds);
  m.def("fit_polynomial", &fit_polynomial);
}
