# NB_DOMAIN keeps the classes apart from those of an installed gradframe package.
# Copy of the core of https://github.com/gbarter/gradframe, with the parts of Eigen that it uses
eigen = declare_dependency(include_directories: include_directories('src/eigen', is_system: true),
  compile_args: ['-DEIGEN_MPL2_ONLY'])
gradframe_core = static_library('gradframe_core', 'src/model.cpp', dependencies: eigen, cpp_args: big, pic: true,
  gnu_symbol_visibility: 'inlineshidden')
gradframe_ext = py3.extension_module('_core', 'src/bindings.cpp', link_with: [gradframe_core, nb_lib],
  dependencies: [eigen, py3_dep], include_directories: nb_inc,
  cpp_args: big + ['-DNB_DOMAIN=wisdem_gradframe'], subdir: 'wisdem/gradframe', install: true)
