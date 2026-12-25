# Compiled parts of WISDEM: the beam solver gradframe and the blade element momentum solver CCBlade, both in C++.
project(
  'wisdem',
  'cpp',
  license: 'Apache-2.0',
  meson_version: '>= 1.3',
  default_options: ['buildtype=release', 'cpp_std=c++17', 'b_ndebug=if-release'],
)

cpp = meson.get_compiler('cpp')

# https://mesonbuild.com/Python-module.html
# Here we differentiate from the python used by meson, py3_command, and that python target, py3_target. This is useful
# when cross compiling like on conda-forge
py_mod = import('python')
if get_option('python_target') != ''
  py3 = py_mod.find_installation(get_option('python_target'), pure: false)
else
  py3 = py_mod.find_installation('python', pure: false)
endif
py3_dep = py3.dependency()

message(py3.path())
message(py3.get_install_dir())

# large template instantiations exceed the default section limit of Visual C++
big = cpp.get_id() in ['msvc', 'clang-cl'] ? ['/bigobj'] : []

# nanobind's own sources are compiled directly, so the build needs neither CMake nor a network
nb = run_command(py3, '-c', 'import nanobind as n; print(n.source_dir()); print(n.include_dir())',
  check: true).stdout().strip().split('\n')
nb_src = nb[0].strip()
nb_inc = include_directories(nb[1].strip(), nb_src / '../ext/robin_map/include', is_system: true)
nb_lib = static_library('nanobind', nb_src / 'nb_combined.cpp', include_directories: nb_inc, pic: true,
  dependencies: py3_dep, override_options: ['warning_level=0'],
  cpp_args: big + ['-DNB_COMPACT_ASSERTIONS'] + cpp.get_supported_arguments('-fno-strict-aliasing'))

subdir('wisdem')
