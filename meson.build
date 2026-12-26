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

message(py3.full_path())
message(py3.get_install_dir())

# large template instantiations exceed the default section limit of Visual C++
big = cpp.get_id() in ['msvc', 'clang-cl'] ? ['/bigobj'] : []

# nanobind's own sources are compiled directly, so the build needs neither CMake nor a network
nb = run_command(py3, '-c', 'import nanobind as n; print(n.source_dir()); print(n.include_dir())',
  check: true).stdout().strip().split('\n')
nb_src = nb[0].strip()
nb_inc = include_directories(nb[1].strip(), nb_src / '../ext/robin_map/include', is_system: true)
# hidden symbols: without this, two nanobind extensions in one process share part of nanobind's static data on Linux and crash
nb_lib = static_library('nanobind', nb_src / 'nb_combined.cpp', include_directories: nb_inc, pic: true,
  dependencies: py3_dep, override_options: ['warning_level=0'], gnu_symbol_visibility: 'inlineshidden',
  cpp_args: big + ['-DNB_COMPACT_ASSERTIONS'] + cpp.get_supported_arguments('-fno-strict-aliasing'))

subdir('wisdem')

# All Python and data files. New files need no change here. The patterns in pyproject.toml ([tool.meson-python]) leave out
# caches and test outputs. A compiled file that an older build left in the source folder must not replace the new one.
fs = import('fs')
install_subdir('wisdem', install_dir: py3.get_install_dir(),
  exclude_directories: ['ccblade/src', 'gradframe/src', 'precomp/src'],
  exclude_files: ['meson.build', 'ccblade/meson.build', 'gradframe/meson.build', 'precomp/meson.build.precomp',
    'ccblade' / fs.name(ccblade_ext.full_path()), 'gradframe' / fs.name(gradframe_ext.full_path())])

# The source archive holds what is needed to build and test, not the documentation and examples
meson.add_dist_script(py3, '-c',
  'import os, shutil; [shutil.rmtree(os.path.join(os.environ["MESON_DIST_ROOT"], d)) for d in ("docs", "examples")]')
