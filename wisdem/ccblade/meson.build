# Copy of the core of https://github.com/NLRWindSystems/CCBlade (branch v2).
# NB_DOMAIN keeps the classes apart from those of an installed ccblade package.
ccblade_ext = py3.extension_module('_core', 'src/bindings.cpp', link_with: nb_lib, dependencies: py3_dep,
  include_directories: nb_inc, cpp_args: big + ['-DNB_DOMAIN=wisdem_ccblade'], subdir: 'wisdem/ccblade', install: true)
