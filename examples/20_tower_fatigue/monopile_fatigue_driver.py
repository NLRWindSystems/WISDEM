#!/usr/bin/env python3
"""Lightest tower and monopile that last for their lifetime in turbulent wind and waves, with the module RAWT."""
import os

from wisdem import run_wisdem

if __name__ == "__main__":
    here = os.path.dirname(os.path.realpath(__file__))
    turbine = os.path.join(os.path.dirname(here), "02_reference_turbines", "IEA-15-240-RWT.yaml")
    wt_opt, _, _ = run_wisdem(turbine, os.path.join(here, "modeling_options_monopile.yaml"), os.path.join(here, "analysis_options_monopile.yaml"))

    print("Mass of tower and monopile (t): ", wt_opt["towerse.tower_mass"] / 1e3, wt_opt["fixedse.monopile_mass"] / 1e3)
    print("Diameters of the monopile (m):  ", wt_opt["monopile.diameter"])
    print("Walls of the monopile (mm):     ", wt_opt["monopile.layer_thickness"].ravel() * 1e3)
    print("Largest use of                  ")
    print("  the fatigue strength:         ", wt_opt["rawt.constr_fatigue"].max())
    print("  the yield stress:             ", wt_opt["rawt.constr_stress"].max())
    print("  the global buckling load:     ", wt_opt["rawt.constr_global_buckling"].max())
    print("  the shell buckling load:      ", wt_opt["rawt.constr_shell_buckling"].max())
