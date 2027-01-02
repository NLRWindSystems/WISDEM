#!/usr/bin/env python3
"""Lightest tower of a turbine on land that lasts for its lifetime, with loads in turbulent wind from the module RAWT."""
import os

from wisdem import run_wisdem

if __name__ == "__main__":
    here = os.path.dirname(os.path.realpath(__file__))
    turbine = os.path.join(os.path.dirname(here), "02_reference_turbines", "IEA-3p4-130-RWT.yaml")
    wt_opt, _, _ = run_wisdem(turbine, os.path.join(here, "modeling_options.yaml"), os.path.join(here, "analysis_options.yaml"))

    print("Tower mass (t):           ", wt_opt["towerse.tower_mass"] / 1e3)
    print("Diameters (m):            ", wt_opt["tower.diameter"])
    print("Walls (mm):               ", wt_opt["tower.layer_thickness"].ravel() * 1e3)
    print("Largest use of            ")
    print("  the fatigue strength:   ", wt_opt["rawt.constr_fatigue"].max())
    print("  the yield stress:       ", wt_opt["rawt.constr_stress"].max())
    print("  the shell buckling load:", wt_opt["rawt.constr_shell_buckling"].max())
    print("Acceleration (m/s^2):     ", wt_opt["rawt.acceleration"].max())
    print("Rotor speed / rated speed:", wt_opt["rawt.overspeed"].max())
