#!/usr/bin/env python3
"""Tower, platform motion and mooring tension of a floating turbine in turbulent wind and waves, with the module RAWT."""
import os

from wisdem import run_wisdem

if __name__ == "__main__":
    here = os.path.dirname(os.path.realpath(__file__))
    turbine = os.path.join(os.path.dirname(here), "09_floating", "IEA-15-240-RWT_VolturnUS-S.yaml")
    wt_opt, _, _ = run_wisdem(turbine, os.path.join(here, "modeling_options_floating.yaml"), os.path.join(here, "analysis_options_floating.yaml"))

    print("Tower mass (t):                     ", wt_opt["towerse.tower_mass"] / 1e3)
    print("Periods of the platform (s):        ", 1 / wt_opt["rawt.frequencies"][:6])
    print("For each wind speed:")
    print("  largest offset (m):               ", wt_opt["rawt.platform_offset"])
    print("  largest heel (deg):               ", wt_opt["rawt.platform_heel"])
    print("  tension with its safety factor / breaking load:", wt_opt["rawt.constr_mooring_tension"].max(axis=1))
    print("Largest use of the fatigue strength of the tower:", wt_opt["rawt.constr_fatigue"].max())
