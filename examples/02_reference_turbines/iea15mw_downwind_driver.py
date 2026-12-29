"""
The IEA 15 MW turbine with its rotor on the downwind side of the tower.

The angles of cone and tilt stay positive in the geometry file, because they point away from the tower for both upwind and
downwind rotors.  The prebend of the blades has a fixed direction, with positive values downwind, so that it changes its sign.
"""
import os

import yaml

from wisdem import run_wisdem

## File management
mydir = os.path.dirname(os.path.realpath(__file__))  # get path to this file
fname_upwind = mydir + os.sep + "IEA-15-240-RWT.yaml"
fname_wt_input = mydir + os.sep + "outputs" + os.sep + "IEA-15-240-RWT_downwind.yaml"
fname_modeling_options = mydir + os.sep + "modeling_options_iea15.yaml"
fname_analysis_options = mydir + os.sep + "analysis_options.yaml"

# Move the rotor to the other side of the tower
with open(fname_upwind) as f:
    turbine = yaml.safe_load(f)
turbine["assembly"]["rotor_orientation"] = "Downwind"
prebend = turbine["components"]["blade"]["reference_axis"]["x"]
prebend["values"] = [-x for x in prebend["values"]]

os.makedirs(os.path.dirname(fname_wt_input), exist_ok=True)
with open(fname_wt_input, "w") as f:
    yaml.safe_dump(turbine, f)

wt_opt, analysis_options, opt_options = run_wisdem(fname_wt_input, fname_modeling_options, fname_analysis_options)

print("Blade root flap moment (MNm):", 1e-6 * abs(wt_opt["rotorse.rs.frame.root_M"][1]))
print("Tip deflection, positive downwind (m):", wt_opt["rotorse.rs.tip_pos.tip_deflection"][0])
print("Tower clearance used by the tip, negative away from the tower:", wt_opt["tcons.tip_deflection_ratio"][0])
