"""Every example runs as a user would run it, from the command line, in its own copy of the examples folder.

The copies allow parallel tests (``pytest -n auto``) and keep the output out of the source folder.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples"

all_scripts = [
    "01_nrel_csm/costs",
    "01_nrel_csm/mass",
    "01_nrel_csm/mass_and_cost",
    "01_nrel_csm/parametric",
    "02_reference_turbines/nrel5mw_driver",
    "02_reference_turbines/iea10mw_driver",
    "02_reference_turbines/iea15mw_driver",
    "02_reference_turbines/iea15mw_downwind_driver",
    "02_reference_turbines/iea22mw_driver",
    "02_reference_turbines/iea3p4mw_driver",
    "03_blade/blade_driver",
    "03_blade/load_log",
    "04_openmdao/betz_limit",
    "04_openmdao/sellar",
    "05_tower_monopile/monopile_direct",
    "05_tower_monopile/monopile_driver",
    "05_tower_monopile/tower_direct",
    "05_tower_monopile/tower_driver",
    "06_drivetrain/drivetrain_direct",
    "06_drivetrain/drivetrain_geared",
    "07_generator/dfig",
    "07_generator/eesg",
    "07_generator/pmsg_arms",
    "07_generator/pmsg_disc",
    "07_generator/pmsg_outer",
    "07_generator/scig",
    "08_plant_finance/example",
    "09_floating/mooring_opt",
    "09_floating/semi_only_driver",
    "09_floating/spar_only_driver",
    "09_floating/spar_opt",
    "09_floating/tlp_example",
    "09_floating/nrel5mw-spar_oc3_driver",
    "09_floating/nrel5mw-semi_oc4_driver",
    "09_floating/iea15mw_driver",
    "09_floating/iea22mw_driver",
    "10_ccblade/example",
    "10_ccblade/gradients",
    "10_ccblade/precurve",
    # 11/nrel-spar_oc3_user_mass_driver and user_elastic_driver covered by test_glue_code/test_gc_user_mass
    "11_user_custom/user_custom_opt",
    "11_user_custom/variable_override",
    "12_pyframe3dd/exB",
    "13_design_of_experiments/doe_with_openmdao",
    "13_design_of_experiments/doe_custom",
    "15_step_size_study/driver",
    "16_inverse_design/inverse_spar_design",
    "16_inverse_design/inverse_rotor_design",
    "17_jacket/jacket_driver",
    "18_rotor_tower_monopile/design_run",
    "19_rotor_drivetrain_tower/wisdem_driver",
]

# These need the output of another run, or other tests cover them (test_gluecode/test_gc_user_mass)
not_run = [
    "02_reference_turbines/sample_plot",
    "11_user_custom/nrel5mw-spar_oc3_user_mass_driver",
    "11_user_custom/user_elastic.driver",
    "18_rotor_tower_monopile/create_conv_plots",
]

# WOMBAT takes most of the time of a turbine.  These examples keep it, and the others only if WISDEM_TEST_FULL is set, as in
# the weekly tests.
with_wombat = ["02_reference_turbines/iea15mw_driver", "02_reference_turbines/iea3p4mw_driver"]


# Optimizations with finite differences take minutes.  They start first, so that parallel tests do not wait for one of them,
# and each is followed by two quick ones, because pytest-xdist gives the first processes several tests in a row.
slow = [
    "19_rotor_drivetrain_tower/wisdem_driver",
    "18_rotor_tower_monopile/design_run",
    "03_blade/blade_driver",
    "13_design_of_experiments/doe_with_openmdao",
    "02_reference_turbines/iea3p4mw_driver",
    "16_inverse_design/inverse_rotor_design",
]
quick = [k for k in all_scripts if k not in slow]
ordered = [k for i, first in enumerate(slow) for k in (first, *quick[2 * i : 2 * i + 2])] + quick[2 * len(slow) :]


@pytest.mark.parametrize("script", ordered)
def test_example(script, tmp_path):
    folder = tmp_path / "examples"
    shutil.copytree(EXAMPLES, folder, ignore=shutil.ignore_patterns("__pycache__", "*outputs*", "*_out", "refturb_output"))
    env = dict(os.environ, MPLBACKEND="Agg")
    if script not in with_wombat and not env.get("WISDEM_TEST_FULL"):
        env["WISDEM_SKIP_OPEX"] = "1"

    path = folder / (script + ".py")
    run = subprocess.run(
        [sys.executable, path.name], cwd=path.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    shutil.rmtree(folder)
    if run.returncode != 0:
        pytest.fail("{} ended with code {}:\n{}".format(script, run.returncode, run.stdout[-5000:]), pytrace=False)


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the list of files in git")
def test_all_listed():
    """A new example has to be in one of the lists above."""
    files = subprocess.run(["git", "ls-files", "examples/*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert {k[len("examples/") : -len(".py")] for k in files} == set(all_scripts + not_run)
