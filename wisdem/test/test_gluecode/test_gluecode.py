import shutil
import unittest
from pathlib import Path

import pytest
import yaml
from numpy.testing import assert_allclose

import wisdem.inputs as sch
from wisdem.glue_code.runWISDEM import run_wisdem

test_dir = Path(__file__).parents[3] / "examples" / "02_reference_turbines"
fname_analysis_options = test_dir / "analysis_options.yaml"


@pytest.fixture(scope="function")
def no_wombat_model_file(tmp_path_factory, model_file):
    """Create a temporary second configuration without the OpEx flag set to False."""
    temp_dir = tmp_path_factory.mktemp("temp_dir")
    modeling_options = sch.load_modeling_yaml(test_dir / model_file)
    new_model_file = Path(model_file)
    new_model_file = temp_dir / new_model_file.with_stem(Path(model_file).stem + "_no_wombat")
    modeling_options["WISDEM"]["OpEx"] = {"flag": False}
    new_model_file = sch.write_modeling_yaml(modeling_options, str(new_model_file))
    yield new_model_file
    shutil.rmtree(str(temp_dir))


@pytest.mark.parametrize(
    "corrections, blade_mass, lcoe, tip_deflection",
    [(True, 16240.484862987, 53.486137, 4.484776), (False, 16485.735184961, 53.493821, 4.450547)],
    ids=["corrected", "original PreComp"],
)
def test_5MW(corrections, blade_mass, lcoe, tip_deflection, tmp_path):
    """NREL 5 MW turbine test, with the corrected section properties and with those of the original PreComp."""
    fname_wt_input = test_dir / "nrel5mw.yaml"
    modeling_options = sch.load_modeling_yaml(test_dir / "modeling_options_nrel5.yaml")
    modeling_options["WISDEM"]["RotorSE"]["precomp_corrections"] = corrections
    fname_modeling_options = sch.write_modeling_yaml(modeling_options, str(tmp_path / "modeling_options_nrel5.yaml"))

    wt_opt, _, _ = run_wisdem(fname_wt_input, fname_modeling_options, fname_analysis_options)

    assert wt_opt["rotorse.rp.AEP"][0] * 1.0e-6 == pytest.approx(24.095456, abs=0.01)
    assert wt_opt["rotorse.blade_mass"][0] == pytest.approx(blade_mass, abs=0.01)
    assert wt_opt["financese.lcoe"][0] * 1.0e3 == pytest.approx(lcoe, abs=0.001)
    assert wt_opt["rotorse.rs.tip_pos.tip_deflection"][0] == pytest.approx(tip_deflection, abs=0.001)
    assert wt_opt["towerse.z_param"][-1] == pytest.approx(87.6, abs=0.01)


@pytest.mark.parametrize("model_file", ["modeling_options_iea15.yaml"])
def test_15MW(no_wombat_model_file, subtests):
    """IEA 15 MW turbine test."""
    fname_wt_input = test_dir / "IEA-15-240-RWT.yaml"
    fname_modeling_options = test_dir / "modeling_options_iea15.yaml"
    wt_opt, _, _ = run_wisdem(fname_wt_input, fname_modeling_options, fname_analysis_options)

    with subtests.test("Check WOMBAT-based OpEx effects on LCOE"):
        assert wt_opt["rotorse.rp.AEP"][0] * 1.0e-6 == pytest.approx(77.061197, abs=0.1)
        assert wt_opt["rotorse.blade_mass"][0] == pytest.approx(
            66921.570069244, abs=1
        )  # new value: corrections of PreComp
        assert wt_opt["financese.lcoe"][0] * 1.0e3 == pytest.approx(77.242696, abs=1.0)  # with weather and availability
        assert wt_opt["rotorse.rs.tip_pos.tip_deflection"][0] == pytest.approx(23.326948, abs=0.1)
        assert wt_opt["towerse.z_param"][-1] == pytest.approx(144.386, abs=0.001)

    wt_opt, _, _ = run_wisdem(fname_wt_input, no_wombat_model_file, fname_analysis_options)
    with subtests.test("Check fixed assumption OpEx effects on LCOE"):
        assert wt_opt["rotorse.rp.AEP"][0] * 1.0e-6 == pytest.approx(77.061197, abs=0.1)
        assert wt_opt["rotorse.blade_mass"][0] == pytest.approx(
            66921.570069244, abs=1
        )  # new value: corrections of PreComp
        assert wt_opt["financese.lcoe"][0] * 1.0e3 == pytest.approx(77.041991, abs=1.0)
        assert wt_opt["rotorse.rs.tip_pos.tip_deflection"][0] == pytest.approx(23.326948, abs=0.1)
        assert wt_opt["towerse.z_param"][-1] == pytest.approx(144.386, abs=0.001)


@pytest.mark.parametrize("model_file", ["modeling_options_iea3p4.yaml"])
def test_3p4MW(no_wombat_model_file, subtests):
    """IEA 3.4 MW turbine test."""
    fname_wt_input = test_dir / "IEA-3p4-130-RWT.yaml"
    fname_modeling_options = test_dir / "modeling_options_iea3p4.yaml"
    wt_opt, _, _ = run_wisdem(fname_wt_input, fname_modeling_options, fname_analysis_options)

    with subtests.test("Check WOMBAT-based OpEx effects on LCOE"):
        assert wt_opt["rotorse.rp.AEP"][0] * 1.0e-6 == pytest.approx(13.566422, abs=0.1)
        assert wt_opt["rotorse.blade_mass"][0] == pytest.approx(
            14302.802563282, abs=0.1
        )  # new value: corrections of PreComp
        assert wt_opt["financese.lcoe"][0] * 1.0e3 == pytest.approx(37.358043, abs=0.1)  # with availability
        assert wt_opt["rotorse.rs.tip_pos.tip_deflection"][0] == pytest.approx(7.755240, abs=0.1)
        assert wt_opt["towerse.z_param"][-1] == pytest.approx(107.563, abs=0.001)

    wt_opt, _, _ = run_wisdem(fname_wt_input, no_wombat_model_file, fname_analysis_options)
    with subtests.test("Check fixed assumption OpEx effects on LCOE"):
        assert wt_opt["rotorse.rp.AEP"][0] * 1.0e-6 == pytest.approx(13.566422, abs=0.1)
        assert wt_opt["rotorse.blade_mass"][0] == pytest.approx(
            14302.802563282, abs=0.1
        )  # new value: corrections of PreComp
        assert wt_opt["financese.lcoe"][0] * 1.0e3 == pytest.approx(39.672767, abs=0.1)
        assert wt_opt["rotorse.rs.tip_pos.tip_deflection"][0] == pytest.approx(7.755240, abs=0.1)
        assert wt_opt["towerse.z_param"][-1] == pytest.approx(107.563, abs=0.001)


@pytest.mark.parametrize("model_file", ["modeling_options_iea15.yaml"])
def test_downwind(no_wombat_model_file, tmp_path):
    """The same rotor on the other side of the tower is a mirror image."""
    turbine = yaml.safe_load((test_dir / "IEA-15-240-RWT.yaml").read_text())
    turbine["assembly"]["rotor_orientation"] = "Downwind"
    prebend = turbine["components"]["blade"]["reference_axis"]["x"]
    prebend["values"] = [-x for x in prebend["values"]]
    fname_downwind = tmp_path / "downwind.yaml"
    fname_downwind.write_text(yaml.safe_dump(turbine))

    up, _, _ = run_wisdem(test_dir / "IEA-15-240-RWT.yaml", no_wombat_model_file, fname_analysis_options)
    down, _, _ = run_wisdem(str(fname_downwind), no_wombat_model_file, fname_analysis_options)

    # The aerodynamics are the same, seen from above
    assert_allclose(down["rotorse.rp.AEP"], up["rotorse.rp.AEP"], rtol=1e-6)
    side = [1.0, 1.0, -1.0]
    assert_allclose(down["rotorse.rs.aero_hub_loads.Fhub"], up["rotorse.rs.aero_hub_loads.Fhub"] * side, rtol=1e-6)
    assert_allclose(down["rotorse.rs.aero_hub_loads.Mhub"], up["rotorse.rs.aero_hub_loads.Mhub"] * side, rtol=1e-6)

    # So are the places of the masses
    assert_allclose(down["drivese.blades_cm"], up["drivese.blades_cm"], rtol=1e-6)
    assert_allclose(down["drivese.rna_cm"][0], -up["drivese.rna_cm"][0], rtol=2e-3)
    assert_allclose(down["drivese.rna_cm"][2], up["drivese.rna_cm"][2], rtol=2e-3)
    assert_allclose(down["tcons.blade_tip_tower_clearance"], up["tcons.blade_tip_tower_clearance"], rtol=1e-6)

    # The centrifugal loads relieve the blades, and the wind bends them away from the tower
    assert abs(down["rotorse.rs.frame.root_M"][1]) < 0.9 * abs(up["rotorse.rs.frame.root_M"][1])
    assert up["tcons.tip_deflection_ratio"][0] > 0.0 > down["tcons.tip_deflection_ratio"][0]
