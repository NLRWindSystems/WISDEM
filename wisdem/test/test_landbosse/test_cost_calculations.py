"""Tests of calculations inside of the cost modules, which do not need the proprietary data."""

import numpy as np
import pandas as pd
import pytest
import openmdao.api as om

from wisdem.landbosse.model.CollectionCost import ArraySystem
from wisdem.landbosse.model.WeatherDelay import WeatherDelay
from wisdem.landbosse.model.ErectionCost import ErectionCost
from wisdem.landbosse.model.FoundationCost import FoundationCost
from wisdem.landbosse.model.SitePreparationCost import SitePreparationCost
from wisdem.landbosse.landbosse_omdao.landbosse import LandBOSSE


def run(monkeypatch, crews=1, **inputs):
    """Runs LandBOSSE with the public data, and returns the instances of the modules that it used."""
    modules = {}

    for cls in (ArraySystem, ErectionCost, FoundationCost, SitePreparationCost):

        def run_module(self, original=cls.run_module):
            if not modules:  # all modules share the inputs
                crew = self.input_dict["crew"].copy()
                crew.loc[crew["Crew type ID"] == "M0", "Number of workers"] *= crews
                self.input_dict["crew"] = crew
            modules[type(self).__name__] = self
            return original(self)

        monkeypatch.setattr(cls, "run_module", run_module)

    problem = om.Problem(reports=False)
    problem.model = LandBOSSE()
    problem.setup()
    for name, value in inputs.items():
        problem.set_val(name, value)
    problem.run_model()
    return modules


def test_rebar_mass():
    """One cubic meter of concrete has 1.2% of steel, and its mass is in short tons."""
    output = {"foundation_volume_concrete_m3_per_turbine": 1.0, "excavated_volume_m3": 1.0}
    instance = FoundationCost(input_dict={}, output_dict={}, project_name="test")
    instance.estimate_material_needs_per_turbine({}, output)
    needs = output["material_needs_per_turbine"]
    rebar = needs[needs.iloc[:, 0] == "Steel - rebar"].iloc[0]
    assert rebar.iloc[2] == "ton (short)"
    assert rebar.iloc[1] * 907.185 == pytest.approx(0.012 * 7850)


def test_management_crew(monkeypatch):
    """Two managers cost twice as much as one."""
    key = "managament_crew_cost_before_wind_delay"
    names = ("FoundationCost", "SitePreparationCost", "ArraySystem")
    one = run(monkeypatch)
    one = {name: one[name].output_dict[key] for name in names}
    two = run(monkeypatch, crews=2)
    for name in names:
        assert one[name] > 0
        assert two[name].output_dict[key] == pytest.approx(2 * one[name]), name


def test_road_mobilization(monkeypatch):
    """Mobilization is 5% of the other road costs."""
    site = run(monkeypatch)["SitePreparationCost"]
    # The manager changes the other costs afterwards
    cost = site.calculate_costs(site.input_dict, site.output_dict)
    mobilization = cost["Type of cost"] == "Mobilization"
    total = cost.loc[~mobilization, "Cost USD"].sum()
    assert cost.loc[mobilization, "Cost USD"].sum() == pytest.approx(0.05 * total)


@pytest.mark.parametrize("nacelle_mass", [50e3, 180e3])
def test_offload_height(monkeypatch, nacelle_mass):
    """Offloading happens at the height of the component on its truck, also if one of the cranes is too small."""
    erection = run(monkeypatch, nacelle_mass=nacelle_mass)["ErectionCost"]
    heights = []

    def delay(inputs, outputs):
        heights.append(inputs["wind_height_of_interest_m"])
        outputs["wind_delays"] = [0]

    monkeypatch.setitem(erection.calculate_wind_delay_by_component.__func__.__globals__, "WeatherDelay", delay)
    cranes = erection.calculate_wind_delay_by_component()
    offload = (cranes["Operation"] == "Offload").to_numpy()
    assert offload.any() and not offload.all()
    column = np.where(offload, cranes["Section height m"], cranes["Lift height m"])
    np.testing.assert_allclose(heights, (column + cranes["Offload hook height m"]).astype(float))


@pytest.mark.parametrize(
    "speeds, expected",
    [
        ([0, 9, 9, 0, 9, 0], [2, 1]),
        ([0, 9, 9, 0, 9, 9], [2, 2]),  # continues until the end
        ([0, 9, 9, 9, 9, 9], [5]),
        ([0, 0, 0, 0, 0, 0], [0]),
    ],
)
def test_delay_until_the_end(speeds, expected):
    """A delay that is not over at the end of the mission counts as well."""
    outputs = {}
    inputs = {
        "weather_window": pd.DataFrame({"Speed m per s": np.array(speeds, dtype=float)}),
        "start_delay_hours": 0,
        "mission_time_hours": len(speeds),
        "critical_wind_speed_m_per_s": 8.0,
        "wind_height_of_interest_m": 100,
        "wind_shear_exponent": 0.2,
    }
    WeatherDelay(inputs, outputs)
    assert outputs["wind_delays"] == expected
