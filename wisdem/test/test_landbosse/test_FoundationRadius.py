import numpy as np
import pytest

from wisdem.landbosse.model.FoundationCost import FoundationCost


def size_foundation(mass_tonne, arm=1.0):
    """Runs the sizing of the foundation for a tower of three sections and a rotor nacelle assembly."""
    inputs = {
        "Mass tonne": np.array([*[mass_tonne / 6] * 3, mass_tonne / 2]),
        "Section height m": np.array([26.7, 53.3, 80.0, 80.0]),
        "Lever arm m": arm * np.array([13.3, 40.0, 66.7, 80.0]),
        "Surface area sq m": np.array([115.0, 107.0, 93.0, 100.0]),
        "Coeff drag (installed)": np.array([0.0, 0.0, 0.0, 1.0]),
        "Multplier drag rotor": np.array([0.0, 0.0, 0.0, 1.0]),
        "Multiplier tower drag": np.array([1.0, 1.0, 1.0, 0.0]),
        "gust_velocity_m_per_s": 60.0,
        "rated_thrust_N": 742e3,
        "bearing_pressure_n_m2": 244200,
        "depth": 3.0,
    }
    model = FoundationCost(input_dict={}, output_dict={}, project_name="test")
    return inputs, model.calculate_foundation_load(inputs, {})


def eccentricity(radius, inputs, outputs):
    """Governing moment over the vertical force, Eqs. 9 and 20 of the technical report."""
    unit_weight = 0.55 * 17.3e3 + 0.45 * 23.6e3
    dead_load = 1e3 * outputs["F_dead_kN_per_turbine"]
    return 1e3 * outputs["M_tot_kN_m_per_turbine"] / (np.pi * radius**2 * inputs["depth"] * unit_weight + dead_load)


@pytest.mark.parametrize("mass_tonne", [100.0, 250.0, 500.0, 1000.0, 5000.0])
def test_radius_prevents_gapping(mass_tonne):
    """The chosen radius satisfies e(r) <= r / 3, whichever criterion governs."""
    inputs, outputs = size_foundation(mass_tonne)
    radius = outputs["Radius_m"]
    assert eccentricity(radius, inputs, outputs) <= radius / 3 * (1 + 1e-4)


def test_gapping_radius():
    """Gapping is solved if the other criteria do not prevent it, and is no criterion if they do."""
    inputs, outputs = size_foundation(250.0)
    radius = outputs["Radius_g_m"]
    assert radius > max(outputs["Radius_o_m"], outputs["Radius_s_m"])
    assert eccentricity(radius, inputs, outputs) == pytest.approx(radius / 3, rel=1e-4)

    # Without a lever arm the lateral force governs
    inputs, outputs = size_foundation(100.0, arm=0.01)
    assert outputs["Radius_s_m"] > outputs["Radius_o_m"]
    assert outputs["Radius_g_m"] == 0
