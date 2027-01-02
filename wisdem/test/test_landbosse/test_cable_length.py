import numpy as np
import pytest

from wisdem.landbosse.model.CollectionCost import ArraySystem


def test_one_string():
    """With one string, the distance to the substation is an input in km."""
    length = ArraySystem.calc_cable_len_to_substation(0.4, 4, 10, 1, 100.0)
    assert length == pytest.approx(0.4)


def test_several_strings():
    """With several strings, the spacings in rotor diameters give the distance in km."""
    length = ArraySystem.calc_cable_len_to_substation(0.4, 4, 10, 2, 100.0)
    per_diameter = ArraySystem.calc_cable_len_to_substation(0.4, 4, 10, 2, 1000.0)
    assert length == pytest.approx(per_diameter / 10)
    assert length > np.hypot(1.0, 0.0)
