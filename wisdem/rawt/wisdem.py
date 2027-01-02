"""Stress factors for `fatigue.Detail` from WISDEM.  Only `bedplate_factors` needs WISDEM itself.

WISDEM gives the loads in a blade with the opposite sign of RAWT, where moments bend the tip downwind and toward the leading edge, and the force
pulls.  Stresses are positive for tension in both.  For the shaft see `fatigue.shaft_factors`: the first value of `lss_axial_load2stress` is 1 / area, and the fifth
1 / section modulus.
"""

import numpy as np


def strain_factors(x, y, EA, EI11, EI22, alpha):
    """Strain at points of the sections of a blade by the moments about x and y and the force along z, (section, 3).

    Inputs are those of WISDEM's component `strains`: x toward the suction side and y toward the trailing edge from the elastic center (m), and the stiffness of each
    section, with the angle alpha (deg) of its main axes.  The loads need the option axes="section" of `RotorFatigue`.
    """
    c, s = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    a, b = y * c + x * s, x * c - y * s
    by_x = c * a / EI22 - s * b / EI11
    by_y = -c * b / EI11 - s * a / EI22
    by_z = 1 / EA * np.ones(np.shape(by_x))
    return np.stack((by_x, by_y, by_z), axis=-1)


def blade_factors(load2stress):
    """The same for stress, from outputs of WISDEM such as `axial_root_sparU_load2stress` (6,) or (section, 6)."""
    return -np.asarray(load2stress)[..., [3, 4, 2]]


def bedplate_factors(drivetrain, angles=8):
    """Stress along the bedplate from the loads at the hub: factors (place, 6), and the constant stress by the weights without hub and blades (place,).

    drivetrain : DrivetrainSE
        after a run.  Its models of shaft and bedplate are run again for loads of 1, one at a time.
    angles : int
        places around the tubes of a direct-drive turbine.  A bedplate of two I-beams has its corners.

    The places are those of WISDEM: the second ends of the elements of the frame, times the angles or corners.  The stress is along the element.
    """
    import openmdao.api as om

    parts = {k: getattr(drivetrain, k, None) for k in ("lss", "hss", "bed", "nose")}
    unit, n = 1e5, 7
    p = om.Problem(reports=False)
    for name, old in parts.items():
        if old is None:
            continue
        options = {k: old.options[k] for k in ("modeling_options", "direct_drive") if k in old.options}
        p.model.add_subsystem(name, type(old)(n_dlcs=n, **options), promotes_inputs=["*"], promotes_outputs=["F_*", "M_*"] if name in ("lss", "hss") else None)
    p.setup()
    p.final_setup()
    for name, old in parts.items():
        if old is None:
            continue
        new = getattr(p.model, name)
        for k in new._var_rel_names["input"]:
            if new._inputs[k].shape[-1:] != (n,):
                p[k] = old._inputs[k]
        p["upwind"] = old._discrete_inputs["upwind"]
    load = unit * np.eye(6, n)  # and none in the last case
    p["F_aero_hub"], p["M_aero_hub"] = load[:3], load[3:]
    p["hub_system_mass"], p["blades_mass"] = 0.0, 0.0  # they are part of the loads at the hub
    p.run_model()
    last = p.model.bed if parts["bed"] is not None else p.model.nose
    model, section, _ = last.model(last._inputs, last._discrete_inputs["upwind"])
    f = np.array([model.static(k).end_forces[:, 6:] for k in range(n)])  # (case, element, 6)
    if parts["bed"] is not None:
        f = f[:, : 2 * len(p["s_drive"]) - 2]
        corner = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        area, y, z = section.Area, corner[:, 0] / section.Sx, corner[:, 1] / section.Sy
        stress = f[:, :, None, 0] / area + f[:, :, None, 4] * y + f[:, :, None, 5] * z
    else:
        a = 2 * np.pi * np.arange(angles) / angles
        by_moment = 1 / section.S
        curved = last.curved_beam(last._inputs)
        k = len(curved) - 1
        by_moment[:k] = np.maximum(by_moment[:k], 0.5 * (curved[1:] + curved[:-1]))
        stress = f[:, :, None, 0] / section.Area[:, None] + by_moment[:, None] * (f[:, :, None, 4] * np.cos(a) + f[:, :, None, 5] * np.sin(a))
    stress = stress.reshape(n, -1)
    return (stress[:6] - stress[6]).T / unit, stress[6]

