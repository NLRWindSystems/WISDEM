"""Stress in the shaft and bedplate for loads of 1 at the hub, for fatigue with the loads of the module RAWT."""

import numpy as np
import openmdao.api as om

from wisdem.commonse.component import MatrixFreeComponent
from wisdem.drivetrainse import drive_structure as ds
from wisdem.drivetrainse.drive_structure import find_nearest, tube_prop

ANGLES = 8  # places around the tube of a bedplate
CORNERS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])  # of an I-beam
PLACES = {True: (8, 15 * ANGLES), False: (8, 22 * len(CORNERS))}  # in shaft and bedplate, with and without direct drive


class LoadFactors(MatrixFreeComponent):
    """Stress along the main shaft and the bedplate for each of the six loads at the hub, from the models of DriveSE for loads of 1.

    They have the size effect of S-N curves, (t / 25 mm)^k with the thickness t of the wall, not below 25 mm.  The axes are those of the shaft at the hub: x along
    the shaft, z up.  The derivatives are finite differences along the design variables.

    Inputs
    ------
    Those of the components of DriveSE for shaft and bedplate, without the loads

    Returns
    -------
    lss_load2stress : numpy array[2*(n_lss-1), 3, 6], [1/m**2]
        at both ends of each element of the shaft between the hub and the second bearing, and zero beyond it.  The stress is that of the first row, plus the second
        times the cosine of the azimuth and the third times its sine, for a place at the top when the azimuth is zero
    bedplate_load2stress : numpy array[n_place, 6], [1/m**2]
        at the second ends of the elements, for the corners of both I-beams, or for 8 places around the tube of a direct-drive turbine
    """

    derivative_method = "fd"
    fd_step = 1e-6
    few = 0

    def initialize(self):
        self.options.declare("modeling_options")  # of DriveSE
        self.options.declare("direct_drive")
        self.options.declare("size_exponents", default=(0.0, 0.0), desc="k for the shaft and for the bedplate")

    def setup(self):
        o = dict(modeling_options=self.options["modeling_options"])
        direct = self.options["direct_drive"]
        n = 7  # six loads, and none
        self.inner = p = om.Problem(reports=False)
        both = dict(promotes_inputs=["*"], promotes_outputs=["F_*", "M_*"])
        p.model.add_subsystem("lss", ds.Hub_Rotor_LSS_Frame(n_dlcs=n, direct_drive=direct, **o), **both)
        if direct:
            p.model.add_subsystem("last", ds.Nose_Stator_Bedplate_Frame(n_dlcs=n, **o), promotes_inputs=["*"])
        else:
            p.model.add_subsystem("hss", ds.HSS_Frame(n_dlcs=n, **o), **both)
            p.model.add_subsystem("last", ds.Bedplate_IBeam_Frame(n_dlcs=n, **o), promotes_inputs=["*"])
        p.setup()
        p.final_setup()
        load = 1e5 * np.eye(6, n)
        p["F_aero_hub"], p["M_aero_hub"] = load[:3], load[3:]
        p["hub_system_mass"], p["blades_mass"] = 0.0, 0.0  # they are part of the loads at the hub
        given = {"F_aero_hub", "M_aero_hub", "hub_system_mass", "blades_mass", "upwind"}
        made = {k for c in p.model.system_iter(recurse=False) for k in c._var_rel_names["output"]}
        self.names = []
        for c in p.model.system_iter(recurse=False):
            for k in c._var_rel_names["input"]:
                if k not in given and k not in made and k not in self.names:
                    meta = c._var_rel2meta[k]
                    self.add_input(k, val=np.array(meta["val"]), units=meta["units"])
                    self.names.append(k)
        self.add_discrete_input("upwind", True)
        self.add_output("lss_load2stress", val=np.zeros((2 * (len(p["s_lss"]) - 1), 3, 6)), units="1/m**2")
        n_element = len(p["s_nose"]) + len(p["x_bedplate"]) - 2 if direct else 2 * len(p["s_drive"]) - 2
        self.add_output("bedplate_load2stress", val=np.zeros((n_element * (ANGLES if direct else len(CORNERS)), 6)), units="1/m**2")

    def setup_partials(self):
        self.declare_partials("*", "*")

    def _size(self, thickness, part):
        return np.maximum(thickness / 0.025, 1.0) ** self.options["size_exponents"][part]

    def shaft(self, x):
        """Factors for the shaft.  The first bearing takes forces, and the second one moments, so the moment is constant between them."""
        s, tube = x["s_lss"], tube_prop(x["s_lss"], np.flip(x["lss_diameter"]), np.flip(x["lss_wall_thickness"]))
        i1, i2 = (find_nearest(s, x[k][0]) for k in ("s_mb1", "s_mb2"))
        out = np.zeros(self._outputs["lss_load2stress"].shape)
        for e in range(i2, len(s) - 1):
            for k, node in enumerate((e, e + 1)):
                arm = 0.5 * x["hub_diameter"][0] + s[-1] - s[max(node, i1)]  # from the center of the hub
                by_moment = 1 / tube.S[e]
                out[2 * e + k, 0, 0] = 1 / tube.Area[e]
                # moments about y and z at this place: My + arm Fz, Mz - arm Fy
                out[2 * e + k, 1, [2, 4]] = arm * by_moment, by_moment
                out[2 * e + k, 2, [1, 5]] = arm * by_moment, -by_moment
            out[[2 * e, 2 * e + 1]] *= self._size(tube.t[e], 0)
        return out

    def _results(self, x, upwind):
        p = self.inner
        for k in self.names:
            p[k] = x[k]
        p["upwind"] = upwind
        p.run_model()
        last = p.model.last
        model, section = last.model(last._inputs, upwind)[:2]
        f = np.array([model.static(k).end_forces[:, 6:] for k in range(7)])  # (case, element, 6)
        if self.options["direct_drive"]:
            a = 2 * np.pi * np.arange(ANGLES) / ANGLES
            by_moment = 1 / section.S
            curved = last.curved_beam(last._inputs)
            k = len(curved) - 1
            by_moment[:k] = np.maximum(by_moment[:k], 0.5 * (curved[1:] + curved[:-1]))
            stress = f[:, :, None, 0] / section.Area[:, None] + by_moment[:, None] * (f[:, :, None, 4] * np.cos(a) + f[:, :, None, 5] * np.sin(a))
            stress = stress * self._size(section.t, 1)[:, None]
        else:
            f = f[:, : 2 * len(p["s_drive"]) - 2]
            stress = f[:, :, None, 0] / section.Area + f[:, :, None, 4] * CORNERS[:, 0] / section.Sx + f[:, :, None, 5] * CORNERS[:, 1] / section.Sy
            stress = stress * self._size(x["bedplate_flange_thickness"][0], 1)
        stress = stress.reshape(7, -1)
        return {"lss_load2stress": self.shaft(x), "bedplate_load2stress": (stress[:6] - stress[6]).T / 1e5}

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        self._now = self._results(inputs, discrete_inputs["upwind"])
        for k, v in self._now.items():
            outputs[k] = v

    def directional_derivative(self, inputs, direction):
        size = max(np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items())
        h = self.fd_step / size
        upwind = self._discrete_inputs["upwind"]
        y = [self._results({k: inputs[k] + s * h * direction[k] if k in direction else inputs[k] for k in self.names}, upwind) for s in (-1, 1)]
        return {k: (y[1][k] - y[0][k]) / (2 * h) for k in y[0]}
