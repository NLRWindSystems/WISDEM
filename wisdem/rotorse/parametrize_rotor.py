import os

import wisdem.commonse.cnumpy as np
from wisdem.commonse.component import STEP, ExplicitComponent
import openmdao.api as om
from wisdem.commonse.cnumpy import PchipInterpolator


def pchip_jacobian(x, y, q):
    """Derivatives of PchipInterpolator(x, y)(q) with respect to the data points and to q.

    A value depends on the two data points on each side of it.  Every fourth data point can therefore be moved at the same
    time, and four complex steps give the derivatives with respect to all of them, including the rules of
    PchipInterpolator for flat data.

    Parameters
    ----------
    x, y : arrays with shapes (n,) and (n,) or (n, curves)
    q : array[points]

    Returns
    -------
    dx, dy : arrays with shape (points, n) or (points, curves, n)
    dq : array with the shape of the values
    """
    n, points = len(x), np.arange(len(q))
    seeds = np.equal.outer(np.arange(n), np.arange(4) + 4 * np.arange((n + 3) // 4)[:, np.newaxis]).any(axis=1)  # (n, 4)
    first = np.clip(np.searchsorted(x, q, side="right") - 1, 0, n - 2) - 1
    moved = PchipInterpolator(x, y[..., np.newaxis] + 1j * STEP * seeds.reshape((n,) + (1,) * (y.ndim - 1) + (4,)))(q)
    dy = np.zeros(y.shape[1:] + (len(q), n))
    dx = np.zeros(dy.shape)
    for c in range(4):
        j = first + (c - first) % 4  # the data point that was moved near each value
        ok = (j >= 0) & (j < n)
        dy[..., points[ok], j[ok]] = moved[ok, ..., c].imag.T / STEP
        dx[..., points[ok], j[ok]] = PchipInterpolator(x + 1j * STEP * seeds[:, c], y)(q)[ok].imag.T / STEP
    if y.ndim == 2:
        dx, dy = np.moveaxis(dx, 0, 1), np.moveaxis(dy, 0, 1)
    return dx, dy, PchipInterpolator(x, y).derivative()(q)


class ParametrizeBladeAero(ExplicitComponent):
    # Openmdao component to parameterize distributed quantities for the outer shape of the wind turbine rotor blades
    def initialize(self):
        self.options.declare("rotorse_options")
        self.options.declare("opt_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.opt_options = self.options["opt_options"]
        n_span = rotorse_options["n_span"]
        self.n_opt_twist = n_opt_twist = self.opt_options["design_variables"]["blade"]["aero_shape"]["twist"]["n_opt"]
        self.n_opt_chord = n_opt_chord = self.opt_options["design_variables"]["blade"]["aero_shape"]["chord"]["n_opt"]

        # Inputs
        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        # # Blade twist
        # self.add_input(
        #     "twist_original",
        #     val=np.zeros(n_span),
        #     units="rad",
        #     desc="1D array of the twist values defined along blade span. The twist is the one defined in the yaml.",
        # )
        self.add_input(
            "s_opt_twist",
            val=np.zeros(n_opt_twist),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade twist angle",
        )
        self.add_input(
            "twist_opt",
            val=np.ones(n_opt_twist),
            units="rad",
            desc="1D array of the twist angle being optimized at the n_opt locations.",
        )
        self.add_input(
            "chord_original",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the chord values defined along blade span. The chord is the one defined in the yaml.",
        )
        self.add_input(
            "s_opt_chord",
            val=np.zeros(n_opt_chord),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis to optimize the blade chord",
        )
        self.add_input(
            "chord_opt",
            val=np.ones(n_opt_chord),
            units="m",
            desc="1D array of the chord being optimized at the n_opt locations.",
        )
        self.add_input(
            "section_offset_y",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. The distribution is the original from the yaml.",
        )
        self.add_input(
            "ac_interp",
            val=np.zeros(n_span),
            desc="1D array of the aerodynamic center of the blade defined along span.",
        )
        # Outputs
        self.add_output(
            "twist_param",
            val=np.zeros(n_span),
            units="rad",
            desc="1D array of the twist values defined along blade span. The twist is the result of the parameterization.",
        )
        self.add_output(
            "chord_param",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the chord values defined along blade span. The chord is the result of the parameterization.",
        )
        self.add_output(
            "section_offset_y_param",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. The distribution is the result of the parameterization.",
        )
        self.add_output(
            "max_chord_constr",
            val=np.zeros(n_opt_chord),
            desc="1D array of the ratio between chord values and maximum chord along blade span.",
        )
        self.add_output(
            "slope_chord_constr",
            val=np.zeros(n_opt_chord-1),
            desc="1D array of the difference between one chord point and the other. It can be used as constraint to achieve monotically increasing and then decreasing chord",
        )
        self.add_output(
            "slope_twist_constr",
            val=np.zeros(n_opt_twist-1),
            desc="1D array of the difference between one twist point and the other. It can be used as constraint to achieve monotically decreasing and then increasing chord",
        )

    def compute(self, inputs, outputs):
        spline = PchipInterpolator
        twist_spline = spline(inputs["s_opt_twist"], inputs["twist_opt"])
        outputs["twist_param"] = twist_spline(inputs["s"])
        chord_spline = spline(inputs["s_opt_chord"], inputs["chord_opt"])
        outputs["chord_param"] = chord_spline(inputs["s"])
        chord_opt = spline(inputs["s"], outputs["chord_param"])
        max_chord = self.opt_options["constraints"]["blade"]["chord"]["max"]
        outputs["max_chord_constr"] = chord_opt(inputs["s_opt_chord"]) / max_chord
        # Define constraint to enforce monothonically increasing and then decreasing blade chord
        # Constraint is satisfied when below 0
        id_max_chord = np.argmax(inputs["chord_opt"])
        slope_chord_constr = np.diff(inputs["chord_opt"])
        # Up to max chord, chord must be increasing (positive diff), after max chord, decreasing (negative diff)
        slope_chord_constr[:id_max_chord] *= -1 
        outputs["slope_chord_constr"] = slope_chord_constr
        # Similarly, define constraint to enforce monothonically decreasing and then increasing blade twist
        id_min_twist = np.argmin(inputs["twist_opt"])
        slope_twist_constr = np.diff(inputs["twist_opt"])
        slope_twist_constr[id_min_twist:] *= -1 
        outputs["slope_twist_constr"] = slope_twist_constr
        # Update section_offset_y
        outputs["section_offset_y_param"] = inputs["section_offset_y"] * outputs["chord_param"] / inputs["chord_original"]
        # Alternative approach following the aerodynamic center, which probably needs some smoothing first though
        # outputs["section_offset_y_param"] = inputs["ac_interp"] * outputs["chord_param"]

    def setup_partials(self):
        self.declare_partials("twist_param", ["s", "s_opt_twist", "twist_opt"])
        self.declare_partials(["chord_param", "section_offset_y_param", "max_chord_constr"], ["s", "s_opt_chord", "chord_opt"])
        diagonal = np.arange(self.options["rotorse_options"]["n_span"])
        self.declare_partials("section_offset_y_param", ["section_offset_y", "chord_original"], rows=diagonal, cols=diagonal)
        for name, n in (("chord", self.n_opt_chord), ("twist", self.n_opt_twist)):
            rows = np.repeat(np.arange(n - 1), 2)
            self.declare_partials("slope_" + name + "_constr", name + "_opt", rows=rows, cols=rows + np.tile([0, 1], n - 1))

    def compute_partials(self, inputs, partials):
        s = inputs["s"]
        ds_opt, dtwist, ds = pchip_jacobian(inputs["s_opt_twist"], inputs["twist_opt"], s)
        partials["twist_param", "s_opt_twist"] = ds_opt
        partials["twist_param", "twist_opt"] = dtwist
        partials["twist_param", "s"] = np.diag(ds)

        s_opt, chord_opt = inputs["s_opt_chord"], inputs["chord_opt"]
        ds_opt, dchord, ds = pchip_jacobian(s_opt, chord_opt, s)
        chord = PchipInterpolator(s_opt, chord_opt)(s)
        dchord = {"s_opt_chord": ds_opt, "chord_opt": dchord, "s": np.diag(ds)}
        max_chord = self.opt_options["constraints"]["blade"]["chord"]["max"]
        offset, original = inputs["section_offset_y"], inputs["chord_original"]
        ds, dparam, ds_opt = pchip_jacobian(s, chord, s_opt)
        direct = {"s_opt_chord": np.diag(ds_opt), "chord_opt": 0.0, "s": ds}
        for wrt, J in dchord.items():
            partials["chord_param", wrt] = J
            partials["max_chord_constr", wrt] = (dparam @ J + direct[wrt]) / max_chord
            partials["section_offset_y_param", wrt] = (offset / original)[:, np.newaxis] * J
        partials["section_offset_y_param", "section_offset_y"] = chord / original
        partials["section_offset_y_param", "chord_original"] = -offset * chord / original**2

        rising = np.where(np.arange(len(chord_opt) - 1) < np.argmax(chord_opt), -1.0, 1.0)
        partials["slope_chord_constr", "chord_opt"] = np.c_[-rising, rising].ravel()
        falling = np.where(np.arange(len(inputs["twist_opt"]) - 1) < np.argmin(inputs["twist_opt"]), 1.0, -1.0)
        partials["slope_twist_constr", "twist_opt"] = np.c_[-falling, falling].ravel()


class ParametrizeBladeStruct(ExplicitComponent):
    # Openmdao component to parameterize distributed quantities for the structural design of the wind turbine rotor blades
    def initialize(self):
        self.options.declare("rotorse_options")
        self.options.declare("opt_options")

    def setup(self):
        rotorse_options = self.options["rotorse_options"]
        self.opt_options = opt_options = self.options["opt_options"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_layers = n_layers = rotorse_options["n_layers"]
        # Inputs
        self.add_input(
            "s",
            val=np.zeros(n_span),
            desc="1D array of the non-dimensional spanwise grid defined along blade axis (0-blade root, 1-blade tip)",
        )
        self.add_input(
            "layer_thickness_original",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the thickness of the layers of the blade structure. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )

        for i in range(n_layers):
            self.add_input(
                "s_opt_layer_%d"%i,
                val=np.ones(opt_options["design_variables"]["blade"]["n_opt_struct"][i]),
            )
            self.add_input(
                "layer_%d_opt"%i,
                units="m",
                val=np.ones(opt_options["design_variables"]["blade"]["n_opt_struct"][i]),
            )

        # Outputs
        self.add_output(
            "layer_thickness_param",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the thickness of the layers of the blade structure after the parametrization. The first dimension represents each layer, the second dimension represents each entry along blade span.",
        )

    def compute(self, inputs, outputs):

        for i in range(self.n_layers):
            opt_m_interp = PchipInterpolator(inputs["s_opt_layer_%d"%i], inputs["layer_%d_opt"%i])(inputs["s"])
            outputs["layer_thickness_param"][i, :] = opt_m_interp

    def setup_partials(self):
        n_span = self.n_span
        self.declare_partials("layer_thickness_param", "s", rows=np.arange(self.n_layers * n_span), cols=np.tile(np.arange(n_span), self.n_layers))
        for i in range(self.n_layers):
            n_opt = self.opt_options["design_variables"]["blade"]["n_opt_struct"][i]
            rows, cols = np.indices((n_span, n_opt))
            wrt = ["s_opt_layer_%d" % i, "layer_%d_opt" % i]
            self.declare_partials("layer_thickness_param", wrt, rows=i * n_span + rows.ravel(), cols=cols.ravel())

    def compute_partials(self, inputs, partials):
        ds = np.zeros((self.n_layers, self.n_span))
        grids = {}  # layers with the same optimization points are done together
        for i in range(self.n_layers):
            grids.setdefault(inputs["s_opt_layer_%d" % i].tobytes(), []).append(i)
        for layers in grids.values():
            y = np.stack([inputs["layer_%d_opt" % i] for i in layers], axis=1)
            dx, dy, dq = pchip_jacobian(inputs["s_opt_layer_%d" % layers[0]], y, inputs["s"])
            ds[layers, :] = dq.T
            for k, i in enumerate(layers):
                partials["layer_thickness_param", "s_opt_layer_%d" % i] = dx[:, k].ravel()
                partials["layer_thickness_param", "layer_%d_opt" % i] = dy[:, k].ravel()
        partials["layer_thickness_param", "s"] = ds.ravel()


class ComputeReynolds(ExplicitComponent):
    def initialize(self):
        self.options.declare("n_span")

    def setup(self):
        n_span = self.options["n_span"]

        self.add_input("rho", val=0.0, units="kg/m**3")
        self.add_input("mu", val=1.81e-5, units="kg/(m*s)", desc="Dynamic viscosity of air")
        self.add_input("chord", val=np.zeros((n_span)), units="m")
        self.add_input("r_blade", val=np.zeros(n_span), units="m",
            desc="1D array of the dimensional spanwise grid defined along the rotor (hub radius to blade tip projected on the plane)",
        )
        self.add_input("rotor_diameter", val=0.0, units="m",
            desc="Diameter of the wind turbine rotor specified by the user, defined as 2 x (Rhub + blade length along z) * cos(precone).",
        )
        self.add_input("maxOmega", val=0.0, units="rad/s", desc="Maximum allowed rotor speed.")
        self.add_input("V_out", val=0.0, units="m/s", desc="Cut out wind speed. This is the wind speed where region III ends.")

        self.add_output("Re", val=np.zeros((n_span)), ref=1.0e6)
        
    def compute(self, inputs, outputs):
        # Note that we used to use ccblade outputs of local wind speed at the rated condition
        # This is more accurate, of course, but creates an implicit feedback loop in the code
        # This way gets an order-of-magnitude estimate for Reynolds number, which is really all that is needed

        max_local_TS = inputs["maxOmega"] * inputs["r_blade"]
        max_local_V = np.sqrt(inputs["V_out"]**2 + max_local_TS**2)
        outputs["Re"] = np.nan_to_num(
            inputs["rho"] * max_local_V * inputs["chord"] / inputs["mu"]
        )

    def setup_partials(self):
        diagonal = np.arange(self.options["n_span"])
        self.declare_partials("Re", ["rho", "mu", "maxOmega", "V_out"], rows=diagonal, cols=0 * diagonal)
        self.declare_partials("Re", ["chord", "r_blade"], rows=diagonal, cols=diagonal)

    def compute_partials(self, inputs, partials):
        rho, mu, omega, V_out = (inputs[k][0] for k in ("rho", "mu", "maxOmega", "V_out"))
        chord, r = inputs["chord"], inputs["r_blade"]
        V = np.sqrt(V_out**2 + (omega * r) ** 2)
        slope = rho * chord / mu / np.where(V > 0.0, V, 1.0)
        partials["Re", "rho"] = V * chord / mu
        partials["Re", "mu"] = -rho * V * chord / mu**2
        partials["Re", "chord"] = rho * V / mu
        partials["Re", "V_out"] = slope * V_out
        partials["Re", "maxOmega"] = slope * omega * r**2
        partials["Re", "r_blade"] = slope * omega**2 * r
