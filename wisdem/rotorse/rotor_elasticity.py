import copy
from types import SimpleNamespace

import wisdem.commonse.cnumpy as np
from openmdao.api import Group
from wisdem.commonse.cnumpy import PchipInterpolator

from wisdem.precomp import PreComp, Profile, CompositeSection, Orthotropic2DMaterial
from wisdem.precomp.corrections import NEW_OUTPUTS
from wisdem.precomp.section_derivatives import OUTPUTS, arc_jacobian, profile_jacobian, section_jacobian, section_shear, section_values
from wisdem.precomp.shear_flow import SHEAR_OUTPUTS
from wisdem.rotorse.deflected_blade import blade_deflects
from wisdem.rotorse.parametrize_rotor import pchip_jacobian
from wisdem.commonse.utilities import arc_length, trapz_deriv
from wisdem.precomp.precomp_to_beamdyn import corrected_K, pc2bd_K, pc2bd_I, TransformCrossSectionMatrix
from wisdem.commonse.component import ExplicitComponent
import logging
logger = logging.getLogger("wisdem/weis")


def corrects_precomp(rotorse_options):
    """Whether the section properties contain the corrections of precomp/corrections.py"""
    return rotorse_options.get("precomp_corrections", True)


def shear_names(rotorse_options):
    """Names of the results of the shear flow in the walls that are not among those of PreComp.  With the corrections, its torsional
    stiffness and shear center are GJ, x_sc and y_sc."""
    if corrects_precomp(rotorse_options):
        return list(NEW_OUTPUTS)
    return list(SHEAR_OUTPUTS) if blade_deflects(rotorse_options) else []


class RunPreComp(ExplicitComponent):
    # Openmdao component to run precomp and generate the elastic properties of a wind turbine blade
    corrected, twists, shear_outputs = False, False, []  # see setup

    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        rotorse_options = self.options["modeling_options"]["WISDEM"]["RotorSE"]
        self.n_span = n_span = rotorse_options["n_span"]
        self.n_webs = n_webs = rotorse_options["n_webs"]
        self.n_layers = n_layers = rotorse_options["n_layers"]
        self.n_xy = n_xy = rotorse_options["n_xy"]  # Number of coordinate points to describe the airfoil geometry
        mat_init_options = self.options["modeling_options"]["materials"]
        self.n_mat = n_mat = mat_init_options["n_mat"]
        self.verbosity = self.options["modeling_options"]["General"]["verbosity"]

        self.te_ss_var = rotorse_options["te_ss"]
        self.te_ps_var = rotorse_options["te_ps"]
        self.spar_cap_ss_var = rotorse_options["spar_cap_ss"]
        self.spar_cap_ps_var = rotorse_options["spar_cap_ps"]
        layers = [name.lower() for name in rotorse_options.get("layer_name", [])]
        for k in ("spar_cap_ss", "spar_cap_ps", "te_ss", "te_ps"):
            if layers and rotorse_options[k].lower() not in layers + ["none"]:
                logger.warning(f"RotorSE: the blade has no layer {rotorse_options[k]} ({k}), so that its strains are those at the nose")

        # Without the corrections, the loads on the bent blade still need the shear center and torsional stiffness from the shear flow
        self.corrected = corrects_precomp(rotorse_options)
        self.twists = blade_deflects(rotorse_options) and not self.corrected
        self.shear_outputs = shear_names(rotorse_options)

        # Outer geometry
        self.add_input(
            "r",
            val=np.zeros(n_span),
            units="m",
            desc="radial locations where blade is defined (should be increasing and not go all the way to hub or tip)",
        )
        self.add_input(
            "theta",
            val=np.zeros(n_span),
            units="deg",
            desc="Twist angle at each section (positive decreases angle of attack)",
        )
        self.add_input("chord", val=np.zeros(n_span), units="m", desc="chord length at each section")
        self.add_input(
            "section_offset_y",
            val=np.zeros(n_span),
            units="m",
            desc="1D array of the airfoil position relative to the reference axis, specifying the distance in meters along the chordline from the reference axis to the leading edge. 0 means that the airfoil is pinned at the leading edge, a positive offset means that the leading edge is upstream of the reference axis in local chordline coordinates, and a negative offset that the leading edge aft of the reference axis.",
        )
        self.add_input("precurve", val=np.zeros(n_span), units="m", desc="precurve at each section")
        self.add_input("presweep", val=np.zeros(n_span), units="m", desc="presweep at each section")
        self.add_input(
            "coord_xy_interp",
            val=np.zeros((n_span, n_xy, 2)),
            desc="3D array of the non-dimensional x and y airfoil coordinates of the airfoils interpolated along span for n_span stations.",
        )

        # Rotor configuration
        self.add_input(
            "uptilt", val=0.0, units="deg", desc="Nacelle uptilt angle. A standard machine has positive values."
        )
        self.add_discrete_input("n_blades", val=3, desc="Number of blades of the rotor.")

        # Inner structure
        self.add_input(
            "web_start_nd",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional start point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1. The first dimension represents each entry along blade span, the second dimension represents each web.",
        )
        self.add_input(
            "web_end_nd",
            val=np.zeros((n_webs, n_span)),
            desc="2D array of the non-dimensional end point defined along the outer profile of a web. The TE suction side is 0, the TE pressure side is 1.  The first dimension represents each entry along blade span, the second dimension represents each web.",
        )
        self.add_input(
            "layer_thickness",
            val=np.zeros((n_layers, n_span)),
            units="m",
            desc="2D array of the thickness of the layers of the blade structure. The first dimension represents each entry along blade span, the second dimension represents each layer.",
        )
        self.add_input(
            "layer_start_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the start_nd_arc of the anchors. The first dimension represents each entry along blade span, the second dimension represents each layer.",
        )
        self.add_input(
            "layer_end_nd",
            val=np.zeros((n_layers, n_span)),
            desc="2D array of the end_nd_arc of the anchors. The first dimension represents each entry along blade span, the second dimension represents each layer.",
        )
        self.add_input(
            "fiber_orientation",
            val=np.zeros((n_layers, n_span)),
            units="deg",
            desc="2D array of the orientation of the layers of the blade structure. The first dimension represents each entry along blade span, the second dimension represents each layer.",
        )
        self.add_discrete_input(
            "build_layer",
            val=-np.ones(n_layers),
            desc="1D array of boolean values indicating how to build a layer.",
        )

        # Materials
        self.add_discrete_input("mat_name", val=n_mat * [""], desc="1D array of names of materials.")
        self.add_discrete_input(
            "orth",
            val=np.zeros(n_mat),
            desc="1D array of flags to set whether a material is isotropic (0) or orthtropic (1). Each entry represents a material.",
        )
        self.add_input(
            "E",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the Youngs moduli of the materials. Each row represents a material, the three columns represent E11, E22 and E33.",
        )
        self.add_input(
            "G",
            val=np.zeros([n_mat, 3]),
            units="Pa",
            desc="2D array of the shear moduli of the materials. Each row represents a material, the three columns represent G12, G13 and G23.",
        )
        self.add_input(
            "nu",
            val=np.zeros([n_mat, 3]),
            desc="2D array of the Poisson ratio of the materials. Each row represents a material, the three columns represent nu12, nu13 and nu23.",
        )
        self.add_input(
            "rho",
            val=np.zeros(n_mat),
            units="kg/m**3",
            desc="1D array of the density of the materials. For composites, this is the density of the laminate.",
        )

        self.add_input(
            "joint_position",
            val=0.0,
            desc="Spanwise position of the segmentation joint.",
        )
        self.add_input("joint_mass", val=0.0, units="kg", desc="Mass of the joint.")

        # Outputs - Distributed beam properties
        self.add_output("z", val=np.zeros(n_span), units="m", desc="locations of properties along beam")
        self.add_output("A", val=np.zeros(n_span), units="m**2", desc="cross sectional area")
        self.add_output("EA", val=np.zeros(n_span), units="N", desc="axial stiffness")
        self.add_output(
            "EIxx",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section lag (edgewise) bending stiffness about the XE axis",
        )
        self.add_output(
            "EIyy",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section flap bending stiffness about the YE axis",
        )
        self.add_output("EIxy", val=np.zeros(n_span), units="N*m**2", desc="Coupled flap-lag stiffness with respect to the XE-YE frame")
        self.add_output("EA_EIxx", val=np.zeros(n_span), units="N*m", desc="Coupled axial-lag stiffness with respect to the XE-YE frame")
        self.add_output("EA_EIyy", val=np.zeros(n_span), units="N*m", desc="Coupled axial-flap stiffness with respect to the XE-YE frame")
        self.add_output("EIxx_GJ", val=np.zeros(n_span), units="N*m**2", desc="Coupled lag-torsion stiffness with respect to the XE-YE frame")
        self.add_output("EIyy_GJ", val=np.zeros(n_span), units="N*m**2", desc="Coupled flap-torsion stiffness with respect to the XE-YE frame ")
        self.add_output("EA_GJ", val=np.zeros(n_span), units="N*m", desc="Coupled axial-torsion stiffness")
        self.add_output(
            "GJ",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section torsional stiffness with respect to the XE-YE frame",
        )
        self.add_output("rhoA", val=np.zeros(n_span), units="kg/m", desc="Section mass per unit length")
        self.add_output("rhoJ", val=np.zeros(n_span), units="kg*m", desc="polar mass moment of inertia per unit length")
        self.add_output(
            "Tw_iner",
            val=np.zeros(n_span),
            units="deg",
            desc="Orientation of the section principal inertia axes with respect the blade reference plane",
        )
        self.add_output(
            "x_tc",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the tension-center offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_tc",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section tension-center with respect to the XR-YR axes",
        )
        self.add_output(
            "x_sc",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the shear-center offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_sc",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section shear-center with respect to the reference frame, XR-YR",
        )
        self.add_output(
            "x_cg",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the center-of-mass offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_cg",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section center of mass with respect to the XR-YR axes",
        )
        self.add_output(
            "flap_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section flap inertia about the Y_G axis per unit length.",
        )
        self.add_output(
            "edge_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section lag inertia about the X_G axis per unit length",
        )
        # self.add_output('eps_crit_spar',    val=np.zeros(n_span), desc='critical strain in spar from panel buckling calculation')
        # self.add_output('eps_crit_te',      val=np.zeros(n_span), desc='critical strain in trailing-edge panels from panel buckling calculation')
        self.add_output(
            "xu_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_output(
            "xl_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_output(
            "yu_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_output(
            "yl_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_output(
            "xu_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_output(
            "xl_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )
        self.add_output(
            "yu_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_output(
            "yl_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )


        self.add_output(
            "sc_ss_mats",
            val=np.zeros((n_span, n_mat)),
            desc="spar cap, suction side,  boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis",
        )
        self.add_output(
            "sc_ps_mats",
            val=np.zeros((n_span, n_mat)),
            desc="spar cap, pressure side, boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis",
        )
        self.add_output(
            "te_ss_mats",
            val=np.zeros((n_span, n_mat)),
            desc="trailing edge reinforcement, suction side,  boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis",
        )
        self.add_output(
            "te_ps_mats",
            val=np.zeros((n_span, n_mat)),
            desc="trailing edge reinforcement, pressure side, boolean of materials in each composite layer spanwise, passed as floats for differentiablity, used for Fatigue Analysis",
        )
        if self.corrected:
            for name, desc in zip(NEW_OUTPUTS, (
                "Shear stiffness for forces at the shear center toward the suction side",
                "Shear stiffness for forces at the shear center toward the trailing edge",
                "Coupling of both shear stiffnesses",
            )):  # fmt: skip
                self.add_output(name, val=np.zeros(n_span), units="N", desc=desc)
        if self.twists:
            self.add_output(
                "GJ_cells",
                val=np.zeros(n_span),
                units="N*m**2",
                desc="Torsional stiffness about the shear center from the shear flow in all cells of the section",
            )
            self.add_output(
                "x_shear",
                val=np.zeros(n_span),
                units="m",
                desc="Distance of the shear center from the reference axis toward the suction side, from the shear flow in all cells",
            )
            self.add_output(
                "y_shear",
                val=np.zeros(n_span),
                units="m",
                desc="Distance of the shear center from the reference axis toward the trailing edge, from the shear flow in all cells",
            )

    def section(self, i, inputs, build_layer):
        """Profile and layup of a station.

        Positions are found on the airfoil by interpolation at the queries: start and end of all layers, then start and end of
        all webs.  The ends of the sectors remember the query they come from, or -1 if they are at the leading or trailing edge,
        for the derivatives.
        """
        real = np.real
        chord = inputs["chord"][i]
        sec = SimpleNamespace()

        # ---- profile, with the leading edge at zero and a chord of one
        def normalize(xy):
            xy = xy.copy()
            xy[:, 0] -= xy[np.argmin(xy[:, 0]), 0]
            scale = xy[np.argmax(xy[:, 0]), 0]
            return xy, scale, xy / scale

        def reorder(points, rows):
            ordered = points[rows, :]
            ordered[:, 1] -= ordered[np.argmin(ordered[:, 0]), 1]
            return normalize(ordered)[1:]

        # The shape of the trailing edge depends on whether points are the same.  That is decided with real numbers, because the
        # rounding errors of complex numbers are different.
        coordinates = inputs["coord_xy_interp"][i, :, :]
        points = normalize(real(coordinates))[2]
        rows = np.arange(self.n_xy)
        idx_te = np.argmax(points[:, 0])
        if idx_te != 0:  # start from the trailing edge
            idx_s = 1 if points[0, 0] == points[-1, 0] else 0
            rows = np.r_[rows[idx_te:], rows[idx_s:idx_te]]
        first, last = reorder(points, rows)[1][[0, -1], :]
        if last[0] != 1.0:
            rows, last = np.r_[rows, rows[0]], first
        # 'web' at trailing edge needed for flatback airfoils, but not if it is only open because of rounding errors
        flatback = np.abs(first[1] - last[1]) > 1.0e-12 and first[0] == last[0]

        xy, scale, points = normalize(coordinates)
        rescale, ordered = reorder(points, rows)

        sec.profile = Profile.initWithTEtoTEdata(ordered[:, 0], ordered[:, 1])
        sec.points, sec.scale = points, scale
        sec.ordered, sec.rows, sec.rescale = ordered, rows, rescale

        arc = arc_length(points)
        arc_L = arc[-1]
        sec.arc = arc = arc / arc_L
        loc_LE = real(arc[np.argmin(points[:, 0])])

        # ---- layers
        thickness, fiber = inputs["layer_thickness"][:, i], inputs["fiber_orientation"][:, i]
        start, end = inputs["layer_start_nd"][:, i], inputs["layer_end_nd"][:, i]
        web_start, web_end = inputs["web_start_nd"][:, i], inputs["web_end_nd"][:, i]
        sec.queries = np.concatenate((start, end, web_start, web_end))
        x = PchipInterpolator(arc, points[:, 0])(sec.queries)
        n = self.n_layers
        first, last = real(points[0, 0]), real(points[-1, 0])

        def position(query, blunt=False):
            """Position on the chord and its query, if it is between the edges"""
            value = real(x[query])
            if value >= 1.0 or blunt or np.abs(value - 1.0) <= 1.001e-5:
                return 1.0, -1
            if value <= 1.0e-8:
                return 0.0, -1
            return x[query], query

        # Determine spanwise composite layer elements that are non-zero at this spanwise location,
        # determine their chord-wise start and end location on the pressure and suctions side
        ss, ps, webs = [], [], []
        sec.area_layers, sec.area_webs = [], []
        area = 0.0
        for k in np.flatnonzero(real(thickness) > 1.0e-6):
            if build_layer[k] >= 0:
                area = area + arc_L * chord * (end[k] - start[k]) * thickness[k]
                sec.area_layers.append(k)
                starts, ends = real(start[k]), real(end[k])
                if starts < loc_LE or ends < loc_LE:
                    x_end = position(k, real(x[k]) == first and first != 1.0) if starts < loc_LE else (1.0, -1)
                    x_start = position(n + k) if ends < loc_LE else (0.0, -1)
                    ss.append((k, x_start, x_end))
                if starts > loc_LE or ends > loc_LE:
                    if starts > loc_LE and ends < loc_LE:
                        x_end = (1.0, -1)
                    else:
                        x_end = position(n + k, np.isclose(real(x[n + k]), last, atol=1.0e-2) and last != 1.0)
                    x_start = (0.0, -1) if starts < loc_LE else position(k)
                    ps.append((k, x_start, x_end))
            else:
                web = int(-build_layer[k] - 1)
                query = 2 * n + web
                webs.append((k, query, query + self.n_webs))

                # Compute height the webs along span
                id_start = np.argmin(np.abs(real(arc) - real(web_start[web])))
                id_end = np.argmin(np.abs(real(arc) - real(web_end[web])))
                height = np.sqrt((xy[id_start, 0] - xy[id_end, 0]) ** 2 + (xy[id_start, 1] - xy[id_end, 1]) ** 2)
                area = area + height * chord * thickness[k]
                sec.area_webs.append((k, id_start, id_end, height))
        sec.area, sec.arc_L = area, arc_L

        # ---- chordwise regions with the same layers
        def stack(layers):
            """Ends of the regions, their queries, and the layers of each region"""
            loc, index = np.unique(np.array([v for _, (v, _), _ in layers] + [v for _, _, (v, _) in layers]), return_index=True)
            query = np.array([q for _, (_, q), _ in layers] + [q for _, _, (_, q) in layers], dtype=int)[index]
            ends = real(loc)
            regions = [
                np.array([k for k, a, b in layers if real(a[0]) <= dp0 and real(b[0]) >= dp1], dtype=int)
                for dp0, dp1 in zip(ends[:-1], ends[1:])
            ]
            return loc, query, regions

        upper, lower = stack(ss), stack(ps)

        web_plies, loc, query = [], [], []
        if webs:
            # A web is at the mean of its two ends
            loc, query = [0.5 * (x[q] + x[q_end]) for _, q, q_end in webs], [q for _, q, _ in webs]
            _, web_ids = np.unique([[real(x[q]), real(x[q_end])] for _, q, q_end in webs], axis=0, return_inverse=True)
            web_ids = np.ravel(web_ids)
            web_plies = [np.array([k for (k, *_), j in zip(webs, web_ids) if j == web], dtype=int) for web in np.unique(web_ids)]
        if flatback:
            loc, query = loc + [1.0], query + [-1]
            web_plies = web_plies + [upper[2][-1]]
        if loc:
            loc, index = np.unique(np.array(loc), return_index=True)
            query = np.array(query, dtype=int)[index]

        sec.loc = [upper[0], lower[0], np.array(loc)]
        sec.query = [upper[1], lower[1], np.array(query, dtype=int)]
        sec.plies = [upper[2], lower[2], web_plies]

        def composite(loc, plies):
            t, theta = [thickness[v] for v in plies], [fiber[v] for v in plies]
            n_plies = [np.ones(len(v), dtype=int) for v in plies]
            return CompositeSection(loc, n_plies, t, theta, [self.layer_material[v] for v in plies], self.materials)

        sec.upperCS, sec.lowerCS, sec.websCS = (composite(*v) for v in zip(sec.loc, sec.plies))

        # ---- region in the middle of those with the layers for the strains
        layer_name = self.options["modeling_options"]["WISDEM"]["RotorSE"]["layer_name"]

        def middle(name, plies):
            regions = [j for j, v in enumerate(plies) for k in v if layer_name[k].lower() == name.lower()]
            return regions[len(regions) // 2] if regions else None

        sec.spar_ss, sec.te_ss = middle(self.spar_cap_ss_var, upper[2]), middle(self.te_ss_var, upper[2])
        sec.spar_ps, sec.te_ps = middle(self.spar_cap_ps_var, lower[2]), middle(self.te_ps_var, lower[2])
        return sec

    def layup(self, inputs, discrete_inputs):
        """Profile and layup of all stations"""
        names = list(discrete_inputs["mat_name"])
        self.materials = [
            Orthotropic2DMaterial(
                inputs["E"][i, 0], inputs["E"][i, 1], inputs["G"][i, 0], inputs["nu"][i, 0], inputs["rho"][i], names[i]
            )
            for i in range(self.n_mat)
        ]  # fmt: skip
        index = {name: i for i, name in enumerate(names)}
        layer_mat = self.options["modeling_options"]["WISDEM"]["RotorSE"]["layer_mat"]
        self.layer_material = np.array([index.get(name, -1) for name in layer_mat], dtype=int)
        return [self.section(i, inputs, discrete_inputs["build_layer"]) for i in range(self.n_span)]

    def joint(self, inputs):
        """Station of the segmentation joint and the length its mass is spread over"""
        r = inputs["r"]
        s = (r - r[0]) / (r[-1] - r[0])
        station = np.argmin(np.abs(inputs["joint_position"] - s))
        return station, np.average([r[station] - r[station - 1], r[station + 1] - r[station]])

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        sections = self.layup(inputs, discrete_inputs)
        area = np.array([sec.area for sec in sections])
        profile, upperCS, lowerCS, websCS = (
            [getattr(sec, k) for sec in sections] for k in ("profile", "upperCS", "lowerCS", "websCS")
        )
        sector_idx_spar_cap_ss, sector_idx_spar_cap_ps, sector_idx_te_ss, sector_idx_te_ps = (
            [getattr(sec, k) for sec in sections] for k in ("spar_ss", "spar_ps", "te_ss", "te_ps")
        )

        # Get Beam Properties
        beam = PreComp(
            inputs["r"],
            inputs["chord"],
            inputs["theta"],
            inputs["section_offset_y"]/inputs["chord"],
            inputs["precurve"],
            inputs["presweep"],
            profile,
            self.materials,
            upperCS,
            lowerCS,
            websCS,
            sector_idx_spar_cap_ps,
            sector_idx_spar_cap_ss,
            sector_idx_te_ps,
            sector_idx_te_ss,
        )
        (
            EIxx,
            EIyy,
            GJ,
            EA,
            EIxy,
            EA_EIxx,
            EA_EIyy,
            EIxx_GJ,
            EIyy_GJ,
            EA_GJ,
            rhoA,
            _,
            rhoJ,
            Tw_iner,
            flap_iner,
            edge_iner,
            x_tc,
            y_tc,
            x_sc,
            y_sc,
            x_cg,
            y_cg,
        ) = beam.sectionProperties()

        if self.corrected:
            better = self.corrections(inputs, sections)
            EIxx, EIyy, GJ, EA, EIxy, EA_EIxx, EA_EIyy, EIxx_GJ, EIyy_GJ, EA_GJ, rhoA = (
                better[k]
                for k in ("EIxx", "EIyy", "GJ", "EA", "EIxy", "EA_EIxx", "EA_EIyy", "EIxx_GJ", "EIyy_GJ", "EA_GJ", "rhoA")
            )
            Tw_iner, flap_iner, edge_iner, x_tc, y_tc, x_sc, y_sc, x_cg, y_cg = (
                better[k] for k in ("Tw_iner", "flap_iner", "edge_iner", "x_tc", "y_tc", "x_sc", "y_sc", "x_cg", "y_cg")
            )
            rhoJ = flap_iner + edge_iner
            beam.x_ec_nose, beam.y_ec_nose = y_tc + beam.leLoc * beam.chord, x_tc  # for the distances of the strains
            for k in self.shear_outputs:
                outputs[k] = better[k]

        # outputs['eps_crit_spar'] = beam.panelBucklingStrain(sector_idx_spar_cap_ss)
        # outputs['eps_crit_te'] = beam.panelBucklingStrain(sector_idx_te_ss)

        xu_spar, xl_spar, yu_spar, yl_spar = beam.criticalStrainLocations(
            sector_idx_spar_cap_ss, sector_idx_spar_cap_ps
        )
        xu_te, xl_te, yu_te, yl_te = beam.criticalStrainLocations(sector_idx_te_ss, sector_idx_te_ps)

        # Store what materials make up the composites for SC/TE
        for i in range(self.n_span):
            for j in range(self.n_mat):
                if sector_idx_spar_cap_ss[i]:
                    if j in upperCS[i].mat_idx[sector_idx_spar_cap_ss[i]]:
                        outputs["sc_ss_mats"][i, j] = 1.0
                if sector_idx_spar_cap_ps[i]:
                    if j in lowerCS[i].mat_idx[sector_idx_spar_cap_ps[i]]:
                        outputs["sc_ps_mats"][i, j] = 1.0
                if sector_idx_te_ss[i]:
                    if j in upperCS[i].mat_idx[sector_idx_te_ss[i]]:
                        outputs["te_ss_mats"][i, j] = 1.0
                if sector_idx_te_ps[i]:
                    if j in lowerCS[i].mat_idx[sector_idx_te_ps[i]]:
                        outputs["te_ps_mats"][i, j] = 1.0
        rhoA_joint = copy.copy(rhoA)
        if inputs["joint_mass"] > 0.0:
            id_station, span = self.joint(inputs)
            rhoA_joint[id_station] += inputs["joint_mass"][0] / span

        outputs["z"] = inputs["r"]
        outputs["EIxx"] = EIxx
        outputs["EIyy"] = EIyy
        outputs["GJ"] = GJ
        outputs["EA"] = EA
        outputs["EIxy"] = EIxy
        outputs["EA_EIxx"] = EA_EIxx
        outputs["EA_EIyy"] = EA_EIyy
        outputs["EIxx_GJ"] = EIxx_GJ
        outputs["EIyy_GJ"] = EIyy_GJ
        outputs["EA_GJ"] = EA_GJ
        outputs["rhoA"] = rhoA_joint
        outputs["A"] = area
        outputs["rhoJ"] = rhoJ
        outputs["Tw_iner"] = Tw_iner
        outputs["flap_iner"] = flap_iner
        outputs["edge_iner"] = edge_iner

        outputs["x_tc"] = x_tc
        outputs["y_tc"] = y_tc
        outputs["x_sc"] = x_sc
        outputs["y_sc"] = y_sc
        outputs["x_cg"] = x_cg
        outputs["y_cg"] = y_cg

        outputs["xu_spar"] = xu_spar
        outputs["xl_spar"] = xl_spar
        outputs["yu_spar"] = yu_spar
        outputs["yl_spar"] = yl_spar
        outputs["xu_te"] = xu_te
        outputs["xl_te"] = xl_te
        outputs["yu_te"] = yu_te
        outputs["yl_te"] = yl_te

        if self.twists:
            for k, v in zip(self.shear_outputs, self.shear(inputs, sections)):
                outputs[k] = v

    def shear(self, inputs, sections):
        """Torsional stiffness and shear center from the shear flow in the walls, for the twist of the blade"""
        properties = self.prepare(inputs, sections)
        return section_shear(sections, inputs["layer_thickness"], inputs["fiber_orientation"], self.layer_material, properties)

    def corrections(self, inputs, sections):
        """Section properties with the corrections of precomp/corrections.py"""
        properties = self.prepare(inputs, sections)
        straight = np.zeros(self.n_span)  # the twist rate only matters for the torsional stiffness of PreComp
        return section_values(
            sections, straight, inputs["layer_thickness"], inputs["fiber_orientation"], self.layer_material, properties
        )

    def prepare(self, inputs, sections):
        """Complete the sections for the functions of section_derivatives, and return the properties of the materials"""
        for i, sec in enumerate(sections):
            sec.chord, sec.theta = inputs["chord"][i], inputs["theta"][i]
            sec.le = inputs["section_offset_y"][i] / sec.chord
            sec.x, sec.yu, sec.yl = sec.profile.x, sec.profile.yu, sec.profile.yl
            sec.plies[2] = sec.plies[2][: len(sec.loc[2])]
        return np.stack([inputs["E"][:, 0], inputs["E"][:, 1], inputs["G"][:, 0], inputs["nu"][:, 0], inputs["rho"]])

    # Outputs that depend on the stiffness and on the density of the materials
    ELASTIC = [k for k in OUTPUTS if k not in ("rhoA", "flap_iner", "edge_iner", "Tw_iner", "x_cg", "y_cg")]
    INERTIA = ["rhoA", "flap_iner", "edge_iner", "rhoJ", "Tw_iner", "x_cg", "y_cg"]
    # surface, sectors and distances from the tension center of the outputs for strains: upper or lower, region
    STRAINS = {
        "{}{}_{}".format(axis, "ul"[side], part): (axis, side, part + ("_ss", "_ps")[side])
        for axis in "xy" for side in (0, 1) for part in ("spar", "te")
    }  # fmt: skip

    def setup_partials(self):
        n, n_layers, n_webs, n_mat = self.n_span, self.n_layers, self.n_webs, self.n_mat
        station = np.arange(n)
        strains = list(self.STRAINS)
        elastic = self.ELASTIC + self.shear_outputs
        every = elastic + self.INERTIA + strains + ["A"]

        def by_station(of, wrt, size):  # inputs with shape (size, n)
            if size:
                self.declare_partials(of, wrt, rows=np.tile(station, size), cols=np.arange(size * n))

        self.declare_partials(every, "chord", rows=station, cols=station)
        self.declare_partials(self.moves_with_offset(), "section_offset_y", rows=station, cols=station)
        self.declare_partials(every, "coord_xy_interp", rows=np.repeat(station, 2 * self.n_xy), cols=np.arange(2 * self.n_xy * n))
        by_station(every, "layer_thickness", n_layers)
        by_station(every, "layer_start_nd", n_layers)
        by_station(every, "layer_end_nd", n_layers)
        by_station(elastic + strains, "fiber_orientation", n_layers)
        by_station(elastic + self.INERTIA + strains, "web_start_nd", n_webs)
        by_station(elastic + self.INERTIA + strains, "web_end_nd", n_webs)

        rows, material = np.repeat(station, n_mat), np.tile(np.arange(n_mat), n)
        self.declare_partials(self.INERTIA, "rho", rows=rows, cols=material)
        for wrt in ("G", "nu"):
            self.declare_partials(elastic + strains, wrt, rows=rows, cols=3 * material)
        both = np.tile([0, 1], n * n_mat)
        self.declare_partials(elastic + strains, "E", rows=np.repeat(rows, 2), cols=np.repeat(3 * material, 2) + both)

        self.declare_partials("z", "r", rows=station, cols=station, val=1.0)
        self.declare_partials("Tw_iner", "theta", rows=station, cols=station, val=1.0)
        # The twist rate, for GJ, and the length around the joint need the stations next to it
        self._near = near = np.nonzero(np.abs(np.subtract.outer(station, station)) <= 1)
        self.declare_partials("GJ", ["r", "theta"], rows=near[0], cols=near[1])
        self.declare_partials("rhoA", "r", rows=near[0], cols=near[1])
        self.declare_partials("rhoA", "joint_mass", rows=station, cols=0 * station)

    def moves_with_offset(self):
        return ["y_sc", "y_tc", "y_cg"] + (["y_shear"] if self.twists else [])

    def twist_rate_partials(self, r, theta):
        """Twist rate (deg/m) and its derivatives with respect to r and theta"""
        n = len(r)
        diff = np.eye(n)[1:] - np.eye(n)[:-1]
        h, dtheta = np.diff(r), np.diff(theta)
        mean = np.zeros((n, n - 1))  # from the segments to the stations
        mean[np.arange(1, n), np.arange(n - 1)] = mean[np.arange(n - 1), np.arange(n - 1)] = 0.5
        mean[0, 0] = mean[-1, -1] = 1.0
        return mean @ (dtheta / h), -mean @ ((dtheta / h**2)[:, np.newaxis] * diff), mean @ (diff / h[:, np.newaxis])

    def compute_partials(self, inputs, partials, discrete_inputs):
        n, n_layers, n_webs = self.n_span, self.n_layers, self.n_webs
        chord = inputs["chord"]
        thickness = inputs["layer_thickness"]
        sections = self.layup(inputs, discrete_inputs)
        th_prime, dth_dr, dth_dtheta = self.twist_rate_partials(inputs["r"], inputs["theta"])

        properties = self.prepare(inputs, sections)
        jacobians = section_jacobian(
            sections, th_prime, thickness, inputs["fiber_orientation"], self.layer_material, properties, shear=self.twists,
            corrected=self.corrected,
        )

        by_section = list(OUTPUTS) + self.shear_outputs
        row = {k: j for j, k in enumerate(by_section)}
        names = by_section + ["rhoJ"] + list(self.STRAINS) + ["A"]
        total = {
            wrt: np.zeros((len(names), n) + shape)
            for wrt, shape in (
                ("chord", ()), ("section_offset_y", ()), ("coord_xy_interp", (self.n_xy, 2)), ("layer_thickness", (n_layers,)),
                ("fiber_orientation", (n_layers,)), ("queries", (2 * (n_layers + n_webs),)), ("material", properties.shape),
            )
        }  # fmt: skip
        GJ_twist = np.zeros(n)
        for i, (sec, J) in enumerate(zip(sections, jacobians)):
            GJ_twist[i] = J["th_prime"][row["GJ"]]

            # Outputs that follow from the others
            def extend(d, size):
                d = np.concatenate((d, np.zeros((len(names) - len(by_section),) + size)))
                d[names.index("rhoJ")] = d[row["flap_iner"]] + d[row["edge_iner"]]
                for k, (axis, _, _) in self.STRAINS.items():
                    d[names.index(k)] = -d[row["x_tc" if axis == "x" else "y_tc"]]
                return d

            d_loc = [extend(v, v.shape[1:]) for v in J["loc"]]
            d_y = [extend(J[k], J[k].shape[1:]) for k in ("yu", "yl")]
            d_le = extend(J["le"], ())
            d_chord = extend(J["chord"], ())
            for k, (axis, side, region) in self.STRAINS.items():
                j, region = names.index(k), getattr(sec, region)
                if region is None:
                    continue
                loc, y = sec.loc[side], (sec.yu, sec.yl)[side]
                middle = 0.5 * (loc[region] + loc[region + 1])
                if axis == "y":  # chordwise
                    d_chord[j] += middle
                    slope = 1.0
                else:
                    left = np.clip(np.searchsorted(sec.x, middle, side="right") - 1, 0, len(sec.x) - 2)
                    width = sec.x[left + 1] - sec.x[left]
                    weight, slope = (middle - sec.x[left]) / width, (y[left + 1] - y[left]) / width
                    d_chord[j] += y[left] * (1.0 - weight) + y[left + 1] * weight
                    d_y[side][j, left] += chord[i] * (1.0 - weight)
                    d_y[side][j, left + 1] += chord[i] * weight
                d_loc[side][j, region : region + 2] += 0.5 * chord[i] * slope
            for k, (axis, _, _) in self.STRAINS.items():
                if axis == "y":
                    d_le[names.index(k)] -= chord[i]  # offset, which is le times chord
                    d_chord[names.index(k)] -= sec.le

            total["section_offset_y"][:, i] = d_le / chord[i]
            total["chord"][:, i] = d_chord - d_le * sec.le / chord[i]
            for wrt, k in (("layer_thickness", "thickness"), ("fiber_orientation", "angle"), ("material", "material")):
                total[wrt][:, i] = extend(J[k], J[k].shape[1:])

            # Ends of the sectors and webs, from the queries and the coordinates of the airfoil
            d_query = np.zeros((len(names), len(sec.queries)))
            for d, query in zip(d_loc[:2], sec.query[:2]):
                np.add.at(d_query.T, query[query >= 0], d[:, query >= 0].T)
            d, query = d_loc[2], sec.query[2]
            for end in (0, n_webs):  # both ends of a web
                np.add.at(d_query.T, query[query >= 0] + end, 0.5 * d[:, query >= 0].T)
            x = sec.points[:, 0]
            dx_darc, dx_dx, dx_dq = pchip_jacobian(sec.arc, x, sec.queries)
            total["queries"][:, i] = d_query * dx_dq
            length, dlength, darc = arc_jacobian(sec.points)
            d_points = np.tensordot(d_query @ dx_darc, darc, 1)
            d_points[:, :, 0] += d_query @ dx_dx

            # Material area
            layers = np.array(sec.area_layers, dtype=int)
            width = inputs["layer_end_nd"][layers, i] - inputs["layer_start_nd"][layers, i]
            t = thickness[layers, i]
            d_points[-1] += chord[i] * np.sum(width * t) * dlength
            total["layer_thickness"][-1, i, layers] += chord[i] * length * width
            total["queries"][-1, i, layers] = -chord[i] * length * t
            total["queries"][-1, i, n_layers + layers] = chord[i] * length * t
            total["chord"][-1, i] = sec.area / chord[i]

            # Normalization of the coordinates: the nose is moved to zero and the chord divided by scale
            stretch = np.sum(d_points * sec.points, axis=(1, 2))
            move = np.sum(d_points[:, :, 0], axis=1)
            nose, tail = np.argmin(x), np.argmax(x)
            d_points[:, tail, 0] -= stretch
            d_points[:, nose, 0] += stretch - move

            for d, dy in zip(d_y, profile_jacobian(*sec.ordered.T, sec.x)):
                np.add.at(np.moveaxis(d_points, 1, 0), sec.rows, np.moveaxis(np.tensordot(d, dy, 1), 1, 0) / sec.rescale)
            d_points /= sec.scale

            for k, id_start, id_end, height in sec.area_webs:
                total["layer_thickness"][-1, i, k] += chord[i] * height
                if height > 0.0:
                    d = sec.scale * (sec.points[id_start] - sec.points[id_end]) * chord[i] * thickness[k, i] / height
                    d_points[-1, id_start] += d
                    d_points[-1, id_end] -= d
            total["coord_xy_interp"][:, i] = d_points

        queries = np.split(total.pop("queries"), np.cumsum([n_layers, n_layers, n_webs]), axis=2)
        total["layer_start_nd"], total["layer_end_nd"], total["web_start_nd"], total["web_end_nd"] = queries
        material = total.pop("material")
        total["E"], total["G"], total["nu"] = np.moveaxis(material[:, :, :2], 2, 3), material[:, :, 2], material[:, :, 3]
        total["rho"] = material[:, :, 4]
        every = self.ELASTIC + self.shear_outputs + self.INERTIA + list(self.STRAINS) + ["A"]
        stiff = self.ELASTIC + self.shear_outputs + list(self.STRAINS)
        declared = {
            "section_offset_y": self.moves_with_offset(), "fiber_orientation": stiff, "E": stiff, "G": stiff, "nu": stiff,
            "rho": self.INERTIA, "web_start_nd": every[:-1], "web_end_nd": every[:-1],
        }  # fmt: skip
        across = ("layer_thickness", "layer_start_nd", "layer_end_nd", "web_start_nd", "web_end_nd", "fiber_orientation")
        for wrt, J in total.items():
            if J.size == 0:
                continue
            for of in declared.get(wrt, every):
                j = J[names.index(of)]
                partials[of, wrt] = (j.T if wrt in across else j).ravel()

        partials["GJ", "r"] = (GJ_twist[:, np.newaxis] * dth_dr)[self._near]
        partials["GJ", "theta"] = (GJ_twist[:, np.newaxis] * dth_dtheta)[self._near]
        by_mass, by_r = np.zeros(n), np.zeros((n, n))
        if inputs["joint_mass"] > 0.0:
            station, span = self.joint(inputs)
            by_mass[station] = 1.0 / span
            by_r[station, [station - 1, station + 1]] = 0.5 * inputs["joint_mass"][0] / span**2 * np.array([1.0, -1.0])
        partials["rhoA", "joint_mass"], partials["rhoA", "r"] = by_mass, by_r[self._near]


class TotalBladeProperties(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        rotorse_options = self.options["modeling_options"]["WISDEM"]["RotorSE"]
        self.n_span = n_span = rotorse_options["n_span"]

        # Inputs
        self.add_input(
            "r",
            val=np.zeros(n_span),
            units="m",
            desc="radial locations where blade is defined (should be increasing and not go all the way to hub or tip)",
        )
        self.add_input("rhoA", val=np.zeros(n_span), units="kg/m", desc="mass per unit length")
        self.add_discrete_input("n_blades", val=3, desc="Number of blades of the rotor.")

        # Outputs - Overall beam properties
        self.add_output("blade_mass", val=0.0, units="kg", desc="mass of one blade")
        self.add_output("blade_cg_hubcs", val=0.0, units="m", desc="Position of the blade center of gravity in the hub coordinate system.")
        self.add_output(
            "blade_moment_of_inertia", val=0.0, units="kg*m**2", desc="mass moment of inertia of blade about hub"
        )
        self.add_output("mass_all_blades", val=0.0, units="kg", desc="mass of all blades")
        self.add_output(
            "I_all_blades",
            shape=6,
            units="kg*m**2",
            desc="mass moments of inertia of all blades in hub c.s. order:Ixx, Iyy, Izz, Ixy, Ixz, Iyz",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        rhoA_joint = inputs["rhoA"]
        try:
            # Numpy v1/2 clash
            blade_mass = np.trapezoid(rhoA_joint, inputs["r"])
            blade_cg_hubcs = np.trapezoid(rhoA_joint * inputs["r"], inputs["r"]) / blade_mass
            blade_moment_of_inertia = np.trapezoid(rhoA_joint * inputs["r"] ** 2.0, inputs["r"])
        except AttributeError:
            blade_mass = np.trapz(rhoA_joint, inputs["r"])
            blade_cg_hubcs = np.trapz(rhoA_joint * inputs["r"], inputs["r"]) / blade_mass
            blade_moment_of_inertia = np.trapz(rhoA_joint * inputs["r"] ** 2.0, inputs["r"])
        # tilt = inputs["uptilt"]
        n_blades = discrete_inputs["n_blades"]
        mass_all_blades = n_blades * blade_mass
        Ibeam = n_blades * blade_moment_of_inertia
        Ixx = Ibeam
        Iyy = Ibeam / 2.0  # azimuthal average for 2 blades, exact for 3+
        Izz = Ibeam / 2.0
        Ixy = 0.0
        Ixz = 0.0
        Iyz = 0.0  # azimuthal average for 2 blades, exact for 3+
        I_all_blades = np.r_[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]

        outputs["blade_mass"] = blade_mass
        outputs["blade_cg_hubcs"] = blade_cg_hubcs
        outputs["blade_moment_of_inertia"] = blade_moment_of_inertia
        outputs["mass_all_blades"] = mass_all_blades
        outputs["I_all_blades"] = I_all_blades

    def setup_partials(self):
        self.declare_partials("*", ["r", "rhoA"])

    def compute_partials(self, inputs, partials, discrete_inputs):
        r, rhoA = inputs["r"], inputs["rhoA"]
        n_blades = discrete_inputs["n_blades"]
        values, by_r, by_rhoA = [], [], []
        for k in range(3):  # mass, and first and second moment
            y = rhoA * r**k
            weight, dx = trapz_deriv(y, r)
            values.append(np.sum(weight * y))
            by_rhoA.append(weight * r**k)
            by_r.append(dx + weight * rhoA * k * r ** max(k - 1, 0))
        for wrt, (mass, first, second) in (("r", by_r), ("rhoA", by_rhoA)):
            partials["blade_mass", wrt] = mass
            partials["mass_all_blades", wrt] = n_blades * mass
            partials["blade_cg_hubcs", wrt] = (first - values[1] / values[0] * mass) / values[0]
            partials["blade_moment_of_inertia", wrt] = second
            partials["I_all_blades", wrt] = np.outer([1.0, 0.5, 0.5, 0.0, 0.0, 0.0], n_blades * second)

class generate_KI(ExplicitComponent):

    def initialize(self):
        self.options.declare('modeling_options')

    def setup(self):
        
        modopt = self.options['modeling_options']
        rotorse_options  = modopt['WISDEM']['RotorSE']
        self.n_span = n_span = rotorse_options['n_span']

        self.corrected = corrects_precomp(rotorse_options)
        center = (
            "Distance of the shear center from the reference axis toward the suction side",
            "Distance of the shear center from the reference axis toward the trailing edge",
        )
        if self.corrected:
            self.shear_inputs = ["x_sc", "y_sc"] + shear_names(rotorse_options)
            self.stiffness = [k for k in self.STIFFNESS if k not in ("rhoJ", "edge_iner", "flap_iner")] + self.shear_inputs
            units = "m", "m", "N", "N", "N"
            descriptions = center + (
                "Shear stiffness for forces at the shear center toward the suction side",
                "Shear stiffness for forces at the shear center toward the trailing edge",
                "Coupling of both shear stiffnesses",
            )
        else:
            self.shear_inputs = shear_names(rotorse_options)
            self.stiffness = self.STIFFNESS + self.shear_inputs
            units = "N*m**2", "m", "m"
            descriptions = ("Torsional stiffness about the shear center from the shear flow in all cells of the section",) + center
        for name, unit, desc in zip(self.shear_inputs, units, descriptions):
            self.add_input(name, val=np.zeros(n_span), units=unit, desc=desc)
        self.add_input(
            "EA", 
            val=np.zeros(n_span), 
            units="N", 
            desc="Axial stiffness at the elastic center, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EIxx",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section lag (edgewise) bending stiffness about the XE axis, using the convention of WISDEM solver PreComp.",
        )
        self.add_input("EIyy",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section flap bending stiffness about the YE axis, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EIxy", 
            val=np.zeros(n_span), 
            units="N*m**2", 
            desc="Coupled flap-lag stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EA_EIxx", 
            val=np.zeros(n_span), 
            units="N*m", 
            desc="Coupled axial-lag stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EA_EIyy", 
            val=np.zeros(n_span), 
            units="N*m", 
            desc="Coupled axial-flap stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EIxx_GJ", 
            val=np.zeros(n_span), 
            units="N*m**2", 
            desc="Coupled lag-torsion stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EIyy_GJ", 
            val=np.zeros(n_span), 
            units="N*m**2", 
            desc="Coupled flap-torsion stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "EA_GJ", 
            val=np.zeros(n_span), 
            units="N*m", 
            desc="Coupled axial-torsion stiffness with respect to the XE-YE frame, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "GJ",
            val=np.zeros(n_span),
            units="N*m**2",
            desc="Section torsion stiffness at the elastic center, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "rhoA", 
            val=np.zeros(n_span), 
            units="kg/m", 
            desc="Section mass per unit length, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "rhoJ", 
            val=np.zeros(n_span), 
            units="kg*m", 
            desc="polar mass moment of inertia per unit length, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "Tw_iner",
            val=np.zeros(n_span),
            units="deg",
            desc="Orientation of the section principal inertia axes with respect the blade reference plane, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "x_tc",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the tension-center offset with respect to the XR-YR axes, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "y_tc",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section tension-center with respect to the XR-YR axes, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "x_cg",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the center-of-mass offset with respect to the XR-YR axes, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "y_cg",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section center of mass with respect to the XR-YR axes, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "flap_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section flap inertia about the Y_G axis per unit length, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "edge_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section lag inertia about the X_G axis per unit length, using the convention of WISDEM solver PreComp.",
        )
        self.add_input(
            "theta",
            val=np.zeros(n_span),
            units="deg",
            desc="Aerodynamic twist angle at each section (positive decreases angle of attack)",
        )

        # Outputs are 6x6 K and I matrices at the center of the windIO reference axes
        self.add_output(
            "K",
            val=np.zeros((n_span,6,6)), 
            desc="Stiffness matrix at the center of the windIO reference axes."
        )
        self.add_output(
            "I",
            val=np.zeros((n_span,6,6)), 
            desc="Inertia matrix at the center of the windIO reference axes."
        )

    def compute(self, inputs, outputs):

        # Build stiffness and inertia matrices at the reference axis for all stations
        matrix = corrected_K if self.corrected else pc2bd_K
        outputs["K"] = matrix(**{k: inputs[k] for k in self.stiffness})
        outputs["I"] = pc2bd_I(*[np.deg2rad(inputs[k]) if k in ("Tw_iner", "theta") else inputs[k] for k in self.INERTIA])

    # Inputs of pc2bd_K and pc2bd_I, in their order
    STIFFNESS = ["EA", "EIxx", "EIyy", "EIxy", "EA_EIxx", "EA_EIyy", "EIxx_GJ", "EIyy_GJ", "EA_GJ", "GJ", "rhoJ",
                 "edge_iner", "flap_iner", "x_tc", "y_tc"]  # fmt: skip
    INERTIA = ["rhoA", "edge_iner", "flap_iner", "rhoJ", "x_cg", "y_cg", "Tw_iner", "theta"]

    def setup_partials(self):
        rows, cols = np.arange(36 * self.n_span), np.repeat(np.arange(self.n_span), 36)
        self.declare_partials("K", self.stiffness, rows=rows, cols=cols)
        self.declare_partials("I", self.INERTIA, rows=rows, cols=cols)

    def compute_partials(self, inputs, partials):
        # A station only depends on its own inputs, so that all of them can be moved at once
        for wrt in inputs:
            d = self.directional_derivative(inputs, {wrt: np.ones(self.n_span)})
            for of, names in (("K", self.stiffness), ("I", self.INERTIA)):
                if wrt in names:
                    partials[of, wrt] = d[of].ravel()


class assemble_KI(ExplicitComponent):
    """"
    Assemble the stiffness and inertia matrices at the reference axis for the entire rotor blade"
    """
    def initialize(self):
        self.options.declare('modeling_options')

    def setup(self):
        modopt = self.options['modeling_options']
        rotorse_options  = modopt['WISDEM']['RotorSE']
        self.n_span = n_span = rotorse_options['n_span']

        self.add_input("K11", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K11 element of the stiffness matrix along blade span. K11 corresponds to the shear stiffness along the x axis (in a blade, x points to the trailing edge)",
                            units="N")
        self.add_input("K22", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K22 element of the stiffness matrix along blade span. K22 corresponds to the shear stiffness along the y axis (in a blade, y points to the suction side)",
                            units="N")
        self.add_input("K33", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K33 element of the stiffness matrix along blade span. K33 corresponds to the axial stiffness along the z axis (in a blade, z runs along the span and points to the tip)",
                            units="N")
        self.add_input("K44", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K44 element of the stiffness matrix along blade span. K44 corresponds to the bending stiffness around the x axis (in a blade, x points to the trailing edge and K44 corresponds to the flapwise stiffness)",
                            units="N*m**2")
        self.add_input("K55", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K55 element of the stiffness matrix along blade span. K55 corresponds to the bending stiffness around the y axis (in a blade, y points to the suction side and K55 corresponds to the edgewise stiffness)",
                            units="N*m**2")
        self.add_input("K66", 
                            val=np.zeros(n_span),  
                            desc="Distribution of K66 element of the stiffness matrix along blade span. K66 corresponds to the torsional stiffness along the z axis (in a blade, z runs along the span and points to the tip)",
                            units="N*m**2")
        self.add_input("K12", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K12 element of the stiffness matrix along blade span. K12 is a cross term between shear terms",
                            units="N")
        self.add_input("K13", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K13 element of the stiffness matrix along blade span. K13 is a cross term shear - axial",
                            units="N")
        self.add_input("K14", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K14 element of the stiffness matrix along blade span. K14 is a cross term shear - bending",
                            units="N*m**2")
        self.add_input("K15", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K15 element of the stiffness matrix along blade span. K15 is a cross term shear - bending",
                            units="N*m**2")
        self.add_input("K16", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K16 element of the stiffness matrix along blade span. K16 is a cross term shear - torsion",
                            units="N*m**2")
        self.add_input("K23", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K23 element of the stiffness matrix along blade span. K23 is a cross term shear - axial",
                            units="N*m**2")
        self.add_input("K24", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K24 element of the stiffness matrix along blade span. K24 is a cross term shear - bending",
                            units="N/m**2")
        self.add_input("K25", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K25 element of the stiffness matrix along blade span. K25 is a cross term shear - bending",
                            units="N*m**2")
        self.add_input("K26", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K26 element of the stiffness matrix along blade span. K26 is a cross term shear - torsion",
                            units="N*m**2")
        self.add_input("K34", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K34 element of the stiffness matrix along blade span. K34 is a cross term axial - bending",
                            units="N*m**2")
        self.add_input("K35", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K35 element of the stiffness matrix along blade span. K35 is a cross term axial - bending",
                            units="N*m**2")
        self.add_input("K36", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K36 element of the stiffness matrix along blade span. K36 is a cross term axial - torsion",
                            units="N*m**2")
        self.add_input("K45", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K45 element of the stiffness matrix along blade span. K45 is a cross term flapwise bending - edgewise bending",
                            units="N*m**2")
        self.add_input("K46", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K46 element of the stiffness matrix along blade span. K46 is a cross term flapwise bending - torsion",
                            units="N*m**2")
        self.add_input("K56", 
                            val=np.zeros(n_span),  
                            desc="Distribution of the K56 element of the stiffness matrix along blade span. K56 is a cross term edgewise bending - torsion",
                            units="N*m**2")
        
        # mass matrix inputs
        self.add_input("mass", val=np.zeros(n_span),  desc="Mass per unit length along the beam, expressed in kilogram per meter", units="kg/m")
        self.add_input("cm_x", val=np.zeros(n_span),  desc="Distance between the reference axis and the center of mass along the x axis", units="m")
        self.add_input("cm_y", val=np.zeros(n_span),  desc="Distance between the reference axis and the center of mass along the y axis", units="m")
        self.add_input("i_edge", val=np.zeros(n_span),  desc="Edgewise mass moment of inertia per unit span (around y axis)", units="kg*m**2")
        self.add_input("i_flap", val=np.zeros(n_span),  desc="Flapwise mass moment of inertia per unit span (around x axis)", units="kg*m**2")
        self.add_input("i_plr", val=np.zeros(n_span),  desc="Polar moment of inertia per unit span (around z axis). Please note that for beam-like structures iplr must be equal to iedge plus iflap.", units="kg*m**2")
        self.add_input("i_cp", val=np.zeros(n_span),  desc="Sectional cross-product of inertia per unit span (cross term x y)", units="kg*m**2")

        # Outputs
        self.add_output("K", val=np.zeros((n_span,6,6)), desc="Stiffness matrix at the center of the windIO reference axes.")
        self.add_output("I", val=np.zeros((n_span,6,6)), desc="Inertia matrix at the center of the windIO reference axes.")

    def compute(self, inputs, outputs):
        # Initialize empty 6x6 K and I matrices
        K = np.zeros((self.n_span,6,6))
        I = np.zeros((self.n_span,6,6))

        # Extract inputs
        K11 = inputs["K11"]
        K22 = inputs["K22"]
        K33 = inputs["K33"]
        K44 = inputs["K44"]
        K55 = inputs["K55"]
        K66 = inputs["K66"]
        K12 = inputs["K12"]
        K13 = inputs["K13"]
        K14 = inputs["K14"]
        K15 = inputs["K15"]
        K16 = inputs["K16"]
        K23 = inputs["K23"]
        K24 = inputs["K24"]
        K25 = inputs["K25"]
        K26 = inputs["K26"]
        K34 = inputs["K34"]
        K35 = inputs["K35"]
        K36 = inputs["K36"]
        K45 = inputs["K45"]
        K46 = inputs["K46"]
        K56 = inputs["K56"]

        mass = inputs['mass']
        cm_x = inputs['cm_x']
        cm_y = inputs['cm_y']
        i_edge = inputs['i_edge']
        i_flap = inputs['i_flap']
        i_plr  = inputs['i_plr']
        i_cp   = inputs['i_cp']

        
        for i in range(self.n_span):
            # Assemble stiffness matrix at the reference axis
            k_matrix = np.array([
                [K11[i], K12[i], K13[i], K14[i], K15[i], K16[i]],
                [K12[i], K22[i], K23[i], K24[i], K25[i], K26[i]],
                [K13[i], K23[i], K33[i], K34[i], K35[i], K36[i]],
                [K14[i], K24[i], K34[i], K44[i], K45[i], K46[i]],
                [K15[i], K25[i], K35[i], K45[i], K55[i], K56[i]],
                [K16[i], K26[i], K36[i], K46[i], K56[i], K66[i]]
            ])
            K[i,:,:] = k_matrix
            # Assemble inertia matrix at the reference axis
            i_matrix = np.array([
                [mass[i], 0.0, 0.0, 0.0, 0.0, -cm_y[i]*mass[i]],
                [0.0, mass[i], 0.0, 0.0, 0.0, cm_x[i]*mass[i]],
                [0.0, 0.0, mass[i], cm_y[i]*mass[i], -cm_x[i]*mass[i], 0.0],
                [0.0, 0.0, cm_y[i]*mass[i], i_edge[i], -i_cp[i], 0.0],
                [0.0, 0.0, -cm_x[i]*mass[i], -i_cp[i], i_flap[i], 0.0],
                [-cm_y[i]*mass[i], cm_x[i]*mass[i], 0.0, 0.0, 0.0, i_plr[i]]
            ])
            I[i,:,:] = i_matrix

        outputs["K"] = K
        outputs["I"] = I

    def setup_partials(self):
        first, station = 36 * np.arange(self.n_span), np.arange(self.n_span)

        def entries(places):
            return np.concatenate([first + 6 * i + j for i, j in places]), np.tile(station, len(places))

        for i in range(6):
            for j in range(i, 6):
                rows, cols = entries({(i, j), (j, i)})
                self.declare_partials("K", "K{}{}".format(i + 1, j + 1), rows=rows, cols=cols, val=1.0)
        for wrt, places, value in (
            ("i_edge", [(3, 3)], 1.0), ("i_flap", [(4, 4)], 1.0), ("i_plr", [(5, 5)], 1.0), ("i_cp", [(3, 4), (4, 3)], -1.0),
        ):  # fmt: skip
            rows, cols = entries(places)
            self.declare_partials("I", wrt, rows=rows, cols=cols, val=value)
        rows, cols = entries([(0, 0), (1, 1), (2, 2)] + self.BY_X + self.BY_Y)
        self.declare_partials("I", "mass", rows=rows, cols=cols, val=1.0)
        for wrt, places in (("cm_x", self.BY_X), ("cm_y", self.BY_Y)):
            rows, cols = entries(places)
            self.declare_partials("I", wrt, rows=rows, cols=cols)

    # Entries of the inertia matrix with mass times cm_x and cm_y, two with a positive and two with a negative sign
    BY_X = [(1, 5), (5, 1), (2, 4), (4, 2)]
    BY_Y = [(2, 3), (3, 2), (0, 5), (5, 0)]

    def compute_partials(self, inputs, partials):
        sign = np.repeat([1.0, -1.0], 2 * self.n_span)
        mass, cm_x, cm_y = (np.tile(inputs[k], 4) * sign for k in ("mass", "cm_x", "cm_y"))
        partials["I", "cm_x"] = partials["I", "cm_y"] = mass
        partials["I", "mass"] = np.concatenate((np.ones(3 * self.n_span), cm_x, cm_y))


class KI_to_Elastic(ExplicitComponent):
    def initialize(self):
        self.options.declare('modeling_options')

    def setup(self):
        modopt = self.options['modeling_options']
        rotorse_options  = modopt['WISDEM']['RotorSE']
        self.n_span = n_span = rotorse_options['n_span']

        # Inputs
        self.add_input(
            "K", 
            val=np.zeros((n_span,6,6)), 
            desc="Stiffness matrix at the center of the windIO reference axes."
        )
        self.add_input(
            "I", 
            val=np.zeros((n_span,6,6)), 
            desc="Inertia matrix at the center of the windIO reference axes."
        )
        self.add_input(
            "theta",
            val=np.zeros(n_span),
            units="deg",
            desc="Aerodynamic twist angle at each section (positive decreases angle of attack)",
        )

        # Outputs
        self.add_output("A", val=np.ones(n_span), units="m**2", desc="cross sectional area")
        self.add_output("EA", val=np.zeros(n_span), units="N", desc="Axial stiffness at the elastic center.")
        self.add_output("EIxx", val=np.zeros(n_span), units="N*m**2", desc="Section lag (edgewise) bending stiffness about the XE axis.")
        self.add_output("EIyy", val=np.zeros(n_span), units="N*m**2", desc="Section flap bending stiffness about the YE axis.")
        self.add_output("EIxy", val=np.zeros(n_span), units="N*m**2", desc="Coupled flap-lag stiffness with respect to the XE-YE frame")
        self.add_output("EA_EIxx", val=np.zeros(n_span), units="N*m", desc="Coupled axial-lag stiffness with respect to the XE-YE frame")
        self.add_output("EA_EIyy", val=np.zeros(n_span), units="N*m", desc="Coupled axial-flap stiffness with respect to the XE-YE frame")
        self.add_output("EIxx_GJ", val=np.zeros(n_span), units="N*m**2", desc="Coupled lag-torsion stiffness with respect to the XE-YE frame")
        self.add_output("EIyy_GJ", val=np.zeros(n_span), units="N*m**2", desc="Coupled flap-torsion stiffness with respect to the XE-YE frame ")
        self.add_output("EA_GJ", val=np.zeros(n_span), units="N*m", desc="Coupled axial-torsion stiffness")
        self.add_output("GJ", val=np.zeros(n_span), units="N*m**2", desc="Section torsion stiffness at the elastic center.")

        self.add_output("rhoA", val=np.zeros(n_span), units="kg/m", desc="Section mass per unit length")
        self.add_output("rhoJ", val=np.zeros(n_span), units="kg*m", desc="polar mass moment of inertia per unit length")
        self.add_output(
            "Tw_iner",
            val=np.zeros(n_span),
            units="deg",
            desc="Orientation of the section principal inertia axes with respect the blade reference plane",
        )
        self.add_output(
            "x_tc",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the tension-center offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_tc",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section tension-center with respect to the XR-YR axes",
        )
        self.add_output(
            "x_sc",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the shear-center offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_sc",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section shear-center with respect to the reference frame, XR-YR",
        )
        self.add_output(
            "x_cg",
            val=np.zeros(n_span),
            units="m",
            desc="X-coordinate of the center-of-mass offset with respect to the XR-YR axes",
        )
        self.add_output(
            "y_cg",
            val=np.zeros(n_span),
            units="m",
            desc="Chordwise offset of the section center of mass with respect to the XR-YR axes",
        )
        self.add_output(
            "flap_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section flap inertia about the Y_G axis per unit length.",
        )
        self.add_output(
            "edge_iner",
            val=np.zeros(n_span),
            units="kg/m",
            desc="Section lag inertia about the X_G axis per unit length",
        )

        # the following will be given as pseudo 
        self.add_output(
            "xu_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_output(
            "xl_spar",
            val=np.zeros(n_span),
            desc="x-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_output(
            "yu_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on upper surface for strain calculation",
        )
        self.add_output(
            "yl_spar",
            val=np.zeros(n_span),
            desc="y-position of midpoint of spar cap on lower surface for strain calculation",
        )
        self.add_output(
            "xu_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_output(
            "xl_te",
            val=np.zeros(n_span),
            desc="x-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )
        self.add_output(
            "yu_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on upper surface for strain calculation",
        )
        self.add_output(
            "yl_te",
            val=np.zeros(n_span),
            desc="y-position of midpoint of trailing-edge panel on lower surface for strain calculation",
        )
        
    def compute(self, inputs, outputs):

        K_ref, I_ref = inputs["K"], inputs["I"]
        transform = TransformCrossSectionMatrix()

        # Transform stiffness matrix to elastic center/tension center
        x_sc, y_sc, x_tc, y_tc = self.centers(K_ref)
        T = transform.CrossSectionTranslationMatrix(x_tc, y_tc)
        K_tc = np.swapaxes(T, 1, 2) @ K_ref @ T

        # assign stiffness matrix to outputs
        outputs["EA"] = K_tc[:, 2, 2]
        outputs["EA_EIxx"] = K_tc[:, 2, 3]
        outputs["EA_EIyy"] = K_tc[:, 2, 4]
        outputs["EIxx"] = K_tc[:, 3, 3]
        outputs["EIyy"] = K_tc[:, 4, 4]
        outputs["EIxy"] = -K_tc[:, 3, 4]  # the integral of E x y, see pc2bd_K
        outputs["GJ"] = K_tc[:, 5, 5]
        outputs["EA_GJ"] = K_tc[:, 2, 5]
        outputs["EIxx_GJ"] = K_tc[:, 3, 5]
        outputs["EIyy_GJ"] = K_tc[:, 4, 5]
        outputs["x_tc"] = x_tc
        outputs["y_tc"] = y_tc
        outputs["x_sc"] = x_sc
        outputs["y_sc"] = y_sc

        # Transform mass matrix to inertia frame
        x_cg = I_ref[:, 1, 5] / I_ref[:, 0, 0]
        y_cg = -I_ref[:, 0, 5] / I_ref[:, 0, 0]
        T = transform.CrossSectionTranslationMatrix(x_cg, y_cg)
        I_cg = np.swapaxes(T, 1, 2) @ I_ref @ T
        angle = self.inertia_angle(I_cg[:, 3:, 3:])
        R = transform.CrossSectionRotationMatrix(-angle)  # negative because from ref to inertia
        I_cg = np.swapaxes(R, 1, 2) @ I_cg @ R

        # assign inertia matrix to outputs
        outputs["rhoA"] = I_cg[:, 0, 0]
        outputs["rhoJ"] = I_cg[:, 5, 5]  # This is actually J - edge+flap
        outputs["edge_iner"] = I_cg[:, 3, 3]
        outputs["flap_iner"] = I_cg[:, 4, 4]
        outputs["Tw_iner"] = np.rad2deg(np.deg2rad(inputs["theta"]) - angle)
        outputs["x_cg"] = x_cg
        outputs["y_cg"] = y_cg

        # Aproximate area A
        E_est_xx = K_tc[:, 3, 3] / I_cg[:, 3, 3]
        E_est_yy = K_tc[:, 4, 4] / I_cg[:, 4, 4]
        outputs["A"] = 0.5 * (K_tc[:, 2, 2] / E_est_xx + K_tc[:, 2, 2] / E_est_yy)

    def centers(self, K):
        """Shear center and elastic/tension center of all stations, following SONATA anbax"""
        try:
            Y = np.linalg.solve(K[:, :3, :3], -K[:, :3, 3:])
        except np.linalg.LinAlgError:
            Y = np.zeros((self.n_span, 3, 3))
            for i in range(self.n_span):
                try:
                    Y[i] = np.linalg.solve(K[i, :3, :3], -K[i, :3, 3:])
                except np.linalg.LinAlgError:
                    print(f"Failed to compute shear center and tension center at section {i}.")
                    if (K[i, 3, 3] == 0) and (K[i, 4, 4] == 0):
                        raise Exception("K44 and K55 cannot be zeros!")
                    print("Check if K11, K22, K33 are non-zeros and correct. Shear center and tension center valuse are set to zeros.")
        return -Y[:, 1, 2], Y[:, 0, 2], Y[:, 2, 1], -Y[:, 2, 0]

    @staticmethod
    def inertia_angle(I3):
        """Angle (rad) from the axes of the airfoil to the closest principal axes of inertia of all stations, with the same rules as
        in PreComp"""
        Ixx, Iyy, Ixy = I3[:, 0, 0], I3[:, 1, 1], 0.5 * (I3[:, 0, 1] + I3[:, 1, 0])
        even = Ixx == Iyy
        angle_even = np.where(np.abs(Ixy / Ixx) < 1e-6, 0.0, np.sign(Ixy) * np.pi / 4.0)
        return np.where(even, angle_even, 0.5 * np.arctan(2.0 * Ixy / np.where(even, 1.0, Ixx - Iyy)))

    def setup_partials(self):
        n = self.n_span
        rows, cols = np.repeat(np.arange(n), 36), np.arange(36 * n)
        self.declare_partials(self.STIFFNESS + ["A"], "K", rows=rows, cols=cols)
        self.declare_partials(self.INERTIA + ["A"], "I", rows=rows, cols=cols)
        self.declare_partials("Tw_iner", "theta", rows=np.arange(n), cols=np.arange(n), val=1.0)

    STIFFNESS = ["EA", "EIxx", "EIyy", "EIxy", "EA_EIxx", "EA_EIyy", "EIxx_GJ", "EIyy_GJ", "EA_GJ", "GJ", "x_tc", "y_tc", "x_sc", "y_sc"]
    INERTIA = ["rhoA", "rhoJ", "edge_iner", "flap_iner", "Tw_iner", "x_cg", "y_cg"]

    def compute_partials(self, inputs, partials):
        # A station only depends on its own matrices, so that all of them can be moved at once
        for wrt, names in (("K", self.STIFFNESS), ("I", self.INERTIA)):
            J = {of: np.zeros((self.n_span, 36)) for of in names + ["A"]}
            for j in range(36):
                step = np.zeros((self.n_span, 36))
                step[:, j] = 1.0
                d = self.directional_derivative(inputs, {wrt: step.reshape(-1, 6, 6)})
                for of in J:
                    J[of][:, j] = d[of]
            for of in J:
                partials[of, wrt] = J[of].ravel()


class RotorElasticity(Group):
    # OpenMDAO group to compute the blade elastic properties and natural frequencies
    def initialize(self):
        self.options.declare("modeling_options")
        self.options.declare("opt_options")

    def setup(self):
        modeling_options = self.options["modeling_options"]
        opt_options = self.options["opt_options"]

        # Get elastic properties by running precomp
        promote_list = [
            "EA",
            "EIxx",
            "EIyy",
            "EIxy",
            "GJ",       
            "EA_EIxx",
            "EA_EIyy",
            "EIxx_GJ",
            "EIyy_GJ",
            "EA_GJ",
            "rhoA",
            "rhoJ",
            "Tw_iner",
            "x_tc",
            "y_tc",
            "x_cg",
            "y_cg",
            "edge_iner",
            "flap_iner",
        ]

        rotorse_options = modeling_options["WISDEM"]["RotorSE"]
        promote_list += shear_names(rotorse_options)

        if modeling_options["user_elastic"]["blade"]:
            self.add_subsystem("generate_KI", assemble_KI(modeling_options=modeling_options), promotes=['*'])
            self.add_subsystem("precomp", KI_to_Elastic(modeling_options=modeling_options), promotes=['*'])

        else:

            self.add_subsystem(
                "precomp",
                RunPreComp(modeling_options=modeling_options, opt_options=opt_options),
                promotes=promote_list
                + [
                    "x_sc",
                    "y_sc",
                    "r",
                    "chord",
                    "theta",
                    "A",
                    "precurve",
                    "presweep",
                    "section_offset_y",
                    "coord_xy_interp",
                    "sc_ss_mats",
                    "sc_ps_mats",
                    "te_ss_mats",
                    "te_ps_mats",
                    "xu_spar",
                    "xl_spar",
                    "yu_spar",
                    "yl_spar",
                    "xu_te",
                    "xl_te",
                    "yu_te",
                    "yl_te",
                    "n_blades",
                ],
            )

            center = ["x_sc", "y_sc"] if corrects_precomp(rotorse_options) else []
            self.add_subsystem(
                "generate_KI",
                generate_KI(modeling_options=modeling_options),
                promotes=promote_list + center + ["theta", "K", "I"],
            )

        # Compute total blade properties
        self.add_subsystem("total_blade_properties",
                           TotalBladeProperties(modeling_options=modeling_options, opt_options=opt_options),
                           promotes=["*"])
            


