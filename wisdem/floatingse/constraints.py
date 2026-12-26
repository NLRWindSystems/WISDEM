from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

import wisdem.commonse.cnumpy as np
import wisdem.commonse.utilities as util
from wisdem.commonse.component import STEP, ExplicitComponent
from wisdem.commonse.cylinder_member import NULL
from wisdem.floatingse.equilibrium import hydrostatic_stiffness, weight_stiffness
from wisdem.floatingse.floating_system import platform_sizes
from wisdem.floatingse.mooring import kinds


class FloatingConstraints(ExplicitComponent):
    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        opt = self.options["modeling_options"]
        n_dlc = opt["WISDEM"]["n_dlc"]
        n_member = opt["floating"]["members"]["n_members"]
        sizes, _, _ = platform_sizes(opt)

        self.add_input("Hsig_wave", 0.0, units="m")
        self.add_input("variable_ballast_mass", 0.0, units="kg")
        n_attach = len(kinds(opt["mooring"])[0])
        self.add_input("mooring_fairlead_joints", np.zeros((n_attach, 3)), units="m")
        self.add_input("survival_heel", 0.0, units="rad")
        self.add_input("operational_heel", 0.0, units="rad")
        self.add_input("max_surge_fraction", 0.1)
        self.add_input("water_depth", 0.0, units="m")
        self.add_input("platform_offset", np.zeros((6, n_dlc)))
        tot_ball = 0
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            n_ball = opt["floating"]["members"]["n_ballasts"][k]
            self.add_input(f"member{k}_{kname}:nodes_xyz", NULL * np.ones((sizes[k], 3)), units="m")
            self.add_input(f"member{k}_{kname}:constr_ballast_capacity", np.zeros(n_ball))
            tot_ball += n_ball
        self.add_input("platform_Iwaterx", 0.0, units="m**4")
        self.add_input("platform_Iwatery", 0.0, units="m**4")
        self.add_input("platform_displacement", 0.0, units="m**3")
        self.add_input("platform_center_of_buoyancy", np.zeros(3), units="m")
        self.add_input("system_center_of_mass", np.zeros(3), units="m")

        self.add_output("constr_freeboard_heel_margin", np.zeros(n_member))
        self.add_output("constr_draft_heel_margin", np.zeros(n_member))
        self.add_output("constr_fixed_margin", np.zeros(tot_ball))
        self.add_output("constr_fairlead_wave", 0.0)
        self.add_output("constr_mooring_surge", 0.0, desc="largest offset relative to the allowed one")
        self.add_output("constr_mooring_heel", 0.0, desc="largest heel relative to the one allowed in operation")
        self.add_output("metacentric_height_roll", 0.0, units="m")
        self.add_output("metacentric_height_pitch", 0.0, units="m")

    def compute(self, inputs, outputs):
        opt = self.options["modeling_options"]
        n_member = opt["floating"]["members"]["n_members"]

        # Unpack inputs
        Hsig = np.scalar(inputs["Hsig_wave"][0])
        fairlead = np.abs(np.max(inputs["mooring_fairlead_joints"][:, 2]))  # the one closest to the surface
        max_heel = np.scalar(inputs["survival_heel"][0])
        cg = inputs["system_center_of_mass"]
        gamma = 1.1

        # Make sure there is sufficient margin on offset members
        # where freeboard does not get submerged and keel does not come out water
        freeboard_margin = np.zeros(n_member)
        draft_margin = np.zeros(n_member)
        ballast_margin = []
        for k in range(n_member):
            kname = opt["floating"]["members"]["name"][k]
            ballast_margin.extend(inputs[f"member{k}_{kname}:constr_ballast_capacity"].tolist())

            xyz = inputs[f"member{k}_{kname}:nodes_xyz"]
            inodes = np.where(xyz[:, 0] == NULL)[0][0]
            xyz = xyz[:inodes, :]
            xyz1 = xyz[0, :]  # Should be the draft
            xyz2 = xyz[-1, :] # Should be the freeboard

            # Get xp-zp coplanar coordinates relative to cg
            xp1 = np.sqrt(np.sum((xyz1[:2] - cg[:2]) ** 2))
            zp1 = xyz1[2] - cg[2]
            xp2 = np.sqrt(np.sum((xyz2[:2] - cg[:2]) ** 2))
            zp2 = xyz2[2] - cg[2]

            # Only check this for partially submerged members
            if xyz1[2] * xyz2[2] > 0:  # pos * neg
                continue

            # Simplify by making zp1 above zp2
            if zp2 < zp1: # Our assumption that z1 is draft is incorrect
                # Swap variables
                zp1, zp2 = zp2, zp1
                xp1, xp2 = xp2, xp1
                xyz1, xyz2 = xyz2, xyz1

            # Coordinate transformation about CG and change in z-position
            _, zp1_h = util.rotate(0.0, 0.0, xp1, zp1, max_heel)      # Bottom point, we care about it going up
            _, zp2_h = util.rotate(0.0, 0.0, xp2, zp2, -max_heel)     # Top point, we care about it going down
            
            dz1 = zp1_h - zp1       # change in keel/draft
            dz2 = zp2   - zp2_h     # change in freeboard

            draft_margin[k] = -dz1 / xyz1[2]  # Adding negative because assume xyz1[2] is negative below water
            freeboard_margin[k] = dz2 / xyz2[2]

        # Ensure members have enough clearance from the waterline
        outputs["constr_freeboard_heel_margin"] = freeboard_margin
        outputs["constr_draft_heel_margin"] = draft_margin
        outputs["constr_fixed_margin"] = np.array(ballast_margin)

        # Make sure the fairlead depth is greater than the wave height with margin.  Should be <1
        outputs["constr_fairlead_wave"] = Hsig * gamma / fairlead

        # Compute the distance from the center of buoyancy to the metacentre (BM is naval architecture)
        # BM = Iw / V where V is the displacement volume (just computed)
        # Iw is the area moment of inertia (meters^4) of the water-plane cross section about the heel axis
        # For a spar, we assume this is just the I of a circle about x or y
        # See https://en.wikipedia.org/wiki/Metacentric_height
        # https://en.wikipedia.org/wiki/List_of_second_moments_of_area
        # and http://farside.ph.utexas.edu/teaching/336L/Fluidhtml/node30.html
        # Measure static stability:
        # 1. Center of buoyancy should be above CG (difference should be positive)
        # 2. Metacentric height should be positive
        Iwaterx_total = inputs["platform_Iwaterx"]
        Iwatery_total = inputs["platform_Iwatery"]
        V_platform = inputs["platform_displacement"]
        z_cb = inputs["platform_center_of_buoyancy"][2]
        buoyancy2metacentre_BM_roll = Iwaterx_total / V_platform
        buoyancy2metacentre_BM_pitch = Iwatery_total / V_platform
        outputs["metacentric_height_roll"] = buoyancy2metacentre_BM_roll - (cg[2] - z_cb)
        outputs["metacentric_height_pitch"] = buoyancy2metacentre_BM_pitch - (cg[2] - z_cb)

        # Position under the loads of the turbine.  Both should be <1
        outputs["constr_mooring_surge"] = self.largest(inputs, 0)[0] / (inputs["max_surge_fraction"] * inputs["water_depth"])
        outputs["constr_mooring_heel"] = self.largest(inputs, 3)[0] / inputs["operational_heel"]

    def largest(self, inputs, i):
        """Largest offset (i = 0) or heel (i = 3) of all load cases, in any direction, and its derivatives."""
        x = inputs["platform_offset"][i : i + 2, :]
        size = np.sqrt(np.sum(x**2, axis=0) + 1e-20)  # for a derivative at zero
        k = int(np.argmax(size))
        d = np.zeros(inputs["platform_offset"].shape)
        d[i : i + 2, k] = x[:, k] / size[k]
        return size[k], d

    def setup_partials(self):
        members = self.options["modeling_options"]["floating"]["members"]
        margins = ["constr_freeboard_heel_margin", "constr_draft_heel_margin"]
        self.declare_partials(margins, ["survival_heel", "system_center_of_mass"])
        n_ball = 0
        for k, name in enumerate(members["name"]):
            # The last node of a member can change, so that all of them are declared
            size = self._var_rel2meta[f"member{k}_{name}:nodes_xyz"]["size"]
            self.declare_partials(margins, f"member{k}_{name}:nodes_xyz", rows=np.full(size, k), cols=np.arange(size))
            i = np.arange(members["n_ballasts"][k])
            if i.size > 0:
                wrt = f"member{k}_{name}:constr_ballast_capacity"
                self.declare_partials("constr_fixed_margin", wrt, rows=n_ball + i, cols=i, val=1.0)
            n_ball += i.size

        self.declare_partials("constr_fairlead_wave", ["Hsig_wave", "mooring_fairlead_joints"])
        for of, wrt in (("metacentric_height_roll", "platform_Iwaterx"), ("metacentric_height_pitch", "platform_Iwatery")):
            self.declare_partials(of, [wrt, "platform_displacement"])
            self.declare_partials(of, "platform_center_of_buoyancy", rows=[0], cols=[2], val=1.0)
            self.declare_partials(of, "system_center_of_mass", rows=[0], cols=[2], val=-1.0)
        self.declare_partials("constr_mooring_surge", ["platform_offset", "max_surge_fraction", "water_depth"])
        self.declare_partials("constr_mooring_heel", ["platform_offset", "operational_heel"])

    def compute_partials(self, inputs, partials):
        cg, heel = inputs["system_center_of_mass"], inputs["survival_heel"][0]
        names = self.options["modeling_options"]["floating"]["members"]["name"]
        slope, dcg = np.zeros((2, len(names))), np.zeros((2, len(names), 3))
        margins = ("constr_draft_heel_margin", "constr_freeboard_heel_margin")
        for k, name in enumerate(names):
            xyz = inputs[f"member{k}_{name}:nodes_xyz"]
            last = np.where(xyz[:, 0] == NULL)[0][0] - 1
            dxyz = np.zeros((2,) + xyz.shape)
            if xyz[0, 2] * xyz[last, 2] <= 0:
                nodes = (0, last) if xyz[last, 2] >= xyz[0, 2] else (last, 0)
                for j, (i, sign) in enumerate(zip(nodes, (1.0, -1.0))):  # margin = -(sign * sin * x + (cos - 1) * z) / depth
                    arm, depth = xyz[i] - cg, xyz[i, 2]
                    x = np.sqrt(np.sum(arm[:2] ** 2))
                    rise = sign * np.sin(heel) * x + (np.cos(heel) - 1.0) * arm[2]
                    slope[j, k] = -(sign * np.cos(heel) * x - np.sin(heel) * arm[2]) / depth
                    d = -np.r_[sign * np.sin(heel) * arm[:2] / (x if x > 0 else 1.0), np.cos(heel) - 1.0] / depth
                    dcg[j, k] = -d
                    dxyz[j, i] = d + np.r_[0.0, 0.0, rise / depth**2]
            for j, of in enumerate(margins):
                partials[of, f"member{k}_{name}:nodes_xyz"] = dxyz[j].ravel()
        for j, of in enumerate(margins):
            partials[of, "survival_heel"], partials[of, "system_center_of_mass"] = slope[j], dcg[j]

        z = inputs["mooring_fairlead_joints"][:, 2]
        fairlead, i = np.abs(np.max(z)), np.argmax(z)
        d = np.zeros((len(z), 3))
        d[i, 2] = -1.1 * inputs["Hsig_wave"][0] / fairlead**2 * np.sign(z[i])
        partials["constr_fairlead_wave", "Hsig_wave"] = 1.1 / fairlead
        partials["constr_fairlead_wave", "mooring_fairlead_joints"] = d.ravel()

        V = inputs["platform_displacement"]
        for of, wrt in (("metacentric_height_roll", "platform_Iwaterx"), ("metacentric_height_pitch", "platform_Iwatery")):
            partials[of, wrt] = 1.0 / V
            partials[of, "platform_displacement"] = -inputs[wrt] / V**2

        limit = {"max_surge_fraction": inputs["max_surge_fraction"][0], "water_depth": inputs["water_depth"][0]}
        for of, i, limits in (
            ("constr_mooring_surge", 0, limit),
            ("constr_mooring_heel", 3, {"operational_heel": inputs["operational_heel"][0]}),
        ):
            size, d = self.largest(inputs, i)
            allowed = np.prod(list(limits.values()))
            partials[of, "platform_offset"] = d.ravel() / allowed
            for k, v in limits.items():
                partials[of, k] = -size / allowed / v


class RigidModes(ExplicitComponent):
    """
    Natural periods of the rigid motions of the platform with the turbine, without offset.

    All matrices are for motions of the origin on the water surface, with the coupling of the six motions.  A period has the name
    of the motion with the largest share of its kinetic energy, when the motions are those of the center of all masses,
    including the added mass.  The added mass is the one of strip theory and does not depend on the frequency, and the turbine
    is a rigid mass.
    """

    motions = ("surge", "sway", "heave", "roll", "pitch", "yaw")
    lowest = 1e-8  # of the squared frequencies: motions that are not stable get the period of 17 hours

    def setup(self):
        self.add_input("platform_added_mass", np.zeros((6, 6)), units="kg")
        self.add_input("system_mass", 0.0, units="kg")
        self.add_input("system_center_of_mass", np.zeros(3), units="m")
        self.add_input("system_I", np.zeros(6), units="kg*m**2")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("platform_displacement", 0.0, units="m**3")
        self.add_input("platform_center_of_buoyancy", np.zeros(3), units="m")
        self.add_input("platform_waterplane", np.zeros(6))
        self.add_input("mooring_stiffness", np.zeros((6, 6)), units="N/m")

        self.add_output("hydrostatic_stiffness", np.zeros((6, 6)), units="N/m", desc="Stiffness of buoyancy, without the weight")
        self.add_output("rigid_body_periods", np.zeros(6), units="s", desc="Natural periods of oscillation in 6 DOF")
        for name in self.motions:
            self.add_output(name + "_period", 0.0, units="s", desc=name.capitalize() + " period of oscillation")

    def matrices(self, inputs):
        """Mass, stiffness of buoyancy, and total stiffness."""
        mass, cg = inputs["system_mass"][0], inputs["system_center_of_mass"]
        M = util.mass_matrix(mass, cg, inputs["system_I"]) + inputs["platform_added_mass"]
        cb, waterplane = inputs["platform_center_of_buoyancy"], inputs["platform_waterplane"]
        buoyancy = hydrostatic_stiffness(inputs["rho_water"][0], inputs["platform_displacement"][0], cb, waterplane)
        # The loads that are not in the stiffness would make it symmetric
        K = buoyancy + weight_stiffness(mass, cg) + inputs["mooring_stiffness"]
        return 0.5 * (M + M.T), buoyancy, 0.5 * (K + K.T)

    def modes(self, inputs):
        """Squared frequencies in the order of the motions, and the modes as columns with a modal mass of one."""
        M, _, K = self.matrices(inputs)
        size = np.sqrt(np.diag(M))  # the masses and inertias have very different sizes
        lam, v = eigh(K / np.outer(size, size), M / np.outer(size, size))
        v = v / size[:, np.newaxis]

        # Kinetic energy of each motion about the center of mass
        S = M[:3, 3:] / np.diag(M)[:3, np.newaxis]
        center = 0.5 * np.array([S[1, 2] - S[2, 1], S[2, 0] - S[0, 2], S[0, 1] - S[1, 0]])
        T = np.eye(6)
        T[:3, 3:] = util.moved_with(center)
        moved = T @ v
        back = np.linalg.inv(T)
        energy = moved * (back.T @ M @ back @ moved)
        # Modes with the same frequency, such as surge and sway, can have any direction: align them with the motions
        for i in range(6):
            group = np.flatnonzero(np.abs(lam - lam[i]) <= 1e-5 * np.abs(lam[i]))
            if len(group) > 1 and group[0] == i:
                main = np.sort(np.argsort(-energy[:, group].sum(axis=1))[: len(group)])
                q, r = np.linalg.qr(moved[main][:, group].T)
                v[:, group] = v[:, group] @ (q * np.sign(np.diag(r)))
                moved = T @ v
                energy = moved * (back.T @ M @ back @ moved)
        order = linear_sum_assignment(-energy)[1]
        return lam[order], v[:, order]

    def compute(self, inputs, outputs):
        outputs["hydrostatic_stiffness"] = self.matrices(inputs)[1]
        lam, _ = self.modes(inputs)
        outputs["rigid_body_periods"] = T = 2.0 * np.pi / np.sqrt(np.maximum(lam, self.lowest))
        for name, period in zip(self.motions, T):
            outputs[name + "_period"] = period

    def setup_partials(self):
        self.declare_partials("rigid_body_periods", "*")
        for name in self.motions:
            self.declare_partials(name + "_period", "*")
        water = ["rho_water", "platform_displacement", "platform_center_of_buoyancy", "platform_waterplane"]
        self.declare_partials("hydrostatic_stiffness", water)

    def compute_partials(self, inputs, partials):
        lam, v = self.modes(inputs)
        slope = np.where(lam > self.lowest, -np.pi / np.maximum(lam, self.lowest) ** 1.5, 0.0)
        # A change of the matrices changes the squared frequencies by v @ (dK - lam dM) @ v
        pairs = np.einsum("im,jm->mij", v, v).reshape(6, 36)
        J = {"mooring_stiffness": pairs, "platform_added_mass": -lam[:, np.newaxis] * pairs}
        for wrt in inputs:
            if wrt not in J:
                J[wrt] = np.zeros((6, inputs[wrt].size))
                for i in range(inputs[wrt].size):
                    x = {k: inputs[k].astype(complex) for k in inputs}
                    x[wrt].flat[i] += 1j * STEP
                    with np.complex_step():
                        dM, dB, dK = (m.imag / STEP for m in self.matrices(x))
                    J[wrt][:, i] = pairs @ dK.ravel() - lam * (pairs @ dM.ravel())
                    if ("hydrostatic_stiffness", wrt) in partials:
                        partials["hydrostatic_stiffness", wrt][:, i] = dB.ravel()
            J[wrt] = slope[:, np.newaxis] * J[wrt]
            partials["rigid_body_periods", wrt] = J[wrt]
            for name, row in zip(self.motions, J[wrt]):
                partials[name + "_period", wrt] = row
