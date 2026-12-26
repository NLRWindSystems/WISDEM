import wisdem.commonse.cnumpy as np
import openmdao.api as om

import wisdem.commonse.utilities as util
from wisdem.commonse import eps, gravity
from wisdem.commonse.cylinder_member import NULL
from wisdem.floatingse.floating_system import platform_sizes
from wisdem.commonse.component import ExplicitComponent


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
        self.add_input("fairlead_radius", 0.0, units="m")
        self.add_input("fairlead", 0.0, units="m")
        self.add_input("survival_heel", 0.0, units="rad")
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
        self.add_input("transition_node", np.zeros(3), units="m")

        self.add_input("turbine_F", np.zeros((3, n_dlc)), units="N")
        self.add_input("turbine_M", np.zeros((3, n_dlc)), units="N*m")
        self.add_input("max_surge_restoring_force", 0.0, units="N")
        self.add_input("operational_heel_restoring_force", np.zeros(6), units="N")
        self.add_input("survival_heel_restoring_force", np.zeros(6), units="N")

        self.add_output("constr_freeboard_heel_margin", np.zeros(n_member))
        self.add_output("constr_draft_heel_margin", np.zeros(n_member))
        self.add_output("constr_fixed_margin", np.zeros(tot_ball))
        self.add_output("constr_fairlead_wave", 0.0)
        self.add_output("constr_mooring_surge", 0.0)
        self.add_output("constr_mooring_heel", 0.0)
        self.add_output("metacentric_height_roll", 0.0, units="m")
        self.add_output("metacentric_height_pitch", 0.0, units="m")

    def compute(self, inputs, outputs):
        opt = self.options["modeling_options"]
        n_member = opt["floating"]["members"]["n_members"]

        # Unpack inputs
        Hsig = np.scalar(inputs["Hsig_wave"][0])
        fairlead = np.abs(np.scalar(inputs["fairlead"][0]))
        R_fairlead = np.scalar(inputs["fairlead_radius"][0])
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

        # Mooring strength checks
        F_turb = inputs["turbine_F"].max(axis=1)
        M_turb = inputs["turbine_M"].max(axis=1)
        surge_restore = inputs["max_surge_restoring_force"]
        outputs["constr_mooring_surge"] = surge_restore - F_turb[0]
        heel_restore = inputs["operational_heel_restoring_force"]
        # (fairlead is assumed negative, made positive above, would otherwise be cg-fairlead)
        M_heel_restore = R_fairlead * heel_restore[2] + (cg[2] + fairlead) * heel_restore[:2].sum() + heel_restore[4]
        trans2cg = inputs["transition_node"][2] - cg[2]
        outputs["constr_mooring_heel"] = M_heel_restore - F_turb[0] * trans2cg - M_turb[1]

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

        self.declare_partials("constr_fairlead_wave", ["Hsig_wave", "fairlead"])
        for of, wrt in (("metacentric_height_roll", "platform_Iwaterx"), ("metacentric_height_pitch", "platform_Iwatery")):
            self.declare_partials(of, [wrt, "platform_displacement"])
            self.declare_partials(of, "platform_center_of_buoyancy", rows=[0], cols=[2], val=1.0)
            self.declare_partials(of, "system_center_of_mass", rows=[0], cols=[2], val=-1.0)
        self.declare_partials("constr_mooring_surge", "max_surge_restoring_force", val=1.0)
        self.declare_partials(["constr_mooring_surge", "constr_mooring_heel"], "turbine_F")
        self.declare_partials(
            "constr_mooring_heel",
            ["turbine_M", "fairlead", "fairlead_radius", "operational_heel_restoring_force", "system_center_of_mass", "transition_node"],
        )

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

        fairlead, sign = np.abs(inputs["fairlead"][0]), np.sign(inputs["fairlead"][0])
        partials["constr_fairlead_wave", "Hsig_wave"] = 1.1 / fairlead
        partials["constr_fairlead_wave", "fairlead"] = -1.1 * inputs["Hsig_wave"] / fairlead**2 * sign

        V = inputs["platform_displacement"]
        for of, wrt in (("metacentric_height_roll", "platform_Iwaterx"), ("metacentric_height_pitch", "platform_Iwatery")):
            partials[of, wrt] = 1.0 / V
            partials[of, "platform_displacement"] = -inputs[wrt] / V**2

        # Largest loads of all load cases
        F, M = inputs["turbine_F"], inputs["turbine_M"]
        dF, dM = np.zeros(F.shape), np.zeros(M.shape)
        dF[0, np.argmax(F[0])] = dM[1, np.argmax(M[1])] = -1.0
        restore = inputs["operational_heel_restoring_force"]
        trans2cg, radius, side = inputs["transition_node"][2] - cg[2], inputs["fairlead_radius"][0], restore[:2].sum()
        partials["constr_mooring_surge", "turbine_F"] = dF.ravel()
        partials["constr_mooring_heel", "turbine_F"] = trans2cg * dF.ravel()
        partials["constr_mooring_heel", "turbine_M"] = dM.ravel()
        partials["constr_mooring_heel", "fairlead"] = sign * side
        partials["constr_mooring_heel", "fairlead_radius"] = restore[2]
        arm = cg[2] + fairlead
        partials["constr_mooring_heel", "operational_heel_restoring_force"] = np.r_[arm, arm, radius, 0.0, 1.0, 0.0]
        partials["constr_mooring_heel", "system_center_of_mass"] = np.r_[0.0, 0.0, side + F[0].max()]
        partials["constr_mooring_heel", "transition_node"] = np.r_[0.0, 0.0, -F[0].max()]


class RigidModes(ExplicitComponent):
    def setup(self):
        self.add_input("platform_Awater", 0.0, units="m**2")
        self.add_input("platform_added_mass", np.zeros(6), units="kg")
        self.add_input("system_mass", 0.0, units="kg")
        self.add_input("system_center_of_mass", np.zeros(3), units="m")
        self.add_input("system_I", np.zeros(6), units="kg*m**2")
        self.add_input("rho_water", 0.0, units="kg/m**3")
        self.add_input("platform_displacement", 0.0, units="m**3")
        self.add_input("metacentric_height_roll", 0.0, units="m")
        self.add_input("metacentric_height_pitch", 0.0, units="m")
        self.add_input("mooring_stiffness", np.zeros((6, 6)), units="N/m")

        self.add_output(
            "hydrostatic_stiffness", np.zeros(6), units="N/m", desc="Summary hydrostatic stiffness of structure"
        )
        self.add_output("rigid_body_periods", np.zeros(6), units="s", desc="Natural periods of oscillation in 6 DOF")
        self.add_output("surge_period", 0.0, units="s", desc="Surge period of oscillation")
        self.add_output("sway_period", 0.0, units="s", desc="Sway period of oscillation")
        self.add_output("heave_period", 0.0, units="s", desc="Heave period of oscillation")
        self.add_output("roll_period", 0.0, units="s", desc="Roll period of oscillation")
        self.add_output("pitch_period", 0.0, units="s", desc="Pitch period of oscillation")
        self.add_output("yaw_period", 0.0, units="s", desc="Yaw period of oscillation")

    def compute(self, inputs, outputs):
        # Number of degrees of freedom
        nDOF = 6

        # Unpack variables
        rhoWater = np.scalar(inputs["rho_water"][0])
        m_system = np.scalar(inputs["system_mass"][0])
        I_system = inputs["system_I"]
        z_cg = np.scalar(inputs["system_center_of_mass"][-1])
        A_mat = inputs["platform_added_mass"]
        V_system = np.scalar(inputs["platform_displacement"][0])
        h_metacentric_roll = np.scalar(inputs["metacentric_height_roll"][0])
        h_metacentric_pitch = np.scalar(inputs["metacentric_height_pitch"][0])
        Awater = np.scalar(inputs["platform_Awater"][0])
        K_moor = np.diag(inputs["mooring_stiffness"])

        # Compute elements on mass matrix diagonal
        # Surge, sway, heave just use normal inertia (without mooring according to Senu)
        # Roll, pitch, yaw use system moment of inertia
        M_mat = np.r_[m_system * np.ones(3), I_system[:3]]

        # Structural stiffness
        K_struct = np.zeros(nDOF)
        K_struct[3:5] = np.abs(m_system * gravity * z_cg)

        # Hydrostatic stiffness has contributions in heave (K33) and roll/pitch (K44/55)
        # See DNV-RP-H103: Modeling and Analyis of Marine Operations
        K_hydro = np.zeros(nDOF)
        K_hydro[2] = rhoWater * gravity * Awater
        # Roll
        K_hydro[3] = rhoWater * gravity * V_system * h_metacentric_roll
        # Pitch
        K_hydro[4] = rhoWater * gravity * V_system * h_metacentric_pitch
        outputs["hydrostatic_stiffness"] = K_hydro

        # Now compute all six natural periods at once
        K_total = np.maximum(K_struct + K_hydro + K_moor, 0.0)
        outputs["rigid_body_periods"] = 2 * np.pi * np.sqrt((M_mat + A_mat) / (K_total + eps))
        outputs["surge_period"] = outputs["rigid_body_periods"][0]
        outputs["sway_period"] = outputs["rigid_body_periods"][1]
        outputs["heave_period"] = outputs["rigid_body_periods"][2]
        outputs["roll_period"] = outputs["rigid_body_periods"][3]
        outputs["pitch_period"] = outputs["rigid_body_periods"][4]
        outputs["yaw_period"] = outputs["rigid_body_periods"][5]

    motions = ("surge", "sway", "heave", "roll", "pitch", "yaw")

    def setup_partials(self):
        # Rows with a dependency, in rigid_body_periods and as the single periods
        stiff = {"rho_water": [2, 3, 4], "platform_Awater": [2], "platform_displacement": [3, 4],
                 "metacentric_height_roll": [3], "metacentric_height_pitch": [4]}  # fmt: skip
        self._places = {k: (np.array(v), np.zeros(len(v), dtype=int)) for k, v in stiff.items()}
        for k, v in self._places.items():
            self.declare_partials("hydrostatic_stiffness", k, rows=v[0], cols=v[1])
        self._places.update(
            platform_added_mass=(np.arange(6), np.arange(6)),
            system_mass=(np.arange(5), np.zeros(5, dtype=int)),
            system_center_of_mass=(np.array([3, 4]), np.array([2, 2])),
            system_I=(np.array([3, 4, 5]), np.arange(3)),
            mooring_stiffness=(np.arange(6), 7 * np.arange(6)),
        )
        for k, (rows, cols) in self._places.items():
            self.declare_partials("rigid_body_periods", k, rows=rows, cols=cols)
            for i, j in zip(rows, cols):
                self.declare_partials(self.motions[i] + "_period", k, rows=[0], cols=[j])

    def compute_partials(self, inputs, partials):
        rho, V, area, m = (inputs[k][0] for k in ("rho_water", "platform_displacement", "platform_Awater", "system_mass"))
        roll, pitch = inputs["metacentric_height_roll"][0], inputs["metacentric_height_pitch"][0]
        z = inputs["system_center_of_mass"][2]
        dK = {
            "rho_water": gravity * np.array([area, V * roll, V * pitch]),
            "platform_Awater": np.array([rho * gravity]),
            "platform_displacement": rho * gravity * np.array([roll, pitch]),
            "metacentric_height_roll": np.array([rho * gravity * V]),
            "metacentric_height_pitch": np.array([rho * gravity * V]),
        }
        for k, v in dK.items():
            partials["hydrostatic_stiffness", k] = v

        K = rho * gravity * np.array([0.0, 0.0, area, V * roll, V * pitch, 0.0]) + np.diag(inputs["mooring_stiffness"])
        K[3:5] += np.abs(m * gravity * z)
        M = np.r_[m * np.ones(3), inputs["system_I"][:3]] + inputs["platform_added_mass"]
        total = np.maximum(K, 0.0) + eps
        dT_dM = np.pi / np.sqrt(M * total)
        dT_dK = -np.pi * np.sqrt(M / total) / total * np.where(K > 0.0, 1.0, np.where(K == 0.0, 0.5, 0.0))

        lift = gravity * np.sign(m * z)  # stiffness from the height of the mass center
        dK["system_mass"] = np.r_[np.zeros(3), lift * z, lift * z]
        dK["system_center_of_mass"] = lift * m * np.ones(2)
        dK["mooring_stiffness"] = np.ones(6)
        dM = {"platform_added_mass": np.ones(6), "system_mass": np.r_[np.ones(3), 0.0, 0.0], "system_I": np.ones(3)}
        for k, (rows, cols) in self._places.items():
            d = dK.get(k, 0.0) * dT_dK[rows] + dM.get(k, 0.0) * dT_dM[rows]
            partials["rigid_body_periods", k] = d
            for i, v in zip(rows, d):
                partials[self.motions[i] + "_period", k] = v
