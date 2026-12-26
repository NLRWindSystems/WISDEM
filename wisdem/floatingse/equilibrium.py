"""Static equilibrium of the floating system under the loads of the turbine."""

import logging

import wisdem.commonse.cnumpy as np
import wisdem.commonse.utilities as util
from wisdem.commonse import gravity
from wisdem.commonse.component import MatrixFreeComponent
from wisdem.floatingse.mooring import MooringSystem, add_mooring_inputs, kinds

logger = logging.getLogger("wisdem/weis")


def rotation(angles):
    """Matrix from directions of the platform to global ones for roll, pitch and yaw, as in MoorPy."""
    (sx, sy, sz), (cx, cy, cz) = np.sin(angles), np.cos(angles)
    return np.array(
        [
            [cz * cy, cz * sy * sx - cx * sz, sz * sx + cz * cx * sy],
            [cy * sz, cz * cx + sz * sy * sx, cx * sz * sy - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    )


def wrench(point, force):
    return np.concatenate((force, np.cross(point, force)))


def hydrostatic_stiffness(rho, displacement, cb, waterplane):
    """Stiffness (6, 6) of buoyancy for motions of the origin, which is on the water surface."""
    area, Sx, Sy, Sxx, Syy, Sxy = waterplane
    lift = displacement * cb[2]
    zero = 0.0 * area
    K = np.zeros((6, 6))
    K[2:5, 2:5] = np.array([[area, Sy, -Sx], [Sy, Syy + lift, -Sxy], [-Sx, -Sxy, Sxx + lift]])
    K[3:5, 5] = np.array([-displacement * cb[0], -displacement * cb[1]]) + zero
    return rho * gravity * K


def weight_stiffness(mass, cg):
    """Stiffness (6, 6) of the weight of a mass for motions of the origin."""
    K = np.zeros((6, 6))
    K[3, 3] = K[4, 4] = -cg[2]
    K[3, 5], K[4, 5] = cg[0], cg[1]
    return mass * gravity * K


def turbine_external(F, M, mass, arm):
    """Loads of the turbine without its weight, as force and moment at its base.  arm is the mass center from the base."""
    weight = np.array([0.0, 0.0, -gravity]) * mass
    return F - weight, M - np.cross(arm, weight)


class PlatformEquilibrium(MatrixFreeComponent):
    """
    Position of the platform in which weight, buoyancy, the mooring lines and the loads of the turbine are in balance.

    The equations hold for large offsets and moderate angles: MoorPy computes the mooring lines at the position of the platform,
    weights and buoyancy turn with the platform, and the displaced volume changes with the waterplane.  The loads of the turbine
    are the ones at the tower base for each load case, and keep their directions.  Waves, current and drift forces on the hull are
    not included, because WISDEM only knows the largest wave loads and not their mean.

    Parameters
    ----------
    system_mass, system_center_of_mass : with the turbine and the variable ballast
    platform_displacement, platform_center_of_buoyancy, platform_waterplane : see PlatformFrame
    turbine_F, turbine_M : numpy array[3, n_dlc], [N], [N*m]
        loads at the tower base, including the weight of the turbine
    turbine_mass, turbine_cg : of the tower and RNA, to take their weight out of the loads
    transition_node : numpy array[3], [m]
        position of the tower base
    and the inputs of MooringSystem

    Returns
    -------
    platform_offset : numpy array[6, n_dlc], [m], [rad]
        surge, sway, heave, roll, pitch and yaw of the origin
    mooring_load : numpy array[n_attach, 3, n_dlc], [N]
        forces on the platform at the fairleads
    mooring_tension : numpy array[n_lines, n_dlc], [N]
        largest tension of each line
    mooring_anchor_load : numpy array[n_anchors, 3, n_dlc], [N]
        forces on the anchors
    """

    derivative_method = "fd"  # of the forces at a given position; the derivatives of the position follow from the balance
    step = np.array([1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5])

    def initialize(self):
        self.options.declare("options")

    def setup(self):
        opt = self.options["options"]
        n_dlc = opt["WISDEM"]["n_dlc"]
        fairleads, anchors, _ = kinds(opt["mooring"])
        add_mooring_inputs(self, opt["mooring"])
        self.add_input("system_mass", 0.0, units="kg")
        self.add_input("system_center_of_mass", np.zeros(3), units="m")
        self.add_input("platform_displacement", 0.0, units="m**3")
        self.add_input("platform_center_of_buoyancy", np.zeros(3), units="m")
        self.add_input("platform_waterplane", np.zeros(6))
        self.add_input("turbine_F", np.zeros((3, n_dlc)), units="N")
        self.add_input("turbine_M", np.zeros((3, n_dlc)), units="N*m")
        self.add_input("turbine_mass", 0.0, units="kg")
        self.add_input("turbine_cg", np.zeros(3), units="m")
        self.add_input("transition_node", np.zeros(3), units="m")

        self.add_output("platform_offset", np.zeros((6, n_dlc)), desc="m for translations and rad for rotations")
        self.add_output("mooring_load", np.zeros((len(fairleads), 3, n_dlc)), units="N")
        self.add_output("mooring_tension", np.zeros((len(opt["mooring"]["line_ends"]), n_dlc)), units="N")
        self.add_output("mooring_anchor_load", np.zeros((len(anchors), 3, n_dlc)), units="N")

    def balance(self, x, inputs, k, system):
        """Sum of all forces and moments at the origin of the platform, in the position x."""
        R = rotation(x[3:])
        rho = inputs["rho_water"][0]
        up = np.array([0.0, 0.0, gravity])
        total = system.move(x)
        total = total + wrench(R @ inputs["system_center_of_mass"], -inputs["system_mass"][0] * up)
        V = inputs["platform_displacement"][0]
        total = total + wrench(R @ inputs["platform_center_of_buoyancy"], rho * V * up)

        # The rise of a point of the waterplane is z + a x + b y
        area, Sx, Sy, Sxx, Syy, Sxy = inputs["platform_waterplane"]
        z, (a, b) = x[2], R[2, :2]
        volume = z * area + a * Sx + b * Sy
        moment = np.array([z * Sx + a * Sxx + b * Sxy, z * Sy + a * Sxy + b * Syy, 0.0])
        total = total - rho * np.concatenate((volume * up, np.cross(R @ moment, up)))

        base = inputs["transition_node"]
        F, M = turbine_external(inputs["turbine_F"][:, k], inputs["turbine_M"][:, k], inputs["turbine_mass"][0], inputs["turbine_cg"] - base)
        total = total + wrench(R @ base, F)
        return total + np.concatenate((np.zeros(3), M))

    def jacobian(self, x, inputs, k, system):
        J = np.zeros((6, 6))
        for i, h in enumerate(self.step):
            e = h * np.eye(6)[i]
            J[:, i] = (self.balance(x + e, inputs, k, system) - self.balance(x - e, inputs, k, system)) / (2.0 * h)
        return J

    def solve(self, inputs, k, system):
        """Newton's method with limited steps, because the lines become stiff once they are lifted from the seabed."""
        x = np.zeros(6)
        limit = np.r_[0.1 * inputs["water_depth"][0] * np.ones(3), 0.15 * np.ones(3)]
        scale = inputs["system_mass"][0] * gravity * np.r_[np.ones(3), 10.0 * np.ones(3)]
        try:
            f = self.balance(x, inputs, k, system)
            for _ in range(60):
                dx = -np.linalg.lstsq(self.jacobian(x, inputs, k, system), f, rcond=1e-14)[0]
                dx = dx / max(np.max(np.abs(dx) / limit), 1.0)
                for _ in range(12):
                    f_new = self.balance(x + dx, inputs, k, system)
                    if np.linalg.norm(f_new / scale) < np.linalg.norm(f / scale):
                        break
                    dx = 0.5 * dx
                x, f = x + dx, f_new
                if np.max(np.abs(f / scale)) < 1e-10 or np.max(np.abs(dx) / limit) < 1e-10:
                    if np.max(np.abs(x[3:5])) > 0.5 * np.pi or np.max(np.abs(f / scale)) > 1e-6:
                        break
                    return x
        except Exception as error:  # MoorPy has no class of its own for lines that it cannot solve
            logger.warning(f"MoorPy failed: {error}")
        logger.warning(f"No equilibrium of the floating platform found for load case {k + 1}: it is not stable, or its loads are too large")
        return np.clip(x, -10.0 * limit, 10.0 * limit)

    def compute(self, inputs, outputs):
        system = MooringSystem(inputs, self.options["options"]["mooring"])
        for k in range(inputs["turbine_F"].shape[1]):
            outputs["platform_offset"][:, k] = x = self.solve(inputs, k, system)
            size = np.r_[np.ones(3), 0.05 * np.ones(3)]  # rad per m, for numbers of about the same size
            stiffness = -self.jacobian(x, inputs, k, system) * size * size[:, np.newaxis]
            if np.min(np.linalg.eigvalsh(0.5 * (stiffness + stiffness.T))) < 0.0:
                logger.warning(f"The equilibrium of the floating platform for load case {k + 1} is not stable: the platform would capsize or drift")
            self.loads(x, k, system, outputs)

    def loads(self, x, k, system, outputs):
        system.move(x)
        outputs["mooring_load"][:, :, k] = system.fairlead_loads()
        outputs["mooring_tension"][:, k] = system.tensions()
        outputs["mooring_anchor_load"][:, :, k] = system.anchor_loads()

    def directional_derivative(self, inputs, direction):
        """The position moves so that the forces stay in balance: J dx + df = 0, with the change df at a fixed position."""
        opt = self.options["options"]["mooring"]
        now = self._point(inputs)
        if getattr(self, "_state", None) is None or self._state[0] != now:
            system = MooringSystem(inputs, opt)
            solved = []
            for k in range(inputs["turbine_F"].shape[1]):
                x = self.solve(inputs, k, system)
                solved.append((x, np.linalg.pinv(self.jacobian(x, inputs, k, system), rcond=1e-14)))
            self._state = now, solved
        size = max(np.max(np.abs(v)) / (np.max(np.abs(inputs[k])) or 1.0) for k, v in direction.items())
        h = self.fd_step / size
        sides = []
        for sign in (1.0, -1.0):
            moved = {k: inputs[k] + sign * h * direction[k] if k in direction else inputs[k] for k in inputs}
            sides.append((sign, moved, MooringSystem(moved, opt)))

        dy = {k: np.zeros(self._var_rel2meta[k]["shape"]) for k in self._var_rel_names["output"]}
        for k, (x, inverse) in enumerate(self._state[1]):
            df = sum(sign * self.balance(x, moved, k, system) for sign, moved, system in sides) / (2.0 * h)
            dy["platform_offset"][:, k] = dx = -inverse @ df
            for sign, _, system in sides:
                y = {name: np.zeros(v.shape) for name, v in dy.items()}
                self.loads(x + sign * h * dx, k, system, y)
                for name in y:
                    if name != "platform_offset":
                        dy[name] += sign * y[name] / (2.0 * h)
        return dy

    def setup_partials(self):
        self.declare_partials("*", "*")
