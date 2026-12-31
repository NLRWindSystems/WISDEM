"""Loads of the air on the bent and twisted blade, in balance with the shape that they cause.

CCBlade and a beam model take turns until the shape does not change.  The beam is a cantilever, whose forces and moments at each
section follow from the loads beyond it on the bent blade.  Curvature and twist follow from the 6x6 stiffness matrices of the
sections, and the shape from adding up their finite rotations.  This allows large deflections, and couples bending and torsion
through the shape, the shear center, and the off-diagonal entries of the matrices.

Axes of the blade c.s.: x downwind, y toward the trailing edge, z from root to tip, for a blade without pitch and twist.  Twist and
pitch turn the leading edge upwind.
"""

import logging

import scipy.sparse as sparse

import wisdem.commonse.cnumpy as np
from wisdem.ccblade.ccblade_component import CCBladeLoads, make_rotor
from wisdem.ccblade.derivatives import Dual, Inputs, RotorDerivatives, SparseJacobianComponent, concatenate
from wisdem.commonse import gravity
from wisdem.commonse.component import STEP
from wisdem.commonse.csystem import DirectionVector
from wisdem.rotorse import RPM2RS

logger = logging.getLogger("wisdem/weis")

DEG = np.pi / 180.0


def _matvec(A, x):
    return np.einsum("...ij,...j->...i", A, x)


def _cross(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.stack((
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ), axis=-1)  # fmt: skip


def _turns(v):
    """Rotation matrices of rotation vectors, whose length is the angle"""
    square = np.sum(v * v, axis=-1)
    small = square.real < 1e-8
    a = np.sqrt(np.where(small, 1.0, square))
    first = np.where(small, 1.0 - square / 6.0 + square**2 / 120.0, np.sin(a) / a)[..., None, None]
    second = np.where(small, 0.5 - square / 24.0 + square**2 / 720.0, (1.0 - np.cos(a)) / a**2)[..., None, None]
    zero = 0.0 * v[..., 0]
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    S = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(v.shape + (3,))
    return np.eye(3) + first * S + second * (S @ S)


def _frames(points, twist):
    """Axes of the segments between points as columns, for their twist in degrees"""
    z = points[..., 1:, :] - points[..., :-1, :]
    z = z / np.sqrt(np.sum(z * z, axis=-1))[..., None]
    y = np.stack((0.0 * z[..., 0], z[..., 2], -z[..., 1]), axis=-1)  # z cross the wind
    y = y / np.sqrt(np.sum(y * y, axis=-1))[..., None]
    x = _cross(y, z)
    c, s = np.cos(DEG * twist)[..., None], np.sin(DEG * twist)[..., None]
    return np.stack((c * x - s * y, s * x + c * y, z), axis=-1)


def _middle(x):
    """Mean at the segments of values at the stations, which are on the second axis"""
    return 0.5 * (x[:, 1:] + x[:, :-1])


def _to_stations(x):
    """Values at the stations from those at the segments"""
    return np.concatenate((x[:, :1], 0.5 * (x[:, 1:] + x[:, :-1]), x[:, -1:]), axis=1)


def _slope(points):
    """Angle of the blade from the plane of the rotor at the stations, in radians"""
    d = points[:, 1:] - points[:, :-1]
    return _to_stations(np.arctan2(-d[..., 0], d[..., 2]))


class BladeShape:
    """The step from one shape of the blade to the next, for several blades at once.

    All arrays have the blade as first axis.  The shape is the state x: the positions of the stations, the elastic twist of the
    stations (deg, positive turns the leading edge upwind), all in one row.
    """

    # what the step depends on besides the shape and the loads of the air, by name, with the shape for n stations
    PARAMETERS = dict(r=1, precurve=1, presweep=1, theta=1, K=36, I=36, offset=1, chord=1, pitch_load=0, Omega_load=0,
                      azimuth_load=0, precone=0, tilt=0)  # fmt: skip

    def __init__(self, n):
        self.n = n

    def start(self, v):
        """Shape without loads"""
        return np.concatenate((self.reference(v).reshape(len(v["r"]), -1), 0.0 * v["r"]), axis=1)

    def reference(self, v):
        return np.stack((v["precurve"], v["presweep"], v["r"]), axis=-1)

    def unpack(self, x):
        return x[:, : 3 * self.n].reshape(-1, self.n, 3), x[:, 3 * self.n :]

    def aerodynamic_forces(self, p, Np, Tp):
        """Forces per length of the blade at the stations"""
        a = _slope(p)
        return np.stack((Np * np.cos(a), -Tp, Np * np.sin(a)), axis=-1)

    def step(self, x, loads, v):
        """New shape for the shape x, the loads Np, Tp and Mp of the air on it (blades, 3 n), and the parameters v"""
        n, m = self.n, len(x)
        p, added = self.unpack(x)
        Np, Tp, Mp = loads[:, :n], loads[:, n : 2 * n], loads[:, 2 * n :]
        p0 = self.reference(v)
        twist = v["theta"] + v["pitch_load"]
        # the undeformed segments and those of this shape
        R0 = _frames(p0, _middle(twist))
        R = _frames(p, _middle(twist + added))
        d0, d = p0[:, 1:] - p0[:, :-1], p[:, 1:] - p[:, :-1]
        h, ds = np.sqrt(np.sum(d0 * d0, axis=-1)), np.sqrt(np.sum(d * d, axis=-1))
        at = _middle(p)

        # ---- loads on the segments: air
        F = _middle(self.aerodynamic_forces(p, Np, Tp)) * ds[..., None]
        arm = _middle(0.25 * v["chord"] - v["offset"])  # from the axis to the aerodynamic center, toward the trailing edge
        M = _middle(Mp)[..., None] * d + _cross(arm[..., None] * R[..., :, 1], F)

        # weight, and centrifugal forces
        inertia = _middle(v["I"].reshape(m, n, 6, 6))
        mass = inertia[..., 0, 0]
        center = np.stack((-inertia[..., 2, 4], inertia[..., 2, 3], 0.0 * mass), axis=-1) / mass[..., None]
        center = _matvec(R, center)
        cone, tilt, azimuth = (DEG * v[k] for k in ("precone", "tilt", "azimuth_load"))
        shaft = np.concatenate((np.cos(cone), 0.0 * cone, -np.sin(cone)), axis=1)[:, None]
        down = DirectionVector(0.0, 0.0, -gravity).yawToHub(tilt / DEG).hubToAzimuth(azimuth / DEG).azimuthToBlade(cone / DEG)
        weight = np.concatenate([np.broadcast_to(c, (m, 1)) for c in (down.x, down.y, down.z)], axis=1)[:, None]
        speed = (RPM2RS * v["Omega_load"])[..., None] ** 2
        across = lambda u: u - np.sum(u * shaft, axis=-1)[..., None] * shaft
        outward = lambda u: speed * across(u)
        W = (mass * h)[..., None]
        F = F + W * (outward(at + center) + weight)
        M = M + W * _cross(center, outward(at) + weight)
        # the moment that turns a section toward the plane of the rotor, from its own extent
        J = R @ inertia[..., 3:, 3:] @ np.swapaxes(R, -1, -2) * h[..., None, None]
        J = 0.5 * np.trace(J, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - J
        across_shaft = np.eye(3) - shaft[..., :, None] * shaft[..., None, :]
        J = (J @ across_shaft) * speed[..., None]
        M = M + np.stack((J[..., 1, 2] - J[..., 2, 1], J[..., 2, 0] - J[..., 0, 2], J[..., 0, 1] - J[..., 1, 0]), axis=-1)

        # ---- forces and moments in the middle of the segments, from the loads beyond
        beyond = lambda u: np.cumsum(u[:, ::-1], axis=1)[:, ::-1] - 0.5 * u
        force = beyond(F)
        moment = beyond(_cross(at, F) + M) - _cross(at, force)
        inward = np.swapaxes(R, -1, -2)
        internal = np.concatenate((_matvec(inward, force), _matvec(inward, moment)), axis=-1)
        strain = np.linalg.solve(_middle(v["K"].reshape(m, n, 6, 6)), internal[..., None])[..., 0]

        # ---- shape from the strains, from root to tip
        bend = _matvec(R0, strain[..., 3:]) * h[..., None]
        whole, half = _turns(bend), _turns(0.5 * bend)
        length = d0 * (1.0 + strain[..., 2:3])
        turn = np.broadcast_to(np.eye(3), (m, 3, 3))
        points, axes = [p0[:, 0]], []
        for i in range(n - 1):
            now = turn @ half[:, i]
            points.append(points[-1] + _matvec(now, length[:, i]))
            axes.append(now @ R0[:, i])
            turn = turn @ whole[:, i]
        points = np.stack(points, axis=1)
        Q = np.swapaxes(_frames(points, _middle(twist)), -1, -2) @ np.stack(axes, axis=1)
        turned = -np.arctan2(Q[..., 1, 0], Q[..., 0, 0]) / DEG
        # the root is clamped
        turned = np.concatenate((0.0 * turned[:, :1], _to_stations(turned)[:, 1:]), axis=1)
        return np.concatenate((points.reshape(m, -1), turned), axis=1)

    def results(self, x, loads, v):
        """Loads of the air per length of the blade without loads, normal and tangential to it and along it, at the stations,
        and the deflection of the stations in the azimuthal c.s."""
        n = self.n
        p, added = self.unpack(x)
        p0 = self.reference(v)
        length = lambda q: np.sqrt(np.sum((q[:, 1:] - q[:, :-1]) ** 2, axis=-1))
        F = self.aerodynamic_forces(p, loads[:, :n], loads[:, n : 2 * n]) * _to_stations(length(p) / length(p0))[..., None]
        a = _slope(p0)
        Px, Pz = F[..., 0] * np.cos(a) + F[..., 2] * np.sin(a), F[..., 2] * np.cos(a) - F[..., 0] * np.sin(a)
        d = p - p0
        cone = DEG * v["precone"]
        dx, dz = d[..., 0] * np.cos(cone) - d[..., 2] * np.sin(cone), d[..., 2] * np.cos(cone) + d[..., 0] * np.sin(cone)
        return np.concatenate((Px, F[..., 1], Pz, dx, d[..., 1], dz, added), axis=1)


class Acceleration:
    """Anderson's method for fixed points: the next x from the last ones and the changes f(x) - x.

    The weights of the last points minimize the change that is expected for the next one.  The imaginary parts of numbers with a
    complex step converge together with the real ones.
    """

    def __init__(self, memory=6, share=0.7):
        self.memory, self.share, self.points, self.unit = memory, share, [], 0.0

    def __call__(self, x, change):
        kind = np.result_type(x, change)
        self.unit = self.unit or np.max(np.abs(np.imag(change)))
        flat = lambda y: np.concatenate((np.real(y), np.imag(y) / self.unit)) if self.unit else np.real(y)
        x, change = flat(x), flat(change)
        self.points = self.points[-self.memory :] + [(x, change)]
        x = x + self.share * change
        if len(self.points) > 1:
            dx, df = (np.diff(np.stack(y, axis=1), axis=1) for y in zip(*self.points))
            weights = np.linalg.lstsq(np.real(df), np.real(change), rcond=1e-10)[0]
            x = x - (dx + self.share * df) @ weights
        if not self.unit:
            return x
        x = np.real(x)
        n = len(x) // 2
        return (x[:n] + 1j * self.unit * x[n:]).astype(kind)


RESULTS = ("loads_Px", "loads_Py", "loads_Pz", "dx", "dy", "dz", "twist_deflection")


class DeflectedBladeLoads(SparseJacobianComponent):
    """
    Loads of the air along the blade as in CCBladeLoads, but on the blade as it is bent and twisted by these loads, its weight, and
    the centrifugal forces.

    The loads are given per length of the undeformed blade and in its blade-aligned coordinate system, so that they replace those
    of CCBladeLoads.  The derivatives are analytic, and include the change of the shape: with the step x = G(x, L(x, u), u) from one
    shape x to the next, and the loads L, the implicit function theorem gives (1 - G_x - G_L L_x) dx = (G_L L_u + G_u) du.

    Parameters
    ----------
    as in CCBladeLoads, and
    presweep : numpy array[n_span]
        Presweep at each section.
    presweepTip : float
        Presweep at tip.
    section_offset_y : numpy array[n_span]
        Distance from the leading edge to the reference axis along the chord.
    K : numpy array[n_span, 6, 6]
        Stiffness matrices of the sections at the reference axis.
    I : numpy array[n_span, 6, 6]
        Inertia matrices of the sections at the reference axis.

    Returns
    -------
    as in CCBladeLoads, and
    dx, dy, dz : numpy array[n_span]
        Deflection of the blade in the azimuthal c.s.
    twist_deflection : numpy array[n_span]
        Elastic twist, positive if the leading edge turns upwind, which decreases the angle of attack.
    """

    max_iterations = 100
    tolerance = 1e-10  # over the length of the blade

    def initialize(self):
        self.options.declare("modeling_options")

    def setup(self):
        CCBladeLoads.setup(self)  # the same inputs and outputs
        n = self.n_span
        self.add_input("presweep", val=np.zeros(n), units="m")
        self.add_input("presweepTip", val=0.0, units="m")
        self.add_input("section_offset_y", val=np.zeros(n), units="m", desc="distance from the leading edge to the reference axis")
        self.add_input("K", val=np.zeros((n, 6, 6)), desc="stiffness matrices of the sections at the reference axis")
        self.add_input("I", val=np.zeros((n, 6, 6)), desc="inertia matrices of the sections at the reference axis")
        for k in "xyz":
            self.add_output("d" + k, val=np.zeros(n), units="m", desc="deflection of the blade in the azimuthal c.s.")
        self.add_output(
            "twist_deflection", val=np.zeros(n), units="deg", desc="elastic twist, positive with the leading edge turning upwind"
        )
        self.shape = BladeShape(n)

    # ---- the rotor with a bent blade
    MOVED = dict(precurve=0, presweep=1, r=2)
    TIPS = dict(precurve="precurveTip", presweep="presweepTip", r="Rtip")

    def bent_inputs(self, inputs, x):
        """Inputs of CCBlade for a shape x"""
        p, added = self.shape.unpack(x[None, :])
        bent = {k: inputs[k] for k in inputs}
        for k, j in self.MOVED.items():
            bent[k] = p[0, :, j]
            # the rotor ends a little beyond the last station
            bent[self.TIPS[k]] = inputs[self.TIPS[k]] + (p[0, -1, j] - inputs[k][-1])
        bent["theta"] = inputs["theta"] + added[0]
        return bent

    def operating_point(self, inputs):
        return [inputs[k + "_load"][0] for k in ("V", "Omega", "pitch", "azimuth")]

    def air(self, inputs, discrete_inputs, x, airfoils):
        """Np, Tp and Mp in one row, for a shape x"""
        rotor = make_rotor(self.bent_inputs(inputs, x), discrete_inputs, airfoils=airfoils)
        res = rotor.rotor.loads(*self.operating_point(inputs))
        return np.concatenate([np.ravel(res[k]) for k in ("Np", "Tp", "Mp")])

    @staticmethod
    def parameters(inputs):
        """Inputs of the beam model, as one blade"""
        names = {k: "section_offset_y" if k == "offset" else k for k in BladeShape.PARAMETERS}
        return {k: np.reshape(inputs[name], (1, -1)) for k, name in names.items()}

    def balance(self, inputs, discrete_inputs):
        """Shape of the blade in balance, and the loads"""
        v = self.parameters(inputs)
        x = self.shape.start(v)[0]
        airfoils = make_rotor(inputs, discrete_inputs).af
        size = np.max(np.abs(np.real(inputs["r"])))
        steps = Acceleration()
        for i in range(self.max_iterations):
            loads = self.air(inputs, discrete_inputs, x, airfoils)
            change = self.shape.step(x[None, :], loads[None, :], v)[0] - x
            x = steps(x, change)
            largest = np.max(np.abs(np.real(change)))  # m and deg
            if largest < self.tolerance * size and np.max(np.abs(np.imag(change))) <= 1e-9 * np.max(np.abs(np.imag(x))):
                break
        else:
            message = "The deflected shape of the blade does not converge: the last step still moves it by {:.2g} m or deg"
            logger.warning(message.format(largest))
        self.iterations = i + 1
        return x, self.air(inputs, discrete_inputs, x, airfoils), v

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        x, loads, v = self.balance(inputs, discrete_inputs)
        outputs["loads_r"] = inputs["r"]
        for k, y in zip(RESULTS, np.split(self.shape.results(x[None, :], loads[None, :], v)[0], len(RESULTS))):
            outputs[k] = y

    # ---- derivatives
    def setup_partials(self):
        self.declare_partials("loads_r", "r")
        every = [k for k in self._var_rel_names["input"]]
        wrt = [k.rsplit(".", 1)[-1] for k in every]
        self.declare_partials(list(RESULTS), [k for k in wrt if k not in ("airfoils_aoa", "airfoils_Re")])

    def derivatives(self, inputs, discrete_inputs):
        n, shape = self.n_span, self.shape
        x, _, v = self.balance(inputs, discrete_inputs)

        # loads of the air with respect to the inputs of CCBlade, for the bent blade
        y = Inputs(self.bent_inputs(inputs, x))
        res = RotorDerivatives(make_rotor(y.values, discrete_inputs), y).loads(
            *(y[k + "_load"] for k in ("V", "Omega", "pitch", "azimuth")), ["Np", "Tp", "Mp"]
        )
        air = concatenate([res[k] for k in ("Np", "Tp", "Mp")])
        # The positions of the stations come from the shape and not from the inputs.  The tip moves with the last station,
        # but not if that moves in the undeformed blade.
        L, L_x = air.d.tolil(), np.zeros((3 * n, 4 * n))
        for k, j in self.MOVED.items():
            L_x[:, j : 3 * n : 3] = y.block(air, k).toarray()
            tip = y.block(air, self.TIPS[k]).toarray()[:, 0]
            L_x[:, 3 * n - 3 + j] += tip
            L[:, y.columns[k]] = 0.0
            L[:, y.columns[k].stop - 1] = -tip[:, None]
        L_x[:, 3 * n :] = y.block(air, "theta").toarray()

        # the step of the shape and the results, with complex steps for many blades at the same time
        columns = dict(shape=x[None, :], loads=air.v[None, :], **v)
        G, R = {}, {}
        for name, value in columns.items():
            size = value.shape[1]
            G[name], R[name] = np.zeros((4 * n, size)), np.zeros((len(RESULTS) * n, size))
            for first in range(0, size, 256):
                part = np.arange(first, min(first + 256, size))
                moved = np.repeat(value.astype(complex), len(part), axis=0)
                moved[np.arange(len(part)), part] += 1j * STEP
                blades = {k: np.broadcast_to(u, (len(part), u.shape[1])) for k, u in columns.items()}
                blades[name] = moved
                state = blades.pop("shape"), blades.pop("loads"), blades
                G[name][:, part] = shape.step(*state).imag.T / STEP
                R[name][:, part] = shape.results(*state).imag.T / STEP

        # results with respect to loads and parameters, with the change of the shape: adjoint method
        change = np.eye(4 * n) - G["shape"] - G["loads"] @ L_x
        adjoint = np.linalg.solve(change.T, (R["shape"] + R["loads"] @ L_x).T).T
        J = sparse.csr_matrix(R["loads"] + adjoint @ G["loads"]) @ L.tocsr()
        for k in v:
            J = J + y.matrix(R[k] + adjoint @ G[k], "section_offset_y" if k == "offset" else k)
        J.sort_indices()
        value = shape.results(x[None, :], air.v[None, :], v)[0]
        out = {k: Dual(value[i * n : (i + 1) * n], J[i * n : (i + 1) * n]) for i, k in enumerate(RESULTS)}
        out["loads_r"] = Dual(inputs["r"], y.matrix(np.eye(n), "r"))
        return out
