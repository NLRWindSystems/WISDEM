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


def blade_deflects(rotorse_options):
    """Whether any analysis needs the stiffness matrices of the sections for the shape of the loaded blade"""
    return any(rotorse_options.get("aeroelastic_" + k, False) for k in ("deflection", "performance"))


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

    def __init__(self, n, revolution=False):
        """n: stations.  revolution: with the mean weight over one revolution, in place of that at azimuth_load"""
        self.n, self.revolution = n, revolution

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
        return self.bent(self.strains(x, self.segment_loads(x, loads, v), v), v)

    def segments(self, x, v):
        """Vectors along the segments of a shape, their middle, and their axes"""
        p, added = self.unpack(x)
        return p[:, 1:] - p[:, :-1], _middle(p), _frames(p, _middle(v["theta"] + v["pitch_load"] + added))

    def segment_loads(self, x, loads, v):
        """Forces, and moments about the middle, on the segments (blades, segments, 6)"""
        n, m = self.n, len(x)
        p, _ = self.unpack(x)
        Np, Tp, Mp = loads[:, :n], loads[:, n : 2 * n], loads[:, 2 * n :]
        d, at, R = self.segments(x, v)
        d0 = np.diff(self.reference(v), axis=1)
        h, ds = np.sqrt(np.sum(d0 * d0, axis=-1)), np.sqrt(np.sum(d * d, axis=-1))

        # air
        F = _middle(self.aerodynamic_forces(p, Np, Tp)) * ds[..., None]
        arm = _middle(0.25 * v["chord"] - v["offset"])  # from the axis to the aerodynamic center, toward the trailing edge
        M = _middle(Mp)[..., None] * d + _cross(arm[..., None] * R[..., :, 1], F)

        # weight, and centrifugal forces
        inertia = _middle(v["I"].reshape(-1, n, 6, 6))
        mass = inertia[..., 0, 0]
        center = np.stack((-inertia[..., 2, 4], inertia[..., 2, 3], 0.0 * mass), axis=-1) / mass[..., None]
        center = _matvec(R, center)
        cone, tilt = DEG * v["precone"], DEG * v["tilt"]
        shaft = np.concatenate((np.cos(cone), 0.0 * cone, -np.sin(cone)), axis=1)[:, None]
        weight = 0.0
        for azimuth in (0.0, np.pi) if self.revolution else (DEG * v["azimuth_load"],):
            down = DirectionVector(0.0, 0.0, -gravity).yawToHub(tilt / DEG).hubToAzimuth(azimuth / DEG).azimuthToBlade(cone / DEG)
            weight = weight + np.concatenate([np.broadcast_to(c, (m, 1)) for c in (down.x, down.y, down.z)], axis=1)[:, None]
        weight = 0.5 * weight if self.revolution else weight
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
        return np.concatenate((F, M), axis=-1)

    def strains(self, x, loads, v):
        """Strains and curvatures of the segments (blades, segments, 6) from the loads on the segments beyond"""
        _, at, R = self.segments(x, v)
        F, M = loads[..., :3], loads[..., 3:]
        beyond = lambda u: np.cumsum(u[:, ::-1], axis=1)[:, ::-1] - 0.5 * u
        force = beyond(F)
        moment = beyond(_cross(at, F) + M) - _cross(at, force)
        inward = np.swapaxes(R, -1, -2)
        internal = np.concatenate((_matvec(inward, force), _matvec(inward, moment)), axis=-1)
        return np.linalg.solve(_middle(v["K"].reshape(-1, self.n, 6, 6)), internal[..., None])[..., 0]

    def bent(self, strain, v):
        """Shape from the strains, from root to tip"""
        n, m = self.n, len(strain)
        p0, twist = self.reference(v), v["theta"] + v["pitch_load"]
        d0, R0 = np.diff(p0, axis=1), _frames(p0, _middle(twist))
        h = np.sqrt(np.sum(d0 * d0, axis=-1))
        bend = _matvec(R0, strain[..., 3:]) * h[..., None]
        whole, half = _turns(bend), _turns(0.5 * bend)
        length = d0 * (1.0 + strain[..., 2:3])
        turn = np.broadcast_to(np.eye(3), (m, 3, 3))
        points, axes = [np.broadcast_to(p0[:, 0], (m, 3))], []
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

    def slopes(self, x, loads, v, function=None):
        """Derivatives of the step for one blade, with respect to "shape", "loads" and the parameters, by name.

        With another function of the shape, the loads and the parameters: its derivatives.  Complex steps for many blades at the
        same time give them.  The matrices K and I have most of the parameters, but a segment only depends on its own ones.
        """
        n, columns = self.n, dict(shape=x, loads=loads, **v)
        out = {}
        for name, value in columns.items():
            if name in ("K", "I") or (name == "azimuth_load" and self.revolution):
                continue
            size = value.shape[1]
            blades = {k: np.broadcast_to(u, (size, u.shape[1])) for k, u in columns.items()}
            blades[name] = blades[name] + 1j * STEP * np.eye(size)
            out[name] = (function or self.step)(blades.pop("shape"), blades.pop("loads"), blades).imag.T / STEP
        if function is not None:
            return out
        segments = self.segment_loads(x, loads, v)
        strain = self.strains(x, segments, v)
        steps = 1j * STEP * np.eye(6 * (n - 1)).reshape(-1, n - 1, 6)
        by_strain = self.bent(strain + steps, v).imag.T.reshape(-1, n - 1, 6) / STEP
        by_load = self.bent(self.strains(np.repeat(x, len(steps), axis=0), segments + steps, v), v).imag.T.reshape(-1, n - 1, 6) / STEP
        # a change dK of the stiffness K changes the strain e by -K^-1 dK e
        inverse = np.linalg.inv(_middle(v["K"].reshape(1, n, 6, 6))[0])
        by_K = -np.einsum("osa,sab,sc->osbc", by_strain, inverse, strain[0])
        moved = np.broadcast_to(v["I"], (36, 36 * n)) + 1j * STEP * np.tile(np.eye(36), n)
        many = lambda u: np.broadcast_to(u, (36, u.shape[1]))
        change = self.segment_loads(many(x), many(loads), {**{k: many(u) for k, u in v.items()}, "I": moved}).imag / STEP
        by_I = np.einsum("osa,csa->osc", by_load, change)
        for name, segment in (("K", by_K), ("I", by_I)):
            segment = 0.5 * segment.reshape(4 * n, n - 1, 36)  # of the mean of both ends
            total = np.zeros((4 * n, n, 36))
            total[:, 1:] += segment
            total[:, :-1] += segment
            out[name] = total.reshape(4 * n, -1)
        return out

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
        flat = lambda y: np.concatenate((np.real(y), np.imag(y) / self.unit)) if self.unit else np.array(np.real(y))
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


MOVED = dict(precurve=0, presweep=1, r=2)  # inputs of CCBlade that the shape replaces, and their place in the positions
TIPS = dict(precurve="precurveTip", presweep="presweepTip", r="Rtip")


def bent_inputs(inputs, x):
    """Inputs of CCBlade for a shape x"""
    n = len(inputs["r"])
    p, added = x[: 3 * n].reshape(n, 3), x[3 * n :]
    bent = {k: inputs[k] for k in inputs}
    for k, j in MOVED.items():
        bent[k] = p[:, j]
        # the rotor ends a little beyond the last station
        bent[TIPS[k]] = inputs[TIPS[k]] + (p[-1, j] - inputs[k][-1])
    bent["theta"] = inputs["theta"] + added
    return bent


def split_shape(y, out, n):
    """Derivatives of a result `out` of CCBlade in the shape of the blade, and in the inputs with a constant shape.

    y are the `Inputs` with the bent blade.  The positions of the stations come from the shape and not from the inputs.  The tip
    moves with the last station, but not if that moves in the undeformed blade.
    """
    J = out.d.tolil()
    by_shape = np.zeros((len(out), 4 * n))
    for k, j in MOVED.items():
        by_shape[:, j : 3 * n : 3] = y.block(out, k).toarray()
        tip = y.block(out, TIPS[k]).toarray()[:, 0]
        by_shape[:, 3 * n - 3 + j] += tip
        J[:, y.columns[k]] = 0.0
        J[:, y.columns[k].stop - 1] = -tip[:, None]
    by_shape[:, 3 * n :] = y.block(out, "theta").toarray()
    return by_shape, J.tocsr()


def parameters(inputs, **more):
    """Inputs of the beam model, as one blade.  more: values by the names of BladeShape.PARAMETERS"""
    names = {k: "section_offset_y" if k == "offset" else k for k in BladeShape.PARAMETERS}
    return {k: np.reshape(more[k] if k in more else inputs[name], (1, -1)) for k, name in names.items()}


def balance(shape, x, air, v, size, max_iterations=100, tolerance=1e-10):
    """Shapes of blades in balance with their loads, and the number of rounds.

    Parameters
    ----------
    shape : BladeShape
    x : array (blades, 4 n)
        start
    air : function
        air(x, i) gives the loads (blades, 3 n) on the blades i with the shapes x
    v : dict
        parameters of the beam model, for all blades or for each
    size : float
        length of the blade, for the tolerance
    """
    kind = np.result_type(x, *v.values())
    x, steps, active = np.array(x, dtype=kind), [Acceleration() for _ in x], np.arange(len(x))
    for rounds in range(1, max_iterations + 1):
        loads = air(x[active], active)
        change = shape.step(x[active], loads, {k: u if len(u) == 1 else u[active] for k, u in v.items()}) - x[active]
        if np.iscomplexobj(change) and not np.iscomplexobj(x):
            x = x.astype(complex)
        for j, i in enumerate(active):
            x[i] = steps[i](x[i], change[j])
        largest = np.max(np.abs(np.real(change)), axis=1)  # m and deg
        done = largest < tolerance * size
        done &= np.max(np.abs(np.imag(change)), axis=1) <= 1e-9 * np.max(np.abs(np.imag(x[active])), axis=1)
        active, largest = active[~done], largest[~done]
        if len(active) == 0:
            break
    else:
        message = "The deflected shape of the blade does not converge: the last step still moves it by {:.2g} m or deg"
        logger.warning(message.format(np.max(largest)))
    return x, rounds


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

    def operating_point(self, inputs):
        return [inputs[k + "_load"][0] for k in ("V", "Omega", "pitch", "azimuth")]

    def air(self, inputs, discrete_inputs, x, airfoils):
        """Np, Tp and Mp in one row, for a shape x"""
        rotor = make_rotor(bent_inputs(inputs, x), discrete_inputs, airfoils=airfoils)
        res = rotor.rotor.loads(*self.operating_point(inputs))
        return np.concatenate([np.ravel(res[k]) for k in ("Np", "Tp", "Mp")])

    def balance(self, inputs, discrete_inputs):
        """Shape of the blade in balance, and the loads"""
        v = parameters(inputs)
        airfoils = make_rotor(inputs, discrete_inputs).af
        size = np.max(np.abs(np.real(inputs["r"])))
        air = lambda x, i: np.stack([self.air(inputs, discrete_inputs, one, airfoils) for one in x])
        x, self.iterations = balance(self.shape, self.shape.start(v), air, v, size)
        x = x[0]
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
        y = Inputs(bent_inputs(inputs, x))
        res = RotorDerivatives(make_rotor(y.values, discrete_inputs), y).loads(
            *(y[k + "_load"] for k in ("V", "Omega", "pitch", "azimuth")), ["Np", "Tp", "Mp"]
        )
        air = concatenate([res[k] for k in ("Np", "Tp", "Mp")])
        L_x, L = split_shape(y, air, n)
        G = shape.slopes(x[None, :], air.v[None, :], v)
        R = shape.slopes(x[None, :], air.v[None, :], v, shape.results)

        # results with respect to loads and parameters, with the change of the shape: adjoint method
        change = np.eye(4 * n) - G["shape"] - G["loads"] @ L_x
        adjoint = np.linalg.solve(change.T, (R["shape"] + R["loads"] @ L_x).T).T
        J = sparse.csr_matrix(R["loads"] + adjoint @ G["loads"]) @ L
        for k in v:
            J = J + y.matrix(R.get(k, 0.0) + adjoint @ G[k], "section_offset_y" if k == "offset" else k)
        J.sort_indices()
        value = shape.results(x[None, :], air.v[None, :], v)[0]
        out = {k: Dual(value[i * n : (i + 1) * n], J[i * n : (i + 1) * n]) for i, k in enumerate(RESULTS)}
        out["loads_r"] = Dual(inputs["r"], y.matrix(np.eye(n), "r"))
        return out
