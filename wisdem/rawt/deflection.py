"""Mean shape of the bent and twisted blades of a turning rotor, in balance with the loads of the air on that shape.

CCBlade and a beam model take turns until the shape does not change.  The beam is a cantilever, whose forces and moments at each section follow from the loads
beyond it on the bent blade.  Curvature and twist follow from the stiffness matrices of the sections, and the shape from adding up their finite rotations.
Loads are averages over one revolution, of the air, the masses (also the moment that turns a blade toward the plane of the rotor) and the weight along the shaft.

Axes: x downwind, y to the trailing edge and z to the tip of a blade without pitch and twist.  Twist and pitch angles turn the leading edge upwind.
"""

from dataclasses import dataclass

import numpy as np

from .aero import DEG, RPM, cross_matrix


@dataclass
class Shape:
    """Result of `BentBlade.solve`."""

    points: np.ndarray  # (n + 1, 3), of the axis of the blade
    tip: np.ndarray  # (3,), displacement of the tip (m)
    twist: np.ndarray  # deg, added to the twist at the sections of the blade: positive turns the leading edge upwind and lowers the angle of attack
    thrust: float
    torque: float
    power: float
    root_moment: np.ndarray  # (3,), mean, of one blade
    rotor: object  # `ccblade.Rotor` with this shape
    iterations: int


def _turns(v):
    """Rotation matrices of rotation vectors (n, 3)."""
    a = np.linalg.norm(v, axis=1)[:, None, None]
    S = np.array([cross_matrix(x) for x in v])
    return np.eye(3) + np.sinc(a / np.pi) * S + 0.5 * np.sinc(a / 2 / np.pi) ** 2 * S @ S


class BentBlade:
    """Blade of a rotor for `solve`.

    Parameters
    ----------
    rotor : aero.RotorModel
        with the matrices of the sections in `turbine.rotor.blade.structure`
    torsion : bool
        False: the blade bends but does not twist, as in ElastoDyn
    n : int
        number of segments of the beam
    """

    def __init__(self, rotor, torsion=True, n=60):
        b, r = rotor.rotor.blade, rotor.rotor
        s = b.structure
        if s is None or s.section_stiffness is None:
            raise ValueError("the deflected shape needs the stiffness and inertia matrices of the sections of the blades: elastic_properties in windIO")
        self.rotor, self.blade, self.torsion = rotor, b, torsion
        self.length = L = b.Rtip - b.Rhub
        self.edges = np.linspace(0, 1, n + 1)
        self.middle = m = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.stations = (b.r - b.Rhub) / L
        at = lambda y: np.apply_along_axis(lambda v: np.interp(m, s.grid, v), 0, y)
        self.compliance, self.inertia = np.linalg.inv(at(s.section_stiffness)), at(s.section_inertia)
        if not torsion:
            self.compliance[:, 5, :] = self.compliance[:, :, 5] = 0.0
        z = b.Rhub + self.edges * L
        r_ = np.concatenate(([b.Rhub], b.r, [b.Rtip]))
        curve, sweep = (np.interp(z, r_, np.concatenate(([0.0], y, [end]))) for y, end in ((b.precurve, b.precurve_tip), (b.presweep, b.presweep_tip)))
        self.points = np.stack((curve, sweep, z), axis=1)
        self.twist = np.interp(m, s.grid, s.twist)
        self.arm = at(s.aerodynamic_center) if s.aerodynamic_center is not None else np.zeros(n)
        c, q = np.cos(r.precone * DEG), np.sin(r.precone * DEG)
        self.axis = np.array([c, 0.0, -q])  # of the shaft

    @staticmethod
    def _frames(points, twist):
        """Axes of the segments as columns: (n, 3, 3)."""
        z = np.diff(points, axis=0)
        z = z / np.linalg.norm(z, axis=1)[:, None]
        y = np.cross(z, [1.0, 0, 0])
        y /= np.linalg.norm(y, axis=1)[:, None]
        x, c, s = np.cross(y, z), np.cos(twist * DEG)[:, None], np.sin(twist * DEG)[:, None]
        return np.stack((c * x - s * y, s * x + c * y, z), axis=2)

    def _model(self, p, added):
        at = lambda k: np.interp(self.stations, self.edges, p[:, k])
        return self.rotor.bent(at(2), self.blade.twist + added, p[-1, 2], precurve=at(0), precurve_tip=p[-1, 0], presweep=at(1), presweep_tip=p[-1, 1])

    def _loads(self, model, p, R, U, Omega, pitch):
        """Mean forces and moments (n, 3) on the segments."""
        az = np.arange(12) * 30.0
        out = model.loads(np.full(12, U), Omega, pitch, az)
        d = np.diff(p, axis=0)
        ds = np.linalg.norm(d, axis=1)
        N, T, Q = (np.interp(self.middle, np.r_[0, self.stations, 1], np.r_[y[0], y, 0.0]) * ds for y in (np.asarray(out[k]).mean(axis=0) for k in ("Np", "Tp", "Mp")))
        a = np.arctan2(-d[:, 0], d[:, 2])
        F = np.stack((N * np.cos(a), -T, N * np.sin(a)), axis=1)
        M = Q[:, None] * d / ds[:, None] + np.cross(self.arm[:, None] * R[:, :, 1], F)
        # masses: centrifugal force, and weight along the shaft.  The rest of the weight turns with the blade
        e, L, I, speed = self.axis, self.length / len(d), self.inertia, Omega * RPM
        mass, middle = I[:, 0, 0] * L, 0.5 * (p[1:] + p[:-1])
        center = np.einsum("nij,nj->ni", R, np.stack((-I[:, 2, 4], I[:, 2, 3], 0 * mass), axis=1) / I[:, 0, 0, None])
        across = np.eye(3) - np.outer(e, e)
        weight = self.rotor.site.gravity * np.sin(self.rotor.rotor.tilt * DEG) * e
        F = F + mass[:, None] * (speed**2 * (middle + center) @ across + weight)
        J = R @ I[:, 3:, 3:] @ np.swapaxes(R, 1, 2) * L
        J = (0.5 * np.trace(J, axis1=1, axis2=2)[:, None, None] * np.eye(3) - J) @ across * speed**2  # sum of x (x across the shaft)
        M = M + mass[:, None] * np.cross(center, speed**2 * middle @ across + weight)
        return F, M + np.stack((J[:, 1, 2] - J[:, 2, 1], J[:, 2, 0] - J[:, 0, 2], J[:, 0, 1] - J[:, 1, 0]), axis=1)

    def solve(self, U, Omega, pitch, tolerance=1e-6, max_iterations=100):
        """`Shape` at a wind speed (m/s), rotor speed (rpm) and pitch angle (deg)."""
        start, p, added, last = self.twist + pitch, self.points, np.zeros(len(self.stations)), np.inf
        R0 = R = self._frames(p, start)
        step = np.einsum("nji,nj->ni", R0, np.diff(p, axis=0))  # segments in their own axes
        h, share = np.linalg.norm(step, axis=1), 1.0
        for k in range(max_iterations):
            model = self._model(p, added)
            F, M = self._loads(model, p, R, U, Omega, pitch)
            middle = 0.5 * (p[1:] + p[:-1])
            beyond = lambda v: np.cumsum(v[::-1], axis=0)[::-1] - 0.5 * v
            force = beyond(F)
            moment = beyond(np.cross(middle, F) + M) - np.cross(middle, force)
            strain = np.einsum("nij,nj->ni", self.compliance, np.concatenate([np.einsum("nji,nj->ni", R, v) for v in (force, moment)], axis=1))
            bend = np.einsum("nij,nj->ni", R0, strain[:, 3:]) * h[:, None]
            whole, half, turn, new, R = _turns(bend), _turns(0.5 * bend), np.eye(3), [p[0]], np.empty_like(R)
            for i in range(len(h)):
                R[i] = turn @ half[i] @ R0[i]
                new.append(new[-1] + R[i] @ (step[i] + [0.0, 0.0, strain[i, 2] * h[i]]))
                turn = turn @ whole[i]
            new = np.array(new)
            change = np.abs(new - p).max()
            if change > 0.7 * last:
                share = max(0.5 * share, 0.2)
            p, last = p + share * (new - p), change
            Q = np.swapaxes(self._frames(p, start), 1, 2) @ R
            added = np.interp(self.stations, self.middle, -np.arctan2(Q[:, 1, 0], Q[:, 0, 0]) / DEG)
            if change < tolerance:
                break
        else:
            raise RuntimeError("the shape of the blade at {} m/s does not converge: it changes by {:.2g} m".format(U, change))
        total = model.evaluate(U, Omega, pitch)
        moment = (M + np.cross(0.5 * (p[1:] + p[:-1]) - p[0], F)).sum(axis=0)
        return Shape(p, p[-1] - self.points[-1], added, float(total["T"]), float(total["Q"]), float(total["P"]), moment, model, k + 1)
