"""Loads of the rotor and how they change with motion, wind, speed and pitch, averaged over one revolution.

The rotor is rigid, and the momentum equations are in balance at every moment (no delay of the wake).  Axes are those of the turbine: x downwind,
z up.  Loads and motions refer to the center of the hub.
"""

import pickle
from dataclasses import dataclass, is_dataclass, replace

import numpy as np
from scipy.optimize import brentq

from . import wind

DEG, RPM = np.pi / 180, np.pi / 30


@dataclass
class Operation:
    """Steady state of the rotor."""

    U: float  # m/s
    Omega: float  # rpm
    pitch: float  # deg
    full_load: bool  # above rated power
    power: float = 0.0  # of the rotor (W)
    points: tuple = ()  # (weight, U, Omega, pitch) of the points of the wind's distribution for averages, see `RotorModel.with_gusts`

    @property
    def states(self):
        return self.points or ((1.0, self.U, self.Omega, self.pitch),)


@dataclass
class HubLoads:
    """Loads at the hub (force and moment, 6 values) of all blades, and their derivatives."""

    operation: Operation
    mean: np.ndarray  # (6,)
    velocity: np.ndarray  # (6, 6), per velocity (m/s, rad/s) of the hub: minus the damping
    speed: np.ndarray  # (6,), per rad/s of rotor speed
    pitch: np.ndarray  # (6,), per rad
    wind: np.ndarray  # (6, 3), per m/s of wind everywhere, in x, y, z
    gains: np.ndarray  # complex (3, 6, stations), one blade, see wind.disk_loads
    r: np.ndarray  # distance of the stations from the shaft
    harmonics: np.ndarray  # complex (n, 6), amplitudes of the loads at 1, 2 ... times the number of blades per revolution
    axis: np.ndarray  # of the shaft, downwind
    torque_share: float = 0.0  # above rated power: part of the time in which the torque is below its limit, see `control.Controller`

    @property
    def torque(self):
        return float(self.axis @ self.mean[3:])


def cross_matrix(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rotor_inputs(turbine):
    """All values of a turbine that change the loads of its rotor while the hub does not move, as bytes: the same ones give the same loads."""
    t, c = turbine.tower, turbine.control
    c = c and replace(c, float_kp=0.0, float_filter=None, float_damping=1.0, float_high_pass=None)  # for motions of the hub
    parts = [x for y in (turbine.rotor, turbine.rotor.blade, turbine.rotor.blade.structure, c, turbine.site) if y for x in vars(y).values() if not is_dataclass(x)]
    return pickle.dumps([(np.asarray(x).tobytes(), np.shape(x)) if np.ndim(x) else repr(x) for x in parts + [t.ends, t.s, t.outer]])


class RotorModel:
    """Rotor of a turbine in steady operation, and its linearization.

    Parameters
    ----------
    turbine : rawt.Turbine
    n_azimuth : int
        blade positions for the average over one revolution
    tower_shadow : bool
        slower wind in front of the tower (potential flow)
    skewed_wake : bool
        more induced velocity where the wake of a tilted rotor leans to, see `ccblade.Rotor`
    """

    def __init__(self, turbine, n_azimuth=36, tower_shadow=True, skewed_wake=True):
        from .solvers import Airfoil, Rotor

        r, b, s = turbine.rotor, turbine.rotor.blade, turbine.site
        self.rotor, self.site, self.turbine, self.n_azimuth, self.shadow = r, s, turbine, n_azimuth, tower_shadow
        airfoils = [Airfoil(b.alpha, cl, cd, cm, Re=b.Re, smoothing=(0.0, 0.0, 0.0)) for cl, cd, cm in zip(b.cl, b.cd, b.cm)]
        self.bent = lambda radius, twist, Rtip, **curve: Rotor(  # the same blades with another shape
            radius, b.chord, twist, airfoils, b.Rhub, Rtip, r.n_blades, **curve, precone=r.precone, tilt=r.tilt, hub_height=r.hub_height, shear=s.shear,
            rho=s.rho_air, mu=s.mu_air, sound=s.sound, n_sector=max(4, 2 * r.n_blades), skewed_wake=skewed_wake)
        self.model = self.bent(b.r, b.twist, b.Rtip, precurve=b.precurve, precurve_tip=b.precurve_tip, presweep=b.presweep, presweep_tip=b.presweep_tip)
        self._geometry()
        self._best = self._rated = None
        self._power = {}  # at the points of the table of operation

    # ---- geometry, as in CCBlade ----
    def _geometry(self):
        b, r = self.rotor.blade, self.rotor
        x, curve, sweep, _ = self.model._positions()
        sk, ck = np.sin(r.precone * DEG), np.cos(r.precone * DEG)
        ri = np.concatenate(([b.Rhub], x, [b.Rtip]))
        c, sw = np.concatenate(([0.0], curve, [b.precurve_tip])), np.concatenate(([0.0], sweep, [b.presweep_tip]))
        X, Z = c * ck - ri * sk, ri * ck + c * sk
        ds = np.sqrt(np.diff(X) ** 2 + np.diff(Z) ** 2 + np.diff(sw) ** 2)
        angle = np.where(ds > 0, np.arctan2(-np.diff(X), np.where(ds > 0, np.diff(Z), 1.0)), r.precone * DEG)
        self.weights = 0.5 * (ds[:-1] + ds[1:])
        self.cone = 0.5 * (angle[:-1] + angle[1:])
        self.X, self.Z, self.sweep = X[1:-1], Z[1:-1], sw[1:-1]
        t = r.tilt * DEG
        self.axis = np.array([np.cos(t), 0.0, -np.sin(t)])
        self._up, self._side = np.array([np.sin(t), 0.0, np.cos(t)]), np.array([0.0, -1.0, 0.0])

    def _vectors(self, azimuth):
        """Position, normal and tangential direction of the stations: (azimuth, station, 3)."""
        a = np.asarray(azimuth)[:, None]
        er, et = np.cos(a) * self._up + np.sin(a) * self._side, -np.sin(a) * self._up + np.cos(a) * self._side
        er, et = er[:, None, :], np.broadcast_to(et[:, None, :], (len(a), len(self.X), 3))
        p = self.X[:, None] * self.axis + self.Z[:, None] * er - self.sweep[:, None] * et
        return p, np.cos(self.cone)[:, None] * self.axis + np.sin(self.cone)[:, None] * er, et

    # ---- steady operation ----
    def best_tip_speed_ratio(self):
        if self.rotor.tip_speed_ratio is not None:
            return self.rotor.tip_speed_ratio
        if self._best is None:
            U, tsr = 8.0, np.linspace(5.0, 13.0, 81)
            P = self.model.evaluate(np.full(len(tsr), U), self.model.rotor_speed(U, tsr), self._fine)["P"]
            i = int(np.clip(np.argmax(P), 1, len(tsr) - 2))
            a, b, c = P[i - 1:i + 2]
            self._best = float(tsr[i] + 0.5 * (a - c) / (a - 2 * b + c) * (tsr[1] - tsr[0]))
        return self._best

    @property
    def _fine(self):
        return self.turbine.control.fine_pitch if self.turbine.control else 0.0

    def operation(self, U, status="operating"):
        """Rotor speed and pitch at a wind speed: from the table of the turbine, or for the best tip speed ratio and rated power."""
        r = self.rotor
        if status != "operating":
            return Operation(U, 0.0, 90.0, False)
        P = lambda Omega, pitch: float(self.model.evaluate(U, Omega, pitch)["P"])
        rated = None if r.rated_power is None else r.rated_power / r.efficiency
        if r.U is not None:
            Omega, pitch = np.interp(U, r.U, r.Omega), self._pitch(U, P)
            full = pitch > self._fine + 0.5 and Omega > 0.99 * np.max(r.Omega)
            return Operation(U, float(Omega), float(pitch), bool(full), P(Omega, pitch))
        if r.rated_speed is None or rated is None:
            raise ValueError("the rotor needs a table of operation (U, Omega, pitch), or rated_speed and rated_power")
        Omega = min(self.model.rotor_speed(U, self.best_tip_speed_ratio()), r.rated_speed)
        pitch, power = self._fine, P(Omega, self._fine)
        full = power > rated
        if full:
            grid = np.linspace(pitch, pitch + 40.0, 81)
            y = self.model.evaluate(np.full(81, U), np.full(81, Omega), grid)["P"] - rated
            i = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
            if len(i) == 0:
                raise ValueError("no pitch angle gives rated power at {:.1f} m/s".format(U))
            pitch, power = brentq(lambda x: P(Omega, x) - rated, grid[i[-1]], grid[i[-1] + 1], xtol=1e-10), rated
        return Operation(U, float(Omega), float(pitch), bool(full), power)

    def floating_gain(self, height):
        """Gain `Control.float_kp` (s) for the pitch angle from the rotation of the nacelle of a floating turbine, by the tuning rule of ROSCO: 5% above rated wind speed the
        torque stays constant when the hub at this height (m) moves with the rotation of the platform."""
        h = self.hub_loads(self.operation(1.05 * self.rated_wind()))
        return float(h.axis @ h.wind[3:, 0] / (h.axis @ h.pitch[3:]) * height)

    def rated_wind(self):
        """Wind speed (m/s) at which the pitch control starts, or infinity if that is not below 30 m/s."""
        if self._rated is None:
            full = lambda U: self.operation(U).full_load
            low, high = 3.0, 30.0
            if not full(high):
                low = high = np.inf
            while high - low > 1e-10:  # smooth enough for small differences
                U = 0.5 * (low + high)
                low, high = (low, U) if full(U) else (U, high)
            self._rated = high
        return self._rated

    def lowest_pitch(self, op):
        """Lower limit (rad) of the pitch angle at an operating point above rated wind speed.  The controller limits the thrust to that at rated wind speed, or it is the fine pitch."""
        thrust = lambda op, pitch: float(self.model.evaluate(op.U, op.Omega, pitch)["T"])
        start = self.operation(self.rated_wind() - 1e-9)
        highest = thrust(start, start.pitch)
        if thrust(op, self._fine) <= highest or thrust(op, op.pitch) >= highest:
            return np.radians(self._fine if thrust(op, self._fine) <= highest else op.pitch)
        return np.radians(brentq(lambda x: thrust(op, x) - highest, self._fine, op.pitch, xtol=1e-10))

    def _pitch(self, U, P):
        """Pitch at a wind speed from the table of the turbine.

        Above rated speed of the rotor it gives the power between that of the two points around it.  The pitch itself is no straight line between the points:
        close above rated power it rises steeply, so that the power would be too high there.
        """
        r = self.rotor
        pitch = float(np.interp(U, r.U, r.pitch))
        if not r.U[0] < U < r.U[-1]:
            return pitch
        i = int(np.searchsorted(r.U, U)) - 1
        low, high = sorted((float(r.pitch[i]), float(r.pitch[i + 1])))
        if high - low < 1e-6 or min(r.Omega[i], r.Omega[i + 1]) < (1 - 1e-6) * np.max(r.Omega):
            return pitch
        for k in (i, i + 1):
            if k not in self._power:
                self._power[k] = float(self.model.evaluate(r.U[k], r.Omega[k], r.pitch[k])["P"])
        target = np.interp(U, r.U[i:i + 2], [self._power[i], self._power[i + 1]])
        error = lambda x: P(r.Omega[i], x) - target
        return brentq(error, low, high, xtol=1e-10) if error(low) > 0 > error(high) else pitch

    # ---- linearization ----
    def with_gusts(self, op, sigma, follow, n=7):
        """The operating point with `points`, so that loads and their changes are averages over the distribution of the wind at the blades.

        Loads do not follow the wind linearly: blades stall in gusts, and pitch above rated power.  For a normally distributed wind, the linear
        model with the smallest mean square error has the average of the slope, not the slope at the mean wind (statistical linearization, as for the drag of
        water).  Speed and pitch at a point are those of steady operation at the wind U + follow (V - U), where V is the wind at the point.
        Where a section passes into stall, its load can jump from one solution of the momentum balance to another.  The average slope leaves these jumps out,
        which makes the change of the thrust up to 8% larger near stall: in time, dynamic stall smooths them.

        sigma : standard deviation of the wind (m/s)
        follow : 0: speed and pitch do not change with the wind, 1: they are always those of steady operation
        """
        if not (op.Omega > 0 and sigma > 0):
            return op
        x, g = np.polynomial.hermite_e.hermegauss(n)
        points = []
        for y, p in zip(x, g / g.sum()):
            V = max(op.U + sigma * y, 0.2 * op.U)
            state = self.operation(op.U + follow * (V - op.U))
            points.append((float(p), float(V), state.Omega, state.pitch))
        return replace(op, points=tuple(points))

    def _average(self, op, azimuth):
        """Loads of the sections and their changes, (azimuth, station), as averages over the states of the operating point."""
        total = {}
        for g, U, Omega, pitch in op.states:
            s = self.model.sensitivities(np.full(len(azimuth), U), Omega, pitch, azimuth)
            for k in s:
                if k[0] == "d" or k in ("Np", "Tp"):
                    total[k] = total.get(k, 0.0) + g * s[k]
        return total

    def _shadow(self, p, U):
        """Change of the wind (m/s) in x at points p from the hub, in front of the tower."""
        tower, a = self.turbine.tower, self.rotor
        if tower is None or not self.shadow:
            return np.zeros(p.shape[:-1])
        side = -1.0 if a.upwind else 1.0
        x, y, z = side * a.overhang + p[..., 0], p[..., 1], a.hub_height + p[..., 2]
        z0, z1 = tower.ends[:, 2]
        R = 0.5 * np.interp((z - z0) / (z1 - z0), tower.s, tower.outer)
        d2 = np.maximum(x**2 + y**2, R**2)
        return np.where(z < z1, U * R**2 * (y**2 - x**2) / d2**2, 0.0)

    def hub_loads(self, op, n_harmonics=2):
        """`HubLoads` at an operating point."""
        B, n = self.rotor.n_blades, self.n_azimuth
        az = 2 * np.pi * np.arange(n) / n
        s = self._average(op, az / DEG)
        p, normal, tangent = self._vectors(az)
        W = self.weights[:, None]
        load = lambda N, T: np.concatenate((F := W * (N[..., None] * normal + T[..., None] * tangent), np.cross(p, F)), axis=-1)
        each = load(s["Np"], s["Tp"])
        # derivatives with respect to the velocity of the air at the station, (azimuth, station, 6, 3)
        by_vx, by_vy = load(s["dNp_dVx"], s["dTp_dVx"]), load(s["dNp_dVy"], s["dTp_dVy"])
        D = by_vx[..., None] * normal[..., None, :] - by_vy[..., None] * tangent[..., None, :]
        by_pitch = load(s["dNp_dpitch"], s["dTp_dpitch"]) / DEG
        turn = np.cross(self.axis, p)  # velocity of the station for 1 rad/s
        # air velocity from rotation w of the hub: -(w x p) = p x w
        cross = np.zeros(p.shape + (3,))
        cross[..., 0, 1], cross[..., 0, 2], cross[..., 1, 2] = -p[..., 2], p[..., 1], -p[..., 0]
        cross = cross - np.swapaxes(cross, -1, -2)
        C = np.concatenate((-D, D @ cross), axis=-1)
        # the wind field: longitudinal component, and its harmonics around the circle
        G = D[..., 0]  # (azimuth, station, 6)
        gains = np.array([np.einsum("a,akl->lk", np.exp(-1j * j * az) / n, G) for j in (-1, 0, 1)])
        total = each + G * self._shadow(p, op.U)[..., None]
        blade = total.sum(axis=1)
        order = B * np.arange(1, n_harmonics + 1)
        harmonics = 2 * B / n * np.exp(-1j * np.outer(order, az)) @ blade
        average = lambda x: B / n * x.sum(axis=(0, 1))
        return HubLoads(op, average(total), average(C), -average(np.einsum("aklc,akc->akl", D, turn)), average(by_pitch), average(D), gains,
                        np.hypot(self.Z, self.sweep), harmonics, self.axis)

    def wind_spectrum(self, f, hub, sigma, multiples=3, changes=None):
        """Spectrum of the loads at the hub (n_f, 6, 6) from turbulence; `changes` of the speed: see `wind.disk_loads`."""
        return wind.disk_loads(f, hub.gains, hub.r, self.rotor.n_blades, hub.operation.Omega / 60, hub.operation.U, sigma, self.rotor.hub_height, multiples, changes=changes)
