"""Analysis of a turbine that stands on the ground: on land or on a monopile."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from . import statistics, wind
from .aero import RotorModel, rotor_inputs
from .blades import Bending, BladeModel
from .control import low_pass, setpoint_shift
from .response import MixedDynamics, Response, RotorDynamics, frequency_grid, trapezoid
from .tape import Var
from .tower import TowerModel


class Fixed:
    """Response of a turbine on land or on a monopile in its load cases.

    Parameters
    ----------
    turbine : rawt.Turbine
        with load cases, the mass of nacelle and rotor, and the inertia of the rotor
    damping : float, or list of (Hz, ratio)
        of the structure and soil, as a fraction of critical damping.  A list gives the ratio for the frequency of the motion, with linear
        interpolation, for example [(0.3, 0.01), (0.6, 0.03)]: 1% up to 0.3 Hz, and 3% from 0.6 Hz
    slope : float
        of the S-N curve, for damage equivalent loads
    duration : float
        time (s) for the largest values
    n_elements : int
        of the tower, see `tower.TowerModel`
    frequencies : array_like (Hz), optional
        by default those of the turbine, or `response.frequency_grid()`
    n_azimuth, tower_shadow, skewed_wake, multiples
        see `aero.RotorModel`; and the number of multiples of the blade passing frequency for turbulence.
        Three are enough for towers.  Loads of the drivetrain and accelerations of the nacelle need about 8, with flexible blades
    speed_changes : bool
        the turbulence changes the speed of the rotor, which spreads the loads at multiples of the speed over a range of frequencies: see
        `wind.SpeedChanges`.  The changes are those with a tower that does not move
    average_wind : bool
        loads of the rotor and their changes are averages over the distribution of the wind, see `aero.RotorModel.with_gusts`, not those at the mean wind
    workers : int
        number of load cases that are solved at the same time, in threads.  The results do not depend on it.  Each one needs up to 2 GB.  More than 4 gain little
    like : Fixed, optional
        an analysis for a similar turbine.  Its steady states and loads of the rotor are used again, if all values they depend on are the same.  This changes no
        results, and takes less time if only walls, masses, platform or moorings are different
    blade_shapes : int
        number of shapes in which each blade can bend, see `blades.BladeModel`.  0: the blades are rigid

    Close to rated wind the turbine changes between torque control and pitch control.  One linear model for both of them would let the pitch angle go far below
    its limit, with loads that are up to 1.6 times too large.  Such a load case is therefore a mix of two states, see `_split_case`.  `mixture` has the number
    of the load case and the share of the time for each state, in the order of `operations`, `sigma`, `hub_loads` and `responses`.
    """

    supports = ("onshore", "monopile")
    n_frequencies = 4
    no_derivatives = ()
    copies = 1  # of each load case in the tower model, for other mean loads
    splits = True  # load cases close to rated wind into two states, each with its own mean position.  Otherwise the turbine changes between them on the way

    def __init__(self, turbine, damping=0.01, slope=4.0, duration=600.0, n_elements=20, frequencies=None, n_azimuth=36, tower_shadow=True, multiples=3,
                 periodic=True, speed_changes=True, blade_shapes=0, average_wind=True, skewed_wake=True, workers=1, like=None):
        if turbine.support not in self.supports:
            raise ValueError("this analysis is for turbines with the support {}, not {}".format(" or ".join(self.supports), turbine.support))
        if not turbine.cases:
            raise ValueError("the turbine has no load cases")
        for c in turbine.cases:
            if c.yaw or c.wind_heading:
                raise ValueError("wind from the side is not implemented yet: yaw and wind_heading must be 0")
            if c.current:
                raise ValueError("currents are not implemented yet: current must be 0")
        self.workers = workers
        self.turbine, self.damping, self.slope, self.duration = turbine, damping, slope, duration
        self.f = np.asarray(turbine.frequencies if frequencies is None and turbine.frequencies is not None else frequency_grid() if frequencies is None else frequencies, float)
        self.multiples, self.periodic, self.speed_changes = multiples, periodic, speed_changes
        self._rotor_key = (rotor_inputs(turbine), self.f.tobytes(), [(c.wind_speed, c.turbulence, c.status) for c in turbine.cases],
                           n_azimuth, tower_shadow, skewed_wake, multiples, periodic, speed_changes, blade_shapes, average_wind, self.splits)
        if like is not None and like._rotor_key == self._rotor_key:
            for k in self._ROTOR:
                x = getattr(like, k)
                setattr(self, k, x.copy() if isinstance(x, (list, dict)) else x)
        else:
            self._rotor_states(n_azimuth, tower_shadow, skewed_wake, blade_shapes, average_wind)
        self.tower = TowerModel(turbine, [h.mean for h in self.hub_loads] * self.copies, [op.U for op in self.operations] * self.copies, n_elements)
        self._result = None
        self._attach()

    _ROTOR = ("rotor", "mixture", "operations", "sigma", "hub_loads", "remaining", "swings", "blades", "_bending", "_together", "_spectra")

    def _rotor_states(self, n_azimuth, tower_shadow, skewed_wake, blade_shapes, average_wind):
        """The states of the rotor in the load cases, and its loads there."""
        turbine = self.turbine
        self.rotor = RotorModel(turbine, n_azimuth, tower_shadow, skewed_wake)
        self.mixture, self.operations, self.sigma, self.hub_loads, self.remaining, self.swings = [], [], [], [], [], {}
        together = {}
        for q, c in enumerate(turbine.cases):
            sigma = wind.deviation(c.wind_speed, c.turbulence)
            h = self.rotor.hub_loads(self.rotor.operation(c.wind_speed, c.status))
            states, swing = self._split_case(h, sigma)
            if swing is not None and not self.splits:
                together[len(self.operations)] = states, swing
                states, swing = [(1.0, h, None)], None
            self.swings[q] = None if swing is None else np.array([(trapezoid(self.f) * swing) @ self.f**n for n in statistics.ORDERS])
            for share, h, remaining in states:
                self.mixture.append((q, share))
                self.operations.append(h.operation)
                self.sigma.append(sigma)
                self.hub_loads.append(h)
                self.remaining.append(remaining)
        self.blades, self._bending = BladeModel(self.rotor, n_shapes=blade_shapes) if blade_shapes else None, [None] * len(self.operations)

        def complete(h, s, factor):
            h = replace(h, torque_share=self._torque_share(h, s, factor))
            if average_wind and h.operation.Omega > 0 and s > 0:
                h = replace(self.rotor.hub_loads(self.rotor.with_gusts(h.operation, s, self._follow(h, s)[0])), torque_share=h.torque_share)
            return self._with_blades(h)

        for q, s in enumerate(self.sigma):
            self.hub_loads[q], self._bending[q] = complete(self.hub_loads[q], s, self.remaining[q])
            self.operations[q] = self.hub_loads[q].operation
        self._together = {}  # by number of the state: [(share, HubLoads, Bending, factor)], and the spectrum of the changes between them
        for q, (states, swing) in together.items():
            states = [(share, *complete(h, self.sigma[q], factor), factor) for share, h, factor in states]
            self._together[q] = states, swing
            self.hub_loads[q] = replace(self.hub_loads[q], mean=sum(share * h.mean for share, h, _, _ in states))
        self._spectra = {}

    def _torque_share(self, h, sigma, factor):
        """Part of the time in which the torque is below its limit in a state above rated power.

        The torque control takes over when the speed is below what it aims for, see `control.Controller`.  The distance between both is normally distributed.  Its
        mean follows from the pitch angle above its limit, and its deviation from the turbulence, for a hub that does not move.  The torque control makes the
        deviation smaller, so the share is the solution of an equation.
        """
        op, control = h.operation, self.turbine.control
        if not (op.Omega > 0 and op.full_load and sigma > 0 and self.turbine.rotor.inertia and control and control.torque_kp):
            return 0.0
        w = 2 * np.pi * self.f
        shift = setpoint_shift(control, op.Omega * np.pi / 30)
        mean = shift * max(np.radians(op.pitch) - self.rotor.lowest_pitch(op), 0.0)
        S = self.rotor.wind_spectrum(self.f, h, sigma, 1) * (1 if factor is None else factor[:, None, None])

        def excess(share):
            d = RotorDynamics(self.turbine, replace(h, torque_share=share), np.eye(6), w)
            g = d.speed_load * (1 + shift * low_pass(1j * w, control.setpoint_filter) * d.pitch)[:, None]
            deviation = np.sqrt(trapezoid(self.f) @ np.einsum("wi,wij,wj->w", g, S, g.conj()).real)
            return norm.cdf(-mean / deviation) - share

        return float(brentq(excess, 0.0, 1.0, xtol=1e-12))

    def _with_blades(self, h):
        """Loads at the hub with those on the shapes of flexible blades, and their `Bending`."""
        op = h.operation
        if self.blades is None or not op.Omega > 0:
            return h, None
        linear = self.blades.linear(op, {k: Var(v) for k, v in self.blades.design.items()}, Var(np.radians(op.pitch)))
        k = self.blades.rows
        return replace(h, gains=3 / self.turbine.rotor.n_blades * linear.gains.value[:, :k], harmonics=linear.lines.value[:k, 1:].T), Bending(linear, k)

    def _split_case(self, h, sigma):
        """The states of a load case: [(share of the time, `HubLoads`, factor on the spectrum of the wind or None)], and the spectrum of the swings between them, for a variance of 1, or None.

        The mean wind at the rotor is normally distributed, and the pitch control is active while it is above rated.  Each state has the mean wind during its part of
        the time.  The wind varies less around that than around the mean of both: on one side of a limit z standard deviations away, only a part k of the
        variance remains.  What is lost are the slow changes, and the quick ones stay as they are: the factor on the spectrum is H^(1/k - 1), with the part H of the
        variance at lower frequencies, and leaves exactly k of the variance.  The swings between the states have the spectrum of what is lost.
        """
        op = h.operation
        if not (op.Omega > 0 and sigma > 0 and self.turbine.rotor.inertia and self.turbine.control):
            return [(1.0, h, None)], None
        _, spectrum = self._follow(h, sigma)
        weight = trapezoid(self.f)
        spread, rated = np.sqrt(weight @ spectrum), self.rotor.rated_wind()
        z = (op.U - rated) / spread
        above = float(norm.cdf(z))
        if not 0.01 < above < 0.99:
            return [(1.0, h, None)], None
        step = spectrum * weight
        below = (np.cumsum(step) - 0.5 * step) / step.sum()
        states, swings = [], 0.0
        for share, side in ((1 - above, -1), (above, 1)):
            shift = side * norm.pdf(z) / share  # of the mean wind, in standard deviations
            remains = 1 - z * shift - shift**2
            factor = below ** (1 / remains - 1)
            lost = step * (1 - factor)
            swings = swings + share * spectrum * (1 - factor) / lost.sum()
            states.append((share, self.rotor.hub_loads(self.rotor.operation(float(op.U + shift * spread))), factor))
        return states, swings

    def _follow(self, h, sigma):
        """How far speed and pitch follow the wind at the blades, between 0 and 1: their covariance with it, over that in steady operation.  And the spectrum
        of the mean wind at the rotor."""
        op = h.operation
        if not self.turbine.rotor.inertia:
            return 0.0, np.zeros(len(self.f))
        d, weight = RotorDynamics(self.turbine, h, np.eye(6), 2 * np.pi * self.f), trapezoid(self.f)
        by_wind = d.speed_load @ h.wind[:, 0]  # rad/s per m/s everywhere at the rotor
        S = np.einsum("wi,wij,wj->w", d.speed_load, self.rotor.wind_spectrum(self.f, h, sigma, 1), d.speed_load.conj()).real / np.abs(by_wind) ** 2  # of that wind
        near = [self.rotor.operation(op.U + e) for e in (-0.05, 0.05)]
        change = np.radians(near[1].pitch - near[0].pitch) if op.full_load else (near[1].Omega - near[0].Omega) * np.pi / 30
        follow = by_wind * d.pitch if op.full_load else by_wind
        return float(np.clip(weight @ (S * follow.real) / sigma**2 / (change / 0.1), 0, 1)) if change > 0 else 0.0, S

    def _attach(self):
        """For what comes on top of tower and pile in classes that build on this one."""

    @property
    def heights(self):
        """Heights (m) of the sections for bending moments."""
        return self.tower.z[:-1]

    def _case(self, q, copy=0):
        op, h = self.operations[q], self.hub_loads[q]
        turns = op.Omega / 60 * self.turbine.rotor.n_blades * np.arange(1, len(h.harmonics) + 1)
        states, swing = self._together.get(q, ([(1.0, h, self._bending[q], self.remaining[q])], None))
        if q not in self._spectra:  # they do not depend on the tower
            self._spectra[q] = self._all_wind_loads(states, swing, self.sigma[q], turns)
        S, lines = self._spectra[q]
        dynamics = lambda w: [(share, RotorDynamics(self.turbine, x, self.tower.hub, w, blades=bending)) for share, x, bending, _ in states]
        if swing is None:
            rotor = lambda w: dynamics(w)[0][1]
        else:
            a, b = states[0][1], states[1][1]
            change = [(b.operation.Omega - a.operation.Omega) * np.pi / 30, np.radians(b.operation.pitch - a.operation.pitch), b.torque - a.torque]
            rotor = lambda w: MixedDynamics(dynamics(w), self.tower.hub @ (b.mean - a.mean), change)
        number = q + copy * len(self.operations)
        return self._response(number, self.tower, number, rotor, self.f, S,
                        (lines, turns), self.sigma[q], self.damping, self.turbine.cases[self.mixture[q][0]].waves if self.turbine.site.depth else ())

    def _all_wind_loads(self, states, swing, sigma, turns):
        """Spectrum of the loads at the hub in the states, one after the other, and of the change between two states.  And the periodic loads."""
        out = []
        for _, h, bending, factor in states:
            lines = h.harmonics if self.periodic else np.zeros_like(h.harmonics)
            out.append(self._wind_loads(h, bending, factor, sigma, lines, turns) if sigma > 0 else (None, lines))
        if swing is None:
            return out[0]
        n = out[0][1].shape[1]
        S, lines = np.zeros((len(self.f), 2 * n + 1, 2 * n + 1), complex), np.zeros((len(turns), 2 * n + 1), complex)
        for k, (x, y) in enumerate(out):
            at = slice(k * n, (k + 1) * n)
            S[:, at, at], lines[:, at] = x, np.sqrt(states[k][0]) * y
        S[:, -1, -1] = states[0][0] * states[1][0] * swing
        return S, lines

    def _wind_loads(self, h, bending, factor, sigma, lines, turns):
        """Spectrum of the loads at the hub at the frequencies `f`, and what remains of the periodic loads."""
        if not (self.speed_changes and h.operation.Omega > 0 and self.turbine.rotor.inertia):
            return self._reduced(factor, self.rotor.wind_spectrum(self.f, h, sigma, self.multiples)), lines

        def speed(f):
            g = RotorDynamics(self.turbine, h, self.tower.hub, 2 * np.pi * f, blades=bending).speed_load
            return np.einsum("wi,wij,wj->w", g, self.rotor.wind_spectrum(f, h, sigma, 1), g.conj()).real

        made = []

        def changes(top):
            made.append(wind.SpeedChanges(speed, top, h.operation.Omega * np.pi / 30))
            return made[0]

        S = self._reduced(factor, self.rotor.wind_spectrum(self.f, h, sigma, self.multiples, changes))
        lines = lines.copy()
        power = 1 if h.operation.full_load else 2  # the mean wind changes with the speed below rated power
        for k, at in enumerate(turns):
            rest, density = made[0].line((k + 1) * self.turbine.rotor.n_blades, power)
            S += 0.5 * made[0].at(self.f - at, density)[:, None, None] * np.outer(lines[k], lines[k].conj())
            lines[k] *= np.sqrt(rest)
        return S, lines

    def _reduced(self, factor, S):
        """Spectra (f, ...) of the loads of the wind in a state, without the changes of the wind that lead to the other state."""
        return S if factor is None else S * factor.reshape((-1,) + (1,) * (S.ndim - 1))

    def _response(self, q, *arguments):
        return Response(*arguments)

    @property
    def design(self):
        """The design by name: outer `diameter` and wall `thickness` (m) at the positions of the tower, `pile_diameter` and `pile_thickness` at
        those of the pile, and `nacelle`: mass, cg (3), inertia (6)."""
        T = self.tower
        return {k: x.copy() for k, x in T.split(np.concatenate((T.outer, T.t, T.nacelle))).items()}

    def set(self, **values):
        """Change the design, with the names of `design`."""
        T, now = self.tower, self.design
        unknown = set(values) - set(now)
        if unknown:
            raise ValueError("unknown inputs: {}".format(", ".join(sorted(unknown))))
        now |= {k: v for k, v in values.items() if v is not None}
        outer, t = T.outer.copy(), T.t.copy()
        for p, at in T.parts.items():
            outer[at], t[at] = now[p + "diameter"], now[p + "thickness"]
        T.set(outer, t, now["nacelle"])
        self._result = None

    def _solve(self, q):
        """Response in a load case, and transfer functions, adjoint vectors and moments of its bending moments and motions."""
        r = self._case(q)
        h, y = r.bending()
        m, s, v = r.moments_of(h)
        hm, ym = r.motions()
        mm, sm, vm = r.moments_of(hm)
        r.bending_spectrum, r.motion_spectrum = s, sm
        return r, (h, y, v, m), (hm, ym, vm, mm)

    def run(self, keep=True):
        """Results by name.  Arrays have a row for each load case.

        keep : also keep the response in each load case, with up to 1 GB for each of them.  Without it, `responses` is empty, and `derivatives` solves each case
        once more.

        - moment_mean, moment_std, moment_del, moment_max (Nm): bending moments at `heights`, (case, height, 2), about y (fore-aft) and x
          (side-side).  moment_max is the expected largest size during `duration`.
        - moment_spectral ((Nm)^2 Hz^n): moments of the spectrum of these for the orders n = 0, 1, 2 and 4, (case, height, 2, order)
        - axial_mean (N): static axial force at `heights`, (case, height), positive for tension
        - motion_std (case, 7): see `Response.MOTIONS`, and acceleration_max (case, 2) at the top (m/s^2)
        - speed_max (case,): expected largest speed of the rotor during `duration` (rad/s)
        - frequency (case, 4): of the tower (Hz)
        - operation: steady state of the rotor at the mean wind
        """
        if self._result is not None:
            return self._result

        def state(q):
            op, part = self.operations[q], self._solve(q)
            r, m, mm = part[0], part[1][3], part[2][3]
            mean = self.tower.mean_moments(q)
            std = np.sqrt(np.maximum(m[0], 0)).reshape(-1, 2)
            largest = np.sqrt(np.maximum(mm[0], 0)) * statistics.peak_factor(mm, self.duration)
            out = dict(
                moment_mean=mean,
                moment_spectral=m.T.reshape(-1, 2, 4),
                moment_max=np.abs(mean) + std * statistics.peak_factor(m, self.duration).reshape(-1, 2),
                motion_mean=[0, 0, 0, 0, op.Omega * np.pi / 30, np.radians(op.pitch), 0],
                motion_spectral=mm.T,
                acceleration_max=largest[2:4],
                speed_max=op.Omega * np.pi / 30 + largest[4],
                axial_mean=self.tower.mean_axial(q),
                frequency=r.frequencies[: self.n_frequencies],
            )
            return out, self._more_results(q, r), part if keep else None

        out, self._more, self._parts = zip(*self._each(state, range(len(self.operations))))
        self.state_results = {k: np.array([x[k] for x in out]) for k in out[0]}
        res = {k: self._mix(k, x) for k, x in self.state_results.items()}
        for k in ("moment", "motion"):
            self._add_swings(res[k + "_spectral"], self.state_results[k + "_mean"])
            res[k + "_std"] = np.sqrt(np.maximum(res[k + "_spectral"][..., 0], 0))
        res["moment_del"] = statistics.damage_equivalent(np.moveaxis(res["moment_spectral"], -1, 0), self.slope)
        del res["motion_mean"], res["motion_spectral"]
        res["operation"] = [self.rotor.operation(c.wind_speed, c.status) for c in self.turbine.cases]
        self.responses = [p[0] for p in self._parts] if keep else []
        self._result = res
        return res

    def _each(self, function, items):
        """Results of a function for each item, with `workers` of them at the same time.  They must not change the same data."""
        items = list(items)
        if self.workers < 2 or len(items) < 2:
            return [function(x) for x in items]
        with ThreadPoolExecutor(min(self.workers, len(items))) as pool:
            return list(pool.map(function, items))

    def _mix(self, name, x):
        """Results of the load cases from those of their states: the average over the time, or the largest."""
        out = np.zeros((len(self.turbine.cases),) + x.shape[1:])
        for (c, p), y in zip(self.mixture, x):
            out[c] = np.maximum(out[c], y) if name.endswith("_max") else out[c] + p * y
        return out

    def _add_swings(self, spectral, mean):
        """Add the swings between the means (state, ...) of two states to the moments of the spectra (case, ..., order)."""
        for c, shape in self.swings.items():
            if shape is not None:
                spectral[c] += self._swing(c, mean)[0][..., None] * shape

    def _swing(self, case, mean):
        """Variance by the swings between the states of a load case, and its derivative by the difference of their means (state, ...)."""
        (q, p), (o, r) = [(q, p) for q, (c, p) in enumerate(self.mixture) if c == case]
        d = mean[q] - mean[o]
        return p * r * d**2, 2 * p * r * d

    def derivatives(self, of=("moment_del", "moment_max", "motion_std"), cases=None, places=None):
        """Derivatives {(of, input): array (case, ..., input)} of results of `run`, with the inputs of `design`.

        places : numbers of the `heights` where those of moment_spectral are needed, which take a large part of the time.  Zero at the other ones
        """
        res = self.run()
        J = {o: np.zeros(res[o].shape + (self._size() + self._later(),)) for o in of}
        for o in of:
            if o in self.no_derivatives:
                raise NotImplementedError("there are no derivatives of {}".format(o))

        def case(c):  # only the rows of this load case change
            for q, (k, _) in enumerate(self.mixture):
                if k == c:
                    self._add_derivatives(J, q, of, res, places)

        self._each(case, [c for c in range(len(self.turbine.cases)) if cases is None or c in cases])
        J = self._finish(J)
        return {(o, i): x for o in of for i, x in self._split(J[o]).items()}

    def _add_derivatives(self, J, q, of, res, places=None):
        """Add the part of a state to the rows of its load case in the derivatives of results."""
        T = self.tower
        c, share = self.mixture[q]
        part = self._parts[q] or self._solve(q)
        r, (h, y, v, m), (hm, ym, vm, mm) = part
        for o in of:
            kind = o.split("_")[-1]
            if o == "moment_mean":
                w = np.zeros((2 * T.n, T.n, 6))
                e = np.arange(T.n)
                w[2 * e, e, 4], w[2 * e + 1, e, 5] = 1.0, -1.0
                J[o][c] += share * self._rows(q, [({"case{}.section_forces".format(q): x}, {}, None) for x in w], response=r).reshape(J[o][c].shape)
            elif o == "axial_mean":
                w = np.zeros((T.n, T.n, 6))
                w[np.arange(T.n), np.arange(T.n), 0] = 1.0
                J[o][c] += share * self._rows(q, [({"case{}.section_forces".format(q): x}, {}, None) for x in w], response=r)
            elif o == "frequency":
                items = []
                for i, f in enumerate(r.frequencies[: self.n_frequencies]):
                    W = np.outer(r.Phi[:, i], r.Phi[:, i]) / (8 * np.pi**2 * f)
                    items.append(({"case{}.stiffness".format(q): W, "case{}.mass_matrix".format(q): -W * (2 * np.pi * f) ** 2}, {}, None))
                J[o][c] += share * self._rows(q, items, response=r)
            elif o == "moment_spectral":
                for i in range(len(m)):
                    seeds = np.zeros_like(m)
                    seeds.reshape(4, -1, 2)[i, slice(None) if places is None else places] = 1.0
                    seeds = share * seeds
                    items = r.adjoint(h, y, v, seeds, True)
                    if self.swings[c] is not None:
                        items = self._with_mean(items, q, self._by_swing(q, seeds))
                    rows = self._rows(q, items, response=r)
                    J[o][c][:, :, i] += rows.reshape(J[o][c][:, :, i].shape)
            elif self._more_derivatives(o, q, J[o], r):  # only in classes without states
                pass
            else:
                moment = o.startswith("moment")
                parts, M = ((h, y, v), m) if moment else ((hm, ym, vm), mm)
                std = np.sqrt(np.maximum(M[0], 0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    dstd = np.where(std > 0, 0.5 / std, 0.0)
                seeds = np.zeros_like(M)
                if kind == "std":
                    whole = res[o][c].ravel()
                    seeds[0] = share * np.where(whole > 0, 0.5 / np.where(whole > 0, whole, 1.0), 0.0)
                elif kind == "del":
                    whole = res["moment_spectral"][c].reshape(-1, 4).T
                    seeds = share * statistics.damage_equivalent(whole, self.slope, derivatives=True)[1]
                else:
                    g, dg = statistics.peak_factor(M, self.duration, derivatives=True)
                    seeds = std * dg
                    seeds[0] += g * dstd
                at = {"acceleration_max": [2, 3], "speed_max": [4]}.get(o)
                if at:
                    keep = np.zeros(7, bool)
                    keep[at] = True
                    seeds = seeds * keep
                mean = np.sign(self.state_results["moment_mean"][q]).ravel()
                if kind == "max":  # only the state with the larger value
                    size = self.state_results[o][q].ravel()
                    wins = size >= res[o][c].ravel()
                    if at:
                        seeds[:, at] *= wins
                    else:
                        seeds, mean = seeds * wins, mean * wins
                items = r.adjoint(*parts, seeds, moment)
                if o == "moment_max":
                    items = self._with_mean(items, q, mean)
                elif moment and self.swings[c] is not None:
                    items = self._with_mean(items, q, self._by_swing(q, seeds))
                x = self._rows(q, items, response=r)
                J[o][c] += (x[at] if at else x).reshape(J[o][c].shape)

    def _size(self):
        """Number of values of the design."""
        return 2 * len(self.tower.outer) + 10

    def _later(self):
        """Number of further columns of the derivatives, which `_finish` turns into derivatives with respect to the design, for all results at once."""
        return 0

    def _finish(self, J):
        return J

    def _split(self, x):
        return self.tower.split(x)

    def _more_results(self, q, r):
        """Further results {name: value} from the response in a state, for classes that build on this one."""
        return {}

    def _more_derivatives(self, name, q, J, r):
        """Set the derivatives of a result that only a class that builds on this one has.  Returns if that was done."""
        return False

    def _rows(self, q, items, response=None):
        """Derivatives with respect to the design for items as those of `Response.adjoint`."""
        r = response or self.responses[q]
        x, water = r.reverse(items)
        if len(self.tower.wet) and np.any(water):
            if not hasattr(r, "_by_design"):
                r._by_design = r.water_drag_derivatives()
            x = x + water @ r._by_design
        return x

    def _by_swing(self, q, seeds):
        """Derivatives of results by the mean moments in a state, from those by the spectral moments (order, moment) of the state, by the swings between the states."""
        c, share = self.mixture[q]
        first = self.mixture[q - 1][0] != c or q == 0
        return (1 if first else -1) * self._swing(c, self.state_results["moment_mean"])[1].ravel() * (self.swings[c] @ seeds) / share

    def _with_mean(self, items, q, sign):
        """Add the mean moments times `sign` to the results of `Response.adjoint`."""
        for k, (weights, other, water) in enumerate(items):
            w = np.zeros((self.tower.n, 6))
            w[k // 2, 4 + k % 2] = sign[k] * (1.0 if k % 2 == 0 else -1.0)
            yield {**weights, "case{}.section_forces".format(q): w}, other, water


class Onshore(Fixed):
    """`Fixed` for turbines on land."""

    supports = ("onshore",)


class Monopile(Fixed):
    """`Fixed` for turbines on a monopile.

    The soil acts as springs along the pile, or the pile is clamped at the sea floor if the site has no `soil_shear_modulus`.  Waves are linear.
    Their loads come from Morison's equation, with the correction of MacCamy and Fuchs for large diameters if the pile has the option `diffraction`.
    The drag is linearized with the velocity of the water relative to the pile in all waves and wind together.  Forces of waves above the still
    water line, breaking waves and the damping by radiated waves are left out.
    """

    supports = ("monopile",)
