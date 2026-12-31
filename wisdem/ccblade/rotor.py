"""Rotor analysis with exact derivatives."""

import warnings
from types import SimpleNamespace

import numpy as np

from . import _core
from .airfoil import _array

DEG, RPM = np.pi / 180, np.pi / 30

VECTORS = ("r", "chord", "theta", "precurve", "presweep")
SCALARS = ("Rhub", "Rtip", "precone", "tilt", "yaw", "hub_height", "shear", "precurve_tip", "presweep_tip", "rho", "mu", "sound")
CASES = ("U", "Omega", "pitch")
TABLES = ("cl", "cd", "cm")
TOTALS = ("T", "Y", "Z", "Q", "My", "Mz", "Mb", "P")
_UNIT = dict(theta=DEG, precone=DEG, tilt=DEG, yaw=DEG, pitch=DEG, azimuth=DEG, Omega=RPM, alpha_design=DEG)
_OUT = {name: i for i, name in enumerate(_core.OUTPUTS)}
SENSITIVITIES = tuple("d{}_d{}".format(f, x) for f in ("Np", "Tp", "Mp") for x in ("Vx", "Vy", "pitch"))
_OUT_UNIT = dict(phi=1 / DEG, alpha=1 / DEG, twist=1 / DEG, dNp_dpitch=DEG, dTp_dpitch=DEG, dMp_dpitch=DEG)


def _complex_array(x):
    return np.ascontiguousarray(x, dtype=complex) if np.ndim(x) else complex(x)


def _number(x):
    """A float, or a complex number for derivatives by complex step."""
    x = np.squeeze(x)
    return complex(x) if np.iscomplexobj(x) else float(x)


class Results(dict):
    """Results by name, also as attributes.

    `d[of, wrt]` holds derivatives if they were asked for.  The first axes are those of the result; one more
    follows if the input has a value per station, and (station, alpha, Re, Mach) for airfoil tables.
    """

    d = None

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class Rotor:
    """A rotor made of airfoil sections.

    Parameters
    ----------
    r : array_like (m)
        radial positions of the sections along the blade, increasing, from Rhub to Rtip
    chord : array_like (m)
    theta : array_like (deg)
        twist, positive towards lower angle of attack for turbines and higher angle of attack for propellers
    airfoils : Airfoil or list of Airfoil
        one for all sections or one for each
    Rhub, Rtip : float (m)
        ends of the blade
    B : int
        number of blades
    precurve, presweep : array_like (m), optional
        position of the sections in the x and y direction of the blade; positive precurve is downwind
    precurve_tip, presweep_tip : float (m)
        the same at Rtip; by default extrapolated from the last section
    precone, tilt, yaw : float (deg)
    hub_height : float (m)
        only used with shear
    shear : float
        exponent of the wind profile
    n_sector : int
        blade positions for the average over one revolution, at least 4
    rho, mu, sound : float
        density (kg/m^3), dynamic viscosity (kg/m/s) and speed of sound (m/s)
    turbine : bool
        False for propellers and helicopters: thrust and torque are positive when the rotor drives the flow
    tip_loss, hub_loss : bool
        Prandtl's loss factors
    swirl : bool
        include tangential induction
    drag : bool
        include drag in the induced velocities.  Loads always include it.
    induction : bool or None
        None: no induced velocities for cases without rotation
    buhl_with_loss : bool
        Buhl's fit for highly loaded turbines with the tip loss factor inside, as WISDEM and AeroDyn.  False gives
        the form of CCBlade.jl.
    re_iterations : int
        1: Reynolds and Mach number from the undisturbed velocity.  Larger: include induced velocity.
    prandtl_glauert : bool
        compressibility correction for the lift
    skin_friction : (Re_ref, exponent), optional
        scale drag by (Re_ref / Re)^exponent, for example 0.2 for turbulent and 0.5 for laminar flow
    rotational_augmentation : bool or (a, b, d)
        Du-Selig correction for lift and Eggers correction for drag
    end_offset : float
        sections exactly at Rhub or Rtip, where loads vanish, are moved inwards by this fraction of the blade
        length, at most half way to the next section
    skewed_wake : bool or float
        more axial induction on the side of the rotor to which the wake leans in yaw and tilt, and less on the other: the correction of Glauert,
        Pitt and Peters as in AeroDyn, 1 + K tan(chi / 2) cos(psi) r / Rtip.  A number is K; True: 15 pi / 32.  For turbines
    n_scan : int
        points per quadrant in the search for the inflow angle

    All numbers except integers may be complex, with tiny imaginary parts, to get derivatives with the complex step
    method.  Airfoil tables too, with fit="local".  Results are then complex, and `derivatives` is not available.
    """

    def __init__(self, r, chord, theta, airfoils, Rhub, Rtip, B=3, *, precurve=None, precurve_tip=None, presweep=None,
                 presweep_tip=None, precone=0.0, tilt=0.0, yaw=0.0, hub_height=80.0, shear=0.0, n_sector=8, rho=1.225,
                 mu=1.81206e-5, sound=340.3, turbine=True, tip_loss=True, hub_loss=True, swirl=True, drag=True,
                 induction=None, buhl_with_loss=True, re_iterations=1, prandtl_glauert=False, skin_friction=None,
                 rotational_augmentation=False, skewed_wake=False, end_offset=0.01, n_scan=20):
        self.r = _array(r).ravel().copy()
        n = len(self.r)
        for name, x in (("chord", chord), ("theta", theta), ("precurve", precurve), ("presweep", presweep)):
            x = np.zeros(n) if x is None or np.size(x) == 0 else _array(x).ravel().copy()
            if len(x) != n:
                raise ValueError("{} has {} values for {} sections".format(name, len(x), n))
            setattr(self, name, x)
        self.airfoils = list(airfoils) if isinstance(airfoils, (list, tuple, np.ndarray)) else [airfoils] * n
        if len(self.airfoils) != n:
            raise ValueError("one airfoil per section is needed")
        self.Rhub, self.Rtip = _number(Rhub), _number(Rtip)
        if n > 1 and not np.all(np.diff(self.r.real) > 0):
            raise ValueError("r must be increasing")
        tol = (1e-4 if end_offset > 0 else 1e-9) * self.Rtip.real
        if self.r[0].real < self.Rhub.real - tol or self.r[-1].real > self.Rtip.real + tol:
            raise ValueError("sections must lie between Rhub and Rtip")
        for name, given, x in (("precurve_tip", precurve_tip, self.precurve), ("presweep_tip", presweep_tip, self.presweep)):
            if given is None:
                given = x[-1] + (self.Rtip - self.r[-1]) * (x[-1] - x[-2]) / (self.r[-1] - self.r[-2]) if n > 1 else x[-1]
            setattr(self, name, _number(given))
        for name, x in dict(precone=precone, tilt=tilt, yaw=yaw, hub_height=hub_height, shear=shear, rho=rho, mu=mu,
                            sound=sound).items():
            setattr(self, name, _number(x))
        self.B, self.turbine, self.induction, self.end_offset, self.n_sector = int(B), bool(turbine), induction, end_offset, int(n_sector)

        o = SimpleNamespace(rotation=False)
        o.B, o.turbine, o.tip_loss, o.hub_loss, o.swirl, o.drag = self.B, self.turbine, bool(tip_loss), bool(hub_loss), bool(swirl), bool(drag)
        o.buhl_with_loss, o.re_iterations = bool(buhl_with_loss), int(re_iterations)
        o.mach_correction, o.npts = bool(prandtl_glauert), int(n_scan)
        if skin_friction is not None:
            o.re_ref, o.re_exp = map(float, skin_friction)
        if rotational_augmentation is not False and rotational_augmentation is not None:
            o.rotation = True
            if rotational_augmentation is not True:
                o.du_a, o.du_b, o.du_d = map(float, rotational_augmentation)
        o.skew = 15 * np.pi / 32 if skewed_wake is True else float(skewed_wake or 0.0)
        if o.skew and not self.turbine:
            raise ValueError("the skewed wake correction is only for turbines")
        if o.re_iterations < 1:
            raise ValueError("re_iterations must be at least 1")
        self._options = o

    @property
    def R(self):
        """Rotor radius Rtip cos(precone), as used in coefficients and tip speed ratios."""
        return self.Rtip * np.cos(self.precone * DEG)

    def rotor_speed(self, U, tip_speed_ratio):
        """Rotor speed (rpm) for a tip speed ratio."""
        return np.asarray(tip_speed_ratio) * U / self.R / RPM

    def _complex(self, *values):
        """True if any input is complex, for derivatives by complex step."""
        return any(map(np.iscomplexobj, values)) or any(np.iscomplexobj(getattr(self, k)) for k in VECTORS + SCALARS) or any(
            a._core.complex for a in self.airfoils)

    # ---- geometry ----------------------------------------------------------------
    def _positions(self):
        """r, precurve and presweep of the sections, moved off the ends of the blade, and the derivatives
        dr/dr, dcurve/dcurve (the same for sweep), dcurve/dr, dsweep/dr."""
        r, n = self.r.copy(), len(self.r)
        curve, sweep = self.precurve.copy(), self.presweep.copy()
        kind = complex if self._complex() else float
        r, curve, sweep = r.astype(kind), curve.astype(kind), sweep.astype(kind)
        A, P, C, S = np.eye(n, dtype=kind), np.eye(n, dtype=kind), np.zeros((n, n), dtype=kind), np.zeros((n, n), dtype=kind)
        if n < 2:
            return r, curve, sweep, None
        length, near = self.r[-1] - self.r[0], 1e-4 * self.Rtip.real
        moved = False
        for end, there in ((0, self._options.hub_loss and (self.r[0] - self.Rhub).real < near),
                           (n - 1, self._options.tip_loss and (self.Rtip - self.r[-1]).real < near)):
            if not there or self.end_offset <= 0:
                continue
            moved = True
            i = 1 if end == 0 else n - 2  # the neighbour
            sign = 1.0 if end == 0 else -1.0
            gap = sign * (self.r[i] - self.r[end])
            row, t = np.zeros(n, dtype=kind), 0.5
            if (self.end_offset * length).real < 0.5 * gap.real:
                t = self.end_offset * length / gap  # fraction of the way to the neighbour
                row[-1], row[0] = t / length, -t / length
                row[i] -= sign * t / gap
                row[end] += sign * t / gap
            for x, y, D in ((self.r, r, A), (self.precurve, curve, C), (self.presweep, sweep, S)):
                y[end] = x[end] + t * (x[i] - x[end])
                D[end] = (x[i] - x[end]) * row
            A[end, end] += 1 - t
            A[end, i] += t
            P[end, end], P[end, i] = 1 - t, t
        return r, curve, sweep, ((A, P, C, S) if moved else None)

    # ---- sections ----------------------------------------------------------------
    def _solve(self, r, V, pitch, still, derivatives, inverse=None, sensitivities=False):
        """Core results (cases, sections, outputs) and derivatives, for V of `_core.velocities`; `still` marks cases without rotation.

        With `sensitivities`, the last result is (values (cases, sections, 9), their derivatives or None, derivatives).
        """
        core = [a._core for a in self.airfoils]
        o = _core.Options()
        for name, value in vars(self._options).items():
            setattr(o, name, value)
        o.inverse = inverse is not None
        twist = _array(self.theta * DEG if inverse is None else inverse)
        m, n = V.shape[:2]
        parts = []
        still = still if self.induction is None else np.zeros(m, dtype=bool)
        for off in (False, True):
            at = np.flatnonzero(still == off)
            if len(at) == 0:
                continue
            o.induction = self.induction is not False and not off
            args = [o, core, r, self.chord, twist, self.Rhub, self.Rtip, V[at, :, 0], V[at, :, 1], V[at, :, 2:], pitch[at], self.rho, self.mu, self.sound]
            if self._complex(r, twist, V, pitch):
                parts.append((at, (*_core.sections_complex(*args[:2], *map(_complex_array, args[2:]), sensitivities), None)))
            else:
                parts.append((at, _core.sections(*(_array(a) if np.ndim(a) and a is not core else a for a in args), derivatives or sensitivities, sensitivities and derivatives)))
        if len(parts) == 1:
            out, status, *J = parts[0][1]
        else:
            out, status = np.empty((m, n, len(_OUT)), dtype=parts[0][1][0].dtype), np.empty((m, n))
            J = [None if x is None else np.empty((m, n) + x.shape[2:], dtype=x.dtype) for x in parts[0][1][2:]]
            for at, (a, b, *c) in parts:
                out[at], status[at] = a, b
                for x, y in zip(J, c):
                    if x is not None:
                        x[at] = y
        if np.any(status == 3):
            c, i = np.argwhere(status == 3)[0]
            warnings.warn("no solution of the momentum equations at {} points, first at r = {:.3g} m of case {}; "
                          "their loads are zero".format(int(np.sum(status == 3)), r[i].real, c))
        if not sensitivities:
            return out, status, J[0] if derivatives else None
        s = J[0] if np.iscomplexobj(out) else J[0][:, :, [[_OUT[k]] for k in ("Np", "Tp", "Mp")], [5, 6, 7]].reshape(m, n, 9)
        return out, status, (s, J[1], J[0])

    def _cases(self, *values):
        """U as (cases, stations), the others as (cases,); and if U has a value per station and if input is scalar."""
        U, *rest = [np.asarray(v, dtype=complex if np.iscomplexobj(v) else float) for v in values]
        per_station = U.ndim == 2 or (U.ndim == 1 and U.size == len(self.r) and U.size > 1 and all(v.size == 1 for v in rest))
        if U.ndim > 1 and 1 in U.shape and U.size != len(self.r):  # OpenMDAO style columns
            U, per_station = U.ravel(), False
        rest = [v.ravel() if v.size > 1 else v.reshape(-1) for v in rest]
        lead = np.zeros(1 if per_station and U.ndim == 1 else len(np.atleast_1d(U)))
        shape = np.broadcast_shapes(lead.shape, *(v.shape for v in rest))
        scalar = np.ndim(values[0]) == (1 if per_station and np.ndim(values[0]) == 1 else 0) and all(np.ndim(v) == 0 for v in values[1:])
        U = np.broadcast_to(np.atleast_2d(U) if per_station else np.atleast_1d(U)[:, None], (shape[0], len(self.r)))
        return (U, *(np.broadcast_to(v, shape) for v in rest), per_station, scalar)

    def _run(self, U, Omega, pitch, azimuth, derivatives, inverse=None, sensitivities=False):
        r, curve, sweep, chain = self._positions()
        args = [r, curve, sweep, self.precone * DEG, self.tilt * DEG, self.yaw * DEG, self.hub_height, self.shear, azimuth * DEG, U, Omega * RPM]
        if self._complex(U, Omega, pitch, azimuth, inverse):
            if derivatives:
                raise ValueError("no derivatives for complex input")
            V, JV = _core.velocities_complex(*map(_complex_array, args)), None
        else:
            V, JV = _core.velocities(*(_array(a) if np.ndim(a) else a for a in args), derivatives)
        if not np.all(np.isfinite(V)):
            raise ValueError("the wind profile has no value at some sections: they are below the ground")
        out, status, J = self._solve(r, V, pitch * DEG, Omega.real == 0, derivatives, inverse, sensitivities)
        return r, curve, sweep, chain, V, JV, out, status, J

    @staticmethod
    def _local(J, JV, ks):
        """Derivatives of section outputs ks, shape (cases, stations, ks), with respect to inputs in SI units.  r and
        precurve have one more axis: inner neighbour, own station, outer neighbour."""
        J = J[:, :, ks, :]
        dV = np.einsum("mikv,mivl->mikl", J[..., [5, 6, 16, 17]], JV)
        tri = dV[..., 0:3].copy()
        tri[..., 1] += J[..., 0]
        d = dict(r=tri, precurve=dV[..., 3:6], presweep=dV[..., 6], chord=J[..., 1], theta=J[..., 2], Rhub=J[..., 3], Rtip=J[..., 4],
                 pitch=J[..., 7], rho=J[..., 8], mu=J[..., 9], sound=J[..., 10], dcl=J[..., 11], dcd=J[..., 12], dcm=J[..., 13],
                 slope=J[..., 14], alpha0=J[..., 15])
        d.update({name: dV[..., 7 + i] for i, name in enumerate(("precone", "tilt", "yaw", "hub_height", "shear", "azimuth", "U", "Omega"))})
        return d

    @staticmethod
    def _move(d, chain):
        """From moved positions to the given ones (last axis: stations)."""
        if chain is not None:
            A, P, C, S = chain
            d["r"] = d["r"] @ A + d["precurve"] @ C + d["presweep"] @ S
            d["precurve"], d["presweep"] = d["precurve"] @ P, d["presweep"] @ P

    def _table_weights(self, V, out):
        """Derivatives of cl, cd, cm at the solution with respect to the tables: (cases, stations, alpha, Re, Mach)."""
        if self._options.re_iterations != 1:
            raise ValueError("derivatives with respect to airfoil tables need re_iterations=1")
        if len({a.cl.shape for a in self.airfoils}) != 1:
            raise ValueError("derivatives with respect to airfoil tables need tables of the same size at all stations")
        W = np.hypot(V[..., 0], V[..., 1])
        Re, Mach = self.rho * W * self.chord / self.mu, W / self.sound
        return np.stack([a.table_weights(out[:, i, _OUT["alpha"]], Re[:, i], Mach[:, i]) for i, a in enumerate(self.airfoils)], axis=1)

    def _lift_lines(self):
        s = [a._lift_line_weights() for a in self.airfoils]
        return np.stack([x[0] for x in s]), np.stack([x[1] for x in s])

    def _pack(self, values, scalar):
        return {k: (v[0] if scalar else v) for k, v in values.items()}

    def loads(self, U, Omega, pitch=0.0, azimuth=0.0, derivatives=False, table_derivatives=False):
        """Loads and flow at the sections.

        Parameters
        ----------
        U : float or array_like (m/s)
            wind speed at hub height for every case, or an array of shape (cases, stations)
        Omega, pitch, azimuth : float or array_like (rpm, deg, deg)
            rotor speed, pitch and position of the blade, 0 being up
        derivatives : bool
        table_derivatives : bool
            also with respect to the airfoil tables "cl", "cd" and "cm"

        Returns
        -------
        results : Results
            shape (cases, stations), or (stations,) if all inputs are single values:

            - Np, Tp, Mp: normal force (N/m), tangential force (N/m), pitching moment (Nm/m) per length
            - a, ap: axial and tangential induction factors; u, v: induced velocities (m/s)
            - phi, alpha (deg), W (m/s), Re, Mach: inflow angle, angle of attack, velocity
            - cl, cd, cm, cn, ct: coefficients; F: loss factor
            - Vx, Vy (m/s): undisturbed velocities normal and tangential to the rotor
            - r (m): positions of the sections (see end_offset); status: 0 solved, 1 end of blade, 2 no flow, 3 failed,
              4 solved without induced velocities because the section has drag but no thrust
        """
        U, Omega, pitch, azimuth, per_station, scalar = self._cases(U, Omega, pitch, azimuth)
        want = derivatives or table_derivatives
        r, _, _, chain, V, JV, out, status, J = self._run(U, Omega, pitch, azimuth, want)
        names = [k for k in _OUT if k != "twist"]
        values = {k: out[..., _OUT[k]] * _OUT_UNIT.get(k, 1.0) for k in names}
        values.update(Vx=V[..., 0], Vy=V[..., 1], status=status.astype(int), r=np.broadcast_to(r, status.shape))
        res = Results(self._pack(values, scalar))
        if want:
            d = self._section_derivatives(names, chain, JV, J, per_station)
            if table_derivatives:
                w, local = self._table_weights(V, out), self._local(J, JV, [_OUT[k] for k in names])
                n = len(r)
                lines = self._lift_lines() if self._options.rotation else None
                for j, k in enumerate(names):
                    for t in TABLES:
                        x = local["d" + t][:, :, j, None, None, None] * w
                        if lines and t == "cl":
                            x = x + local["slope"][:, :, j, None, None, None] * lines[0] + local["alpha0"][:, :, j, None, None, None] * lines[1]
                        full = np.zeros((x.shape[0], n) + x.shape[1:])
                        full[:, np.arange(n), np.arange(n)] = x * _OUT_UNIT.get(k, 1.0)
                        d[k, t] = full
            res.d = self._pack(d, scalar)
        return res

    def sensitivities(self, U, Omega, pitch=0.0, azimuth=0.0, derivatives=False):
        """How the loads at the sections change with the motion of the air, the blade and the pitch angle.

        For the linear analysis of vibrations and control.  Every section changes on its own, as in momentum theory, and
        its wake follows without delay.  Sections in the plane of rotation keep Vx and Vy apart, so that wind,
        rotor speed and the velocity of the blade in any direction can be put together from them.

        Parameters
        ----------
        U, Omega, pitch, azimuth
            see `loads`
        derivatives : bool

        Returns
        -------
        results : Results
            shape (cases, stations), or (stations,) if all inputs are single values:

            - dNp_dVx, dNp_dVy, dTp_dVx, dTp_dVy (N/m per m/s), dNp_dpitch, dTp_dpitch (N/m per deg), and the same for Mp
            - Np, Tp, Mp, Vx, Vy, r, status: as in `loads`

            `d[of, wrt]` has the derivatives of the first group and of Np, Tp and Mp.  They are continuous over the angle
            of attack only with airfoils of fit="smooth": other fits have curves whose second derivatives jump.
        """
        U, Omega, pitch, azimuth, per_station, scalar = self._cases(U, Omega, pitch, azimuth)
        r, _, _, chain, V, JV, out, status, (s, H, J) = self._run(U, Omega, pitch, azimuth, derivatives, sensitivities=True)
        forces = ("Np", "Tp", "Mp")
        values = {k: s[..., i] * _OUT_UNIT.get(k, 1.0) for i, k in enumerate(SENSITIVITIES)}
        values.update({k: out[..., _OUT[k]] for k in forces})
        values.update(Vx=V[..., 0], Vy=V[..., 1], status=status.astype(int), r=np.broadcast_to(r, status.shape))
        res = Results(self._pack(values, scalar))
        if derivatives:
            both = np.concatenate((H, J[:, :, [_OUT[k] for k in forces]]), axis=2)
            res.d = self._pack(self._section_derivatives(SENSITIVITIES + forces, chain, JV, both, per_station, ks=slice(None)), scalar)
        return res

    def _section_derivatives(self, names, chain, JV, J, per_station, design=False, ks=None):
        local = self._local(J, JV, [_OUT[k] for k in names] if ks is None else ks)
        m, n, K = local["chord"].shape
        i = np.arange(n)
        full = {}
        for wrt in VECTORS:
            x = np.zeros((m, K, n, n))
            if wrt in ("r", "precurve"):
                for s in (-1, 0, 1):
                    ok = (i + s >= 0) & (i + s < n)
                    x[:, :, i[ok], i[ok] + s] = np.moveaxis(local[wrt][..., s + 1][:, ok], 1, 2)
            else:
                x[:, :, i, i] = np.moveaxis(local[wrt], 1, 2)
            full[wrt] = x
        self._move(full, chain)
        if per_station:
            full["U"] = np.zeros((m, K, n, n))
            full["U"][:, :, i, i] = np.moveaxis(local["U"], 1, 2)
        if design:
            full["alpha_design"] = full.pop("theta")
        for wrt in SCALARS + CASES + ("azimuth",):
            if wrt not in full:
                full[wrt] = np.moveaxis(local[wrt], 1, 2) if wrt in local else np.zeros((m, K, n))
        return {(k, wrt): x[:, j] * (_UNIT.get(wrt, 1.0) * _OUT_UNIT.get(k, 1.0)) for wrt, x in full.items() for j, k in enumerate(names)}

    def loads_from_velocity(self, Vx, Vy, pitch=0.0, along=0.0, across=None):
        """Loads at the sections for any normal and tangential velocities (m/s) of shape (stations,) or (cases, stations).

        Without derivatives; the same results as `loads`.  For `skewed_wake`: along is the sine of the angle between wind and shaft, times the cosine of the
        angle from the side of the rotor to which the wake leans to the blade; across is the square of that sine, by default along^2.
        """
        n = len(self.r)
        single = max(np.ndim(Vx), np.ndim(Vy)) < 2 and np.ndim(pitch) == 0
        p = np.atleast_1d(np.asarray(pitch, dtype=complex if np.iscomplexobj(pitch) else float))
        shape = np.broadcast_shapes(np.shape(np.atleast_2d(Vx)), np.shape(np.atleast_2d(Vy)), (len(p), n))
        Vx, Vy = np.broadcast_to(Vx, shape), np.broadcast_to(Vy, shape)
        r = self._positions()[0]
        V = np.stack(np.broadcast_arrays(Vx, Vy, along, along**2 if across is None else across), axis=-1)
        out, status, _ = self._solve(r, V, np.broadcast_to(p, shape[:1]) * DEG, np.all(Vy.real == 0, axis=1), False)
        values = {k: out[..., i] * _OUT_UNIT.get(k, 1.0) for k, i in _OUT.items() if k != "twist"}
        values.update(Vx=Vx, Vy=Vy, status=status.astype(int), r=np.broadcast_to(r, shape))
        return Results(self._pack(values, single))

    # ---- rotor --------------------------------------------------------------------
    @property
    def _symmetric(self):
        return self.tilt == 0 and self.yaw == 0 and self.shear == 0

    def sectors(self):
        """Blade positions (deg) for the average over one revolution."""
        n = max(4, self.n_sector)
        return np.arange(n) * 360.0 / n

    def evaluate(self, U, Omega, pitch=0.0, coefficients=False, derivatives=False, table_derivatives=False):
        """Forces, moments and power of the rotor, averaged over one revolution.

        Parameters
        ----------
        U, Omega, pitch : float or array_like (m/s, rpm, deg)
            cases, see `loads`
        coefficients : bool or str
            add coefficients: "turbine", "propeller", "helicopter", or True for the type of this rotor
        derivatives : bool
        table_derivatives : bool
            also with respect to the airfoil tables "cl" and "cd"

        Returns
        -------
        results : Results
            shape (cases,), or single values:

            - P (W), T, Y, Z (N), Q, My, Mz (Nm): power, and forces and moments of all blades in the hub frame
            - Mb (Nm): root flap moment of one blade
            - turbine: CP, CT, CY, CZ, CQ, CMy, CMz, CMb with 0.5 rho U^2 pi R^2
            - propeller: eff, CT, CQ, CP with rho n^2 D^4
            - helicopter: FM, CT, CQ, CP with rho (Omega R)^2 pi R^2
        """
        U, Omega, pitch, per_station, scalar = self._cases(U, Omega, pitch)
        kind = {True: "turbine" if self.turbine else "propeller", False: None, None: None}.get(coefficients, coefficients)
        if kind and per_station:
            raise ValueError("coefficients need one wind speed per case")
        want = derivatives or table_derivatives
        # one position is enough if all are the same, but not for derivatives with respect to tilt, yaw and shear
        one = self._symmetric and not want
        az = np.zeros(1) if one else self.sectors()
        m, ns, n = len(Omega), len(az), len(self.r)
        azimuth = np.tile(az, m)
        r, curve, sweep, chain, V, JV, out, status, J = self._run(np.repeat(U, ns, axis=0), np.repeat(Omega, ns), np.repeat(pitch, ns), azimuth, want)
        Np, Tp = out[..., _OUT["Np"]], out[..., _OUT["Tp"]]
        args = [Np, Tp, r, curve, sweep, self.precone * DEG, self.Rhub, self.Rtip, self.precurve_tip, self.presweep_tip]
        if np.iscomplexobj(Np):
            S, JS = _core.totals_complex(*map(_complex_array, args)), None
        else:
            S, JS = _core.totals(*(_array(a) if np.ndim(a) else a for a in args), want)
        # one blade: thrust, side, vertical, torque, moment -> rotor: T, Y, Z, Q, My, Mz, Mb
        ca, sa, B = np.cos(az * DEG), np.sin(az * DEG), self.B
        G = np.zeros((ns, 7, 5))
        G[:, 0, 0] = G[:, 3, 3] = B
        G[:, 1, 1], G[:, 1, 2], G[:, 2, 2], G[:, 2, 1] = B * ca, -B * sa, B * ca, B * sa
        G[:, 4, 4], G[:, 5, 4], G[:, 6, 4] = B * ca, B * sa, 1.0
        if one:
            G[:, [1, 2, 4, 5]] = 0.0
        G /= ns
        tot = np.einsum("stb,msb->mt", G, S.reshape(m, ns, 5))
        res = {k: tot[:, i] for i, k in enumerate(TOTALS[:7])}
        w = Omega * RPM
        res["P"] = res["Q"] * w
        d = None
        if want:
            JS = np.einsum("stb,msbx->mstx", G, JS.reshape(m, ns, 5, -1)).reshape(m * ns, 7, -1)
            L = JS[:, :, :2 * n].reshape(m * ns, 7, 2, n)
            local = self._local(J, JV, [_OUT["Np"], _OUT["Tp"]])
            total = lambda x: x.reshape((m, ns) + x.shape[1:]).sum(axis=1)
            full = {}
            for wrt, x in local.items():
                if wrt in ("r", "precurve"):
                    y = np.einsum("ctki,ciks->ctis", L, x)
                    z = y[..., 1].copy()
                    z[..., :-1] += y[..., 1:, 0]
                    z[..., 1:] += y[..., :-1, 2]
                    full[wrt] = total(z)
                elif wrt in ("chord", "theta", "presweep") or (wrt == "U" and per_station):
                    full[wrt] = total(np.einsum("ctki,cik->cti", L, x))
                elif wrt not in ("azimuth", "dcl", "dcd", "dcm", "slope", "alpha0"):
                    full[wrt] = total(np.einsum("ctki,cik->ct", L, x))
            for i, wrt in enumerate(("r", "precurve", "presweep")):
                full[wrt] = full[wrt] + total(JS[:, :, (2 + i) * n:(3 + i) * n])
            for i, wrt in enumerate(("precone", "Rhub", "Rtip", "precurve_tip", "presweep_tip")):
                full[wrt] = full.get(wrt, 0.0) + total(JS[:, :, 5 * n + i])
            self._move(full, chain)
            if table_derivatives:
                W = self._table_weights(V, out)
                for t in ("cl", "cd"):
                    x = np.einsum("ctki,cik->cti", L, local["d" + t])
                    full[t] = np.einsum("cti,ciarm->ctiarm", x, W).reshape((m, ns, 7, n) + W.shape[2:]).sum(axis=1)
                if self._options.rotation:
                    for name, line in zip(("slope", "alpha0"), self._lift_lines()):
                        full["cl"] = full["cl"] + np.einsum("mti,iarp->mtiarp", total(np.einsum("ctki,cik->cti", L, local[name])), line)
            d = {(k, wrt): x[:, i] * _UNIT.get(wrt, 1.0) for wrt, x in full.items() for i, k in enumerate(TOTALS[:7])}
            for wrt in full:
                q = d["Q", wrt]
                d["P", wrt] = q * w.reshape((-1,) + (1,) * (q.ndim - 1))
            d["P", "Omega"] = d["P", "Omega"] + res["Q"] * RPM
        if kind:
            self._coefficients(kind, res, d, U[:, 0], Omega)
        res = Results(self._pack(res, scalar))
        if want:
            res.d = self._pack(d, scalar)
        return res

    def _coefficients(self, kind, res, d, U, Omega):
        R, n = self.R, Omega / 60.0
        inputs = dict.fromkeys(wrt for _, wrt in d) if d else {}
        dR = {"Rtip": np.cos(self.precone * DEG), "precone": -self.Rtip * np.sin(self.precone * DEG) * DEG}

        def add(name, of, factor, powers):
            """name = of * factor, with factor ~ U^a Omega^b rho^c R^e"""
            res[name] = res[of] * factor
            for wrt in inputs:
                x = d[of, wrt]
                x = x * factor.reshape((-1,) + (1,) * (x.ndim - 1))
                if wrt in powers:
                    x = x + res[name] * powers[wrt] / {"U": U, "Omega": Omega, "rho": self.rho}[wrt]
                if wrt in dR:
                    x = x + res[name] * powers["R"] / R * dR[wrt]
                d[name, wrt] = x

        def ratio(name, top, bottom, a, extra=None):
            """name = constant * top^a / bottom * U^(1 if extra), zero for negative thrust"""
            T, P = res[top], res[bottom]
            ok = T.real > 0
            c = np.where(ok, np.where(ok, T, 1.0) ** a / P, 0.0) * (U if extra else 1 / np.sqrt(2))
            res[name] = c
            for wrt in inputs:
                up = lambda y, x: y.reshape((-1,) + (1,) * (x.ndim - 1))
                x, y = d[top, wrt], d[bottom, wrt]
                z = up(c, x) * (a * x / up(np.where(ok, T, 1.0), x) - y / up(P, x))
                if extra and wrt == "U":
                    z = z + np.where(ok, T / P, 0.0)
                d[name, wrt] = z

        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "turbine":
                q = 1 / (0.5 * self.rho * U**2 * np.pi * R**2)
                add("CP", "P", q / U, dict(U=-3, rho=-1, R=-2))
                for k in ("T", "Y", "Z"):
                    add("C" + k, k, q, dict(U=-2, rho=-1, R=-2))
                for k in ("Q", "My", "Mz", "Mb"):
                    add("C" + k, k, q / R, dict(U=-2, rho=-1, R=-3))
            elif kind == "propeller":
                ratio("eff", "T", "P", 1.0, extra=True)
                D = 2 * R
                add("CT", "T", 1 / (self.rho * n**2 * D**4), dict(Omega=-2, rho=-1, R=-4))
                add("CQ", "Q", 1 / (self.rho * n**2 * D**5), dict(Omega=-2, rho=-1, R=-5))
                add("CP", "P", 1 / (self.rho * n**3 * D**5), dict(Omega=-3, rho=-1, R=-5))
            elif kind == "helicopter":
                tip = Omega * RPM * R
                q = 1 / (self.rho * np.pi * R**2 * tip**2)
                add("CT", "T", q, dict(Omega=-2, rho=-1, R=-4))
                add("CQ", "Q", q / R, dict(Omega=-2, rho=-1, R=-5))
                add("CP", "P", q / tip, dict(Omega=-3, rho=-1, R=-5))
                ratio("FM", "CT", "CP", 1.5)
            else:
                raise ValueError("coefficients must be 'turbine', 'propeller' or 'helicopter'")

    # ---- twist design ----------------------------------------------------------------
    def design_alpha(self, U, Omega, target="max_efficiency", margin=0.0):
        """Angles of attack (deg) for `design_twist`.

        target : "max_efficiency" (largest cl / cd), "max_lift" or "separation", the last two less `margin` degrees
        """
        V = np.hypot(np.real(U), np.real(Omega * RPM * self.r * np.cos(self.precone * DEG))) if not self.turbine else Omega * RPM * self.r
        Re = np.real(self.rho * V * self.chord / self.mu)
        if target == "max_efficiency":
            a = [f.max_efficiency(R)[1] for f, R in zip(self.airfoils, Re)]
        elif target == "max_lift":
            a = [f.away_from_stall(margin, R)[1] for f, R in zip(self.airfoils, Re)]
        elif target == "separation":
            a = [f.separation_angle() - margin * DEG for f in self.airfoils]
        else:
            raise ValueError("target must be 'max_efficiency', 'max_lift' or 'separation'")
        return np.degrees(a)

    def design_twist(self, U, Omega, pitch=0.0, alpha="max_efficiency", margin=0.0, max_twist=None, derivatives=False):
        """Twist (deg) that gives chosen angles of attack at one operating point.

        Parameters
        ----------
        U, Omega, pitch : float (m/s, rpm, deg)
        alpha : str or array_like (deg)
            angles of attack, or a target of `design_alpha`
        margin : float (deg)
            for `design_alpha`
        max_twist : float (deg), optional
            limit at the root: from the first station, going inwards, that is above it
        derivatives : bool

        Returns
        -------
        results : Results
            theta (deg), an average over one revolution without `skewed_wake`, and alpha (deg).  `d["theta", wrt]` are derivatives at
            fixed angles of attack, and `d["theta", "alpha"]` those with respect to them.

        The rotor itself is not changed: use ``rotor.theta = result.theta``.
        """
        if isinstance(alpha, str):
            alpha = self.design_alpha(U, Omega, alpha, margin)
        alpha = np.broadcast_to(alpha, self.r.shape)
        az = self.sectors()
        ns = len(az)
        full = np.broadcast_to(U, (ns, len(self.r)))
        r, _, _, chain, V, JV, out, status, J = self._run(full, np.full(ns, _number(Omega)), np.full(ns, _number(pitch)), az, derivatives, inverse=alpha * DEG)
        if np.any((status != 0) & (status != 4)):
            raise ValueError("no twist gives the angle of attack at stations {}".format(np.unique(np.argwhere(status)[:, 1])))
        theta = out[..., _OUT["twist"]].mean(axis=0) / DEG
        over = np.flatnonzero(theta.real > max_twist) if max_twist is not None else []
        capped = over[-1] + 1 if len(over) else 0
        theta[:capped] = max_twist if capped else 0.0
        res = Results(theta=theta, alpha=np.array(alpha))
        if derivatives:
            d = self._section_derivatives(["twist"], chain, JV, J, np.size(U) > 1, design=True)
            res.d = {("theta", "alpha" if wrt == "alpha_design" else wrt): x.mean(axis=0) for (_, wrt), x in d.items() if wrt != "azimuth"}
            for x in res.d.values():
                x[:capped] = 0.0
        return res
