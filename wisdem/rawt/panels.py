"""Loads of the water on members of a platform from the panel method of pyHAMS 2, instead of strip theory.

The hull is the union of these members.  Ends that lie on another member are extended into it, since a flat end that only touches a round
column leaves a gap.  Added mass, radiation damping and excitation are solved for a few frequencies and interpolated.  All of it follows linearly from
the solution at these frequencies, so derivatives go back the same way.  Time factor here: exp(+i w t); that of pyHAMS is exp(-i w t).
"""

import numpy as np
from scipy.interpolate import CubicSpline

DEG = np.pi / 180
OMEGA = np.concatenate(([0.1, 0.2], np.arange(0.3, 1.5, 0.08), np.arange(1.5, 2.3, 0.15)))


class PanelMethod:
    """
    Parameters
    ----------
    platform : rawt.platform.Platform
    which : list of int
        its members to be meshed
    headings : list of float
        directions of the waves (deg)
    panel : float
        largest length (m) of the sides of the panels.  For the VolturnUS-S, added mass and forces are 3% too high with 3 m, and 2% with 2 m
    omega : array_like
        angular frequencies (rad/s) that are solved
    far : int
        number of directions, evenly over the circle, in which the waves far away are wanted.  Those of `headings` are added
    """

    def __init__(self, platform, which, headings, panel=3.0, omega=None, far=0):
        try:
            import pyhams

            pyhams.Body
        except (ImportError, AttributeError):
            raise ImportError("the panel method needs version 2 of pyHAMS: https://github.com/NLRWindSystems/pyHAMS, branch v2") from None
        self.platform, self.which, self.site = platform, list(which), platform.site
        self.omega = OMEGA if omega is None else np.array(omega, float)
        self.headings = np.unique(np.round(headings, 9)) if len(headings) else np.zeros(0)
        self.far = np.concatenate((2 * np.pi / far * np.arange(far), self.headings * DEG)) if far else np.zeros(0)
        self.extend = [[self._reach(i, k) for k in (0, 1)] for i in self.which]
        members = []
        for i, (ends, size) in zip(self.which, self._geometry(platform.x)):
            m = platform.members[i].member
            members.append(pyhams.Member(ends, size, stations=m.s, panel=panel, twist=m.gamma * DEG, lid=True))
        self.body = pyhams.Body(members, union=True)
        self._solver, self._x = pyhams.Solver, None
        self.set(platform.x)

    def _reach(self, i, k):
        """How far to extend an end of a member that lies on others: up to the point closest to the axis of the farthest one."""
        P, a = self.platform, self.platform.members[i].member
        end = a.ends[k]
        out = (a.ends[k] - a.ends[1 - k]) / a.length
        reach = 0.0
        for j in self.which:
            b = P.members[j]
            if j == i or not b.contains(end):
                continue
            start, q = b.member.ends[0], (b.member.ends[1] - b.member.ends[0]) / b.member.length
            across, gap = out - (out @ q) * q, start - end
            if across @ across > 1e-6:
                reach = max(reach, float(across @ gap / (across @ across)))
        return reach

    def _slices(self, i):
        """Where the ends and the sizes of a member are in the design of the platform."""
        at, m = self.platform.slices[i], self.platform.members[i]
        return [slice(at.start + p.start, at.start + p.stop) for p in (m.parts["ends"], m.parts["outer"])]

    def _geometry(self, x):
        out = []
        for i, (first, last) in zip(self.which, self.extend):
            e, s = self._slices(i)
            ends = x[e].reshape(2, 3)
            axis = ends[1] - ends[0]
            q = axis / np.sqrt(np.sum(axis**2))
            size = x[s] if self.platform.members[i].width == 1 else x[s].reshape(-1, 2)
            out.append((ends + np.array([-first * q, last * q]), size))
        return out

    def set(self, x):
        """Solve for a design of the platform."""
        mine = np.concatenate([x[p] for i in self.which for p in self._slices(i)])
        if self._x is not None and np.array_equal(mine, self._x):
            return
        self._x = mine
        for m, (ends, size) in zip(self.body.members, self._geometry(x)):
            m.set(ends, size)
        solver = self._solver(self.body.vertices, lid=self.body.lid, depth=self.site.depth, rho=self.site.rho_water, g=self.site.gravity)
        self.volume, self.solution = solver.volume, solver.solve(self.omega, self.headings * DEG, *([self.far] if len(self.far) else []))
        both = lambda y: 0.5 * (y + np.swapaxes(y, 1, 2))
        self.added_mass, self.damping = both(self.solution.added_mass), both(self.solution.damping)
        self.excitation = self.solution.excitation.conj()

    def interpolation(self, w):
        """Matrices (w, frequency of the solution) for added mass, damping and excitation.  Outside of the range of the solution the added mass stays the
        same, and damping and excitation fall towards high frequencies; there are hardly any waves."""
        s = self.omega
        base = CubicSpline(s, np.eye(len(s)))(np.clip(w, s[0], s[-1]))
        low, high = np.minimum(w / s[0], 1.0), np.minimum(s[-1] / w, 1.0)
        return base, base * (low**2 * high**4)[:, None], base * (high**2)[:, None]

    @property
    def _results(self):
        s = self.solution
        return self.added_mass, self.damping, self.excitation, s.scattering, s.radiation

    def flat(self, weights):
        """Weights of all results, each with a first axis for the functions, as one real array (function, value)."""
        return np.concatenate([y.reshape(len(y), int(np.prod(y.shape[1:]))) for w in weights for y in ((w.real, w.imag) if np.iscomplexobj(w) else (w,))], axis=1)

    def size(self):
        """Number of values in `flat`."""
        return sum(y.size * (1 + np.iscomplexobj(y)) for y in self._results)

    def reverse_flat(self, x, small=1e-7):
        """`reverse` for weights in the order of `flat`.  Only the independent combinations of the functions are solved for, which are few: the moments at all
        heights of a tower, for instance, change with the platform in similar ways."""
        # typical sizes of the results, so that all weights are comparable
        size = np.concatenate([np.broadcast_to(np.abs(y).max(tuple(range(y.ndim - (2 if k < 2 else 0 if k == 3 else 1))), keepdims=True), y.shape).ravel()
                               for k, y in enumerate(self._results) for _ in range(1 + np.iscomplexobj(y)) if y.size])
        size = np.maximum(size, 1e-9 * size.max())
        length = np.linalg.norm(x * size, axis=1)
        out, use = np.zeros((len(x), len(self.platform.x))), length > 0
        if not np.any(use):
            return out
        U, s, V = np.linalg.svd(x[use] * size / length[use, None], full_matrices=False)
        n = np.count_nonzero(s > small * s[0])
        weights, at = [], 0
        V = V[:n] / size
        for y in self._results:
            parts = [V[:, at + k * y.size:at + (k + 1) * y.size].reshape((n,) + y.shape) for k in range(1 + np.iscomplexobj(y))]
            weights.append(parts[0] + 1j * parts[1] if len(parts) == 2 else parts[0])
            at += len(parts) * y.size
        out[use] = (U[:, :n] * s[:n] * length[use, None]) @ self.reverse(*weights)
        self.combinations = n
        return out

    def reverse(self, added_mass, damping, excitation, scattering=None, radiation=None, together=8):
        """Derivatives with respect to the design of the platform for weights (function, frequency, ...) of the solution; those of complex results are for the
        real part of the sum of weights times results.  The scattering and radiation are those of `solution`, which is for the motion exp(-i w t)."""
        out = np.zeros((len(added_mass), len(self.platform.x)))
        both = lambda y: 0.5 * (y + np.swapaxes(y, -1, -2))
        for a in range(0, len(out), together):
            part = slice(a, a + together)
            more = {} if scattering is None or not len(self.far) else dict(scattering=scattering[part].conj(), radiation=radiation[part].conj())
            bars, _ = self.solution.reverse(both(added_mass[part]), both(damping[part]), excitation[part] if len(self.headings) else None, **more)
            for i, (first, last), (by_ends, by_size) in zip(self.which, self.extend, self.body.reverse(bars)):
                e, s = self._slices(i)
                # the extension follows the direction of the axis
                ends = self.platform.x[e].reshape(2, 3)
                axis = ends[1] - ends[0]
                L = np.linalg.norm(axis)
                turn = (np.eye(3) - np.outer(axis, axis) / L**2) / L  # derivative of the direction by the second end
                g = (last * by_ends[:, 1] - first * by_ends[:, 0]) @ turn
                by_ends = by_ends + np.stack([-g, g], 1)
                out[part, e] += by_ends.reshape(-1, 6)
                out[part, s] += by_size.reshape(len(by_size), -1)
        return out
