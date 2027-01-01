"""Small motions of mooring lines about their equilibrium: what the platform feels of their mass, drag and waves along them.

Each line is a chain of straight elements with masses at the nodes, about the catenary of `mooring.MooringLines`.  Nodes on the sea floor move without
friction along it, but not up and down; to first order this also holds for the point where the line touches down.  The elements have internal damping as in
MoorDyn (`BA/-zeta` of -1): half of critical damping for a mass between two of them.  It matters only for vibrations along the line, above 1 Hz, which hardly
have other damping.
"""

import numpy as np
from scipy.sparse import csr_matrix

from .aero import cross_matrix
from .mooring import MooringLines

N_POINTS = MooringLines.N_DRAG
STEP = 1e-30
# the drag matrix of a node along its axes, (across, sideways, along), from the four factors b of `sea.drag_damping`
FACTORS = np.zeros((4, 3, 3))
FACTORS[0, 0, 0] = FACTORS[1, 1, 1] = FACTORS[2, 0, 1] = FACTORS[2, 1, 0] = FACTORS[3, 2, 2] = 1.0


def coarse_grid(top):
    """Angular frequencies for the lines: they are damped, so that these are enough.  The first one is 0."""
    f = np.concatenate((np.arange(0, 0.2, 0.0025), np.arange(0.2, 1.0, 0.005), np.arange(1.0, 3.0, 0.02), np.geomspace(3.0, 8.0, 40)))
    return 2 * np.pi * f[: np.searchsorted(f, top / (2 * np.pi)) + 1]


class LineDynamics:
    """Dynamic stiffness of all lines at the origin of the platform, beyond the static one.

    Parameters
    ----------
    lines : MooringLines
    X : (6,)
        mean position of the platform
    w : array_like
        angular frequencies (rad/s) of the results
    laid, hanging : int
        number of elements on the sea floor, and above it
    """

    def __init__(self, lines, X, w, laid=10, hanging=24):
        self.lines, self.X, self.laid, self.hanging = lines, np.asarray(X, float), laid, hanging
        self.w = coarse_grid(np.max(w))
        at = np.minimum(np.searchsorted(self.w, w, side="right") - 1, len(self.w) - 2)
        part = np.clip((w - self.w[at]) / (self.w[at + 1] - self.w[at]), 0, 1)
        self.to = np.zeros((len(w), len(self.w)))  # interpolation
        self.to[np.arange(len(w)), at], self.to[np.arange(len(w)), at + 1] = 1 - part, part
        self._push = csr_matrix(self.to)
        self._pull = self._push.T.tocsr()
        # drag at the nodes from that at the points of `MooringLines.drag`; on the sea floor it is that of the lowest point
        points = 0.5 * (1 + np.polynomial.legendre.leggauss(N_POINTS)[0])
        self.count = len(lines.names)
        self.parts = [self._line(i, lines.x, self.X) for i in range(self.count)]
        self.from_points = []
        for p in self.parts:
            n = len(p["mass"])
            place = np.concatenate((np.zeros(n - hanging - 1), np.linspace(0, 1, hanging + 1)))
            self.from_points.append(np.array([np.interp(place, points, e) for e in np.eye(N_POINTS)]).T)

    def _line(self, i, x, X):
        """Matrices of the elements and nodes, along the line in its vertical plane, sideways, and up; and the motion of the fairlead by that of the platform."""
        d, site = x[10 * i:10 * i + 10], self.lines.site
        F, arm, (H, V), S, e, span = self.lines._line(i, x, X)
        L, density, D, EA = d[6:10]
        water = site.rho_water * np.pi / 4 * D**2
        weight = (density - water) * site.gravity
        rests = np.real(V) < np.real(weight * L)
        hangs = V / weight if rests else L
        n = self.hanging
        length = hangs / n * np.ones(n)
        up = V - weight * hangs * (1 - np.arange(n + 1) / n)
        middle = 0.5 * (up[1:] + up[:-1])
        if rests:
            length = np.concatenate(((L - hangs) / self.laid * np.ones(self.laid), length))
            up, middle = (np.concatenate((np.zeros(self.laid), y)) for y in (up, middle))

        def axes(V):
            T = np.sqrt(H**2 + V**2)
            a = np.zeros((len(V), 3, 3), np.result_type(T, V))
            a[:, 0, 0], a[:, 0, 2], a[:, 1, 1], a[:, 2, 0], a[:, 2, 2] = -V / T, H / T, 1.0, H / T, V / T
            return a, T

        a, T = axes(middle)
        stiffness = np.stack((T / length, T / length, EA / length), axis=1)
        k = np.einsum("nki,nk,nkj->nij", a, stiffness, a)
        inner = np.sqrt(EA * density) * np.einsum("ni,nj->nij", a[:, 2], a[:, 2])
        a, _ = axes(up)
        share = np.concatenate((0.5 * length, [0.0])) + np.concatenate(([0.0], 0.5 * length))
        across, along = self.lines.added_mass[i]
        mass = np.einsum("nki,nk,nkj->nij", a, share[:, None] * np.array([density + across * water, density + across * water, density + along * water]), a)
        across, along = self.lines.drag_coefficients[i]
        half = 0.5 * site.rho_water * D * share[:, None] * np.array([across, across, np.pi * along])
        turn = np.zeros((3, 3), e.dtype)
        turn[0, :2], turn[1, 0], turn[1, 1], turn[2, 2] = e, -e[1], e[0], 1.0
        root = np.sqrt(half)
        return dict(stiffness=k, inner=inner, mass=mass, drag=root[:, :, None] * a, fairlead=turn @ np.hstack((np.eye(3), -cross_matrix(arm))), rests=rests)

    def _solve(self, i, b):
        """Stiffness (w, 3, 3) at the fairlead, and motion (w, node, 3, 3) of the nodes by that of the fairlead."""
        p, w = self.parts[i], self.w[:, None, None]
        k, n = p["stiffness"] + 1j * w[:, None] * p["inner"], len(p["stiffness"])  # (w, element, 3, 3)
        c = np.einsum("nki,nkl,nlj->nij", p["drag"], np.einsum("nq,qkl->nkl", self.from_points[i] @ b[i], FACTORS), p["drag"])
        floor = np.zeros((n + 1, 3, 3))
        if p["rests"]:
            floor[: self.laid + 1, 2, 2] = 1e3 * p["stiffness"][self.laid].max()
        D = lambda j: 1j * w * c[j] - w**2 * p["mass"][j] + floor[j] + (k[:, j - 1] if j else 0) + (k[:, j] if j < n else 0)
        inverse, below = [None], 0.0
        for j in range(1, n):  # from the anchor
            inverse.append(np.linalg.inv(D(j) - below))
            below = k[:, j] @ inverse[j] @ k[:, j]
        U = np.zeros((len(self.w), n + 1, 3, 3), complex)
        U[:, n] = np.eye(3)
        for j in range(n - 1, 0, -1):
            U[:, j] = inverse[j] @ (k[:, j] @ U[:, j + 1])
        return D(n) - below, U

    def _full(self, Z):
        """From the coarse to all frequencies, without the static part."""
        return self.push(Z - Z[:1].real)

    def push(self, y):
        """From the coarse frequencies (coarse w, ...) to all of them."""
        return (self._push @ y.reshape(len(y), -1)).reshape((len(self.to),) + y.shape[1:])

    def pull(self, y):
        """Transpose of the interpolation: weights (w, ...) of all frequencies to those of the coarse ones."""
        return (self._pull @ y.reshape(len(y), -1)).reshape((len(self.w),) + y.shape[1:])

    def stiffness(self, b):
        """Dynamic minus static stiffness (w, 6, 6), for the factors b (point, 4) of the linearized drag."""
        b = np.reshape(b, (self.count, N_POINTS, 4))
        self.solution = [self._solve(i, b) for i in range(self.count)]
        self.b = b
        return self._full(sum(p["fairlead"].T @ Z @ p["fairlead"] for p, (Z, _) in zip(self.parts, self.solution)))

    def tension(self, motion):
        """Change of the tension at the fairlead of each line (w, line, source), for the motion (w, 6, source) of the platform at its origin, with the factors of the
        last `stiffness`."""
        out = []
        for i, (p, (Z, _)) in enumerate(zip(self.parts, self.solution)):
            still, along = self.lines.at_fairlead(i, self.X)
            out.append(np.einsum("wb,bm,wms->ws", along @ still + np.einsum("a,wab->wb", along, self._full(Z)), p["fairlead"], motion, optimize=True))
        return np.stack(out, axis=1)

    def derivatives(self):
        """Derivatives of the last `stiffness` at the coarse frequencies: by the factors b, (point * 4, w, 6, 6), and by the position X and the lines, (6 + 10 count, w, 6, 6)."""
        by_b = np.zeros((self.count, N_POINTS, 4, len(self.w), 6, 6), complex)
        by_x = np.zeros((6 + 10 * self.count, len(self.w), 6, 6), complex)
        iw = 1j * self.w[:, None, None]
        turned = lambda U: np.swapaxes(U, -1, -2)
        for i, (p, (Z, U)) in enumerate(zip(self.parts, self.solution)):
            G, B = p["fairlead"], np.einsum("nq,qkl->nkl", self.from_points[i] @ self.b[i], FACTORS)
            along = p["drag"] @ U @ G  # (w, node, 3, 6)
            for q, f in enumerate(FACTORS):
                node = np.einsum("wnka,kl,wnlb->nwab", along, f, along, optimize=True)
                by_b[i, :, q] = iw * np.tensordot(self.from_points[i].T, node, 1)
            stretch = U[:, 1:] - U[:, :-1]
            stretch[:, 0] = U[:, 1]  # the anchor does not move
            for j in range(16):
                X, x = self.X.astype(complex), self.lines.x.astype(complex)
                if j < 6:
                    X[j] += 1j * STEP
                else:
                    x[10 * i + j - 6] += 1j * STEP
                d = {k: np.imag(y) / STEP for k, y in self._line(i, x, X).items()}
                dZ = np.einsum("wnka,nkl,wnlb->wab", stretch, d["stiffness"], stretch, optimize=True)
                dZ = dZ + iw * np.einsum("wnka,nkl,wnlb->wab", stretch, d["inner"], stretch, optimize=True)
                drag = np.einsum("nki,nkl,nlj->nij", d["drag"], B, p["drag"])
                dZ = dZ + iw * np.einsum("wnka,nkl,wnlb->wab", U, drag + turned(drag), U, optimize=True)
                dZ = dZ - self.w[:, None, None] ** 2 * np.einsum("wnka,nkl,wnlb->wab", U, d["mass"], U, optimize=True)
                side = d["fairlead"].T @ Z @ G
                by_x[j if j < 6 else 10 * i + j] += G.T @ dZ @ G + side + turned(side)
        out = by_b.reshape(-1, len(self.w), 6, 6), by_x
        return tuple(y - y[:, :1].real for y in out)
