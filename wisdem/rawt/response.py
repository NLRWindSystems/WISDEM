"""Linear response of a tower with a rotor on top to random and periodic loads, with adjoint derivatives.

The equations of the tower are solved in its own vibration modes, all of them, so that this is not an approximation.  Motions at a few degrees
of freedom cause further forces: aerodynamic damping, gyroscopic moments, the control of the rotor, and the drag of the water.  They are added
afterwards.
"""

import itertools
import warnings

import numpy as np
from scipy.linalg import LinAlgError, eigh

from . import sea, statistics, wind
from .aero import cross_matrix
from .control import Controller


def frequency_grid(low=1.5e-3, fine=1.2, high=5.0, step=1.2e-3, growth=1.02):
    """Frequencies (Hz): even up to `fine`, where the lightly damped modes of towers are, and wider above."""
    f = [low + step * np.arange(int(np.ceil((fine - low) / step)) + 1)]
    x, y = [], f[0][-1]
    while y < high:
        step *= growth
        y += step
        x.append(y)
    return np.concatenate(f + [x])


def trapezoid(f):
    d = np.diff(f)
    return 0.5 * (np.concatenate((d, [0])) + np.concatenate(([0], d)))


class RotorDynamics:
    """Forces at the top of the tower from its motion, with the speed of the rotor and the controller eliminated.

    Rows are frequencies w (rad/s).  `impedance` (n, 6, 6): force that resists the motion of the top.  `transfer` (n, 6, 6): from the
    loads of the wind at the hub to the forces at the top.  With flexible blades (`blades`, see `blades.Bending`) there are also loads on their shapes.
    """

    def __init__(self, turbine, hub_loads, hub, w, free_speed=True, blades=None):
        r, op = turbine.rotor, hub_loads.operation
        s = 1j * w[:, None, None]
        axis = hub_loads.axis
        turns = op.Omega > 0
        J = (r.inertia or 0.0) if turns else 0.0
        if turns and free_speed and not r.inertia:
            raise ValueError("the inertia of the rotor about its shaft is needed: option rotor: {inertia: ...} (kg m^2)")
        # loads at the hub by its velocity, and by changes of speed and pitch
        velocity, speed, pitch, bend = hub_loads.velocity, hub_loads.speed[None], hub_loads.pitch[None], None
        turning = np.zeros((6, 6))  # the wind comes from another direction
        turning[:, 3:] = hub_loads.wind @ cross_matrix([op.U, 0, 0])
        if blades is not None:
            more, bend = blades(w)
            velocity, speed, pitch = velocity + more[:, :, :6] / s, speed + more[:, :, 6], pitch + more[:, :, 7]
        C = -hub @ velocity @ hub.T
        C[..., 3:, 3:] -= cross_matrix(axis) * J * op.Omega * np.pi / 30  # gyroscopic moment: rotation of the top x spin
        # the thrust turns with the nacelle
        F = hub @ hub_loads.mean
        K = np.zeros((6, 6))
        K[:3, 3:] = cross_matrix(F[:3])
        K -= hub @ turning
        self.impedance = s * C + K
        gather = np.broadcast_to(np.eye(6), (len(w), 6, 6)) if bend is None else np.concatenate((np.broadcast_to(np.eye(6), (len(w), 6, 6)), bend), axis=2)
        n = gather.shape[2]
        self.transfer = (hub @ gather).astype(complex)
        self.speed_motion = np.zeros((len(w), 6), complex)  # speed of the rotor per motion of the top, and per load at the hub
        self.speed_load = np.zeros((len(w), n), complex)
        self.pitch = np.zeros(len(w), complex)  # per speed
        self.torque = np.zeros(len(w), complex)
        self.pitch_motion = np.zeros((len(w), 6), complex)  # pitch per motion of the top, apart from that by the speed
        if not (turns and free_speed):
            return
        c = Controller(turbine.control, r, op.Omega * np.pi / 30, np.radians(op.pitch), hub_loads.torque, op.full_load, hub_loads.torque_share)
        self.pitch, self.torque, self.pitch_motion[:, 4] = c(w)
        q = np.concatenate((np.zeros(3), axis))  # torque of a load at the hub
        # by the speed of the rotor
        inertia = np.zeros((len(w), 6), complex)
        inertia[:, 3:] = (1j * w * J)[:, None] * axis
        by_speed = inertia - (speed + self.pitch[:, None] * pitch) @ hub.T  # resisting force at the top
        # the generator turns within the nacelle: its inertia resists changes of speed, but not motions of the tower
        own = 1j * w * (J + r.generator_inertia) - speed @ q - self.pitch * (pitch @ q) + self.torque
        motion = -(w**2 * J)[:, None] * q - 1j * w[:, None] * (q @ velocity @ hub.T) - q @ turning - (pitch @ q)[:, None] * self.pitch_motion
        self.speed_motion, self.speed_load = -motion / own[:, None], q @ gather / own[:, None]
        self.impedance = self.impedance + by_speed[:, :, None] * self.speed_motion[:, None, :] - (pitch @ hub.T)[:, :, None] * self.pitch_motion[:, None, :]
        self.transfer = self.transfer - by_speed[:, :, None] * self.speed_load[:, None, :]


    def outputs(self):
        """Speed (rad/s), pitch (rad) and torque of the generator (Nm) by the motion of the top (w, 3, 6) and by the loads at the hub (w, 3, load)."""
        by = np.stack((np.ones(len(self.pitch)), self.pitch, self.torque), axis=1)[:, :, None]
        motion = by * self.speed_motion[:, None]
        motion[:, 1] += self.pitch_motion
        return motion, by * self.speed_load[:, None]


class MixedDynamics:
    """The rotor of a turbine that changes between two states faster than it moves, as floating turbines do close to rated wind speed.

    The forces by the motion are the average over the time.  The states have their own loads, which are independent of each other, and the last load is the
    change from one to the other.

    parts : [(share of the time, RotorDynamics)], of two states
    force : (6,) at the top, and controlled (speed, pitch, torque): differences between the means of the second state and the first
    """

    def __init__(self, parts, force, controlled):
        n = len(parts[0][1].impedance)
        join = lambda x, last: np.concatenate([np.sqrt(p) * y for (p, _), y in zip(parts, x)] + [np.broadcast_to(np.asarray(last)[:, None], (n, len(last), 1))], axis=2)
        mean = lambda x: sum(p * y for (p, _), y in zip(parts, x))
        self.impedance = mean([r.impedance for _, r in parts])
        self.transfer = join([r.transfer for _, r in parts], force)
        out = [r.outputs() for _, r in parts]
        self._outputs = mean([x for x, _ in out]), join([x for _, x in out], controlled)

    def outputs(self):
        return self._outputs


class Sea:
    """Waves of one condition, for a unit amplitude at frequencies w (rad/s).

    velocity (w, element, wave): of the undisturbed water, in the direction of the wave, averaged over the elements in the water
    """

    def __init__(self, tower, waves, w):
        site, wet = tower.turbine.site, tower.wet
        self.k = sea.wave_number(w, site.depth, site.gravity) if len(waves) else np.zeros(len(w))
        u = sea.element_velocity(w, self.k, tower.z[wet], tower.z[wet + 1], site.depth) if len(waves) and len(wet) else np.zeros((len(w), len(wet)))
        self.velocity = u[:, :, None] * np.ones(len(waves))
        a = np.radians([x.heading for x in waves])
        self.direction = np.array([np.cos(a), np.sin(a)])  # (2, wave)
        self.waves = waves


class Response:
    """Response in one condition.

    Parameters
    ----------
    tower : TowerModel
    case : int
        number of the condition in the tower model
    dynamics : callable
        gives `RotorDynamics` for angular frequencies
    f : (n,) Hz
    hub_spectrum : (n, 6, 6) complex, or None
        spectrum of the loads at the hub
    harmonics : (k, 6) complex and their frequencies (k,) (Hz)
        periodic loads at the hub
    sigma : float
        standard deviation of the wind, for the drag of the tower
    damping : float, or list of (Hz, ratio)
        of the structure, as a fraction of critical damping.  A list gives the ratio for the frequency of the motion, with linear interpolation
    waves : list of rawt.turbine.Waves
        independent of each other

    The loads are those at the hub (6), the wind at the elements above the water, and the elevation of each wave.
    """

    n_slow = 0  # number of slow forces of the waves on a platform
    DIRECTIONS = np.array([[1.0, 0.0], [0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5)]])
    # variances xx, yy and covariance xy of a vector from its variances in these directions
    COVARIANCE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.5, -0.5, 1.0]])

    def __init__(self, tower, case, dynamics, f, hub_spectrum, harmonics, sigma, damping, waves=()):
        self.tower, self.case, self.dynamics, self.damping, self.sigma = tower, case, dynamics, damping, sigma
        lines, at = harmonics
        use = [i for i in range(len(at)) if at[i] > 0]
        self.f = np.concatenate((f, [at[i] for i in use]))
        self.weight = np.concatenate((trapezoid(f), np.ones(len(use))))
        self.w = 2 * np.pi * self.f
        self.complex = 1 + 2j * self.ratio(self.f)  # factor of the stiffness
        self.rotor = dynamics(self.w)
        n, nd, dry = len(f), len(tower.dry), tower.dry
        U, height = tower.U[case], tower.turbine.rotor.hub_height
        self.nh = nh = 6 if hub_spectrum is None else hub_spectrum.shape[1]
        self.first = first = nh + nd + self.n_slow  # number of the loads before those of the waves
        S = np.zeros((len(self.f), first + len(waves), first + len(waves)), complex)
        if hub_spectrum is not None:
            S[:n, :nh, :nh] = hub_spectrum
        if sigma > 0:  # the wind at the elements of the tower; it is taken as independent of that at the rotor
            S[:n, nh:nh + nd, nh:nh + nd] = wind.line_loads(f, 0.5 * (tower.z[dry] + tower.z[dry + 1]) - tower.ground, np.max(U), sigma, height)
        for k, i in enumerate(use):
            S[n + k, :nh, :nh] = 0.5 * np.outer(lines[i], lines[i].conj())
        for k, x in enumerate(waves):
            S[:n, first + k, first + k] = sea.spectrum(f, x)
        if self.n_slow:
            S[:n, nh + nd:first, nh + nd:first] = self.slow_spectrum(f)
        self.S = S
        self.sea = Sea(tower, waves, self.w)
        self.solve()

    def ratio(self, f):
        """Damping ratio of the structure for motion with frequencies f (Hz)."""
        return np.interp(f, *np.transpose(self.damping)) if np.ndim(self.damping) else np.full(np.shape(f), float(self.damping))

    # ---- solution ----
    def solve(self):
        T, w = self.tower, self.w
        a = T.model.matrices(self.case)
        self._KM = a
        free, N = T.free, 6 * (T.n + 1)
        K, M = a.stiffness[np.ix_(free, free)], a.mass_matrix[np.ix_(free, free)]
        # with the stiffness as the norm the slowest modes are accurate, which matters for floating turbines: they are 1e6 times slower than the fastest
        try:
            slow, Phi = eigh(0.5 * (M + M.T), 0.5 * (K + K.T))
        except LinAlgError:
            raise RuntimeError("the tower is not stable under its mean loads") from None
        slow = np.maximum(slow[::-1], 1e-14 * slow[-1])
        lam, Phi = 1 / slow, Phi[:, ::-1] / np.sqrt(slow)
        self.Phi = np.zeros((N, len(free)))
        self.Phi[free] = Phi
        self.frequencies = np.sqrt(lam) / (2 * np.pi)
        self.D = 1 / (lam * self.complex[:, None] - w[:, None] ** 2)
        skew = 0.5 * (a.stiffness - a.stiffness.T)
        top = np.arange(N - 6, N)
        # where motion causes further forces: the top, then x and y at the other nodes
        soil = T.soil_nodes() * T.turbine.site.soil_damping
        used = np.zeros(T.n + 1, bool)
        for e in (T.dry, T.wet):
            used[e] = used[e + 1] = True
        used |= soil > 0
        used[-1] = False
        used[0] &= 0 in free
        nodes = np.flatnonzero(used)
        self.I = np.concatenate((top, 6 * nodes, 6 * nodes + 1, T.more_interface))
        rest = skew.copy()
        rest[np.ix_(self.I, self.I)] = 0
        if np.abs(rest).max() > 1e-9 * np.abs(a.stiffness).max():
            raise RuntimeError("the stiffness matrix is not symmetric away from the top of the tower")
        nI, nw, nd = len(self.I), len(w), len(T.dry)
        place = {int(i): k for k, i in enumerate(self.I)}
        # nodes from elements, in x and y: half of the load goes to each end
        share = np.zeros((2, nI, T.n))
        self._soil = np.zeros((nI, T.n + 1))
        for j in range(2):
            for i in range(T.n + 1):
                k = place.get(6 * i + j)
                if k is not None:
                    share[j, k, max(i - 1, 0):i + 1] = 0.5
                    self._soil[k, i] = 1.0
        self._share = share
        A = np.zeros((nw, nI, nI), complex) + skew[np.ix_(self.I, self.I)]
        A[:, :6, :6] += self.rotor.impedance
        d = (T.drag()[self.case] * T.length)[T.dry]  # drag of the tower
        x, y = share[:, :, T.dry]
        k = np.arange(nI)
        A[:, k, k] += 1j * w[:, None] * (x @ d + 0.5 * y @ d) + 1j * (self._soil @ soil)
        P = np.zeros((nw, nI, self.S.shape[1]), complex)
        P[:, :6, :self.nh] = self.rotor.transfer
        P[:, :, self.nh:self.nh + nd] = x * d
        self.Phi_I = self.Phi[self.I]
        m = self.Phi.shape[1]
        R = (self.D @ (self.Phi_I[:, None, :] * self.Phi_I[None, :, :]).reshape(-1, m).T).reshape(nw, nI, nI)
        self._water_loads(A, P, R)
        self.A, self.P = A, P
        self.N = np.linalg.inv(np.eye(nI) + A @ R)
        self.Y = self.D[:, :, None] * (self.Phi_I.T @ (self.N @ P))  # modal response to unit loads: (w, mode, load)
        self._check()

    def _inertia(self, D, derivative=False):
        """Load per length for a unit acceleration of the water: (w, wet element), and its derivative with respect to the diameters."""
        T, site = self.tower, self.tower.turbine.site
        area, C = site.rho_water * np.pi / 4 * D**2, 1 + T.Ca[T.wet]
        if not T.turbine.monopile.diffraction:
            C = C * np.ones((len(self.w), 1))
            return area * C if not derivative else 2 * area / D * C
        c, dc = sea.diffraction(self.sea.k[:, None] * D / 2, derivative=True)
        return area * C / 2 * c if not derivative else area * C / 2 * (2 * c / D + dc * self.sea.k[:, None] / 2)

    def _water_loads(self, A, P, R):
        """Add the loads of the waves to P, and the linearized drag of the water to A and P."""
        if not len(self.tower.wet):
            return
        T, w, wet, water = self.tower, self.w, self.tower.wet, self.sea
        n, nw, at = len(wet), len(w), slice(self.nh + len(T.dry), None)
        L, D = T.length[wet], T.D[wet]
        W = np.concatenate(self._share[:, :, wet], axis=1)  # nodes from elements: x, then y
        self._W = W
        U = np.zeros((nw, 2 * n, P.shape[2]), complex)  # velocity of the water
        U[:, :, at] = (water.velocity[:, None] * water.direction[:, None, :]).reshape(nw, 2 * n, -1)
        self._U = U
        accelerate = (1j * w[:, None] * self._inertia(D))[:, None, :, None] * U.reshape(nw, 2, n, -1)
        P += W @ (np.tile(L, 2)[:, None] * accelerate.reshape(U.shape))
        # motion without drag, and its change by forces on the elements.  The drag then needs only small matrices
        H = R @ np.linalg.inv(np.eye(len(A[0])) + A @ R)
        s = 1j * w[:, None, None]
        v0, G = U - s * (W.T @ H @ P), s * (W.T @ H @ W) * np.tile(L, 2)
        V0 = v0 @ self.S @ np.conj(np.swapaxes(v0, 1, 2))
        half = 0.5 * T.turbine.site.rho_water * T.Cd[wet] * D
        i, one = np.arange(n), np.eye(2 * n)
        B, C, old = np.zeros((2 * n, 2 * n)), np.zeros((n, 3)), None
        for step in range(200):
            Q = np.linalg.inv(one + G @ B) if step else one[None]
            X = Q @ V0
            total = lambda a, b: self.weight @ np.einsum("wij,wij->wi", X[:, a], np.conj(np.broadcast_to(Q, V0.shape)[:, b]), optimize=True).real
            C = np.stack((total(i, i), total(n + i, n + i), total(i, n + i)), axis=1)
            b = half[:, None] * sea.drag_damping(C)
            if old is not None:
                change = np.abs(b - old).max()
                if change <= 1e-12 * np.abs(b).max():
                    break
                if step > 30:  # slow or no convergence: smaller steps
                    b = 0.5 * (b + old)
            old = b
            B[i, i], B[n + i, n + i], B[i, n + i], B[n + i, i] = b[:, 0], b[:, 1], b[:, 2], b[:, 2]
        else:
            warnings.warn("the drag of the water did not converge")
        self.velocity_covariance, self.drag_iterations = C, step
        LB = np.tile(L, 2)[:, None] * B
        A += s * (W @ LB @ W.T)
        P += W @ LB @ U

    def receptance(self, w):
        """Motion of the top without the rotor at frequencies w (rad/s), which must be among those of the response: by loads on the top (w, 6, 6), and by the
        loads on the tower and by waves (w, 6, load)."""
        at = np.array([np.argmin(np.abs(self.w - x)) for x in w])
        if np.any(np.abs(self.w[at] - w) > 1e-9 * np.abs(w)):
            raise ValueError("no response at these frequencies")
        nI = len(self.I)
        R = (self.D[at] @ (self.Phi_I[:, None, :] * self.Phi_I[None, :, :]).reshape(-1, self.Phi.shape[1]).T).reshape(len(at), nI, nI)
        A = self.A[at].copy()
        A[:, :6, :6] -= self.rotor.impedance[at]
        X = np.linalg.solve(np.eye(nI) + R @ A, np.concatenate((R[:, :, :6], R @ self.P[at][:, :, self.nh:]), axis=2))[:, :6]
        return X[:, :, :6], X[:, :, 6:]

    def _check(self):
        """Warn if the frequencies are too far apart for the resonances."""
        f, n = self.f, np.argmax(np.diff(self.f) <= 0) + 1 if np.any(np.diff(self.f) <= 0) else len(self.f)
        for x in self.frequencies:
            if f[0] < x < f[n - 1] and self.ratio(x) > 0 and np.interp(x, f[: n - 1], np.diff(f[:n])) > 2 * self.ratio(x) * x * 1.01:
                warnings.warn("the frequencies are too far apart for the resonance at {:.3f} Hz".format(x))
                return

    def least_damping(self, slow, further=6):
        """Smallest damping ratio of the slow motions of the turbine with its controller, and its frequency (Hz).  Only the `slow` slowest modes count.

        A negative ratio means that the motion grows.  The response to random loads does not show this: it is finite, but has no meaning.  As in the p-k
        method for flutter, the loads by the motion are those at a real frequency, and an eigenvalue counts where its own frequency is the same.  That is
        exact without damping.  Of the other modes only some further ones take part.
        """
        end = np.sqrt(self.frequencies[slow - 1] * self.frequencies[slow])
        n = np.argmax(np.diff(self.f) <= 0) + 1 if np.any(np.diff(self.f) <= 0) else len(self.f)  # without the harmonics
        n = min(n, int(np.searchsorted(self.f[:n], end)))
        m = min(slow + further, len(self.frequencies))
        Phi, w = self.Phi_I[:, :m], self.w[:n]
        G = Phi.T @ self.A[:n] @ Phi
        k = np.arange(m)
        G[:, k, k] += (2 * np.pi * self.frequencies[:m]) ** 2 * self.complex[:n, None]
        x = np.sqrt(np.linalg.eigvals(G))  # with a positive real part
        near = np.abs(x.real - w[:, None]) <= np.gradient(w)[:, None]
        if n < 2 or not near.any():
            return np.inf, 0.0
        ratio = np.where(near, x.imag / np.abs(x), np.inf)
        i = np.unravel_index(np.argmin(ratio), ratio.shape)
        return ratio[i], self.f[i[0]]

    def _outputs(self, c_modal, direct=None):
        """Transfer functions h (w, output, load) and adjoint vectors y (w, output, mode) for results c^T Phi (w, output, mode)."""
        l = c_modal * self.D[:, None, :]
        y = l - (l @ self.Phi_I.T @ self.N @ self.A) @ self.Phi_I * self.D[:, None, :]
        h = y @ self.Phi_I.T @ self.P
        return (h if direct is None else h + direct), y

    # ---- results ----
    def moments_of(self, h):
        """Spectral moments (4, output) of results with transfer functions h."""
        v = np.einsum("wab,wob->woa", self.S, h.conj(), optimize=True)  # S h^H
        s = np.sum(h * v, axis=2).real
        return np.array([(self.weight * self.f**k) @ s for k in statistics.ORDERS]), s, v

    def _rows(self):
        """Element, and row of its matrices, of the bending moments: about y and x at the lower end."""
        n = self.tower.n
        return np.repeat(np.arange(n), 2), np.tile([4, 3], n)

    def bending(self):
        """Transfer functions and adjoint vectors of the bending moments at the lower end of the elements, y and x in turn."""
        e, row = self._rows()
        K, M = self._KM.element_stiffness[e, row], self._KM.element_mass_matrix[e, row]  # (output, 12)
        at = 6 * e[:, None] + np.arange(12)
        cK, cM = np.einsum("oi,oim->om", K, self.Phi[at]), np.einsum("oi,oim->om", M, self.Phi[at])
        c = cK * self.complex[:, None, None] - self.w[:, None, None] ** 2 * cM
        return self._outputs(c)

    MOTIONS = ("displacement x", "displacement y", "acceleration x", "acceleration y", "rotor speed", "pitch", "torque")

    def motions(self):
        """The same for motions at the top (m, m/s^2) and of the rotor (rad/s, rad, Nm of the generator, on the side of the rotor)."""
        nw, r = len(self.w), self.rotor
        c, d = np.zeros((nw, 7, 6), complex), np.zeros((nw, 7, self.S.shape[1]), complex)
        c[:, [0, 1], [0, 1]] = 1.0
        c[:, [2, 3], [0, 1]] = -self.w[:, None] ** 2
        c[:, 4:], d[:, 4:, :self.nh] = r.outputs()
        return self._outputs(c @ self.Phi_I[:6], d)

    def water(self):
        """The same for the velocity of the water relative to the elements in it, in each of `DIRECTIONS` in turn."""
        n, turn = len(self.tower.wet), self.DIRECTIONS
        to = np.kron(turn, np.eye(n))
        return self._outputs(-1j * self.w[:, None, None] * (to @ self._W.T @ self.Phi_I), to @ self._U)

    # ---- derivatives ----
    def adjoint(self, h, y, v, seeds, bending):
        """Weights of the matrices for derivatives of sum of seeds (4, output) times spectral moments, for each output.

        Yields for each output: weights for gradframe, or nothing if the seeds are 0; the other arguments of `TowerModel.reverse`; and weights
        (wet element, 3) of the linearized drag of the water per length, xx, yy and xy.
        """
        T, w, name = self.tower, self.w, "case{}.".format(self.case)
        q = 2 * self.weight[:, None] * (self.f[:, None] ** np.array(statistics.ORDERS) @ seeds)  # (w, output)
        x = np.einsum("wml,wol->wom", self.Y, v, optimize=True)  # modal response
        e, row = self._rows()
        nd, wet, n = len(T.dry), T.wet, len(T.wet)
        eta = T.turbine.site.soil_damping
        by_tip = T.soil_nodes(derivative=True) if eta else None
        if n:
            U, L = self._U, T.length[wet]
            wave = 1j * w[:, None] * self._inertia(T.D[wet], derivative=True) * L
        for o in range(h.shape[1]):
            if not np.any(seeds[:, o]):
                yield {}, {}, np.zeros((n, 3))
                continue
            qy = q[:, o, None] * y[:, o]
            once, damped = qy.T @ x[:, o], (self.complex[:, None] * qy).T @ x[:, o]
            parts = lambda z, sign: np.concatenate((z.real, sign * z.imag))
            twice = parts(w[:, None] ** 2 * qy, -1).T @ parts(x[:, o], 1)  # the real part
            sym, plain = -damped.real, -once.real
            WK = self.Phi @ (0.5 * (sym + sym.T) + 0.5 * (plain - plain.T)) @ self.Phi.T
            WM = self.Phi @ twice @ self.Phi.T
            weights = {name + "stiffness": WK, name + "mass_matrix": 0.5 * (WM + WM.T)}
            if bending:
                at = 6 * e[o] + np.arange(12)
                qx = ((q[:, o] * self.complex) @ x[:, o]), ((q[:, o] * w**2) @ x[:, o])
                We, Wm = np.zeros((T.n, 12, 12)), np.zeros((T.n, 12, 12))
                We[e[o], row[o]] = self.Phi[at] @ qx[0].real
                Wm[e[o], row[o]] = -self.Phi[at] @ qx[1].real
                weights[name + "element_stiffness"], weights[name + "element_mass_matrix"] = We, Wm
            left, right = y[:, o] @ self.Phi_I.T, x[:, o] @ self.Phi_I.T
            # drag of the tower: damping, and load of the wind
            share_x, share_y = self._share[:, :, T.dry]
            ql = q[:, o, None] * left
            node = np.sum(ql * right * 1j * w[:, None], axis=0).real
            g = np.zeros((T.n_cases, T.n))
            g[self.case, T.dry] = -node @ (share_x + 0.5 * share_y) + np.sum((ql @ share_x) * v[:, o, self.nh:self.nh + nd], axis=0).real
            other = dict(drag=g * T.length)
            if eta:
                other["by_tip"] = float(np.sum(ql * right * -1j * eta, axis=0).real @ self._soil @ by_tip)
            gB = np.zeros((n, 3))
            if n:
                force, water = (ql @ self._W).reshape(-1, 2, n), (U @ v[:, o, :, None])[..., 0].reshape(-1, 2, n)
                other["by_D"] = np.zeros(T.n)
                other["by_D"][wet] = np.einsum("wje,we,wje->e", force, wave, water).real
                relative = water - 1j * w[:, None, None] * (right @ self._W).reshape(-1, 2, n)
                gB = L[:, None] * np.stack([np.sum(force[:, a] * relative[:, a], axis=0) for a in (0, 1)]
                                           + [np.sum(force[:, 0] * relative[:, 1] + force[:, 1] * relative[:, 0], axis=0)], axis=1).real
            yield weights, other, gB

    def reverse(self, items, together=24):
        """Derivatives with respect to the design, and to the linearized drag of the water: a row for each item of `adjoint`."""
        design, water, items = [], [], iter(items)
        while part := list(itertools.islice(items, together)):  # not all at once, because the weights take much memory
            design.append(self.tower.reverse([x[:2] for x in part]))
            water += [np.zeros(3 * len(self.tower.wet)) if x[2] is None else x[2].ravel() for x in part]
        return np.concatenate(design), np.array(water)

    def water_drag_derivatives(self):
        """Derivatives (3 for each wet element, design) of the linearized drag of the water per length, with the design as in `TowerModel.reverse`."""
        T, wet, n = self.tower, self.tower.wet, len(self.tower.wet)
        h, y = self.water()
        m, _, v = self.moments_of(h)
        seeds = np.zeros((4, 3 * n))
        seeds[0] = 1.0
        by_design, by_drag = self.reverse(self.adjoint(h, y, v, seeds, False))
        # variances in the three directions -> covariance matrix of each element
        turn = lambda x: np.einsum("ab,ben->ean", self.COVARIANCE, np.array(x).reshape(3, n, -1)).reshape(3 * n, -1)
        C_x, C_B = turn(by_design), turn(by_drag)
        half = 0.5 * T.turbine.site.rho_water * T.Cd[wet]
        b, J = sea.drag_damping(self.velocity_covariance, derivative=True)
        B_C = np.zeros((3 * n, 3 * n))
        for e in range(n):
            B_C[3 * e:3 * e + 3, 3 * e:3 * e + 3] = half[e] * T.D[wet[e]] * J[e]
        B_x = np.zeros_like(C_x)
        B_x[:, : len(T.outer)] = (half[:, None] * b).ravel()[:, None] * np.repeat(T.P[wet], 3, axis=0)
        return np.linalg.solve(np.eye(3 * n) - B_C @ C_B, B_x + B_C @ C_x)
