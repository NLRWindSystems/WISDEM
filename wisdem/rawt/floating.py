"""Analysis of a floating turbine: a rigid platform with moorings, and the flexible tower on it."""

import itertools
import os
import warnings
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from . import sea, statistics
from .aero import cross_matrix
from .drift import SeaForces, SlowForces
from .fixed import Fixed
from .lines import LineDynamics
from .mooring import MooringLines, rotation
from .panels import PanelMethod
from .platform import Platform, PlatformMember, Strips, buoyancy_stiffness, cross_matrix_of, point_mass
from .response import Response
from .slender import FIELDS, SlenderForces

DEG = np.pi / 180
N_DRAG = MooringLines.N_DRAG
EPS = np.zeros((3, 3, 3))  # EPS[i, a, d] v_a r_d is the cross product of v and r
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1.0
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1.0


def floating_grid(low=5e-4, step=4e-4, middle=0.06, coarse=1.2e-3, fine=1.2, high=5.0, growth=1.02):
    """Frequencies (Hz): closest where the platform moves on its moorings, then as for turbines on land."""
    f = np.concatenate((np.arange(low, middle, step), np.arange(middle, fine, coarse)))
    more, y = [], f[-1]
    while y < high:
        coarse *= growth
        y += coarse
        more.append(y)
    return np.concatenate((f, more))


class FloatingResponse(Response):
    """`Response` of a tower on a platform.  `state` has the parts of `Floating` for this condition."""

    def __init__(self, state, *arguments):
        self.state = state
        self.n_slow = 6 if state["slow"] is not None else 0
        super().__init__(*arguments)

    def slow_spectrum(self, f):
        return self.state["slow"].spectrum(f)

    def _water_loads(self, A, P, R):
        s, T, w = self.state, self.tower, self.w
        place = {int(i): k for k, i in enumerate(self.I)}
        self.foot = foot = np.array([place[i] for i in range(6)])
        To = self.To = np.eye(6)
        To[:3, 3:] = -cross_matrix(-T.model.get("xyz")[0])  # motion of the origin from that of the foot
        ff = np.ix_(range(len(w)), foot, foot)
        A[ff] += To.T @ s["stiffness"] @ To
        if self.n_slow:
            P[:, foot, self.first - 6:self.first] = To.T
        panels = s["panels"]
        if panels is not None:
            self._between = by_a, by_b, by_x = panels.interpolation(w)
            self._heading = [int(np.argmin(np.abs(panels.headings - x.heading))) for x in self.sea.waves]
            a = np.tensordot(by_a, panels.added_mass, 1) - panels.added_mass[0]
            A[ff] += To.T @ (1j * w[:, None, None] * np.tensordot(by_b, panels.damping, 1) - w[:, None, None] ** 2 * a) @ To
            for j, k in enumerate(self._heading):
                P[:, foot, self.first + j] += by_x @ panels.excitation[:, k] @ To
        strips, waves, lines = s["strips"], self.sea.waves, s["more_drag"]
        first, n = self.first, len(strips) + len(lines[0])  # the points of the mooring lines follow the strips
        U = np.zeros((len(w), n, 3, len(waves)), complex)  # velocity of the water along the axes of the strips
        if len(waves):
            coefficient = np.ones((len(w), len(strips)), complex)
            c = s["diffraction"]
            coefficient[:, c] = 0.5 * sea.diffraction(self.sea.k[:, None] * strips.radius[c])
            for j, wave in enumerate(waves):
                site = T.turbine.site
                y = sea.kinematics(w, self.sea.k, strips.r, wave.heading * DEG, site.depth, site.rho_water, site.gravity)
                u, p = y[..., :3], y[..., 3]
                F = 1j * w[:, None, None] * (coefficient[..., None] * np.einsum("nij,wnj->wni", strips.sides, u) + np.einsum("nij,wnj->wni", strips.ends, u))
                F = F + p[..., None] * strips.face
                P[:, foot, first + j] += np.concatenate((F.sum(axis=1), np.cross(strips.r, F).sum(axis=1)), axis=1) @ To
                U[:, :len(strips), :, j] = np.einsum("nai,wni->wna", strips.axes, u)
        # motion of the origin without drag, and its change by forces there
        H = R @ np.linalg.inv(np.eye(len(A[0])) + A @ R)
        Hff = To @ H[ff] @ To.T
        x0 = To @ (H[:, foot] @ P)
        # velocity along the axes from that of the origin
        G = np.concatenate((np.concatenate((strips.axes, np.cross(strips.r[:, None, :], strips.axes)), axis=2), lines[0]))
        iw = 1j * w[:, None, None]
        self.half = half = np.concatenate((strips.drag, lines[1]))
        cross = np.sqrt(half[:, 0] * half[:, 1])
        b, Bs = np.zeros((n, 4)), np.zeros((n, 3, 3))
        # the points of the lines give the velocity for their linearized drag; their forces come from `LineDynamics`, if it is used
        self.lines_at = at_lines = slice(len(strips), len(strips) + len(lines[2]))
        self.dynamics_of_lines = moving = LineDynamics(s["lines_at_rest"], s["position"], w) if s["line_dynamics"] and len(lines[2]) else None
        force = np.ones(n)
        if moving:
            force[at_lines] = 0.0
        dynamic = np.zeros((len(w), 6, 6), complex)
        weight, S = self.weight, self.S
        S_fast = S[:, :first, :first].copy()  # the velocity of the slow motions is small, and is left out
        S_fast[:, first - self.n_slow:, first - self.n_slow:] = 0
        self.S_fast = S_fast
        last = np.inf
        G_flat, U_flat = G.reshape(3 * n, 6).astype(complex), U.reshape(len(w), 3 * n, len(waves))  # all directions of all points together
        for step in range(200):
            Bo = np.einsum("n,nai,nab,nbj->ij", force, G, Bs, G)
            if moving:
                dynamic = moving.stiffness(b[at_lines])
            Fd = (Bs @ G).reshape(3 * n, 6).T.astype(complex) @ U_flat  # Bs is symmetric
            x = x0.copy()
            x[:, :, first:] += Hff @ Fd
            x = np.linalg.solve(np.eye(6) + Hff @ (iw * Bo + dynamic), x)
            # covariance of the relative velocity at each strip
            y = x[:, :, :first]
            Cx = np.einsum("w,wia,wab,wjb->ij", weight * w**2, y, S_fast, y.conj(), optimize=True).real
            C = np.einsum("nai,ij,nbj->nab", G, Cx, G)
            for j in range(len(waves)):
                v = U[..., j] - ((1j * w[:, None] * x[:, :, first + j]) @ G_flat.T).reshape(len(w), n, 3)
                C += np.einsum("w,wna,wnb->nab", weight * S[:, first + j, first + j].real, v, v.conj(), optimize=True).real
            new = np.concatenate((sea.drag_damping(np.stack((C[:, 0, 0], C[:, 1, 1], C[:, 0, 1]), axis=1)), np.sqrt(8 / np.pi * np.maximum(C[:, 2, 2:], 0))), axis=1)
            change = np.abs(new - b).max()
            size = np.abs(new).max()
            # as far as rounding errors allow, for small differences between designs
            if change <= 1e-13 * size or (change <= 1e-10 * size and change > 0.3 * last):
                break
            last = change
            b = 0.5 * (b + new) if step > 30 else new  # slow or no convergence: smaller steps
            Bs[:, 0, 0], Bs[:, 1, 1], Bs[:, 2, 2] = half[:, 0] * b[:, 0], half[:, 1] * b[:, 1], half[:, 2] * b[:, 3]
            Bs[:, 0, 1] = Bs[:, 1, 0] = cross * b[:, 2]
        else:
            warnings.warn("the drag of the water did not converge")
        self.drag_iterations, self.drag, self.velocity_covariance = step, Bo, C
        self.drag_factors, self.strip_drag = b, Bs
        A[ff] += To.T @ (iw * Bo + dynamic) @ To
        P[:, foot, first:] += To.T @ Fd

    def _check(self):
        super()._check()
        self.damping_ratio, f = self.least_damping(6)
        if self.damping_ratio < -1e-4:
            warnings.warn("the platform is unstable with this controller: motion near {:.3f} Hz grows, with a damping ratio of {:.2g}; the results of this case have no meaning".format(f, self.damping_ratio))

    def platform(self):
        """Transfer functions and adjoint vectors of the motions of the platform at the origin (m, rad)."""
        c = self.To @ self.Phi_I[self.foot]
        return self._outputs(np.broadcast_to(c, (len(self.w),) + c.shape).astype(complex))


    # ---- derivatives ----
    def _prepare(self):
        """What the derivatives of all results share."""
        if hasattr(self, "_shared"):
            return self._shared
        s, T, w, strips = self.state, self.tower, self.w, self.state["strips"]
        waves, n, first, site = self.sea.waves, len(strips), self.first, T.turbine.site
        nw, J, lines = len(w), len(waves), s["more_drag"][0]
        still = np.zeros((nw, len(lines), 3))  # the water at the mooring lines
        out = {}
        # velocity of the water and pressure of each wave (wave, w, strip, 4), and their derivatives with respect to the position
        kin = [sea.kinematics(w, self.sea.k, strips.r, x.heading * DEG, site.depth, site.rho_water, site.gravity, derivative=True) for x in waves]
        out["wave"], out["slope"] = [x[0] for x in kin], [x[1] for x in kin]
        c, dc = np.ones((nw, n), complex), np.zeros((nw, n), complex)
        at = s["diffraction"]
        if np.any(at) and J:
            y, dy = sea.diffraction(self.sea.k[:, None] * strips.radius[at], derivative=True)
            c[:, at], dc[:, at] = 0.5 * y, 0.5 * dy * self.sea.k[:, None]
        out["c"], out["dc"] = c, dc
        P = np.concatenate((np.broadcast_to(np.eye(3), (n, 3, 3)), -cross_matrix_of(strips.r)), axis=2)  # motion of a strip from that of the origin
        everywhere = out["P"] = np.concatenate((P, lines))
        h, y = self.platform()
        out["y"] = y
        out["compliance"] = Hc = y @ self.Phi_I[self.foot].T @ self.To.T
        A = self.S_fast @ np.conj(np.swapaxes(h[:, :, :first], 1, 2))  # (w, load, 6)
        out["wind_load"], out["wind_motion"] = A, self.Y[:, :, :first] @ A
        weight, iw = self.weight, 1j * w
        Xw = h[:, :, :first] @ A  # x S x^H
        out["Cx"] = Cx = np.einsum("w,wij->ij", weight * w**2, Xw).real
        out["S"] = S = [self.S[:, first + j, first + j].real for j in range(J)]
        V = out["V"] = [np.concatenate((out["wave"][j][..., :3], still), axis=1) - iw[:, None, None] * np.einsum("nia,wa->wni", everywhere, h[:, :, first + j]) for j in range(J)]
        out["motion"] = Cx + sum(np.einsum("w,wa,wb->ab", weight * w**2 * S[j], h[:, :, first + j], h[:, :, first + j].conj()).real for j in range(J))
        # covariance of the relative velocity in global axes, and its derivative with respect to the position
        C3 = np.einsum("nia,ab,njb->nij", everywhere, Cx, everywhere)
        gamma = np.zeros((n, 3, 3, 3))
        # d(P Cx P^T) / dr: P_i,3+a changes by e_iad dr_d
        gamma += 2 * np.einsum("nia,ab,jbd->nijd", P, Cx[:, 3:], EPS)
        theta = [h[:, 3:, first + j] for j in range(J)]
        for j in range(J):
            v = (weight * S[j])[:, None, None] * V[j].conj()
            C3 += np.einsum("wni,wnj->nij", v, V[j]).real
            slope = out["slope"][j][:, :, :3] - iw[:, None, None, None] * np.einsum("jbd,wb->wjd", EPS, theta[j])[:, None]
            gamma += 2 * np.einsum("wni,wnjd->nijd", v[:, :n], slope, optimize=True).real
        out["C3"], out["gamma"] = C3, gamma
        # change of the covariance (its four values in the axes of each strip) with the linearized drag b
        a, half, P, n = self._axes(), self.half, everywhere, len(everywhere)
        cross = np.sqrt(half[:, 0] * half[:, 1])
        Pa = np.einsum("nki,nia->nka", a, P)  # along the axes
        M = np.zeros((n, 3, 3, n, 3, 3))  # C_n,ij by B_m,kl: 2 Re sum of -i w weight (P_n Hc P_m^T)_ik (V_m S V_n^H)_lj
        g = np.einsum("w,wab,wcd->abcd", -iw * weight * w**2, Hc, Xw, optimize=True).real
        M += np.einsum("nia,mkb,abcd,mlc,njd->nijmkl", Pa, Pa, g, Pa, Pa, optimize=True)
        for j in range(J):
            Va = np.einsum("nki,wni->wnk", a, V[j]).reshape(nw, -1)
            f = -iw * weight * S[j]
            g = np.empty((6, 6, 3 * n, 3 * n))
            for i in range(6):
                for k in range(6):
                    x = (f * Hc[:, i, k])[:, None] * Va
                    g[i, k] = x.real.T @ Va.real + x.imag.T @ Va.imag  # real part of x^T conj(Va)
            M += np.einsum("nia,mkb,abmlnj->nijmkl", Pa, Pa, g.reshape(6, 6, n, 3, n, 3), optimize=True)
        M = M + np.einsum("nijmkl->njimkl", M)
        pick = lambda x: np.stack((x[:, 0, 0], x[:, 1, 1], x[:, 0, 1], x[:, 2, 2]), axis=1)
        M = pick(M)  # (n, 4, m, 3, 3)
        Cb = np.stack((half[:, 0] * M[..., 0, 0], half[:, 1] * M[..., 1, 1], cross * (M[..., 0, 1] + M[..., 1, 0]), half[:, 2] * M[..., 2, 2]), axis=-1).reshape(4 * n, 4 * n)
        if self.dynamics_of_lines:
            by_b, by_x = self.dynamics_of_lines.derivatives()
            m = len(by_b)
            out["lines_by_b"], out["lines_by_x"] = (np.concatenate((y.real, -y.imag), axis=1).reshape(len(y), -1) for y in (by_b, by_x))
            by_b = np.swapaxes(self.dynamics_of_lines.push(np.swapaxes(by_b, 0, 1)), 0, 1)  # (factor, w, 6, 6)
            # change of the motion x by that of the stiffness Z: -Hc dZ x
            left = np.moveaxis(((-weight * w**2)[:, None, None] * Hc) @ by_b, 2, 1).reshape(6 * m, -1)
            change = (left @ Xw.reshape(-1, Xw.shape[2])).real.reshape(m, 6, -1)
            change = np.einsum("nki,pij,nlj->nklp", Pa, change, Pa, optimize=True)
            for j in range(J):
                y = (by_b @ h[:, :, first + j, None])[..., 0]
                y = np.einsum("w,wia,pwa->piw", iw * weight * S[j], Hc, y, optimize=True).reshape(6 * m, nw)
                Va = np.einsum("nki,wni->wnk", a, V[j]).reshape(nw, -1).conj()
                y = -(y @ Va).real.reshape(m, 6, n, 3)
                change -= np.einsum("nki,pinl->nklp", Pa, y, optimize=True)
            change = change + np.swapaxes(change, 1, 2)
            Cb[:, 4 * self.lines_at.start:4 * self.lines_at.stop] = pick(change).reshape(4 * n, m)
        C = pick(self.velocity_covariance)
        f = np.zeros((n, 4, 4))
        f[:, :3, :3] = sea.drag_damping(C[:, :3], derivative=True)[1]
        root = np.sqrt(np.maximum(C[:, 3], 0))
        f[:, 3, 3] = 0.5 * np.sqrt(8 / np.pi) * np.where(root > 0, 1 / np.where(root > 0, root, 1.0), 0.0)
        F = np.zeros((4 * n, 4 * n))
        for i in range(n):
            F[4 * i:4 * i + 4, 4 * i:4 * i + 4] = f[i]
        out["by_drag"] = np.linalg.solve(np.eye(4 * n) - F @ Cb, F)  # weights of b -> weights of C
        self._shared = out
        return out

    def _axes(self):
        """Axes of the strips, and of the points of the mooring lines, whose motion is given along their axes."""
        lines = len(self.state["more_drag"][0])
        return np.concatenate((self.state["strips"].axes, np.broadcast_to(np.eye(3), (lines, 3, 3))))

    def _wave_table(self):
        """For each wave all factors of the motion of a strip in the derivatives of its loads: (w, 25 n), real and minus imaginary parts below each other."""
        z, strips, w, a = self._prepare(), self.state["strips"], self.w, self.state["strips"].axes
        if "table" not in z:
            iw, c = 1j * w[:, None, None], z["c"][..., None]
            z["Bg"] = Bg = np.einsum("nki,nkl,nlj->nij", a, self.strip_drag[:len(strips)], a)
            z["table"] = []
            for y, slope in zip(z["wave"], z["slope"]):
                u, p = y[..., :3], y[..., 3:]
                iu = iw * u
                sides, ends = np.einsum("nij,wnj->wni", strips.sides, iu), np.einsum("nij,wnj->wni", strips.ends, iu)
                force = c * sides + ends + p * strips.face + np.einsum("nij,wnj->wni", Bg, u)
                S = slope[:, :, :3]
                change = iw[..., None] * (c[..., None] * (strips.sides @ S) + strips.ends @ S) + Bg @ S + strips.face[:, :, None] * slope[:, :, 3:]
                x = np.concatenate((u, c * iu, iu, p, force, z["dc"][..., None] * sides, change.reshape(len(w), -1, 9)), axis=2).reshape(len(w), -1)
                z["table"].append(np.concatenate((x.real, -x.imag)))
        return z["table"]

    def _drag_weights(self, motion, sums):
        """Weights (n, 3, 3) of the drag matrices in global axes.  motion: (6, 6), sums: products of the motion of the origin and the velocity (6, n, 3)."""
        P = self._prepare()["P"]
        out = P @ motion @ np.swapaxes(P, 1, 2)
        n = sums.shape[1]
        out[:n] += P[:n] @ np.swapaxes(sums, 0, 1)
        return out

    def adjoint(self, h, y, v, seeds, bending, motions=None):
        """As `Response.adjoint`.  The last item is a dictionary with weights of the change of the mooring stiffness at the origin, of the strips, of the panel
        method, and of the tables of slow forces if they change with the design; and derivatives by the drag of the mooring lines with respect to the mean position and
        the lines.

        motions: (count, w, 6, wave), weights of the motions of the origin by the waves, instead of all other arguments
        """
        T, w, name = self.tower, self.w, "case{}.".format(self.case)
        z = self._prepare()
        strips, everywhere, half, lines = self.state["strips"], self._axes(), self.half, self.state["more_drag"]
        a = strips.axes
        n, nd, J = len(strips), len(T.dry), len(self.sea.waves)
        first, iw = self.first, 1j * w
        n_all, every, b = len(everywhere), z["P"], self.drag_factors
        P = every[:n]
        cross = np.sqrt(half[:, 0] * half[:, 1])
        if motions is None:
            q = 2 * self.weight[:, None] * (self.f[:, None] ** np.array(statistics.ORDERS) @ seeds)
            x = np.einsum("wml,wol->wom", self.Y, v, optimize=True)
        e, row = self._rows()
        to = self.Phi_I[self.foot].T @ self.To.T  # modes -> motion of the origin
        share_x, share_y = self._share[:, :, T.dry]
        table, Bg = self._wave_table(), z["Bg"]
        local = lambda W: np.einsum("nki,nij,nlj->nkl", everywhere, W, everywhere)

        def by_stiffness(Y, X):
            """Weights of the stiffness of the lines, real and imaginary parts."""
            pair = self.dynamics_of_lines.pull(np.swapaxes(Y, 1, 2) @ X)
            return np.concatenate((pair.real, pair.imag)).ravel()

        def with_waves(Y, V, columns=slice(None)):
            """Sums over frequencies and waves of the motion of the origin, for adjoint motions Y (w, r, 6) and loads V (w, r, load), times the table (6, n, 25)."""
            out = 0.0
            for j in range(J):
                t = np.einsum("wra,wr->wa", Y, V[:, :, first + j])
                x = table[j] if columns == slice(None) else table[j].reshape(-1, n, 25)[:, :, columns].reshape(2 * len(w), -1)
                out = out + np.concatenate((t.real, t.imag)).T @ x
            return out.reshape(6, n, -1) if J else np.zeros((6, n, 25))[:, :, columns]

        for o in range(h.shape[1] if motions is None else len(motions)):
            if not np.any(seeds[:, o] if motions is None else motions[o]):
                yield {}, {}, None
                continue
            if motions is None:
                Ys, Xs, Vs = (q[:, o, None] * y[:, o])[:, None], x[:, o][:, None], v[:, o][:, None]
            else:
                Vs = np.zeros((len(w), 6, first + J), complex)
                Vs[:, :, first:] = motions[o]
                Ys, Xs = z["y"], np.swapaxes(self.Y[:, :, first:] @ np.swapaxes(motions[o], 1, 2), 1, 2)
            # weights of the linearized drag b of each strip
            Yo, Xo = Ys @ to, Xs @ to
            D = np.einsum("w,wra,wrb->ab", -iw, Yo, Xo).real
            W = local(self._drag_weights(D, with_waves(Yo, Vs, slice(0, 3))))
            gb = np.stack((half[:, 0] * W[:, 0, 0], half[:, 1] * W[:, 1, 1], cross * (W[:, 0, 1] + W[:, 1, 0]), half[:, 2] * W[:, 2, 2]), axis=1)
            if self.dynamics_of_lines:
                pair = by_stiffness(Yo, Xo)
                gb[self.lines_at] = -(z["lines_by_b"] @ pair).reshape(-1, 4)
            mu = (gb.ravel() @ z["by_drag"]).reshape(n_all, 4)
            L = np.zeros((n_all, 3, 3))  # weights of the covariance of the relative velocity, along the axes and then in global axes
            L[:, 0, 0], L[:, 1, 1], L[:, 2, 2] = mu[:, 0], mu[:, 1], mu[:, 3]
            L[:, 0, 1] = L[:, 1, 0] = 0.5 * mu[:, 2]
            Lg = np.einsum("nki,nkl,nlj->nij", everywhere, L, everywhere)
            by_axes = 2 * np.einsum("nkl,nij,nlj->nki", L[:n], z["C3"][:n], a)
            by_r = np.einsum("nij,nijd->nd", Lg[:n], z["gamma"])
            by_lines = 2 * Lg[n:] @ every[n:] @ z["motion"]
            # that covariance changes with the motion of the origin: six more pairs of adjoint and response
            P6 = np.einsum("nia,nij,njb->ab", every, Lg, every)
            scale = (2 * self.weight * w**2)[:, None, None]
            X6 = scale * (z["wind_motion"] @ P6)
            V6 = np.zeros((len(w), 6, first + J), complex)
            V6[:, :, :first] = np.swapaxes(scale * (z["wind_load"] @ P6), 1, 2)
            for j in range(J):
                V6[:, :, first + j] = (-2 * iw * self.weight * z["S"][j])[:, None] * np.einsum("nia,nij,wnj->wa", every, Lg, z["V"][j].conj(), optimize=True)
            X6 = X6 + self.Y[:, :, first:] @ np.swapaxes(V6[:, :, first:], 1, 2)
            Ys, Xs, Vs = np.concatenate((Ys, z["y"]), axis=1), np.concatenate((Xs, np.swapaxes(X6, 1, 2)), axis=1), np.concatenate((Vs, V6), axis=1)
            # weights of the matrices of the tower
            m = Ys.shape[2]
            Yf, Xf = Ys.reshape(-1, m), Xs.reshape(-1, m)
            many = lambda c: np.repeat(c, Ys.shape[1])[:, None]
            parts = lambda u, sign: np.concatenate((u.real, sign * u.imag))
            product = lambda A: parts(A, -1).T @ parts(Xf, 1)
            plain, sym, twice = -product(Yf), -product(many(self.complex) * Yf), product(many(w**2) * Yf)
            WK = self.Phi @ (0.5 * (sym + sym.T) + 0.5 * (plain - plain.T)) @ self.Phi.T
            WM = self.Phi @ twice @ self.Phi.T
            weights = {name + "stiffness": WK, name + "mass_matrix": 0.5 * (WM + WM.T)}
            if bending:
                at = 6 * e[o] + np.arange(12)
                We, Wm = np.zeros((T.n, 12, 12)), np.zeros((T.n, 12, 12))
                We[e[o], row[o]] = self.Phi[at] @ ((q[:, o] * self.complex) @ x[:, o]).real
                Wm[e[o], row[o]] = -self.Phi[at] @ ((q[:, o] * w**2) @ x[:, o]).real
                weights[name + "element_stiffness"], weights[name + "element_mass_matrix"] = We, Wm
            # drag of the tower in the wind
            left, right = Ys @ self.Phi_I.T, Xs @ self.Phi_I.T
            node = np.einsum("w,wri,wri->i", iw, left, right).real
            g = np.zeros((T.n_cases, T.n))
            g[self.case, T.dry] = -node @ (share_x + 0.5 * share_y) + np.einsum("wre,wre->e", left @ share_x, Vs[:, :, self.nh:self.nh + nd]).real
            # platform
            Yo, Xo = Ys @ to, Xs @ to
            D = np.einsum("w,wra,wrb->ab", -iw, Yo, Xo).real
            sums = with_waves(Yo, Vs)
            W = self._drag_weights(D, sums[:, :, :3])
            by_axes += np.einsum("nkl,nij,nlj->nki", self.strip_drag[:n], (W + np.swapaxes(W, 1, 2))[:n], a)
            if not self.dynamics_of_lines:
                by_lines += self.strip_drag[n:] @ every[n:] @ (D + D.T)
            W = local(W)
            both = W[:, 0, 1] + W[:, 1, 0]
            ratio = np.sqrt(half[:, 1] / np.where(half[:, 0] > 0, half[:, 0], 1.0)), np.sqrt(half[:, 0] / np.where(half[:, 1] > 0, half[:, 1], 1.0))
            by_half = np.stack((b[:, 0] * W[:, 0, 0] + 0.5 * ratio[0] * b[:, 2] * both, b[:, 1] * W[:, 1, 1] + 0.5 * ratio[1] * b[:, 2] * both, b[:, 3] * W[:, 2, 2]), axis=1)
            by_r += np.einsum("nij,njb,iad,nba->nd", Bg, P, EPS, np.broadcast_to((D + D.T)[:, 3:], (n, 6, 3)), optimize=True)
            G = P @ np.swapaxes(sums, 0, 1)  # (strip, 3, 25)
            by_sides, by_ends, by_face, by_radius = G[:, :, 3:6], G[:, :, 6:9], G[:, :, 9], np.einsum("nii->n", G[:, :, 13:16])
            by_r += np.einsum("bnc,dcb->nd", sums[3:, :, 10:13], EPS) + np.einsum("niid->nd", G[:, :, 16:].reshape(n, 3, 3, 3))
            more = dict(stiffness=-np.einsum("wra,wrb->ab", Yo, Xo).real, strips=dict(
                r=by_r, axes=by_axes, drag=by_half[:n], sides=by_sides, ends=by_ends, face=by_face, radius=by_radius))
            m = len(lines[2])
            if self.dynamics_of_lines:
                by_half[n:n + m] = 0.0
            if m:
                points = (np.einsum("nia,niak->nk", by_lines[:m], lines[2]) + np.einsum("ni,nik->nk", by_half[n:n + m], lines[3])).reshape(-1, N_DRAG, 16).sum(axis=1)
                more["lines"] = np.concatenate((points[:, :6].sum(axis=0), points[:, 6:].ravel()))
            if self.dynamics_of_lines:
                pair = by_stiffness(Yo, Xo)
                more["lines"] -= z["lines_by_x"] @ pair
            if self.state["panels"] is not None:
                panels, (by_a, by_b, by_x) = self.state["panels"], self._between
                pair = np.einsum("wra,wrb->wab", Yo, Xo)
                mass = np.tensordot(by_a.T, w[:, None, None] ** 2 * pair.real, 1)
                mass[0] -= np.tensordot(w**2, pair.real, 1)
                force = np.zeros((len(panels.omega), len(panels.headings), 6), complex)
                for j, k in enumerate(self._heading):
                    force[:, k] += by_x.T @ np.einsum("wra,wr->wa", Yo, Vs[:, :, first + j])
                more["panels"] = mass, np.tensordot(by_b.T, w[:, None, None] * pair.imag, 1), force
            if self.n_slow and self.state["slow"].sources:
                more["tables"] = self.state["slow"].reverse_spectrum(self.f, 0.5 * q[:, o], h[:, o, first - 6:first])
            yield weights, dict(drag=g * T.length), more


class Floating(Fixed):
    """Response of a floating turbine in its load cases.

    The platform is rigid.  Its loads in waves come from strip theory unless `panels` is given: Morison's equation, the pressure on the ends of the members, and the correction of
    MacCamy and Fuchs for members with the option `diffraction`.  Drag is linearized with the motion in all waves and wind.  The moorings are elastic catenaries
    with drag but without inertia, linearized at the mean position.  The mean position includes large offsets on the moorings, and the drift by waves if `slow_forces`
    is given.  Close to rated wind the turbine changes between torque and pitch control faster than the
    platform moves: the loads are those of both states, and the forces by the motion their average, see `response.MixedDynamics`.

    Parameters are those of `Fixed`, and

    damping : float
        of the tower, as a fraction of critical damping.  It does not act on the slow motions of the platform, below 0.07 Hz
    spacing : float
        largest length (m) of strips of the members
    panels : bool or list of str
        members with loads from the panel method (needs pyHAMS 2) instead of strip theory, and with strips only for the drag.  True: those with this flag in the
        input, or all if none has it; or the first letters of their names.  By default only strips are used
    panel_settings : dict
        arguments of `rawt.panels.PanelMethod`: panel, omega
    slow_forces : bool, str or rawt.drift.SlowForces
        forces of second order by the differences of the frequencies of waves.  True: from `rawt.slender` and the panel method, which must have all members in
        the water; the motions in them are those around the mean position without drift.  Or a file in the format of WAMIT (.12d, .10d) made for this platform,
        or a table, which do not change with the design

    line_drag : bool
        drag of the mooring lines, with the coefficients `transverse_drag` and `tangential_drag` of their types; see `MooringLines.drag`
    line_dynamics : bool
        mass of the mooring lines and waves along them, see `rawt.lines`, for lines with drag.  Without it the lines pass through positions of equilibrium

    Ballast without a density is sea water, of the amount that keeps the platform at its draft: `fill` is the filled fraction of its space.
    """

    supports = ("floating",)
    splits = False
    no_derivatives = ("platform_max", "tension_std", "tension_max")
    n_frequencies = 8  # six of the platform, and two of the tower

    def __init__(self, turbine, damping=0.01, frequencies=None, spacing=2.5, panels=False, panel_settings=None, slow_forces=None, line_drag=True, line_dynamics=True, **options):
        self._line_drag, self._line_dynamics = line_drag, line_dynamics
        self._slow, self._seas = None if slow_forces is False else slow_forces, None
        self.copies = 2 if self._slow is True else 1  # the second one without drift
        self.spacing, self._panel_names, self._panel_settings = spacing, panels, panel_settings or {}
        damping = damping if np.ndim(damping) else [(0.07, 0.0), (0.15, damping)]
        if frequencies is None:
            frequencies = floating_grid()
        super().__init__(turbine, damping=damping, frequencies=frequencies, **options)

    def _attach(self):
        t = self.turbine
        if np.linalg.norm(t.tower.ends[0, :2]) > 1e-6:
            warnings.warn("the tower does not stand at the origin")
        self.lines = MooringLines(t) if t.mooring else None
        self.fill = None
        self.members = t.part("platform")
        if any(b[2] is None for m in self.members for b in m.ballast):
            self._trim()
        which = self._panel_members()
        self.platform = Platform(t, self.spacing, self.members, only_drag=which)
        headings = [w.heading for c in t.cases for w in c.waves]
        settings = self._panel_settings
        if self._slow is True:
            if set(which) != {i for i, m in enumerate(self.members) if m.ends[:, 2].min() < 0}:
                raise ValueError("slow_forces=True needs panels=True, for all members in the water")
            self.body = Platform(t, self.spacing, self.members, check=False)  # with all loads on the strips
            settings = dict(far=32) | settings
        self.panels = PanelMethod(self.platform, which, headings, **settings) if which else None
        self.tower.more_interface = np.arange(2, 6)  # together with x and y, all motions of the foot
        self.diffraction = np.concatenate([np.full(n, m.member.diffraction and m.member.circular) for n, m in zip(self.platform.counts, self.platform.members)])
        self.balance()

    def _slow_forces(self, q):
        """The slow forces of the waves in a load case, or None."""
        if self._slow is None or not self.turbine.cases[q].waves:
            return None
        if self._seas is None:
            self._seas = {}
            if isinstance(self._slow, (str, os.PathLike)):
                site = self.turbine.site
                self._slow = SlowForces.read(self._slow, site.rho_water, site.gravity)
        if q not in self._seas:
            waves = self.turbine.cases[q].waves
            self._seas[q] = SeaForces([self._slow] * len(waves), waves)
        return self._seas[q]

    def _slender_forces(self, q):
        """The slow forces in a load case, from the response without drift."""
        waves, P, site = self.turbine.cases[q].waves, self.panels, self.turbine.site
        r = self._base[q] = self._case(q, copy=1)
        number = self.tower.n_cases // 2 + q
        self._rigid = np.zeros((6 * (self.tower.n + 1), 6))  # motion of the nodes from that of the origin
        for i, x in enumerate(self.tower.model.get("xyz")):
            self._rigid[6 * i:6 * i + 6] = np.block([[np.eye(3), -cross_matrix(x)], [np.zeros((3, 3)), np.eye(3)]])
        mass = self._rigid.T @ self.tower.model.matrices(number).mass_matrix @ self._rigid - self.platform.added_mass - P.added_mass[0]
        n = len(self.f)
        self._sample = np.array([np.interp(P.omega, 2 * np.pi * self.f, e) for e in np.eye(n)]).T
        motions = np.tensordot(self._sample, r.platform()[0][:n, :, r.first:], 1)
        k = sea.wave_number(P.omega, site.depth, site.gravity)
        x = 2 * k * site.depth
        factor = 0.25 * site.rho_water * site.gravity * (1 + x / np.sinh(np.minimum(x, 700.0))) / k
        sources = []
        for j, wave in enumerate(waves):
            i, at = self._directions(wave)
            sources.append(SlenderForces(P.omega, wave.heading * DEG, site, self.body.strips, self.body.water_lines(), motions[:, :, j], mass, P.added_mass[0], self.body.added_mass,
                                         P.solution.scattering[:, i, at], P.solution.radiation[:, at], P.far[at], factor))
        return SeaForces([SlowForces(P.omega, [wave.heading], x.table[:, :, None]) for x, wave in zip(sources, waves)], waves, sources)

    def _directions(self, wave):
        """Number of a wave in the headings of the panel method, and numbers of the directions far away that belong to it."""
        P = self.panels
        i, n = int(np.argmin(np.abs(P.headings - wave.heading))), len(P.far) - len(P.headings)
        return i, np.append(np.arange(n), n + i)

    def _panel_members(self):
        chosen = self._panel_names
        if not chosen:
            return []
        wet = [i for i, m in enumerate(self.members) if m.ends[:, 2].min() < 0]
        if chosen is True:
            return [i for i in wet if self.members[i].panels] or wet
        chosen = [chosen] if isinstance(chosen, str) else list(chosen)
        for x in chosen:
            if not any(self.members[i].name.startswith(x) for i in wet):
                raise ValueError("no member in the water has a name that starts with {}".format(x))
        return [i for i in wet if self.members[i].name.startswith(tuple(chosen))]

    def _trim(self):
        """Fill all spaces for variable ballast with sea water to the same fraction of their height, so that the platform keeps its draft."""
        t, site = self.turbine, self.turbine.site

        def members(fill):
            return [replace(m, ballast=[(a, a + fill * (b - a), site.rho_water) if rho is None else (a, b, rho) for a, b, rho in m.ballast]) for m in self.members]

        x = self.tower.model.get("point_mass")
        above = self.tower.model.mass - x[-1, 0]
        pull = self.lines.force(np.zeros(6))[2] / site.gravity if self.lines else 0.0
        P = Platform(t, self.spacing, self.members, check=False)
        need = lambda fill: sum(PlatformMember(m, site).mass() for m in members(fill)) + above - pull - site.rho_water * P.volume[0]
        low, high = need(1e-9), need(1.0)
        if low > 0 or high < 0:
            raise ValueError("the platform does not float at its draft with any amount of variable ballast: it is {:.0f} t too {}".format(
                abs(low if low > 0 else high) / 1e3, "heavy" if low > 0 else "light"))
        self.fill = brentq(need, 1e-9, 1.0, xtol=1e-13)
        self.members = members(self.fill)

    def balance(self):
        """Find the mean position in each condition."""
        T, P, site = self.tower, self.platform, self.turbine.site
        at = T.model.get("xyz")[0]
        x = T.model.get("point_mass")
        x[-1] = point_mass(P.moments)
        x[-1, 1:4] -= at
        T.model.set("point_mass", x)
        still, self._need, self._positions = np.zeros(6), None, None
        K0 = self.lines.stiffness(still) if self.lines else np.zeros((6, 6))
        self.K0 = K0 = 0.5 * (K0 + K0.T)
        K = P.buoyancy_stiffness() + K0 + (0.0 if self.turbine.platform_stiffness is None else self.turbine.platform_stiffness)
        x = T.model.get("node_matrix")
        x[-1, 3:39], x[-1, 39:] = K.ravel(), (P.added_mass + (self.panels.added_mass[0] if self.panels else 0.0)).ravel()
        T.model.set("node_matrix", x)
        up = site.rho_water * site.gravity * P.volume
        fixed = np.array([0, 0, up[0], up[2], -up[1], 0])
        self.mean, self.states, self._base = [None] * T.n_cases, [None] * T.n_cases, {}
        if self.lines:
            self.lines.keep_start = False
        for q in np.roll(np.arange(T.n_cases), T.n_cases // 2).tolist() if self._slow is True else range(T.n_cases):
            if self._slow is not True:
                slow = self._slow_forces(q)
            elif q < T.n_cases // 2 and self.turbine.cases[q].waves:  # after its copy without drift
                slow = self._slender_forces(q)
            else:
                slow = None
            drift = slow.mean if slow else np.zeros(6)
            Y = np.zeros(6)
            for _ in range(50):
                F = fixed + drift + (self.lines.force(Y) + K0 @ Y if self.lines else 0.0)
                for name, value in (("arm_force", F[:3]), ("node_force", F[3:])):
                    name = "case{}.{}".format(q, name)
                    x = T.model.get(name)
                    x[0, 3:] = value
                    T.model.set(name, x)
                u = T.model.static(q).disp[0]
                X = np.concatenate((u[:3] + (rotation(u[3:]) - np.eye(3)) @ -at, u[3:]))
                Km = self.lines.stiffness(Y) if self.lines else K0
                if np.abs(X - Y).max() < 1e-9:
                    break
                # flexibility at the origin
                S = T.model.matrices(q).stiffness
                To = np.eye(6)
                To[:3, 3:] = -cross_matrix(-at)
                load = np.zeros((len(S), 6))
                load[:6] = To.T
                S = To @ np.linalg.solve(S, load)[:6]
                step = np.linalg.solve(np.eye(6) - S @ (K0 - Km), X - Y)
                Y = Y + step * min(1.0, 30.0 / max(np.abs(step[:3]).max(), 1e-9), 0.2 / max(np.abs(step[3:]).max(), 1e-9))
            else:
                raise RuntimeError("no mean position found for load case {}".format(q))
            if abs(X[2]) > 0.5 and q == 0:
                warnings.warn("the platform rests {:.2f} m from its position in the input; its loads in waves are those of the input".format(X[2]))
            self.mean[q] = X
            self.states[q] = dict(stiffness=Km - K0, strips=P.strips, diffraction=self.diffraction, panels=self.panels, slow=slow, more_drag=self._more_drag(X), position=X, lines_at_rest=self.lines, line_dynamics=self._line_dynamics)
        if self.lines:
            self.lines.keep_start = True

    def _more_drag(self, X):
        """Points of the mooring lines for drag, see `MooringLines.drag`, and the drag of the platform by its own velocity as six more points."""
        motion, half, by_motion, by_half = np.zeros((0, 3, 6)), np.zeros((0, 3)), np.zeros((0, 3, 6, 16)), np.zeros((0, 3, 16))
        if self._line_drag and self.lines and np.any(self.lines.drag_coefficients):
            motion, half, by_motion, by_half = self.lines.drag(X, derivative=True)
        own = self.turbine.platform_drag
        if own is not None:
            x, y = np.zeros((6, 3, 6)), np.zeros((6, 3))
            x[range(6), 2, range(6)], y[:, 2] = 1.0, own
            motion, half = np.concatenate((motion, x)), np.concatenate((half, y))
        return motion, half, by_motion, by_half

    # ---- design and derivatives ----
    @property
    def design(self):
        """The design by name: that of the tower, see `Fixed.design`; for each member of the platform its `ends`, `outer` sizes, wall thickness `t` and `ballast`
        (filled height as a fraction of the length, and density, for each ballast), after the name of the member; and for all lines of the mooring
        `mooring_anchor` (x, y, z of the first, then of the second, ...), `mooring_fairlead`, `mooring_length`, `mooring_mass_density` (kg/m in air),
        `mooring_diameter` and `mooring_stiffness` (EA).  All are vectors."""
        return self._split(self._x())

    def _x(self):
        T = self.tower
        return np.concatenate((T.outer, T.t, T.nacelle, self.platform.x, self.lines.x if self.lines else []))

    def _size(self):
        return len(self._x())

    def _later(self):
        """The weights of all results of the panel method."""
        return self.panels.size() if self.panels else 0

    def _finish(self, J):
        if not self.panels:
            return J
        n, at = self._size(), 2 * len(self.tower.outer) + 10
        rows = np.concatenate([x.reshape(-1, x.shape[-1]) for x in J.values()])
        by_platform = self.panels.reverse_flat(rows[:, n:])
        more = np.zeros((len(rows), n))
        more[:, at:at + by_platform.shape[1]] = by_platform
        rows = rows[:, :n] + (more if self.fill is None else self._by_fill(more))
        ends = np.cumsum([0] + [x[..., 0].size for x in J.values()])
        return {k: rows[a:b].reshape(x.shape[:-1] + (n,)) for (k, x), a, b in zip(J.items(), ends[:-1], ends[1:])}

    @property
    def _index(self):
        """Position in the design of the values of each input."""
        if self._positions is None:
            n = 2 * len(self.tower.outer) + 10
            out = self.tower.split(np.arange(n))
            for m, at in zip(self.platform.members, self.platform.slices):
                for k, p in m.parts.items():
                    if p.stop > p.start:
                        out[m.member.name + "_" + k] = n + at.start + np.arange(p.start, p.stop)
            if self.lines:
                x = n + len(self.platform.x) + np.arange(len(self.lines.x)).reshape(-1, 10)
                for k, columns in (("anchor", [0, 1, 2]), ("fairlead", [3, 4, 5]), ("length", [6]), ("mass_density", [7]), ("diameter", [8]), ("stiffness", [9])):
                    out["mooring_" + k] = x[:, columns].ravel()
            self._positions = out
        return self._positions

    def _split(self, x):
        return {k: x[..., i] for k, i in self._index.items()}

    def set(self, **values):
        """Change the design, with the names of `design`.  The height of variable ballast follows from the rest."""
        now = self._x()
        unknown = set(values) - set(self._index)
        if unknown:
            raise ValueError("unknown inputs: {}".format(", ".join(sorted(unknown))))
        for k, v in values.items():
            if v is not None:
                now[self._index[k]] = np.ravel(v)
        T, n = self.tower, len(self.tower.outer)
        T.set(now[:n], now[n:2 * n], now[2 * n:2 * n + 10])
        p = 2 * n + 10 + len(self.platform.x)
        if self.lines:
            self.lines.set(now[p:])
        x = now[2 * n + 10:p]
        if self.fill is not None:
            x = self._refill(x)
        self.platform.set(x)
        if self._slow is True:
            self.body.set(x)
        if self.panels:
            self.panels.set(self.platform.x)
        self.balance()
        self._result = None

    def _spaces(self):
        """Position in the design of the platform of the height of each variable ballast, and the height (fraction of the length) of its space."""
        out = []
        for m, given, at in zip(self.platform.members, self.turbine.part("platform"), self.platform.slices):
            for i, (a, b, rho) in enumerate(given.ballast):
                if rho is None:
                    out.append((at.start + m.parts["ballast"].start + 2 * i, b - a))
        return np.array([i for i, _ in out]), np.array([h for _, h in out])

    def _missing(self):
        """Mass of everything minus the displaced water and the pull of the moorings."""
        x = self.tower.model.get("point_mass")
        site = self.turbine.site
        pull = self.lines.force(np.zeros(6))[2] / site.gravity if self.lines else 0.0
        return self.tower.model.mass - x[-1, 0] + self.platform.mass - pull - site.rho_water * self.platform.volume[0]

    def _refill(self, x):
        at, height = self._spaces()
        P = self.platform

        def need(fill):
            x[at] = fill * height
            P.set(x)
            return self._missing()

        if need(1e-9) > 0 or need(1.0) < 0:
            raise ValueError("the platform does not float at its draft with any amount of variable ballast")
        self.fill = brentq(need, 1e-9, 1.0, xtol=1e-14)
        x[at] = self.fill * height
        return x

    def _by_state(self, q):
        """Derivatives of the forces of the moorings with respect to the position and to the lines."""
        s = self.states[q]
        if "lines" not in s:
            L, Y, still, h = self.lines, self.mean[q], np.zeros(6), 1e-30
            n = len(L.x)
            step = lambda f: f.imag / h
            F_Y, K_Y = np.zeros((6, 6)), np.zeros((36, 6))
            for i in range(6):
                X = Y + 1j * h * np.eye(6)[i]
                F_Y[:, i], K_Y[:, i] = step(L.force(X)), step(L.stiffness(X)).ravel()
            F_x, K_x, K0_x = np.zeros((6, n)), np.zeros((36, n)), np.zeros((36, n))
            for i in range(n):
                x = L.x + 1j * h * np.eye(n)[i]
                K0 = step(L.stiffness(still + 0j, x))
                F_x[:, i], K_x[:, i], K0_x[:, i] = step(L.force(Y + 0j, x)), step(L.stiffness(Y + 0j, x)).ravel(), 0.5 * (K0 + K0.T).ravel()
            s["lines"] = F_Y, K_Y, F_x, K_x, K0_x
        return s["lines"]

    def _with_slender(self, q, tables, F):
        """Items as those of `Response.adjoint` for the load case without drift: from weights of the tables of slow forces, a list for each result, and weights
        (count, 6) of the mean force."""
        slow, base, P, count = self.states[q]["slow"], self._base[q], self.panels, len(F)
        motions = np.zeros((count, len(base.w), 6, len(slow.waves)), complex)
        total = dict(own=np.zeros((count, 6, 6)), panels=np.zeros((count, 6, 6)), mass=np.zeros((count, 6, 6)))
        scattering, radiation = (np.zeros((count,) + y.shape, complex) for y in (P.solution.scattering, P.solution.radiation))
        for j, (source, table, wave) in enumerate(zip(slow.sources, slow.forces, slow.waves)):
            weights = table.reverse_mean(F, wave).astype(complex)
            for k, x in enumerate(tables):
                if x is not None:
                    weights[k] += x[j]
            g = source.reverse(weights)
            i, at = self._directions(wave)
            motions[:, :len(self.f), :, j] = np.einsum("aw,cai->cwi", self._sample, g.pop("motion"))
            scattering[:, :, i, at] += g.pop("scattering")
            radiation[:, :, at] += g.pop("radiation")
            for k, x in g.items():
                total[k] = total[k] + x if k in total else x
        on_platform = self.body.reverse(added_mass=total["own"], strips={k: total[k] for k in FIELDS}) + self.body.reverse_water_lines(total["lines"])
        name = "case{}.mass_matrix".format(q + self.tower.n_cases // 2)
        for k, (weights, other, more) in enumerate(base.adjoint(None, None, None, None, False, motions)):
            if more is None:  # nothing depends on the slow forces
                yield weights, other, more
                continue
            W = 0.5 * (total["mass"][k] + total["mass"][k].T)
            more["panels"][0][0] += total["panels"][k]
            weights[name] = weights[name] + self._rigid @ W @ self._rigid.T
            yield weights, other, dict(more, added_mass=-W, far=(scattering[k], radiation[k]), platform=on_platform[k])

    def _rows(self, q, items, direct=None, response=None):
        """As `Fixed._rows`, for the responses of `run`.  direct: (item, 6 + number of values of the lines), further derivatives with respect to the mean position and to the lines."""
        T, P, X = self.tower, self.platform, self.mean[q]
        at = T.model.get("xyz")[0]
        case = "case{}.".format(q)
        # the mean position follows from the displacement of the foot
        def position(u):
            return np.concatenate((u[:3] + (rotation(u[3:]) - np.eye(3)) @ -at, u[3:]))

        u = T.model.static(q).disp[0]
        J = np.array([position(u + 1e-30j * e).imag / 1e-30 for e in np.eye(6)]).T
        place = []
        for i in range(6):
            w = np.zeros((T.n + 1, 6))
            w[0] = J[i]
            place.append(({case + "disp": w}, {}, None))
        names = ("point_mass", "node_matrix", case + "arm_force", case + "node_force")
        tower, raw, extra = [], {k: [] for k in names}, []
        items = iter(items)
        count = 0
        while part := list(itertools.islice(items, 24)):
            count += len(part)
            extra += [x[2] for x in part]
            rows, g = T.reverse([x[:2] for x in part], names)
            tower.append(rows)
            for k in names:
                raw[k].append(g[k])
        rows, g = T.reverse([x[:2] for x in place], names)
        tower.append(rows)
        pick = lambda g: (g["point_mass"][:, -1], g["node_matrix"][:, -1, 3:39], g["node_matrix"][:, -1, 39:],
                          np.concatenate((g[case + "arm_force"][:, 0, 3:], g[case + "node_force"][:, 0, 3:]), axis=1))
        mass, K, M, F = (np.concatenate(x) for x in zip(*([pick({k: np.concatenate(v) for k, v in raw.items()})] if count else []), pick(g)))
        rows = np.concatenate(tower)
        dK = np.array([np.zeros(36) if x is None else x["stiffness"].ravel() for x in extra] + 6 * [np.zeros(36)])
        n_lines = len(self.lines.x) if self.lines else 0
        by_lines = np.zeros((count + 6, n_lines))
        K0 = self.K0
        by_Y = F @ K0
        if self.lines:
            F_Y, K_Y, F_x, K_x, K0_x = self._by_state(q)
            by_Y = by_Y + F @ F_Y + dK @ K_Y
            by_lines = F @ F_x + dK @ K_x + (K - dK + (F[:, :, None] * X).reshape(-1, 36)) @ K0_x
        for i, x in enumerate(extra):
            if x is not None and "lines" in x:
                by_Y[i] += x["lines"][:6]
                by_lines[i] += x["lines"][6:]
        if direct is not None:
            by_Y[:count] += direct[:, :6]
            by_lines[:count] += direct[:, 6:]
        # implicit: the position X changes the forces, which change X
        S = by_Y[:count] @ np.linalg.inv(np.eye(6) - by_Y[count:])
        rows, mass, K, M, F, by_lines = (x[:count] + S @ x[count:] for x in (rows, mass, K, M, F, by_lines))
        # the drift is a force too, and the slow forces change with the response without drift
        slow = self.states[q]["slow"]
        by_slow = 0.0
        if slow is not None and slow.sources:
            tables = [None if x is None else x["tables"] for x in extra]
            by_slow = np.concatenate([self._rows(q + T.n_cases // 2, self._with_slender(q, tables[i:i + 24], F[i:i + 24])) for i in range(0, count, 24)])
        M = M + np.array([np.zeros(36) if x is None or "added_mass" not in x else x["added_mass"].ravel() for x in extra]).reshape(M.shape)
        # platform
        site = self.turbine.site
        slope = np.array([point_mass(P.moments + 1e-30j * e.reshape(4, 4)).imag / 1e-30 for e in np.eye(16)]).T
        by_moments = (mass @ slope).reshape(-1, 4, 4)
        B = np.array([buoyancy_stiffness(e[:4], e[4:], site).ravel() for e in np.eye(10)]).T
        by_water = K @ B
        g = site.rho_water * site.gravity
        by_water[:, 0] += g * F[:, 2]
        by_water[:, 2] += g * F[:, 3]
        by_water[:, 1] -= g * F[:, 4]
        strips = None
        if any(x is not None for x in extra):
            shape = Strips.fields
            strips = {k: np.array([np.zeros((len(P.strips),) + shape[k]) if x is None else x["strips"][k] for x in extra]) for k in next(x for x in extra if x is not None)["strips"]}
        by_platform = P.reverse(moments=by_moments, volume=by_water[:, :4], plane=by_water[:, 4:], added_mass=M.reshape(-1, 6, 6), strips=strips)
        if self.panels:
            a, b, x = (np.zeros((count,) + y.shape, y.dtype) for y in (self.panels.added_mass, self.panels.damping, self.panels.excitation))
            for i, e in enumerate(extra):
                if e is not None:
                    a[i], b[i], x[i] = e["panels"]
            a[:, 0] += M.reshape(-1, 6, 6)
            far = [np.zeros((count,) + y.shape, complex) for y in (self.panels.solution.scattering, self.panels.solution.radiation)]
            for i, e in enumerate(extra):
                if e is not None and "far" in e:
                    (far[0][i], far[1][i]), by_platform[i] = e["far"], by_platform[i] + e["platform"]
            by_slow = by_slow + np.hstack((np.zeros((count, self._size())), self.panels.flat((a, b, x, *far))))
        rows = np.concatenate((rows, by_platform, by_lines), axis=1)
        rows = rows if self.fill is None else self._by_fill(rows)
        return by_slow + np.hstack((rows, np.zeros((count, self._later()))))

    def _by_fill(self, rows):
        """Add the change of the variable ballast, which keeps the draft."""
        at, height, need = self._fill_derivatives()
        by_fill = rows[:, 2 * len(self.tower.outer) + 10 + at] @ height
        rows = rows - np.outer(by_fill, need)
        rows[:, 2 * len(self.tower.outer) + 10 + at] = 0.0
        return rows

    def _fill_derivatives(self):
        """Position and height of the spaces, see `_spaces`, and derivatives of the filled fraction, with the opposite sign."""
        n, site = 2 * len(self.tower.outer) + 10, self.turbine.site
        if self._need is None:
            at, height = self._spaces()
            e = np.zeros((4, 4))
            e[3, 3] = 1.0
            need = np.zeros(self._size())
            need[:n] = self.tower.reverse([({"mass": 1.0}, {})])[0]
            need[n:n + len(self.platform.x)] = self.platform.reverse(moments=e, volume=np.array([-site.rho_water, 0, 0, 0]))
            if self.lines:
                step = lambda i: self.lines.force(np.zeros(6) + 0j, self.lines.x + 1e-30j * np.eye(len(self.lines.x))[i])[2].imag / 1e-30
                need[n + len(self.platform.x):] = [-step(i) / site.gravity for i in range(len(self.lines.x))]
            slope = need[n + at] @ height
            need[n + at] = 0.0  # these heights are not inputs any more
            self._need = at, height, need / slope
        return self._need

    def _more_derivatives(self, name, q, J, r):
        if name == "platform_mean":
            J[q] = self._rows(q, [({}, {}, None)] * 6, np.hstack((np.eye(6), np.zeros((6, len(self.lines.x) if self.lines else 0)))))
        elif name == "tension_mean":
            L, Y, n = self.lines, self.mean[q], len(self.lines.x)
            d = [L.tensions(Y + 1e-30j * e, L.x + 0j).imag / 1e-30 for e in np.eye(6)] + [L.tensions(Y + 0j, L.x + 1e-30j * e).imag / 1e-30 for e in np.eye(n)]
            J[q] = self._rows(q, [({}, {}, None)] * len(L.names), np.array(d).T)
        elif name == "fill":
            J[q, :self._size()] = -self._fill_derivatives()[2]
        elif name == "platform_std":
            h, y = r.platform()
            m, s, v = r.moments_of(h)
            seeds = np.zeros_like(m)
            std = np.sqrt(np.maximum(m[0], 0))
            seeds[0] = np.where(std > 1e-12, 0.5 / np.where(std > 1e-12, std, 1.0), 0.0)
            J[q] = self._rows(q, r.adjoint(h, y, v, seeds, False))
        else:
            return False
        return True

    def _response(self, q, *arguments):
        return FloatingResponse(self.states[q], *arguments)

    def _tension(self, q, r, motion):
        """Change of the tension (w, line, source) at the fairleads, for the motion of the platform.  Without `line_dynamics` the lines pass through positions of equilibrium."""
        if r.dynamics_of_lines:
            return r.dynamics_of_lines.tension(motion)
        out = []
        for i in range(len(self.lines.names)):
            K, along = self.lines.at_fairlead(i, self.mean[q])
            out.append(np.einsum("m,wms->ws", along @ K @ self.lines.fairlead_motion(i, self.mean[q]), motion))
        return np.stack(out, axis=1)

    def _more_results(self, q, r):
        out = {}
        h = r.platform()[0]
        for name, mean, transfer in (("platform", self.mean[q], h),) + ((("tension", self.lines.tensions(self.mean[q]), self._tension(q, r, h)),) if self.lines else ()):
            m, spectrum, _ = r.moments_of(transfer)
            setattr(r, name + "_spectrum", spectrum)
            std = np.sqrt(np.maximum(m[0], 0))
            out |= {name + "_mean": mean, name + "_std": std, name + "_max": np.abs(mean) + std * statistics.peak_factor(m, self.duration)}
        return out

    def run(self, keep=True):
        """Results of `Fixed.run`, and those of the platform at the origin: surge, sway, heave (m), roll, pitch, yaw (rad) for each case.

        - platform_mean, platform_std, and platform_max: the expected largest size during `duration`
        - tension_mean, tension_std, tension_max: at the fairlead of each mooring line (N), (case, line).  There are no derivatives of tension_std and of the largest values
        - fill: filled fraction of the space for variable ballast, the same in all cases
        """
        if self._result is not None:
            return self._result
        res = super().run(keep)
        res |= {k: np.array([x[k] for x in self._more]) for k in self._more[0]}
        if self.fill is not None:
            res["fill"] = np.full(len(self.operations), self.fill)
        return res
