"""Mode identification, mode-shape polynomials and tracking.

The approach follows the ideas in pyBModes (Apache-2.0): directional alignment of
repeated pairs, kinetic-energy participation, a torsion gate, one-to-one naming of
platform modes and removal of root rigid motion before fitting.  Here energies use
the full mass matrix, and rigid-body modes are recognised by where their strain
energy sits (supports or beam), so arbitrary frames are handled the same way.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from . import _core

RIGID = ("surge", "sway", "heave", "roll", "pitch", "yaw")
_PERM = np.array(list(permutations(range(6))))
# Largest share of torsion in the kinetic energy of a bending mode.  An offset of the top mass gives the second side-side
# modes of large towers a share of about 0.1, so that a smaller limit would skip them.
TORSION_GATE = 0.30
FIT_GATE = 0.09


class PolynomialFit:
    """rms is relative to the peak of the shape.  tip_ratio is tip/peak motion: when it is
    small, a fit normalised to unit tip motion has large, sensitive coefficients."""

    def __init__(self, mode, coeffs, rms, cond, tip_ratio, J):
        self.mode, self.coeffs, self.rms, self.cond = int(mode), coeffs, rms, cond
        self.tip_ratio, self._J = tip_ratio, J


class Modes:
    """Lowest modes, mass-normalised.

    freq      Hz (negative means an unstable mode)
    shapes    (n_modes, n_nodes, 6) in global axes
    labels    'FA1', 'SS1', 'torsion1', 'axial1' or a rigid-body name such as 'surge'
    purity    energy fraction supporting the label
    energy    kinetic-energy fractions along dir1, dir2, axis (translation, then rotation)
    """

    def __init__(self, model, case, st, info, names=("FA", "SS", "torsion", "axial")):
        k = st.n_requested
        self.model, self.case = model, case
        lam = np.array(st.lam[:k])
        self.eigenvalues = lam
        self.freq = np.sign(lam) * np.sqrt(np.abs(lam)) / (2 * np.pi)
        self.shapes = np.array(st.phi[:, :k]).T.reshape(k, -1, 6)
        self.left_shapes = np.array(st.psi[:, :k]).T.reshape(k, -1, 6)
        self.residual, self.count_ok = np.array(st.residual[:k]), st.count_ok
        self.group, self.n_complex = np.array(st.group[:k]), st.n_complex
        self.energy, self.elastic = np.array(info.energy[:k]), np.array(info.elastic[:k])
        self._rigid = np.array(info.rigid[:k])
        self.names = names
        self._identify()

    def _identify(self):
        e = self.energy
        fam = np.c_[e[:, 0] + e[:, 4], e[:, 1] + e[:, 3], e[:, 5], e[:, 2]]
        self.family_energy = fam
        self.labels, self.purity = [""] * len(fam), fam.max(1)
        self.family = fam.argmax(1)
        rigid = np.flatnonzero(self.elastic < 0.5)[:6]
        self.is_rigid = np.zeros(len(fam), bool)
        self.is_rigid[rigid] = True
        if len(rigid):  # best one-to-one match of modes to rigid-body motions
            s = self._rigid[rigid]
            best = _PERM[np.argmax(s[np.arange(len(rigid)), _PERM[:, :len(rigid)]].sum(1))]
            for i, m in enumerate(rigid):
                self.purity[m] = s[i, best[i]]
                self.labels[m] = RIGID[best[i]] if s[i, best[i]] > 0.5 else "rigid"
        count = [0] * 4
        for m in range(len(fam)):
            if not self.is_rigid[m]:
                f = self.family[m]
                count[f] += 1
                self.labels[m] = f"{self.names[f]}{count[f]}"

    def __getitem__(self, label):
        """Index of the mode with this label."""
        return self.labels.index(label)

    def __contains__(self, label):
        return label in self.labels

    def __repr__(self):
        rows = [f"{i:3d} {f:12.6f} Hz  {n:10s} purity {p:.3f}"
                for i, (f, n, p) in enumerate(zip(self.freq, self.labels, self.purity))]
        return "\n".join(rows)

    # -- polynomials -----------------------------------------------------------
    def _line(self, nodes):
        nodes = np.arange(self.model.n_nodes) if nodes is None else np.asarray(nodes, int)
        z = self.model.get("xyz")[nodes] @ self._axes()[2]
        if np.any(np.diff(z.real) <= 0):
            raise ValueError("nodes must be ordered along the axis; pass the member's node list")
        return nodes, z

    def _axes(self):
        a = self.model.axis / np.linalg.norm(self.model.axis)
        d = self.model.dir1 - (self.model.dir1 @ a) * a
        d /= np.linalg.norm(d)
        return np.array([d, np.cross(a, d), a])

    def polynomial(self, mode, nodes=None, direction=None):
        """Fit sum_{k=2..6} c_k s^k (coefficients sum to one) to the bending shape.

        Rigid motion of the first node is removed first.  direction is 0 (dir1),
        1 (dir2) or 2 (rotation about the axis, relative to the first node); by default
        the mode's own family.  Twist starts with a slope, which these powers do not
        have, so that fits of torsion modes are rough.
        """
        mode = self[mode] if isinstance(mode, str) else mode
        nodes, z = self._line(nodes)
        ax = self._axes()
        direction = min(self.family[mode], 2) if direction is None else direction
        twist = direction == 2
        d, a = ax[direction], ax[2]
        u = self.shapes[mode, nodes]
        rot = np.cross(a, d)  # (theta x a).d = theta.(a x d)
        h, H = z - z[0], z[-1] - z[0]
        slope = u[0, 3:] @ rot  # zero for twist
        part = slice(3, 6) if twist else slice(0, 3)
        y = u[:, part] @ d - u[0, part] @ d - slope * h
        f = _core.fit_polynomial(np.real(h / H), np.real(y))
        c = np.array(f.c)
        if np.iscomplexobj(h) or np.iscomplexobj(y):  # the least-squares solution in complex numbers
            s, k = h / H, np.arange(2, 6)
            A, b = s[:, None] ** k - s[:, None] ** 6, y / y[-1] - s**6
            c = np.linalg.solve(A.T @ A, A.T @ b)
            c = np.append(c, 1 - c.sum())
            c = np.array(f.c) + 1j * c.imag

        def total(dphi, dxyz):  # dphi (nN*6, k), dxyz (nN*3, k)
            dp = dphi.reshape(self.model.n_nodes, 6, -1)[nodes]
            dz = np.einsum("j,ijk->ik", a, dxyz.reshape(self.model.n_nodes, 3, -1)[nodes])
            dh = dz - dz[0]
            dt = np.einsum("j,ijk->ik", d, dp[:, part])
            dy = dt - dt[0] - np.outer(h, rot @ dp[0, 3:]) - slope * dh
            return f.dc_dy @ dy + f.dc_ds @ (dh / H - np.outer(h, dh[-1]) / H**2)

        tip = abs(y[-1]) / np.abs(y).max()
        return PolynomialFit(mode, c, f.rms * tip, f.cond, tip, total)

    def polynomial_jacobian(self, fit, wrt=None, shapes_jac=None):
        """Derivatives of the fitted coefficients, {input: (5, size)}."""
        wrt = list(self.model.inputs) if wrt is None else [wrt] if isinstance(wrt, str) else list(wrt)
        J = shapes_jac or self.model.jacobian("shapes", wrt)
        n = self.model.n_nodes * 6
        out = {}
        for w in wrt:
            dphi = J["shapes", w][fit.mode * n:(fit.mode + 1) * n]
            dxyz = np.eye(3 * self.model.n_nodes) if w == "xyz" else np.zeros((3 * self.model.n_nodes, dphi.shape[1]))
            out[w] = fit._J(dphi, dxyz)
        return out

    def fits(self, family, count, nodes=None, supports=False, strict=True):
        """Polynomials of the lowest modes of a family: 0 or 1 for bending along dir1 or dir2, 2 for torsion.

        Modes that a polynomial describes badly, and then bending modes with much torsion, are only taken if there are
        not enough others.  supports=True also takes modes with most of their strain energy in the supports, for
        foundations in soft soil; they are left out by default because they are the rigid-body modes of floating
        structures.  With strict=False the list may be shorter than count.
        """
        good, poor, mixed = [], [], []
        for m in np.flatnonzero((self.family == family) & (supports | ~self.is_rigid)):
            fit = self.polynomial(m, nodes, family)
            if family < 2 and self.family_energy[m, 2] >= TORSION_GATE:
                mixed.append(fit)
            else:
                (good if fit.rms <= FIT_GATE else poor).append(fit)
            if len(good) == count:
                break
        chosen = sorted((good + poor + mixed)[:count], key=lambda f: f.mode)
        if strict and len(chosen) < count:
            raise ValueError(f"only {len(chosen)} usable {self.names[family]} modes found; request more modes")
        return chosen

    def elastodyn(self, kind="tower", nodes=None, supports=False):
        """Polynomial fits keyed by ElastoDyn parameter name."""
        if kind == "tower":
            fa, ss = self.fits(0, 2, nodes, supports), self.fits(1, 2, nodes, supports)
            return {"TwFAM1Sh": fa[0], "TwFAM2Sh": fa[1], "TwSSM1Sh": ss[0], "TwSSM2Sh": ss[1]}
        if kind == "blade":
            fl, ed = self.fits(0, 2, nodes, supports), self.fits(1, 1, nodes, supports)
            return {"BldFl1Sh": fl[0], "BldFl2Sh": fl[1], "BldEdgSh": ed[0]}
        raise ValueError("kind must be 'tower' or 'blade'")


def mac(a: Modes, b: Modes):
    """Mass-weighted modal assurance criterion between two sets of modes."""
    M = a.model._m.mass_matrix()
    A, B = a.shapes.real.reshape(len(a.freq), -1), b.shapes.real.reshape(len(b.freq), -1)
    MB = (M @ B.T)
    return (A @ MB) ** 2 / np.outer(np.einsum("ij,ij->i", A, (M @ A.T).T), np.einsum("ij,ji->i", B, MB))


def track_modes(previous: Modes, current: Modes):
    """order[i] = index in `current` of the mode that continues previous mode i."""
    m = mac(previous, current).copy()
    order, score = np.full(len(previous.freq), -1), np.zeros(len(previous.freq))
    for _ in range(min(m.shape)):
        i, j = np.unravel_index(np.argmax(m), m.shape)
        order[i], score[i] = j, m[i, j]
        m[i, :], m[:, j] = -1, -1
    return order, score
