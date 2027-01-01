"""Shear center and torsional stiffness of sections with several cells, from the shear flow in their walls.

PreComp places its shear center at the center of the axial stiffness of the shell, and takes the shell as a single cell for the
torsion.  The first is wrong by up to half a meter for large blades, because webs and a closed nose move the shear center toward
the nose, and the second leaves out the webs and what they do for a soft trailing edge.  Both matter for the twist of a blade.

Here the walls are the segments of PreComp, thin and closed at the nose and the trailing edge.  A section that turns by one radian
per meter and is free to warp has the shear flow

    q = g (u_b - u_a + 2 A),    with g = shear stiffness times thickness / width of a segment,

where u is the warping at the ends a and b of the segment, and A the area that it sweeps around the origin.  Equilibrium at all
nodes gives u.  The torsional stiffness is the moment of the flow, and the shear center the axis of rotation for which the warping
has no resultant force and moments with the axial stiffness.

Shear forces make the axial stress change along the blade.  With the change of curvature that belongs to the forces, this gives the
loads F on the nodes, and the shear flow that carries them is q = g (u_b - u_a) with K u = F, where K is the matrix for the torsion.
Work F^T u then gives the shear compliance of the section, and its inverse the shear stiffness.
"""

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

STEP = 1e-30
SHEAR_OUTPUTS = ("GJ_cells", "x_shear", "y_shear")
# Shear stiffness for forces toward the suction side and the trailing edge, and the coupling of both
SHEAR_STIFFNESS = ("GA_flap", "GA_edge", "GA_flap_edge")


def _add(index, values, n):
    """Sums of values with the same index"""
    if np.iscomplexobj(values):
        return np.bincount(index, values.real, n) + 1j * np.bincount(index, values.imag, n)
    return np.bincount(index, values, n)


def length_in_middle(w, loss):
    """Length of segments at a depth where they have lost the length `loss`.  To first order this is w - loss, but it stays positive
    for the short segments of a nose that has a smaller radius than the depth."""
    x = loss / w
    return w * np.where(x.real > 0.0, 1.0 / (1.0 + np.where(x.real > 0.0, x, 0.0)), 1.0 - x)


def _segments(y, z, w, th, loss, shift, lam, side, shell):
    """Properties of the segments: shear stiffness g, twice the swept area, axial stiffness and its center, length along y and z,
    the warping at the center of the axial stiffness with respect to that of the outer surface, as mean and change along the segment,
    and where the axial stiffness is along the segment: its center as distance from the middle, and its length, both over w.

    Segments lead from a to b against y and th, as in PreComp.  The warping of the nodes is that of the outer surface, where the
    segments meet.  Normals of the wall stay normal, so that the warping changes through the thickness.

    loss and shift are zero in PreComp, see corrections.py: the length that shell segments lose per depth below the outer surface,
    and for webs the thickness of the skins at both ends and the distance of the middle of the web from that between the outer
    surfaces.
    """
    A0, A1, B, T = lam[0], lam[1], lam[13], lam[14]
    sin, cos = np.sin(th), np.cos(th)
    hy, hz = -w * cos, -w * sin
    a, b = np.where(shell, -side * sin, -0.5), np.where(shell, side * cos, 0.0)  # from the surface to the plies, as in PreComp
    twice = y * hz - z * hy + np.where(shell, T, 0.0) * (a * hz - b * hy)  # at the middle of the wall
    ny, nz = a * A1 / A0, b * A1 / A0
    # Length in the middle of the wall for the shear, and that of the plies for the axial stiffness.  The shear of the webs also has
    # to pass through the thickness of the skins, which are soft in this direction, so that webs keep their full length for it.
    middle = np.where(shell, length_in_middle(w, 0.5 * loss * T), w)
    web = w - loss
    part = np.where(shell, 1.0, np.where(web.real > 0.0, web, 0.0) / w)
    e = np.where(shell, w * A0 - loss * A1, part * w * A0)
    return B / middle, twice, e, y + ny, z + nz + shift, hy, hz, z * ny - y * nz, hz * ny - hy * nz, shift / w, part


def _sums(e, y, z, hy, hz, u, du):
    """Contributions of the segments to the resultants of the axial stiffness, alone and with the warping"""
    return np.stack((
        e, e * y, e * z, e * (y * y + hy * hy / 12.0), e * (z * z + hz * hz / 12.0), e * (y * z + hy * hz / 12.0),
        e * u, e * (u * y + du * hy / 12.0), e * (u * z + du * hz / 12.0),
    ))  # fmt: skip


def _center(S):
    """Shear center from the sums of each section: distances toward the suction side and the trailing edge"""
    E, Ey, Ez, Eyy, Ezz, Eyz, Eu, Euy, Euz = S
    yy, zz, yz = Eyy - Ey * Ey / E, Ezz - Ez * Ez / E, Eyz - Ey * Ez / E
    uy, uz = Euy - Eu * Ey / E, Euz - Eu * Ez / E
    det = yy * zz - yz * yz
    return np.stack(((zz * uy - yz * uz) / det, (yy * uz - yz * uy) / det))


def _bending_work(g, e, y, z, hy, hz, place, part, u):
    """Contributions of the segments to the sums for `_stiffness`, for the warping u from shear forces: array[2, 2, segments] with
    the warping of the ends a and b for each force"""
    slope = u[:, 1] - u[:, 0]
    mean = 0.5 * (u[:, 0] + u[:, 1]) + place * slope
    hy, hz = hy * part, hz * part
    c, h = (y, z), (hy * part, hz * part)
    return np.stack(
        [e, e * y, e * z, e * (y * y + hy * hy / 12.0), e * (z * z + hz * hz / 12.0), e * (y * z + hy * hz / 12.0)]
        + [e * (c[i] * mean[j] + h[i] * slope[j] / 12.0) for i, j in ((0, 0), (1, 1), (0, 1), (1, 0))]
        + [e * mean[0], e * mean[1]]
        + [g * slope[i] * slope[j] for i, j in ((0, 0), (1, 1), (0, 1))]
    )  # fmt: skip


def _stiffness(S):
    """Shear stiffness toward the suction side and the trailing edge, and the coupling of both.

    The loads are those of unit changes of the curvature, I for the bending stiffness about the tension center.  The work is written
    so that its derivatives do not depend on those of the warping: 2 F^T u - u^T K u.
    """
    E, Ey, Ez, Eyy, Ezz, Eyz, Pyy, Pzz, Pyz, Pzy, Qy, Qz, Wyy, Wzz, Wyz = S
    y, z = Ey / E, Ez / E
    Iyy, Izz, Iyz = Eyy - Ey * y, Ezz - Ez * z, Eyz - Ey * z
    Cyy, Czz = 2.0 * (Pyy - y * Qy) - Wyy, 2.0 * (Pzz - z * Qz) - Wzz
    Cyz = Pyz - y * Qz + Pzy - z * Qy - Wyz
    det = Cyy * Czz - Cyz * Cyz
    Dyy, Dzz, Dyz = Czz / det, Cyy / det, -Cyz / det
    return np.stack((
        Iyz * (Iyz * Dyy + Izz * Dyz) + Izz * (Iyz * Dyz + Izz * Dzz),
        Iyy * (Iyy * Dyy + Iyz * Dyz) + Iyz * (Iyy * Dyz + Iyz * Dzz),
        -(Iyz * (Iyy * Dyy + Iyz * Dyz) + Izz * (Iyy * Dyz + Iyz * Dzz)),
    ))  # fmt: skip


def shear_flow(y, z, w, th, lam, side, shell, station, ends, n_nodes, derivatives=False, loss=None, shift=None, stiffness=False):
    """Torsional stiffness, shear center and, if wanted, shear stiffness of all sections.

    Parameters
    ----------
    y, z, w, th : array[segments]
        middle in the reference frame of PreComp (y to the leading edge, z to the suction side), width and angle
    lam : array[15, segments]
        integrals through the thickness, see section_derivatives
    side : array[segments]
        -1 for the upper and 1 for the lower surface
    shell : array[segments] of bool
        False for webs
    station : array[segments]
        section of each segment
    ends : array[2, segments]
        nodes at the ends of the segments, numbered over all sections: away from the nose, and for webs from the lower to the
        upper surface
    n_nodes : array[sections]
        number of nodes
    loss, shift : array[segments]
        corrections of the lengths, see `_segments`; zero if not given
    stiffness : bool
        True to append the SHEAR_STIFFNESS (N)

    Returns
    -------
    values : array[3 or 6, sections]
        GJ (N*m**2), and the distances of the shear center from the reference axis toward the suction side and the trailing edge
    by_segment, by_lam : array[outputs, 6, segments], array[outputs, integrals, segments]
        derivatives with respect to y, z, w, th, loss, shift, and to lam, if wanted
    """
    na, nb = ends
    n, total = len(n_nodes), int(np.sum(n_nodes))
    add = lambda v: np.stack([_add(station, x, n) for x in v])

    loss, shift = (np.zeros(len(w)) if v is None else v for v in (loss, shift))
    segments = _segments(y, z, w, th, loss, shift, lam, side, shell)
    g, twice, e, ye, ze, hy, hz = segments[:7]
    first = np.cumsum(np.concatenate(([0], n_nodes[:-1])))
    rows, cols = np.concatenate((na, nb, na, nb, first)), np.concatenate((na, nb, nb, na, first))
    # the warping of the first node of each section is zero: its value has no influence
    ground = _add(station, g, n) / np.bincount(station, minlength=n)
    entries = np.concatenate((g, g, -g, -g, ground)).astype(np.result_type(g, twice))  # SuperLU needs one type for all
    K = sparse.csc_matrix((entries, (rows, cols)), shape=(total, total))
    solve = splu(K).solve
    u = solve(_add(na, g * twice, total) - _add(nb, g * twice, total))
    slope, mean = u[nb] - u[na], 0.5 * (u[na] + u[nb])
    turn = slope + twice

    E = add((e, e * ye, e * ze))
    y0, z0 = (E[1] / E[0])[station], (E[2] / E[0])[station]  # moments about the center, to lose no accuracy
    place, part = segments[9:]
    parts = lambda x: _sums(
        x[2], x[3] - y0, x[4] - z0, x[5] * x[10], x[6] * x[10], mean + x[7] + x[9] * slope, (slope + x[8]) * x[10]
    )  # fmt: skip
    S = add(parts(segments))
    values = np.concatenate((add((g * turn * twice,)), _center(S)))
    if stiffness:
        yc, zc = y0 + (S[1] / S[0])[station], z0 + (S[2] / S[0])[station]
        by_force = []
        for c, h in ((ye - yc, hy * part**2), (ze - zc, hz * part**2)):
            load_b = e * ((0.5 + place) * c + h / 12.0)
            v = solve(_add(na, e * c - load_b, total) + _add(nb, load_b, total))
            by_force.append((v[na], v[nb]))
        by_force = np.array(by_force)
        work = lambda x: _bending_work(x[0], x[2], x[3] - y0, x[4] - z0, *x[5:7], *x[9:], by_force)
        W = add(work(segments))
        values = np.concatenate((values, _stiffness(W)))
    if not derivatives:
        return values

    dcenter = np.zeros((2, 9, n))
    for k in range(9):
        moved = S.astype(complex)
        moved[k] += 1j * STEP
        dcenter[:, k] = _center(moved).imag / STEP
    # the warping follows from equilibrium: adjoint method
    adjoint = np.zeros((2, len(na)))
    for k in range(2):
        c = dcenter[k, 6:, station].T
        by_mean = e * (c[0] + c[1] * (ye - y0) + c[2] * (ze - z0))
        by_slope = e * (c[1] * hy + c[2] * hz) * part**2 / 12.0 + place * by_mean
        v = solve(np.bincount(na, 0.5 * by_mean - by_slope, total) + np.bincount(nb, 0.5 * by_mean + by_slope, total))
        adjoint[k] = v[nb] - v[na]

    if stiffness:
        dstiffness = np.zeros((3, len(W), n))
        for k in range(len(W)):
            change = W.astype(complex)
            change[k] += 1j * STEP
            dstiffness[:, k] = _stiffness(change).imag / STEP

    def moved(j, k):
        x = [y, z, w, th, loss, shift, lam]
        x[j] = x[j].astype(complex)
        x[j][... if k is None else k] += 1j * STEP
        x = _segments(*x, side, shell)
        dg, dtwice = x[0].imag / STEP * np.ones(len(w)), x[1].imag / STEP * np.ones(len(w))
        flow = turn * dg + g * dtwice
        d = np.einsum("oks,ks->os", dcenter[:, :, station], parts(x).imag / STEP) - adjoint * flow
        d = np.concatenate(((turn * (turn * dg + 2.0 * g * dtwice))[np.newaxis], d))
        if stiffness:
            d = np.concatenate((d, np.einsum("oks,ks->os", dstiffness[:, :, station], work(x).imag / STEP)))
        return d

    by_segment = np.stack([moved(j, None) for j in range(6)], axis=1)
    by_segment[:, 3, ~shell] = 0.0  # webs stay upright
    by_lam = np.zeros((len(values), len(lam), len(w)))
    for k in (0, 1, 13, 14):
        by_lam[:, k] = moved(6, k)
    return values, by_segment, by_lam
