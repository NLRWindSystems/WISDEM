"""Derivatives of the section properties of PreComp for all stations of a blade at once.

The section properties are functions of sums over segments, the pieces of the walls between consecutive nodes:

    plies of a sector -> integrals through its thickness -> sums over the segments of a section -> section properties
    nodes of the profile, ends of the sectors, webs -> position, width and angle of the segments ->

Every step only has a few inputs per ply, segment or section.  They are moved by complex steps for all plies, segments or
sections at the same time, or have analytic derivatives, and the chain rule combines them.

With `corrected` the properties are those with the corrections of corrections.py, and `section_values` gives them.
"""

import numpy as np
import scipy.sparse as sparse

from wisdem.commonse import cnumpy
from wisdem.precomp.corrections import NEW_OUTPUTS, REPLACED, WallLosses
from wisdem.precomp.profile import Profile
from wisdem.precomp.properties import ply_stiffness, section_results, seg_info
from wisdem.precomp.shear_flow import shear_flow

STEP = 1e-30
R2D = 180.0 / np.pi

# Results of section_jacobian, in the order of section_results
OUTPUTS = (
    "EIyy", "EIxx", "GJ", "EA", "EIxy", "EA_EIyy", "EA_EIxx", "EIyy_GJ", "EIxx_GJ", "EA_GJ", "x_sc", "y_sc", "x_tc", "y_tc",
    "rhoA", "flap_iner", "edge_iner", "Tw_iner", "x_cg", "y_cg",
)  # fmt: skip


def _integrals(t, q11, q12, q22, rho):
    """Integrals through the thickness of laminates, from arrays with shape (sectors, plies).

    Stiffness and density with the powers 0, 1 and 2 of the distance from the outer surface and for the bending of the plies
    themselves, then those for torsion, the total thickness, and stiffness and density with the power 3.
    """
    middle = np.cumsum(t, axis=1) - 0.5 * t
    powers = t, t * middle, t * middle**2, t**3 / 12.0
    squares = t**2, t**2 * middle, t**2 * middle**2
    terms = [q11 * p for p in powers] + [rho * p for p in powers]
    terms += [q12 * p for p in powers[:2]] + [q12 * p for p in squares] + [q22 * t, t, q11 * t * middle**3, rho * t * middle**3]
    return np.stack([np.sum(v, axis=1) for v in terms])


def _laminates(t, angle, material):
    """Integrals of all sectors and their derivatives with respect to the thickness, the angle (rad) and the material
    properties E1, E2, G12, nu12 and rho of each ply: arrays with shapes (17, sectors) and (17, 7, sectors, plies)."""
    *elastic, rho = material
    base = [angle] + list(elastic)
    q = ply_stiffness(*base)
    value = _integrals(t, q[0], q[1], q[2], rho)
    d = np.zeros((len(value), 7) + t.shape)
    for j in range(t.shape[1]):
        moved = t.astype(complex)
        moved[:, j] += 1j * STEP
        d[:, 0, :, j] = _integrals(moved, q[0], q[1], q[2], rho).imag / STEP

    middle = np.cumsum(t, axis=1) - 0.5 * t
    powers = np.stack((t, t * middle, t * middle**2, t**3 / 12.0))
    squares = np.stack((t**2, t**2 * middle, t**2 * middle**2))
    for k in range(5):
        moved = list(base)
        moved[k] = moved[k] + 1j * STEP
        dq11, dq12, dq22 = (v.imag / STEP for v in ply_stiffness(*moved))
        d[:4, 1 + k] = dq11 * powers
        d[8:10, 1 + k] = dq12 * powers[:2]
        d[10:13, 1 + k] = dq12 * squares
        d[13, 1 + k] = dq22 * t
        d[15, 1 + k] = dq11 * t * middle**3
    d[4:8, 6] = powers
    d[16, 6] = t * middle**3
    return value, d


def _sums(y, z, w, th, loss, shift, lam, side, shell, y0, z0):
    """Contribution of each segment to the sums over a section, with moments about y0, z0.

    side is -1 for the upper and 1 for the lower surface.  The plies of webs are at a quarter of their distance to the outer
    surface along y, as in properties.  loss and shift are zero in PreComp, see corrections.py.
    """
    A0, A1, A2, A3, R0, R1, R2, R3, C0, C1, D0, D1, D2, B, T, A4, R4 = lam
    s, c = np.sin(th), np.cos(th)
    s2, c2 = np.sin(2.0 * th), np.cos(2.0 * th)
    a, b = np.where(shell, -side * s, -0.5), np.where(shell, side * c, 0.0)  # direction from the outer surface to the plies
    middle = z + side * 0.5 * T * c
    sigma = w * np.where(middle.real < 0.0, -middle, middle) * c
    y, z = y - y0, z - z0
    web = w - loss  # length between the inner surfaces
    length = np.where(shell, w, np.where(web.real > 0.0, web, 0.0))
    taper = np.where(shell, loss / w, 0.0)

    def moments(M0, M1, M2, M3, M4):
        M0, M1, M2 = M0 - taper * M1, M1 - taper * M2, M2 - taper * M4
        plus, minus = 0.5 * (M3 + M0 * length**2 / 12.0), 0.5 * (M3 - M0 * length**2 / 12.0)
        v = z + shift
        return [
            length * M0,
            length * (M0 * y + a * M1),
            length * (M0 * v + b * M1),
            length * (M0 * y * y + 2.0 * a * y * M1 + a * a * M2 + plus - minus * c2),
            length * (M0 * v * v + 2.0 * b * v * M1 + b * b * M2 + plus + minus * c2),
            length * (M0 * y * v + (b * y + a * v) * M1 + a * b * M2 + minus * s2),
        ]

    E, R = moments(A0, A1, A2, A3, A4), moments(R0, R1, R2, R3, R4)
    f = w / B
    torsion = [
        sigma, f, f * C0, f * D0, f * (D0 * y + a * D1), f * (D0 * z + b * D1),
        f * (D0 * (y * y + z * z) + 2.0 * (a * y + b * z) * D1 + (a * a + b * b) * D2),
        f * (C0 * z + b * C1), f * (C0 * y + a * C1),
    ]  # fmt: skip
    return np.stack([np.where(shell, v, 0.0) for v in torsion + E[:3]] + E + R)


def _results(S, y0, z0, th_prime, tw_aero, corrected=False):
    """Section properties from the sums of each section, moved from y0, z0 to the shear center of PreComp, or with the corrections
    to the tension center"""
    sigma, ap, bp, cp0, cpy, cpz, cp2, dp, ep, shell, shell_y, shell_z = S[:12]
    y, z = (S[13] / S[12], S[14] / S[12]) if corrected else (shell_y / shell, shell_z / shell)

    def shift(M, My, Mz, Myy, Mzz, Myz):
        return (M, My - M * y, Mz - M * z, Myy - 2.0 * y * My + M * y**2, Mzz - 2.0 * z * Mz + M * z**2,
                Myz - y * Mz - z * My + M * y * z)  # fmt: skip

    stiffness = shift(*S[12:18])
    if corrected:  # no first moments about the tension center, not even from rounding
        stiffness = (stiffness[0], 0.0 * y, 0.0 * z) + stiffness[3:]
    cp = th_prime * (cp2 - 2.0 * (y * cpy + z * cpz) + cp0 * (y**2 + z**2))
    return np.stack(section_results(
        sigma, ap, bp, cp, dp - z * bp, ep - y * bp, y0 + y, z0 + z, stiffness, shift(*S[18:24]), tw_aero,
    ))  # fmt: skip


def _nodes(x, y, webs, ends):
    """Nodes on one surface: the points of the profile, the webs, and the ends of the sectors.

    Returns the position of the nodes and the index of their origin in x, webs and ends together, and the first and last
    node of the segments.  A web or end at a point of the profile keeps its place.
    """
    nodes, origin = np.unique(np.concatenate((x, webs, ends)), return_index=True)
    return nodes, cnumpy.interp(nodes, x, y), origin, np.searchsorted(nodes, ends[0]), np.searchsorted(nodes, ends[-1])


def _slopes(x, y, points):
    """Weights of y for linear interpolation at points, and the slopes there"""
    k = np.clip(np.searchsorted(x, points, side="right") - 1, 0, len(x) - 2)
    w = (points - x[k]) / (x[k + 1] - x[k])
    return k, w, (y[k + 1] - y[k]) / (x[k + 1] - x[k])


class _Walls:
    """Plies and segments of all stations, from the first arguments of `section_jacobian`"""

    def __init__(self, sections, thickness, angle, material, corrected=False):
        # Plies of all sectors and webs, where missing plies have no thickness
        plies = [(i, layers) for i, sec in enumerate(sections) for part in sec.plies for layers in part]
        self.station = station = np.array([i for i, _ in plies])
        self.layer = layer = np.full((len(plies), max(len(v) for _, v in plies)), -1)
        for row, (_, v) in zip(layer, plies):
            row[: len(v)] = v
        self.there = there = layer >= 0
        self.n_plies = len(plies)
        t = np.where(there, thickness[layer, station[:, np.newaxis]], 0.0)
        th = np.where(there, angle[layer, station[:, np.newaxis]] / R2D, 0.0)
        self.mat = np.where(there, material[layer], 0)
        # Segments of all stations
        self.meshes = meshes = []
        segments, ends_of, first, n_nodes, counts, next_to_webs = [], [], 0, [], [], []
        for i, sec in enumerate(sections):
            ends_u, ends_l, webs = sec.loc
            meshes.append([_nodes(sec.x, y, webs, ends) for y, ends in ((sec.yu, ends_u), (sec.yl, ends_l))])
            (xu, yu, _, u1, u2), (xl, yl, _, l1, l2) = meshes[-1]
            n_scts = np.array([len(ends_u) - 1, len(ends_l) - 1])
            ends = np.zeros((2, max(n_scts) + 1), dtype=np.result_type(ends_u, ends_l))
            ends[0, : len(ends_u)], ends[1, : len(ends_l)] = ends_u, ends_l
            nu, nl = u2 - u1, l2 - l1
            web_u, web_l = cnumpy.interp(webs, sec.x, sec.yu), cnumpy.interp(webs, sec.x, sec.yl)
            n = nu + nl + len(webs)
            isur, idsect, y, z, w, *_ = seg_info(sec.chord, sec.le, n, nu, nu + nl, xu, yu, xl, yl, l1, u1, webs, web_u, web_l, n_scts, ends)
            sector = first + idsect + np.array([0, n_scts[0], n_scts.sum()])[isur]
            first += n_scts.sum() + len(webs)
            dx = np.concatenate((np.diff(xu[u1 : u2 + 1]), np.diff(xl[l1 : l2 + 1]), 0.0 * webs))
            dy = np.concatenate((-np.diff(yu[u1 : u2 + 1]), -np.diff(yl[l1 : l2 + 1]), web_u - web_l))
            segments.append(np.stack([np.full(n, i), isur, sector, y, z, w, dx, dy]))
            # Nodes at the ends of the segments: the upper surface, then the lower one with the same nose.  The surfaces also meet
            # at the trailing edge, unless a web closes it.
            blunt = len(webs) > 0 and np.abs(webs[-1] - xu[u2]) < 1e-9
            low = np.concatenate(([0], np.arange(nu + 1, nu + nl), [nu + nl if blunt else nu]))
            a = np.concatenate((np.arange(nu), low[:-1], low[np.searchsorted(xl, webs) - l1]))
            b = np.concatenate((np.arange(1, nu + 1), low[1:], np.searchsorted(xu, webs) - u1))
            ends_of.append(np.stack((a, b)) + sum(n_nodes))
            n_nodes.append(nu + nl + (1 if blunt else 0))
            counts.append((nu, nl))
            next_to_webs.append([
                [[j for j in (k - 1, k) if 0 <= j < size] for k, size in zip(at, (nu, nl))]
                for at in zip(np.searchsorted(xu, webs) - u1, np.searchsorted(xl, webs) - l1)
            ])  # fmt: skip
            for near in next_to_webs[-1]:
                near[1] = [nu + j for j in near[1]]
        self.where = np.cumsum([0] + [v.shape[1] for v in segments])
        self.ends, self.n_nodes = np.concatenate(ends_of, axis=1), np.array(n_nodes)
        segments = np.concatenate(segments, axis=1)
        at, isur, sector = segments[:3].real.astype(int)
        y, z, w, dx, dy = segments[3:]
        shell, side = isur >= 0, np.where(isur == 0, -1.0, 1.0)
        segment_angle = np.full(len(at), -0.5 * np.pi, dtype=dx.dtype)
        segment_angle[shell] = np.arctan(dy[shell] / dx[shell])
        self.t, self.th_plies = t, th
        self.at, self.sector, self.shell, self.side = at, sector, shell, side
        self.y, self.z, self.w, self.dx, self.dy, self.angle = y, z, w, dx, dy, segment_angle
        self.corrected, self.loss, self.shift = corrected, np.zeros(len(at)), np.zeros(len(at))
        if corrected:
            self.losses = WallLosses(segment_angle, np.sum(t, axis=1), sector, counts, next_to_webs, self.where)
            self.loss, self.shift = self.losses.loss, self.losses.shift

    def shear(self, lam, derivatives=False):
        """`shear_flow` with integrals of the sectors"""
        return shear_flow(self.y, self.z, self.w, self.angle, lam[:, self.sector], self.side, self.shell, self.at, self.ends,
                          self.n_nodes, derivatives, self.loss, self.shift, stiffness=self.corrected)  # fmt: skip

    def through_losses(self, by_segment, by_sector):
        """Add the derivatives with respect to the losses and shifts, the last two in by_segment[outputs, variables, segments], to
        those with respect to the angles of the segments and the thickness in by_sector[outputs, integrals, sectors]"""
        if self.corrected:
            loss, shift = by_segment[:, 4], by_segment[:, 5]
            by_segment[:, 3] += loss @ self.losses.loss_th
            by_sector[:, 14] += loss @ self.losses.loss_thickness + shift @ self.losses.shift_thickness


def _section_sums(walls, lam):
    """Sums of all sections about the center of the shell, so that no accuracy is lost when they are moved from there, this center,
    and the matrix that adds the segments of a section"""
    at, n = walls.at, len(walls.n_nodes)
    total = sparse.csr_matrix((np.ones(len(at)), (at, np.arange(len(at)))), shape=(n, len(at)))
    values = walls.y, walls.z, walls.w, walls.angle, walls.loss, walls.shift, lam[:, walls.sector], walls.side, walls.shell
    S = total @ _sums(*values, 0.0, 0.0).T
    y0, z0 = S[:, 10] / S[:, 9], S[:, 11] / S[:, 9]
    return (total @ _sums(*values, y0[at], z0[at]).T).T, y0, z0, total


def section_values(sections, th_prime, thickness, angle, material, properties):
    """Corrected section properties of all stations: a dictionary with the OUTPUTS and NEW_OUTPUTS, for arguments as in
    `section_jacobian`"""
    walls = _Walls(sections, thickness, angle, material, corrected=True)
    *elastic, rho = properties[:, walls.mat]
    q = ply_stiffness(walls.th_plies, *elastic)
    lam = _integrals(walls.t, q[0], q[1], q[2], rho)
    S, y0, z0, _ = _section_sums(walls, lam)
    twist = np.array([sec.theta for sec in sections]) / R2D
    out = dict(zip(OUTPUTS, _results(S, y0, z0, th_prime / R2D, twist, corrected=True)))
    out.update(zip(REPLACED + NEW_OUTPUTS, walls.shear(lam)))
    return out


def section_shear(sections, thickness, angle, material, properties):
    """Torsional stiffness and shear center of all stations, see `shear_flow`, for arguments as in `section_jacobian`"""
    walls = _Walls(sections, thickness, angle, material)
    base = walls.t, walls.th_plies, properties[:, walls.mat]
    q = ply_stiffness(base[1], *base[2][:4])
    return walls.shear(_integrals(base[0], q[0], q[1], q[2], base[2][4]))


def section_jacobian(sections, th_prime, thickness, angle, material, properties, shear=False, corrected=False):
    """Derivatives of the section properties of all stations.

    Parameters
    ----------
    sections : list
        an object for each station with chord, le (location of the leading edge over the chord), theta (deg), x, yu and yl (points
        of the profile), loc (ends of the upper and lower sectors, and the webs, as three arrays) and plies (for each of them the
        layers of each sector or web)
    th_prime : array[stations]
        twist rate (deg/m)
    thickness, angle : array[layers, stations]
        thickness and orientation (deg) of the layers
    material : array[layers]
        material of each layer
    properties : array[5, materials]
        E1, E2, G12, nu12 and rho
    shear : bool
        True to append the SHEAR_OUTPUTS to the results, from the shear flow in the walls
    corrected : bool
        True for the properties of `section_values`, with the NEW_OUTPUTS after the others, instead of those of PreComp

    Returns
    -------
    list with a dictionary for each station, with arrays whose first dimension are the OUTPUTS: chord, le, theta, th_prime, yu, yl,
    loc (three arrays), thickness and angle (by layer), and material (by property and material)
    """
    walls = _Walls(sections, thickness, angle, material, corrected)
    station, layer, there, mat, where, meshes = (getattr(walls, k) for k in ("station", "layer", "there", "mat", "where", "meshes"))
    at, sector, shell, side = walls.at, walls.sector, walls.shell, walls.side
    y, z, w, dx, dy = walls.y, walls.z, walls.w, walls.dx, walls.dy
    lam, dlam = _laminates(walls.t, walls.th_plies, properties[:, mat])
    dlam[:, 1] /= R2D
    integrals = lam

    n = len(sections)
    S, y0, z0, total = _section_sums(walls, lam)
    args = (side, shell, y0[at], z0[at])
    lam = lam[:, sector]

    # sums with respect to y, z, w, angle, loss and shift of the segments, and to the integrals of the sectors
    values = [y, z, w, walls.angle, walls.loss, walls.shift]
    dS = np.zeros((len(S), 6, len(at)))
    for k in range(6):
        moved = list(values)
        moved[k] = moved[k] + 1j * STEP
        dS[:, k] = _sums(*moved, lam, *args).imag / STEP
    dS[:, 3, ~shell] = 0.0
    by_sector = sparse.csr_matrix((np.ones(len(at)), (sector, np.arange(len(at)))), shape=(walls.n_plies, len(at)))
    dS_lam = np.zeros((len(S), len(lam), walls.n_plies))
    for k in range(len(lam)):
        moved = lam.astype(complex)
        moved[k] += 1j * STEP
        dS_lam[:, k] = (by_sector @ (_sums(*values, moved, *args).imag / STEP).T).T
    walls.through_losses(dS, dS_lam)

    # section properties with respect to the sums
    base = [S, y0, z0, th_prime / R2D, np.array([sec.theta for sec in sections]) / R2D]
    dR = np.zeros((n, len(OUTPUTS), len(S)))
    for k in range(len(S)):
        moved = S.astype(complex)
        moved[k] += 1j * STEP
        dR[:, :, k] = _results(moved, *base[1:], corrected).imag.T / STEP
    d_twist = [_results(*base[:k], base[k] + 1j * STEP, *base[k + 1 :], corrected).imag.T / STEP / R2D for k in (3, 4)]

    n_out = len(OUTPUTS)
    shear = shear or corrected
    if shear:
        _, by_segment, by_lam = walls.shear(integrals, derivatives=True)
        by_lam = np.stack([(by_sector @ v.T).T for v in by_lam])
        walls.through_losses(by_segment, by_lam)
        n_out += len(by_lam)
    # With the corrections, the first results of the shear flow take the place of those of PreComp
    order = np.arange(n_out)
    if corrected:
        order = np.array([n_out - len(by_lam) + REPLACED.index(k) if k in REPLACED else j for j, k in enumerate(OUTPUTS)])
        order = np.concatenate((order, np.arange(n_out - len(NEW_OUTPUTS), n_out)))

    out = []
    turn = np.where(shell, 1.0 / (dx**2 + dy**2), 0.0)
    for i, sec in enumerate(sections):
        J = {k: np.concatenate((d[i], np.zeros(n_out - len(OUTPUTS)))) for k, d in zip(("th_prime", "theta"), d_twist)}

        rows = np.flatnonzero(station == i)
        dply = np.tensordot(dR[i], dS_lam[:, :, rows], 1)
        if shear:
            dply = np.concatenate((dply, by_lam[:, :, rows]))
        dply = np.einsum("ols,lpsj->opsj", dply, dlam[:, :, rows], optimize=True)  # outputs, properties, sectors, plies
        ok = there[rows]
        n_layers, n_mat = len(material), properties.shape[1]
        by_layer = sparse.csr_matrix((np.ones(ok.sum()), (layer[rows][ok], np.arange(ok.sum()))), shape=(n_layers, ok.sum()))
        by_mat = sparse.csr_matrix((np.ones(ok.sum()), (mat[rows][ok], np.arange(ok.sum()))), shape=(n_mat, ok.sum()))
        dply = dply[:, :, ok]
        J["thickness"], J["angle"] = (by_layer @ dply[:, 0].T).T, (by_layer @ dply[:, 1].T).T
        J["material"] = np.stack([(by_mat @ dply[:, 2 + k].T).T for k in range(5)], axis=1)

        seg = slice(where[i], where[i + 1])
        g = np.tensordot(dR[i], dS[:, :, seg], 1)
        if shear:
            g = np.concatenate((g, by_segment[:, :, seg]))
        gy, gz, gw, gth = np.moveaxis(g, 1, 0)[:4]
        ch, u, v = sec.chord, dx[seg], dy[seg]
        J["chord"] = (gy @ y[seg] + gz @ z[seg] + gw @ w[seg]) / ch
        J["le"] = ch * np.sum(gy, axis=1)
        # position in the reference frame moves with the mean of the ends, width and angle with their difference
        g_dx = gw * ch**2 * u / w[seg] - gth * v * turn[seg]
        g_dy = gw * ch**2 * v / w[seg] + gth * u * turn[seg]
        xa, xb = -0.5 * ch * gy - g_dx, -0.5 * ch * gy + g_dx
        ya, yb = 0.5 * ch * gz + g_dy, 0.5 * ch * gz - g_dy

        ends_u, ends_l, webs = sec.loc
        n_grid, n_webs = len(sec.x), len(webs)
        J["loc"] = [np.zeros((n_out, len(v))) for v in sec.loc]
        begin = 0
        for surface, (name, (nodes, _, origin, a, b)) in enumerate(zip(("yu", "yl"), meshes[i])):
            grid = getattr(sec, name)
            part = slice(begin, begin + b - a)
            begin += b - a
            gx_node, gy_node = np.zeros((2, n_out, len(nodes)))
            gx_node[:, a:b], gy_node[:, a:b] = xa[:, part], ya[:, part]
            gx_node[:, a + 1 : b + 1] += xb[:, part]
            gy_node[:, a + 1 : b + 1] += yb[:, part]
            J[name] = np.zeros((n_out, n_grid))
            if n_webs:  # the ends of the webs move with the surface
                k, weight, slope = _slopes(sec.x, grid, webs)
                g = (ya, yb)[surface][:, -n_webs:]
                np.add.at(J[name].T, k, (g * (1.0 - weight)).T)
                np.add.at(J[name].T, k + 1, (g * weight).T)
                J["loc"][2] += g * slope + (xa, xb)[surface][:, -n_webs:]
            on = origin < n_grid
            J[name][:, origin[on]] += gy_node[:, on]
            k, weight, slope = _slopes(sec.x, grid, nodes[~on])
            g = gy_node[:, ~on]
            np.add.at(J[name].T, k, (g * (1.0 - weight)).T)
            np.add.at(J[name].T, k + 1, (g * weight).T)
            g = gx_node[:, ~on] + g * slope
            source = origin[~on] - n_grid
            web = source < n_webs
            J["loc"][2][:, source[web]] += g[:, web]
            J["loc"][surface][:, source[~web] - n_webs] += g[:, ~web]
        out.append({k: [v[order] for v in d] if k == "loc" else d[order] for k, d in J.items()})
    return out


def profile_jacobian(x, y, grid):
    """Derivatives of the surfaces yu and yl of a Profile at its points grid with respect to the points x, y that it is made
    from, ordered from trailing edge to trailing edge.

    Returns two arrays with shape (points of the grid, points of the profile, 2) for the upper and lower surface.
    """
    surfaces = Profile.surfaces(x, y)
    upper = surfaces[0]
    nose, tail = upper[0], upper[-1]
    c = x[tail] - x[nose]
    row = np.arange(len(grid))
    out = []
    for points in surfaces:
        X, Y = (x[points] - x[nose]) / c, (y[points] - y[nose]) / c
        k, w, slope = _slopes(X, Y, grid)
        behind = grid > X[-1] - 1e-12  # the trailing edge itself, and no extrapolation
        w, slope = np.where(behind, 1.0, w), np.where(behind, 0.0, slope)
        J = np.zeros((len(grid), len(x), 2))
        J[row, points[k], 1] = 1.0 - w
        J[row, points[k + 1], 1] = w
        J[row, points[k], 0] = -slope * (1.0 - w)
        J[row, points[k + 1], 0] = -slope * w
        # the points are divided by the chord after the nose is moved to zero
        J[:, nose, 1] -= 1.0
        J[:, nose, 0] += slope
        stretch = (1.0 - w) * Y[k] + w * Y[k + 1] - slope * grid
        J[:, tail, 0] -= stretch
        J[:, nose, 0] += stretch
        out.append(J / c)
    return out


def arc_jacobian(points):
    """Length of a line through points and derivatives of the length and of the positions of the points along the line, as a
    fraction of the length, with respect to the points: arrays with shapes (points, 2) and (points, points, 2)."""
    n = len(points)
    d = np.diff(points, axis=0)
    size = np.sqrt(np.sum(d**2, axis=1))
    unit = d / np.where(size > 0.0, size, 1.0)[:, np.newaxis]
    J = np.zeros((n, n, 2))
    after = np.tri(n - 1, dtype=bool)  # segments before each point
    J[1:, :-1] -= after[:, :, np.newaxis] * unit
    J[1:, 1:] += after[:, :, np.newaxis] * unit
    arc = np.concatenate(([0.0], np.cumsum(size)))
    return arc[-1], J[-1], (J - (arc / arc[-1])[:, np.newaxis, np.newaxis] * J[-1]) / arc[-1]
