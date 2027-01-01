"""Lengths of the walls for the corrected section properties, see docs/wisdem/rotorse/precomp.rst.

PreComp gives all plies the length of the outer surface, and lets the webs reach from one outer surface to the other.  Both count
material twice.  In a convex wall a ply at the depth d below the surface is shorter.  Where the wall turns by the angle t between
two segments, each of them loses the length d tan(t / 2), so that a segment with the angles t1 and t2 at its ends has the length

    w - d loss,    with loss = tan(t1 / 2) + tan(t2 / 2).

Concave walls gain length in the same way.  The sum over a closed section of any shape is that of its offset curve.  The webs end at
the inner surfaces: they lose the thickness of both skins, and their middle moves if the skins are different.

This module also replaces what PreComp says about shear, from `shear_flow`: the torsional stiffness, the shear center, and the shear
stiffness.  The bending stiffnesses are those about the tension center of the whole section.  PreComp takes them about the center of
the shell without webs, while the stiffness matrices of `precomp_to_beamdyn` need them about the tension center.
"""

import numpy as np
import scipy.sparse as sparse

from wisdem.precomp.shear_flow import SHEAR_STIFFNESS

# Results of the corrected properties that PreComp does not have
NEW_OUTPUTS = SHEAR_STIFFNESS
# The first results of shear_flow take the place of these results of PreComp
REPLACED = ("GJ", "x_sc", "y_sc")

# The walls continue into each other at a round trailing edge, but not at a sharp one
LARGEST_TURN = np.pi / 3.0


class WallLosses:
    """Lost length of all segments and shift of the webs, and their derivatives as sparse matrices.

    Parameters
    ----------
    th : array[segments]
        angle of the segments as in PreComp.  Those of a section are in the order of `seg_info`: upper surface from nose to tail,
        lower surface from nose to tail, webs
    thickness : array[sectors]
        thickness of the laminates of all sectors and webs
    sector : array[segments]
        sector of each segment
    counts : list
        number of segments on the upper and lower surface for each section
    webs : list
        for each web of each section the indices of the segments of the upper and of the lower surface next to it, within the section
    where : array
        first segment of each section
    """

    def __init__(self, th, thickness, sector, counts, webs, where):
        n = len(th)
        first, second, turn0 = [], [], []  # the turn between two segments is turn0 + th[first] - th[second]
        cuts = []  # web, skin segment, weight, side (1 for the upper surface)
        for start, end, (nu, nl), web in zip(where[:-1], where[1:], counts, webs):
            up, low = start + np.arange(nu), start + nu + np.arange(nl)
            first += [up[1:], low[:-1], up[:1]]
            second += [up[:-1], low[1:], low[:1]]
            turn0 += [np.zeros(nu - 1 + nl - 1), [np.pi]]
            tail = np.pi + np.real(th[low[-1]] - th[up[-1]])
            closed_by_web = any(len(u) == 1 and u[0] == nu - 1 for u, _ in web)
            if tail < LARGEST_TURN and not closed_by_web:
                first.append(low[-1:])
                second.append(up[-1:])
                turn0.append([np.pi])
            for k, sides in enumerate(web):
                for skin, s in zip(sides, (1.0, -1.0)):
                    cuts += [(start + nu + nl + k, start + j, 1.0 / len(skin), s) for j in skin]
        first, second, turn0 = (np.concatenate(v) for v in (first, second, turn0))
        half = np.tan(0.5 * (turn0 + th[first] - th[second]))
        nodes = np.arange(len(first))
        one = np.ones(len(first))
        ends = sparse.csr_matrix((np.r_[one, one], (np.r_[first, second], np.r_[nodes, nodes])), shape=(n, len(first)))
        turns = sparse.csr_matrix((np.r_[one, -one], (np.r_[nodes, nodes], np.r_[first, second])), shape=(len(first), n))
        self.loss = ends @ half
        self.loss_th = ends @ sparse.diags(0.5 * (1.0 + np.real(half) ** 2)) @ turns

        shape = (n, len(thickness))
        web, skin, weight, side = np.array(cuts).T if cuts else np.zeros((4, 0))
        at = web.astype(int), sector[skin.astype(int)]
        self.loss_thickness = sparse.csr_matrix((weight, at), shape=shape)
        self.shift_thickness = sparse.csr_matrix((-0.5 * side * weight, at), shape=shape)
        self.loss = self.loss + self.loss_thickness @ thickness
        self.shift = self.shift_thickness @ thickness
