"""Frame analysis with the interface of pyFrame3DD.

The classes are those of pyFrame3DD (Andrew Ning, 2013), but the analysis is done by gradframe, see wisdem/gradframe.

All real numbers may be complex, with tiny imaginary parts.  The results are then complex as well, and their imaginary
parts are exact derivatives (complex step method).
"""

import logging
import pickle
from collections import namedtuple

import numpy as np

from wisdem.gradframe import Frame as _GradFrame

logger = logging.getLogger("wisdem/weis")
_models = {}  # the last models, by their inputs

# inputs
NodeData = namedtuple("NodeData", ["node", "x", "y", "z", "r"])
ReactionData = namedtuple("ReactionData", ["node", "Kx", "Ky", "Kz", "Ktx", "Kty", "Ktz", "rigid"])
ElementData = namedtuple(
    "ElementData", ["element", "N1", "N2", "Ax", "Asy", "Asz", "Jx", "Iy", "Iz", "E", "G", "roll", "density"]
)
Options = namedtuple("Options", ["shear", "geom", "dx"])

# outputs
NodeDisplacements = namedtuple("NodeDisplacements", ["node", "dx", "dy", "dz", "dxrot", "dyrot", "dzrot"])
ElementEndForces = namedtuple("ElementEndForces", ["element", "node", "Nx", "Vy", "Vz", "Txx", "Myy", "Mzz"])
NodeReactions = namedtuple("NodeReactions", ["node", "Fx", "Fy", "Fz", "Mxx", "Myy", "Mzz"])
InternalForces = namedtuple("InternalForces", ["x", "Nx", "Vy", "Vz", "Tx", "My", "Mz", "Dx", "Dy", "Dz", "Rx"])
NodeMasses = namedtuple(
    "NodeMasses", ["total_mass", "struct_mass", "node", "xmass", "ymass", "zmass", "xinrta", "yinrta", "zinrta"]
)
# Not in pyFrame3DD:
# - energy: shares of the directions (x, y, z, xrot, yrot, zrot) in the kinetic energy of each mode
# - result: the modes as gradframe returns them, with their names and polynomials.  Use mode_shapes to get these
Modes = namedtuple(
    "Modes",
    ["freq", "xmpf", "ympf", "zmpf", "node", "xdsp", "ydsp", "zdsp", "xrot", "yrot", "zrot", "energy", "result"],
)
ModeShapes = namedtuple("ModeShapes", ["mode", "freq", "coeffs"])


def mode_shapes(modal, count, nodes=None, supports=True):
    """Frequencies and polynomials of the lowest modes of a tower or blade along z.

    gradframe finds the direction of a mode from its kinetic energy.  Before the fit it takes the motion of the first node
    and the rotation about it out of the shape, so that the polynomials describe bending only, as ElastoDyn needs.

    Parameters
    ----------
    modal : Modes
        from Frame.run
    count : int
        number of modes for each direction
    nodes : array of int, optional
        nodes along the member, counted from 0 and upwards, if only a part of them should be fitted
    supports : bool
        False leaves out modes with most of their strain energy in the supports, which are the rigid-body modes of a
        floating structure

    Returns
    -------
    x, y, torsion : ModeShapes
        for bending in the x- and y-direction and rotation about z: index of the mode, frequency (Hz), and coefficients of
        s**2 to s**6 with a sum of 1.  Rows are zero and the index is -1 if there are less than count modes.
        Coefficients are zero if there are less than 5 nodes.
    """
    q = modal.result
    nodes = np.arange(modal.node.shape[1]) if nodes is None else nodes
    kind = np.result_type(modal.freq, modal.xdsp)
    out = []
    for family in range(3):
        mode, freq, coeffs = np.full(count, -1), np.zeros(count, dtype=kind), np.zeros((count, 5), dtype=kind)
        if q is not None and len(nodes) >= 5:
            for i, fit in enumerate(q.fits(family, count, nodes, supports=supports, strict=False)):
                mode[i], coeffs[i, :] = fit.mode, fit.coeffs
        elif q is not None:
            logger.warning("No mode shape polynomials: they need at least 5 nodes, not {}".format(len(nodes)))
            found = np.flatnonzero((q.family == family) & (supports | ~q.is_rigid))[:count]
            mode[: len(found)] = found
        freq[mode >= 0] = q.freq[mode[mode >= 0]] if q is not None else 0.0
        out.append(ModeShapes(mode, freq, coeffs))
    return out


def _int(x):
    return np.array(x).astype(np.int32).flatten()


def _num(x):
    return np.array(x, dtype=complex if np.iscomplexobj(x) else float).flatten()


class Frame(object):
    """Frame made of beam elements.  Node and element numbers start at 1.

    With options.geom the equilibrium of the deflected structure is found, and modes are vibrations about it.
    """

    def __init__(self, nodes, reactions, elements, options):
        self.nodes, self.elements, self.options = nodes, elements, options

        self.nnode = _int(nodes.node)
        self.nx, self.ny, self.nz, self.nr = _num(nodes.x), _num(nodes.y), _num(nodes.z), _num(nodes.r)
        self.set_reactions(reactions)

        self.eelement, self.eN1, self.eN2 = _int(elements.element), _int(elements.N1), _int(elements.N2)
        for name in ("Ax", "Asy", "Asz", "Jx", "Iy", "Iz", "E", "G", "roll", "density"):
            setattr(self, "e" + name, _num(getattr(elements, name)))

        d = self._xyz()[self.eN2 - 1] - self._xyz()[self.eN1 - 1]
        self.eL = np.sqrt(np.sum(d * d, axis=1))

        self.foundation = None  # stiffness of springs along the elements

        self.nM = 0  # number of modes
        self.Mmethod, self.lump, self.tol, self.shift = 1, 0, 1e-9, 0.0
        self.loadCases = []

        i, d = [], np.array([])
        self.changeExtraNodeMass(i, d, d, d, d, d, d, d, d, d, d, False)
        self.changeExtraElementMass(i, d, False)
        self.changeCondensationData(0, i, d, d, d, d, d, d, i)

    def _xyz(self):
        return np.stack((self.nx, self.ny, self.nz), axis=1)

    def set_reactions(self, reactions):
        """Supports: a stiffness equal to reactions.rigid fixes the degree of freedom."""
        self.reactions = reactions
        self.rnode = _int(reactions.node)
        n = len(self.rnode)
        for name in ("Kx", "Ky", "Kz", "Ktx", "Kty", "Ktz"):
            setattr(self, "r" + name, _num(getattr(reactions, name)) if n else np.array([]))

    def addLoadCase(self, loadCase):
        self.loadCases.append(loadCase)

    def clearLoadCases(self):
        self.loadCases = []

    def changeExtraNodeMass(self, node, mass, Ixx, Iyy, Izz, Ixy, Ixz, Iyz, rhox, rhoy, rhoz, addGravityLoad):
        """Rigid masses at nodes, with mass centres at the offsets rho from the nodes and inertia about the nodes.

        Frame3DD had the same inertia but no coupling between translation and rotation from the offsets.
        """
        self.ENMnode = _int(node)
        self.ENMmass = _num(mass)
        self.ENMIxx, self.ENMIyy, self.ENMIzz = _num(Ixx), _num(Iyy), _num(Izz)
        self.ENMIxy, self.ENMIxz, self.ENMIyz = _num(Ixy), _num(Ixz), _num(Iyz)
        self.ENMrhox, self.ENMrhoy, self.ENMrhoz = _num(rhox), _num(rhoy), _num(rhoz)
        self.addGravityLoadForExtraNodeMass = (
            [addGravityLoad] * len(self.ENMnode) if isinstance(addGravityLoad, bool) else list(addGravityLoad)
        )

    def changeExtraElementMass(self, element, mass, addGravityLoad):
        """Mass spread evenly over elements."""
        self.EEMelement, self.EEMmass = _int(element), _num(mass)
        self.addGravityLoadForExtraElementMass = (
            [addGravityLoad] * len(self.EEMelement) if isinstance(addGravityLoad, bool) else list(addGravityLoad)
        )

    def changeCondensationData(self, Cmethod, N, cx, cy, cz, cxx, cyy, czz, m):
        """Not used by the analysis; kept for write()."""
        self.NC, self.mC = _int(N), _int(m)
        self.cx, self.cy, self.cz = _num(cx), _num(cy), _num(cz)
        self.cxx, self.cyy, self.czz = _num(cxx), _num(cyy), _num(czz)

    def changeFoundation(self, element, kx, ky, kz):
        """Springs along elements against displacements in the global directions (N/m per m of element).

        The stiffness has one value per element, or a row with the values at its first and second node and is linear in
        between.  These springs are not in Frame3DD, and are not in the files of write().
        """
        k = np.stack(np.broadcast_arrays(*(np.atleast_1d(v) for v in (kx, ky, kz))), axis=-1)
        k = np.stack((k, k), axis=1) if k.ndim == 2 else k
        self.foundation = np.zeros((len(self.eelement), 2, 3), dtype=k.dtype)
        self.foundation[_int(element) - 1] = k

    def enableDynamics(self, nM, Mmethod, lump, tol, shift):
        """Find nM modes.  Mmethod, tol and shift were for the solver of Frame3DD and are only used by write()."""
        self.nM, self.Mmethod, self.lump, self.tol, self.shift = nM, Mmethod, lump, tol, shift

    # ---- analysis ------------------------------------------------------------------
    def _build(self, stations=(0.0, 1.0)):
        """The model of gradframe."""
        at = {int(k): i for i, k in enumerate(self.nnode)}
        xyz, real = self._xyz(), np.real
        conn = [[at[int(a)], at[int(b)]] for a, b in zip(self.eN1, self.eN2)]
        f = _GradFrame(real(xyz), conn, shear=bool(self.options.shear), lumped_mass=bool(self.lump))

        rho = self.edensity.copy()
        weightless = np.zeros(len(rho), dtype=rho.dtype)  # element masses without weight
        if len(self.EEMelement):
            extra = np.zeros(len(rho), dtype=np.result_type(rho, self.EEMmass, self.eL))
            for j, e in enumerate(self.EEMelement):
                extra[e - 1] += self.EEMmass[j] / (self.eAx[e - 1] * self.eL[e - 1])
                if not self.addGravityLoadForExtraElementMass[j]:
                    weightless = weightless.astype(extra.dtype)
                    weightless[e - 1] += self.EEMmass[j] / self.eL[e - 1]
            rho = rho + extra
        section = np.stack([self.eAx, self.eAsy, self.eAsz, self.eJx, self.eIy, self.eIz, self.eE, self.eG, rho], axis=1)
        names = ("A", "Asy", "Asz", "J", "Iy", "Iz", "E", "G", "rho")
        f.set_sections(roll=np.radians(real(self.eroll)), **{k: real(section[:, j]) for j, k in enumerate(names)})
        values = {"xyz": xyz, "section": section, "roll": self.eroll * (np.pi / 180)}

        matrices = []
        K = np.stack([self.rKx, self.rKy, self.rKz, self.rKtx, self.rKty, self.rKtz], axis=1) if len(self.rnode) else []
        for i, k in zip(self.rnode, K):
            fixed = real(k) == self.reactions.rigid
            f.fix(at[int(i)], np.flatnonzero(fixed))
            soft = np.where(fixed, 0.0, k)
            if np.any(soft):
                f.add_node_matrix(at[int(i)], K=real(soft))
                matrices.append(np.concatenate((np.zeros(3), np.diag(soft).ravel(), np.zeros(36))))
        if matrices:
            values["node_matrix"] = np.array(matrices)

        if self.foundation is not None:
            springs = np.concatenate((self.foundation, np.zeros(self.foundation.shape)), axis=2)  # none against rotation
            f.foundation = real(springs)
            values["foundation"] = springs

        masses = np.stack(np.broadcast_arrays(self.ENMmass, self.ENMrhox, self.ENMrhoy, self.ENMrhoz,
                                              self.ENMIxx, self.ENMIyy, self.ENMIzz,
                                              self.ENMIxy, self.ENMIxz, self.ENMIyz), axis=1)
        for v in masses:  # gradframe has the inertia about the mass centres
            c = v[1:4]
            shift = v[0] * (np.dot(c, c) * np.eye(3) - np.outer(c, c))[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
            Ixx, Iyy, Izz, Ixy, Ixz, Iyz = real(v[4:] - shift)
            least = np.linalg.eigvalsh([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])[0]
            if least >= -1e-9 * np.sum(np.abs(real(shift))):
                v[4:] -= shift
            elif np.any(real(v[4:])):
                logger.warning("The inertia of a mass is less than mass times offset squared; it is taken about the mass centre")
        for i, v in zip(self.ENMnode, masses):
            f.add_mass(at[int(i)], real(v[0]), cg=real(v[1:4]), inertia=real(v[4:]))
        if len(masses):
            values["point_mass"] = masses

        if np.any(self.nr):
            for i in np.flatnonzero(self.nr):
                f.set_node_radius(i, real(self.nr[i]))
            values["end_radius"] = self.nr[np.array(conn)]

        for c, lc in enumerate(self.loadCases):
            values.update({"case{}.{}".format(c, k): v for k, v in self._load_case(f, lc, at, weightless, masses).items()})

        # Derivatives are asked for along many directions at the same point, where the solution for real numbers is known
        key = pickle.dumps((f, stations))
        model = _models.pop(key, None) or f.build(stations=stations)
        _models[key] = model
        if len(_models) > 8:
            _models.pop(next(iter(_models)))
        for name, v in values.items():
            model.set(name, v)
        return model

    def _load_case(self, f, lc, at, weightless, masses):
        g = np.array([lc.gx, lc.gy, lc.gz])
        case = f.add_case(gravity=np.real(g), geometric=bool(self.options.geom))
        kind = np.result_type(*(v for v in vars(lc).values() if isinstance(v, (np.ndarray, float))), g, masses, self.eL, weightless, float)
        force = np.zeros((len(self.nnode), 6), dtype=kind)
        for j, i in enumerate(lc.NF):
            force[at[int(i)]] += np.array([lc.Fx[j], lc.Fy[j], lc.Fz[j], lc.Mxx[j], lc.Myy[j], lc.Mzz[j]])
        for j, i in enumerate(self.ENMnode):  # gradframe applies the weight of all masses
            if not self.addGravityLoadForExtraNodeMass[j]:
                w = -self.ENMmass[j] * g
                arm = masses[j, 1:4]
                force[at[int(i)]] += np.concatenate((w, np.cross(arm, w)))
        case.node_force = np.real(force)

        dist, eye = [], np.eye(3)
        for i, ux, uy, uz in zip(lc.ELU, lc.Ux, lc.Uy, lc.Uz):
            dist.append((i - 1, "local", np.array([0.0, 1.0, ux, uy, uz, ux, uy, uz])))
        for j, i in enumerate(lc.ELT):
            L = self.eL[i - 1]
            ends = [(getattr(lc, "x" + s + "1")[j], getattr(lc, "x" + s + "2")[j]) for s in "xyz"]
            loads = [(getattr(lc, "w" + s + "1")[j], getattr(lc, "w" + s + "2")[j]) for s in "xyz"]
            for a, b in sorted({(np.real(a), np.real(b)) for a, b in ends}):  # directions with the same ends together
                same = [d for d in range(3) if (np.real(ends[d][0]), np.real(ends[d][1])) == (a, b)]
                w1, w2 = (sum(loads[d][k] * eye[d] for d in same) for k in (0, 1))
                if np.any(w1) or np.any(w2):
                    x1, x2 = ends[same[0]][0] / L, ends[same[0]][1] / L
                    x2 = 1.0 if abs(np.real(x2) - 1.0) < 1e-9 else x2
                    dist.append((i - 1, "local", np.concatenate(([x1, x2], w1, w2))))
        for i in np.flatnonzero(weightless):
            w = -weightless[i] * g
            dist.append((i, "global", np.concatenate(([0.0, 1.0], w, w))))
        for i, frame, v in dist:
            r = np.real(v)
            case.add_dist_load(i, r[2:5], r[5:], r[0], r[1], frame=frame)

        point = [np.array([lc.xE[j] / self.eL[i - 1], lc.Px[j], lc.Py[j], lc.Pz[j], 0.0, 0.0, 0.0]) for j, i in enumerate(lc.ELE)]
        for i, v in zip(lc.ELE, point):
            case.add_point_load(i - 1, np.real(v[0]), np.real(v[1:4]), frame="local")

        for j, i in enumerate(lc.ELTemp):  # derivatives with respect to temperatures are not available
            t = np.real([lc.Typ[j], lc.Tym[j], lc.Tzp[j], lc.Tzm[j]])
            case.add_temperature(i - 1, np.real(lc.a[j]), np.mean(t), t[0] - t[1], t[2] - t[3], np.real(lc.hy[j]), np.real(lc.hz[j]))
        for j, i in enumerate(lc.ND):
            for d, v in enumerate((lc.Dx[j], lc.Dy[j], lc.Dz[j], lc.Dxx[j], lc.Dyy[j], lc.Dzz[j])):
                if v != 0:
                    case.prescribe(at[int(i)], d, np.real(v))
        out = {"node_force": force, "gravity": g}
        if dist:
            out["dist_load"] = np.array([v for *_, v in dist])
        if point:
            out["point_load"] = np.array(point)
        return out

    def run(self, nanokay=False):
        """Analyse all load cases, and find the modes if wanted, about the state of the last load case.

        Returns
        -------
        displacements, forces, reactions : namedtuples of arrays with shape (cases, nodes or ends)
        internalForces : list of namedtuples, one per element, only if options.dx is positive
        mass, modal : namedtuples
        """
        nC, nN, nE = len(self.loadCases), len(self.nnode), len(self.eelement)
        if nC == 0:
            raise ValueError("at least one load case is needed")
        model = self._build()
        try:
            static = [model.static(i) for i in range(nC)]
        except RuntimeError as error:
            free = len(self.rnode) == 0 and self.nM > 0  # only the modes of an unsupported structure are of interest
            if not (nanokay or free):
                raise RuntimeError("the frame analysis failed: {}".format(error)) from error
            static = [model.static(i, check=False) for i in range(nC)]
            for s in static:
                if not s.converged:
                    for a in (s.disp, s.reactions, s.end_forces):
                        a[:] = np.nan

        cases = lambda a: np.tile(a, (nC, 1))
        disp = np.array([s.disp for s in static])
        dout = NodeDisplacements(cases(self.nnode), *np.moveaxis(disp, 2, 0))
        ends = np.array([s.end_forces for s in static]).reshape(nC, 2 * nE, 6)
        fout = ElementEndForces(cases(np.repeat(self.eelement, 2)), cases(np.stack((self.eN1, self.eN2), 1).ravel()),
                                *np.moveaxis(ends, 2, 0))
        at = [int(np.flatnonzero(self.nnode == i)[0]) for i in self.rnode]
        reac = np.array([s.reactions[at] for s in static]).reshape(nC, len(at), 6)
        rout = NodeReactions(cases(self.rnode), *np.moveaxis(reac, 2, 0))

        M = model._m.mass_matrix()
        diagonal = np.asarray(M.diagonal()).reshape(-1, 6)
        struct = np.sum(self.edensity * self.eAx * self.eL)
        mout = NodeMasses(model.mass, struct, self.nnode.copy(), *diagonal.T)
        return dout, fout, rout, self._internal_forces(), mout, self._modes(model, nC - 1)

    def _modes(self, model, case):
        nN, nM = len(self.nnode), self.nM
        if nM == 0:
            return Modes(*[np.zeros(0)] * 4, *[np.zeros((0, nN))] * 7, np.zeros((0, 6)), None)
        q = model.modes(nM, case=case)
        k = len(q.freq)
        kind = q.freq.dtype
        freq, shapes = np.zeros(nM, dtype=kind), np.zeros((nM, nN, 6), dtype=kind)
        freq[:k], shapes[:k] = q.freq, q.shapes
        M = model._m.mass_matrix(case if self.options.geom else -1)
        momentum = np.asarray(M @ np.real(shapes).reshape(nM, -1).T).T.reshape(nM, nN, 6)
        energy = np.sum(momentum * np.real(shapes), axis=1)
        mpf = momentum.sum(axis=1)[:, :3]
        return Modes(freq, *mpf.T, np.tile(self.nnode, (nM, 1)), *np.moveaxis(shapes, 2, 0), energy, q)

    def _internal_forces(self):
        """Forces and displacements along the elements at steps of dx."""
        out = []
        if not self.options.dx > 0:
            return out
        done = {}
        for e, L in enumerate(np.real(self.eL)):
            n = int(max(np.floor(L / self.options.dx), 1))
            x = np.append(np.arange(n) * self.options.dx, L)
            key = tuple(np.round(x / L, 12))
            if key not in done:
                done[key] = [s for m in [self._build(stations=key)] for s in map(m.static, range(m.n_cases))]
            F = np.array([s.section_forces[e] for s in done[key]]) * [1, 1, 1, 1, -1, 1]  # signs of Frame3DD
            D = np.array([s.section_disp[e] for s in done[key]])
            out.append(InternalForces(np.tile(x, (len(F), 1)), *np.moveaxis(F, 2, 0), *np.moveaxis(D, 2, 0)[:4]))
        return out

    def write(self, fname):
        f = open(fname, "w")
        f.write("pyFrame3dd auto-generated file\n")
        f.write("\n")
        f.write(str(len(self.nnode)) + " # number of nodes\n")
        f.write("#.node  x       y       z       r\n")
        f.write("#        m      m      m      m\n")
        f.write("\n")
        for k in range(len(self.nnode)):
            f.write(
                str(self.nnode[k])
                + "\t"
                + str(self.nx[k])
                + "\t"
                + str(self.ny[k])
                + "\t"
                + str(self.nz[k])
                + "\t"
                + str(self.nr[k])
                + "\n"
            )
        f.write("\n")
        f.write(str(len(self.rnode)) + " # number of nodes with reactions\n")
        f.write("#.n     x  y  z xx yy zz          1=fixed, 0=free\n")
        for k in range(len(self.rnode)):
            f.write(
                str(self.rnode[k])
                + "\t"
                + str(self.rKx[k])
                + "\t"
                + str(self.rKy[k])
                + "\t"
                + str(self.rKz[k])
                + "\t"
                + str(self.rKtx[k])
                + "\t"
                + str(self.rKty[k])
                + "\t"
                + str(self.rKtz[k])
                + "\n"
            )
        f.write("\n")
        f.write(str(len(self.eelement)) + " # number of frame elements\n")
        f.write("#.e n1 n2 Ax    Asy     Asz     Jxx     Iyy     Izz     E       G   roll density\n")
        f.write("#   .  .  m^2   m^2     m^2     m^4     m^4     m^4     Pa      Pa  deg  kg/m^3\n")
        for k in range(len(self.eelement)):
            f.write(
                str(self.eelement[k])
                + "\t"
                + str(self.eN1[k])
                + "\t"
                + str(self.eN2[k])
                + "\t"
                + str(self.eAx[k])
                + "\t"
                + str(self.eAsy[k])
                + "\t"
                + str(self.eAsz[k])
                + "\t"
                + str(self.eJx[k])
                + "\t"
                + str(self.eIy[k])
                + "\t"
                + str(self.eIz[k])
                + "\t"
                + str(self.eE[k])
                + "\t"
                + str(self.eG[k])
                + "\t"
                + str(self.eroll[k])
                + "\t"
                + str(self.edensity[k])
                + "\n"
            )
        f.write("\n")
        f.write("\n")
        ishear = 1 if self.options.shear else 0
        igeom = 1 if self.options.geom else 0
        f.write(str(ishear) + " # 1: include shear deformation\n")
        f.write(str(igeom) + " # 1: include geometric stiffness\n")
        f.write("10.0 # exaggerate static mesh deformations\n")
        f.write("2.5 # zoom scale for 3D plotting\n")
        f.write(str(self.options.dx) + " # x-axis increment for internal forces, m\n")
        f.write("\n")
        f.write(str(len(self.loadCases)) + " # number of static load cases\n")
        for iC in range(len(self.loadCases)):
            mylc = self.loadCases[iC]
            f.write("\n")
            f.write("# Begin Static Load Case " + str(iC + 1) + " of " + str(len(self.loadCases)) + "\n")
            f.write("\n")

            f.write("# gravitational acceleration for self-weight loading (global)\n")
            f.write("#.gX	gY     gZ\n")
            f.write("#.m/s^2   m/s^2   m/s^2\n")
            f.write(str(mylc.gx) + "\t" + str(mylc.gy) + "\t" + str(mylc.gz) + "\n")
            f.write("\n")

            f.write(str(len(mylc.NF)) + "	# number of loaded nodes\n")
            f.write("#.e      Fx       Fy     Fz      Mxx     Myy     Mzz\n")
            f.write("#        N        N      N       N.m     N.m     N.m\n")
            for k in range(len(mylc.NF)):
                f.write(
                    str(mylc.NF[k])
                    + "\t"
                    + str(mylc.Fx[k])
                    + "\t"
                    + str(mylc.Fy[k])
                    + "\t"
                    + str(mylc.Fz[k])
                    + "\t"
                    + str(mylc.Mxx[k])
                    + "\t"
                    + str(mylc.Myy[k])
                    + "\t"
                    + str(mylc.Mzz[k])
                    + "\n"
                )

            f.write(str(len(mylc.ELU)) + " # number of uniform loads\n")
            f.write("#.e    Ux   Uy   Uz\n")
            f.write("#      N/m  N/m  N/m\n")
            for k in range(len(mylc.ELU)):
                f.write(
                    str(mylc.ELU[k]) + "\t" + str(mylc.Ux[k]) + "\t" + str(mylc.Uy[k]) + "\t" + str(mylc.Uz[k]) + "\n"
                )

            f.write(str(len(mylc.ELT)) + " # number of trapezoidal loads\n")
            f.write("#.e     x1       x2        w1      w2\n")
            f.write("#       m        m         N/m     N/m\n")
            for k in range(len(mylc.ELT)):
                f.write(
                    str(mylc.ELT[k])
                    + "\t"
                    + str(mylc.xx1[k])
                    + "\t"
                    + str(mylc.xx2[k])
                    + "\t"
                    + str(mylc.wx1[k])
                    + "\t"
                    + str(mylc.wx2[k])
                    + "\n"
                )
                f.write(
                    "\t"
                    + str(mylc.xy1[k])
                    + "\t"
                    + str(mylc.xy2[k])
                    + "\t"
                    + str(mylc.wy1[k])
                    + "\t"
                    + str(mylc.wy2[k])
                    + "\n"
                )
                f.write(
                    "\t"
                    + str(mylc.xz1[k])
                    + "\t"
                    + str(mylc.xz2[k])
                    + "\t"
                    + str(mylc.wz1[k])
                    + "\t"
                    + str(mylc.wz2[k])
                    + "\n"
                )

            f.write(str(len(mylc.ELE)) + " # number of internal concentrated loads\n")
            f.write("#.e    Px   Py    Pz   x    \n")
            f.write("#      N    N     N    m\n")
            for k in range(len(mylc.ELE)):
                f.write(
                    str(mylc.ELE[k])
                    + "\t"
                    + str(mylc.Px[k])
                    + "\t"
                    + str(mylc.Py[k])
                    + "\t"
                    + str(mylc.Pz[k])
                    + "\t"
                    + str(mylc.xE[k])
                    + "\n"
                )

            f.write(str(len(mylc.ELTemp)) + " # number of temperature loads\n")
            f.write("#.e  alpha   hy   hz   Ty+  Ty-  Tz+  Tz-\n")
            f.write("#    /degC   m    m   degC degC degC degC\n")
            for k in range(len(mylc.ELTemp)):
                f.write(
                    str(mylc.ELTemp[k])
                    + "\t"
                    + str(mylc.a[k])
                    + "\t"
                    + str(mylc.hy[k])
                    + "\t"
                    + str(mylc.hz[k])
                    + "\t"
                    + str(mylc.Typ[k])
                    + "\t"
                    + str(mylc.Tym[k])
                    + str(mylc.Tzp[k])
                    + "\t"
                    + str(mylc.Tzm[k])
                    + "\n"
                )

            f.write("0    # number of nodes with prescribed displacements\n")
            f.write("\n")
            f.write("# End Static Load Case " + str(iC + 1) + " of " + str(len(self.loadCases)) + "\n")
        f.write("\n")
        f.write("\n")
        f.write(str(self.nM) + "    # number of desired dynamic modes of vibration\n")
        f.write(str(self.Mmethod) + "    # 1: subspace Jacobi     2: Stodola\n")
        f.write(str(self.lump) + "    # 0: consistent mass ... 1: lumped mass matrix\n")
        f.write(str(self.tol) + " # mode shape tolerance\n")
        f.write(str(self.shift) + "  # shift value ... for unrestrained structures\n")
        f.write("10.0 # exaggerate modal mesh deformations\n")
        f.write("\n")
        f.write("# nodes and concentrated mass and inertia\n")
        f.write(str(len(self.ENMnode)) + "                               # number of nodes with extra inertia\n")
        f.write("#.n      Mass   Ixx      Iyy      Izz\n")
        f.write("#        kg    kg.m^2   kg.m^2   kg.m^2\n")
        for k in range(len(self.ENMnode)):
            f.write(
                str(self.ENMnode[k])
                + "\t"
                + str(self.ENMmass[k])
                + "\t"
                + str(self.ENMIxx[k])
                + "\t"
                + str(self.ENMIyy[k])
                + "\t"
                + str(self.ENMIzz[k])
                + "\n"
            )
        f.write("\n")
        f.write("0 # frame elements with extra mass\n")
        f.write("\n")
        f.write(str(self.nM) + "				# number of modes to animate, nA\n")
        for k in range(self.nM):
            f.write(" " + str(k + 1))
        f.write("  # list of modes to animate - omit if nA == 0\n")
        f.write("2                               # pan rate during animation\n")
        f.write("\n")
        f.write("# End of input data file\n")
        f.close()

    def draw(self, savefig=False, fig_idx=0):
        # Visualization for debugging
        import matplotlib.pyplot as plt

        nnode = len(self.nx)
        node_array = np.zeros((nnode, 3))
        mynodes = {}
        for k in range(nnode):
            temp = np.r_[self.nx[k], self.ny[k], self.nz[k]]
            mynodes[self.nnode[k]] = temp
            node_array[k, :] = temp
        myelem = []
        for k in range(len(self.eN1)):
            myelem.append((self.eN1[k], self.eN2[k]))

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        for e in myelem:
            xs = np.array([mynodes[e[0]][0], mynodes[e[1]][0]])
            ys = np.array([mynodes[e[0]][1], mynodes[e[1]][1]])
            zs = np.array([mynodes[e[0]][2], mynodes[e[1]][2]])
            ax.plot(xs, ys, zs, "b-")
        ax.plot(node_array[:, 0], node_array[:, 1], node_array[:, 2], ".k", markersize=10)

        if savefig:
            plt.savefig(f"frame3dd_{fig_idx}.png")
        else:
            plt.show()


class StaticLoadCase(object):
    """Loads of one case.  Loads on elements are in the directions of the element axes."""

    def __init__(self, gx, gy, gz):
        self.gx, self.gy, self.gz = gx, gy, gz

        i, d = [], np.array([])
        self.changePointLoads(i, d, d, d, d, d, d)
        self.changeUniformLoads(i, d, d, d)
        self.changeTrapezoidalLoads(i, d, d, d, d, d, d, d, d, d, d, d, d)
        self.changeElementLoads(i, d, d, d, d)
        self.changeTemperatureLoads(i, d, d, d, d, d, d, d)
        self.changePrescribedDisplacements(i, d, d, d, d, d, d)

    def changePointLoads(self, N, Fx, Fy, Fz, Mxx, Myy, Mzz):
        self.NF = _int(N)
        self.Fx, self.Fy, self.Fz = _num(Fx), _num(Fy), _num(Fz)
        self.Mxx, self.Myy, self.Mzz = _num(Mxx), _num(Myy), _num(Mzz)

    def changeUniformLoads(self, EL, Ux, Uy, Uz):
        self.ELU = _int(EL)
        self.Ux, self.Uy, self.Uz = _num(Ux), _num(Uy), _num(Uz)

    def changeTrapezoidalLoads(self, EL, xx1, xx2, wx1, wx2, xy1, xy2, wy1, wy2, xz1, xz2, wz1, wz2):
        self.ELT = _int(EL)
        self.xx1, self.xx2, self.wx1, self.wx2 = _num(xx1), _num(xx2), _num(wx1), _num(wx2)
        self.xy1, self.xy2, self.wy1, self.wy2 = _num(xy1), _num(xy2), _num(wy1), _num(wy2)
        self.xz1, self.xz2, self.wz1, self.wz2 = _num(xz1), _num(xz2), _num(wz1), _num(wz2)

    def changeElementLoads(self, EL, Px, Py, Pz, x):
        self.ELE = _int(EL)
        self.Px, self.Py, self.Pz, self.xE = _num(Px), _num(Py), _num(Pz), _num(x)

    def changeTemperatureLoads(self, EL, a, hy, hz, Typ, Tym, Tzp, Tzm):
        self.ELTemp = _int(EL)
        self.a, self.hy, self.hz = _num(a), _num(hy), _num(hz)
        self.Typ, self.Tym, self.Tzp, self.Tzm = _num(Typ), _num(Tym), _num(Tzp), _num(Tzm)

    def changePrescribedDisplacements(self, N, Dx, Dy, Dz, Dxx, Dyy, Dzz):
        self.ND = _int(N)
        self.Dx, self.Dy, self.Dz = _num(Dx), _num(Dy), _num(Dz)
        self.Dxx, self.Dyy, self.Dzz = _num(Dxx), _num(Dyy), _num(Dzz)
