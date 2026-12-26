"""Frames of beam elements with derivatives, for components that analyse structures with gradframe.

A component builds its model with frame_model, from arrays with the names and shapes of the inputs of gradframe:

    xyz                   (nodes, 3)       positions
    section               (elements, 9)    A, Asy, Asz, J, Iy, Iz, E, G, density, see SECTION
    point_mass            (masses, 10)     mass, offset of its centre, and inertia xx yy zz xy xz yz about its centre
    foundation            (elements, 2, 6) springs per length at both ends, along and about the global axes
    node_matrix           (matrices, 75)   offset, stiffness and mass matrix of a support
    caseN.node_force      (nodes, 6)       forces and moments
    caseN.dist_load       (loads, 8)       start and end as fractions of the length, and force per length at both
    caseN.gravity         (3,)

compute reads the results of the model.  compute_partials describes how each of these arrays depends on the inputs of the
component with Links, which are sparse because most inputs are copied into an array, and combines them with the Jacobian of
gradframe, or with its products with directions in a FrameComponent.  Local y-axes are horizontal, and point along the global y-axis for vertical elements.
"""

import logging

import numpy as np
import scipy.sparse as sparse

from wisdem.commonse.component import MatrixFreeComponent
from wisdem.gradframe import Frame

logger = logging.getLogger("wisdem/weis")

SECTION = {k: i for i, k in enumerate(("A", "Asy", "Asz", "J", "Iy", "Iz", "E", "G", "rho"))}
_I, _J = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]  # order of the entries of inertia tensors


def frame_model(xyz, conn, section, fixed, *, roll=None, masses=None, matrices=None, foundation=None, cases=(),
                shear=True, geometric=False, stations=(0.0, 1.0)):  # fmt: skip
    """Model of gradframe from real or complex arrays.

    Parameters
    ----------
    xyz, section : arrays
        as described above; conn has the two nodes of each element, counted from 0
    fixed : dict
        degrees of freedom without motion for each supported node, "all" or a list of numbers from 0 to 5
    roll : array, optional
        rotation of the section about the axis of the element (rad)
    masses, matrices : tuple, optional
        nodes, and array with a row for each
    cases : list of dict
        with node_force, gravity, and dist_load as a tuple of elements and array, all optional.  Loads along elements are in
        local axes.
    geometric : bool
        equilibrium of the deflected structure
    """
    real = np.real
    f = Frame(real(xyz), conn, shear=shear)
    section = np.asarray(section)
    f.set_sections(roll=None if roll is None else real(roll), **{k: real(section[:, i]) for k, i in SECTION.items()})
    values = {"xyz": xyz, "section": section}
    if roll is not None:
        values["roll"] = roll
    for node, dofs in fixed.items():
        f.fix(node, dofs)
    if masses is not None and len(masses[0]):
        values["point_mass"] = masses[1]
        for node, v in zip(masses[0], real(masses[1])):
            f.add_mass(node, v[0], cg=v[1:4], inertia=v[4:])
    if matrices is not None and len(matrices[0]):
        values["node_matrix"] = matrices[1]
        for node, v in zip(matrices[0], real(matrices[1])):
            f.add_node_matrix(node, K=v[3:39].reshape(6, 6), M=v[39:].reshape(6, 6), offset=v[:3])
    if foundation is not None:
        f.foundation = real(foundation)
        values["foundation"] = foundation
    for i, c in enumerate(cases):
        case = f.add_case(gravity=real(c.get("gravity", np.zeros(3))), geometric=geometric)
        name = "case{}.".format(i)
        if "gravity" in c:
            values[name + "gravity"] = c["gravity"]
        if "node_force" in c:
            case.node_force = real(c["node_force"])
            values[name + "node_force"] = c["node_force"]
        if "dist_load" in c:
            values[name + "dist_load"] = c["dist_load"][1]
            for e, v in zip(c["dist_load"][0], real(c["dist_load"][1])):
                case.add_dist_load(e, v[2:5], v[5:], v[0], v[1], frame="local")
    model = f.build(stations=stations)
    if any(np.iscomplexobj(v) for v in values.values()):
        for name, v in values.items():
            model.set(name, v)
    return model


def linear_loads(w):
    """Rows of dist_load for one member: loads per length w (nodes, 3) in local axes, linear between consecutive nodes."""
    n = len(w) - 1
    return np.concatenate((np.zeros((n, 1)), np.ones((n, 1)), w[:-1], w[1:]), axis=1)


def mass_about_node(mass, cg, inertia):
    """Row of point_mass for a mass whose inertia is given about the node, and its derivatives.

    If the inertia is less than mass times offset squared, which is not possible, it is taken about the mass centre.

    Returns
    -------
    row : array[10]
    J : array[10, 10], derivatives with respect to mass, cg and inertia
    """
    cg = np.asarray(cg)
    row = np.concatenate((np.atleast_1d(mass), cg, inertia))
    J = np.eye(10)
    unit = np.dot(cg, cg) * np.eye(3) - np.outer(cg, cg)
    shift = mass * unit[_I, _J]
    about = np.real(row[4:] - shift)
    T = np.zeros((3, 3))
    T[_I, _J] = T[_J, _I] = about
    if np.linalg.eigvalsh(T)[0] >= -1e-9 * np.sum(np.abs(shift)):
        row[4:] = row[4:] - shift
        J[4:, 0] = -np.real(unit[_I, _J])
        for k in range(3):
            e = np.eye(3)[k]
            J[4:, 1 + k] = -np.real(mass * (2 * cg[k] * np.eye(3) - np.outer(e, cg) - np.outer(cg, e))[_I, _J])
    elif np.any(np.real(row[4:])):
        logger.warning("The inertia of a mass is less than mass times offset squared; it is taken about the mass centre")
    return row, J


class Links:
    """Derivatives of the arrays of a model with respect to the inputs of a component."""

    def __init__(self, model):
        self.model, self.shape = model, model.inputs
        self.entries = {}

    def add(self, array, index, wrt, cols, values=1.0):
        """d array[index] / d wrt.flat[cols] = values.  index is a tuple of integers, slices or arrays, as for NumPy."""
        shape = self.shape[array]
        rows = np.arange(int(np.prod(shape))).reshape(shape)[index]
        rows, cols, values = np.broadcast_arrays(rows, cols, values)
        self.entries.setdefault((wrt, array), []).append((rows.ravel(), cols.ravel(), np.real(values).ravel()))

    def matrices(self, sizes):
        """Sparse matrices by input and array.  sizes has the number of entries of the inputs."""
        out = {}
        for (wrt, array), parts in self.entries.items():
            rows, cols, values = (np.concatenate(v) for v in zip(*parts))
            size = int(np.prod(self.shape[array]))
            out[wrt, array] = sparse.csr_matrix((values, (rows, cols)), shape=(size, sizes[wrt]))
        return out

    def jacobian(self, of, sizes):
        """Derivatives of results of the model, {(of, input): array (size of the result, size of the input)}.

        The names of results are those of Model.jacobian: caseN.disp, caseN.reactions, caseN.end_forces, freq, shapes, mass.
        Call modes() of the model before asking for freq and shapes.
        """
        B = self.matrices(sizes)
        J = self.model.jacobian(of, sorted({array for _, array in B}))
        out = {}
        for (wrt, array), b in B.items():
            for o in of:
                v = (b.T @ J[o, array].T).T
                out[o, wrt] = out[o, wrt] + v if (o, wrt) in out else v
        self._shapes = {}
        if "shapes" in of:  # for polynomials, which also depend on the positions along the member
            for wrt in {w for w, _ in B}:
                self._shapes[wrt] = out["shapes", wrt], B[wrt, "xyz"].toarray() if (wrt, "xyz") in B else None
        return out

    def linearize(self, of, sizes):
        """Prepare products with directions, which are much faster than jacobian() for few design variables."""
        self._matrices = self.matrices(sizes)
        self._linear = self.model.linearize(of, sorted({array for _, array in self._matrices}))

    def product(self, direction):
        """Derivatives {of: array (size of the result, k)} for changes of inputs {input: array (size of the input, k)}."""
        seed = {}
        for (wrt, array), b in self._matrices.items():
            if wrt in direction:
                v = b @ direction[wrt]
                seed[array] = seed[array] + v if array in seed else v
        k = np.shape(next(iter(direction.values())))[1]
        out = self._linear.product(seed, k)
        if "shapes" in out:
            self._shapes = {None: (out["shapes"], seed.get("xyz"))}
        return out

    def polynomial(self, fit, wrt=None):
        """Derivatives of the coefficients of a PolynomialFit, after jacobian() with shapes, or after product() without wrt."""
        shapes, xyz = self._shapes[wrt]
        n = 6 * self.model.n_nodes
        dphi = shapes[fit.mode * n : (fit.mode + 1) * n]
        return fit._J(dphi, np.zeros((3 * self.model.n_nodes, dphi.shape[1])) if xyz is None else xyz)


class FrameComponent(MatrixFreeComponent):
    """Component with one frame, whose derivatives are products of the linearized frame with changes of the inputs.

    The derivatives of a frame are dense: every deflection and mode depends on every section.  The whole Jacobian has one
    column for each of thousands of inputs, but an optimization only needs the changes along its design variables.  Each of
    them costs one solution of equations that are factored once per design.

    Classes define linearize(inputs), which returns the state for frame_product(state, inputs, direction).  That one gives the
    derivatives {output: array (size, k)} for k changes {input: array (size, k)} of some of the inputs, without those outputs
    that do not change.
    """

    def _state(self, inputs):
        now = self._point(inputs)
        if getattr(self, "_kept_state", None) is None or self._kept_state[0] != now:
            self._kept_state = now, self.linearize(inputs), {}
        return self._kept_state[1:]

    def _forward(self, inputs, direction):
        dy = self.frame_product(self._state(inputs)[0], inputs, {k: np.reshape(v, (-1, 1)) for k, v in direction.items()})
        shapes = {k: self._var_rel2meta[k]["shape"] for k in self._var_rel_names["output"]}
        return {k: dy[k].reshape(shape) if k in dy else np.zeros(shape) for k, shape in shapes.items()}

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode, discrete_inputs=None):
        if mode == "fwd":
            return super().compute_jacvec_product(inputs, d_inputs, d_outputs, mode, discrete_inputs)
        # The reverse mode takes the whole Jacobian with respect to an input, which then serves all outputs
        state, kept = self._state(inputs)
        for wrt in d_inputs:
            if wrt not in kept:
                kept[wrt] = self.frame_product(state, inputs, {wrt: np.eye(inputs[wrt].size)})
            for of in (k for k in d_outputs if k in kept[wrt]):
                d_inputs[wrt] += (kept[wrt][of].T @ d_outputs[of].ravel()).reshape(inputs[wrt].shape)


class ModeShapes:
    """Lowest modes of a tower or blade along z in one family: bending in x (0) or y (1), or rotation about z (2).

    gradframe finds the direction of a mode from its kinetic energy.  Before the fit it takes the motion of the first node and
    the rotation about it out of the shape, so that the polynomials describe bending only, as ElastoDyn needs.

    mode : index of each mode, or -1 if there are fewer than count
    freq : frequencies (Hz), zero if missing
    coeffs : coefficients of s**2 to s**6 with a sum of 1; zero if missing or with fewer than 5 nodes
    fits : the PolynomialFit of each mode, or None
    """

    def __init__(self, modes, family, count, nodes=None, supports=True):
        nodes = np.arange(modes.model.n_nodes) if nodes is None else nodes
        self.mode, self.fits = np.full(count, -1), [None] * count
        self.freq = np.zeros(count, dtype=modes.freq.dtype)
        self.coeffs = np.zeros((count, 5), dtype=modes.shapes.dtype)
        if len(nodes) >= 5:
            for i, fit in enumerate(modes.fits(family, count, nodes, supports=supports, strict=False)):
                self.mode[i], self.coeffs[i, :], self.fits[i] = fit.mode, fit.coeffs, fit
        else:
            logger.warning("No mode shape polynomials: they need at least 5 nodes, not {}".format(len(nodes)))
            found = np.flatnonzero((modes.family == family) & (supports | ~modes.is_rigid))[:count]
            self.mode[: len(found)] = found
        found = self.mode >= 0
        self.freq[found] = modes.freq[self.mode[found]]

    def jacobian(self, links, freq, wrt=None):
        """Derivatives of freq and coeffs with respect to an input; freq is d freq / d wrt from Links.jacobian.  Without wrt
        they are those along the directions of the last Links.product."""
        dfreq = np.zeros((len(self.mode), freq.shape[1]))
        dcoeffs = np.zeros((len(self.mode), 5, freq.shape[1]))
        for i, (m, fit) in enumerate(zip(self.mode, self.fits)):
            if m >= 0:
                dfreq[i] = freq[m]
            if fit is not None:
                dcoeffs[i] = links.polynomial(fit, wrt)
        return dfreq, dcoeffs.reshape(-1, freq.shape[1])
