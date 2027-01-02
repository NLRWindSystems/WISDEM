"""Slow forces of second order on a platform, by slender-body theory and the balance of momentum far away.

The forces of a pair of waves on the strips of the members follow from the theory of Rainey for slender bodies, as in the code RAFT (Apache 2.0): the change of
the velocity of the water along the path of the body and in its own direction, the pressure by the square of the velocity on ends, the rotation of the forces
of first order, the wetted part of the members around the water line, and the potential of second order of the incident waves.  The motion is that of first order.

Members disturb each other, and radiate and scatter waves, which strips do not know.  So the added mass of the strips is scaled to that of the panel method, once
for horizontal and once for vertical motion, and the mean drift in surge and sway is that of the waves far from the body.  The difference to the strips is
spread over pairs of frequencies as in the approximation of Newman, by the average of both waves.

Left out are the mean moment by scattered waves, and the scattering of the waves of second order.
"""

import numpy as np

from . import sea, tape
from .tape import Var, conj, einsum, exp, real

EPS = np.zeros((3, 3, 3))  # cross product: (a x b)_i = EPS[i, j, k] a_j b_k
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1.0
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1.0
UP = np.array([0.0, 0.0, 1.0])
FIELDS = ("r", "added", "sides", "ends", "face", "axes")


def second_potential(w, k, depth, g):
    """For pairs of waves (n, n) in one direction: factor f, difference of the wave numbers d and its size a, for the potential of second order of the
    difference frequency, f cosh(a (z + h)) / cosh(a h) exp(-i d x)."""
    w1, w2, k1, k2 = w[:, None], w[None], k[:, None], k[None]
    t = np.tanh(k * depth)
    t1, t2 = t[:, None], t[None]
    d = k1 - k2
    a = np.abs(d)
    below = (w1 - w2) ** 2 / g - a * np.tanh(a * depth)
    np.fill_diagonal(below, 1.0)
    part = lambda w1, k1, t1, k2, t2: -1j * g / (2 * w1) * (k1**2 * (1 - t1**2) - 2 * k1 * k2 * (1 + t1 * t2)) / below
    f = 0.5 * (part(w2, k2, t2, k1, t1) + np.conj(part(w1, k1, t1, k2, t2)))
    np.fill_diagonal(f, 0.0)
    return f, d, a


class SlenderForces:
    """The table of the slow forces for waves of one direction, (frequency, frequency, 6), and its derivatives.

    Parameters
    ----------
    omega : (n,)
        frequencies (rad/s)
    heading : float
        of the waves (rad)
    site : rawt.turbine.Site
    strips : rawt.platform.Strips
        of all members in the water, with all of their loads
    lines : (members, 21)
        see `rawt.platform.Platform.water_lines`
    motion : (n, 6) complex
        of the platform at the origin for waves of 1 m amplitude, time factor exp(+i w t)
    mass : (6, 6)
        of the platform and everything on it, about the origin
    panels, own : (6, 6)
        added mass from the panel method, and of the strips
    scattering, radiation : (n, far) and (n, far, 6) complex
        waves far away, see `pyhams.Solution`
    directions : (far,)
        of these waves (rad).  The last one is that of the incident waves, and the others are distributed evenly
    factor : (n,)
        between the squares of these waves and the force
    """

    def __init__(self, omega, heading, site, strips, lines, motion, mass, panels, own, scattering, radiation, directions, factor):
        w, h, g, rho = omega, site.depth, site.gravity, site.rho_water
        self.inputs = {x: Var(getattr(strips, x)) for x in FIELDS}
        self.inputs |= {k: Var(x) for k, x in dict(lines=lines, motion=motion, mass=mass, panels=panels, own=own, scattering=scattering, radiation=radiation).items()}
        I = self.inputs
        r, face, X = I["r"], I["face"], I["motion"]
        theta = X[:, 3:]
        n, m = len(strips), len(w)
        k = sea.wave_number(w, h, g)
        e = np.array([np.cos(heading), np.sin(heading), 0.0])
        wave, iw = -1j * e, 1j * w
        many = lambda x: x[:, None, None]

        def kinematics(r, gradient=True):
            """Velocity of the water, and its gradient."""
            phase, depth = einsum("w,nj,j->wn", -1j * k, r, e), einsum("w,nj,j->wn", k, r, UP)
            top, bottom = exp(phase + depth), exp(phase - depth - (2 * k * h)[:, None])
            one = (1 / (1 + np.exp(-2 * k * h)))[:, None]
            c, s = (top + bottom) * one, (top - bottom) * one
            f = 1j * g / w * k
            u = einsum("wn,wj->wnj", c, np.outer(f, wave)) + einsum("wn,wj->wnj", s, np.outer(f, UP))
            if not gradient:
                return u
            along, across = np.outer(wave, wave) + np.outer(UP, UP), np.outer(wave, UP) + np.outer(UP, wave)
            return u, einsum("wn,wij->wnij", c, many(f * k) * along) + einsum("wn,wij->wnij", s, many(f * k) * across)

        def displacement(r):
            return einsum("wj,n->wnj", X[:, :3], np.ones(r.shape[0])) + einsum("jab,wa,nb->wnj", EPS, theta, r)

        def arms(r):
            """From a force at r to force and moment at the origin: (n, 6, 3)."""
            return tape.concatenate((np.broadcast_to(np.eye(3), (r.shape[0], 3, 3)), einsum("iaj,na->nij", EPS, r)), 1)

        # scale of the added mass
        def size(A, axes):
            return einsum("ab,ab->", A, np.diag([1.0 * (j in axes) for j in range(6)]))

        scale = np.zeros(3)
        for axes in ((0, 1), (2,)):
            strip = size(I["own"], axes)
            if strip.value <= 0:
                raise ValueError("slow forces need coefficients of added mass that are not all zero: Ca, and CaEnd for upright members")
            ratio = einsum(",->", size(I["panels"], axes), tape.inverse(strip))
            scale = einsum(",i->i", tape.sqrt(ratio), np.array([1.0 * (j in axes) for j in range(3)])) + scale
        scaled = lambda A: einsum("i,nij,j->nij", scale, A, scale)
        plain = I["added"] - I["ends"]
        across = scaled(plain)  # added mass for motion across the members
        M = I["sides"] - plain + across + scaled(I["ends"])  # force by the acceleration of the water

        u, G = kinematics(r)
        q = I["axes"][:, 2]
        d = displacement(r)
        relative = u - d * many(iw)
        rq = einsum("wni,ni->wn", relative, q)  # along the members, and across
        rt = relative - einsum("wn,ni->wni", rq, q)
        spin = einsum("iaj,wa->wij", EPS, theta * iw[:, None])
        turn = G + einsum("wij,n->wnij", spin, np.ones(n))
        flat = np.eye(3) - einsum("ni,nj->nij", q, q)
        # each term is a product of the first wave and the conjugate of the second one.  Here are the parts of the first one, sorted by those of the second
        by_velocity = einsum("nij,wnjk->wnik", M, G) - einsum("ni,wnj->wnij", face, u) * (0.5 * rho)
        by_displacement = einsum("nij,wnjk->wnik", M, G * iw[:, None, None, None]) - einsum("ni,wnj->wnij", face, u * many(rho * iw))
        by_across = (einsum("nij,wn->wnij", across, einsum("ni,wnij,nj->wn", q, G, q)) - einsum("nij,wnjk->wnik", across, turn)
                     - einsum("ni,wnj->wnij", face, rt) * (0.5 * rho))
        by_momentum = einsum("nij,wnjk->wnik", flat, turn)
        by_along = einsum("wni,nj,nj->wni", rt, face, q) * rho - einsum("nij,wjk,nk->wni", across, spin, q) * 2.0
        arm = arms(r)
        pairs = lambda left, right: einsum("nai,wnij,xnj->wxa", arm, left, conj(right))
        Y = pairs(by_velocity, u) + pairs(by_displacement, d) + pairs(by_across, rt) + pairs(by_momentum, einsum("nij,wnj->wni", across, relative))
        Y = Y + einsum("nai,wni,xn->wxa", arm, by_along, conj(rq))
        # the forces of first order turn with the body
        force = einsum("ab,wb->wa", I["mass"], X * (-(w**2))[:, None])
        Y = Y + tape.concatenate([einsum("iab,wa,xb->wxi", EPS, theta, conj(force[:, at])) for at in (slice(0, 3), slice(3, 6))], 2)
        # the water line moves along the members
        if len(lines):
            at, one = I["lines"][:, :3], np.ones(len(lines))
            tensor = np.eye(9).reshape(9, 3, 3)
            still, added = einsum("nk,kij->nij", I["lines"][:, 3:12], tensor), scaled(einsum("nk,kij->nij", I["lines"][:, 12:], tensor))
            iu, D = kinematics(at, False) * many(iw), displacement(at)
            tilt = einsum("iab,a,wb,n->wni", EPS, g * UP, theta, one)
            load = einsum("nij,wnj->wni", still, iu + tilt) + einsum("nij,wnj->wni", added, iu + D * many(w**2))
            height = exp(einsum("w,nj,j->wn", -1j * k, at, e)) - einsum("wnj,j->wn", D, UP)
            Y = Y + einsum("nai,wni,xn->wxa", arms(at), load, conj(height))
        # the potential of second order, for each pair once
        i, j = np.tril_indices(m, -1)
        f, a, b = (x[i, j] for x in second_potential(w, k, h, g))
        change = w[i] - w[j]
        phase, depth = einsum("p,nj,j->pn", -1j * a, r, e), einsum("p,nj,j->pn", b, r, UP)
        top, bottom = exp(phase + depth), exp(phase - depth - (2 * b * h)[:, None])
        f = 4 * f / (1 + np.exp(-2 * b * h))  # 4 because of the mean with the conjugate below
        push, press = einsum("nai,nij->naj", arm, M), einsum("nai,ni->na", arm, face)
        second = (einsum("pn,naj,pj->pa", top + bottom, push, np.outer(f * change * a, e)) + einsum("pn,naj,pj->pa", top - bottom, push, np.outer(1j * f * change * b, UP))
                  + einsum("pn,na,p->pa", top + bottom, press, -1j * rho * f * change))
        place = np.zeros((len(i), m, m))
        place[np.arange(len(i)), i, j] = 1.0
        Y = Y + einsum("pa,pwx->wxa", second, place)
        T = (Y + conj(einsum("wxa->xwa", Y))) * 0.25
        # surge and sway by the waves far away
        s = I["scattering"] + einsum("wfa,wa->wf", I["radiation"], conj(X))
        towards, count = np.stack((np.cos(directions), np.sin(directions)), 1), len(directions) - 1
        drift = einsum("w,wb->wb", real(s[:, -1]), -4 * factor[:, None] * towards[-1])
        drift = drift - real(einsum("wf,wf,wfb->wb", s[:, :-1], conj(s[:, :-1]), 4 / count * factor[:, None, None] * towards[:-1]))
        own = real(einsum("wxa,wx,ab->wb", T, np.eye(m), np.eye(6)[:, :2]))
        self.drift, self.strip_drift = drift.value, own.value
        average = 0.5 * (np.eye(m)[:, :, None] + np.eye(m)[:, None, :])
        self.result = T + einsum("wb,wxy,ba->xya", drift - own, average, np.eye(6)[:2])
        self.table = self.result.value

    def reverse(self, weights):
        """Weights of the inputs by name, for weights (count, n, n, 6) of the table: a result changes by the real part of the sum of weights times changes."""
        return dict(zip(self.inputs, tape.reverse(self.result, weights, list(self.inputs.values()))))
