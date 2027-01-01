"""windIO turbine files, https://github.com/IEAWindSystems/windIO, version 2."""

import warnings

import numpy as np

from ..turbine import Blade, BladeStructure, Control, Member, Mooring, Rotor, Turbine
from .common import STEEL, array, blade_polars, number, read_nacelle, read_site

DEG, RPM = np.pi / 180, np.pi / 30


def _materials(d):
    out = {}
    for m in d.get("materials", []):
        if np.ndim(m.get("E", 0.0)) == 0:
            E, nu = number(m.get("E", STEEL["E"])), number(m.get("nu", STEEL["nu"]))
            out[m["name"]] = dict(E=E, G=number(m["G"]) if np.ndim(m.get("G", [])) == 0 else E / (2 * (1 + nu)), rho=number(m.get("rho", STEEL["rho"])))
        else:
            out[m["name"]] = dict(E=None, G=None, rho=number(m.get("rho", STEEL["rho"])))  # composites are no use for tubes
    return out


def _at(curve, s):
    return np.interp(s, array(curve["grid"]), array(curve["values"]))


def _wall(structure, materials, grids, factor):
    """Positions, thickness and mean material of layers that lie on top of each other."""
    layers = structure["layers"]
    s = np.unique(np.concatenate(grids + [array(x["thickness"]["grid"]) for x in layers]))
    t = np.array([_at(x["thickness"], s) for x in layers])
    total = t.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError("walls of tubes need a thickness everywhere")
    mats = [materials[x["material"]] for x in layers]
    if any(m["E"] is None for m in mats):
        raise ValueError("walls of tubes need isotropic materials")
    mean = {k: np.array([m[k] for m in mats]) @ t / total for k in ("E", "G", "rho")}
    return s, total, mean["E"], mean["G"], mean["rho"] * factor


def _column(c, name, materials):
    """Tower or monopile."""
    axis = {k: c["reference_axis"][k] for k in "xyz"}
    grids = [array(axis["z"]["grid"]), array(c["outer_shape"]["outer_diameter"]["grid"])]
    s, t, E, G, rho = _wall(c["structure"], materials, grids, number(c["structure"].get("outfitting_factor", 1.0)))
    p = np.array([_at(axis[k], s) for k in "xyz"]).T
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))))
    if not np.allclose(p, p[0] + (p[-1] - p[0]) * (along / along[-1])[:, None], atol=1e-6 * along[-1]):
        raise ValueError("the axis of the {} must be straight".format(name))
    shape, n = c["outer_shape"], len(s)
    drag = _at(shape["cd"], s) if "cd" in shape else np.full(n, 0.5)
    return Member(name, name, p[[0, -1]], along / along[-1], _at(shape["outer_diameter"], s), t, E, G, rho, np.repeat(drag[:, None], 2, axis=1), np.ones((n, 2)),
                  np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), diffraction=name == "monopile", flooded=name == "monopile")


def _platform(c, materials):
    place = {}
    for j in c["joints"]:
        x = array(j["location"])
        if j.get("cylindrical"):
            x = np.array([x[0] * np.cos(x[1] * DEG), x[0] * np.sin(x[1] * DEG), x[2]])
        place[j["name"]] = x
    waiting = list(c["members"])
    while waiting:  # joints along a member are known when those at its ends are
        left = [m for m in waiting if not (m["joint1"] in place and m["joint2"] in place)]
        if len(left) == len(waiting):
            raise ValueError("no position for the joints of members {}".format(", ".join(m["name"] for m in left)))
        for m in waiting:
            if m in left:
                continue
            for j in m.get("axial_joints", []):
                place[j["name"]] = place[m["joint1"]] + number(j["grid"]) * (place[m["joint2"]] - place[m["joint1"]])
        waiting = left
    out = []
    for m in c["members"]:
        shape, inside = m["outer_shape"], m["structure"]
        round_ = shape["shape"] == "circular"
        if not round_ and shape["shape"] != "rectangular":
            raise ValueError("member {}: cross sections must be circular or rectangular".format(m["name"]))
        sizes = [shape["outer_diameter"]] if round_ else [shape["side_length_a"], shape["side_length_b"]]
        s, t, E, G, rho = _wall(inside, materials, [array(x["grid"]) for x in sizes], number(inside.get("outfitting_factor", 1.0)))
        n = len(s)
        outer = np.array([_at(x, s) for x in sizes])
        outer = outer[0] if round_ else outer.T
        side = lambda k, default: np.stack([_coefficient(m.get(k if round_ else k + x, m.get(k, default)), s) for x in ("a", "b")], axis=1)
        ends = np.array([place[m["joint1"]], place[m["joint2"]]])
        length, ballast, caps = np.linalg.norm(ends[1] - ends[0]), [], []
        for b in inside.get("ballast", []):
            g = array(b["grid"])
            if b["variable_flag"]:
                ballast.append((g[0], g[-1], None))
                continue
            # fill from the bottom of the space up to the given volume
            fine = np.linspace(g[0], g[-1], 401)
            if round_:
                area = np.pi / 4 * (np.interp(fine, s, outer) - 2 * np.interp(fine, s, t)) ** 2
            else:
                area = np.prod([np.interp(fine, s, outer[:, i]) - 2 * np.interp(fine, s, t) for i in (0, 1)], axis=0)
            volume = np.concatenate(([0.0], np.cumsum(0.5 * (area[1:] + area[:-1]) * np.diff(fine) * length)))
            if number(b["volume"]) > volume[-1] * (1 + 1e-6):
                warnings.warn("the ballast of member {} does not fit into its space".format(m["name"]))
            if number(b["volume"]) > 0:
                ballast.append((g[0], float(np.interp(number(b["volume"]), volume, fine)), materials[b["material"]]["rho"]))
        if "bulkhead" in inside:
            b = inside["bulkhead"]["thickness"]
            caps = [(x, v, 0.0 if round_ else np.zeros(2)) for x, v in zip(array(b["grid"]), array(b["values"])) if v > 0]
        for k in ("ring_stiffeners", "longitudinal_stiffeners"):
            if k in inside:
                warnings.warn("member {}: {} are not read; use outfitting_factor for their mass".format(m["name"], k.replace("_", " ")))
        out.append(Member(m["name"], "platform", ends, s, outer, t, E, G, rho, side("Cd", 0.8), side("Ca", 1.0), np.zeros(n), np.zeros(n), np.full(n, 0.6), np.full(n, 0.6),
                          number(m.get("angles", [0.0])[0]) if not round_ else 0.0, rigid=True, ballast=ballast, caps=caps))
    top = [j["name"] for j in c["joints"] if j.get("transition")]
    return out, place, place[top[0]] if top else None


def _coefficient(c, s):
    return _at(c, s) if isinstance(c, dict) else array(c, len(s))


# Lines by material, for the nominal diameter d (m): mass / d^2, diameter of the volume / d, EA / d^2 and EA / d^3, from the library of MoorPy
LINES = dict(chain=(20.0e3, 1.80, 85.6e9, -3.93e7), chain_stud=(21.9e3, 1.89, 88.0e9, 0.0), wire=(5293.0, 1.18, 97.1e9, 0.0),
             polyester=(679.0, (4 * 679 / (np.pi * 1380)) ** 0.5, 14 * 308e6, 0.0), nylon=(585.0, (4 * 585 / (np.pi * 1140)) ** 0.5, 5 * 207e6, 5 * 230e6))


def _line_type(x):
    """windIO gives the mass and stiffness only of custom lines.  The diameter is that of the volume, as in WISDEM."""
    out = {k: v if isinstance(v, str) else number(v) for k, v in x.items()}
    if "mass_density" not in out or "stiffness" not in out:
        kind = str(x.get("type", "")).lower()
        kind = "chain_stud" if kind in ("chain_stud", "chain_studlink", "chain_stud_link") else kind
        if kind not in LINES:
            raise ValueError("line type {}: give mass_density and stiffness, or one of the types {}".format(x["name"], ", ".join(LINES)))
        mass, ratio, a, b = LINES[kind]
        d = out["diameter"] / ratio
        out = {"mass_density": mass * d**2, "stiffness": a * d**2 + b * d**3} | out
    return out


def _mooring(m, place):
    points = []
    for n in m["nodes"]:
        x = place[n["joint"]] if "joint" in n else array(n["location"])
        points.append({**{k: v for k, v in n.items() if k not in ("node_type", "joint", "location")}, "type": {"connection": "free"}.get(n["node_type"], n["node_type"]), "location": x})
    lines = [dict(name=x["name"], ends=(x["node1"], x["node2"]), type=x["line_type"], length=number(x["unstretched_length"])) for x in m["lines"]]
    types = {x["name"]: _line_type(x) for x in m["line_types"]}
    return Mooring(points, lines, types)


def _blade_structure(b):
    """From the matrices of the cross sections.  These have x toward the suction side and y toward the trailing edge, and turn with the twist."""
    own = b["structure"].get("elastic_properties")
    if not own or "stiffness_matrix" not in own or "inertia_matrix" not in own:
        return None
    K, M = own["stiffness_matrix"], own["inertia_matrix"]
    s = np.unique(np.concatenate((array(K["grid"]), array(M["grid"]))))
    at = lambda m, k: np.interp(s, array(m["grid"]), array(m[k]))
    out = BladeStructure(s, at(M, "mass"), at(K, "K55"), at(K, "K44"), _at(b["outer_shape"]["twist"], s), -at(K, "K45"))
    shape = b["outer_shape"]
    if "section_offset_y" in shape and all(k in M for k in ("cm_x", "cm_y", "i_edge", "i_flap", "i_cp")) and "K66" in K:
        out.section_stiffness, out.section_inertia = (np.zeros((len(s), 6, 6)) for _ in range(2))
        for i in range(6):
            for j in range(i, 6):
                out.section_stiffness[:, i, j] = out.section_stiffness[:, j, i] = at(K, "K{}{}".format(i + 1, j + 1))
        m, x, y = (at(M, k) for k in ("mass", "cm_x", "cm_y"))
        for i, j, v in ((0, 0, m), (1, 1, m), (2, 2, m), (0, 5, -m * y), (1, 5, m * x), (2, 3, m * y), (2, 4, -m * x), (3, 3, at(M, "i_edge")), (4, 4, at(M, "i_flap")),
                        (3, 4, -at(M, "i_cp")), (5, 5, at(M, "i_edge") + at(M, "i_flap"))):
            out.section_inertia[:, i, j] = out.section_inertia[:, j, i] = v
        out.aerodynamic_center = 0.25 * _at(shape["chord"], s) - _at(shape["section_offset_y"], s)
    return out


def _rotor(d, n_sections):
    a, c = d["assembly"], d["components"]
    b, hub, nacelle = c["blade"], c["hub"], c["drivetrain"]
    shape, axis = b["outer_shape"], b["reference_axis"]
    x = (np.arange(n_sections) + 0.5) / n_sections
    Rhub, cone = 0.5 * number(hub["diameter"]), number(hub.get("cone_angle", 0.0))
    z = array(axis["z"]["values"])
    # as WISDEM: the length follows the rotor diameter, if given
    length = number(a["rotor_diameter"]) / (2 * np.cos(cone * DEG)) - Rhub if a.get("rotor_diameter") else z[-1]
    r = Rhub + _at(axis["z"], x) * length / z[-1]
    tables = {}
    for f in d["airfoils"]:
        curves = []
        for p in f["polars"]:
            for q in p["re_sets"]:
                # a common grid for the three curves
                g = np.unique(np.concatenate([array(q[k]["grid"]) for k in ("cl", "cd", "cm")]))
                curves.append((number(q["re"]), (g, *(_at(q[k], g) for k in ("cl", "cd", "cm")))))
        by_re = dict(sorted(curves[::-1], key=lambda i: i[0]))  # the first configuration, if there are several
        tables[f["name"]] = (number(f["rthick"]), np.array(list(by_re)), list(by_re.values()))
    place = array([f["spanwise_position"] for f in shape["airfoils"]])
    names = [f["name"] for f in shape["airfoils"]]
    thick = _at(shape["rthick"], x) if "rthick" in shape else None
    alpha, Re, cl, cd, cm = blade_polars(place, names, tables, x, thick)
    blade = Blade(r, _at(shape["chord"], x), _at(shape["twist"], x), _at(axis["x"], x), _at(axis["y"], x), Rhub, Rhub + length, array(axis["x"]["values"])[-1],
                  array(axis["y"]["values"])[-1], alpha, Re, cl, cd, cm, _blade_structure(b))
    o, u = nacelle["outer_shape"], d.get("control", {})
    upwind = str(a.get("rotor_orientation", "upwind")).lower() == "upwind"
    return Rotor(blade, int(a.get("number_of_blades", 3)), cone, number(o["uptilt"]), number(a["hub_height"]), number(o["overhang"]), upwind,
                 number(nacelle.get("gearbox", {}).get("gear_ratio", 1.0)), number(a["rated_power"]) if "rated_power" in a else None,
                 number(u["rated_rotor_speed"]) if "rated_rotor_speed" in u else None)


def _control(u):
    if "pitch_kp" not in u:
        return None
    p, i = u["pitch_kp"], u["pitch_ki"]
    angle = array(p["pitch_angle"])
    # windIO: deg of pitch and Nm of torque per rpm of the generator
    corner = number(u.get("lpf_frequency", 0.0)) or None  # rad/s
    return Control(angle, array(p["kp"]) * DEG / RPM, np.interp(angle, array(i["pitch_angle"]), array(i["ki"])) * DEG / RPM,
                   number(u.get("gen_torque_kp", 0.0)) / RPM, number(u.get("gen_torque_ki", 0.0)) / RPM, fine_pitch=number(u.get("fine_pitch", 0.0)),
                   constant_power=bool(number(u.get("constant_power", 0.0))), speed_filter=corner, speed_damping=number(u.get("lpf_damping", 0.0)) or None)


def from_windio(d, options, n_sections=None):
    """`Turbine` from the content of a windIO file."""
    c = d["components"]
    materials = _materials(d)
    if "jacket" in c:
        raise ValueError("RAWT has no jackets yet")
    support = "floating" if "floating_platform" in c else "monopile" if "monopile" in c else "onshore"
    members, place, mooring, joint = [], {}, None, None
    masses, transition = [], 0.0
    if support == "floating":
        platform, place, joint = _platform(c["floating_platform"], materials)
        members += platform
        transition = number(c["floating_platform"].get("transition_piece_mass", 0.0))
        if "mooring" in c:
            mooring = _mooring(c["mooring"], place)
    elif support == "monopile":
        pile = _column(c["monopile"], "monopile", materials)
        members.append(pile)
        transition = number(c["monopile"].get("transition_piece_mass", 0.0))
        base = number(c["monopile"].get("gravity_foundation_mass", 0.0))
        if base:
            masses.append((base, pile.ends[0].copy()))
        joint = pile.ends[1]
    if "tower" in c:
        tower = _column(c["tower"], "tower", materials)
        if joint is not None and np.linalg.norm(tower.ends[0] - joint) > 0.01:
            warnings.warn("the foot of the tower, z = {:.2f} m, is not at the top of the support, z = {:.2f} m".format(tower.ends[0, 2], joint[2]))
        members.append(tower)
    rotor = _rotor(d, n_sections or 30) if "blade" in c and "hub" in c and "drivetrain" in c else None
    nacelle = None
    own = c.get("drivetrain", {}).get("elastic_properties")
    if own and "rna" not in options:
        warnings.warn("elastic_properties of the drivetrain leave out the hub and blades: give the option rna for all of them")
        nacelle = read_nacelle(dict(mass=own["mass"], cg=own["location"], inertia=own["inertia"]))
    return Turbine(str(d.get("name", "")), support, members, read_site(options.get("site", {})), [], None, rotor, _control(d.get("control", {})), nacelle, mooring,
                   transition, masses)
