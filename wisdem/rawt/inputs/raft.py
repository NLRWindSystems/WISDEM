"""Input files of RAFT, https://github.com/WISDEM/RAFT."""

import warnings

import numpy as np

from ..turbine import Blade, Case, Control, Member, Mooring, NacelleAssembly, Rotor, Turbine, Waves
from .common import array, blade_polars, number, read_frequencies, read_site

DEG = np.pi / 180
_SITE = dict(water_depth="depth", rho_water="rho_water", rho_air="rho_air", mu_air="mu_air", shearExp="shear", shearExp_air="shear", mu_water="mu_water", g="gravity")


def _one(x, what):
    """RAFT takes a list with a value for each rotor."""
    if isinstance(x, list):
        if len(x) != 1:
            raise ValueError("RAWT analyses single turbines, but {} has {} entries".format(what, len(x)))
        x = x[0]
    return x


def _turn(p, heading):
    c, s = np.cos(heading * DEG), np.sin(heading * DEG)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])


def _pair(m, name, n, default):
    """Coefficients (n, 2) in the two transverse directions, from one value, two directions, n positions or both."""
    x = array(m.get(name, default))
    if x.ndim == 1 and len(x) != 2:  # two values are directions, as in RAFT
        x = x[:, None]
    return array(x, (n, 2))


def _members(m, part, potential):
    headings = m.get("heading", 0.0)
    several = isinstance(headings, list)
    st = array(m["stations"])
    n, s = len(st), (array(m["stations"]) - st[0]) / (st[-1] - st[0])
    size = st[-1] - st[0]
    round_ = str(m["shape"])[0].lower() == "c"
    outer = array(m["d"], n) if round_ else array(m["d"], (n, 2))
    fill, rho = array(m.get("l_fill", 0.0), n - 1), array(m.get("rho_fill", 1025.0), n - 1)
    ballast = [(s[i], s[i] + fill[i] / size, rho[i]) for i in range(n - 1) if fill[i] > 0]
    where = array(m.get("cap_stations", [])).ravel()
    k = len(where)
    inner = array(m.get("cap_d_in", 0.0), k if round_ else (k, 2)) if k else []
    caps = [((w - st[0]) / size, t, d) for w, t, d in zip(where, array(m.get("cap_t", 0.0), k), inner)]
    out = []
    for i, h in enumerate(headings if several else [headings]):
        ends = np.array([_turn(array(m[e]), number(h)) for e in ("rA", "rB")])
        upright = np.allclose(ends[0, :2], ends[1, :2])
        if not round_:
            # RAFT's first size is normal to p1 (its pull request 113 makes this so everywhere), the first one here lies along p1
            sizes, inside = outer[:, ::-1], [(w, t, np.ravel(x)[::-1]) for w, t, x in caps]
        else:
            sizes, inside = outer, caps
        out.append(Member(
            name="{}{}".format(m["name"], i + 1 if several else ""), part=part, ends=ends, s=s.copy(), outer=sizes.copy(), t=array(m.get("t", 0.0), n),
            E=array(m.get("E", 2.1e11), n), G=array(m.get("G", 8.08e10), n), rho=array(m.get("rho_shell", 8500.0), n),
            Cd=_pair(m, "Cd", n, 0.6), Ca=_pair(m, "Ca", n, 0.97),
            Cd_axial=array(m.get("Cd_q", 0.0), n), Ca_axial=array(m.get("Ca_q", 0.0), n),
            Cd_end=_ends(m, "CdEnd", n), Ca_end=_ends(m, "CaEnd", n),
            # the turn of upright members follows their heading
            gamma=0.0 if round_ else number(m.get("gamma", 0.0)) + (number(h) if upright else 0.0),
            rigid=str(m.get("type", "rigid")) != "beam", panels=potential == 2 or (potential == 0 and bool(m.get("potMod", False))),
            diffraction=bool(m.get("MCF", False)) and round_, ballast=list(ballast), caps=list(inside)))
    return out


def _ends(m, name, n):
    x = array(m.get(name, 0.6))
    return np.interp(np.linspace(0, 1, n), [0, 1], x) if x.shape == (2,) else array(x, n)


def _rotor(t, n_sections):
    b = _one(t["blade"], "blade")
    get = lambda k, default=0.0: number(_one(t.get(k, default), k))
    Rhub, Rtip = get("Rhub"), number(b["Rtip"])
    n = n_sections or int(b.get("nr", 20))
    x = (np.arange(n) + 0.5) / n
    r, table = Rhub + x * (Rtip - Rhub), array(b["geometry"])
    chord, twist, curve, sweep = (np.interp(r, table[:, 0], table[:, i]) for i in (1, 2, 3, 4))
    polars = {}
    for a in t["airfoils"]:
        d = array(a["data"])
        polars[a["name"]] = (number(a["relative_thickness"]), np.array([1e6]), [d[:, :4].T])
    where, names = zip(*b["airfoils"])
    alpha, Re, cl, cd, cm = blade_polars(array(where), names, polars, x)
    overhang = get("overhang")
    upwind = overhang <= 0
    side = -1.0 if upwind else 1.0  # RAFT's angles are positive for downwind turbines
    blade = Blade(r, chord, twist, curve, sweep, Rhub, Rtip, number(b.get("precurveTip", 0.0)), number(b.get("presweepTip", 0.0)), alpha, Re, cl, cd, cm)
    ops = _one(t.get("wt_ops", {}), "wt_ops")
    lists = {k: array(ops[v]) if v in ops else None for k, v in dict(U="v", Omega="omega_op", pitch="pitch_op").items()}
    tilt = side * get("shaft_tilt")
    hub = get("hHub") if "hHub" in t else array(_one(t["rRNA"], "rRNA") if np.ndim(t["rRNA"]) == 2 else t["rRNA"])[2] + abs(overhang) * np.sin(tilt * DEG)
    # RAFT measures the overhang along the shaft
    return Rotor(blade, int(get("nBlades", 3)), side * get("precone"), tilt, float(hub), abs(overhang) * np.cos(tilt * DEG), upwind,
                 get("gear_ratio", 1.0), inertia=get("I_drivetrain") or None, **lists)


def _control(t):
    if "pitch_control" not in t:
        return None
    p, q = t["pitch_control"], t.get("torque_control", {})
    return Control(array(p["GS_Angles"]) / DEG, array(p["GS_Kp"]), array(p["GS_Ki"]), number(q.get("VS_KP", 0.0)), number(q.get("VS_KI", 0.0)),
                   number(p.get("Fl_Kp", 0.0)))


def _cases(c):
    names = dict(wind_speed="wind_speed", wind_heading="wind_heading", turbulence="turbulence", turbine_status="status", yaw_misalign="yaw",
                 current_speed="current", current_heading="current_heading")
    sea = dict(wave_spectrum="spectrum", wave_period="period", wave_height="height", wave_heading="heading", wave_gamma="gamma")
    out = []
    for row in c["data"]:
        d = dict(zip(c["keys"], row))
        case = Case(**{new: d[old] if old in ("turbine_status", "turbulence") else number(d[old]) for old, new in names.items() if old in d})
        if isinstance(case.turbulence, str):  # RAFT writes IB_NTM: turbine class, turbulence class and wind model
            head, _, model = case.turbulence.partition("_")
            if model not in ("", "NTM"):
                warnings.warn("RAWT reads the turbulence class of {}, not its wind model".format(case.turbulence))
            case.turbulence = head.lstrip("IV") or head
        # several seas are lists
        w = {new: d[old] for old, new in sea.items() if old in d}
        n = max([len(v) for v in w.values() if isinstance(v, list)], default=1)
        for w in [{k: v[i] if isinstance(v, list) else v for k, v in w.items()} for i in range(n)] if w else []:
            if str(w.get("spectrum", "")).lower() in ("still", "none") or not number(w.get("height", 0.0)):
                continue
            gamma = w.pop("gamma", 0)
            w = {k: v if k == "spectrum" else number(v) for k, v in w.items()}
            case.waves.append(Waves(**w, gamma=number(gamma) or None))
        out.append(case)
    return out


def _mooring(m):
    if not m or not m.get("lines"):
        return None
    if "line_types" not in m or "points" not in m:
        warnings.warn("the mooring system of this file is not read: it is not a list of points and lines")
        return None
    points = [{**p, "location": array(p["location"])} for p in m["points"]]
    lines = [dict(name=x["name"], ends=(x["endA"], x["endB"]), type=x["type"], length=number(x["length"])) for x in m["lines"]]
    types = {x["name"]: {k: v if k == "name" else number(v) for k, v in x.items()} for x in m["line_types"]}
    return Mooring(points, lines, types)


def from_raft(d, options, n_sections=None):
    """`Turbine` from the content of a RAFT file."""
    if len(d.get("array", {}).get("data", [0])) > 1 or "turbines" in d or "platforms" in d:
        raise ValueError("RAWT analyses single turbines, not arrays")
    if d.get("joints"):
        warnings.warn("joints of this file are not read: members are joined where they touch")
    t, p = d.get("turbine"), d.get("platform") or {}
    if t and int(t.get("nrotors", 1)) != 1:
        raise ValueError("RAWT analyses turbines with one rotor")
    site = {**(t or {}).get("env", {}), **d.get("site", {})}
    site = {_SITE[k]: v for k, v in site.items() if k in _SITE} | ({"rho_air": t["env"]["rho"]} if t and "rho" in t.get("env", {}) and "rho_air" not in site else {})
    potential = int(p.get("potModMaster", 0))
    # potModMaster: 0 as given for each member, 1 none, 2 and 3 all
    potential = 2 if potential >= 2 else potential
    members = [x for m in p.get("members", []) for x in _members(m, "platform", potential)]
    rotor = control = nacelle = None
    if t:
        for m in t["tower"] if isinstance(t["tower"], list) else [t["tower"]]:
            members += _members(m, "tower", 1)
        if "nacelle" in t:
            warnings.warn("the outer shape of the nacelle is not used")
        rotor, control = _rotor(t, n_sections), _control(t)
        get = lambda k: number(_one(t.get(k, 0.0), k))
        # the center of mass lies on the shaft, which falls in the direction of the wind for upwind turbines
        x, tilt = get("xCG_RNA"), rotor.tilt * DEG
        sign = -1.0 if rotor.upwind else 1.0
        base = rotor.hub_height - rotor.overhang * np.tan(tilt)
        top = max(m.ends[:, 2].max() for m in members if m.part == "tower")
        nacelle = NacelleAssembly(get("mRNA"), np.array([x * np.cos(tilt), 0.0, base - top + sign * x * np.sin(tilt)]), np.array([get("IxRNA"), get("IrRNA"), get("IrRNA"), 0, 0, 0]))
    depth = (d.get("mooring") or {}).get("water_depth")
    if depth is not None and "water_depth" in d.get("site", {}) and number(depth) != number(d["site"]["water_depth"]) and "depth" not in options.get("site", {}):
        warnings.warn("the water depth is {} m in 'site', which is used, and {} m in 'mooring'".format(d["site"]["water_depth"], depth))
    stiffness = None
    if any(p.get(k) for k in ("yaw_stiffness", "yaw stiffness")):
        stiffness = np.zeros((6, 6))
        stiffness[5, 5] = number(p.get("yaw_stiffness", p.get("yaw stiffness")))
    s = d.get("settings", {})
    f = read_frequencies(dict(min=s["min_freq"], max=s["max_freq"])) if "min_freq" in s and "max_freq" in s else None
    return Turbine(str(d.get("name", "")), "floating", members, read_site({**site, **options.get("site", {})}), _cases(d["cases"]) if "cases" in d else [], f,
                   rotor, control, nacelle, _mooring(d.get("mooring")), platform_stiffness=stiffness)
