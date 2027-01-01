"""Parts that both formats share."""

import copy
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import PchipInterpolator

from ..turbine import BladeStructure, Case, NacelleAssembly, Waves

STEEL = dict(E=2.0e11, nu=0.3, rho=7850.0)
KNOWN = ("site", "cases", "frequencies", "rna", "rotor", "blade", "control", "tower", "monopile", "platform")
# Fine between grid points for angles at which rotors operate
ALPHA = np.unique(np.concatenate((np.linspace(-180, -30, 51), np.linspace(-30, 30, 121), np.linspace(30, 180, 51))))


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def load(source):
    """Content of a yaml file, and its name.  A dictionary is copied."""
    if isinstance(source, dict):
        return copy.deepcopy(source), source.get("name", "dictionary")
    with open(source, encoding="utf-8") as f:
        data = yaml.load(f, Loader=_Loader)
    if not isinstance(data, dict):
        raise ValueError("{} has no named entries".format(source))
    return data, Path(source).name


def number(x):
    """A float, also from text such as 1500.0E3, which yaml does not take for a number."""
    return float(x)


def array(x, shape=None):
    x = np.array(x, dtype=float)
    return x if shape is None else np.broadcast_to(x, shape).copy()


def blade_polars(position, names, tables, grid, thickness=None):
    """Airfoil tables at the blade sections, interpolated over the relative thickness as WISDEM and RAFT do.

    Parameters
    ----------
    position, names
        airfoils along the blade
    tables : dict
        by name: (relative thickness, Reynolds numbers, list of (alpha (deg), cl, cd, cm) for each of them)
    grid
        positions of the sections
    thickness
        relative thickness of the sections, by default from the airfoils

    Returns
    -------
    alpha, Re, cl, cd, cm
    """
    rel = np.array([tables[n][0] for n in names])
    if thickness is None:
        first = np.unique(position, return_index=True)[1]
        thickness = PchipInterpolator(np.asarray(position)[first], rel[first])(grid)
    Re = np.unique(np.concatenate([tables[n][1] for n in names]))
    values = {}
    for n in dict.fromkeys(names):
        curves = []
        for alpha, *c in tables[n][2]:
            c = np.array([np.interp(ALPHA, alpha, y) for y in c])
            c[:, 0] = c[:, -1]  # the same flow
            curves.append(c)
        # the nearest table outside of the given Reynolds numbers
        curves = np.array(curves)
        own = np.log(tables[n][1])
        y = np.array([[np.interp(np.log(Re), own, curves[:, k, a]) for a in range(len(ALPHA))] for k in range(3)])
        values.setdefault(tables[n][0], y)
    known = np.array(sorted(values))
    if len(known) == 1:
        c = np.broadcast_to(values[known[0]], (len(grid), 3, len(ALPHA), len(Re)))
    else:
        c = PchipInterpolator(known, np.array([values[k] for k in known]))(np.clip(thickness, known[0], known[-1]))
    return ALPHA.copy(), Re, c[:, 0].copy(), c[:, 1].copy(), c[:, 2].copy()


def read_case(c):
    """A load case from a dictionary with the names of `Case`, with waves as one dictionary or a list."""
    c = dict(c)
    waves = c.pop("waves", None) or []
    waves = [waves] if isinstance(waves, dict) else waves
    unknown = set(c) - {f.name for f in fields(Case)}
    if unknown:
        raise ValueError("unknown entries in a load case: {}".format(", ".join(sorted(unknown))))
    for k, v in c.items():
        if k != "status" and not (k == "turbulence" and isinstance(v, str)):
            c[k] = number(v)
    return Case(waves=[Waves(**w) for w in waves], **c)


def read_frequencies(f):
    """Hz, from a list or from min, max and optionally step, which is min by default as in RAFT."""
    if isinstance(f, dict):
        low, high = number(f["min"]), number(f["max"])
        step = number(f.get("step", low))
        return low + step * np.arange(int(np.floor((high - low) / step + 1e-6)) + 1)
    return array(f)


def read_nacelle(r):
    return NacelleAssembly(number(r["mass"]), array(r.get("cg", 0.0), 3), np.append(array(r.get("inertia", 0.0), np.shape(r.get("inertia")) or 3), np.zeros(6))[:6])


def read_blade_structure(b):
    """Masses and stiffness of a blade from a dictionary with the names of `BladeStructure`."""
    unknown = set(b) - {f.name for f in fields(BladeStructure)}
    if unknown:
        raise ValueError("unknown entries of the blade: {}".format(", ".join(sorted(unknown))))
    b = {k: number(v) if k == "damping" else array(v) for k, v in b.items()}
    if any(v.shape != b["grid"].shape for k, v in b.items() if k != "damping") or b["grid"][0] != 0 or b["grid"][-1] != 1 or np.any(np.diff(b["grid"]) <= 0):
        raise ValueError("the grid of the blade must grow from 0 to 1, with a value of each property at each position")
    return BladeStructure(**b)


def merge(turbine, options):
    """Values of the options replace those of the file."""
    unknown = set(options) - set(KNOWN)
    if unknown:
        raise ValueError("unknown options: {}".format(", ".join(sorted(unknown))))
    if "cases" in options:
        turbine.cases = [read_case(c) for c in options["cases"]]
    if "frequencies" in options:
        turbine.frequencies = read_frequencies(options["frequencies"])
    if "rna" in options:
        turbine.nacelle = read_nacelle(options["rna"])
    if "blade" in options:
        if turbine.rotor is None:
            raise ValueError("the turbine has no rotor for the blade")
        turbine.rotor.blade.structure = read_blade_structure(options["blade"])
    for part in ("rotor", "control"):
        for k, v in options.get(part, {}).items():
            target = getattr(turbine, part)
            if target is None or not hasattr(target, k):
                raise ValueError("the turbine has no {}: {}".format(part, k))
            setattr(target, k, array(v) if isinstance(v, list) else v if isinstance(v, bool) or v is None else number(v))
    for part in ("tower", "monopile", "platform"):  # Cd, Ca, rigid ... for all members of a part
        for k, v in options.get(part, {}).items():
            for m in turbine.part(part):
                old = getattr(m, k)  # an unknown name is an error
                if isinstance(old, np.ndarray):
                    v2 = array(v)
                    v = (v2[:, None] if v2.ndim == 1 and old.ndim == 2 and len(v2) == len(old) and len(v2) != 2 else v2) * np.ones(old.shape)
                elif isinstance(old, bool) and not isinstance(v, bool):
                    raise ValueError("{}: {} must be true or false".format(part, k))
                setattr(m, k, v)
    return turbine


def read_site(values, depth=None):
    from ..turbine import Site

    values = dict(values)
    unknown = set(values) - {f.name for f in fields(Site)}
    if unknown:
        raise ValueError("unknown entries of the site: {}".format(", ".join(sorted(unknown))))
    site = Site(**{k: None if v is None else array(v) if k == "foundation" else v if k == "soil_profile" else number(v) for k, v in values.items()})
    if site.depth is None:
        site.depth = depth
    return site
