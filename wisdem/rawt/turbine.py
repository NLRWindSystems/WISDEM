"""Description of a turbine: the same for all input formats.

Axes: x downwind, y to the left seen from upwind, z up from the ground or the still water.  SI units, angles in degrees.
"""

from dataclasses import dataclass, field

import numpy as np

SUPPORTS = ("onshore", "monopile", "floating")


@dataclass
class BladeStructure:
    """Masses and stiffness along a blade, linear between the positions."""

    grid: np.ndarray  # from 0 at the root to 1 at the tip
    mass: np.ndarray  # kg/m
    flap_stiffness: np.ndarray  # N m^2, against bending across the direction of the twist
    edge_stiffness: np.ndarray
    twist: np.ndarray  # deg, of these directions, as the twist of the chord
    cross_stiffness: np.ndarray = None  # between the two directions
    damping: float = 0.005  # ratio to critical damping
    # only for the deflected shape, see `deflection`: matrices (6, 6) of each section with the order force x, y, z, moment x, y, z,
    # x to the suction side, y to the trailing edge and z to the tip; and the aerodynamic center (m, along y) from the axis of the blade
    section_stiffness: np.ndarray = None
    section_inertia: np.ndarray = None
    aerodynamic_center: np.ndarray = None

    def __post_init__(self):
        if self.cross_stiffness is None:
            self.cross_stiffness = np.zeros(len(self.grid))


@dataclass
class Blade:
    """Outer shape of a blade at its sections, and the airfoil tables of each section."""

    r: np.ndarray  # from the center of the hub, along the pitch axis
    chord: np.ndarray
    twist: np.ndarray
    precurve: np.ndarray  # negative upwind
    presweep: np.ndarray
    Rhub: float
    Rtip: float
    precurve_tip: float
    presweep_tip: float
    alpha: np.ndarray
    Re: np.ndarray
    cl: np.ndarray  # (section, alpha, Re)
    cd: np.ndarray
    cm: np.ndarray
    structure: BladeStructure | None = None


@dataclass
class Rotor:
    blade: Blade
    n_blades: int
    precone: float  # positive for blades that lean away from the tower
    tilt: float  # upward tilt of the shaft on the side of the rotor
    hub_height: float
    overhang: float  # horizontal distance from the tower axis to the hub
    upwind: bool = True
    gear_ratio: float = 1.0
    rated_power: float | None = None
    rated_speed: float | None = None  # rpm
    inertia: float | None = None  # of blades and hub about the shaft
    hub_mass: float = 0.0  # without the blades, only for loads in the shaft
    generator_inertia: float = 0.0  # on the side of the rotor: times the gear ratio squared
    efficiency: float = 1.0  # electrical power / power of the rotor
    tip_speed_ratio: float | None = None  # below rated power, None: the one with the most power
    # steady operation, if given: wind speed, rotor speed (rpm), pitch
    U: np.ndarray | None = None
    Omega: np.ndarray | None = None
    pitch: np.ndarray | None = None


@dataclass
class Control:
    """Gains of ROSCO: the input is the speed of the generator (rad/s), outputs are pitch (rad) and generator torque (Nm)."""

    pitch_angle: np.ndarray  # deg, at which the gains are given
    pitch_kp: np.ndarray  # s
    pitch_ki: np.ndarray
    torque_kp: float = 0.0  # Nm / (rad/s)
    torque_ki: float = 0.0  # Nm / rad
    float_kp: float = 0.0  # s, pitch from the rate of rotation of the nacelle
    fine_pitch: float = 0.0
    constant_power: bool = False  # above rated power, instead of constant torque
    speed_filter: float | None = None  # rad/s, corner of the low-pass filter of the measured speed
    speed_damping: float | None = None  # damping ratio of this filter if it is of second order; None: first order
    float_filter: float | None = None  # rad/s, corner of the second-order low-pass filter of the motion of the nacelle
    float_damping: float = 1.0  # damping ratio of this filter
    setpoint_gain: float = 1.0  # SS_VSGain: how far the speed that the torque control aims for is lower if the pitch angle is above its limit, see `control.Controller`
    setpoint_filter: float | None = 0.6283  # rad/s, corner of the first-order low-pass filter for that
    float_high_pass: float | None = None  # rad/s, corner of the first-order high-pass filter of the motion of the nacelle


@dataclass
class NacelleAssembly:
    """Mass of nacelle, hub and blades."""

    mass: float
    cg: np.ndarray  # from the top of the tower
    inertia: np.ndarray  # about the center of mass: xx, yy, zz, xy, xz, yz


@dataclass
class Member:
    """A tower, pile, column or pontoon: a tube with a straight axis.

    Values are given at positions s from 0 to 1 and are linear in between.  Repeated positions are steps.
    """

    name: str
    part: str  # tower, monopile or platform
    ends: np.ndarray  # (2, 3)
    s: np.ndarray
    # diameters (n,), or two sides of a rectangle (n, 2): the first lies in the vertical plane through the axis, or along x if upright, before gamma
    outer: np.ndarray
    t: np.ndarray
    E: np.ndarray
    G: np.ndarray
    rho: np.ndarray  # includes flanges, paint and equipment
    Cd: np.ndarray  # (n, 2), in both transverse directions
    Ca: np.ndarray
    Cd_axial: np.ndarray = None
    Ca_axial: np.ndarray = None
    Cd_end: np.ndarray = None
    Ca_end: np.ndarray = None
    gamma: float = 0.0  # turn of the cross section about the axis
    rigid: bool = False
    panels: bool = False  # hydrodynamic loads from the panel method
    diffraction: bool = False  # MacCamy-Fuchs correction of strip theory
    flooded: bool = False  # sea water inside, up to the still water level
    ballast: list = field(default_factory=list)  # (s1, s2, density), density None if variable
    caps: list = field(default_factory=list)  # (s, thickness, inner size)

    @property
    def circular(self):
        return self.outer.ndim == 1

    @property
    def length(self):
        return float(np.linalg.norm(self.ends[1] - self.ends[0]))

    def area(self):
        """Area of the wall at each position."""
        if self.circular:
            return np.pi * self.t * (self.outer - self.t)
        a, b = self.outer.T
        return 2 * self.t * (a + b - 2 * self.t)

    def mass(self):
        """Mass of the wall, without caps and ballast."""
        # exact for a density that is constant between two positions and other values that are linear
        s, L = self.s, self.length
        mid = lambda x: 0.5 * (x[1:] + x[:-1])
        m = Member(self.name, self.part, self.ends, mid(s), mid(self.outer), mid(self.t), *[None] * 5)
        a = self.area()
        return float(np.sum(np.diff(s) * L * mid(self.rho) * (a[1:] + a[:-1] + 4 * m.area()) / 6))


@dataclass
class Mooring:
    """Lines between points, as in MoorPy: lists of dictionaries with SI units."""

    points: list  # name, type (fixed, vessel, free), location, and further values of the input
    lines: list  # name, ends (two names of points), type, length
    line_types: dict  # by name: diameter, mass_density (in air), stiffness (EA), and further values of the input


@dataclass
class Site:
    depth: float | None = None  # water, None on land
    rho_air: float = 1.225
    mu_air: float = 1.81e-5
    sound: float = 340.3
    shear: float = 0.2
    rho_water: float = 1025.0
    mu_water: float = 1.3e-3
    gravity: float = 9.80665
    soil_shear_modulus: float | None = None  # None: clamped
    soil_poisson: float = 0.4
    soil_profile: str = "uniform"  # stiffness over depth: uniform, parabolic or linear
    soil_factor: float = 2.0  # sideways stiffness per length / Young's modulus of the soil
    soil_damping: float = 0.0  # energy lost in a cycle / (2 pi largest elastic energy), sideways, on top of the damping of the structure
    foundation: np.ndarray | None = None  # stiffness (6, 6) or its diagonal at the foot of a tower on land, None: clamped


@dataclass
class Waves:
    height: float  # significant height
    period: float  # of the peak of the spectrum
    heading: float = 0.0  # direction of travel from the x axis
    spectrum: str = "JONSWAP"
    gamma: float | None = None  # peak factor, None: from height and period


@dataclass
class Case:
    """An operating condition."""

    wind_speed: float
    turbulence: float | str = 0.0  # intensity, or a class of IEC 61400-1: A+, A, B, C
    status: str = "operating"  # or parked, idling
    wind_heading: float = 0.0
    yaw: float = 0.0  # error between wind and rotor
    waves: list = field(default_factory=list)
    current: float = 0.0
    current_heading: float = 0.0
    probability: float = 1.0


@dataclass
class Turbine:
    name: str
    support: str
    members: list
    site: Site
    cases: list
    frequencies: np.ndarray | None = None  # Hz
    rotor: Rotor | None = None
    control: Control | None = None
    nacelle: NacelleAssembly | None = None
    mooring: Mooring | None = None
    transition_mass: float = 0.0  # between tower and support
    point_masses: list = field(default_factory=list)  # (mass, position), for example a gravity foundation
    platform_stiffness: np.ndarray | None = None  # further stiffness (6, 6) at the origin
    platform_drag: np.ndarray | None = None  # further drag of the platform at the origin for 1 m/s or 1 rad/s in each direction (6), by its own velocity only, as the diagonal of AddBQuad in HydroDyn
    source: str = ""

    def __post_init__(self):
        if self.support not in SUPPORTS:
            raise ValueError("support must be one of {}".format(", ".join(SUPPORTS)))
        if self.support != "onshore" and self.site.depth is None:
            raise ValueError("a {} turbine needs the water depth: site.depth".format(self.support))

    def part(self, name):
        """Members of a part: tower, monopile or platform."""
        return [m for m in self.members if m.part == name]

    @property
    def tower(self):
        return next(iter(self.part("tower")), None)

    @property
    def monopile(self):
        return next(iter(self.part("monopile")), None)

    def __str__(self):
        lines = ["{} ({}, from {})".format(self.name, self.support, self.source)]
        if self.rotor:
            r = self.rotor
            lines.append("  rotor: {} blades, tip radius {:.1f} m, hub height {:.1f} m".format(r.n_blades, r.blade.Rtip, r.hub_height))
        if self.nacelle:
            lines.append("  nacelle, hub and blades: {:.4g} t".format(self.nacelle.mass / 1e3))
        for m in self.members:
            size = "{:.2f} to {:.2f} m".format(m.outer.min(), m.outer.max())
            lines.append("  {} {}: {:.1f} m long, {}, {:.4g} t".format(m.part, m.name, m.length, size, m.mass() / 1e3))
        if self.mooring:
            lines.append("  mooring: {} lines".format(len(self.mooring.lines)))
        if self.site.depth:
            lines.append("  water depth: {:g} m".format(self.site.depth))
        lines.append("  load cases: {}".format(len(self.cases)))
        return "\n".join(lines)
