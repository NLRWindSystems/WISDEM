"""The controller as linear transfer functions from the speed of the rotor to pitch and torque."""

import numpy as np


def low_pass(s, corner, damping=None):
    """Low-pass filter of first order, or of second order if it has a damping ratio.  No corner: no filter."""
    if not corner:
        return np.ones(len(s))
    x = s / corner
    return 1 / (1 + x) if damping is None else 1 / (1 + 2 * damping * x + x**2)


def setpoint_shift(control, Omega):
    """How much lower the speed of the torque control is (rad/s) for each rad of the pitch angle above its limit, in ROSCO: the gain times the speed for 30 degrees."""
    return control.setpoint_gain * Omega / 0.524


class Controller:
    """Pitch and torque control at one operating point.

    Below rated power the torque follows the square of the speed, which keeps the tip speed ratio.  Above, a PI controller sets the
    pitch angle, with constant torque or constant power, and the pitch of floating turbines also follows the rotation of the nacelle.
    The filters are those of ROSCO.

    Above rated power the torque is at its limit, but its PI controller takes over when the speed falls below what it aims for.  That is rated speed minus
    `shift` for each rad of the pitch angle above its lower limit (the smoother of the setpoint).  During a part of the time, `torque_share`, pitch
    and torque then both act on the speed.  The linear controller has that share of the proportional gain; the integral part is at its limit most of the time.

    Parameters
    ----------
    control : rawt.Control or None
    rotor : rawt.Rotor
    Omega, pitch, torque
        operating point: rotor speed (rad/s), pitch (rad) and torque on the side of the rotor (Nm)
    full_load : bool
        above rated power
    torque_share : float
        part of the time at full load in which the torque control acts, see `torque_share`
    """

    def __init__(self, control, rotor, Omega, pitch, torque, full_load, torque_share=0.0):
        self.kp = self.ki = 0.0
        self.dQ = self.float_kp = 0.0
        self.control = control
        self.torque_kp = self.shift = 0.0
        if Omega > 0 and full_load and control is not None:
            deg = np.degrees(pitch)
            # the gains are for the generator and are negative, as their input is the reference minus the speed
            self.kp = -np.interp(deg, control.pitch_angle, control.pitch_kp) * rotor.gear_ratio
            self.ki = -np.interp(deg, control.pitch_angle, control.pitch_ki) * rotor.gear_ratio
            self.float_kp = control.float_kp
            self.dQ = -(1 - torque_share) * torque / Omega if control.constant_power else 0.0
            self.torque_kp = -torque_share * control.torque_kp * rotor.gear_ratio**2
            self.shift = setpoint_shift(control, Omega)
        elif Omega > 0 and not full_load:
            self.dQ = 2 * torque / Omega

    def __call__(self, w):
        """Pitch (rad) and torque (Nm) for a speed of 1 rad/s of the rotor, and pitch for a rotation of 1 rad of the nacelle, at angular
        frequencies w."""
        s, c = 1j * w, self.control
        low = low_pass(s, c.speed_filter, c.speed_damping) if c is not None else np.ones(len(w))
        rotation = np.zeros(len(w), complex)
        if self.float_kp:
            high = s / (s + c.float_high_pass) if c.float_high_pass else 1.0
            rotation = -self.float_kp * s * high * low_pass(s, c.float_filter, c.float_damping)
        pitch = (self.kp + self.ki / s) * low
        torque = self.dQ * low
        if self.torque_kp:
            torque = torque + self.torque_kp * (low + self.shift * low_pass(s, c.setpoint_filter) * pitch)
        return pitch, torque, rotation
