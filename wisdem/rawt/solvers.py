"""CCBlade and gradframe: the separate packages, or the copies in WISDEM if RAWT is its module `wisdem.rawt`.

Both sets of compiled classes have the same names and cannot be loaded in one process.
"""

if __package__.startswith("wisdem."):
    from wisdem import gradframe
    from wisdem.ccblade.airfoil import Airfoil
    from wisdem.ccblade.rotor import Rotor
else:
    import gradframe
    from ccblade import Airfoil, Rotor

__all__ = ["Airfoil", "Rotor", "gradframe"]
