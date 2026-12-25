pyFrame3DD
==========

Overview
---------

The module ``wisdem.pyframe3dd`` does almost all of the structural analysis in WISDEM.  This includes the rotor blades, drivetrain components such as the shaft and bedplate, tower, offshore support structures (monopile, jacket, floating platform), and others.

It has the classes and results of `pyFrame3DD <https://github.com/NLRWindSystems/pyFrame3DD>`_, but the analysis is done by `gradframe <https://github.com/gbarter/gradframe>`_, a finite element code for frames written in C++ that also computes derivatives.  A copy of its core is in ``wisdem/gradframe``.

Differences from Frame3DD
-------------------------

- With geometric stiffness (``geom=True``) the equilibrium of the deflected structure is found, including shortening due to bending, and deflections may be large.  The modes are vibrations about that state.
- Forces of elements follow the axes of the deflected element.  Reactions stay in global axes.
- The inertia of extra masses is given about the node, and the offset of the mass centre is included in loads and modes.
- Loads and masses can be placed at any node, including the last one, and distributed loads can reach the end of an element.
- Modes are normalized and sorted in the same way, but the solver needs no shift for unsupported structures.
- Springs can act along the length of elements (``Frame.changeFoundation``), for example for soil around a pile.  The stiffness per length is constant in an element, or linear between values at its two nodes.

The file written by ``Frame.write`` can still be run with Frame3DD.  The springs along elements are not part of it.
