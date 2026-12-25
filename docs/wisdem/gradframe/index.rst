gradframe
=========

Overview
---------

The module ``wisdem.gradframe`` does almost all of the structural analysis in WISDEM.  This includes the rotor blades, drivetrain components such as the shaft and bedplate, tower, offshore support structures (monopile, jacket, floating platform), and others.

It is a copy of the core of `gradframe <https://github.com/gbarter/gradframe>`_, a finite element code for frames of beam elements written in C++.  Besides displacements, forces, frequencies and mode shapes it computes their exact derivatives with respect to all inputs: positions, cross sections, masses, springs and loads.  The OpenMDAO components in WISDEM combine them with the derivatives of their own inputs, with the functions in ``wisdem/commonse/frame.py``.

The :ref:`example <gradframe-tutorial-label>` shows its use without OpenMDAO.

Conventions
-----------

- Nodes and elements are numbered from 0.
- Local y-axes are horizontal, and point along the global y-axis for vertical elements.
- With ``geometric=True`` the equilibrium of the deflected structure is found, including shortening due to bending, and deflections may be large.  The modes are vibrations about that state.
- Forces of elements follow the axes of the deflected element.  Reactions stay in global axes.
- Structures without supports need no frequency shift.
- Springs can act along the length of elements, for example for soil around a pile.

Moving from pyFrame3DD
----------------------

Earlier versions of WISDEM had `pyFrame3DD <https://github.com/NLRWindSystems/pyFrame3DD>`_ as ``wisdem.pyframe3dd``.  That module is gone.  Code that needs its interface can install pyFrame3DD itself.  The options ``frame3dd`` of the modeling input files keep their name.

.. list-table::
    :header-rows: 1

    * - pyFrame3DD
      - gradframe
    * - ``Frame(NodeData, ReactionData, ElementData, Options)``
      - ``Frame(xyz, conn, shear=...)``, ``fix``, ``set_sections``
    * - ``ReactionData`` with a stiffness
      - ``add_node_matrix(node, K=...)``
    * - ``changeExtraNodeMass``
      - ``add_mass``
    * - ``StaticLoadCase``, ``Options(geom=...)``
      - ``add_case(gravity=..., geometric=...)``
    * - ``changePointLoads``
      - ``add_node_force``
    * - ``changeUniformLoads``, ``changeTrapezoidalLoads``
      - ``add_dist_load(..., frame="local")``, with positions as fractions of the length
    * - ``changeElementLoads``, ``changeTemperatureLoads``
      - ``add_point_load(..., frame="local")``, ``add_temperature``
    * - ``enableDynamics`` and ``run``
      - ``build``, then ``static(case)`` and ``modes(n)``
