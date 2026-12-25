.. _gradframe-tutorial-label:


12. Frame Analysis Example
==========================

This document walks through the analysis of a frame of beams with ``wisdem.gradframe``, for the `Pyramid Frame (B) example <http://frame3dd.sourceforge.net/>`_ provided by Frame3DD.

.. contents:: Analysis Steps
   :depth: 2

Geometry
--------

The inputs can be of any units that the user desires, as long as they are self-consistent across all of the entries.  Nodes and elements are numbered from 0:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 0 ---
    :end-before: # 0 ---

Supports fix all or some of the degrees of freedom of a node:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 1 ---
    :end-before: # 1 ---

The element cross sections include area, shear areas, torsion constant, second moments of area, Young's and shear moduli, and material density.  Each can be one number or an array with a value for every element:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 2 ---
    :end-before: # 2 ---

Masses at the nodes count in the loads by gravity and in the modes:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 3 ---
    :end-before: # 3 ---

Loading
-------

A frame can have many load cases.  Each starts with its gravity.  The first load case has a force at the top node:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 4 ---
    :end-before: # 4 ---

The second one has loads along the elements, here in their local axes, and a temperature load:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 5 ---
    :end-before: # 5 ---

The last one has forces at points along the elements:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 6 ---
    :end-before: # 6 ---

With ``frame.add_case(gravity=gravity, geometric=True)`` the equilibrium of the deflected structure is found.  In the second load case bending then shortens the elements considerably, and members need to be divided into several elements.

Analysis
--------

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 7 ---
    :end-before: # 7 ---

Output
------

All results are Numpy arrays, with displacements, rotations, forces and moments in the last dimension:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 8 ---
    :end-before: # 8 ---

Derivatives
-----------

The derivatives are what the OpenMDAO components of WISDEM use in optimizations:

.. literalinclude:: /../examples/12_gradframe/pyramid_frame.py
    :start-after: # 9 ---
    :end-before: # 9 ---
