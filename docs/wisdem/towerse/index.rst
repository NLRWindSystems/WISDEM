TowerSE
=======

.. only:: html

    WISDEM models the tower as a sequence of conical hollow cylinders made of steel. The tower is modeled as an elastic beam with a point mass at the top within `gradframe <https://github.com/gbarter/gradframe>`_. The mass and center of gravity of the rotor-nacelle-assembly together with the loads at tower top are fed to the model, which computes values of maximum stresses, natural frequencies, and buckling limits. The ratio of wall thickness to outer diameter and the rate of change of wall thickness along tower height are also computed and can be constrained during the design optimizations.

    .. rubric:: Table of Contents


.. toctree::

    intro
    theory
    disc
    documentation
