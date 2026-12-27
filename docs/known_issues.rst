.. _known_issues:

Known issues within WISDEM
==========================

This doc page serves as a non-exhaustive record of any issues relevant to the usage of WISDEM.
Some of these items are features that would be nice to have, but are not necessarily in the pipeline of development.

General issues
--------------
All components of WISDEM provide derivatives, see :ref:`derivatives`.  LandBOSSE, ORBIT, WOMBAT and MoorPy are differentiated numerically, and rounded numbers inside of the first three (such as numbers of vessels or trucks) make their derivatives approximate.

WOMBAT simulates random failures.  A wind farm layout that is 0.1% larger changes the order of the repairs, and with it the operating costs by up to 3%.  Gradients with ``derivatives: partials`` therefore take the positions of the turbines in WOMBAT as fixed.  With ``derivatives: finite_difference`` these jumps are part of the gradient, so that it is not reliable for design variables that change the layout, such as the rotor diameter.

The option ``maxtime`` of the NLopt optimizers is only checked in whole seconds on Windows, because NLopt reads the time that way there.

Many duplicate variables and names exist within WISDEM. The naming should be consistent throughout and data not duplicated. Many variable names can be changed for clarity.

Common pitfalls
---------------
Depending on the type of design study being done, not all of the disciplines available must be included.
For example, if you are interested in the aerodynamic performance of the turbine blades, you can turn off all calculations related to the drivetrain, tower, costs, etc, to save on computational expense.

If you use an existing set of .yaml files and adapt them for your turbine analysis, make sure to update all values as needed.
For example, if using a land-based 5MW reference turbine as a starting point for an offshore 5MW turbine, you will need to change the tower foundation properties.

Improvements yet-to-be-implemented
----------------------------------
More complete documentation and comments throughout the code would be beneficial.

Portions of the codebase were written before external packages existed and the codebase could be simplified to take advantage of some built-in Scipy and OpenMDAO features now.
