.. _generator_tutorial-label:

7. Generator Model Examples
------------------------------------

The theory of the generators and their inputs are in :ref:`generator_models`, with more background in the report for `GeneratorSE <https://www.nrel.gov/docs/fy17osti/66462.pdf>`__.  The design variables in the examples relate to both the electromagnetic and structural design.  The seven generator example files relate to the seven different generator architectures available:

- **PMSG-Outer**: Permanent magnet synchronous generator (outer rotor - inner stator)
- **PMSG-Disc**: Permanent magnet synchronous generator (inner rotor - outer stator) with solid disc rotor support
- **PMSG-Arms**: Permanent magnet synchronous generator (inner rotor - outer stator) with arm/spoke support
- **MS-PMSG**: Geared, medium-speed permanent magnet synchronous generator (inner rotor - outer stator)
- **EESG**: Electrically excited synchronous generator
- **DFIG**: Doubly fed induction generator
- **SCIG**: Squirrel-cage induction generator

Each of the technologies have slightly different sets of required inputs so while the examples follow the same pattern, the specific design variables and constraints will vary from one to the other. For brevity, only the ``pmsg_outer.py`` script is presented here.

First, we import the modules we want to use,

.. literalinclude:: /../examples/07_generator/pmsg_outer.py
    :language: python
    :start-after: # Import
    :end-before: # --

Next, we initialize the problem and set some script parameters,

.. literalinclude:: /../examples/07_generator/pmsg_outer.py
    :language: python
    :start-after: # Problem
    :end-before: # --

If running an optimization, we set the design variables, constraints, and objectives.  Note that the optimization driver in the script is SLSQP from the OpenMDAO Scipy Driver, as that is available in the regular Conda-based installation of WISDEM.

.. literalinclude:: /../examples/07_generator/pmsg_outer.py
    :language: python
    :start-after: # Pose
    :end-before: # --

Now, the long list of electromechanical and structural inputs are set prior to execution,

.. literalinclude:: /../examples/07_generator/pmsg_outer.py
    :language: python
    :start-after: # Input
    :end-before: # --

The script can now be executed.  An optimization uses the derivatives of the components, see :ref:`derivatives`, and takes a few seconds,

.. literalinclude:: /../examples/07_generator/pmsg_outer.py
    :language: python
    :start-after: # Run
    :end-before: # --
