.. _drivetrain_tutorial-label:

6. Drivetrain Model Example
---------------------------

This example optimizes the sizing of key drivetrain components, assuming their overall length and height have already been determined by a target blade tip deflection and hub height, respectively.  Only Python-scripts are supported for now, as a yaml-based input using only hub and nacelle parameters is not yet available.

Direct-Drive Design
===================

This example is for design sizing (diameter and thickness) of the shaft, nose/turret, and bedplate wall thickness of the direct-drive layout shown in :numref:`fig_layout_diagram_ex` and in :numref:`fig_layout_detail_ex`.

.. _fig_layout_diagram_ex:
.. figure::  /images/drivetrainse/layout_diagram.*
    :width: 50%
    :align: center

    Direct-drive configuration layout diagram

.. _fig_layout_detail_ex:
.. figure::  /images/drivetrainse/layout_detail.*
    :width: 100%
    :align: center

    Detailed direct-drive configuration with key user inputs and derived values.

Specifically, the design variables are,

- :math:`L_{h1}`
- :math:`L_{12}`
- :math:`D_{hub}`
- :math:`D_{lss}`
- :math:`D_{nose}`
- :math:`t_{lss}`
- :math:`t_{nose}`
- :math:`t_{bed}`

The design script starts with importing the required libraries,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Import
    :end-before: # ---

The modeling options dictionary sets the partial safety factors, the vector sizes, and specifies that a detailed generator design will *not* be run.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Set in
    :end-before: # ---

Next, we instantiate the OpenMDAO problem and assign the drivetrain as the *model* of the problem,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Initialize
    :end-before: # ---

Next, the script proceeds to set-up the design optimization problem if :code:`opt_flag` is set to True.
In this case, the optimization driver is first be selected and configured.
We then set the objective, in this case nacelle mass, and scale it so it is of order 1 for better convergence behavior.
The drivetrain diameters and thicknesses are added as design variables, as well as the lengths that determine the shaft, nose, and bedplate lengths to reach the intended overhang distance.
Finally, a number of constraints are added, which fall into the categories of,

- **von Mises stress utilizations**: These constraints must be less than 1 and capture that the von Mises stress in the load-bearing components, multiplied by a safety factor must be less than the shear stress of the material.
- **Main bearing deflection utilizations**: Each bearing type has an associated maximum deflection, measured as an angle.  These constraints ensure that the shaft and nose/turret deflections at the bearing attachment points do not exceed those limits.
- **Deflection of the generator attachments**: The shaft at the generator rotor, and the nose at the generator stator, may only move and tilt a little, so that the air gap of the generator stays open.  The limits, for example :code:`stator_deflection_allowable`, are inputs.  The deflection of the stator is relative to the tower top and includes that of the whole bedplate.  Here its limit is one millimeter, about a tenth of the air gap of a large generator, and it determines the mass of the bedplate: with 0.1 mm the optimizer finds no design that satisfies all constraints.
- **Minimum allowable hub diameter**: For a given blade root radius and number of blades, this is the minimum hub radius that can safely accommodate those dimensions.
- **Satisfy target overhang and hub height**: Ensure that the shaft, turret, and bedplate lengths are sufficient to meet the desired overhang and hub height
- **Allow maintenance access**: Specify the minimum height required to allow human access into the nose/turret for maintenance activities.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # If perf
    :end-before: # ---

With the optimization problem defined, the OpenMDAO problem is *activated*

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Set up
    :end-before: # ---

Now we can specify the high level inputs that describe the turbine

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Set input
    :end-before: # ---

A number of blade properties and other parameters are needed for the hub and spinner designs,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Blade
    :end-before: # ---

Next is the layout of the drivetrain and the initial conditions of some of the design variables,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Drivetrain
    :end-before: # ---

Finally, the material properties that are used in the design are set.  Here we assume that the shaft and nose/turret are made of a steel with a slightly higher carbon content than the bedplate.  The hub is cast iron and the spinner is made of glass fiber.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Material
    :end-before: # ---

The simulation can now be run.  If doing an optimization, the gradients come from the derivatives of the components, see :ref:`derivatives`.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Run
    :end-before: # ---

All of the inputs and outputs are displayed on the screen, followed by a curated list of values relating to the optimization problem.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_direct.py
    :language: python
    :start-after: # Display
    :end-before: # ---

The screen output should have the form below.
Some results are at their bounds, such as the shaft with a large diameter and a thin wall, because this simple problem has no constraint on the ratio of diameter to thickness.

.. code-block:: console

    Optimization terminated successfully    (Exit mode 0)
                Current function value: 1.2224691190059402
                Iterations: 42
                Function evaluations: 43
                Gradient evaluations: 42
    Optimization Complete
    -----------------------------------

    ...

    nacelle_mass: [1222469.11900594]

    L_h1: [0.1]
    L_12: [4.1]
    L_lss: [4.2]
    L_nose: [0.1]
    L_generator: [2.15]
    L_bedplate: [4.86029724]
    H_bedplate: [4.86029724]
    hub_diameter: [14.0210053]
    lss_diameter: [6. 6.]
    lss_wall_thickness: [0.01096029 0.004     ]
    nose_diameter: [5.47807942 2.008     ]
    nose_wall_thickness: [0.37158866 0.004     ]
    bedplate_wall_thickness: [0.22066202 0.25876569 0.24910037 0.20503828]

    constr_lss_vonmises: [0.33425272 0.22066475 0.67632436 0.52644925]
    constr_bedplate_vonmises: [0.05691213 0.0541609  0.05502922 0.05852768 0.0647295  0.07275002
     0.08106877 0.09019362 0.10062918 0.11116602 0.12072453 0.1224127
     0.52065714 0.29863799 0.05122219]
    constr_mb1_defl: [0.10070204]
    constr_mb2_defl: [0.00750329]
    constr_shaft_deflection: [1.]
    constr_shaft_angle: [0.89213934]
    constr_stator_deflection: [1.00000018]
    constr_stator_angle: [0.18228317]
    constr_hub_diameter: [6.81567394]
    constr_length: [1.61029724]
    constr_height: [4.86029724]
    constr_access: [[ 0.00000000e+00  2.73490211e+00]
     [ 3.48400000e+00 -4.44089210e-16]]
    constr_ecc: [8.8817842e-16]


Geared Design
====================

This example is for design sizing (diameter and thickness) of the shaft, nose/turret, and bedplate wall thickness of the direct-drive layout shown in :numref:`fig_geared_diagram_ex` and in :numref:`fig_geared_detail_ex`.


.. _fig_geared_diagram_ex:
.. figure::  /images/drivetrainse/geared_diagram.*
    :width: 75%
    :align: center

    Geared configuration layout diagram

.. _fig_geared_detail_ex:
.. figure::  /images/drivetrainse/geared_detail.*
    :width: 75%
    :align: center

    Geared configuration layout diagram

Specifically, the design variables are,

- :math:`L_{h1}`
- :math:`L_{12}`
- :math:`L_{hss}`
- :math:`D_{hub}`
- :math:`D_{lss}`
- :math:`D_{hss}`
- :math:`t_{lss}`
- :math:`t_{hss}`
- :math:`t_{web}` (bedplate I-beam dimension)
- :math:`t_{flange}` (bedplate I-beam dimension)
- :math:`w_{flange}` (bedplate I-beam dimension)

The design script is quite similar to the direct-drive version, so we will walk through it more succinctly, noting distinctions with the example above.
The design script starts with importing the required libraries,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Import
    :end-before: # ---

The only difference in the modeling options is to set the direct drive flag to :code:`False`,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Set in
    :end-before: # ---

Next, we instantiate the OpenMDAO problem and assign the drivetrain as the *model* of the problem,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Initialize
    :end-before: # ---

For the optimization problem setup, the only differences are swapping in the high speed shaft parameters instead of the nose/turret design variables and constraints.  The bedplate I-beam geometry parameters have also been added as design variables.  There also are not any constraints for maintenance accessibility because of the easier access already afforded in this layout.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # If perf
    :end-before: # ---

With the optimization problem defined, the OpenMDAO problem is *activated*

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Set up
    :end-before: # ---

Now we can specify the high level inputs that describe the turbine.  Whereas the direct-drive example was for a 15-MW machine, this one is for a 5-MW machine with much smaller components.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Set input
    :end-before: # ---

The blade properties and other parameters needed for the hub and spinner designs reflect the smaller machine size,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Blade
    :end-before: # ---

Next is the layout of the drivetrain and the initial conditions of some of the design variables, with additional inputs needed for the gearbox design,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Drivetrain
    :end-before: # ---

Finally, the material properties and assumptions are the same as above,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Material
    :end-before: # ---

The simulation can now be run.  If doing an optimization, the geared simulation takes longer than the direct-drive version due to the internal design iterations for the gearbox,

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Run
    :end-before: # ---

All of the inputs and outputs are displayed on the screen, followed by a curated list of values relating to the optimization problem.

.. literalinclude:: ../../../examples/06_drivetrain/drivetrain_geared.py
    :language: python
    :start-after: # Display
    :end-before: # ---

The screen output should have the form below.

.. code-block:: console

    Optimization terminated successfully    (Exit mode 0)
                Current function value: 0.15981464101513546
                Iterations: 28
                Function evaluations: 35
                Gradient evaluations: 28
    Optimization Complete
    -----------------------------------

    ...

    nacelle_mass: [159814.64101514]

    L_h1: [0.26486124]
    L_12: [0.10662933]
    L_lss: [0.47149057]
    L_hss: [0.1]
    L_generator: [2.]
    L_gearbox: [1.89]
    L_bedplate: [4.44451325]
    H_bedplate: [0.75186213]
    hub_diameter: [5.]
    lss_diameter: [0.70501622 0.70437545]
    lss_wall_thickness: [0.28784811 0.28788274]
    hss_diameter: [0.52908418 0.54179498]
    hss_wall_thickness: [0.09998386 0.09998099]
    bedplate_web_thickness: [0.5]
    bedplate_flange_thickness: [0.14511546]
    bedplate_flange_width: [1.04948613]

    constr_lss_vonmises: [0.98108228 0.99977941 0.99999901 0.9999993 ]
    constr_hss_vonmises: [0.03329906 0.02733977]
    constr_bedplate_vonmises: [2.33435456e-03 6.43577688e-03 2.55493630e-01 2.54743927e-01
     3.05114312e-01 4.47965193e-02 4.88586436e-02 8.66954143e-02
     8.89137670e-02 2.60101819e-04 2.69673745e-09 2.33435456e-03
     6.43577688e-03 3.28727536e-01 3.28104332e-01 3.53559100e-01
     5.78555336e-02 6.02460005e-02 8.70168451e-02 8.92270218e-02
     2.60286081e-04 2.60499415e-09]
    constr_mb1_defl: [0.01075945]
    constr_mb2_defl: [0.00147302]
    constr_shaft_deflection: [0.0519013]
    constr_shaft_angle: [0.00180232]
    constr_stator_deflection: [1.00000477]
    constr_stator_angle: [0.16482251]
    constr_hub_diameter: [0.09206083]
    constr_length: [1.33226763e-15]
    constr_height: [0.41163121]
