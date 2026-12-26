.. _towerse_tutorial-label:

.. currentmodule:: wisdem.towerse.tower

5. Tower and Monopile Example
------------------------------

In this example we show how to perform simulation and optimization of a land-based tower and an offshore tower-monopile combination.  Both examples can be executed either by limiting the input yaml to only the necessary components or by using a python script that calls WISDEM directly.

Land-based Tower Design
===========================

The following example, demonstrates how to set up and run analysis or optimization for a land-based tower.
Some of the geometric parameters are seen in :numref:`Figure %s <tower-fig>`.
The tower is not restricted to 3 sections, any number of sections can be defined.

.. _tower-fig:

.. figure:: /images/towerse/tower.*
    :height: 4in
    :align: center

    Example of tower geometric parameterization.

Invoking with YAML files
*************************

To run just the tower analysis from the YAML input files, we just need to include the necessary elements.  First dealing with the ``geometry_option.yaml`` file, this always includes the :code:`assembly` section. Of the :code:`components`, this means just the :code:`tower` section.  Also, the :code:`materials`, :code:`environment`, and :code:`costs` section,

.. literalinclude:: ../../../examples/05_tower_monopile/nrel5mw_tower.yaml
    :language: yaml

The ``modeling_options.yaml`` file is also limited to just the sections we need.  Note that even though the :code:`monopile` options are included here, since there was no specification of a monopile in the geometry inputs, this will be ignored.  One new section is added here, a :code:`loading` section that specifies the load scenarios that are applied to the tower.  *All forces, moments, and inertia properties are taken about the tower top centerline, in the yaw-aligned coordinate system*.  Since there is no rotor simulation to generate the loads, they must be specified by the user directly.  Note that two load cases are specified.  This creates a set of constraints for both of them.

.. literalinclude:: ../../../examples/05_tower_monopile/modeling_options.yaml
    :language: yaml

The ``analysis_options.yaml`` poses the optimization problem,

.. literalinclude:: ../../../examples/05_tower_monopile/analysis_options.yaml
    :language: yaml

The yaml files can be called directly from the command line, or via a python script that passes them to the top-level WISDEM function,

.. code-block:: bash

    $ wisdem nrel5mw_tower.yaml modeling_options.yaml analysis_options.yaml

or

.. code-block:: bash

    $ python tower_driver.py

Where the contents of ``tower_driver.py`` are,

.. literalinclude:: ../../../examples/05_tower_monopile/tower_driver.py
    :language: python
    :start-after: #!
    :end-before: # print

Calling Python Directly
*************************

The tower optimization can also be written using direct calls to WISDEM's TowerSE module.  First, we import the modules we want to use and setup the tower configuration.
We set flags for if we want to perform analysis or optimization, as well as if we want plots to be shown at the end.
Next, we set the tower height, diameter, and wall thickness.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # Tower
    :end-before: # ---

We then set many analysis options for the tower, including materials, safety factors, and FEM settings.
The module uses the frame finite element code `gradframe <https://github.com/gbarter/gradframe>`_ to perform the FEM analysis.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # Store analysis options in dictionary
    :end-before: # ---

Next, we instantiate the OpenMDAO problem and add a tower model to this problem.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # Instantiate OpenMDAO
    :end-before: # ---

Next, the script proceeds to set-up the design optimization problem if :code:`opt_flag` is set to True.
In this case, the optimization driver is first be selected and configured.
We then set the objective, in this case tower mass, and scale it so it is of order 1 for better convergence behavior.
The tower diameters and thicknesses are added as design variables.
Finally, constraints are added.
Some constraints are based on the tower geometry and others are based on the stress and buckling loads experienced in the loading cases.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # If performing optimization
    :end-before: # ---

We then call :code:`setup()` on the OpenMDAO problem, which finalizes the components and groups for the tower analysis or optimization.
The gradients for the optimization come from the derivatives of the components, see :ref:`derivatives`, and the mode ``fwd`` is the faster way to combine them if there are fewer design variables than constraints.
Once :code:`setup()` has been called, we can access the problem values or modify them for a given analysis.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # Set up the OpenMDAO problem
    :end-before: # ---

Now that we've set up the tower problem, we set values for tower, soil, and RNA assembly properties.
For the soil, shear and modulus properties for the soil can be defined, but in this example the tower base is fixed in all directions (3 translation and 3 rotation).
As mentioned above, all forces, moments, and inertia properties are taken about the tower top centerline, in the yaw-aligned coordinate system.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # Set geometry and turbine values
    :end-before: # ---

For the power-law wind profile, the only parameter needed is the shear exponent.
In addition, some geometric parameters for the wind profile's extend must be defined, the base (or no-slip location) at `z0`, and the height at which a reference velocity will be defined.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # cost rates
    :end-before: # ---

As mentioned earlier, we are allowing for two separate loading cases.
The wind speed, and rotor force/moments for those two cases are now defined.
The wind speed location corresponds to the reference height defined previously as `wind_zref`.
In this simple case, we include only thrust and torque, but in general all 3 components of force and moments can be defined in the hub-aligned coordinate system.
The assembly automatically handles translating the forces and moments defined at the rotor to the tower top.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # --- loading case 1
    :end-before: # ---

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # --- loading case 2
    :end-before: # ---

We can now run the model and display some of the outputs.

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # run the analysis or optimization
    :end-before: # ---

Results
*******

The python script ``tower_direct.py`` runs the optimization until it converges.  The result should look something like this:

.. code:: console

    Optimization terminated successfully    (Exit mode 0)
                Current function value: 0.21762754241950638
                Iterations: 16
                Function evaluations: 20
                Gradient evaluations: 16
    Optimization Complete
    -----------------------------------

The file ``analysis_options.yaml`` limits the optimization to one iteration with :code:`max_iter`, to keep the example short.  Increase this number to run it until it converges, with a tower mass of about 231 metric tons.

The python scripts, whether passing the yaml files or calling TowerSE directly, also print information to the screen and make a quick plot of the constraints along the tower,

.. literalinclude:: ../../../examples/05_tower_monopile/tower_direct.py
    :language: python
    :start-after: # print results from
    :end-before: # ---

This generates the terminal screen output of,

.. code:: console

    zs = [ 0.  14.6 29.2 43.8 58.4 73.  87.6]
    ds = [6.93461293 5.97181122 5.00900952 4.04620781 3.98747188 3.92873594
     3.87      ]
    ts = [0.01954824 0.01954824 0.01954824 0.01698739 0.01698739 0.01698739]
    mass (kg) = [217627.54241951]
    cg (m) = [37.51495327]
    d:t constraint = [280.86466918 233.00242808]
    taper ratio constraint = [0.58347998 0.95645112]

    wind:  [11.73732]
    freq (Hz) = [0.2454396  0.26186681 1.02322683 1.22659582 1.90282576 3.99295161]
    Fore-aft mode shapes = [[   0.84944633   -1.23439471    4.06822148   -3.71279009    1.02951698]
     [ 146.70527496 -174.70564064  440.46372455 -751.6392484   340.17588954]
     [ -65.82065937  -42.51512221  360.87423281 -292.7376889    41.19923767]]
    Side-side mode shapes = [[   0.80217968   -1.16027644    3.84908964   -3.40092125    0.90992837]
     [   8.68191434  -12.72293044   36.94117952  -52.45167153   20.55150811]
     [ -57.98769505  -12.4635083   197.22642339 -107.67844454  -18.09677551]]
    top_deflection (m) = [1.3746864 1.2175136]
    Tower base forces (N) = [[ 1.29833534e+06  1.54437638e+06]
     [ 2.47950993e-10  6.27267127e-11]
     [-5.04825234e+06 -5.01723362e+06]]
    Tower base moments (Nm) = [[ 4.27915125e+06 -1.81664883e+06]
     [ 1.15692059e+08  1.13232318e+08]
     [-2.81366507e+05  1.22880794e+05]]
    stress1 = [[0.64114248 0.60524211]
     [0.7083481  0.64069593]
     [0.78116072 0.67426325]
     [0.7654332  0.62661816]
     [0.41112368 0.31469652]
     [0.1628394  0.1259699 ]]
    GL buckling = [[0.66920687 0.6383713 ]
     [0.7471936  0.68952138]
     [0.85310139 0.76250756]
     [0.90111189 0.78358554]
     [0.59629246 0.51515585]
     [0.37202416 0.34560698]]
    Shell buckling = [[1.         0.91374217]
     [0.99351091 0.84232279]
     [1.         0.77681312]
     [1.         0.71081724]
     [0.35319786 0.22609757]
     [0.08999853 0.05916467]]

The stress, buckling, and damage loads are shown in :numref:`Figure %s <utilization-fig>`.
Each is a utilization and so should be <1 for a feasible result.
Because the result shown here was for an optimization case, we see some of the utilization values are right at the 1.0 upper limit.

.. _utilization-fig:
.. figure:: /images/towerse/utilization.*
    :width: 6in
    :align: center

    Utilization along tower for ultimate stress, shell buckling, global buckling, and fatigue damage.


Offshore Monopile Design
===========================

Monopile design in WISDEM is modeled as an extension of the tower.  In this example, the tower from above is applied offshore with the key differences being:

- Tower base is now at 10m above the water level at a transition piece coupling with the monopile
- Monopile extends from 10m above the water level through to the sea floor, at a water depth of 30m, with the pile extending an additional 25m into the surface.
- Monopile also has three sections, with one section for the submerged pile, the middle section for the water column, and the top section above the water up until the transition piece.
- Maximum allowable diameter for the monopile is 8m

Invoking with YAML files
*************************

To run just the monopile, there is an additional :code:`monopile` section that must be added to the :code:`components` section of the yaml,

.. literalinclude:: ../../../examples/05_tower_monopile/nrel5mw_monopile.yaml
    :language: yaml
    :start-after: values: [0.027, 0.0222
    :end-before: materials:

The :code:`environment` section of ``modeling_options_monopile.yaml`` must also be updated with the offshore properties,

.. literalinclude:: ../../../examples/05_tower_monopile/modeling_options_monopile.yaml
    :language: yaml
    :start-at: Environment:

The ``modeling_options_monopile.yaml`` file already contains a section for the monopile, with entries identical to the tower section.  The input :code:`loading` scenarios are also the same. The ``analysis_options.yaml`` file, however, is different and activates the design variables and constraints associated with the monopile.  Note also that the objective function now says :code:`structural_mass`, to capture the combined mass of both the tower and monopile,

.. literalinclude:: ../../../examples/05_tower_monopile/analysis_options_monopile.yaml
    :language: yaml

The yaml files can be called directly from the command line, or via a python script that passes them to the top-level WISDEM function,

.. code-block:: bash

    $ wisdem nrel5mw_monopile.yaml modeling_options_monopile.yaml analysis_options_monopile.yaml

or

.. code-block:: bash

    $ python monopile_driver.py

Where the contents of ``monopile_driver.py`` are,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_driver.py
    :language: python
    :start-after: #!
    :end-before: # print

Calling Python Directly
*************************

The monopile optimization script using direct calls to WISDEM's TowerSE module also resembles the tower code, with some key additions to expand the design accordingly.  First, the script setup now includes the monopile initial condition and the transition piece location between the monopile and tower.  In this script, :math:`z=0` corresponds to the mean sea level (MSL).

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # Tower
    :end-before: # ---

The modeling options only needs to add in the number of sections and control points for the monopile,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # Store analysis options in dictionary
    :end-before: # ---

Next, we instantiate the OpenMDAO problem as before,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # Instantiate OpenMDAO
    :end-before: # ---

The optimization problem switches the objective function to the total structural mass of the tower plus the monopile, and the monopile diameter and thickness schedule are appended to the list of design variables.

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # If performing optimization
    :end-before: # ---

We then call :code:`setup()` as before,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # Set up the OpenMDAO problem
    :end-before: # ---

Next, the additional inputs for the monopile include its discretization of the monopile and starting depth.

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # Set geometry and turbine values
    :end-before: # ---

The offshore environment parameters, such as significant wave heights and water density, much also bet set,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # cost rates
    :end-before: # ---

The two load cases are the same as in the tower-only design case.  Here the loads of both cases are set at once, with one column for each of them,

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # --- two loading cases
    :end-before: # ---

We can now run the model and display some of the outputs, such as in :numref:`Figure %s <utilization-mono-fig>`.  The optimization converges after 8 iterations to a monopile mass of 532 metric tons.

.. literalinclude:: ../../../examples/05_tower_monopile/monopile_direct.py
    :language: python
    :start-after: # run the analysis or optimization
    :end-before: # ---

.. _utilization-mono-fig:
.. figure:: /images/towerse/utilization_monopile.*
    :width: 6in
    :align: center

    Utilization along tower and monopile for ultimate stress, shell buckling, global buckling, and fatigue damage.
