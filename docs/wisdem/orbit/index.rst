ORBIT
=====

Overview
--------

The Offshore Renewables Balance of system and Installation Tool (ORBIT) is a model developed by the National Renewable Energy Lab (NREL) to study the cost and times associated with Offshore Wind Balance of System (BOS) processes.

ORBIT includes many different modules that can be used to model phases within the BOS process, split into design and installation. It is highly flexible and allows the user to define which phases are needed to model their project or scenario using ProjectManager.


Documentation
-------------

ORBIT maintains its own Github `repository <https://github.com/WISDEM/ORBIT>`_ and `documentation <https://orbit-nrel.readthedocs.io/en/latest/>`_ (for now).  When ORBIT tags a release, its code and tests are copied into the WISDEM project.  Included in this code base is an OpenMDAO API that WISDEM interfaces with to provide a complete offshore cost analysis capability.


Usage
_____

ORBIT can be easily used as a standalone module.  This can be done through WISDEM or by installing ORBIT from its own `repository <https://github.com/WISDEM/ORBIT>`_ as a separate project.  For examples and documentation on ORBIT usage, see its `Tutorial <https://orbit-nrel.readthedocs.io/en/latest/source/tutorial/index.html>`_ and `API <https://orbit-nrel.readthedocs.io/en/latest/source/api.html>`_ guides.  If accessing ORBIT through WISDEM, just be sure to modify the python `import` lines from

>>> import ORBIT

to

>>> import wisdem.orbit


Weather during the installation
-------------------------------

Installation tasks wait until wind and waves are below the limits of the vessels for long enough. These options are in the block ``BOS`` of the modeling options:

.. code-block:: yaml

    WISDEM:
        BOS:
            flag: True
            weather_file: default  # or none, a path, or a name in the library of WOMBAT
            weather_series: typical  # or historical
            installation_start_month: 4

With ``default``, the weather is the same as for operation and maintenance: U.S. east coast for fixed-bottom, and U.S. west coast for floating wind farms. The installation begins in April. Versions up to 4.4 had no weather, which is still possible with ``none``, and underestimates the installation costs.

The result depends on the years of the data. With ``historical``, the installation begins in the first year of the file. With ``typical``, it uses one year that repeats, and that consists of twelve real months. Each one is from the year whose working windows are closest to the average of all years. Working windows are compared by the share of hours in windows of at least 1, 6, 12, 24, and 48 hours, for three pairs of limits of wave height and wind speed. An average of all years, hour by hour, would have neither storms nor calm periods.

The table compares the installation costs of 40 turbines of 15 MW with the average of 31 projects that begin in different years. All begin in January or July.

.. list-table::
    :header-rows: 1

    * - Site and foundation
      - Start
      - Average, million USD
      - Standard deviation
      - Typical year
      - Average, hour by hour
      - No weather
    * - East coast, monopile
      - January
      - 228
      - 5%
      - +2%
      - -15%
      - -23%
    * - East coast, monopile
      - July
      - 183
      - 2%
      - +0%
      - -5%
      - -5%
    * - East coast, floating
      - January
      - 225
      - 2%
      - -1%
      - -5%
      - -8%
    * - East coast, floating
      - July
      - 226
      - 3%
      - -1%
      - -7%
      - -9%
    * - West coast, monopile
      - January
      - 283
      - 15%
      - -5%
      - -5%
      - -38%
    * - West coast, monopile
      - July
      - 214
      - 16%
      - -2%
      - -18%
      - -18%
    * - West coast, floating
      - January
      - 259
      - 9%
      - -2%
      - -7%
      - -20%
    * - West coast, floating
      - July
      - 257
      - 8%
      - -1%
      - +0%
      - -20%

The month of the start matters more than the choice of the years at the east coast, because monopiles that are installed in the summer have few delays. Derivatives of costs with weather have jumps, where a task just misses a window.
