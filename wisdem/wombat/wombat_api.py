"""Provides WISDEM's WOMBAT API."""

from copy import deepcopy
from uuid import uuid4

import numpy as np
import openmdao.api as om

from wisdem.commonse.component import MatrixFreeComponent
from wombat import Simulation
from wombat.core.library import DEFAULT_DATA, load_yaml, load_weather

from wisdem.wombat.fatigue_failures import add_fatigue_failures

# Failures of the turbine that can be changed, with their numbers in the data of WOMBAT
_REPAIRS = {"minor_repair": 0, "major_repair": 1, "replacement": 2}
FAILURES = {
    "power_converter": _REPAIRS,
    "electrical_system": _REPAIRS,
    "hydraulic_pitch_system": _REPAIRS,
    "ballast_pump": {"minor_repair": 0},
    "yaw_system": _REPAIRS,
    "rotor_blades": _REPAIRS,
    "generator": _REPAIRS,
    "drive_train": _REPAIRS,
    "anchor": {"major_repair": 0, "replacement": 1},
    "mooring_lines": _REPAIRS | {"buoyancy_module_replacement": 3},
}


class Wombat(om.Group):
    """WOMBAT simulation API class for WISDEM API."""

    def initialize(self):
        """Initializes the API connections."""
        self.options.declare("scenario", default="osw-fixed")  # NOTE: config file without the extension

    def setup(self):
        """Define all input variables from all models."""

        # TODO: Should the random seed or generator be provided to the interface?
        self.set_input_defaults("years", 20, units="yr")
        self.set_input_defaults("equipment_dispatch_distance", 50, units="km")
        self.set_input_defaults("repair_port_distance", 116, units="km")
        self.set_input_defaults("project_capacity", None, units="MW")
        self.set_input_defaults("turbine_capex_kw", None, units="USD/kW")
        self.set_input_defaults("turbine_capacity", None, units="MW")

        self.add_subsystem(
            "wombat",
            WombatWisdem(
                scenario=self.options["scenario"],
            ),
            promotes=["*"],
        )


class WombatWisdem(MatrixFreeComponent):
    """WOMBAT-WISDEM Fixed Substructure API.

    Gradients take the positions of the turbines as fixed.  WOMBAT simulates random failures, and a layout that is 0.1%
    larger changes their order and with it the costs by up to 3%, more than any effect of the distances.  A derivative
    with respect to the layout would be noise.  The costs themselves do use the current layout.  The same holds for the
    failures by fatigue.
    """

    derivative_method = "fd"  # the model rounds and works with tables, so that complex step is not possible
    fd_step = 1e-3

    def initialize(self):
        """Initialize the API."""
        self.options.declare("scenario", default="osw-fixed")

    def load_scenario_config(self) -> dict:
        scenario = self.options["scenario"]
        if scenario == "osw-fixed":
            config = load_yaml(DEFAULT_DATA / "project/config", "base_osw_fixed.yaml")

            config["vessels"] = {
                "ctv": load_yaml(DEFAULT_DATA / "vessels", "ctv.yaml"),
                "hlv": load_yaml(DEFAULT_DATA / "vessels", "hlv.yaml"),
                "cab": load_yaml(DEFAULT_DATA / "vessels", "cab.yaml"),
                "dsv": load_yaml(DEFAULT_DATA / "vessels", "dsv.yaml"),
            }
            config["fixed_costs"] = load_yaml(DEFAULT_DATA / "project/config", "fixed_costs_osw_fixed.yaml")
            config["substations"] = {"base_substation": load_yaml(DEFAULT_DATA / "substations", "osw_substation.yaml")}
            config["cables"] = {
                "base_array": load_yaml(DEFAULT_DATA / "cables", "osw_array.yaml"),
                "base_export": load_yaml(DEFAULT_DATA / "cables", "osw_export.yaml"),
            }
            config["turbines"] = {"base_turbine": load_yaml(DEFAULT_DATA / "turbines", "12MW_osw_fixed.yaml")}
            config["weather"] = load_weather(DEFAULT_DATA / "weather/era5_40.0N_72.5W_1990_2020.pqt")[
                ["datetime", "windspeed", "waveheight"]
            ]
            config["end_year"] = 2019
        elif scenario == "osw-floating":
            config = load_yaml(DEFAULT_DATA / "project/config", "base_osw_floating.yaml")
            config["vessels"] = {
                "ctv": load_yaml(DEFAULT_DATA / "vessels", "ctv.yaml"),
                "cab": load_yaml(DEFAULT_DATA / "vessels", "cab.yaml"),
                "dsv": load_yaml(DEFAULT_DATA / "vessels", "dsv.yaml"),
                "ahv": load_yaml(DEFAULT_DATA / "vessels", "ahv.yaml"),  # for moorings and anchors
                "tugboat": load_yaml(DEFAULT_DATA / "vessels", "tugboat.yaml"),
            }
            config["fixed_costs"] = load_yaml(DEFAULT_DATA / "project/config", "fixed_costs_osw_floating.yaml")
            config["substations"] = {"base_substation": load_yaml(DEFAULT_DATA / "substations", "osw_substation.yaml")}
            config["cables"] = {
                "base_array": load_yaml(DEFAULT_DATA / "cables", "osw_array.yaml"),
                "base_export": load_yaml(DEFAULT_DATA / "cables", "osw_export.yaml"),
            }
            config["turbines"] = {"base_turbine": load_yaml(DEFAULT_DATA / "turbines", "12MW_osw_floating.yaml")}
            config["port"] = load_yaml(DEFAULT_DATA / "project/port", "port_139km.yaml")
            config["weather"] = load_weather(DEFAULT_DATA / "weather/era5_41.0N_125.0W_1989_2019.pqt")[
                ["datetime", "windspeed", "waveheight"]
            ]
            config["end_year"] = 2019
        elif scenario == "lbw":
            config = load_yaml(DEFAULT_DATA / "project/config", "base_lbw.yaml")
            config["vessels"] = {
                "truck": load_yaml(DEFAULT_DATA / "vessels", "truck.yaml"),
                "crawler": load_yaml(DEFAULT_DATA / "vessels", "crawler_large.yaml"),
            }
            config["fixed_costs"] = load_yaml(DEFAULT_DATA / "project/config", "fixed_costs_lbw.yaml")
            config["substations"] = {"base_substation": load_yaml(DEFAULT_DATA / "substations", "lbw_substation.yaml")}
            config["cables"] = {
                "base_array": load_yaml(DEFAULT_DATA / "cables", "lbw_array.yaml"),
                "base_export": load_yaml(DEFAULT_DATA / "cables", "lbw_export.yaml"),
            }
            config["turbines"] = {"base_turbine": load_yaml(DEFAULT_DATA / "turbines", "3.5MW_lbw.yaml")}
            config["weather"] = load_weather(DEFAULT_DATA / "weather/merra2_32.5N_-100.625W_1980_2024.pqt")[
                ["datetime", "windspeed", "waveheight"]
            ]
            config["end_year"] = 2019
        else:
            msg = f"{scenario=} is not implemented, use one of 'lbw', 'osw-fixed', or 'osw-floating'."
            raise NotImplementedError(msg)

        config["name"] = "wisdem_wombat"
        config["layout_coords"] = "distance"
        return config

    def setup(self):
        """Define all the inputs."""

        self._wombat_config = self.load_scenario_config()

        self.add_input(
            "years",
            20,
            units="yr",
            desc="Number of years to simulation the operations and maintenance phase of the farm lifecycle",
        )
        self.add_discrete_input("workday_start", 7, desc="Hour of the day where any work-related activities begin")
        self.add_discrete_input("workday_end", 19, desc="Hour of the day where any work-related activities end")
        self.add_input(
            "equipment_dispatch_distance",
            50,
            units="km",
            desc="Distance, in km, that the crew transfer vessels or trucks travel daily to reach the wind farm; cranes on land stay there",
        )
        self.add_discrete_input(
            "n_ctv",
            3,
            desc="Number of crew transfer vessels (offshore) or onsite trucks (land-based) that should be made available to the wind farm.",
        )
        self.add_discrete_input(
            "n_hlv",
            1,
            desc="Number of heavy lift vessels (fixed-bottom offshore) or crawler cranes (land-based) that should be made available to the wind farm (fixed-bottom simulations only)",
        )
        self.add_discrete_input(
            "n_tugboat",
            2,
            desc="Number of tugboat groups that should be available to the port to tow floating turbines to port and back",
        )
        self.add_discrete_input(
            "port_workday_start",
            6,
            desc="Hour of the day where any work-related activities begin for port-side repairs",
        )
        self.add_discrete_input(
            "port_workday_end", 18, desc="Hour of the day where any work-related activities end for port-side repairs"
        )
        self.add_discrete_input(
            "n_port_crews",
            2,
            desc="Number of port-side crews available to work on simultaneous repairs for any at-port turbine",
        )
        self.add_discrete_input("max_port_operations", 2, desc="Number of turbines that can be at port at once")
        self.add_input(
            "repair_port_distance",
            116,
            units="km",
            desc="Distance, in km, that tugboats must travel to reach the wind farm for tow-to-port repairs",
        )
        self.add_discrete_input(
            "maintenance_start",
            None,
            desc="Date of first maintenance event to determine regular interval timing. Can be set to prior to the starting year to ensure staggered starts.",
        )
        self.add_discrete_input(
            "non_operational_start",
            None,
            desc="Starting date, in MM/DD format, for an annual period where the site is inaccessible",
        )
        self.add_discrete_input(
            "non_operational_end",
            None,
            desc="Ending date, in MM/DD format, for an annual period where the site is inaccessible",
        )
        self.add_discrete_input(
            "reduced_speed_start",
            None,
            desc="Starting date, in MM/DD format, for an annual period where traveling speed is reduced",
        )
        self.add_discrete_input(
            "reduced_speed_end",
            None,
            desc="Ending date, in MM/DD format, for an annual period where traveling speed is reduced",
        )
        self.add_input(
            "reduced_speed",
            0,
            units="km/h",
            desc="Reduced speed applied to servicing equipment in the reduced speed period",
        )
        self.add_input("project_capacity", 0, units="MW", desc="Total wind farm capacity")
        self.add_input("turbine_capex_kw", 0, units="USD/kW", desc="Turbine CapEx per kW of nameplate capacity")
        self.add_input("turbine_capacity", 0, units="W", desc="Turbine nameplate capacity")
        self.add_discrete_input("random_seed", 42, desc="Random seed for the internal random generator")

        self.add_discrete_input("layout", None, desc="Tabular wind farm layout generated from ORBIT")

        # Turbine modifications
        # All defaults are -1 to indicate the WOMBAT defaults will be used
        for subassembly, failures in FAILURES.items():
            for failure in failures:
                name = f"{subassembly}_{failure}"
                self.add_input(
                    f"{name}_scale",
                    -1,
                    units="yr",
                    desc="Scale of the Weibull distribution of the time between failures. It is the mean time between failures if the shape is 1, as in the WOMBAT defaults.",
                )
                self.add_input(f"{name}_time", -1, units="h", desc="Number of hours to complete the repair")
                self.add_input(
                    f"{name}_materials",
                    -1,
                    units="USD",
                    desc="Total cost of materials used to complete the repair. If between 0 and 1, the cost is proportional to the turbine CapEx.",
                )
        self.add_discrete_input(
            "fatigue_failures",
            {},
            desc="Further failures, from `FatigueFailures`: dictionaries with scale (years), shape and materials, by the names of its parts.",
        )

        # Outputs
        self.add_output(
            "total_opex",
            0.0,
            units="USD",
            desc=(
                "Total operational expenditure (fixed costs, port fees, labor, servicing" " equipment, and materials)"
            ),
        )
        self.add_output(
            "annual_opex_per_kW",
            0.0,
            units="USD/kW/yr",
            desc=(
                "Average annual operational expenditure (fixed costs, port fees, labor,"
                " servicing equipment, and materials) per kW"
            ),
        )
        self.add_output(
            "materials_opex",
            0.0,
            units="USD",
            desc="Cost of all replaced and consumable materials for repairs and servicing",
        )
        self.add_output(
            "equipment_opex",
            0.0,
            units="USD",
            desc="Direct cost for renting and operating servicing equipment",
        )
        self.add_output("time_availability", 0.0, units="unitless", desc="Project-level uptime based on time.")
        self.add_output(
            "energy_availability",
            0.0,
            units="unitless",
            desc="Project-level uptime based on capacity to produce energy.",
        )
        self.add_output(
            "net_capacity_factor",
            0.0,
            units="unitless",
            desc="Ratio of actual energy produced (internal IEC power curve-based w/o unmodeled losses) to theoretical maximum of energy production.",
        )
        self.add_output(
            "gross_capacity_factor",
            0.0,
            units="unitless",
            desc="Ratio of potential to produce energy (internal IEC power curve-based w/o unmodeled losses) to theoretical maximum of energy production.",
        )
        self.add_output(
            "scheduled_task_completion_rate",
            0.0,
            units="unitless",
            desc="Completion rate for all scheduled (maintenance) tasks.",
        )
        self.add_output(
            "unscheduled_task_completion_rate",
            0.0,
            units="unitless",
            desc="Completion rate for all unscheduled (failure) events.",
        )
        self.add_output(
            "combined_task_completion_rate",
            0.0,
            units="unitless",
            desc="Completion rate for all maintenance and failure events.",
        )
        self.add_output(
            "total_equipment_cost",
            0.0,
            units="USD",
            desc="Cost of all direct repair related equipment (vessels, cranes, port equipment).",
        )
        self.add_discrete_output(
            "equipment_cost_breakdown",
            None,
            desc="Data frame of equipment costs by activity type.",
        )
        self.add_discrete_output(
            "equipment_utilization_rate",
            None,
            desc="Data frame of utilization ratio of each servicing equipment.",
        )
        self.add_discrete_output(
            "equipment_dispatch_summary",
            None,
            desc="Data frame of mobilization and chartering periods by servicing equipment.",
        )
        self.add_discrete_output(
            "vessel_crew_hours_at_sea",
            None,
            desc="Data frame of the vessel hours at sea (or crew if crew data are provided).",
        )
        self.add_discrete_output(
            "total_tows",
            0,
            desc="Total number of times turbines are towed between site and port for repair.",
        )
        self.add_output(
            "direct_labor",
            0.0,
            units="USD",
            desc="Cost of labor accrued through repair operations.",
        )
        self.add_output(
            "indirect_labor",
            0.0,
            units="USD",
            desc="Fixed cost of labor for life of the farm.",
        )
        self.add_discrete_output(
            "materials_by_subassembly",
            None,
            desc="Cost of materials required for un/scheduled maintenance activities by subassembly.",
        )
        self.add_output(
            "total_materials",
            0,
            units="USD",
            desc="Total cost of materials for un/scheduled maintenance activities.",
        )
        self.add_output(
            "total_fixed_costs",
            0,
            units="USD",
            desc="Total cost of annualized fixed operational costs.",
        )
        self.add_discrete_output(
            "process_times",
            None,
            desc="Time (hours) it takes to complete repairs and maintenance, both from request submission to completion, and start to end of repair.",
        )
        self.add_discrete_output(
            "request_summary",
            None,
            desc="Number of repair and maintenance requests submitted, canceled, not completed, and completed for each category.",
        )

    def create_layout(self, inputs, outputs, discrete_inputs, discrete_outputs):
        """Creates the WOMBAT layout DataFrame from the ORBIT outputs."""
        layout = discrete_inputs["layout"].copy()
        # In whole meters: even rounding errors, which depend on the computer, change the order of the simulated events
        layout[["longitude", "latitude"]] = layout[["longitude", "latitude"]].astype(float).round()
        layout[["type", "subassembly", "upstream_cable"]] = ["turbine", "base_turbine", "base_array"]
        layout.loc[layout.id.isin(layout.substation_id), ["type", "subassembly", "upstream_cable"]] = [
            "substation",
            "base_substation",
            "base_export",
        ]
        return layout

    def compile_inputs(self, inputs, outputs, discrete_inputs, discrete_outputs):
        """Creates the WOMBAT configuration file."""

        scenario = self.options["scenario"]
        # The next lines change the costs of the defaults, so that every evaluation needs its own copy
        weather = self._wombat_config["weather"]
        config = deepcopy({k: v for k, v in self._wombat_config.items() if k != "weather"})
        config["weather"] = weather
        # WOMBAT names its log files after the project and the time in seconds
        config["name"] = f"{config['name']}_{uuid4().hex}"
        config["layout"] = self.create_layout(inputs, outputs, discrete_inputs, discrete_outputs)
        config["workday_start"] = discrete_inputs["workday_start"]
        config["workday_end"] = discrete_inputs["workday_end"]
        config["project_capacity"] = inputs["project_capacity"][0]
        config["port_distance"] = inputs["equipment_dispatch_distance"][0]
        for key in ("non_operational_start", "non_operational_end", "reduced_speed_start", "reduced_speed_end"):
            config[key] = self._date(discrete_inputs[key])
        config["reduced_speed"] = inputs["reduced_speed"][0]

        if scenario == "osw-floating":
            config["service_equipment"] = [
                [discrete_inputs["n_ctv"], "ctv"],
                [1, "dsv"],
                [1, "cab"],
                [1, "ahv"],
            ]
            config["port"]["tugboats"] = [[discrete_inputs["n_tugboat"], "tugboat"]]
            config["port"]["site_distance"] = inputs["repair_port_distance"][0]
            config["port"]["workday_start"] = discrete_inputs["port_workday_start"]
            config["port"]["workday_end"] = discrete_inputs["port_workday_end"]
            config["port"]["n_crews"] = discrete_inputs["n_port_crews"]
            config["port"]["max_operations"] = discrete_inputs["max_port_operations"]
        elif scenario == "osw-fixed":
            config["service_equipment"] = [
                [discrete_inputs["n_ctv"], "ctv"],
                [discrete_inputs["n_hlv"], "hlv"],
                [1, "dsv"],
                [1, "cab"],
            ]
        else:
            # Only the trucks return to the base after every shift.  The crane stays at the wind farm until its work is
            # done; its way there is part of the mobilization.  At 1.6 km/h it would spend most of its time driving.
            config["vessels"]["truck"]["port_distance"] = config.pop("port_distance")
            config["service_equipment"] = [
                [discrete_inputs["n_ctv"], "truck"],
                [discrete_inputs["n_hlv"], "crawler"],
            ]

        config["start_year"] = config["end_year"] - int(inputs["years"][0]) + 1
        start = self._date(discrete_inputs["maintenance_start"])
        if start is not None:
            config["maintenance_start"] = f"{start}/{config['start_year']}"
        config["random_seed"] = discrete_inputs["random_seed"]

        # TODO: determine if additional  turbines should be allowed
        # config["turbines"] |= inputs["turbines"]

        original_capacity = config["turbines"]["base_turbine"]["capacity_kw"]
        original_capex = config["turbines"]["base_turbine"]["capex_kw"]
        config["turbines"]["base_turbine"]["capacity_kw"] = inputs["turbine_capacity"][0] / 1000.0
        config["turbines"]["base_turbine"]["capex_kw"] = inputs["turbine_capex_kw"][0]

        turbine_capex = original_capacity * original_capex
        for subassembly in config["turbines"]["base_turbine"].keys():
            if subassembly in ("capacity_kw", "capex_kw", "power_curve", "n_stacks", "stack_capacity_kw"):
                continue
            for i, maintenance in enumerate(config["turbines"]["base_turbine"][subassembly]["maintenance"]):
                config["turbines"]["base_turbine"][subassembly]["maintenance"][i]["materials"] /= turbine_capex
            for i, failure in enumerate(config["turbines"]["base_turbine"][subassembly]["failures"]):
                config["turbines"]["base_turbine"][subassembly]["failures"][i]["materials"] /= turbine_capex

        turbine = config["turbines"]["base_turbine"]
        for subassembly, failures in FAILURES.items():
            for failure, number in failures.items():
                for key in ("scale", "time", "materials"):
                    if (val := inputs[f"{subassembly}_{failure}_{key}"][0]) > -1:
                        if subassembly not in turbine:
                            raise ValueError(f"The {scenario} turbine of WOMBAT has no {subassembly} to change.")
                        turbine[subassembly]["failures"][number][key] = float(val)
        add_fatigue_failures(turbine, discrete_inputs["fatigue_failures"])

        return config

    @staticmethod
    def _date(value):
        """A date of the options, or None."""
        return None if value is None or str(value).strip().lower() in ("", "none") else value

    def setup_partials(self):
        self.declare_partials("*", "*")  # by finite differences, see MatrixFreeComponent

    def _get_missing_partials(self, missing):
        """Tell OpenMDAO that no derivatives pass through the layout and the failures by fatigue, which stops with an error otherwise."""
        super()._get_missing_partials(missing)
        outputs = [f"{self.pathname}.{name}" for name in self._var_rel_names["output"]]
        missing.setdefault(self.pathname, set()).update(
            (of, f"{self.pathname}.{name}") for of in outputs for name in ("layout", "fatigue_failures")
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        """Creates and runs the project, then gathers the results."""

        config = self.compile_inputs(inputs, outputs, discrete_inputs, discrete_outputs)
        sim = Simulation(library_path=DEFAULT_DATA, config=config)
        sim.run(save_metrics_inputs=False, delete_logs=True)

        metrics = sim.metrics
        frequency = "project"
        capacity_kW = metrics.project_capacity * 1000

        opex = metrics.opex(frequency, by_category=True)
        outputs["total_opex"] = opex.OpEx
        outputs["materials_opex"] = outputs["total_materials"] = opex.materials_cost
        outputs["equipment_opex"] = opex.equipment_cost
        outputs["annual_opex_per_kW"] = outputs["total_opex"] / capacity_kW / sim.env.simulation_years

        outputs["time_availability"] = metrics.time_based_availability(frequency="project", by="windfarm").squeeze()
        outputs["energy_availability"] = metrics.production_based_availability(
            frequency="project", by="windfarm"
        ).squeeze()
        outputs["net_capacity_factor"] = metrics.capacity_factor(
            which="net", frequency="project", by="windfarm"
        ).squeeze()
        outputs["gross_capacity_factor"] = metrics.capacity_factor(
            which="gross", frequency="project", by="windfarm"
        ).squeeze()
        outputs["scheduled_task_completion_rate"] = metrics.task_completion_rate(
            which="scheduled", frequency="project"
        ).squeeze()
        outputs["unscheduled_task_completion_rate"] = metrics.task_completion_rate(
            which="unscheduled", frequency="project"
        ).squeeze()
        outputs["combined_task_completion_rate"] = metrics.task_completion_rate(
            which="both", frequency="project"
        ).squeeze()
        outputs["total_equipment_cost"] = metrics.equipment_costs(frequency="project", by_equipment=False).squeeze()

        discrete_outputs["equipment_cost_breakdown"] = metrics.equipment_costs(frequency="project", by_equipment=True)
        discrete_outputs["equipment_utilization_rate"] = metrics.service_equipment_utilization(frequency="project")
        discrete_outputs["equipment_dispatch_summary"] = metrics.dispatch_summary(frequency="project")

        discrete_outputs["vessel_crew_hours_at_sea"] = metrics.vessel_crew_hours_at_sea(
            frequency="project", by_equipment=True
        )
        discrete_outputs["total_tows"] = int(np.sum(np.asarray(metrics.number_of_tows(frequency="project"))))
        outputs["direct_labor"] = metrics.labor_costs(frequency="project", by_type=False)
        discrete_outputs["materials_by_subassembly"] = metrics.component_costs(
            frequency="project", by_category=True, by_action=False
        )[["materials_cost"]]

        fixed_costs = metrics.project_fixed_costs(frequency="project", resolution="medium")
        outputs["indirect_labor"] = fixed_costs[["labor"]].squeeze()
        outputs["total_fixed_costs"] = fixed_costs.values.sum()

        discrete_outputs["process_times"] = metrics.process_times(include_incompletes=False)
        discrete_outputs["request_summary"] = metrics.request_summary()

        # NOTE: excluded outputs: NPV, power production
