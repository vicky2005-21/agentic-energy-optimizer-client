"""Plain-language descriptions of each data source, shared by the dashboard and the Report Agent."""
from __future__ import annotations

SOURCES = {
    "steel_germany_2018": {
        "label": "Real steel plant + German 2018 market",
        "short": "load, price and carbon are real; limits are derived",
        "simulated": False,
        "provenance": (
            "real hourly energy use of a steel plant in South Korea in 2018 (UCI dataset 851, "
            "'Steel Industry Energy Consumption'), with its light / medium / maximum load-period schedule as the "
            "operating mode. Electricity price and grid carbon intensity are also real, but German: the 2018 hourly "
            "day-ahead price (EPEX, DE-AT-LU / DE-LU) and the carbon intensity of the German public generation mix "
            "(IPCC AR5 life-cycle factors), from Energy-Charts / Bundesnetzagentur SMARD (CC BY 4.0). The plant is "
            "modelled as if it bought its power in the German market"),
        "about": (
            "The load is real: hourly energy use of a steel plant in South Korea in 2018 (UCI dataset 851). "
            "Price and grid carbon intensity are real too, but from Germany: the 2018 hourly day-ahead price and the "
            "carbon intensity of the German generation mix, as if the plant bought its power in that market. The price "
            "is the wholesale energy component only, without network charges or taxes. The continuous/batch split, "
            "the operating limits and the 20% shiftable share are derived from the load or assumed, not supplied by "
            "the plant. Savings show what the method achieves on real industrial load and real market signals; they "
            "are not a forecast for this specific plant."),
        "limitations": [
            "Load (South Korea) and market signals (Germany) come from different countries; the plant is modelled as "
            "if it bought its power in the German day-ahead market. Price is the wholesale energy component only.",
            "Operating limits are derived from percentiles of the load and the 20% shiftable share is an assumption; "
            "a real plant would supply both.",
            "Carbon intensity uses generation-weighted IPCC life-cycle factors with lignite at the coal value, which "
            "understates lignite's direct emissions.",
            "One plant and one year (2018); the test period covers late October to December only.",
        ],
    },
    "uci_household_scaled": {
        "label": "UCI household data, rescaled",
        "short": "process, price and carbon signals are simulated",
        "simulated": True,
        "provenance": ("real UCI Individual Household Electric Power Consumption data, rescaled to plant size; "
                       "temperature, production mode, price and carbon intensity are simulated"),
        "about": ("No real plant data is used. The base load is UCI household data, rescaled; temperature, production "
                  "mode, the continuous/batch split, price, carbon intensity and operating limits are simulated. "
                  "Savings are therefore illustrative of the method, not a forecast for a real site."),
        "limitations": [
            "Base load is household data rescaled to plant size - it is not industrial data. Price, carbon intensity, "
            "process variables and operating limits are simulated, so absolute savings are illustrative.",
            "Savings depend on the assumed hourly price / carbon curves and on the 20% shiftable share.",
            "A single facility, a single simulated year.",
        ],
    },
    "generated_base_load": {
        "label": "Generated base load",
        "short": "all signals are simulated",
        "simulated": True,
        "provenance": ("generated hourly base load with daily, weekly and seasonal cycles; every other signal "
                       "is simulated - the raw data file was not available when this run was produced"),
        "about": ("No real data is used: the base load is generated and price, carbon intensity, process behaviour "
                  "and operating limits are simulated. Savings are illustrative of the method only."),
        "limitations": ["Base load is generated, not measured, and every other signal is simulated.",
                        "A single simulated year."],
    },
}


def info(source: str) -> dict:
    return SOURCES.get(source, SOURCES["generated_base_load"])
