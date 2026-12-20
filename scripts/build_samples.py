"""Build the sample datasets offered on the website's 'Try it on your own data' page.

    python scripts/build_samples.py <path to the unzipped Data_list/Factories folder>

Source of the factory data (CC BY 4.0):
    J. Kim et al., "Datasets on South Korean manufacturing factories' electricity consumption and
    demand response participation", Scientific Data 9, 227 (2022); data on figshare,
    doi:10.6084/m9.figshare.14822256 (file Data_list.zip).
Each factory file has one reading per minute (column 'Power consumption', kW according to the
paper) for 1 March - 30 September 2019. Here each hour is the mean of its readings (kW averaged
over an hour = kWh in that hour); hours with no readings are left empty.

The steel-plant sample is the project's main dataset (UCI 851, 2018), hourly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import config as C  # noqa: E402

NAMES = {"Cement_1": "Cement plant 1", "Cement_2": "Cement plant 2", "Forge_1": "Forging plant 1",
         "Forge_2": "Forging plant 2", "Metal_1": "Metal plant 1", "Metal_2": "Metal plant 2",
         "Metal_3": "Metal plant 3", "Paper": "Paper mill", "Steel_1": "Steel plant 1", "Steel_2": "Steel plant 2"}


def main(factories_dir: str) -> None:
    out = C.SAMPLES_DIR / "korea_factories_2019"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(factories_dir).glob("*.csv")):
        if f.stem not in NAMES:
            continue
        d = pd.read_csv(f)
        t = pd.to_datetime(d.iloc[:, 0], errors="coerce")
        v = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        hourly = v.groupby(t.dt.floor("h")).mean()
        grid = pd.date_range("2019-03-01", "2019-09-30 23:00", freq="h")
        pd.DataFrame({"timestamp": grid, "load_kwh": hourly.reindex(grid).round(3).values}) \
            .to_csv(out / f"{f.stem}.csv", index=False)
        print("wrote", f.stem)
    (out / "SOURCE.txt").write_text(
        "Ten South Korean manufacturing factories, 1 March - 30 September 2019, hourly.\n"
        "J. Kim et al., 'Datasets on South Korean manufacturing factories' electricity consumption and demand "
        "response participation', Scientific Data 9, 227 (2022). Data: figshare, doi:10.6084/m9.figshare.14822256. "
        "Licence CC BY 4.0. Converted from one-minute readings to hourly means by scripts/build_samples.py.\n")

    ds = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    steel = C.SAMPLES_DIR / "steel_plant_2018.csv"
    ds[["timestamp", C.TARGET_COL]].rename(columns={C.TARGET_COL: "load_kwh"}).to_csv(steel, index=False)
    print("wrote", steel.name)


if __name__ == "__main__":
    main(sys.argv[1])
