"""
Sort the Capstone Dataset folder into source data, generated output and code.

    python code/organise.py          # show what would move, change nothing
    python code/organise.py --go     # actually move

Safe to run again: anything already in place is left alone. Files are MOVED,
never copied, so nothing is duplicated and nothing is deleted. Unrecognised
files are listed and left where they are.

Target layout
    code/                                   scripts
    source/boundaries_geoboundaries/        GHA_ADM0.geojson
    source/population_worldpop/2015_2023_study_window/
    source/population_worldpop/2024_onward_projections/
    source/nightlights_viirs/2015_2023_study_window/
    source/nightlights_viirs/outside_study_window/
    generated/grid/                         grid_spec.json, grid_1km_cells.csv
    generated/features/                     pop_by_year.csv.gz, lights_by_year.csv ...
    generated/superseded/                   earlier outputs kept for the record
"""
import re, shutil, sys
from pathlib import Path

_here = Path(__file__).resolve().parent
ROOT = _here.parent if _here.name == "code" else _here
WINDOW = range(2015, 2024)          # the study window, 2015 to 2023 inclusive
LEAVE = {"desktop.ini", "thumbs.db", ".ds_store"}

DIRS = ["code",
        "source/boundaries_geoboundaries",
        "source/population_worldpop/2015_2023_study_window",
        "source/population_worldpop/2024_onward_projections",
        "source/nightlights_viirs/2015_2023_study_window",
        "source/nightlights_viirs/outside_study_window",
        "generated/grid", "generated/features", "generated/superseded"]

def destination(name):
    low = name.lower()
    if low in LEAVE or name == "README.md":
        return None
    if low.endswith(".py"):
        return "code"
    if low.endswith(".geojson"):
        return "source/boundaries_geoboundaries"
    if low.startswith("gha_pop_") and low.endswith(".tif"):
        y = re.search(r"_(\d{4})_", low)
        inwin = y and int(y.group(1)) in WINDOW
        return ("source/population_worldpop/2015_2023_study_window" if inwin
                else "source/population_worldpop/2024_onward_projections")
    if low.startswith("vnl_") or "average_masked" in low:
        y = re.search(r"_((?:19|20)\d{2})_", low)
        inwin = y and int(y.group(1)) in WINDOW
        return ("source/nightlights_viirs/2015_2023_study_window" if inwin
                else "source/nightlights_viirs/outside_study_window")
    if low in ("grid_spec.json", "grid_1km_cells.csv"):
        return "generated/grid"
    if low in ("pop_by_year.csv.gz", "pop_by_year.csv",
               "lights_by_year.csv", "lights_by_year.csv.gz"):
        return "generated/features"
    if low.startswith("features_pop") or low.startswith("features_merged"):
        return "generated/superseded"
    return False                      # recognised as a file, but unclassified

def main(go):
    moves, unknown = [], []
    for p in sorted(ROOT.iterdir()):
        if p.is_dir():
            continue
        d = destination(p.name)
        if d is None:
            continue
        if d is False:
            unknown.append(p.name); continue
        moves.append((p, ROOT / d / p.name))

    if go:
        for d in DIRS:
            (ROOT / d).mkdir(parents=True, exist_ok=True)

    print(f"root: {ROOT}\n")
    if not moves:
        print("nothing to move — already organised")
    for src, dst in moves:
        rel = dst.relative_to(ROOT)
        if dst.exists():
            print(f"  SKIP  {src.name}  (already at {rel.parent})"); continue
        if go:
            shutil.move(str(src), str(dst)); print(f"  moved {src.name}  ->  {rel.parent}")
        else:
            print(f"  would move {src.name}  ->  {rel.parent}")
    if unknown:
        print("\nleft in place, not recognised:")
        for u in unknown:
            print(f"  {u}")
    if not go:
        print("\nDry run. Nothing changed. Re-run with --go to move.")
    else:
        print("\nDone. The step scripts find their inputs through code/gridlib.py, "
              "so they keep working from the new locations.")

if __name__ == "__main__":
    main("--go" in sys.argv)
