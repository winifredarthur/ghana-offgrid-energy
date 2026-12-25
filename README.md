# Off-Grid and Renewable Energy Analytics for Ghana

A reproducible pipeline that estimates where people without electricity live in
Ghana, on a national 1 km grid, and shortlists priority sites for mini-grid and
solar investment, with measurement uncertainty carried through to the result.

B.Sc. Computer Science capstone, Ashesi University.
Winifred Nana Acquaaba Arthur. Supervisor: Umut Tosun.

> **Status: work in progress.** Results come from a night-lights-only baseline,
> not a trained model, and use an interim stand-in for the electricity network.
> Do not use the shortlist for real investment decisions.

![Gap score and shortlist](docs/gap_and_shortlist.png)

## Why

Ghana reports about 89% electricity access. The satellite night lights often used
to find the remaining unserved population tend to miss mini-grid communities:
[Lyons-Galante et al. (2026)](https://doi.org/10.1088/2634-4505/ae636d) studied
more than 700 African mini-grids and found that two recent access maps classified
only 9% and 37% of known sites as electrified. The goal of this project is a
national gap map that accounts for that blind spot. The current baseline measures
the starting point.

## Quick start

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh                  # Windows: use Git Bash
```

This runs steps 2 to 7 from the small gridded inputs in `data/`, in about 30
seconds, and writes to `generated/features/`. Add `--force` to overwrite earlier
outputs. `python -m pytest` runs the same steps and
checks the outputs committed in `results/`.

## Pipeline

| Script in `code/` | What it does | Main outputs |
|---|---|---|
| `organise.py` | Sorts raw downloads into `source/` | |
| `step1_pop_to_grid.py` | Sums WorldPop 100 m counts to 1 km | `pop_by_year.csv` |
| `step1b_viirs_to_grid.py` | Averages VIIRS radiance to 1 km | `lights_by_year.csv` |
| `step2_gap_score.py` | Baseline electrification, gap score, 1,000 Monte Carlo draws | `gap_scores.csv`, `gap_draws_national.csv`, `gap_by_region.csv` |
| `step4_5_sites.py` | Groups cells into settlements, screens by technology, solves the covering problem | `candidate_sites.csv`, `coverage_curve.csv`, `shortlist.csv` |
| `step6_sensitivity.py` | Varies one parameter at a time | `sensitivity.csv` |
| `step7_expert_parameters.py` | Repeats the siting with values from an expert interview and a money budget | `expert_sites.csv`, `budget_curve.csv`, `expert_shortlist.csv` |

`gridlib.py` holds the shared helpers. Step 3 (the gap score) is inside
`step2_gap_score.py`. `prototype/` is the earliest version of the idea and runs on
synthetic data only.

## Results so far

Population is for 2023 and night lights are for 2025.

- **National gap:** median 4,545,020 people, 90% interval 3,717,894 to 5,873,364.
- **Robust part:** 178,263 cells holding 3.68 million people are dark in all 1,000 draws.
- **Baseline check:** 86.3% of the population falls in cells counted as supplied,
  against the reported 89%.
- **Siting:** 50 sites cover 80,234 people, 62.5% of the mini-grid candidate
  demand. The greedy solution matches the exact optimum.
- **Sensitivity:** the shortlist depends heavily on the distance used to assign a
  settlement to grid extension. Compared with the 5 km base case, 48% of sites
  stay at 2 km, 32% at 10 km and 8% at 15 km.

## Method notes

**Grid.** EPSG:6933 (equal area), 1 km, 430 by 814, 238,781 cells inside Ghana.
Row 0 is the southernmost, and `cell_id` is `G` + row(4) + col(4). Everything is
keyed to `data/grid_spec.json`, so do not regenerate it.

**Monte Carlo assumptions.** All three are provisional. The seed is fixed.

| | Assumption | Value |
|---|---|---|
| A1 | Detection threshold | Uniform(0.25, 1.00) nW/cm²/sr |
| A2 | Shared population bias | Normal(0, 0.04), from the +3.9% WorldPop to census gap in 2021 |
| A3 | Per-cell population noise | Lognormal, CV 0.20 |

## Known limitations

- There is no trained classifier yet. It needs survey labels that have not arrived.
- **The network layer is a proxy.** Distance to the nearest cell lit in every draw
  stands in for distance to the grid. A village already served by a mini-grid can
  count as "network", so the technology split is not a finding. GridFinder data
  is planned as the replacement.
- Population (2023) and night lights (2025) are from different years.
- Google Open Buildings and Global Solar Atlas layers are planned, not used yet.
- **Step 7 cannot rank sites yet.** At the interview's 2 km radius each candidate
  covers only itself, and cost is proportional to households with no fixed cost
  per site. Every site therefore serves the same number of people per cedi, and
  the order in `expert_shortlist.csv` and `budget_curve.csv` comes from rounding.
  Those two files are generated but left out of `results/`. A fixed cost per site
  would resolve it.
- WorldPop's 2021 total is 3.9% above the census.

## Running from the raw data

1. Download the [WorldPop R2025A](https://hub.worldpop.org/geodata/listing?id=135)
   100 m constrained counts for Ghana, and the
   [VIIRS annual](https://eogdata.mines.edu/products/vnl) `average_masked`
   composite for 2025, into the repository root.
2. Run `python code/organise.py` to preview, then `python code/organise.py --go`.
3. Run `bash run_all.sh --from-raw`. Unpacking a global VIIRS file needs about
   12 GB of free disk space.

## What is not included

- Interview records. Interview values are reported without name or organisation.
- The list of operating mini-grids used for the bias test in step 7. That test is
  skipped unless you supply `data/private/minigrid_fleet.json`:
  `{"people": 1000, "sites": [["Community", 50.0, "District"]]}`

## Licence and citation

Code is under the [MIT licence](LICENSE). Data keep their providers' terms, listed
in [DATA_LICENSES.md](DATA_LICENSES.md). To cite this work, see
[CITATION.cff](CITATION.cff).
