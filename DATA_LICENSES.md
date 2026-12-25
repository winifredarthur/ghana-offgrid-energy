# Data sources and licences

The MIT licence covers the code only. Files in `data/` and `results/` are derived
from the sources below and stay under their terms. Because the region labels come
from OpenStreetMap, treat the files that carry a `region` column as CC BY-SA.

| Source | Used for | Licence |
|---|---|---|
| WorldPop, constrained population counts, R2025A v1, 2023 ([10.5258/SOTON/WP00839](https://doi.org/10.5258/SOTON/WP00839)) | `pop_2023` | CC BY 4.0 |
| Earth Observation Group, Payne Institute for Public Policy, VIIRS annual nighttime lights V2, 2025 ([10.3390/rs13050922](https://doi.org/10.3390/rs13050922)) | `ntl_2025` | CC BY 4.0 |
| geoBoundaries gbOpen, Ghana ADM0 (Stanford Digital Repository) | `GHA_ADM0.geojson`, grid extent | Public domain |
| geoBoundaries gbOpen, Ghana ADM1 (© OpenStreetMap contributors) | `region` | CC BY-SA 2.0 |
| geoBoundaries gbOpen, Ghana ADM2 (USAID Ghana HPNO, Ghana Statistical Service) | `district` | CC BY 4.0 |

Changes made: population was summed and radiance averaged from the source pixels
to a 1 km EPSG:6933 grid, and each cell was tagged with a region and district.

geoBoundaries: Runfola, D. et al. (2020), geoBoundaries: A global database of
political administrative boundaries, PLoS ONE 15(4): e0231866.
https://doi.org/10.1371/journal.pone.0231866
