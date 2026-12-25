"""
Step 1: put WorldPop 100 m population counts onto the national 1 km grid.

Usage:
    python step1_pop_to_grid.py [--force] gha_pop_2015_*.tif ... gha_pop_2023_*.tif

Reads the grid from generated/grid/ and writes to generated/features/.
Writes: generated/features/pop_by_year.csv

Method: every 100 m pixel is assigned whole to the 1 km cell containing its
centre, then summed, so population is conserved. Three totals are printed per
year: what the raster holds, what lands anywhere on the grid, and what lands on
a cell inside Ghana. The difference between the last two is coastal and border
pixels, and it belongs in the data log.
"""
import sys, numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
import gridlib as G

BLOCK = 512

def bin_counts(path, x0, y0, nx, ny, res):
    src = rasterio.open(path)
    G.check_epsg4326(src, path)
    tr = G.transformer()
    flat = np.zeros(nx * ny, dtype=np.float64)
    raw = on_grid = 0.0
    for r in range(0, src.height, BLOCK):
        h = min(BLOCK, src.height - r)
        a = src.read(1, window=Window(0, r, src.width, h)).astype("float64")
        valid = np.isfinite(a)
        if src.nodata is not None:
            valid &= a != src.nodata
        raw += float(a[valid].sum())
        m = valid & (a > 0)
        if not m.any():
            continue
        rr, cc = np.nonzero(m); v = a[rr, cc]
        lon, lat = rasterio.transform.xy(src.transform, rr + r, cc, offset="center")
        ri, ci, ok = G.to_cell_index(lon, lat, x0, y0, nx, ny, res, tr)
        on_grid += float(v[ok].sum())
        flat += np.bincount(ri[ok] * nx + ci[ok], weights=v[ok], minlength=nx * ny)
    return flat.reshape(ny, nx), raw, on_grid

def main(argv):
    force = "--force" in argv
    paths = [p for p in argv if p != "--force"]
    if not paths:
        raise SystemExit(__doc__)
    x0, y0, nx, ny, _, res = G.load_spec()
    g = G.load_cells(nx, ny)
    OUT = G.out_path("pop_by_year.csv")
    G.refuse_overwrite(OUT, force)
    print(f"grid {nx} x {ny}, {len(g):,} cells inside Ghana\n")
    done = 0
    for p in paths:
        year = G.year_of(p)
        if year is None:
            print(f"skip {p}: no year in the filename"); continue
        acc, raw, on_grid = bin_counts(p, x0, y0, nx, ny, res)
        col = f"pop_{year}"
        if col in g.columns:
            print(f"skip {p}: {col} already set by an earlier file"); continue
        g[col] = acc[g["row"].values, g["col"].values]
        on_gh = g[col].sum(); done += 1
        print(f"{year}: raster {raw:,.0f} | on grid {on_grid:,.0f} | on Ghana cells {on_gh:,.0f} "
              f"({100*on_gh/raw:.2f}%) | outside Ghana {raw-on_gh:,.0f} | populated cells {(g[col]>0).sum():,}")
    if not done:
        raise SystemExit("\nno rasters processed, nothing written")
    cols = ["cell_id", "region", "district"] + sorted(c for c in g.columns if c.startswith("pop_"))
    g[[c for c in cols if c in g.columns]].to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({done} year columns)")

if __name__ == "__main__":
    main(sys.argv[1:])
