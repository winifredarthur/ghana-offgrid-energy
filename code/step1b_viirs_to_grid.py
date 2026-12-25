"""
Step 1b: put VIIRS annual night lights onto the national 1 km grid.

Usage:
    python step1b_viirs_to_grid.py [--force] VNL_*_2015_*.average_masked.dat.tif[.gz] ...

Reads the grid from generated/grid/ and writes to generated/features/.
Writes: generated/features/lights_by_year.csv

Method: only the Ghana window of the global raster is read, so file size does
not matter. Negative background values are clamped to zero BEFORE averaging,
per Table 3.6; note this makes the cell mean slightly higher than clamping
after averaging would, and that choice is recorded here deliberately. Each
15 arcsec pixel is assigned to the 1 km cell containing its centre and the cell
value is the MEAN of its pixels, so the result does not depend on how many
pixels happen to land inside.

A .gz input is decompressed to a temporary file first (about 12 GB for a global
year); the script refuses rather than filling the disk if there is no room.
"""
import sys, os, gzip, shutil, tempfile
import numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds, Window
import gridlib as G

BLOCK, PAD = 400, 0.1

def bin_mean(path, x0, y0, nx, ny, res, bbox):
    src = rasterio.open(path)
    G.check_epsg4326(src, path)
    w, s, e, n = bbox
    win = from_bounds(w - PAD, s - PAD, e + PAD, n + PAD,
                      transform=src.transform).round_offsets().round_lengths()
    win = win.intersection(Window(0, 0, src.width, src.height))
    if win.width <= 0 or win.height <= 0:
        raise SystemExit(f"{path}: the Ghana window falls outside this raster")
    wt = src.window_transform(win)
    tr = G.transformer()
    tot = np.zeros(nx * ny); cnt = np.zeros(nx * ny)
    H, W = int(win.height), int(win.width)
    for r in range(0, H, BLOCK):
        h = min(BLOCK, H - r)
        a = src.read(1, window=Window(win.col_off, win.row_off + r, W, h)).astype("float64")
        valid = np.isfinite(a)
        if src.nodata is not None:
            valid &= a != src.nodata
        if not valid.any():
            continue
        a = np.maximum(a, 0.0)
        rr, cc = np.nonzero(valid); v = a[rr, cc]
        lon, lat = rasterio.transform.xy(wt, rr + r, cc, offset="center")
        ri, ci, ok = G.to_cell_index(lon, lat, x0, y0, nx, ny, res, tr)
        idx = ri[ok] * nx + ci[ok]
        tot += np.bincount(idx, weights=v[ok], minlength=nx * ny)
        cnt += np.bincount(idx, minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, tot / cnt, np.nan)
    return mean.reshape(ny, nx), cnt.reshape(ny, nx)

def open_maybe_gz(p, tmps):
    if not p.endswith(".gz"):
        return p
    tmpdir = tempfile.gettempdir()
    G.need_free_space(os.path.getsize(p) * 35, tmpdir)   # VNL compresses ~35x
    fd, out = tempfile.mkstemp(suffix=".tif", dir=tmpdir); os.close(fd)
    print(f"  decompressing {os.path.basename(p)} to a temp file ...", flush=True)
    with gzip.open(p, "rb") as f, open(out, "wb") as o:
        shutil.copyfileobj(f, o, 1 << 24)
    tmps.append(out); return out

def main(argv):
    force = "--force" in argv
    paths = [p for p in argv if p != "--force"]
    if not paths:
        raise SystemExit(__doc__)
    x0, y0, nx, ny, bbox, res = G.load_spec()
    g = G.load_cells(nx, ny)
    OUT = G.out_path("lights_by_year.csv")
    G.refuse_overwrite(OUT, force)
    print(f"grid {nx} x {ny}, {len(g):,} cells; Ghana window {tuple(round(b,2) for b in bbox)}\n")
    tmps, done = [], 0
    try:
        for p in paths:
            year = G.year_of(p)
            if year is None:
                print(f"skip {p}: no year in the filename"); continue
            col = f"ntl_{year}"
            if col in g.columns:
                print(f"skip {p}: {col} already set by an earlier file"); continue
            mean, cnt = bin_mean(open_maybe_gz(p, tmps), x0, y0, nx, ny, res, bbox)
            g[col] = mean[g["row"].values, g["col"].values]
            px = cnt[g["row"].values, g["col"].values]
            miss = int(np.isnan(g[col]).sum()); done += 1
            print(f"{year}: cells with data {len(g)-miss:,}/{len(g):,} | pixels per cell "
                  f"{np.median(px):.1f} | median {np.nanmedian(g[col]):.3f} | "
                  f"p99 {np.nanpercentile(g[col],99):.2f} | max {np.nanmax(g[col]):.1f} nW/cm2/sr | "
                  f"lit >0.5 {(g[col]>0.5).sum():,}")
            if miss:
                print(f"  WARNING: {miss:,} cells had no pixel; widen PAD or check the raster extent")
    finally:
        for t in tmps:
            try: os.remove(t)
            except OSError: pass
    if not done:
        raise SystemExit("\nno rasters processed, nothing written")
    cols = ["cell_id"] + sorted(c for c in g.columns if c.startswith("ntl_"))
    g[cols].to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({done} year columns)")

if __name__ == "__main__":
    main(sys.argv[1:])
