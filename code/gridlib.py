"""
Shared helpers for the Ghana off-grid pipeline.

Layout (see README.md at the project root):
    code/        this file and the step scripts
    source/      raw downloads, never written to
    generated/   everything the scripts produce
    data/        small gridded inputs shipped with the repository

Paths are resolved from this file's location, so the scripts work from any
working directory. No geopandas needed.
"""
import json, os, re, shutil
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from pyproj import Transformer

_here = Path(__file__).resolve().parent
ROOT = _here.parent if _here.name == "code" else _here
GRID_DIR = ROOT / "generated" / "grid"
FEATURE_DIR = ROOT / "generated" / "features"
DATA_DIR = ROOT / "data"

def _find(name):
    """Newly generated files win over the shipped data/ copies; .gz is accepted."""
    for d in (GRID_DIR, FEATURE_DIR, ROOT, _here, Path.cwd(), DATA_DIR):
        for p in (d / name, d / (name + ".gz")):
            if p.exists():
                return p
    raise SystemExit(
        f"cannot find {name}. Looked in {GRID_DIR}, {FEATURE_DIR}, {ROOT}, "
        f"{DATA_DIR} and the current folder. Run code/organise.py --go if you have not organised the "
        f"folder yet.")

def load_spec():
    s = json.loads(_find("grid_spec.json").read_text())
    return s["x0"], s["y0"], s["nx"], s["ny"], tuple(s["lonlat_bbox"]), s["res_m"]

def load_cells(nx, ny):
    path = _find("grid_1km_cells.csv")
    g = pd.read_csv(path)
    for c in ("cell_id", "row", "col"):
        if c not in g.columns:
            raise SystemExit(f"{path}: missing column '{c}'")
    if g["row"].max() >= ny or g["col"].max() >= nx or g[["row", "col"]].min().min() < 0:
        raise SystemExit(
            f"{path} does not match grid_spec.json (rows up to {g['row'].max()} vs ny={ny}, "
            f"cols up to {g['col'].max()} vs nx={nx}). The two files must come from the same grid.")
    return g

def out_path(name):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    return FEATURE_DIR / name

def year_of(path):
    m = re.search(r"(?:^|[^0-9])((?:19|20)\d{2})(?:[^0-9]|$)", os.path.basename(str(path)))
    return m.group(1) if m else None

def check_epsg4326(src, path):
    if src.crs is None or src.crs.to_epsg() != 4326:
        raise SystemExit(f"{path}: expected EPSG:4326, got {src.crs}")

def transformer():
    return Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)

def to_cell_index(lon, lat, x0, y0, nx, ny, res, tr):
    X, Y = tr.transform(np.asarray(lon), np.asarray(lat))
    ci = np.floor((X - x0) / res).astype(np.int64)
    ri = np.floor((Y - y0) / res).astype(np.int64)
    return ri, ci, (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)

def refuse_overwrite(path, force):
    if Path(path).exists() and not force:
        raise SystemExit(f"{path} already exists. Re-run with --force to replace it.")

def need_free_space(bytes_needed, where):
    free = shutil.disk_usage(where).free
    if free < bytes_needed * 1.1:
        raise SystemExit(
            f"not enough free space in {where}: need about {bytes_needed/1e9:.1f} GB, "
            f"have {free/1e9:.1f} GB. Decompress the .gz yourself onto a bigger drive "
            f"and pass the .tif instead.")
