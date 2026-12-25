"""
Step 6: sensitivity of the screening and the shortlist to the three parameters
that Chapter 3 leaves to be set from the literature or from the interviews.

Usage:  python step6_sensitivity.py [--force]
Needs:  gap_scores.csv (Step 3).  Writes: sensitivity.csv

Varied one at a time around the base case (Saltelli et al., 2008, screening
stage): D_grid, the distance from the proxy network below which a settlement is
assigned to grid extension; MG_pop, the gap population a settlement needs to
qualify for a mini-grid; and r_mg, the service radius of a mini-grid in the
covering model. The point is not to pick a value but to show which conclusions
survive across the plausible range and which do not.
"""
import sys, itertools
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
import gridlib as G

POP_MIN = 50.0
P_REPORT = 50
D_GRID = [2.0, 5.0, 10.0, 15.0, 20.0]
MG_POP = [250.0, 500.0, 1000.0]
R_MG   = [3.0, 5.0, 10.0]
BASE   = (5.0, 500.0, 5.0)


def build(d, nx, ny):
    row, col = d["row"].to_numpy(), d["col"].to_numpy()
    lit = np.zeros((ny, nx), bool)
    lit[row, col] = (d["tau_robust"] == "always_lit").to_numpy()
    d = d.copy()
    d["dist_km"] = ndimage.distance_transform_edt(~lit)[row, col]
    dark = np.zeros((ny, nx), bool)
    dark[row, col] = ((d["pop"] >= POP_MIN) & (d["gap_point"] > 0)).to_numpy()
    lab, n = ndimage.label(dark, structure=np.ones((3, 3), int))
    d["settlement"] = lab[row, col]
    s = d[d["settlement"] > 0].copy()
    s["wx"] = s["x"] * s["gap_point"]; s["wy"] = s["y"] * s["gap_point"]
    g = s.groupby("settlement")
    sites = pd.DataFrame({
        "gap": g["gap_point"].sum(), "pop": g["pop"].sum(),
        "dist_grid_km": g["dist_km"].min(),
        "x": g["wx"].sum() / g["gap_point"].sum(),
        "y": g["wy"].sum() / g["gap_point"].sum(),
    }).reset_index()
    return sites, n


def run(sites, d_grid, mg_pop, r_mg):
    tech = np.where(sites["dist_grid_km"] <= d_grid, "grid",
             np.where(sites["gap"] >= mg_pop, "mini", "stand"))
    mg = sites[tech == "mini"]
    out = {"d_grid_km": d_grid, "mg_pop": mg_pop, "r_mg_km": r_mg,
           "n_grid": int((tech == "grid").sum()),
           "n_mini": len(mg), "n_stand": int((tech == "stand").sum()),
           "gap_grid": sites.loc[tech == "grid", "gap"].sum(),
           "gap_mini": mg["gap"].sum(),
           "gap_stand": sites.loc[tech == "stand", "gap"].sum()}
    if len(mg) == 0:
        out.update(covered_p50=0.0, covered_pct_p50=np.nan, top50_ids="")
        return out
    xy = np.c_[mg["x"].to_numpy(), mg["y"].to_numpy()]
    dem = mg["gap"].to_numpy()
    cover = cKDTree(xy).query_ball_point(xy, r=r_mg * 1000.0)
    served = np.zeros(len(mg), bool); picked = []
    for _ in range(min(P_REPORT, len(mg))):
        gains = [dem[c][~served[c]].sum() for c in cover]
        j = int(np.argmax(gains))
        if gains[j] <= 0:
            break
        picked.append(j); served[cover[j]] = True
    out.update(covered_p50=dem[served].sum(),
               covered_pct_p50=100 * dem[served].sum() / dem.sum(),
               top50_ids=";".join(str(int(mg.iloc[j]["settlement"])) for j in picked))
    return out


def main(argv):
    force = "--force" in argv
    x0, y0, nx, ny, bbox, res = G.load_spec()
    d = pd.read_csv(G._find("gap_scores.csv"))
    G.refuse_overwrite(G.out_path("sensitivity.csv"), force)
    sites, n = build(d, nx, ny)
    print(f"{len(sites):,} settlements, total gap {sites['gap'].sum():,.0f}\n")

    rows = [run(sites, *BASE) | {"varied": "base"}]
    for v in D_GRID:
        if v != BASE[0]:
            rows.append(run(sites, v, BASE[1], BASE[2]) | {"varied": "D_grid"})
    for v in MG_POP:
        if v != BASE[1]:
            rows.append(run(sites, BASE[0], v, BASE[2]) | {"varied": "MG_pop"})
    for v in R_MG:
        if v != BASE[2]:
            rows.append(run(sites, BASE[0], BASE[1], v) | {"varied": "r_mg"})
    t = pd.DataFrame(rows)

    base_ids = set(t.loc[0, "top50_ids"].split(";"))
    t["overlap_with_base_pct"] = [
        100 * len(base_ids & set(r.split(";"))) / max(len(base_ids), 1)
        for r in t["top50_ids"]]
    t.drop(columns=["top50_ids"]).to_csv(G.out_path("sensitivity.csv"), index=False)
    show = ["varied", "d_grid_km", "mg_pop", "r_mg_km", "n_mini", "gap_mini",
            "gap_grid", "covered_p50", "covered_pct_p50", "overlap_with_base_pct"]
    print(t[show].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print("\nwrote sensitivity.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
