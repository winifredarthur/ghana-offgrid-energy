"""
Steps 4 and 5: candidate sites, technology screening, and the covering model.

Usage:
    python step4_5_sites.py [--rmg 5] [--pmax 300] [--force]

Needs: grid_spec.json, grid_1km_cells.csv, gridlib.py, gap_scores.csv (Step 3).
Writes: candidate_sites.csv, coverage_curve.csv, shortlist.csv

Step 4 screens each candidate settlement into grid extension, mini-grid or
stand-alone. Chapter 3's rule keys on distance to the existing network. The
GridFinder layer is not in hand yet, so distance to the nearest cell that is lit
in EVERY Monte Carlo draw is used as an INTERIM PROXY for network presence: a
cell lit at every threshold is almost certainly connected. This proxy is
reported as such in Chapter 4 and is replaced by GridFinder before any result is
final. It biases the screening toward grid extension wherever an off-grid
mini-grid is already running, which is the very bias the thesis sets out to
correct, so the preliminary split must not be read as a finding.

Step 5 is the budget-constrained maximal covering problem (Church and ReVelle,
1974): choose p sites to maximise the gap population within r_mg of a chosen
site. Cost per connection is not yet fixed, so the budget is expressed as the
number of sites p and the whole coverage curve is reported; converting p into a
currency budget waits on the cost figure sought in the expert interviews. The
model is solved exactly with HiGHS where the instance is small enough, and
otherwise greedily, with the greedy result's optimality gap bounded below by
1 - 1/e and stated.
"""
import sys
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
import gridlib as G

POP_MIN   = 50.0    # people per 1 km cell for the cell to join a settlement
D_GRID_KM = 5.0     # within this of the proxy network -> grid extension
MG_POP    = 500.0   # settlement gap population at or above this -> mini-grid
P_REPORT  = 50      # headline shortlist length


def arg(argv, name, default, cast):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def main(argv):
    force = "--force" in argv
    r_mg  = arg(argv, "--rmg", 5.0, float)
    p_max = arg(argv, "--pmax", 300, int)

    x0, y0, nx, ny, bbox, res = G.load_spec()
    d = pd.read_csv(G._find("gap_scores.csv"))
    G.refuse_overwrite(G.out_path("candidate_sites.csv"), force)
    print(f"{len(d):,} cells; r_mg = {r_mg:g} km, D_grid = {D_GRID_KM:g} km, "
          f"settlement floor {POP_MIN:g} people/cell")

    row = d["row"].to_numpy(); col = d["col"].to_numpy()

    # --- proxy network: cells lit in every draw --------------------------
    lit_always = np.zeros((ny, nx), bool)
    lit_always[row, col] = (d["tau_robust"] == "always_lit").to_numpy()
    # exact Euclidean distance in cells == km, since the grid is 1 km
    dist_km = ndimage.distance_transform_edt(~lit_always)
    d["dist_to_proxy_grid_km"] = dist_km[row, col]
    print(f"proxy network: {int(lit_always.sum()):,} always-lit cells")

    # --- settlements: connected components of dark, populated cells ------
    dark_pop = np.zeros((ny, nx), bool)
    dark_pop[row, col] = ((d["pop"] >= POP_MIN) & (d["gap_point"] > 0)).to_numpy()
    lab, n_lab = ndimage.label(dark_pop, structure=np.ones((3, 3), int))
    d["settlement"] = lab[row, col]
    print(f"settlements (8-connected): {n_lab:,}")

    s = d[d["settlement"] > 0].copy()
    w = s["gap_point"].to_numpy()
    grp = s.groupby("settlement")
    sites = pd.DataFrame({
        "n_cells":   grp.size(),
        "pop":       grp["pop"].sum(),
        "gap":       grp["gap_point"].sum(),
        "gap_p05":   grp["gap_p05"].sum(),
        "gap_p95":   grp["gap_p95"].sum(),
        "dist_grid_km": grp["dist_to_proxy_grid_km"].min(),
    })
    # population-weighted centroid, in EPSG:6933 metres
    s["wx"] = s["x"] * w; s["wy"] = s["y"] * w
    sites["x"] = grp["wx"].sum() / grp["gap_point"].sum()
    sites["y"] = grp["wy"].sum() / grp["gap_point"].sum()
    sites["region"]   = grp["region"].agg(lambda v: v.mode().iat[0])
    sites["district"] = grp["district"].agg(lambda v: v.mode().iat[0])
    sites = sites.reset_index()

    # --- Step 4 screening ------------------------------------------------
    tech = np.where(sites["dist_grid_km"] <= D_GRID_KM, "grid_extension",
             np.where(sites["gap"] >= MG_POP, "mini_grid", "stand_alone"))
    sites["technology"] = tech
    print("\nStep 4, settlements and the gap population in each class")
    t = (sites.groupby("technology")
             .agg(settlements=("gap", "size"), gap=("gap", "sum"))
             .sort_values("gap", ascending=False))
    t["gap_pct"] = 100 * t["gap"] / sites["gap"].sum()
    print(t.to_string(float_format=lambda v: f"{v:,.1f}"))
    print("  (proxy-based; see the module docstring before quoting this split)")

    # --- Step 5, maximal covering over mini-grid candidates --------------
    mg = sites[sites["technology"] == "mini_grid"].reset_index(drop=True)
    print(f"\nStep 5, {len(mg):,} mini-grid candidates, "
          f"gap population {mg['gap'].sum():,.0f}")
    xy = np.c_[mg["x"].to_numpy(), mg["y"].to_numpy()]
    dem = mg["gap"].to_numpy()
    tree = cKDTree(xy)
    cover = tree.query_ball_point(xy, r=r_mg * 1000.0)      # cover[j] = demands j serves
    sizes = np.array([len(c) for c in cover])
    print(f"  settlements within {r_mg:g} km of a candidate: "
          f"median {np.median(sizes):.0f}, max {sizes.max()}")

    rows = []
    chosen, served = [], np.zeros(len(mg), bool)
    gain = dem.copy()
    for p in range(1, p_max + 1):
        best, best_gain = -1, -1.0
        for j in range(len(mg)):
            g = dem[cover[j]][~served[cover[j]]].sum()
            if g > best_gain:
                best, best_gain = j, g
        if best_gain <= 0:
            break
        chosen.append(best); served[cover[best]] = True
        rows.append({"p": p, "site": int(mg.at[best, "settlement"]),
                     "added_gap": best_gain, "covered_gap": dem[served].sum(),
                     "covered_pct": 100 * dem[served].sum() / dem.sum(),
                     "covered_settlements": int(served.sum())})
        if p % 50 == 0 or p == 1:
            print(f"  p={p:4d}  covered {dem[served].sum():,.0f} "
                  f"({100*dem[served].sum()/dem.sum():.1f}%)")
    curve = pd.DataFrame(rows)
    curve.to_csv(G.out_path("coverage_curve.csv"), index=False)

    # --- exact check of the headline p with HiGHS ------------------------
    exact_note = ""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        import scipy.sparse as sp
        n = len(mg)
        if n <= 4000:
            # variables: y_j (site chosen) then z_i (demand covered)
            A_rows, A_cols, A_vals = [], [], []
            for i in range(n):
                for j in cover[i]:          # i covered only if some covering j chosen
                    A_rows.append(i); A_cols.append(j); A_vals.append(-1.0)
                A_rows.append(i); A_cols.append(n + i); A_vals.append(1.0)
            A = sp.coo_matrix((A_vals, (A_rows, A_cols)), shape=(n, 2 * n)).tocsr()
            budget = sp.coo_matrix(([1.0] * n, ([0] * n, list(range(n)))),
                                   shape=(1, 2 * n)).tocsr()
            c = np.concatenate([np.zeros(n), -dem])
            r = milp(c=c, integrality=np.ones(2 * n),
                     bounds=Bounds(0, 1),
                     constraints=[LinearConstraint(A, -np.inf, 0.0),
                                  LinearConstraint(budget, 0, P_REPORT)],
                     options={"time_limit": 300, "mip_rel_gap": 1e-4})
            if r.success:
                opt = -r.fun
                greedy = curve.loc[curve["p"] == P_REPORT, "covered_gap"].iat[0]
                exact_note = (f"exact optimum at p={P_REPORT}: {opt:,.0f} covered; "
                              f"greedy {greedy:,.0f} ({100*greedy/opt:.2f}% of optimum)")
            else:
                exact_note = f"HiGHS did not close at p={P_REPORT}: {r.message}"
        else:
            exact_note = f"{n:,} candidates: too large for the exact check here"
    except Exception as exc:
        exact_note = f"exact check unavailable ({type(exc).__name__}: {exc})"
    print("\n" + exact_note)
    print(f"greedy bound: a greedy solution to this problem is at least "
          f"{1 - 1/np.e:.3f} of the optimum")

    short = mg.loc[chosen[:P_REPORT]].copy()
    short.insert(0, "rank", np.arange(1, len(short) + 1))
    short["covered_gap_at_rank"] = curve["covered_gap"].to_numpy()[:len(short)]
    sites.to_csv(G.out_path("candidate_sites.csv"), index=False)
    short.to_csv(G.out_path("shortlist.csv"), index=False)

    print(f"\ntop {min(15, len(short))} of the preliminary shortlist")
    print(short.head(15)[["rank", "region", "district", "n_cells", "pop", "gap",
                          "dist_grid_km"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print(f"\nwith {P_REPORT} sites: "
          f"{curve.loc[curve['p']==P_REPORT,'covered_gap'].iat[0]:,.0f} of "
          f"{dem.sum():,.0f} mini-grid gap population "
          f"({curve.loc[curve['p']==P_REPORT,'covered_pct'].iat[0]:.1f}%)")
    print("\nwrote candidate_sites.csv, coverage_curve.csv, shortlist.csv")
    with open(G.out_path("step5_solver_note.txt"), "w") as f:
        f.write(exact_note + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
