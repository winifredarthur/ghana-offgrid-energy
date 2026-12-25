"""
Step 7: re-run the screening and the covering model on the parameter values
elicited from an expert interview, add a money budget, and test the mini-grid
bias against a known list of operating mini-grids.

Usage:  python step7_expert_parameters.py [--force]
Needs:  gap_scores.csv (Step 3).
Writes: expert_sites.csv, budget_curve.csv, expert_shortlist.csv, and
        minigrid_bias_test.csv when the fleet file is present

Parameter provenance. Chapter 3 left Q1 to Q12 to be set from the literature or
from practice. The following now come from an interview with a practitioner in
Ghana's energy sector, reported here without name or organisation:
    r_mg      2 km      service reach of a mini-grid from its generation
    min size  100 households
    plant     EUR 600,000 for a 100 kWp plant, i.e. EUR 6,000 per kWp
    connection GHS 2,000 per household connected
Sizing, 0.764 kWp per household, comes from an operating mini-grid fleet.

The bias test (7b) needs a list of operating mini-grids that is not published
with this repository. Without data/private/minigrid_fleet.json it is skipped;
see the README for the format.

Two conversions are NOT from the interview and are flagged as assumptions:
EUR 1 = GHS 13.0 (the 2026 average was about 12.87, range 12.27 to 13.73), and
people per household, where the national census figure and the fleet's
own figures disagree sharply, so both are carried through.
"""
import json, sys
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
import gridlib as G

R_MG_KM      = 2.0
MIN_HH       = 100
EUR_PER_KWP  = 6000.0          # the interview's EUR 600,000 per 100 kWp
GHS_PER_EUR  = 13.0            # assumption, not from the interview
GHS_PER_KWP  = EUR_PER_KWP * GHS_PER_EUR
KWP_PER_HH   = 0.7635556       # from an operating mini-grid fleet
GHS_PER_HH   = 2000.0          # connection cost, from the interview
HH_SIZES     = {"census_3.6": 3.6, "fleet_7.9": 7.9365079}
BASE_HH_SIZE = "census_3.6"
POP_MIN      = 50.0
BUDGETS_GHS  = [10e6, 25e6, 50e6, 100e6, 250e6, 500e6, 1e9, 2.5e9]
HEADLINE_GHS = 100e6

# Known operating mini-grids: {"people": int, "sites": [[community, kwp, district], ...]}
FLEET_FILE = G.DATA_DIR / "private" / "minigrid_fleet.json"


def site_cost_ghs(households):
    """Plant plus connections, in Ghana cedis."""
    return households * (KWP_PER_HH * GHS_PER_KWP + GHS_PER_HH)


def build_sites(d, nx, ny, hh_size):
    row, col = d["row"].to_numpy(), d["col"].to_numpy()
    lit = np.zeros((ny, nx), bool)
    lit[row, col] = (d["tau_robust"] == "always_lit").to_numpy()
    dist = ndimage.distance_transform_edt(~lit)[row, col]
    dark = np.zeros((ny, nx), bool)
    dark[row, col] = ((d["pop"] >= POP_MIN) & (d["gap_point"] > 0)).to_numpy()
    lab, n = ndimage.label(dark, structure=np.ones((3, 3), int))
    s = d.copy(); s["dist_km"] = dist; s["settlement"] = lab[row, col]
    s = s[s["settlement"] > 0].copy()
    s["wx"] = s["x"] * s["gap_point"]; s["wy"] = s["y"] * s["gap_point"]
    g = s.groupby("settlement")
    sites = pd.DataFrame({
        "gap": g["gap_point"].sum(), "pop": g["pop"].sum(),
        "n_cells": g.size(), "dist_grid_km": g["dist_km"].min(),
        "x": g["wx"].sum() / g["gap_point"].sum(),
        "y": g["wy"].sum() / g["gap_point"].sum(),
        "region": g["region"].agg(lambda v: v.mode().iat[0]),
        "district": g["district"].agg(lambda v: v.mode().iat[0]),
    }).reset_index()
    sites["households"] = sites["gap"] / hh_size
    sites["cost_ghs"] = site_cost_ghs(sites["households"])
    return sites, n


def budgeted_greedy(mg, r_km, budgets):
    xy = np.c_[mg["x"].to_numpy(), mg["y"].to_numpy()]
    dem = mg["gap"].to_numpy(); cost = mg["cost_ghs"].to_numpy()
    cover = cKDTree(xy).query_ball_point(xy, r=r_km * 1000.0)
    served = np.zeros(len(mg), bool)
    spent, picked, rows = 0.0, [], []
    budgets = sorted(budgets)
    bi = 0
    while bi < len(budgets):
        best, best_ratio, best_gain = -1, 0.0, 0.0
        for j in range(len(mg)):
            if served[j] and cost[j] > 0:
                pass
            gain = dem[cover[j]][~served[cover[j]]].sum()
            if gain <= 0 or cost[j] <= 0:
                continue
            ratio = gain / cost[j]
            if ratio > best_ratio and spent + cost[j] <= budgets[-1]:
                best, best_ratio, best_gain = j, ratio, gain
        if best < 0:
            break
        while bi < len(budgets) and spent + cost[best] > budgets[bi]:
            rows.append({"budget_ghs": budgets[bi], "sites": len(picked),
                         "spent_ghs": spent, "covered_gap": dem[served].sum(),
                         "covered_pct": 100 * dem[served].sum() / dem.sum()})
            bi += 1
        if bi >= len(budgets):
            break
        spent += cost[best]; served[cover[best]] = True; picked.append(best)
    while bi < len(budgets):
        rows.append({"budget_ghs": budgets[bi], "sites": len(picked),
                     "spent_ghs": spent, "covered_gap": dem[served].sum(),
                     "covered_pct": 100 * dem[served].sum() / dem.sum()})
        bi += 1
    return pd.DataFrame(rows), picked, dem, cost


def main(argv):
    force = "--force" in argv
    x0, y0, nx, ny, bbox, res = G.load_spec()
    d = pd.read_csv(G._find("gap_scores.csv"))
    G.refuse_overwrite(G.out_path("expert_sites.csv"), force)

    print("=" * 72)
    print("STEP 7a  screening and covering at the interview's parameters")
    print(f"  r_mg = {R_MG_KM:g} km, minimum {MIN_HH} households, "
          f"GHS {GHS_PER_KWP:,.0f}/kWp, {KWP_PER_HH:.3f} kWp/household, "
          f"GHS {GHS_PER_HH:,.0f}/connection")
    print(f"  cost per household served = GHS "
          f"{KWP_PER_HH*GHS_PER_KWP + GHS_PER_HH:,.0f}")

    out = {}
    for tag, hh in HH_SIZES.items():
        sites, nlab = build_sites(d, nx, ny, hh)
        thresh_people = MIN_HH * hh
        tech = np.where(sites["dist_grid_km"] <= 5.0, "grid_extension",
                 np.where(sites["gap"] >= thresh_people, "mini_grid", "stand_alone"))
        sites["technology"] = tech
        mg = sites[tech == "mini_grid"].reset_index(drop=True)
        print(f"\n-- people per household = {hh:.2f} ({tag}); "
              f"minimum settlement = {thresh_people:,.0f} people")
        print(f"   settlements {len(sites):,} | mini-grid candidates {len(mg):,} "
              f"| their gap population {mg['gap'].sum():,.0f}")
        if len(mg) == 0:
            continue
        curve, picked, dem, cost = budgeted_greedy(mg, R_MG_KM, BUDGETS_GHS)
        print(curve.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
        full = site_cost_ghs(mg["gap"].sum() / hh)
        print(f"   serving every mini-grid candidate would cost GHS {full/1e6:,.1f} m "
              f"({full/1e9:,.2f} bn)")
        out[tag] = (sites, mg, curve, picked, dem)

    sites, mg, curve, picked, dem = out[BASE_HH_SIZE]
    sites.to_csv(G.out_path("expert_sites.csv"), index=False)
    curve.to_csv(G.out_path("budget_curve.csv"), index=False)
    short = mg.loc[picked].copy()
    short.insert(0, "rank", np.arange(1, len(short) + 1))
    short.to_csv(G.out_path("expert_shortlist.csv"), index=False)
    hl = curve[curve["budget_ghs"] == HEADLINE_GHS].iloc[0]
    print(f"\n   at GHS {HEADLINE_GHS/1e6:,.0f} m: {hl['sites']:,.0f} sites, "
          f"{hl['covered_gap']:,.0f} people, {hl['covered_pct']:.1f}% of the pool")

    # ---------------------------------------------------------------- bias
    print("\n" + "=" * 72)
    print("STEP 7b  does the lights-only rule see the mini-grids that exist?")
    if not FLEET_FILE.exists():
        print("  skipped: data/private/minigrid_fleet.json not found")
        print("\nwrote expert_sites.csv, budget_curve.csv, expert_shortlist.csv")
        return
    fleet_data = json.loads(FLEET_FILE.read_text(encoding="utf-8"))
    fleet_people = fleet_data["people"]
    fleet = pd.DataFrame(fleet_data["sites"], columns=["community", "kwp", "district"])
    agg = fleet.groupby("district").agg(sites=("kwp", "size"), kwp=("kwp", "sum"))
    rows = []
    for dist, r in agg.iterrows():
        sub = d[d["district"] == dist]
        popd = sub[sub["pop"] >= POP_MIN]
        rows.append({
            "district": dist, "minigrid_sites": int(r["sites"]), "kwp": r["kwp"],
            "cells": len(sub), "populated_cells": len(popd),
            "population": sub["pop"].sum(),
            "cells_dark_every_draw": int((popd["tau_robust"] == "always_dark").sum()),
            "cells_lit_every_draw": int((popd["tau_robust"] == "always_lit").sum()),
            "gap_p50": sub["gap_p50"].sum(),
            "gap_rate_pct": 100 * sub["gap_p50"].sum() / sub["pop"].sum(),
        })
    bias = pd.DataFrame(rows).sort_values("kwp", ascending=False)
    bias["pct_populated_cells_dark"] = (100 * bias["cells_dark_every_draw"]
                                        / bias["populated_cells"])
    bias.to_csv(G.out_path("minigrid_bias_test.csv"), index=False)
    print(bias.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))

    tot_gap = bias["gap_p50"].sum()
    print(f"\n   these {len(agg)} districts hold {bias['population'].sum():,.0f} people")
    print(f"   the lights-only rule counts {tot_gap:,.0f} of them as unserved")
    print(f"   but {fleet_people:,} people in {len(fleet)} communities in these same")
    print(f"   districts have had mini-grid supply, {fleet['kwp'].sum():.2f} kWp in total")
    print(f"   so at least {100*fleet_people/tot_gap:.1f}% of the gap these districts")
    print(f"   are credited with is supply the rule cannot see")
    print("\nwrote expert_sites.csv, budget_curve.csv, expert_shortlist.csv, "
          "minigrid_bias_test.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
