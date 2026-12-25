"""
Steps 2 and 3: electrification baseline and the gap score, on the national 1 km grid.

Usage:
    python step2_gap_score.py [--year 2023] [--ntl 2025] [--draws 1000] [--force]

Needs: grid_spec.json, grid_1km_cells.csv, pop_by_year.csv (Step 1) and
lights_by_year.csv (Step 1b), from generated/ or the shipped copies in data/.
Writes: gap_scores.csv, gap_draws_national.csv, gap_by_region.csv

Step 2 is the lights-only baseline declared in Chapter 3 as zb: a cell counts as
supplied when its annual mean radiance reaches a threshold tau, so p_hat is 1 or
0 and no labels or trained model are needed. Step 3 is the gap score

    G_i = P_i * (1 - p_hat_i)

read as the people living in a square with no supply.

Monte Carlo (Chapter 3, R >= 1000, 90 per cent interval) carries three
assumptions, each PROVISIONAL and flagged in Chapter 4 as needing supervisor
sign-off before any result is reported as final:
  A1  tau ~ Uniform(TAU_LO, TAU_HI), spanning the VIIRS thresholds used in the
      published tier work; shared across all cells within a draw.
  A2  a shared population bias b ~ Normal(0, BIAS_SD), one value per draw,
      standing for the systematic WorldPop-census discrepancy measured for 2021.
  A3  independent per-cell population noise, lognormal with coefficient of
      variation CELL_CV.
A2 is deliberately separate from A3: perturbing cells independently alone would
make the national interval collapse and overstate confidence in the total.
"""
import sys, os
import numpy as np, pandas as pd
import gridlib as G

TAU_LO, TAU_HI = 0.25, 1.00     # A1  nW/cm2/sr
BIAS_SD        = 0.04           # A2  shared, from the +3.9% WorldPop-census gap
CELL_CV        = 0.20           # A3  independent per cell
CHUNK          = 20000
SEED           = 20261209


def arg(argv, name, default, cast):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def main(argv):
    force = "--force" in argv
    pop_year = arg(argv, "--year", 2023, int)
    ntl_year = arg(argv, "--ntl", 2025, int)
    draws    = arg(argv, "--draws", 1000, int)
    if draws < 1000:
        raise SystemExit("Chapter 3 commits to R >= 1000 draws")

    x0, y0, nx, ny, bbox, res = G.load_spec()
    cells = G.load_cells(nx, ny)
    pop = pd.read_csv(G._find("pop_by_year.csv"))
    ntl = pd.read_csv(G._find("lights_by_year.csv"))

    pcol, ncol = f"pop_{pop_year}", f"ntl_{ntl_year}"
    for col, src in ((pcol, "pop_by_year.csv"), (ncol, "lights_by_year.csv")):
        if col not in (pop.columns if src.startswith("pop") else ntl.columns):
            raise SystemExit(f"{src} has no column {col}")

    d = (cells[["cell_id", "row", "col", "x", "y", "region", "district"]]
         .merge(pop[["cell_id", pcol]], on="cell_id", how="left")
         .merge(ntl[["cell_id", ncol]], on="cell_id", how="left"))
    if d[[pcol, ncol]].isna().any().any():
        raise SystemExit("some cells have no population or no radiance; "
                         "re-run Step 1 / Step 1b over the whole grid")
    G.refuse_overwrite(G.out_path("gap_scores.csv"), force)

    P = d[pcol].to_numpy(float)
    R = d[ncol].to_numpy(float)
    n = len(d)
    print(f"grid {nx} x {ny}, {n:,} cells | population {pop_year} | radiance {ntl_year}")
    print(f"national population {P.sum():,.0f}")

    # --- Step 2, point estimate at the central threshold -------------------
    tau0 = (TAU_LO + TAU_HI) / 2
    lit0 = R >= tau0
    phat0 = lit0.astype(float)
    g0 = P * (1 - phat0)
    print(f"\nStep 2  tau = {tau0:.3f} nW/cm2/sr")
    print(f"  cells counted supplied   {lit0.sum():,} ({100*lit0.mean():.1f}%)")
    print(f"  population in those      {P[lit0].sum():,.0f} ({100*P[lit0].sum()/P.sum():.1f}%)")
    print(f"  populated and dark       {int(((P>0)&~lit0).sum()):,} cells")
    print(f"Step 3  national gap score {g0.sum():,.0f} people")

    # --- always-dark / always-lit / threshold-sensitive -------------------
    always_dark = R < TAU_LO
    always_lit  = R >= TAU_HI
    flips = ~(always_dark | always_lit)
    print(f"\n  robust to tau: dark in every draw {int(always_dark.sum()):,} cells, "
          f"{P[always_dark].sum():,.0f} people")
    print(f"                 lit in every draw  {int(always_lit.sum()):,} cells")
    print(f"  threshold-sensitive               {int(flips.sum()):,} cells, "
          f"{P[flips].sum():,.0f} people")

    # --- Monte Carlo ------------------------------------------------------
    rng = np.random.default_rng(SEED)
    tau_d  = rng.uniform(TAU_LO, TAU_HI, draws)
    bias_d = rng.normal(0.0, BIAS_SD, draws)
    sigma  = np.sqrt(np.log(1 + CELL_CV**2))
    regions = d["region"].to_numpy()
    uniq = pd.unique(regions)
    rcode = pd.Series(np.arange(len(uniq)), index=uniq).reindex(regions).to_numpy()

    nat = np.zeros(draws)
    reg = np.zeros((draws, len(uniq)))
    lo = np.zeros(n); md = np.zeros(n); hi = np.zeros(n); pdark = np.zeros(n)
    print(f"\nMonte Carlo, {draws} draws (A1 tau U({TAU_LO},{TAU_HI}), "
          f"A2 bias sd {BIAS_SD}, A3 cell CV {CELL_CV})")
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        Pc, Rc = P[s:e, None], R[s:e, None]
        noise = rng.lognormal(-0.5 * sigma**2, sigma, (e - s, draws))
        Pd = Pc * (1 + bias_d[None, :]) * noise
        unlit = (Rc < tau_d[None, :])
        g = Pd * unlit
        q = np.percentile(g, [5, 50, 95], axis=1)
        lo[s:e], md[s:e], hi[s:e] = q[0], q[1], q[2]
        pdark[s:e] = unlit.mean(axis=1)
        nat += g.sum(axis=0)
        np.add.at(reg, (slice(None), rcode[s:e]), 0)   # shape guard
        for k in range(len(uniq)):
            m = rcode[s:e] == k
            if m.any():
                reg[:, k] += g[m].sum(axis=0)
        print(f"  cells {e:,}/{n:,}", end="\r", flush=True)
    print()

    nlo, nmd, nhi = np.percentile(nat, [5, 50, 95])
    print(f"\nnational gap score, median {nmd:,.0f}  90% interval "
          f"[{nlo:,.0f}, {nhi:,.0f}]")

    out = pd.DataFrame({
        "cell_id": d["cell_id"], "row": d["row"], "col": d["col"],
        "x": d["x"], "y": d["y"], "region": d["region"], "district": d["district"],
        "pop": P, "ntl": R,
        "phat_point": phat0, "gap_point": g0,
        "p_unlit_mc": pdark, "gap_p05": lo, "gap_p50": md, "gap_p95": hi,
        "tau_robust": np.where(always_dark, "always_dark",
                        np.where(always_lit, "always_lit", "sensitive")),
    })
    out.to_csv(G.out_path("gap_scores.csv"), index=False)
    pd.DataFrame({"draw": np.arange(draws), "tau": tau_d, "bias": bias_d,
                  "national_gap": nat}).to_csv(G.out_path("gap_draws_national.csv"), index=False)

    rt = pd.DataFrame(reg, columns=uniq)
    summ = pd.DataFrame({
        "region": uniq,
        "population": [P[regions == u].sum() for u in uniq],
        "gap_point": [g0[regions == u].sum() for u in uniq],
        "gap_p05": rt.quantile(0.05).values,
        "gap_p50": rt.quantile(0.50).values,
        "gap_p95": rt.quantile(0.95).values,
    }).sort_values("gap_p50", ascending=False)
    summ["share_of_gap_pct"] = 100 * summ["gap_p50"] / summ["gap_p50"].sum()
    summ["gap_rate_pct"] = 100 * summ["gap_p50"] / summ["population"]
    summ.to_csv(G.out_path("gap_by_region.csv"), index=False)
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print("\nwrote gap_scores.csv, gap_draws_national.csv, gap_by_region.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
