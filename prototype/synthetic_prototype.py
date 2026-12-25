"""
Prototype: energy access gap score + budget-constrained mini-grid site selection.
Runs on SYNTHETIC Ghana-like data. Swap load_data() for real rasters later.

Variables (per 1 km cell i):
  pop[i]    persons                      <- WorldPop
  ntl[i]    VIIRS radiance, nW/cm2/sr    <- VIIRS annual composite
  pvout[i]  kWh/kWp/day                  <- Global Solar Atlas
  solar[i]  1 if existing solar install <- Negawatt (2014)
"""
import numpy as np, pandas as pd, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- PARAMETERS (the "variables" to tune) ----------------
P = dict(
    ntl_thresh=0.5,     # radiance at which P(electrified)=0.5
    ntl_steepness=2.0,  # logistic steepness on log-radiance
    pvout_lo=3.6, pvout_hi=4.8,   # solar viability ramp (kWh/kWp/day)
    pvout_min=3.8,      # hard exclusion below this
    min_gap_pop=20,     # ignore cells with < this expected unserved people
    radius_km=2,        # service radius of a mini-grid
    cand_stride=2,      # candidate every N cells
    kwh_pp_day=0.5,     # demand per person per day
    cost_fixed=30_000,  # USD per site
    cost_per_kwp=1_800, # USD per kWp
    budget=25_000_000,   # USD
    cover_frac=0.6,     # share of unserved pop in radius actually connected
)
rng = np.random.default_rng(42)

# ---------------- SYNTHETIC DATA ----------------
def load_data(H=120, W=90):
    yy, xx = np.mgrid[0:H, 0:W]
    north = 1 - yy / H                          # 1 = north
    pop = np.zeros((H, W))
    towns = [(rng.integers(5, H-5), rng.integers(5, W-5), rng.uniform(1500, 9000)) for _ in range(60)]
    towns += [(100, 20, 40000), (95, 60, 25000)]  # two big southern cities
    for (cy, cx, s) in towns:
        pop += s * np.exp(-((yy-cy)**2 + (xx-cx)**2) / (2*3.0**2))
    pop = rng.poisson(pop + 15 * (0.6 + 0.4*north))
    # electrification likelihood: high in south/cities, low in north/rural
    p_el = np.clip(0.25 + 0.6*(1-north) + 0.5*(pop/pop.max())**0.4, 0, 0.98)
    elec = rng.random((H, W)) < p_el
    ntl = np.where(elec, rng.lognormal(0.2 + 1.5*(pop/pop.max())**0.3, 0.8),
                         rng.lognormal(-2.2, 0.8))
    # mini-grid communities: electrified but dim (the known NTL weakness)
    minigrid = (~elec) & (rng.random((H, W)) < 0.04) & (pop > 150)
    ntl = np.where(minigrid, rng.lognormal(-1.8, 0.6), ntl)
    pvout = 3.7 + 1.1*north + rng.normal(0, 0.08, (H, W))
    solar = (minigrid | (rng.random((H, W)) < 0.003)).astype(int)
    truth_unserved = ~elec & ~minigrid
    return pop, ntl, pvout, solar, truth_unserved

# ---------------- GAP SCORE ----------------
def gap_score(pop, ntl, solar, p=P, use_solar_fix=True):
    p_el = 1 / (1 + np.exp(-p["ntl_steepness"] * (np.log(ntl + 1e-3) - np.log(p["ntl_thresh"]))))
    if use_solar_fix:                     # mitigate NTL under-detection
        p_el = np.where(solar > 0, np.maximum(p_el, 0.9), p_el)
    return pop * (1 - p_el), p_el

def solar_viability(pvout, p=P):
    v = np.clip((pvout - p["pvout_lo"]) / (p["pvout_hi"] - p["pvout_lo"]), 0, 1)
    return np.where(pvout >= p["pvout_min"], v, 0)

# ---------------- CANDIDATES + COVERAGE ----------------
def build_candidates(gap, viab, p=P):
    H, W = gap.shape
    R = p["radius_km"]
    eligible = (gap * (viab > 0)) >= p["min_gap_pop"]
    cands, cover = [], []
    yy, xx = np.mgrid[0:H, 0:W]
    for cy in range(0, H, p["cand_stride"]):
        for cx in range(0, W, p["cand_stride"]):
            m = ((yy-cy)**2 + (xx-cx)**2 <= R*R) & eligible
            pop_cov = gap[m].sum() * p["cover_frac"]
            if pop_cov < 200: continue
            kwp = gap[m].sum() * p["cover_frac"] * p["kwh_pp_day"] / (viab[m].mean()*1.2 + 3.0)
            cost = p["cost_fixed"] + p["cost_per_kwp"] * kwp
            cands.append((cy, cx, cost)); cover.append(np.flatnonzero(m.ravel()))
    return pd.DataFrame(cands, columns=["y", "x", "cost"]), cover

def value_vec(gap, viab, p=P):  # value of covering a cell = unserved pop * viability
    return (gap * viab * p["cover_frac"]).ravel()

def greedy(cands, cover, val, budget):
    covered = np.zeros(val.size, bool); chosen, spent = [], 0
    remaining = set(range(len(cands)))
    while remaining:
        best, bscore = None, 0
        for j in remaining:
            if spent + cands.cost[j] > budget: continue
            g = val[cover[j]][~covered[cover[j]]].sum()
            s = g / cands.cost[j]
            if s > bscore: best, bscore = j, s
        if best is None: break
        chosen.append(best); spent += cands.cost[best]
        covered[cover[best]] = True; remaining.discard(best)
    return chosen, val[covered].sum(), spent

def ilp(cands, cover, val, budget, tl=120):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix, vstack
    cells = np.unique(np.concatenate(cover)); idx = {c: i for i, c in enumerate(cells)}
    n, m = len(cands), len(cells)
    r, c, d = [], [], []
    for j, cv in enumerate(cover):
        for cell in cv: r.append(idx[cell]); c.append(j); d.append(-1.0)
    A1 = coo_matrix((d, (r, c)), shape=(m, n + m)).tolil()   # y_c - sum x_j <= 0
    for i in range(m): A1[i, n + i] = 1.0
    A2 = coo_matrix((cands.cost.values, ([0]*n, range(n))), shape=(1, n + m))
    obj = np.concatenate([np.zeros(n), -val[cells]])
    integrality = np.concatenate([np.ones(n), np.zeros(m)])
    res = milp(obj, constraints=[LinearConstraint(A1.tocsr(), -np.inf, 0),
                                 LinearConstraint(A2.tocsr(), -np.inf, budget)],
               integrality=integrality, bounds=Bounds(0, 1), options=dict(time_limit=tl))
    chosen = [j for j in range(n) if res.x[j] > 0.5]
    covered = np.zeros(val.size, bool)
    for j in chosen: covered[cover[j]] = True
    return chosen, val[covered].sum(), cands.cost[chosen].sum()

def jaccard(a, b): a, b = set(a), set(b); return len(a & b) / max(1, len(a | b))

# ---------------- RUN ----------------
if __name__ == "__main__":
    pop, ntl, pvout, solar, truth = load_data()
    print(f"Grid {pop.shape}, total pop {pop.sum():,.0f}, truly unserved {pop[truth].sum():,.0f}")

    # 1. Gap score validation against synthetic ground truth
    for fix in (False, True):
        gap, p_el = gap_score(pop, ntl, solar, use_solar_fix=fix)
        est = gap.sum(); true = pop[truth].sum()
        corr = np.corrcoef(gap.ravel(), (pop*truth).ravel())[0, 1]
        print(f"solar-fix={fix}: est unserved {est:,.0f} vs true {true:,.0f} ({est/true:.2f}x), cell corr {corr:.3f}")

    gap, _ = gap_score(pop, ntl, solar)
    viab = solar_viability(pvout)
    cands, cover = build_candidates(gap, viab)
    val = value_vec(gap, viab)
    print(f"{len(cands)} candidates, median cost ${cands.cost.median():,.0f}")

    t = time.time(); gc, gv, gs = greedy(cands, cover, val, P["budget"]); tg = time.time()-t
    t = time.time(); ic, iv, is_ = ilp(cands, cover, val, P["budget"]); ti = time.time()-t
    print(f"Greedy: {len(gc)} sites, pop {gv:,.0f}, ${gs:,.0f}, {tg:.1f}s")
    print(f"ILP   : {len(ic)} sites, pop {iv:,.0f}, ${is_:,.0f}, {ti:.1f}s  (greedy = {gv/iv:.1%} of ILP)")
    print(f"Site overlap greedy vs ILP (Jaccard): {jaccard(gc, ic):.2f}")

    # 2. Sensitivity: which variables move the shortlist?
    rows = []
    def run(label, **kw):
        q = {**P, **kw}
        g, _ = gap_score(pop, ntl, solar, q); v = viab if "pvout_min" not in kw else solar_viability(pvout, q)
        c, cv = build_candidates(g, v, q); vl = value_vec(g, v, q)
        ch, pv, sp = greedy(c, cv, vl, q["budget"])
        sites = {(int(c.y[j]), int(c.x[j])) for j in ch}
        rows.append((label, len(ch), pv, sites))
    run("baseline")
    for k, vals in [("ntl_thresh", [0.25, 1.0]), ("radius_km", [1, 3]),
                    ("budget", [12_000_000, 50_000_000]), ("pvout_min", [4.2]), ("cover_frac", [0.4, 0.8])]:
        for v in vals: run(f"{k}={v}", **{k: v})
    base = rows[0][3]
    sens = pd.DataFrame([(l, n, f"{pv:,.0f}", round(len(s & base)/max(1, len(s | base)), 2)) for l, n, pv, s in rows],
                        columns=["scenario", "sites", "pop_covered", "jaccard_vs_baseline"])
    print("\nSensitivity (greedy):\n", sens.to_string(index=False))
    sens.to_csv("sensitivity.csv", index=False)

    # 3. Map
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(np.log1p(pop), cmap="viridis"); ax[0].set_title("Population (log)")
    im = ax[1].imshow(gap, cmap="Reds"); ax[1].set_title("Energy access gap score"); plt.colorbar(im, ax=ax[1], shrink=.7)
    ax[2].imshow(gap, cmap="Greys", alpha=.5)
    ax[2].scatter(cands.x[gc], cands.y[gc], c="red", s=40, label="Greedy")
    ax[2].scatter(cands.x[ic], cands.y[ic], facecolors="none", edgecolors="blue", s=90, label="ILP")
    ax[2].legend(); ax[2].set_title(f"Selected sites (budget ${P['budget']/1e6:.1f}M)")
    for a in ax: a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig("prototype_map.png", dpi=130)
