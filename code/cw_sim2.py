"""Extended CA validation: three spatial patterns, many seeds, distribution of errors.
Patterns: uniform; clustered (mixture of 5 Gaussian clusters, sd 1 km, truncated to the square);
center-concentrated (radial exponential decay from the center, scale 3 km, truncated).
For non-uniform patterns the 'local CA' integrates k1*sqrt(density) over 1 km^2 cells (BHH for non-uniform density)."""
import numpy as np, pandas as pd, os, time, sys
from model_v1 import Params, per_stop_cost
from cw_sim import solve_cw

def gen(n, A, seed, pattern):
    rng = np.random.default_rng(seed); s = np.sqrt(A)
    if pattern == "uniform":
        pts = rng.uniform(0, s, size=(n, 2))
    elif pattern == "clustered":
        centers = rng.uniform(1.0, s-1.0, size=(5, 2)); pts = []
        while len(pts) < n:
            c = centers[rng.integers(5)]; p = c + rng.normal(0, 1.0, 2)
            if 0 <= p[0] <= s and 0 <= p[1] <= s: pts.append(p)
        pts = np.array(pts)
    elif pattern == "center":
        pts = []
        while len(pts) < n:
            rr = rng.exponential(3.0); ang = rng.uniform(0, 2*np.pi); p = np.array([s/2, s/2]) + rr*np.array([np.cos(ang), np.sin(ang)])
            if 0 <= p[0] <= s and 0 <= p[1] <= s: pts.append(p)
        pts = np.array(pts)
    depot = np.array([0.0, s/2])
    return depot, pts

def local_ca(P, pts, A, nv):
    """Local BHH travel: k1 * sum_cells sqrt(n_c * a) with 1 km^2 cells, plus line haul 2 r nv."""
    s = int(np.sqrt(A)); Hc, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=s, range=[[0, s], [0, s]])
    travel = P.k1*np.sum(np.sqrt(Hc))   # a = 1 km^2
    return travel

def run(ns=(25, 50, 100, 200, 400, 800, 1600, 3200), seeds_uniform=30, seeds_other=10, A=100.0, out="instances"):
    P = Params(A=A); os.makedirs(out, exist_ok=True); rows = []
    for pattern in ["uniform", "clustered", "center"]:
        seeds = range(seeds_uniform if pattern == "uniform" else seeds_other)
        for n in ns:
            for sd in seeds:
                depot, pts = gen(n, A, 1000*n+sd+ (0 if pattern=="uniform" else (10**5 if pattern=="clustered" else 2*10**5)), pattern)
                if pattern != "uniform" or sd >= 3:
                    pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1]}).to_csv(f"{out}/{pattern}_n{n}_s{sd}.csv", index=False)
                t = time.time(); km, nv, routes, D = solve_cw(depot, pts, P)
                delta = n/A
                cost_sim = (P.c_day*nv + P.c_km*km)/n + P.c_pack + P.c_s
                d_stop = P.k1/np.sqrt(delta); Q_eff = min(P.Q_cap, (P.H_day - 2*P.r_lh/P.v_kmh)/(P.t_s + d_stop/P.v_kmh))
                cost_ca = float(per_stop_cost(P, delta)); nv_ca = np.ceil(n/Q_eff)
                cost_ca_int = P.c_pack + P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)*nv_ca/n
                # local CA (integer vehicles from simulated route count for a like-for-like travel comparison)
                trav_local = local_ca(P, pts, A, nv); trav_unif = n*d_stop; trav_sim = km - 2*P.r_lh*nv
                rows.append(dict(pattern=pattern, n=n, seed=sd, delta=delta, km=km, routes=nv, cost_sim=cost_sim, cost_ca=cost_ca, cost_ca_int=cost_ca_int,
                                 err_pct=100*(cost_ca-cost_sim)/cost_sim, err_int_pct=100*(cost_ca_int-cost_sim)/cost_sim,
                                 trav_sim=trav_sim, trav_unif=trav_unif, trav_local=trav_local,
                                 trav_err_unif_pct=100*(trav_unif-trav_sim)/trav_sim, trav_err_local_pct=100*(trav_local-trav_sim)/trav_sim,
                                 k1_hat=trav_sim/(n/np.sqrt(delta)), secs=time.time()-t))
                print(pattern, n, sd, round(rows[-1]["err_int_pct"], 2), round(rows[-1]["trav_err_local_pct"], 2), flush=True)
            pd.DataFrame(rows).to_csv("results_ca_validation2.csv", index=False)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    run()
