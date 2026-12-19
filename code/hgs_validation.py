"""CA validation against hybrid genetic search (PyVRP) routes: uniform (n <= 3200) and two non-uniform patterns (n <= 400).
Each instance is also solved with Clarke-Wright + 2-opt for comparison. Writes results_ca_validation_hgs.csv."""
import numpy as np, pandas as pd, time, os, sys
from model_v1 import Params, per_stop_cost
from cw_sim import solve_cw
from cw_sim2 import gen, local_ca
from hgs_benchmark import solve_hgs

def row(pattern, n, sd, depot, pts, P, km, nv, solver, secs):
    A = P.A; delta = n/A
    cost_sim = (P.c_day*nv + P.c_km*km)/n + P.c_pack + P.c_s
    d_stop = P.k1/np.sqrt(delta); Q_eff = min(P.Q_cap, (P.H_day - 2*P.r_lh/P.v_kmh)/(P.t_s + d_stop/P.v_kmh))
    cost_ca = float(per_stop_cost(P, delta)); nv_ca = np.ceil(n/Q_eff)
    cost_ca_int = P.c_pack + P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)*nv_ca/n
    trav_sim = km - 2*P.r_lh*nv; trav_unif = n*d_stop; trav_local = local_ca(P, pts, A, nv)
    return dict(pattern=pattern, n=n, seed=sd, solver=solver, delta=delta, km=km, routes=nv, cost_sim=cost_sim, cost_ca=cost_ca, cost_ca_int=cost_ca_int,
                err_pct=100*(cost_ca-cost_sim)/cost_sim, err_int_pct=100*(cost_ca_int-cost_sim)/cost_sim, trav_sim=trav_sim,
                trav_err_unif_pct=100*(trav_unif-trav_sim)/trav_sim, trav_err_local_pct=100*(trav_local-trav_sim)/trav_sim,
                k1_hat=trav_sim/(n/np.sqrt(delta)), secs=secs)

if __name__ == "__main__":
    P = Params(); A = 100.0
    rows = pd.read_csv("results_ca_validation_hgs.csv").to_dict("records") if os.path.exists("results_ca_validation_hgs.csv") else []
    done = {(x["pattern"], int(x["n"]), int(x["seed"])) for x in rows if x["solver"] == "CW"}
    plan = [("uniform", 25, 10, 20), ("uniform", 50, 10, 20), ("uniform", 100, 10, 30), ("uniform", 200, 10, 60), ("uniform", 400, 10, 120), ("uniform", 800, 5, 240),
            ("uniform", 1600, 3, 600), ("uniform", 3200, 2, 1200),
            ("clustered", 100, 5, 30), ("clustered", 200, 5, 60), ("clustered", 400, 5, 120), ("center", 100, 5, 30), ("center", 200, 5, 60), ("center", 400, 5, 120),
            ("clustered", 800, 5, 240), ("center", 800, 5, 240), ("clustered", 1600, 2, 600), ("center", 1600, 2, 600)]
    for pattern, n, nseeds, secs in plan:
        for sd in range(nseeds):
            if (pattern, n, sd) in done: continue
            seed = 1000*n + sd + (0 if pattern == "uniform" else (10**5 if pattern == "clustered" else 2*10**5))
            depot, pts = gen(n, A, seed, pattern)
            t = time.time(); km_h, nv_h, _, feas = solve_hgs(depot, pts, P, secs, seed=sd); th = time.time()-t
            rows.append(row(pattern, n, sd, depot, pts, P, km_h, nv_h, "HGS", th))
            t = time.time(); km_c, nv_c, _, _ = solve_cw(depot, pts, P); tc = time.time()-t
            rows.append(row(pattern, n, sd, depot, pts, P, km_c, nv_c, "CW", tc))
            print(pattern, n, sd, "HGS err_int %.2f k1 %.3f | CW err_int %.2f k1 %.3f" % (rows[-2]["err_int_pct"], rows[-2]["k1_hat"], rows[-1]["err_int_pct"], rows[-1]["k1_hat"]), flush=True)
            pd.DataFrame(rows).to_csv("results_ca_validation_hgs.csv", index=False)
