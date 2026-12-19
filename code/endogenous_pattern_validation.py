"""Validation of the cost approximation on the endogenous spatial pattern of home stops.
Under the base-case menu, customers close to a locker pick up and customers far from a locker receive home stops, so
home stops are not uniform inside a locker cell even when customers are. For rho in {7, 20, 50}: draw N = rho*A
customers uniformly in the 10 x 10 km square with lockers on a 7 x 7 grid (density 0.49 per km^2), draw impatience
from the base lognormal, apply the base-case menu of results_experiments_final.csv to obtain each customer's annual
home stops, sample five delivery days (each customer generates a home stop with probability n_home/T), route each
day with hybrid genetic search (PyVRP), and compare the simulated cost per stop with the formula at the day's
average density. Writes results_endogenous_pattern.csv."""
import numpy as np, pandas as pd, time, os
from model_v1 import Params, customer_choice, per_stop_cost
from hgs_benchmark import solve_hgs

P0 = Params(); A = 100.0; s = 10.0; T = P0.T
res = pd.read_csv("results_experiments_final.csv"); base = res[(res.exp == "E1_density") & (res.offer == "H+G")]
out = "results_endogenous_pattern.csv"; rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["rho"], r["day"]) for r in rows}
# locker grid: 7 x 7 centers of cells of side 10/7 km
g = (np.arange(7) + 0.5)*s/7; LX, LY = np.meshgrid(g, g); lockers = np.column_stack([LX.ravel(), LY.ravel()])
plan_secs = {7: 60, 20: 120, 50: 240}
for rho in [7, 20, 50]:
    row = base[base.rho == rho].iloc[0]; P = Params(rho=float(rho))
    rng = np.random.default_rng(777 + rho); N = int(rho*A)
    X = rng.uniform(0, s, size=(N, 2))
    D = np.min(np.abs(X[:, None, 0] - lockers[None, :, 0]) + np.abs(X[:, None, 1] - lockers[None, :, 1]), axis=1)   # Manhattan distance
    H = np.exp(rng.normal(np.log(P.h_med), P.h_sig, size=N))
    plan, n, n_home, n_pick, pay, U = customer_choice(P, row.F_H, row.F_G, row.K, row.r, P.p_home, H, D)
    for day in range(5):
        if (rho, day) in done: continue
        stop = rng.uniform(size=N) < n_home/T
        pts = X[stop]; ndaily = len(pts); depot = np.array([0.0, s/2])
        t = time.time(); km, nv, cost, feas = solve_hgs(depot, pts, P, plan_secs[rho], seed=day); secs = time.time()-t
        delta = ndaily/A
        cost_sim = (P.c_day*nv + P.c_km*km)/ndaily + P.c_pack + P.c_s
        cost_ca = float(per_stop_cost(P, delta))
        d_stop = P.k1/np.sqrt(delta); Q_eff = min(P.Q_cap, (P.H_day - 2*P.r_lh/P.v_kmh)/(P.t_s + d_stop/P.v_kmh))
        cost_ca_int = P.c_pack + P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)*np.ceil(ndaily/Q_eff)/ndaily
        trav = km - 2*P.r_lh*nv; k1_hat = trav*np.sqrt(delta)/ndaily
        # distance of the day's stops to the nearest locker, against all customers
        d_stops = D[stop].mean(); d_all = D.mean()
        rows.append(dict(rho=rho, day=day, customers=N, stops=ndaily, delta=delta, routes=nv, km=km, cost_sim=cost_sim, cost_ca=cost_ca, cost_ca_int=cost_ca_int,
                         err_pct=100*(cost_ca-cost_sim)/cost_sim, err_int_pct=100*(cost_ca_int-cost_sim)/cost_sim, k1_hat=k1_hat,
                         mean_d_stops=d_stops, mean_d_customers=d_all, share_none=float(np.mean(plan == 0)), share_H=float(np.mean(plan == 1)), share_G=float(np.mean(plan == 2)), secs=secs, feasible=feas))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
print("done")
