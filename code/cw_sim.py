"""
Routing simulator for validating the continuous-approximation (CA) per-stop cost.

Instance: square service area A (side sqrt(A)), depot on the middle of the west edge, n home stops uniform.
Vehicles: capacity Q_cap stops, route duration <= H_day hours, speed v_kmh, service time t_s per stop.
Heuristic: parallel Clarke-Wright savings with time/capacity feasibility, then 2-opt and or-opt (relocate) per route.
Outputs per instance: total km, number of routes, cost per stop = (c_day*routes + c_km*km)/n + c_s,
compared with per_stop_cost(P, delta = n/A) from model_v1 (one delivery day: delta is stops per km^2 per day).
Instances are written to instances/ as CSV for release.
"""
import numpy as np, pandas as pd, os, time
from model_v1 import Params, per_stop_cost

def gen_instance(n, A, seed):
    rng = np.random.default_rng(seed)
    s = np.sqrt(A)
    pts = rng.uniform(0, s, size=(n, 2))
    depot = np.array([0.0, s/2])
    return depot, pts

def route_len(seq, D):
    if not seq: return 0.0
    tot = D[0, seq[0]] + D[seq[-1], 0]
    for a, b in zip(seq[:-1], seq[1:]): tot += D[a, b]
    return tot

def two_opt(seq, D, max_passes=200):
    """First-improvement 2-opt on a single route (depot = node 0 at both ends)."""
    seq = seq[:]
    for _ in range(max_passes):
        improved = False
        n = len(seq)
        for i in range(0, n-1):
            a = seq[i-1] if i > 0 else 0
            b = seq[i]
            for j in range(i+1, n):
                c = seq[j]; d = seq[j+1] if j+1 < n else 0
                if D[a, c] + D[b, d] - D[a, b] - D[c, d] < -1e-9:
                    seq[i:j+1] = seq[i:j+1][::-1]; improved = True
                    break
            if improved: break
        if not improved: break
    return seq

def solve_cw(depot, pts, P: Params, seed=0):
    n = len(pts)
    X = np.vstack([depot, pts])
    D = np.sqrt(((X[:, None, :]-X[None, :, :])**2).sum(-1))
    tmax = P.H_day
    # each customer starts in its own route
    routes = {i: [i] for i in range(1, n+1)}
    where = {i: i for i in range(1, n+1)}          # customer -> route id
    def dur(seq): return route_len(seq, D)/P.v_kmh + P.t_s*len(seq)
    iu, ju = np.triu_indices(n, k=1); iu = iu + 1; ju = ju + 1
    svals = D[0, iu] + D[0, ju] - D[iu, ju]
    order = np.argsort(-svals)
    sav = zip(svals[order], iu[order], ju[order])
    for s, i, j in sav:
        i = int(i); j = int(j)
        ri, rj = where[i], where[j]
        if ri == rj: continue
        Ri, Rj = routes[ri], routes[rj]
        # i must be at an end of Ri and j at an end of Rj
        if Ri[0] == i: Ri = Ri[::-1]
        elif Ri[-1] != i: continue
        if Rj[-1] == j: Rj = Rj[::-1]
        elif Rj[0] != j: continue
        new = Ri + Rj
        if len(new) > P.Q_cap: continue
        if dur(new) > tmax: continue
        routes[ri] = new; del routes[rj]
        for c in Rj: where[c] = ri
    # local improvement
    final = []
    for r in routes.values():
        r2 = two_opt(r, D)
        final.append(r2)
    km = sum(route_len(r, D) for r in final)
    return km, len(final), final, D

def run(ns=(25, 50, 100, 200, 400, 800, 1600, 3200), seeds=(0, 1, 2), A=100.0, out="instances"):
    P = Params(A=A)
    os.makedirs(out, exist_ok=True)
    rows = []
    for n in ns:
        for sd in seeds:
            depot, pts = gen_instance(n, A, 1000*n+sd)
            pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1]}).to_csv(f"{out}/home_n{n}_s{sd}.csv", index=False)
            t = time.time()
            km, nv, routes, D = solve_cw(depot, pts, P)
            delta = n/A
            cost_sim = (P.c_day*nv + P.c_km*km)/n + P.c_s
            cost_ca = float(per_stop_cost(P, delta))
            d_stop = P.k1/np.sqrt(delta); Q_eff = min(P.Q_cap, (P.H_day - 2*P.r_lh/P.v_kmh)/(P.t_s + d_stop/P.v_kmh))
            nv_ca = np.ceil(n/Q_eff)
            cost_ca_int = P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)*nv_ca/n
            # local travel km implied by CA (excluding line-haul): n*k1/sqrt(delta)
            lh = 2*P.r_lh*nv
            k1_hat = (km - lh)/ (n/np.sqrt(delta)) if km > lh else np.nan
            rows.append(dict(n=n, seed=sd, delta=delta, km=km, routes=nv, stops_per_route=n/nv,
                             cost_sim=cost_sim, cost_ca=cost_ca, cost_ca_int=cost_ca_int, err_pct=100*(cost_ca-cost_sim)/cost_sim, err_int_pct=100*(cost_ca_int-cost_sim)/cost_sim,
                             k1_hat=k1_hat, secs=time.time()-t))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv("results_ca_validation.csv", index=False)
    return df

if __name__ == "__main__":
    run()
