"""Benchmark Clarke-Wright + 2-opt against a state-of-the-art hybrid genetic search (PyVRP) on the released
uniform instances, for n <= 800. Objective in both cases: c_day * routes + c_km * km, with the same duration limit,
speed, service time and capacity as the design model. Units in PyVRP: meters, seconds, and 0.001 dollars."""
import numpy as np, pandas as pd, time, sys
from pyvrp import Model
from pyvrp.stop import MaxRuntime
from model_v1 import Params
from cw_sim import gen_instance, solve_cw

def solve_hgs(depot, pts, P: Params, seconds, seed=0):
    X = np.vstack([depot, pts]); n = len(pts)
    D = np.sqrt(((X[:, None, :]-X[None, :, :])**2).sum(-1))*1000.0     # meters
    m = Model()
    loc0 = m.add_location(x=depot[0]*1000, y=depot[1]*1000); dep = m.add_depot(loc0)
    m.add_vehicle_type(num_available=n, capacity=int(P.Q_cap), shift_duration=int(P.H_day*3600),
                       fixed_cost=int(P.c_day*1000), unit_distance_cost=1, start_depot=dep, end_depot=dep)   # 1 unit per meter = 1 $/km in 0.001 $
    locs = [loc0]
    for p in pts:
        l = m.add_location(x=p[0]*1000, y=p[1]*1000); m.add_client(l, delivery=1, service_duration=int(P.t_s*3600)); locs.append(l)
    v = P.v_kmh/3.6   # m/s
    for i in range(n+1):
        for j in range(n+1):
            if i != j:
                m.add_edge(locs[i], locs[j], distance=int(round(D[i, j])), duration=int(round(D[i, j]/v)))
    res = m.solve(stop=MaxRuntime(seconds), seed=seed, display=False)
    sol = res.best
    km = sol.distance()/1000.0; nv = sol.num_routes()
    return km, nv, res.cost()/1000.0, sol.is_feasible()

if __name__ == "__main__":
    P = Params(); rows = []
    plan = [(25, 20), (50, 20), (100, 30), (200, 60), (400, 120), (800, 240)]
    for n, secs in plan:
        for sd in range(5):
            depot, pts = gen_instance(n, 100.0, 1000*n+sd)
            t = time.time(); km_cw, nv_cw, _, _ = solve_cw(depot, pts, P); t_cw = time.time()-t
            t = time.time(); km_h, nv_h, cost_h, feas = solve_hgs(depot, pts, P, secs, seed=sd); t_h = time.time()-t
            cost_cw = P.c_day*nv_cw + P.c_km*km_cw; cost_hgs = P.c_day*nv_h + P.c_km*km_h
            rows.append(dict(n=n, seed=sd, km_cw=km_cw, routes_cw=nv_cw, cost_cw=cost_cw, km_hgs=km_h, routes_hgs=nv_h, cost_hgs=cost_hgs, feasible=feas,
                             gap_cost_pct=100*(cost_cw-cost_hgs)/cost_hgs, gap_km_pct=100*(km_cw-km_h)/km_h, secs_hgs=t_h, secs_cw=t_cw))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv("results_hgs_benchmark.csv", index=False)
