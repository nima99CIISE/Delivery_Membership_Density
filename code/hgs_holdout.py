"""Out-of-sample check of the continuous approximation. k1 = 0.62 was calibrated on the instances of hgs_validation.py
(results_ca_validation_hgs.csv). This script (i) routes an independent batch of uniform instances (new seeds) with HGS and
Clarke-Wright and reports the CA error with the calibrated k1 held fixed -> results_ca_holdout_hgs.csv, and (ii) re-solves
a few calibration instances with two additional HGS seeds to report run-to-run variability -> results_hgs_seeds.csv.
Instances of the hold-out batch are written to instances/uniformB_n{n}_s{sd}.csv. Resumable."""
import numpy as np, pandas as pd, time, os
from model_v1 import Params
from cw_sim import solve_cw
from cw_sim2 import gen
from hgs_benchmark import solve_hgs
from hgs_validation import row

if __name__ == "__main__":
    P = Params(); A = 100.0
    out = "results_ca_holdout_hgs.csv"
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(int(x["n"]), int(x["seed"])) for x in rows if x["solver"] == "CW"}
    plan = [(50, 5, 20), (100, 5, 30), (200, 5, 60), (400, 5, 120), (800, 5, 240), (1600, 2, 600)]
    for n, nseeds, secs in plan:
        for sd in range(nseeds):
            if (n, sd) in done: continue
            seed = 7000000 + 1000*n + sd                      # independent of the calibration batch (1000*n + sd)
            depot, pts = gen(n, A, seed, "uniform")
            pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1]}).to_csv(f"instances/uniformB_n{n}_s{sd}.csv", index=False)
            t = time.time(); km_h, nv_h, _, feas = solve_hgs(depot, pts, P, secs, seed=sd); th = time.time()-t
            rows.append(row("uniformB", n, sd, depot, pts, P, km_h, nv_h, "HGS", th))
            t = time.time(); km_c, nv_c, _, _ = solve_cw(depot, pts, P); tc = time.time()-t
            rows.append(row("uniformB", n, sd, depot, pts, P, km_c, nv_c, "CW", tc))
            print("holdout", n, sd, "HGS err_int %.2f k1 %.3f | CW err_int %.2f k1 %.3f" % (rows[-2]["err_int_pct"], rows[-2]["k1_hat"], rows[-1]["err_int_pct"], rows[-1]["k1_hat"]), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    # (ii) seed variability on calibration instances
    out2 = "results_hgs_seeds.csv"
    rows2 = pd.read_csv(out2).to_dict("records") if os.path.exists(out2) else []
    done2 = {(int(x["n"]), int(x["inst"]), int(x["hgs_seed"])) for x in rows2}
    cal = pd.read_csv("results_ca_validation_hgs.csv"); cal = cal[(cal.solver == "HGS") & (cal.pattern == "uniform")]
    for n, secs in [(200, 60), (400, 120), (800, 240)]:
        for inst in range(2):
            depot, pts = gen(n, A, 1000*n + inst, "uniform")
            for hs in [0, 1, 2]:
                if (n, inst, hs) in done2: continue
                if hs == inst:                                   # this run exists in the calibration file (seed = instance index)
                    c = cal[(cal.n == n) & (cal.seed == inst)].iloc[0]
                    rows2.append(dict(n=n, inst=inst, hgs_seed=hs, km=c.km, routes=c.routes, cost=P.c_day*c.routes + P.c_km*c.km, secs=c.secs)); continue
                t = time.time(); km_h, nv_h, cost, feas = solve_hgs(depot, pts, P, secs, seed=hs); th = time.time()-t
                rows2.append(dict(n=n, inst=inst, hgs_seed=hs, km=km_h, routes=nv_h, cost=P.c_day*nv_h + P.c_km*km_h, secs=th))
                print("seeds", n, inst, hs, round(km_h, 1), nv_h, flush=True)
                pd.DataFrame(rows2).to_csv(out2, index=False)
    print("done")
