"""Experiments with the wider design family (fast fee solver of tariff_family.py; 160 x 96 type grid; credit r = 0).

  python run_tariff.py R1 [rho ...]   design families by density: none, H, G, H+G (re-solved), two-part tariff T (alone and
                                        with H), three-part tariff with optimized overage G3 (alone and with H)
  python run_tariff.py R2             splitting-cap sweep: n_bar in {30, 36, 40, 50} at rho in {7, 20, 50} (n_bar = 60 is part R1)
  python run_tariff.py R3             posted price chosen without any plan (context for the two-part tariff)
Each part writes results_tariff_<part>.csv and is resumable.
"""
import sys, os, time
import numpy as np, pandas as pd
from model_v1 import Params
from tariff_family import FeeProblem, solve_design, BIG

GRID = dict(n_h=160, n_d=96)
KEEP = ["design", "K", "q", "r", "F_H", "F_G", "profit", "revenue", "S_D", "S_P", "emis", "cust_cost", "MC", "sh_none", "sh_H", "sh_G", "n_mean", "n_H", "n_G", "n_0"]

def none_outcome(P):
    fp = FeeProblem(P, int(P.n_max()), 0.0, P.p_home); o = fp.outcome(BIG, BIG)
    o.update(design="none", K=np.nan, q=np.nan, r=np.nan, F_H=np.nan, F_G=np.nan); return o

def refine_G3(P, design, o):
    """Refine a three-part-tariff solution around the best coarse grid point (K +- 3, q +- 0.5 in steps of 0.25)."""
    nmax = int(P.n_max()); K0, q0 = int(o["K"]), float(o["q"])
    Ks = sorted({k for k in range(K0-3, K0+4) if 0 <= k <= nmax}); qs = sorted({round(q, 2) for q in np.arange(q0-0.5, q0+0.51, 0.25) if 0 <= q <= P.p_home})
    o2 = solve_design(P, design, K_values=Ks, q_values=qs)
    return o2 if o2["profit"] > o["profit"] else o

def run(P, designs, tag, extra, rows, out):
    for d in designs:
        t = time.time()
        if d == "none": o = none_outcome(P)
        else:
            o = solve_design(P, d)
            if d.endswith("G3"): o = refine_G3(P, d, o)
        rec = {k: o.get(k, np.nan) for k in KEEP}; rec.update(extra); rec.update(tag=tag, secs=time.time()-t)
        rows.append(rec); pd.DataFrame(rows).to_csv(out, index=False)
        print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items()}, flush=True)

if __name__ == "__main__":
    part = sys.argv[1]; out = f"results_tariff_{part}.csv"
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    if part == "R1":
        rhos = [float(x) for x in sys.argv[2:]] or [20, 7, 50, 2, 3, 5, 10, 15, 30, 100]
        out = f"results_tariff_R1_{'_'.join(str(int(r)) for r in rhos)}.csv" if len(sys.argv) > 2 else out
        rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
        done = {(r["rho"], r["design"]) for r in rows}
        for rho in rhos:
            P = Params(rho=float(rho), **GRID)
            full = ["none", "H", "G", "H+G", "T", "H+T", "G3"] + (["H+G3"] if rho in (10.0, 20.0, 50.0) else [])   # the menu with a three-part tariff is run at three densities
            todo = [d for d in full if (float(rho), d) not in done]
            run(P, todo, "R1", dict(rho=float(rho), nbar=P.n_max(), p=P.p_home), rows, out)
    elif part == "R2":
        done = {(r["rho"], round(r["nbar"]), r["design"]) for r in rows}
        for rho in [20, 7, 50]:
            for nbar in [30, 36, 40, 50]:   # n_bar = 60 is the base case (part R1)
                P = Params(rho=float(rho), m=60.0/nbar, **GRID)
                todo = [d for d in ["none", "H", "G", "H+G", "T"] if (float(rho), nbar, d) not in done]
                run(P, todo, "R2", dict(rho=float(rho), nbar=float(nbar), p=P.p_home), rows, out)
    elif part == "R3":
        done = {(r["rho"], round(r["p"], 2)) for r in rows}
        for rho in [7, 20, 50]:
            for p in np.arange(3.0, 9.01, 0.25):
                if (float(rho), round(float(p), 2)) in done: continue
                P = Params(rho=float(rho), p_home=float(p), **GRID)
                run(P, ["none"], "R3", dict(rho=float(rho), nbar=P.n_max(), p=float(p)), rows, out)
    elif part == "R4":
        # robustness of the two-part-tariff comparison: one parameter at a time at rho = 20
        cases = [("p_home", 5.25), ("p_home", 5.0), ("p_home", 6.0), ("p_home", 9.0), ("pick_hassle", 1.0), ("pick_hassle", 4.0), ("lam_L", 2.0),
                 ("h_sig", 0.5), ("h_sig", 1.1), ("theta", 120.0)]
        done = {(r["param"], float(r["value"]), r["design"]) for r in rows}
        for param, value in cases:
            P = Params(rho=20.0, **{param: value}, **GRID)
            todo = [d for d in ["none", "H", "G", "H+G", "T"] + (["H+T"] if param == "p_home" and value < 5.5 else []) if (param, float(value), d) not in done]
            run(P, todo, "R4", dict(rho=20.0, nbar=P.n_max(), p=P.p_home, param=param, value=float(value)), rows, out)
    print("done")
