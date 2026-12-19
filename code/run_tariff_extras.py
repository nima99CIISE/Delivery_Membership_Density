"""Further experiments at the base calibration (credit r = 0; 160 x 96 type grid).

  python run_tariff_extras.py pickup     quota plan whose overage is pickup only (no paid home stop beyond the quota), alone and with Plan H
  python run_tariff_extras.py twogroup   population with two separated impatience groups: does an allowance add value over a two-part tariff?
"""
import sys, numpy as np, pandas as pd
import model_v1
from model_v1 import Params
from tariff_family import FeeProblem, solve_design, BIG
from run_tariff import none_outcome, refine_G3, KEEP, GRID

def rec(o, **extra):
    r = {k: o.get(k, np.nan) for k in KEEP}; r.update(extra); return r

if __name__ == "__main__":
    part = sys.argv[1]; rows = []
    if part == "pickup":
        for rho in [20.0, 7.0, 50.0]:
            P = Params(rho=rho, **GRID); nmax = int(P.n_max()); base = none_outcome(P)
            rows.append(rec(base, rho=rho, design="none"))
            for d, lab in [("G3", "G pickup-only overage"), ("H+G3", "H + G pickup-only overage")]:
                o = solve_design(P, d, K_values=range(1, nmax+1), q_values=[BIG]); rows.append(rec(o, rho=rho, design=lab))
                print(lab, rho, o["K"], round((o["profit"]-base["profit"])/P.N(), 2), flush=True)
            pd.DataFrame(rows).to_csv("results_tariff_pickup_only.csv", index=False)
    elif part == "twogroup":
        # two equally large groups, lognormal within each group; the distance grid is the base one
        import os
        rows = pd.read_csv("results_tariff_twogroup.csv").to_dict("records") if os.path.exists("results_tariff_twogroup.csv") else []
        done = {(r["m1"], r["m2"], r["sg"], r["design"]) for r in rows}
        for (m1, m2, sg) in [(60.0, 450.0, 0.25)]:
            for rho in [20.0]:
                Pb = Params(rho=rho, **GRID); H0, D0, w0 = model_v1.type_grid(Pb)
                from scipy.stats import norm
                nh = Pb.n_h // 2; qs = (np.arange(nh)+0.5)/nh
                h = np.concatenate([m1*np.exp(sg*norm.ppf(qs)), m2*np.exp(sg*norm.ppf(qs))])
                d = D0.reshape(Pb.n_h, Pb.n_d)[0]
                Hm, Dm = np.meshgrid(h, d, indexing="ij"); marker = -(m1*1000 + m2 + sg)
                P = Params(rho=rho, h_med=marker, **GRID)
                model_v1._TG_CACHE[(P.h_med, P.h_sig, P.lam_L, P.n_h, P.n_d)] = (Hm.ravel(), Dm.ravel(), np.full(Hm.size, 1.0/Hm.size))
                base = none_outcome(P)
                if (m1, m2, sg, "none") not in done: rows.append(rec(base, rho=rho, design="none", m1=m1, m2=m2, sg=sg))
                for dsg in ["H", "G", "H+G", "T", "H+T", "G3", "H+G3"]:
                    if (m1, m2, sg, dsg) in done: continue
                    o = solve_design(P, dsg)
                    if dsg.endswith("G3"): o = refine_G3(P, dsg, o)
                    rows.append(rec(o, rho=rho, design=dsg, m1=m1, m2=m2, sg=sg))
                    print(m1, m2, sg, dsg, o["K"], o["q"], round((o["profit"]-base["profit"])/P.N(), 2), flush=True)
                    pd.DataFrame(rows).to_csv("results_tariff_twogroup.csv", index=False)
    print("done")
