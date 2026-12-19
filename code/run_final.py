"""Final experiments at the 160 x 96 type grid.
Exhaustive (K, r) search for E1 (base densities), E4 (capacity), E5 (carbon), E6 (alternative calibration), E3 (integer vehicles);
structured heuristic (optimize_menu_refined) for the one-at-a-time sensitivities E2 and the c_pack / p_L cases."""
import numpy as np, pandas as pd, time, sys
from model_v1 import Params, optimize_menu_exhaustive, optimize_menu_refined, optimize_menu_integer, optimize_menu_full, evaluate
GRID = dict(n_h=160, n_d=96)
OFFERS = [(), ("H",), ("G",), ("H", "G")]
import os
DONE = set()
def load_done(out):
    if os.path.exists(out):
        d = pd.read_csv(out)
        for _, x in d.iterrows(): DONE.add((x["exp"], float(x["rho"]), str(x.get("param", np.nan)), round(float(x["value"]), 6) if "value" in d.columns and pd.notna(x.get("value", np.nan)) else np.nan))
        return d.to_dict("records")
    return []
def rec(P, tag, method, **extra):
    rows = []
    key = (tag, float(P.rho), str(extra.get("param", np.nan)), round(float(extra.get("value", np.nan)), 6) if pd.notna(extra.get("value", np.nan)) else np.nan)
    if key in DONE: print("skip", key, flush=True); return rows
    for offer in OFFERS:
        if offer == ():
            b = evaluate(P, 1e9, 1e9, P.n_max(), 0.0, offer=()); b.update(F_H=np.nan, F_G=np.nan, K=np.nan, r=np.nan)
        elif method == "exhaustive": b = optimize_menu_exhaustive(P, offer=offer)
        elif method == "integer": b = optimize_menu_integer(P, offer=offer)
        elif method == "full": b = optimize_menu_full(P, offer=offer)
        else: b = optimize_menu_refined(P, offer=offer)
        rows.append(dict(exp=tag, method=method, offer="+".join(offer) if offer else "none", rho=P.rho, profit=b["profit"], revenue=b["revenue"], F_H=b["F_H"], F_G=b["F_G"], K=b["K"], r=b["r"],
                         sh_none=b["shares"][0], sh_H=b["shares"][1], sh_G=b["shares"][2], S_H=b["S_H"], S_P=b["S_P"], S=b["S"], emis=b["emis"], km_home=b["km_home"],
                         MC_H=b["MC_H"], AC_H=b["AC_H"], delta=b["delta"], n_mean=b["n_mean"], cs=b["cs"],
                         profit_heuristic=b.get("profit_heuristic", np.nan), K_heuristic=b.get("K_heuristic", np.nan), **extra))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    return rows
if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "A"
    t0 = time.time()
    out = f"results_final_{part}.csv"; rows = load_done(out)
    if part == "A":      # E1 base densities, full (K, r)-grid procedure
        for rho in [2, 3, 5, 7, 10, 15, 20, 30, 50, 100]:
            rows += rec(Params(rho=rho, **GRID), "E1_density", "full"); pd.DataFrame(rows).to_csv(out, index=False)
    elif part == "E":    # E6 alternative calibration
        for rho in [5, 10, 20, 50, 100]:
            rows += rec(Params(rho=rho, p_home=6.0, h_med=125.0, **GRID), "E6_alt_p6", "full"); pd.DataFrame(rows).to_csv(out, index=False)
    elif part == "B":
        sens = dict(p_home=[5.0, 9.0], h_med=[100.0, 250.0], h_sig=[0.5, 1.1], lam_L=[0.25, 1.0, 2.0], pick_hassle=[1.0, 4.0],
                    c_day=[150.0, 350.0], theta=[30.0, 120.0], omega=[3.0, 10.0], t_s=[2/60, 4/60], c_L=[0.5, 2.0], c_pack=[0.6, 1.8], p_pick=[1.0, 2.0],
                    c_km=[0.6, 1.4], k1=[0.57, 0.68], m=[1.5, 2.0])
        for rho in [20, 7]:
            for k, vals in sens.items():
                for v in vals:
                    rows += rec(Params(rho=rho, **{k: v}, **GRID), f"E2_{k}", "refined", param=k, value=v); pd.DataFrame(rows).to_csv(out, index=False)
    elif part == "D":
        for rho in [2, 3, 5, 7, 10, 15, 20, 30, 50, 100]:
            rows += rec(Params(rho=rho, integer_vehicles=True, **GRID), "E3_integer", "integer"); pd.DataFrame(rows).to_csv(out, index=False)
    elif part == "C":
        base = pd.read_csv("results_final_A.csv")
        for rho in [20, 50]:
            s_day = float(base[(base.exp=="E1_density")&(base.rho==rho)&(base.offer=="H+G")].S_H.iloc[0])/300
            for frac in [0.5, 0.7, 0.85]:
                rows += rec(Params(rho=rho, cap_per_day=frac*s_day, c_out=4.0, **GRID), "E4_capacity", "full", param="cap_frac", value=frac); pd.DataFrame(rows).to_csv(out, index=False)
        for rho in [20, 50]:
            for tau in [100, 500]:
                rows += rec(Params(rho=rho, carbon_price=tau/1000.0, **GRID), "E5_carbon", "full", param="carbon_price_per_t", value=tau); pd.DataFrame(rows).to_csv(out, index=False)
    print("done", part, time.time()-t0)
