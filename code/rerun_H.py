"""Solve the Plan-H-only designs of experiments A, C, and E with optimize_menu_full seeded with the heuristic (single-fee designs)."""
import numpy as np, pandas as pd
from model_v1 import Params, optimize_menu_full
GRID = dict(n_h=160, n_d=96); A = 100.0
for f in ["results_final_A.csv", "results_final_E.csv", "results_final_C.csv"]:
    d = pd.read_csv(f)
    for idx, row in d[d.offer == "H"].iterrows():
        kw = dict(rho=float(row.rho), **GRID)
        if row.exp == "E6_alt_p6": kw.update(p_home=6.0, h_med=125.0)
        if row.exp == "E4_capacity":
            base = pd.read_csv("results_final_A.csv"); s_day = float(base[(base.exp=="E1_density")&(base.rho==row.rho)&(base.offer=="H+G")].S_H.iloc[0])/300
            kw.update(cap_per_day=row.value*s_day, c_out=4.0)
        if row.exp == "E5_carbon": kw.update(carbon_price=row.value/1000.0)
        b = optimize_menu_full(Params(**kw), offer=("H",))
        if b["profit"] > row.profit + 1e-6:
            print(f, row.exp, row.rho, getattr(row, "value", None), "H profit", round(row.profit, 1), "->", round(b["profit"], 1), "F_H", round(row.F_H, 2), "->", round(b["F_H"], 2), flush=True)
            d.loc[idx, ["profit", "revenue", "F_H", "sh_none", "sh_H", "sh_G", "S_H", "S_P", "S", "emis", "km_home", "MC_H", "AC_H", "delta", "n_mean", "cs"]] = \
                [b["profit"], b["revenue"], b["F_H"], b["shares"][0], b["shares"][1], b["shares"][2], b["S_H"], b["S_P"], b["S"], b["emis"], b["km_home"], b["MC_H"], b["AC_H"], b["delta"], b["n_mean"], b["cs"]]
            d.loc[idx, "profit_heuristic"] = b.get("profit_heuristic", np.nan)
        else: print(f, row.exp, row.rho, "unchanged", flush=True)
    d.to_csv(f, index=False)
print("done")
