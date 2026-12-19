"""Tables for the supplement section on verification of the numerical search:
tab_verify_heur.tex  (full procedure vs structured heuristic, from results_final_A.csv),
tab_verify_grid.tex  (type-grid resolution, four designs, from results_verify_final.csv + results_final_A.csv),
and a digest of the fine credit grid (results_verify_surface_rho20.csv)."""
import pandas as pd, numpy as np
A = 100.0
a = pd.read_csv("results_final_A.csv"); e = a[(a.exp == "E1_density") & (a.offer == "H+G")].set_index("rho")
L = []
for rho in e.index:
    x = e.loc[rho]; d = (x.profit - x.profit_heuristic)/(rho*A)
    L.append(f"{int(rho)} & {x.profit/1000:.2f} & {x.K:.0f} & {x.F_H:.0f} & {x.F_G:.0f} & {x.profit_heuristic/1000:.2f} & {x.K_heuristic:.0f} & {d:+.2f}\\\\")
open("../tables/tab_verify_heur.tex", "w").write("\n".join(L) + "\n\\bottomrule\n")
d = (e.profit - e.profit_heuristic)/(e.index*A)
print("full minus heuristic, $/customer:", d.round(3).to_dict(), "max", round(d.max(), 3), "min", round(d.min(), 3))
print("K full", e.K.to_dict()); print("K heuristic", e.K_heuristic.to_dict()); print("max |K diff|", (e.K - e.K_heuristic).abs().max())
v = pd.read_csv("results_verify_final.csv") if __import__("os").path.exists("results_verify_final.csv") else pd.DataFrame()
L = []
for rho in [7, 20]:
    for grid in ["80x48", "160x96", "240x144"]:
        vals = {}
        for off in ["none", "H", "G", "H+G"]:
            if grid == "160x96": src = a[(a.exp == "E1_density") & (a.rho == rho) & (a.offer == off)]
            else: src = v[(v.check == "grid") & (v.rho == rho) & (v.variant == grid) & (v.offer == off)] if len(v) else v
            vals[off] = src.iloc[0] if len(src) else None
        if any(x is None for x in vals.values()): continue
        m = vals["H+G"]; g = grid.replace("x", r" \times ")
        L.append(f"{rho} & ${g}$ & {vals['none'].profit/(rho*A):.2f} & {vals['H'].profit/(rho*A):.2f} & {vals['G'].profit/(rho*A):.2f} & {m.profit/(rho*A):.2f} & {m.K:.0f} & {m.r:.1f} & {m.F_H:.0f} & {m.F_G:.0f} & {m.sh_H:.2f} / {m.sh_G:.2f}\\\\")
open("../tables/tab_verify_grid.tex", "w").write("\n".join(L) + "\n\\bottomrule\n")
print("\n".join(L))
import os
if os.path.exists("results_verify_surface_rho20.csv"):
    s = pd.read_csv("results_verify_surface_rho20.csv"); best = s.profit.max(); b = s.loc[s.profit.idxmax()]
    main = e.loc[20]
    print("FINE GRID best:", b.round(2).to_dict(), " main-text solution profit", round(main.profit, 1), "K", main.K, " rel diff %", round(100*(best/main.profit-1), 3))
    for th in [0.995, 0.99]:
        w = s[s.profit >= best*th]; print(f"within {100*(1-th):.1f}%: K {w.K.min()}-{w.K.max()}, r values {sorted(w.r.unique())}")
    print("best profit by r (k$):", (s.groupby('r').profit.max()/1000).round(2).to_dict())
    print("monotone in r:", bool(np.all(np.diff(s.groupby('r').profit.max().values) < 0)))
