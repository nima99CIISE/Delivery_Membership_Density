"""Experiment F: robustness of the base case to (a) a per-shipment friction q borne by the customer on every shipment,
which gives unlimited-plan members an interior shipment count, and (b) integer shipment counts.
Same procedure as the one-at-a-time sensitivities: structured heuristic followed by the grid-assisted fee
re-optimization at the selected quota and its neighbors. Writes results_final_F.csv (resumable)."""
import numpy as np, pandas as pd, time, os
from model_v1 import Params, optimize_menu_refined, optimize_fees_grid, evaluate
GRID = dict(n_h=160, n_d=96)
OFFERS = [("none", ()), ("H", ("H",)), ("G", ("G",)), ("H+G", ("H", "G"))]
CASES = [("q_ship", 0.25), ("q_ship", 0.5), ("q_ship", 1.0), ("q_ship", 2.0), ("q_ship", 4.0), ("integer_n", 1.0)]
out = "results_final_F.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["param"], float(r["value"]), float(r["rho"])) for r in rows}
t0 = time.time()
for rho in [20, 7]:
    for param, value in CASES:
        if (param, value, float(rho)) in done: continue
        kw = {param: (bool(value) if param == "integer_n" else value)}
        P = Params(rho=float(rho), **kw, **GRID); best = {}
        for name, offer in OFFERS:
            if offer == ():
                b = evaluate(P, 1e9, 1e9, P.n_max(), 0.0, offer=()); b.update(F_H=np.nan, F_G=np.nan, K=np.nan, r=np.nan); method = "none"
            else:
                h = optimize_menu_refined(P, offer=offer)
                cands = [(h["profit"], h["F_H"], h["F_G"], h["K"], h["r"])]
                Kh = int(round(h["K"])); r_vals = sorted({0.0, float(h["r"])})
                K_vals = [Kh] if name == "H" else sorted({max(1, Kh-2), max(1, Kh-1), Kh, min(int(P.n_max()), Kh+1), min(int(P.n_max()), Kh+2)})
                if name == "H+G" and "G" in best: K_vals = sorted(set(K_vals) | {int(best["G"][3])})
                for K in K_vals:
                    for r in r_vals:
                        seeds = [(h["F_H"], h["F_G"])]
                        if name == "H+G" and "G" in best: seeds.append((1e9, best["G"][2]))
                        prof, FH, FG = optimize_fees_grid(P, K, r, offer, polish_starts=seeds)
                        cands.append((prof, FH, FG, K, r))
                cands.sort(key=lambda c: -c[0]); best[name] = cands[0]
                prof, FH, FG, K, r = cands[0]
                b = evaluate(P, FH, FG, K, r, offer=offer); b.update(F_H=FH if FH < 1e8 else np.nan, F_G=FG if FG < 1e8 else np.nan, K=K, r=r); method = "refined+fee_reopt"
            rows.append(dict(exp=f"E7_{param}", method=method, offer=name, rho=rho, profit=b["profit"], revenue=b["revenue"], F_H=b["F_H"], F_G=b["F_G"], K=b["K"], r=b["r"],
                             sh_none=b["shares"][0], sh_H=b["shares"][1], sh_G=b["shares"][2], S_H=b["S_H"], S_P=b["S_P"], S=b["S"], emis=b["emis"], km_home=b["km_home"],
                             MC_H=b["MC_H"], AC_H=b["AC_H"], delta=b["delta"], n_mean=b["n_mean"], cs=b["cs"], param=param, value=value))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, round(time.time()-t0), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
print("done", time.time()-t0)
