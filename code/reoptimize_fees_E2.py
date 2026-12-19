"""Fee re-optimization for the one-at-a-time sensitivity results (results_final_B.csv), whose designs are found by the
structured heuristic. For every setting and design with a plan, the fee subproblem is re-solved with the grid-assisted
procedure (optimize_fees_grid) at the heuristic's quota and its two neighbors, with the credit at zero and at the
heuristic's value, seeded with the heuristic's fees and, for the menu, with the stand-alone quota plan's solution
(F_H large). The better solution is kept, so that menu >= quota plan and each design is at least as good as the
heuristic's. Writes the rows back to results_final_B.csv (method = 'refined+fee_reopt') and a log of the changes to
results_E2_fee_reopt_log.csv. This step is described in Section S4 of the online supplement."""
import numpy as np, pandas as pd, time
from model_v1 import Params, evaluate, optimize_fees_grid
GRID = dict(n_h=160, n_d=96)
B = pd.read_csv("results_final_B.csv"); log = []
def params(row):
    return Params(rho=float(row.rho), **{row.param: float(row.value)}, **GRID)
t0 = time.time()
import sys
ONLY = set(sys.argv[1:])   # optional filter "param:value:rho"
for (param, value, rho), grp in B.groupby(["param", "value", "rho"]):
    if ONLY and f"{param}:{value:g}:{rho:g}" not in ONLY: continue
    P = params(grp.iloc[0]); best = {}
    for offer_name, offer in [("H", ("H",)), ("G", ("G",)), ("H+G", ("H", "G"))]:
        row = grp[grp.offer == offer_name].iloc[0]
        cands = [(row.profit, row.F_H, row.F_G, row.K, row.r)]
        Kh = int(round(row.K)) if np.isfinite(row.K) else int(P.n_max())
        r_vals = sorted({0.0, float(row.r) if np.isfinite(row.r) else 0.0})
        K_vals = [Kh] if offer_name == "H" else sorted({max(1, Kh-2), max(1, Kh-1), Kh, min(int(P.n_max()), Kh+1), min(int(P.n_max()), Kh+2)})
        if offer_name == "H+G" and "G" in best: K_vals = sorted(set(K_vals) | {int(best["G"][3])})   # also the stand-alone quota plan's quota
        for K in K_vals:
            for r in r_vals:
                seeds = [(row.F_H if np.isfinite(row.F_H) else 1e9, row.F_G if np.isfinite(row.F_G) else 1e9)]
                if offer_name == "H+G" and "G" in best:      # stand-alone quota plan's solution with the unlimited plan priced out
                    seeds.append((1e9, best["G"][2]))
                prof, FH, FG = optimize_fees_grid(P, K, r, offer, polish_starts=seeds)
                cands.append((prof, FH, FG, K, r))
        cands.sort(key=lambda c: -c[0]); best[offer_name] = cands[0]
        prof, FH, FG, K, r = cands[0]
        if prof > row.profit + 1e-6:
            b = evaluate(P, FH, FG, K, r, offer=offer)
            idx = row.name
            B.loc[idx, ["profit", "revenue", "F_H", "F_G", "K", "r", "sh_none", "sh_H", "sh_G", "S_H", "S_P", "S", "emis", "km_home", "MC_H", "AC_H", "delta", "n_mean", "cs"]] = \
                [b["profit"], b["revenue"], FH if FH < 1e8 else np.nan, FG if FG < 1e8 else np.nan, K, r, b["shares"][0], b["shares"][1], b["shares"][2], b["S_H"], b["S_P"], b["S"], b["emis"], b["km_home"], b["MC_H"], b["AC_H"], b["delta"], b["n_mean"], b["cs"]]
            B.loc[idx, "method"] = "refined+fee_reopt"
            log.append(dict(param=param, value=value, rho=rho, offer=offer_name, profit_before=row.profit, profit_after=prof, K_before=row.K, K_after=K, r_before=row.r, r_after=r, gain_per_cust=(prof-row.profit)/(rho*100)))
            print(log[-1], flush=True)
    B.to_csv("results_final_B.csv", index=False); pd.DataFrame(log).to_csv("results_E2_fee_reopt_log.csv", index=False)
print("done", time.time()-t0, "changes:", len(log))
