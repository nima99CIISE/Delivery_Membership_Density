"""Verification of the numerical search for the supplement, at k1 = 0.62.
(i) type-grid refinement: all four designs at rho = 7 and 20 on 80 x 48 and 240 x 144 grids with the full (K, r)-grid procedure
    (the 160 x 96 results are those of results_final_A.csv);
(ii) fine credit grid at rho = 20: r in {0, 0.1, ..., 1.0}, K in 22..40, full procedure, surface saved.
The comparison heuristic vs full procedure is recorded inside results_final_A.csv (columns profit_heuristic, K_heuristic).
Resumable; writes results_verify_final.csv."""
import numpy as np, pandas as pd, time, os
from model_v1 import Params, optimize_menu_full, evaluate
OUT = "results_verify_final.csv"
OFFERS = [(), ("H",), ("G",), ("H", "G")]
rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
done = {(x["check"], float(x["rho"]), str(x["variant"]), str(x["offer"])) for x in rows}
def add(check, rho, variant, offer, b, secs):
    rows.append(dict(check=check, rho=rho, variant=variant, offer=offer, profit=b["profit"], F_H=b.get("F_H", np.nan), F_G=b.get("F_G", np.nan), K=b.get("K", np.nan), r=b.get("r", np.nan),
                     sh_H=b["shares"][1], sh_G=b["shares"][2], emis=b["emis"], secs=secs))
    print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(OUT, index=False)
if __name__ == "__main__":
    for rho in [7, 20]:
        for nh, nd in [(80, 48), (240, 144)]:
            v = f"{nh}x{nd}"; P = Params(rho=rho, n_h=nh, n_d=nd)
            for offer in OFFERS:
                name = "+".join(offer) if offer else "none"
                if ("grid", float(rho), v, name) in done: continue
                t = time.time()
                if offer == (): b = evaluate(P, 1e9, 1e9, P.n_max(), 0.0, offer=()); b.update(F_H=np.nan, F_G=np.nan, K=np.nan, r=np.nan)
                else: b = optimize_menu_full(P, offer=offer)
                add("grid", rho, v, name, b, time.time()-t)
    if ("finer", 20.0, "r0.1", "H+G") not in done:
        t = time.time(); b = optimize_menu_full(Params(rho=20, n_h=160, n_d=96), offer=("H", "G"), K_values=list(range(22, 41)), r_values=[round(0.1*i, 1) for i in range(11)], return_surface=True)
        surf = pd.DataFrame(b.pop("surface"), columns=["K", "r", "profit", "F_H", "F_G"]); surf.to_csv("results_verify_surface_rho20.csv", index=False)
        add("finer", 20, "r0.1", "H+G", b, time.time()-t)
    print("done")
