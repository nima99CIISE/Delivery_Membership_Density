"""Build the validation tables of Sec. 5.1 (uniform and non-uniform patterns) and the routing-benchmark table of the supplement
from results_ca_validation_hgs.csv (HGS and CW on the same instances, k1 = current Params().k1) and results_ca_validation2.csv
(CW only, all sizes; the CA columns are recomputed with the current k1 from the stored km and routes)."""
import numpy as np, pandas as pd
from model_v1 import Params, per_stop_cost
P = Params(); A = 100.0

def recompute(d):
    """Recompute the CA columns of a validation frame with the current k1 (cost_sim, km, routes, trav_sim are solver facts)."""
    out = d.copy()
    delta = out.n/A; d_stop = P.k1/np.sqrt(delta)
    Q_eff = np.minimum(P.Q_cap, (P.H_day - 2*P.r_lh/P.v_kmh)/(P.t_s + d_stop/P.v_kmh))
    out["cost_ca"] = [float(per_stop_cost(P, x)) for x in delta]
    nv_ca = np.ceil(out.n/Q_eff)
    out["cost_ca_int"] = P.c_pack + P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)*nv_ca/out.n
    out["err_pct"] = 100*(out.cost_ca-out.cost_sim)/out.cost_sim; out["err_int_pct"] = 100*(out.cost_ca_int-out.cost_sim)/out.cost_sim
    out["trav_unif"] = out.n*d_stop; out["trav_err_unif_pct"] = 100*(out.trav_unif-out.trav_sim)/out.trav_sim
    if "trav_local" in out.columns:   # the Clarke-Wright file stores trav_local for k1 = 0.7; recompute with the calibrated k1
        out["trav_err_local_pct"] = 100*(out.trav_local*P.k1/0.7-out.trav_sim)/out.trav_sim
    out["k1_hat"] = out.trav_sim/(out.n/np.sqrt(delta))
    return out

def fmt(x, s=1):
    if abs(x) < 0.5*10**(-s): return f"{0:.{s}f}"
    return ("+" if x > 0 else "") + f"{x:.{s}f}"

if __name__ == "__main__":
    v = pd.read_csv("results_ca_validation_hgs.csv"); v = recompute(v)
    old = recompute(pd.read_csv("results_ca_validation2.csv")); old["solver"] = "CW"
    hg = v[v.solver == "HGS"]; cw = v[v.solver == "CW"]
    # --- Table 3: uniform, HGS routes ---
    lines = []
    U = hg[hg.pattern == "uniform"]; Uc = cw[cw.pattern == "uniform"]
    for n, g in U.groupby("n"):
        gc = Uc[Uc.n == n]
        lines.append(f"{n} & {n/A:.2f} & {len(g)} & {g.routes.mean():.1f} & {g.cost_sim.mean():.2f} & {g.cost_ca.mean():.2f} & {fmt(g.err_pct.mean())} & "
                     f"{g.cost_ca_int.mean():.2f} & {fmt(g.err_int_pct.mean())} & [{fmt(g.err_int_pct.quantile(.05))}, {fmt(g.err_int_pct.quantile(.95))}] & "
                     f"{g.k1_hat.mean():.3f} & {gc.k1_hat.mean():.3f} & {fmt(100*(gc.cost_sim.mean()/g.cost_sim.mean()-1))}\\\\")
    open("../tables/tab_validation_body.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
    # --- Table 4: non-uniform; HGS for n <= 400, CW (recomputed) for larger n ---
    lines = []
    for pat, name in [("clustered", "clustered"), ("center", "center-concentrated")]:
        cells = []; trav_u = {}; trav_l = {}; k1s = []
        for n in [100, 200, 400, 800, 1600, 3200]:
            src = hg[(hg.pattern == pat) & (hg.n == n)]
            if len(src) == 0: src = old[(old.pattern == pat) & (old.n == n)]; tag = "$^{\\dagger}$"
            else: tag = ""
            cells.append(fmt(src.err_int_pct.mean()) + tag)
            trav_u[n] = src.trav_err_unif_pct.mean(); trav_l[n] = src.trav_err_local_pct.mean(); k1s.append(src.k1_hat.mean())
        lines.append(f"{name} & " + " & ".join(cells) + f" & {fmt(trav_u[400], 0)} & {fmt(trav_u[1600], 0)} & {fmt(trav_l[400])} & {fmt(trav_l[1600])} & {np.mean(k1s[:5]):.2f}\\\\")
    open("../tables/tab_validation2_body.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
    # --- Supplement: CW vs HGS benchmark on the same instances (from the validation file, all patterns) ---
    lines = []
    for pat in ["uniform", "clustered", "center"]:
        for n, g in hg[hg.pattern == pat].groupby("n"):
            gc = cw[(cw.pattern == pat) & (cw.n == n)]
            km_gap = 100*(gc.km.mean()/g.km.mean()-1); cost_gap = 100*(gc.cost_sim.mean()/g.cost_sim.mean()-1)
            lines.append(f"{pat} & {n} & {len(g)} & {gc.routes.mean():.1f} & {g.routes.mean():.1f} & {gc.km.mean():.0f} & {g.km.mean():.0f} & {fmt(km_gap)} & {fmt(cost_gap)} & "
                         f"{gc.k1_hat.mean():.3f} & {g.k1_hat.mean():.3f} & {g.secs.mean():.0f}\\\\")
    open("../tables/tab_benchmark_body.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
    # --- Hold-out batch (independent uniform instances, k1 fixed at the calibrated value) ---
    import os
    if os.path.exists("results_ca_holdout_hgs.csv"):
        hb = recompute(pd.read_csv("results_ca_holdout_hgs.csv")); hbh = hb[hb.solver == "HGS"]; hbc = hb[hb.solver == "CW"]
        lines = []
        for n, g in hbh.groupby("n"):
            gc = hbc[hbc.n == n]
            lines.append(f"{n} & {n/A:.2f} & {len(g)} & {g.routes.mean():.1f} & {g.cost_sim.mean():.2f} & {g.cost_ca_int.mean():.2f} & {fmt(g.err_int_pct.mean())} & "
                         f"[{fmt(g.err_int_pct.quantile(.05))}, {fmt(g.err_int_pct.quantile(.95))}] & {g.k1_hat.mean():.3f} & {gc.k1_hat.mean():.3f} & {fmt(100*(gc.cost_sim.mean()/g.cost_sim.mean()-1))}\\\\")
        open("../tables/tab_holdout_body.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")
        print("HOLD-OUT: n inst", len(hbh), "mean err_int", round(hbh.err_int_pct.mean(), 2), "MAE", round(hbh.err_int_pct.abs().mean(), 2),
              "max |err|", round(hbh.err_int_pct.abs().max(), 2), "share within 2%", round((hbh.err_int_pct.abs() <= 2).mean(), 3), "by n:", hbh.groupby("n").err_int_pct.mean().round(2).to_dict())
        print("HOLD-OUT k1_hat by n:", hbh.groupby("n").k1_hat.mean().round(3).to_dict())
    if os.path.exists("results_hgs_seeds.csv"):
        sd = pd.read_csv("results_hgs_seeds.csv"); g = sd.groupby(["n", "inst"]).cost
        spread = 100*(g.max()-g.min())/g.min(); print("HGS seed variability: cost spread % by (n, inst):", spread.round(2).to_dict(), "max", round(spread.max(), 2))
        kms = sd.groupby(["n", "inst"]).km; print("km spread %:", (100*(kms.max()-kms.min())/kms.min()).round(2).to_dict(), "routes differ:", (sd.groupby(["n", "inst"]).routes.nunique() > 1).sum())
        lines = []
        for (n, inst), g in sd.groupby(["n", "inst"]):
            g = g.sort_values("hgs_seed"); c = g.cost.values; k = g.km.values; rt = g.routes.values
            lines.append(f"{n} & {inst} & " + " & ".join(f"{x:.0f} ({int(rr)})" for x, rr in zip(k, rt)) + f" & {100*(c.max()-c.min())/c.min():.2f} & {100*(k.max()-k.min())/k.min():.2f}\\\\")
        open("../tables/tab_seeds_body.tex", "w").write("\n".join(lines) + "\n\\bottomrule\n")

    # --- calibration statistics ---
    cal = U[(U.n >= 100) & (U.n <= 800)]
    print("CALIBRATION 100-800: inst-weighted mean k1_hat", round(cal.k1_hat.mean(), 3), "stop-weighted", round((cal.k1_hat*cal.n).sum()/cal.n.sum(), 3))
    # --- digest ---
    print("uniform HGS k1_hat mean/sd:", round(U.k1_hat.mean(), 3), round(U.k1_hat.std(), 3), "n instances", len(U))
    print("uniform CW k1_hat mean/sd:", round(Uc.k1_hat.mean(), 3), round(Uc.k1_hat.std(), 3))
    print("uniform CW (240 instances) k1_hat:", round(old[old.pattern == "uniform"].k1_hat.mean(), 3), round(old[old.pattern == "uniform"].k1_hat.std(), 3))
    print("HGS uniform: mean |err_int| by n:", U.groupby("n").err_int_pct.mean().round(2).to_dict())
    print("share of HGS uniform instances with |err_int|<=2:", round((U.err_int_pct.abs() <= 2).mean(), 3), " <=1:", round((U.err_int_pct.abs() <= 1).mean(), 3))
    print("HGS non-uniform err_int by pattern,n:", hg[hg.pattern != "uniform"].groupby(["pattern", "n"]).err_int_pct.mean().round(2).to_dict())
    print("HGS non-uniform trav_err_unif:", hg[hg.pattern != "uniform"].groupby(["pattern", "n"]).trav_err_unif_pct.mean().round(1).to_dict())
    print("HGS non-uniform trav_err_local:", hg[hg.pattern != "uniform"].groupby(["pattern", "n"]).trav_err_local_pct.mean().round(1).to_dict())
    print("CW non-uniform err_int (k1 .62):", old[old.pattern != "uniform"].groupby(["pattern", "n"]).err_int_pct.mean().round(2).to_dict())
    print("km gap CW vs HGS by pattern,n:", (100*(cw.groupby(["pattern", "n"]).km.mean()/hg.groupby(["pattern", "n"]).km.mean()-1)).round(1).to_dict())
