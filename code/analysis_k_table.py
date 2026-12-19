"""Table 4 of the paper: the optimized stand-alone quota next to the shipment count at which the
marginal value of a shipment equals the realized marginal stop cost, k_hat(h) = sqrt(h theta / (2 MC)), evaluated at the
marginal joiner (members with the smallest surplus over pay-per-delivery) and at the median member. Also the composition of
the members (quota binding, overage paid at home, overage by pickup) and the mean frequency lift of the members."""
import glob, numpy as np, pandas as pd
from model_v1 import Params
from tariff_family import FeeProblem, BIG
# base-case designs of the full (K, r)-grid procedure (run_final.py A)
d = pd.read_csv("results_final_A.csv"); d = d[d.exp == "E1_density"].rename(columns={"offer": "design"}); d["rho"] = d["rho"].astype(float)
rows = []
for rho in sorted(d.rho.unique()):
    P = Params(rho=float(rho), n_h=160, n_d=96); p = P.p_home
    g = d[(d.rho == rho) & (d.design == "G")]; m = d[(d.rho == rho) & (d.design == "H+G")]; hh = d[(d.rho == rho) & (d.design == "H")]
    if len(g) == 0: continue
    K = int(g.K.iloc[0]); FG = float(g.F_G.iloc[0]); fp = FeeProblem(P, K, 0.0, p); o = fp.outcome(BIG, FG); isG = o["masks"][2]; w = fp.w; h = fp.H
    nG = fp.outs["G"][0]; n0 = fp.outs["0"][0]; walk = P.pick_hassle + P.omega*fp.D
    surplus = fp.UG - FG - fp.U0; idx = np.where(isG)[0]; marg = idx[np.argsort(surplus[idx])][:max(1, int(0.02*len(idx)))]
    hm, hmed = float(np.median(h[marg])), float(np.median(h[idx])); MC = o["MC"]; mG = float(isG @ w)
    r = dict(rho=rho, K_alone=K, F_G=FG, share_G=mG, MC=MC, h_marginal=hm, h_median=hmed, k_marginal=np.sqrt(hm*P.theta/(2*MC)), k_median=np.sqrt(hmed*P.theta/(2*MC)),
             at_quota=float((isG & (nG <= K+1e-9)) @ w)/mG, over_home=float((isG & (nG > K+1e-9) & (walk > p)) @ w)/mG, over_pick=float((isG & (nG > K+1e-9) & (walk <= p)) @ w)/mG,
             val_marginal=hm*P.theta/(2*K**2), lift_G=float((nG*isG) @ w)/float((n0*isG) @ w) - 1,
             K_menu=(int(m.K.iloc[0]) if len(m) else np.nan))
    if len(hh):
        fpH = FeeProblem(P, int(P.n_max()), 0.0, p); oH = fpH.outcome(float(hh.F_H.iloc[0]), BIG); isH = oH["masks"][1]
        r.update(share_H=float(isH @ w), lift_H=P.n_max()*float(isH @ w)/float((n0*isH) @ w) - 1, h_min_H=float(h[isH].min()))
    rows.append(r)
out = pd.DataFrame(rows); out.to_csv("results_tariff_k_table.csv", index=False); pd.set_option("display.width", 250); print(out.round(3).to_string())
