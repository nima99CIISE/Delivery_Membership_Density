"""Screening analysis of the menu (Section S7 of the supplement; base case, credit r = 0).
(a) menu and stand-alone quota plan: profit as a function of K with fees re-optimized;
(b) composition of the members of the stand-alone quota plan and the three effects of one more free stop;
(c) who sits on the boundary between Plan G and Plan H in the menu."""
import sys, numpy as np, pandas as pd
from model_v1 import Params
from tariff_family import FeeProblem, BIG
rho = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
P = Params(rho=rho, n_h=160, n_d=96); N = P.N(); p = P.p_home
rows = []
for K in range(27, 39):
    fp = FeeProblem(P, K, 0.0, p)
    pr, FH, FG = fp.best_fees(offer=("H", "G")); pr, FH, FG = fp.polish_exact(FH, FG); o = fp.outcome(FH, FG)
    pg, _, FGs = fp.best_fees(offer=("G",)); pg, _, FGs = fp.polish_exact(BIG, FGs, offer=("G",)); og = fp.outcome(BIG, FGs)
    rows.append(dict(rho=rho, K=K, menu_profit=pr, menu_FH=FH, menu_FG=FG, menu_shH=o["sh_H"], menu_shG=o["sh_G"], menu_MC=o["MC"],
                     alone_profit=pg, alone_FG=FGs, alone_shG=og["sh_G"], alone_MC=og["MC"]))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(f"results_tariff_screening_{int(rho)}.csv", index=False)

def composition(K, FH, FG, label):
    fp = FeeProblem(P, K, 0.0, p); o = fp.outcome(FH, FG); is0, isH, isG = o["masks"]; w = fp.w
    nG, nhG, npG, payG = fp.outs["G"]; walk = P.pick_hassle + P.omega*fp.D; h = fp.H
    at = isG & (nG <= K + 1e-9); over_home = isG & (nG > K + 1e-9) & (walk > p); over_pick = isG & (nG > K + 1e-9) & (walk <= p)
    mG = float(isG @ w)
    # marginal joiners: types in G whose surplus over their best alternative is smallest (lowest 2 percent of members by surplus)
    alt = np.maximum(fp.U0, fp.UH - FH); surplus = fp.UG - FG - alt
    idx = np.where(isG)[0]; order = idx[np.argsort(surplus[idx])]; marg = order[:max(1, int(0.02*len(idx)))]
    val = h*P.theta/(2*K**2)          # value of the K-th free stop to a member with exactly K shipments
    rec = dict(label=label, rho=rho, K=K, F_H=FH, F_G=FG, share_G=mG, share_H=float(isH @ w), MC=o["MC"],
               frac_at_quota=float(at @ w)/mG, frac_over_home=float(over_home @ w)/mG, frac_over_pick=float(over_pick @ w)/mG,
               h_marginal=float(np.median(h[marg])), d_marginal=float(np.median(fp.D[marg])), h_median_member=float(np.median(h[idx])),
               val_marginal=float(np.median(val[marg])), val_median=float(np.median(val[idx])),
               k_marginal=float(np.sqrt(np.median(h[marg])*P.theta/(2*o["MC"]))), k_median=float(np.sqrt(np.median(h[idx])*P.theta/(2*o["MC"]))),
               mean_val_at_quota=float((val*at) @ w)/max(float(at @ w), 1e-12))
    if isH.any():
        # H members closest to switching to G (lowest 5 percent by surplus of H over G)
        gap = (fp.UH - FH) - (fp.UG - FG); ih = np.where(isH)[0]; oh = ih[np.argsort(gap[ih])][:max(1, int(0.05*len(ih)))]
        ig = np.where(isG)[0]; og_ = ig[np.argsort(-gap[ig])][:max(1, int(0.05*len(ig)))]
        rec.update(h_H_boundary=float(np.median(h[oh])), d_H_boundary=float(np.median(fp.D[oh])), d_H_all=float((fp.D*isH) @ w)/float(isH @ w),
                   frac_H_far=float(((walk > p)*isH) @ w)/float(isH @ w), frac_Hb_far=float(np.mean(walk[oh] > p)),
                   nG_of_H_boundary=float(np.median(nG[oh])), h_min_H=float(h[ih].min()))
    return rec
i = df.menu_profit.idxmax(); j = df.alone_profit.idxmax()
recs = [composition(int(df.K[j]), BIG, float(df.alone_FG[j]), "stand-alone G"), composition(int(df.K[i]), float(df.menu_FH[i]), float(df.menu_FG[i]), "menu")]
# menu forced to the stand-alone quota
r = df[df.K == df.K[j]].iloc[0]; recs.append(composition(int(r.K), float(r.menu_FH), float(r.menu_FG), "menu at stand-alone K"))
out = pd.DataFrame(recs); out.to_csv(f"results_tariff_composition_{int(rho)}.csv", index=False); print(out.T.to_string())
