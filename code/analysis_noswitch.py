"""Counterfactual menu (Table 5 of the paper; Table S21 of the supplement): the reason for a menu quota below the stand-alone quota.
Counterfactual: the buyers of Plan H at the optimized menu are held in Plan H at the menu fee (they cannot switch to Plan G);
the quota plan is then re-optimized (K, F_G) for the remaining customers. The difference between this quota and the menu
quota is the effect of the incentive constraint of the Plan H buyers; the difference to the stand-alone quota is the effect of
the composition of the quota plan's members.

  python analysis_noswitch.py [rho [K_menu F_H F_G]]
Without K_menu, F_H and F_G, the menu is the best row of results_tariff_screening_<rho>.csv (analysis_screening.py)."""
import sys, numpy as np, pandas as pd
from model_v1 import Params, per_stop_cost
from tariff_family import FeeProblem, BIG
rho = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
if len(sys.argv) > 4: K_menu = int(sys.argv[2]); FH = float(sys.argv[3]); FG = float(sys.argv[4])
else:
    sc = pd.read_csv(f"results_tariff_screening_{int(rho)}.csv"); best = sc.loc[sc.menu_profit.idxmax()]
    K_menu = int(best.K); FH = float(best.menu_FH); FG = float(best.menu_FG)
P = Params(rho=rho, n_h=160, n_d=96); N = P.N(); p = P.p_home
fp0 = FeeProblem(P, K_menu, 0.0, p); o0 = fp0.outcome(FH, FG); H0 = o0["masks"][1].copy(); w = fp0.w
print("menu: profit", round(o0["profit"], 1), "share H", round(float(H0 @ w), 3), "min h in H", round(float(fp0.H[H0].min()), 1))
rows = []
for K in range(24, 44):
    fp = FeeProblem(P, K, 0.0, p); n0, nh0, np0, pay0 = fp.outs["0"]; nH, nhH, npH, payH = fp.outs["H"]; nG, nhG, npG, payG = fp.outs["G"]
    cand = np.unique(np.concatenate([(fp.UG - fp.U0)[~H0], (fp.UG - fp.U0)[~H0] - 1e-6])); cand = cand[(cand > 0) & (cand < 600)]
    best = None
    for i0 in range(0, len(cand), 256):
        F = cand[i0:i0+256][:, None]
        isG = (~H0)[None, :] & (fp.UG[None, :] - F >= fp.U0[None, :] - 1e-12); isH = np.broadcast_to(H0, isG.shape); is0 = ~(isG | isH)
        S_D = N*((is0*nh0 + isH*nhH + isG*nhG) @ w); S_P = N*((is0*np0 + isH*npH + isG*npG) @ w)
        rev = N*((is0*pay0 + isH*(payH + FH) + isG*(payG + F)) @ w)
        pr = rev - S_D*per_stop_cost(P, S_D/(P.A*P.T)) - (P.c_pack + P.c_L)*S_P
        j = int(np.argmax(pr))
        if best is None or pr[j] > best[0]: best = (float(pr[j]), float(F[j, 0]), float((isG[j] @ w)))
    rows.append(dict(rho=rho, K=K, profit=best[0], F_G=best[1], share_G=best[2])); print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(f"results_tariff_noswitch_{int(rho)}.csv", index=False)
print("best K with the Plan H buyers held fixed:", int(df.K[df.profit.idxmax()]), " profit", round(df.profit.max(), 1))
