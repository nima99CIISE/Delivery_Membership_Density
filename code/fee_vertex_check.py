"""Exact line searches in the fees at the reported base-case menus.

For fixed (K, r) and the finite type grid, each type's three option costs are affine in (F_H, F_G), so the plane of fees
is partitioned by finitely many indifference lines and profit is affine inside every cell. A maximum over F_G at fixed
F_H is therefore attained at a breakpoint (an indifference value of some type) or at its left limit, and the same holds
for F_H at fixed F_G. This script evaluates profit exactly at every breakpoint (and just to its left) for
  (a) F_G, on a grid of F_H values with step 2 dollars over a 60-dollar window around the reported fee, and
  (b) F_H, on a grid of F_G values with step 2 dollars,
at the reported quota with r = 0, followed by alternating exact line searches until no improvement, and reports the best value found against the reported profit.
It is a check on the fee subproblem of the reported designs (a one-dimensional certificate inside a 2-dollar grid in
the other fee), not a certificate of global optimality. Writes results_fee_vertex_check.csv."""
import numpy as np, pandas as pd, time, sys
from model_v1 import Params, type_grid, customer_choice, per_stop_cost

GRID = dict(n_h=160, n_d=96)

def per_type_constants(P, K, r):
    H, D, w = type_grid(P)
    # utilities at zero fees: U0, UH, UG (U_j = -m_j); per-plan home stops, pickups, payments excluding fees
    _, _, _, _, _, U = customer_choice(P, 0.0, 0.0, K, r, P.p_home, H, D)
    outs = {}
    for name, FH, FG in [("0", 1e9, 1e9), ("H", -1e9, 1e9), ("G", 1e9, -1e9)]:
        plan, n, nh, npk, pay, _ = customer_choice(P, FH, FG, K, r, P.p_home, H, D)
        fee = {"0": 0.0, "H": FH, "G": FG}[name]
        outs[name] = (nh.copy(), npk.copy(), pay.copy() - (fee if name != "0" else 0.0))
    return w, U[0], U[1], U[2], outs

def profit_batch(P, w, U0, UH, UG, outs, FH_vec, FG_vec):
    """Profit for arrays of fee pairs (same length), vectorized over types in chunks. Ties: plan over none, H over G."""
    N = P.N(); res = np.empty(len(FH_vec))
    nh0, np0, pay0 = outs["0"]; nhH, npH, payH = outs["H"]; nhG, npG, payG = outs["G"]
    for i0 in range(0, len(FH_vec), 256):
        FH = FH_vec[i0:i0+256, None]; FG = FG_vec[i0:i0+256, None]
        uH = UH[None, :] - FH; uG = UG[None, :] - FG; u0 = U0[None, :]
        m = np.maximum(np.maximum(u0, uH), uG)
        isH = uH >= m - 1e-12; isG = (~isH) & (uG >= m - 1e-12); is0 = ~(isH | isG)
        S_D = N*np.sum(w*(is0*nh0 + isH*nhH + isG*nhG), axis=1)
        S_P = N*np.sum(w*(is0*np0 + isH*npH + isG*npG), axis=1)
        rev = N*np.sum(w*(is0*pay0 + isH*(payH + FH) + isG*(payG + FG)), axis=1)
        Sd = np.maximum(S_D, 1e-9); hc = Sd*per_stop_cost(P, Sd/(P.A*P.T))
        res[i0:i0+len(S_D)] = rev - hc - (P.c_pack + P.c_L)*S_P
    return res

def line_search_FG(P, consts, FH, lo=0.0, hi=1000.0):
    w, U0, UH, UG, outs = consts
    bp = np.concatenate([UG - U0, FH - UH + UG])          # F_G values at which some type is indifferent between G and none, or G and H
    bp = bp[(bp > lo) & (bp < hi)]
    cand = np.unique(np.concatenate([bp, bp - 1e-6, [lo, hi]]))
    prof = profit_batch(P, w, U0, UH, UG, outs, np.full(len(cand), FH), cand)
    j = int(np.argmax(prof)); return prof[j], cand[j]

def line_search_FH(P, consts, FG, lo=0.0, hi=1500.0):
    w, U0, UH, UG, outs = consts
    bp = np.concatenate([UH - U0, FG - UG + UH])
    bp = bp[(bp > lo) & (bp < hi)]
    cand = np.unique(np.concatenate([bp, bp - 1e-6, [lo, hi]]))
    prof = profit_batch(P, w, U0, UH, UG, outs, cand, np.full(len(cand), FG))
    j = int(np.argmax(prof)); return prof[j], cand[j]

if __name__ == "__main__":
    rhos = [float(x) for x in sys.argv[1:]] or [20.0, 7.0, 50.0]
    res = pd.read_csv("results_experiments_final.csv"); base = res[(res.exp == "E1_density") & (res.offer == "H+G")]
    rows = []; t0 = time.time()
    for rho in rhos:
        row = base[base.rho == rho].iloc[0]; P = Params(rho=rho, **GRID)
        for K in [int(row.K)]:
            consts = per_type_constants(P, K, 0.0)
            # sanity: exact profit at the reported fees equals the stored profit (for the reported K)
            p_rep = profit_batch(P, *consts, np.array([row.F_H]), np.array([row.F_G]))[0]
            best = (-np.inf, None, None, None)
            for FH in np.arange(max(60.0, row.F_H - 30), row.F_H + 30.01, 2.0):
                pr, FG = line_search_FG(P, consts, FH)
                if pr > best[0]: best = (pr, FH, FG, "FG-exact")
            for FG in np.arange(max(20.0, row.F_G - 30), row.F_G + 30.01, 2.0):
                pr, FH = line_search_FH(P, consts, FG)
                if pr > best[0]: best = (pr, FH, FG, "FH-exact")
            # alternate exact line searches from the best point until no improvement
            pr, FH, FG, how = best
            for _ in range(20):
                pr2, FG2 = line_search_FG(P, consts, FH); pr3, FH3 = line_search_FH(P, consts, FG2)
                if pr3 <= pr + 1e-6: break
                pr, FH, FG = pr3, FH3, FG2
            rows.append(dict(rho=rho, K=K, K_reported=int(row.K), profit_reported=row.profit, profit_reported_exact=p_rep, best_profit=pr, best_F_H=FH, best_F_G=FG, how=how,
                             gain_per_cust=(pr - row.profit)/(rho*100), secs=time.time()-t0))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv("results_fee_vertex_check.csv", index=False)
    print("done", time.time()-t0)
