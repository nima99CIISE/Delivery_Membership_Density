"""Fast optimization of membership designs in the family (F_H, F_G, K, r, q).

Plan H: fee F_H, unlimited free home stops.
Plan G-type: fee F_G, K free home stops, price q per further home stop, credit r per pickup.
  q = p (posted price)  -> the quota plan G of the paper
  K = 0                 -> a two-part tariff T (fee plus member price q per home stop, no allowance)
  K, q both free        -> a three-part tariff with an optimized overage price (the family that nests G, T, and H)
Non-members pay the posted price p per home stop and pick up free of charge, as in the base model.

For a fixed (K, r, q) and the finite type grid, each type's option costs are affine in the fees, so all per-type
quantities (shipments, home stops, pickups, payments net of fees) can be computed once; profit at any fee pair is then a
weighted sum. The fee subproblem is solved by a dense vectorized fee grid followed by Nelder-Mead polishing from the best
grid points, and (optionally) alternating exact line searches at the indifference breakpoints.
"""
import numpy as np
from scipy.optimize import minimize
from model_v1 import Params, type_grid, customer_choice, per_stop_cost, home_km

BIG = 1e9

class FeeProblem:
    def __init__(self, P: Params, K, r, q):
        self.P, self.K, self.r, self.q = P, float(K), float(r), float(q)
        H, D, w = type_grid(P); self.w = w; self.H = H; self.D = D
        _, _, _, _, _, U = customer_choice(P, 0.0, 0.0, K, r, q, H, D)
        self.U0, self.UH, self.UG = U[0].copy(), U[1].copy(), U[2].copy()
        outs = {}
        for name, FH, FG in [("0", BIG, BIG), ("H", -BIG, BIG), ("G", BIG, -BIG)]:
            plan, n, nh, npk, pay, _ = customer_choice(P, FH, FG, K, r, q, H, D)
            fee = {"0": 0.0, "H": FH, "G": FG}[name]
            outs[name] = (n.copy(), nh.copy(), npk.copy(), pay.copy() - fee)
        self.outs = outs

    def _alloc(self, FH, FG):
        """FH, FG: arrays (m, 1). Returns boolean masks (m, types). Ties: plan over none, H over G."""
        uH = self.UH[None, :] - FH; uG = self.UG[None, :] - FG; u0 = self.U0[None, :]
        m = np.maximum(np.maximum(u0, uH), uG)
        isH = uH >= m - 1e-12; isG = (~isH) & (uG >= m - 1e-12); is0 = ~(isH | isG)
        return is0, isH, isG

    def profit(self, FH_vec, FG_vec):
        P = self.P; N = P.N(); w = self.w; res = np.empty(len(FH_vec))
        n0, nh0, np0, pay0 = self.outs["0"]; nH, nhH, npH, payH = self.outs["H"]; nG, nhG, npG, payG = self.outs["G"]
        for i0 in range(0, len(FH_vec), 512):
            FH = np.asarray(FH_vec[i0:i0+512], float)[:, None]; FG = np.asarray(FG_vec[i0:i0+512], float)[:, None]
            is0, isH, isG = self._alloc(FH, FG)
            S_D = N*((is0*nh0 + isH*nhH + isG*nhG) @ w)
            S_P = N*((is0*np0 + isH*npH + isG*npG) @ w)
            rev = N*((is0*pay0 + isH*(payH + FH) + isG*(payG + FG)) @ w)
            Sd = np.maximum(S_D, 1e-9); hc = Sd*per_stop_cost(P, Sd/(P.A*P.T))
            res[i0:i0+len(S_D)] = rev - hc - (P.c_pack + P.c_L)*S_P
        return res

    def profit1(self, FH, FG):
        return float(self.profit(np.array([FH]), np.array([FG]))[0])

    def outcome(self, FH, FG):
        """Full outcome record at one fee pair."""
        P = self.P; N = P.N(); w = self.w
        is0, isH, isG = self._alloc(np.array([[FH]]), np.array([[FG]])); is0, isH, isG = is0[0], isH[0], isG[0]
        n0, nh0, np0, pay0 = self.outs["0"]; nH, nhH, npH, payH = self.outs["H"]; nG, nhG, npG, payG = self.outs["G"]
        n = is0*n0 + isH*nH + isG*nG; nh = is0*nh0 + isH*nhH + isG*nhG; npk = is0*np0 + isH*npH + isG*npG
        pay = is0*pay0 + isH*(payH + FH) + isG*(payG + FG)
        S_D = N*float(nh @ w); S_P = N*float(npk @ w); rev = N*float(pay @ w)
        Sd = max(S_D, 1e-9); hc = Sd*float(per_stop_cost(P, Sd/(P.A*P.T)))
        profit = rev - hc - (P.c_pack + P.c_L)*S_P
        km = home_km(P, S_D); emis = P.e_van*km + P.e_pack*(S_D + S_P) + P.e_L*S_P
        util = np.where(isH, self.UH - FH, np.where(isG, self.UG - FG, self.U0))
        cust_cost = -N*float(util @ w)                       # customers' delivery-related cost (impatience + payments + pickup inconvenience)
        eps = 1.0; mc = ((Sd+eps)*float(per_stop_cost(P, (Sd+eps)/(P.A*P.T))) - (Sd-eps)*float(per_stop_cost(P, (Sd-eps)/(P.A*P.T))))/(2*eps)
        def mean_n(mask): return float((n*mask) @ w)/max(float(mask @ w), 1e-12)
        return dict(profit=profit, revenue=rev, S_D=S_D, S_P=S_P, emis=emis, cust_cost=cust_cost, MC=mc,
                    sh_none=float(is0 @ w), sh_H=float(isH @ w), sh_G=float(isG @ w), n_mean=float(n @ w),
                    n_H=mean_n(isH) if isH.any() else np.nan, n_G=mean_n(isG) if isG.any() else np.nan, n_0=mean_n(is0) if is0.any() else np.nan,
                    masks=(is0, isH, isG))

    def best_fees(self, offer=("H", "G"), FH_grid=None, FG_grid=None, n_polish=3, extra_starts=()):
        """Dense fee grid + Nelder-Mead polishing. Returns (profit, F_H, F_G); a plan not offered has fee BIG."""
        two = ("H" in offer) and ("G" in offer)
        if FH_grid is None: FH_grid = np.arange(40.0, 601.0, 10.0)
        if FG_grid is None: FG_grid = np.arange(0.0, 451.0, 10.0)
        if two:
            A, B = np.meshgrid(FH_grid, FG_grid, indexing="ij"); a, b = A.ravel(), B.ravel()
        elif "H" in offer:
            a = np.arange(20.0, 801.0, 2.0); b = np.full_like(a, BIG)
        else:
            b = np.arange(0.0, 601.0, 2.0); a = np.full_like(b, BIG)
        pr = self.profit(a, b); order = np.argsort(-pr)[:n_polish]
        best = (float(pr[order[0]]), float(a[order[0]]), float(b[order[0]]))
        starts = [(float(a[i]), float(b[i])) for i in order] + [tuple(s) for s in extra_starts]
        for FH0, FG0 in starts:
            if two:
                res = minimize(lambda x: -self.profit1(x[0], x[1]), [FH0, FG0], method="Nelder-Mead",
                               options=dict(xatol=0.02, fatol=0.01, maxiter=400, initial_simplex=[[FH0, FG0], [FH0+6, FG0], [FH0, FG0+6]]))
                c = (-res.fun, float(res.x[0]), float(res.x[1]))
            elif "H" in offer:
                res = minimize(lambda x: -self.profit1(x[0], BIG), [FH0], method="Nelder-Mead", options=dict(xatol=0.01, fatol=0.01, maxiter=200, initial_simplex=[[FH0], [FH0+3]]))
                c = (-res.fun, float(res.x[0]), BIG)
            else:
                res = minimize(lambda x: -self.profit1(BIG, x[0]), [FG0], method="Nelder-Mead", options=dict(xatol=0.01, fatol=0.01, maxiter=200, initial_simplex=[[FG0], [FG0+3]]))
                c = (-res.fun, BIG, float(res.x[0]))
            if c[0] > best[0]: best = c
        return best

    # ---- exact line searches at indifference breakpoints (one fee at a time) ----
    def line_FG(self, FH, lo=0.0, hi=700.0):
        bp = np.concatenate([self.UG - self.U0, FH - self.UH + self.UG]); bp = bp[(bp > lo) & (bp < hi)]
        cand = np.unique(np.concatenate([bp, bp - 1e-6, [lo, hi]]))
        pr = self.profit(np.full(len(cand), FH), cand); j = int(np.argmax(pr)); return float(pr[j]), float(cand[j])

    def line_FH(self, FG, lo=0.0, hi=1200.0):
        bp = np.concatenate([self.UH - self.U0, FG - self.UG + self.UH]); bp = bp[(bp > lo) & (bp < hi)]
        cand = np.unique(np.concatenate([bp, bp - 1e-6, [lo, hi]]))
        pr = self.profit(cand, np.full(len(cand), FG)); j = int(np.argmax(pr)); return float(pr[j]), float(cand[j])

    def polish_exact(self, FH, FG, offer=("H", "G"), rounds=6):
        """Alternating exact line searches from (FH, FG) until no improvement."""
        best = self.profit1(FH, FG)
        for _ in range(rounds):
            improved = False
            if "G" in offer:
                pr, x = self.line_FG(FH)
                if pr > best + 1e-6: best, FG, improved = pr, x, True
            if "H" in offer:
                pr, x = self.line_FH(FG)
                if pr > best + 1e-6: best, FH, improved = pr, x, True
            if not improved: break
        return best, FH, FG


def solve_design(P: Params, design, K_values=None, q_values=None, r_values=(0.0,), exact=True, verbose=False):
    """design in {"H", "G", "H+G", "T", "H+T", "G3", "H+G3"}.
    G: quota K, overage at the posted price p. T: K = 0, member price q. G3: quota K and overage price q both chosen."""
    nmax = int(P.n_max()); p = P.p_home
    with_H = design.startswith("H"); kind = design.split("+")[-1]
    if kind == "H":
        fp = FeeProblem(P, nmax, 0.0, p); pr, FH, FG = fp.best_fees(offer=("H",))
        if exact: pr, FH, FG = fp.polish_exact(FH, BIG, offer=("H",))
        out = fp.outcome(FH, BIG); out.update(design=design, K=nmax, q=np.nan, r=0.0, F_H=FH, F_G=np.nan); return out
    if kind == "G":
        Ks = list(K_values) if K_values is not None else list(range(1, nmax+1)); qs = [p]
    elif kind == "T":
        Ks = [0]; qs = list(q_values) if q_values is not None else list(np.round(np.arange(0.0, p + 1e-9, 0.25), 2))
    else:
        Ks = list(K_values) if K_values is not None else list(range(0, nmax+1, 4)); qs = list(q_values) if q_values is not None else list(np.round(np.arange(0.0, p + 1e-9, 0.5), 2))
    offer = ("H", "G") if with_H else ("G",)
    best = None; surface = []
    for r in r_values:
        for K in Ks:
            for q in qs:
                fp = FeeProblem(P, K, r, q); pr, FH, FG = fp.best_fees(offer=offer)
                surface.append((K, q, r, pr, FH, FG))
                if best is None or pr > best[0]: best = (pr, FH, FG, K, q, r)
                if verbose: print(design, K, q, r, round(pr, 1), flush=True)
    pr, FH, FG, K, q, r = best
    fp = FeeProblem(P, K, r, q)
    if exact: pr, FH, FG = fp.polish_exact(FH if with_H else BIG, FG, offer=offer)
    out = fp.outcome(FH if with_H else BIG, FG)
    out.update(design=design, K=K, q=q, r=r, F_H=(FH if with_H else np.nan), F_G=FG, surface=surface)
    return out
