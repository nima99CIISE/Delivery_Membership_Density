"""Table bodies for the endogenous-pattern validation (results_endogenous_pattern.csv), the shipment-friction and
integer-shipment robustness runs (results_final_F.csv), and the exact fee line-search check (results_fee_vertex_check.csv)."""
import pandas as pd, numpy as np

def fmt(x, s=1):
    if abs(x) < 0.5*10**(-s): return f"{0:.{s}f}"
    return ("+" if x > 0 else "") + f"{x:.{s}f}"

# --- endogenous spatial pattern ---
d = pd.read_csv("results_endogenous_pattern.csv"); L = []
for rho, g in d.groupby("rho"):
    L.append(f"{int(rho)} & {int(g.customers.iloc[0])} & {len(g)} & {g.stops.mean():.0f} & {g.routes.mean():.1f} & {g.mean_d_customers.mean():.2f} & {g.mean_d_stops.mean():.2f} & "
             f"{g.cost_sim.mean():.2f} & {fmt(g.err_pct.mean())} & {fmt(g.err_int_pct.mean())} & [{fmt(g.err_int_pct.min())}, {fmt(g.err_int_pct.max())}] & {g.k1_hat.mean():.2f}\\\\")
open("../tables/tab_endog_body.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# --- friction and integer shipments ---
f = pd.read_csv("results_final_F.csv"); base = pd.read_csv("results_experiments_final.csv"); base = base[base.exp == "E1_density"]
L = []
def block(g, label, rho):
    g = g.set_index("offer"); N = rho*100
    gH = (g.loc["H", "profit"]-g.loc["none", "profit"])/N; gG = (g.loc["G", "profit"]-g.loc["none", "profit"])/N; gM = (g.loc["H+G", "profit"]-g.loc["none", "profit"])/N
    return (f"{label} & {int(rho)} & {gH:.1f} & {gG:.1f} & {gM:.1f} & {gG-gH:.1f} & {int(g.loc['G','K'])} & {int(g.loc['H+G','K'])} & {g.loc['H+G','sh_H']:.2f} & {g.loc['H+G','sh_G']:.2f} & "
            f"{fmt(100*(g.loc['H+G','emis']/g.loc['none','emis']-1))}\\\\")
for rho in [7, 20]:
    L.append(block(base[base.rho == rho], "base case", rho))
    for val in sorted(f[(f.param == "q_ship")].value.unique()):
        L.append(block(f[(f.param == "q_ship") & (f.value == val) & (f.rho == rho)], f"friction $\\zeta={val:g}$ \\$", rho))
    L.append(block(f[(f.param == "integer_n") & (f.rho == rho)], "integer shipments", rho))
open("../tables/tab_friction_body.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# --- fee vertex check ---
import os
if os.path.exists("results_fee_vertex_check.csv"):
    v = pd.read_csv("results_fee_vertex_check.csv"); L = []
    for _, r in v.iterrows():
        L.append(f"{int(r.rho)} & {int(r.K)} & {r.profit_reported/1000:.2f} & {r.best_profit/1000:.2f} & {r.best_F_H:.1f} & {r.best_F_G:.1f} & {fmt(r.gain_per_cust, 3)}\\\\")
    open("../tables/tab_feecheck_body.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
