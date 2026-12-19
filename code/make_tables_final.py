"""Merge the result files of run_final.py, draw Figures 4 and 5, and write the supplement tables and Table 7.
Figure 3 (results by density, with the two-part tariff) is drawn by make_tariff_outputs.py."""
import pandas as pd, numpy as np, glob, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model_v1 import Params, type_grid, customer_choice

parts = [pd.read_csv(f) for f in ["results_final_A.csv", "results_final_B.csv", "results_final_C.csv", "results_final_D.csv", "results_final_E.csv"] if os.path.exists(f)]
df = pd.concat(parts, ignore_index=True); df.to_csv("results_experiments_final.csv", index=False)
A = 100.0
col = {"none": "#7f7f7f", "H": "#e15759", "G": "#59a14f", "H+G": "#4e79a7"}
lab = {"none": "pay-per-delivery only", "H": "unlimited plan (H)", "G": "quota plan (G)", "H+G": "menu (H and G)"}

def fig_segmentation(rho=20):
    best = df[(df.exp=="E1_density")&(df.rho==rho)&(df.offer=="H+G")].iloc[0]
    P = Params(rho=rho, n_h=160, n_d=96); H, D, w = type_grid(P)
    plan, n, nh, npk, pay, U = customer_choice(P, best.F_H, best.F_G, best.K, best.r, P.p_home, H, D)
    seg = pd.DataFrame(dict(h=H, d=D, plan=plan, n=n, n_home=nh, n_pick=npk)); seg.to_csv("results_segmentation_rho20.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    hu, du = np.unique(H), np.unique(D)                      # product grid of quantiles
    Z = np.full((len(du), len(hu)), np.nan)
    hi = np.searchsorted(hu, H); di = np.searchsorted(du, D); Z[di, hi] = plan
    def edges(x):
        m = np.sqrt(x[1:]*x[:-1]) if x[0] > 0 and x[-1]/x[0] > 20 else 0.5*(x[1:]+x[:-1])
        return np.concatenate([[x[0]-(m[0]-x[0])], m, [x[-1]+(x[-1]-m[-1])]])
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([col["none"], col["H"], col["G"]])   # plan codes 0, 1, 2
    ax.pcolormesh(edges(hu), edges(du), Z, cmap=cmap, vmin=-0.5, vmax=2.5, shading="flat")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col["none"], label="no plan"), Patch(color=col["G"], label="quota plan G"), Patch(color=col["H"], label="unlimited plan H")], fontsize=8, frameon=True, loc="upper left")
    ax.set_xscale("log"); ax.set_xlabel(r"impatience $h$ (\$ per item-year)"); ax.set_ylabel("walking distance to nearest locker $d$ (km)")
    ax.set_xlim(hu[0], hu[-1]); ax.set_ylim(0, du[-1]); ax.grid(alpha=.25)
    plt.tight_layout(); plt.savefig("../figures/fig_segmentation.pdf"); plt.savefig("../figures/fig_segmentation.png", dpi=150); plt.close()
    return seg.groupby("plan").agg(h_min=("h","min"), h_max=("h","max"), d_mean=("d","mean"), n_mean=("n","mean"), n_pick=("n_pick","mean"), cnt=("h","size"))

def fig_sensitivity(rho=20):
    e2 = df[df.exp.str.startswith("E2") & (df.rho==rho)]
    g = e2.pivot_table(index=["param","value"], columns="offer", values="profit"); g["gain"] = (g["H+G"]-g["H"])/(rho*A)
    e1 = df[(df.exp=="E1_density")&(df.rho==rho)].set_index("offer"); base_gain = (e1.loc["H+G","profit"]-e1.loc["H","profit"])/(rho*A)
    names = {"p_home": "pay-per-delivery price $p$ (5, 9)", "h_med": "median impatience (100, 250)", "h_sig": "impatience dispersion (0.5, 1.1)", "lam_L": r"locker density $\lambda_L$ (0.25, 2)",
             "pick_hassle": r"pickup inconvenience $\kappa$ (1, 4)", "c_L": "locker fee $c_L$ (0.5, 2)", "c_pack": r"packing cost $c_{pack}$ (0.6, 1.8)",
             "c_day": r"vehicle-day cost $c_{day}$ (150, 350)", "c_km": r"cost per km $c_{km}$ (0.6, 1.4)", "k1": r"routing constant $k_1$ (0.57, 0.68)", "t_s": "service time $t_s$ (2, 4 min)", "theta": r"consumption $\theta$ (30, 120)", "m": r"minimum shipment $m$ (1.5, 2 items)", "p_pick": "pickup fee $p_L$ (1, 2)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8)); ys = []; i = 0
    for p, nm in names.items():
        if p not in g.index.get_level_values(0): continue
        sub = g.loc[p].sort_index(); lo, hi = sub.index[0], sub.index[-1]
        bars = sorted([(sub.loc[lo, "gain"]-base_gain, "#f28e2b"), (sub.loc[hi, "gain"]-base_gain, "#4e79a7")], key=lambda t: -abs(t[0]))
        for w, c in bars: ax.barh(i, w, left=base_gain, color=c, height=.6)   # longer bar first so both stay visible
        ys.append(nm); i += 1
    ax.axvline(base_gain, color="k", lw=1); ax.set_yticks(range(len(ys))); ax.set_yticklabels(ys, fontsize=9)
    ax.set_xlabel(r"gain of the menu over the unlimited plan (\$ per customer per year), $\rho=%d$" % rho); ax.set_xlim(0, 25); ax.grid(alpha=.25, axis="x")
    ax.text(base_gain+0.3, len(ys)-0.4, f"base: {base_gain:.1f}", fontsize=8)
    plt.tight_layout(); plt.savefig("../figures/fig_sensitivity.pdf"); plt.savefig("../figures/fig_sensitivity.png", dpi=150); plt.close()
    return g[["gain"]].round(2), base_gain

def emission_factor_sensitivity():
    """Recompute emissions of the E1 solutions under alternative factors (decisions unchanged since carbon price is zero)."""
    e1 = df[df.exp=="E1_density"].copy(); P = Params()
    out = []
    for name, ev, ep, el in [("base", P.e_van, P.e_pack, P.e_L), ("packaging x0.5", P.e_van, 0.5*P.e_pack, P.e_L), ("packaging x1.5", P.e_van, 1.5*P.e_pack, P.e_L),
                             ("locker x0.5", P.e_van, P.e_pack, 0.5*P.e_L), ("locker x2", P.e_van, P.e_pack, 2*P.e_L), ("electric van (0.08 kg/km)", 0.08, P.e_pack, P.e_L)]:
        e1["em"] = ev*e1.km_home + ep*e1.S + el*e1.S_P
        piv = e1.pivot(index="rho", columns="offer", values="em")
        for rho in [10, 20, 50, 100]:
            out.append(dict(scenario=name, rho=rho, H=100*(piv.loc[rho,"H"]/piv.loc[rho,"none"]-1), G=100*(piv.loc[rho,"G"]/piv.loc[rho,"none"]-1), menu=100*(piv.loc[rho,"H+G"]/piv.loc[rho,"none"]-1)))
    return pd.DataFrame(out)

def write_sup_tables(emf):
    L = []
    # integer vehicles, all densities, four designs
    e3 = df[df.exp=="E3_integer"]
    if len(e3):
        rows = "\n".join(f"{int(r.rho)} & {str(r.offer).replace('H+G','menu').replace('none','pay-per-delivery')} & {r.profit/1000:.1f} & {'' if pd.isna(r.K) else f'{r.K:.0f}'} & {r.sh_H:.2f} & {r.sh_G:.2f} & {r.S_H/1000:.1f}\\\\" for _, r in e3.iterrows())
        L.append(r"""\Cref{tab:integer} repeats the base case of Section~\ref{M-sec:maps} of the main text with integer vehicle-days: on every delivery day the region is served by $\lceil s/Q(\delta)\rceil$ vehicles, where $s$ is the number of home stops that day. Because the objective is then jagged in the fees (a small fee change can add or remove a vehicle-day), each design was optimized twice, with the structured heuristic of the main text and with a dense grid over the fees and the quota followed by local polishing, and the better solution is reported. Profit levels are lower and less smooth, and plan shares can change materially when an additional vehicle-day is close to becoming necessary, but the ranking menu $\ge$ quota plan $\ge$ unlimited plan $\ge$ pay-per-delivery holds at every density. The quota of the stand-alone quota plan is not near thirty in this variant at sparse densities: for $\rho\le 10$ it rises to 48 to 52 shipments, because once a vehicle-day is paid for, additional stops are almost free until the vehicle fills, and it returns to 28 to 36 at $\rho\ge 15$. The menu's quota stays between 27 and 33 at every density.
\begin{table}[ht!]\centering\small
\caption{Base case with integer vehicle-days. Profit in thousand dollars per year.}\label{tab:integer}
\begin{tabular}{@{}llrrrrr@{}}\toprule
$\rho$ & design & profit & $K^*$ & share H & share G & home stops (k/yr)\\ \midrule
""" + rows + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    e6 = df[df.exp=="E6_alt_p6"].sort_values(["rho","offer"])
    if len(e6):
        rows = "\n".join(f"{int(r.rho)} & {str(r.offer).replace('H+G','menu').replace('none','pay-per-delivery')} & {r.profit/1000:.1f} & {'' if pd.isna(r.K) else f'{r.K:.0f}'} & {r.sh_H:.2f} & {r.sh_G:.2f} & {r.emis/1000:.1f}\\\\" for _, r in e6.iterrows())
        L.append(r"""\Cref{tab:alt} reports the alternative calibration with a pay-per-delivery price of 6 dollars and a median impatience of 125 dollars per item-year, which keeps the median customer at 25 shipments a year under pay-per-delivery. The ranking of designs is unchanged; the gaps are smaller because the price is closer to the marginal stop cost (Proposition~\ref{M-prop:identical}(iv) of the main text).
\begin{table}[ht!]\centering\small
\caption{Alternative calibration, $p=6$ dollars and median $h=125$. Profit in thousand dollars per year; emissions in tonnes CO$_2$e per year.}\label{tab:alt}
\begin{tabular}{@{}llrrrrr@{}}\toprule
$\rho$ & design & profit & $K^*$ & share H & share G & emissions\\ \midrule
""" + rows + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    # pickup fee and c_pack tables from E2
    e2 = df[df.exp.isin(["E2_p_pick", "E2_c_pack"])]
    if len(e2):
        e2 = e2.sort_values(["exp","rho","value","offer"])
        PN = {"E2_p_pick": "pickup fee $p_L$", "E2_c_pack": "packing cost $c_{\\rm pack}$"}
        rows = "\n".join(f"{PN[r.exp]} & {r.value:g} & {int(r.rho)} & {str(r.offer).replace('H+G','menu').replace('none','pay-per-delivery')} & {r.profit/1000:.1f} & {'' if pd.isna(r.K) else f'{r.K:.0f}'} & {r.sh_H:.2f} & {r.sh_G:.2f}\\\\" for _, r in e2.iterrows())
        L.append(r"""\Cref{tab:ppick} reports two robustness cases referred to in Section~\ref{M-sec:maps} of the main text. In the first, non-members pay a fee $p_L$ per pickup (members of Plan G still pick up free of charge, plus any credit). In the second, the packing and sorting cost per shipment, which every shipment incurs, is varied.
\begin{table}[ht!]\centering\small
\caption{Pickup fee for non-members and packing cost per shipment. Profit in thousand dollars per year.}\label{tab:ppick}
\begin{tabular}{@{}llrlrrrr@{}}\toprule
parameter & value & $\rho$ & design & profit & $K^*$ & share H & share G\\ \midrule
""" + rows + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    rows = "\n".join(f"{r.scenario} & {int(r.rho)} & {r.H:+.1f} & {r.G:+.1f} & {r.menu:+.1f}\\\\" for _, r in emf.iterrows())
    L.append(r"""\Cref{tab:emf} recomputes the emissions of the base-case solutions under alternative emission factors. Decisions do not change because the internal carbon price is zero in the base case, so the table isolates the accounting. The quota plan is cleaner than the unlimited plan in every scenario. Every membership design emits more than pay-per-delivery except when the locker replenishment factor is doubled: then the quota plan and the menu emit slightly less than pay-per-delivery at $\rho\ge 50$, because the pickups they remove are as emission-intensive as the home stops they add. With an electric van the increases of the quota plan and the menu shrink to 1 to 6 percent.
\begin{table}[ht!]\centering\small
\caption{Emission-factor sensitivity: emissions of each design relative to pay-per-delivery (\%).}\label{tab:emf}
\begin{tabular}{@{}lrrrr@{}}\toprule
scenario & $\rho$ & unlimited plan & quota plan & menu\\ \midrule
""" + rows + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    open("../tables/sup_tables.tex", "w").write("\n".join(L))

def write_capacity_table():
    """Body of Table 5 (fleet capacity and carbon price) in the main text."""
    L = []
    for rho in [20, 50]:
        b = df[(df.exp=="E1_density")&(df.rho==rho)&(df.offer=="H+G")].iloc[0]
        L.append(f"{rho} & base & {b.K:.0f} & {b.r:.0f} & {b.sh_H:.2f} & {b.sh_G:.2f} & {b.profit/1000:.1f} & {b.emis/1000:.1f}\\\\")
        for frac in [0.85, 0.7, 0.5]:
            x = df[(df.exp=="E4_capacity")&(df.rho==rho)&(df.offer=="H+G")&(df.value==frac)]
            if len(x): x = x.iloc[0]; L.append(f"{rho} & capacity {int(frac*100)}\\% & {x.K:.0f} & {x.r:.0f} & {x.sh_H:.2f} & {x.sh_G:.2f} & {x.profit/1000:.1f} & {x.emis/1000:.1f}\\\\")
        for tau in [100, 500]:
            x = df[(df.exp=="E5_carbon")&(df.rho==rho)&(df.offer=="H+G")&(df.value==tau)]
            if len(x): x = x.iloc[0]; L.append(f"{rho} & carbon {tau} \\$/t & {x.K:.0f} & {x.r:.0f} & {x.sh_H:.2f} & {x.sh_G:.2f} & {x.profit/1000:.1f} & {x.emis/1000:.1f}\\\\")
    open("../tables/tab_capacity_body.tex", "w").write("\n".join(L) + "\n\\bottomrule\n")

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    e1 = df[df.exp=="E1_density"]
    print(e1[["rho","offer","profit","K","r","F_H","F_G","sh_none","sh_H","sh_G","S_H","S_P","MC_H","emis","cs"]].round(2).to_string(index=False))
    p = e1.pivot(index="rho", columns="offer", values="profit"); em = e1.pivot(index="rho", columns="offer", values="emis"); cs = e1.pivot(index="rho", columns="offer", values="cs")
    rho = p.index.values
    print(pd.DataFrame({"H_vs_none_$": (p["H"]-p["none"])/(rho*A), "G_vs_none_$": (p["G"]-p["none"])/(rho*A), "menu_vs_none_$": (p["H+G"]-p["none"])/(rho*A),
                        "G_vs_H_$": (p["G"]-p["H"])/(rho*A), "menu_vs_G_$": (p["H+G"]-p["G"])/(rho*A), "emis_H_%": 100*(em["H"]/em["none"]-1), "emis_G_%": 100*(em["G"]/em["none"]-1),
                        "emis_menu_%": 100*(em["H+G"]/em["none"]-1), "cs_gain_%": 100*(cs["H+G"]-cs["none"])/cs["none"].abs()}).round(2).to_string())
    if os.path.exists("results_final_A.csv"):
        print(fig_segmentation())
    if os.path.exists("results_final_B.csv"):
        g, bg = fig_sensitivity(); print(g.to_string()); print("base gain", round(bg, 2))
    emf = emission_factor_sensitivity(); print(emf.round(1).to_string(index=False))
    write_sup_tables(emf)
    if "value" in df.columns: write_capacity_table()
    for exp in ["E4_capacity", "E5_carbon", "E6_alt_p6", "E3_integer"]:
        sub = df[df.exp==exp]
        if len(sub): print("===", exp); print(sub[["rho","value","offer","profit","K","r","sh_H","sh_G","S_H","emis"]].round(2).to_string(index=False) if "value" in sub else sub[["rho","offer","profit","K","r","sh_H","sh_G","S_H","emis"]].round(2).to_string(index=False))
