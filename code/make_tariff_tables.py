"""LaTeX bodies of the tables on the two-part tariff benchmark, the screening analysis, and the splitting cap
(Tables 4, 5, 6 and 8 of the paper; Tables S16 to S22 of the supplement). Reads the result files of run_tariff.py,
run_tariff_extras.py and the analysis_*.py scripts; writes ../tables/tab_*_body.tex and prints every body."""
import os, numpy as np, pandas as pd
from make_tariff_outputs import load_R1, gains, A
os.makedirs("../tables", exist_ok=True)
d = gains(load_R1()); piv = d.pivot(index="rho", columns="design")
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"
def write(name, rows):
    open(f"../tables/tab_{name}_body.tex", "w").write("\n".join(rows) + "\n"); print("==", name); print("\n".join(rows))

# ---- Table 6: designs by density
rows = []
for rho in piv.index:
    g = piv["gain"].loc[rho]
    rows.append(" & ".join([f"{int(rho)}", f1(g["H"]), f1(g["G"]), f1(g["H+G"]), f1(g["T"]), f1(g["H+T"]), f2(piv["sh_H"]["H"][rho]), f2(piv["sh_G"]["G"][rho]), f2(piv["sh_G"]["T"][rho]),
                        f2(piv["q"]["T"][rho]), f1(piv["F_G"]["T"][rho])]) + r"\\")
write("tariff", rows)

# ---- Table 8: customer cost, profit, and emission cost by design
rows = []
for rho in [7.0, 20.0, 50.0]:
    N = rho*A
    for o, nm in [("H", "Unlimited plan (H)"), ("G", "Quota plan (G)"), ("H+G", "Menu (H and G)"), ("T", "Two-part tariff (T)")]:
        dC = (piv["cust_cost"][o][rho]-piv["cust_cost"]["none"][rho])/N; dP = piv["gain"][o][rho]; dE = (piv["emis"][o][rho]-piv["emis"]["none"][rho])/N
        rows.append(" & ".join([f"{int(rho)}" if o == "H" else "", nm, f"${dC:+.1f}$", f"${dP:+.1f}$", f"${dE:+.2f}$", f2(0.1*dE), f2(0.5*dE), f"${dP-dC-0.5*dE:+.1f}$"]) + r"\\")
    if rho != 50.0: rows.append(r"\addlinespace")
write("welfare", rows)

# ---- Table 4: stand-alone quota and the counts of the marginal joiner and the median member
k = pd.read_csv("results_tariff_k_table.csv").set_index("rho"); rows = []
for rho in [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
    r = k.loc[rho]; rows.append(" & ".join([f"{int(rho)}", f"{int(r.K_alone)}", f1(r.k_marginal), f1(r.k_median), f2(r.at_quota), f2(r.over_home), f"{int(r.K_menu)}"]) + r"\\")
write("kcounts", rows)

# ---- Table 5: stand-alone and menu designs at rho = 20 (the fourth row is the counterfactual of analysis_noswitch.py)
rho = 20.0; N = rho*A; base = piv["profit"]["none"][rho]; v = lambda c, o: piv[c][o][rho]
sc = pd.read_csv("results_tariff_screening_20.csv").set_index("K"); ns = pd.read_csv("results_tariff_noswitch_20.csv").set_index("K")
Km = int(sc.menu_profit.idxmax()); Kc = int(ns.profit.idxmax())
rows = [" & ".join(["Plan H alone", "--", "0", f1(v("F_H", "H")), "--", f2(v("sh_H", "H")), "--", f1(v("gain", "H"))]) + r"\\",
        " & ".join(["Plan G alone", f"{int(v('K', 'G'))}", "0, then $p$", "--", f1(v("F_G", "G")), "--", f2(v("sh_G", "G")), f1(v("gain", "G"))]) + r"\\",
        " & ".join(["Menu of H and G", f"{int(v('K', 'H+G'))}", "0, then $p$", f1(v("F_H", "H+G")), f1(v("F_G", "H+G")), f2(v("sh_H", "H+G")), f2(v("sh_G", "H+G")), f1(v("gain", "H+G"))]) + r"\\",
        " & ".join(["Menu, H buyers held", f"{Kc}", "0, then $p$", f1(sc.menu_FH[Km]), f1(ns.F_G[Kc]), f2(sc.menu_shH[Km]), f2(ns.share_G[Kc]), f1((ns.profit[Kc]-base)/N)]) + r"\\",
        " & ".join(["Plan T alone", "--", f2(v("q", "T")), "--", f1(v("F_G", "T")), "--", f2(v("sh_G", "T")), f1(v("gain", "T"))]) + r"\\",
        " & ".join(["Menu of H and T", "--", f2(v("q", "H+T")), f1(v("F_H", "H+T")), f1(v("F_G", "H+T")), f2(v("sh_H", "H+T")), f2(v("sh_G", "H+T")), f1(v("gain", "H+T"))]) + r"\\"]
write("sidebyside", rows)

# ---- Table S16: two-part and three-part tariffs by density
rows = []
for rho in piv.index:
    v = lambda c, o: piv[c][o].get(rho, np.nan)
    g3 = "--" if np.isnan(v("gain", "G3")) else f2(v("gain", "G3")); k3 = "--" if np.isnan(v("K", "G3")) else f"{int(v('K', 'G3'))}"; q3 = "--" if np.isnan(v("q", "G3")) else f2(v("q", "G3"))
    hg3 = "--" if np.isnan(v("gain", "H+G3")) else f2(v("gain", "H+G3"))
    rows.append(" & ".join([f"{int(rho)}", f2(v("gain", "T")), f2(v("q", "T")), f1(v("F_G", "T")), f2(v("sh_G", "T")), f1(v("n_G", "T")), f2(v("MC", "T")), f"${100*(v('emis','T')/v('emis','none')-1):+.1f}$",
                        f2(v("gain", "H+T")), f1(v("F_H", "H+T")), f1(v("F_G", "H+T")), f2(v("sh_H", "H+T")), f2(v("sh_G", "H+T")), g3, k3, q3, hg3]) + r"\\")
    assert v("q", "H+T") == v("q", "T")
write("suptariff", rows)

# ---- Table S17: posted charge without a plan
r3 = pd.read_csv("results_tariff_R3.csv"); rows = []
p7 = r3[r3.p == 7.0].set_index("rho").profit
for p in [4.0, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0, 6.5, 7.0, 8.0]:
    cells = [f2(p)]
    for rho in [7.0, 20.0, 50.0]:
        x = r3[(r3.rho == rho) & (r3.p == p)].iloc[0]; cells += [f"${(x.profit-p7[rho])/(rho*A):+.2f}$", f1(x.n_mean)]
    rows.append(" & ".join(cells) + r"\\")
write("posted", rows)

# ---- Table S18: two-part tariff against the free-delivery designs at rho = 20, one parameter changed at a time
r4 = pd.read_csv("results_tariff_R4.csv"); b = r4[r4.design == "none"].set_index(["param", "value"]).profit
r4["gain"] = (r4.profit.values - b.reindex(pd.MultiIndex.from_frame(r4[["param", "value"]])).values)/(20.0*A)
g4 = r4.pivot_table(index=["param", "value"], columns="design", values="gain"); q4 = r4[r4.design == "T"].set_index(["param", "value"]); k4 = r4[r4.design == "H+G"].set_index(["param", "value"])
names = {"p_home": "Posted charge $p$", "pick_hassle": r"Pickup inconvenience $\kappa$", "lam_L": r"Locker density $\lambda_L$", "h_sig": "Impatience dispersion", "theta": r"Consumption $\theta$"}
order = [("p_home", 5.0), ("p_home", 5.25), ("p_home", 6.0), ("p_home", 9.0), ("pick_hassle", 1.0), ("pick_hassle", 4.0), ("lam_L", 2.0), ("h_sig", 0.5), ("h_sig", 1.1), ("theta", 120.0)]
order = [o for o in order if o in g4.index and not np.isnan(g4.loc[o].get("T", np.nan)) and not np.isnan(g4.loc[o].get("H+G", np.nan))]
bg = piv["gain"].loc[20.0]
rows = [" & ".join(["Base case", "", f1(bg["H"]), f1(bg["G"]), f1(bg["H+G"]), f1(bg["T"]), f"${bg['T']-bg['H+G']:+.1f}$", f"{int(piv['K']['H+G'][20.0])}", f2(piv["q"]["T"][20.0])]) + r"\\"]
for o in order:
    g = g4.loc[o]; f = f2 if o[0] == "p_home" and o[1] < 5.5 else f1   # two decimals where the gains are below one dollar
    rows.append(" & ".join([names[o[0]], f"{o[1]:g}", f(g["H"]), f(g["G"]), f(g["H+G"]), f(g["T"]), "$" + ("+" if g["T"]-g["H+G"] >= 0 else "-") + f(abs(g["T"]-g["H+G"])) + "$", f"{int(k4.loc[o].K)}", f2(q4.loc[o].q)]) + r"\\")
write("suprobust", rows)

# ---- Table S19: population with two impatience groups (rho = 20)
tg = pd.read_csv("results_tariff_twogroup.csv"); tg["gain"] = (tg.profit - tg[tg.design == "none"].profit.iloc[0])/(20.0*A); tg = tg.set_index("design")
row = lambda dsg, nm, K, q: " & ".join([nm, K, q, "--" if np.isnan(tg.F_H[dsg]) else f1(tg.F_H[dsg]), "--" if np.isnan(tg.F_G[dsg]) else f1(tg.F_G[dsg]), f2(tg.sh_H[dsg]), f2(tg.sh_G[dsg]), f1(tg.gain[dsg])]) + r"\\"
write("twogroup", [row("H", "Plan H alone", "--", "--"), row("H+G", "Menu of H and G", f"{int(tg.K['H+G'])}", "$p$"), row("T", "Plan T alone", "0", f2(tg.q["T"])), row("H+T", "Menu of H and T", "0", f2(tg.q["H+T"])),
                   row("G3", "Three-part alone", f"{int(tg.K['G3'])}", f2(tg.q["G3"])), row("H+G3", "Menu of H and three-part", f"{int(tg.K['H+G3'])}", f2(tg.q["H+G3"]))])

# ---- Table S20: quota plan with pickup-only overage
pk = pd.read_csv("results_tariff_pickup_only.csv"); rows = []
for rho in [7.0, 20.0, 50.0]:
    b = pk[(pk.rho == rho) & (pk.design == "none")].profit.iloc[0]; a = pk[(pk.rho == rho) & (pk.design == "G pickup-only overage")].iloc[0]; m = pk[(pk.rho == rho) & (pk.design == "H + G pickup-only overage")].iloc[0]
    rows.append(" & ".join([f"{int(rho)}", f"{int(a.K)}", f1(a.F_G), f2(a.sh_G), f2((a.profit-b)/(rho*A)), f2(piv["gain"]["G"][rho]), f"{int(m.K)}", f2(m.sh_H), f2(m.sh_G), f2((m.profit-b)/(rho*A)), f2(piv["gain"]["H+G"][rho])]) + r"\\")
write("pickuponly", rows)

# ---- Table S21: screening at rho = 20 (stand-alone plan, menu, and the counterfactual with the buyers of Plan H held)
base = piv["profit"]["none"][20.0]; rows = []
for K in range(27, 39):
    rows.append(" & ".join([str(K), f2((sc.alone_profit[K]-base)/(20.0*A)), f1(sc.alone_FG[K]), f2(sc.alone_shG[K]), f2((sc.menu_profit[K]-base)/(20.0*A)), f1(sc.menu_FH[K]), f1(sc.menu_FG[K]), f2(sc.menu_shH[K]), f2(sc.menu_shG[K]),
                            f2((ns.profit[K]-base)/(20.0*A)), f1(ns.F_G[K]), f2(ns.share_G[K])]) + r"\\")
write("supscreen", rows)

# ---- Table S22: sensitivity to the splitting cap n_bar = theta/m
r2 = pd.read_csv("results_tariff_R2.csv"); b2 = r2[r2.design == "none"].set_index(["rho", "nbar"]).profit
r2["gain"] = (r2.profit.values - b2.reindex(pd.MultiIndex.from_frame(r2[["rho", "nbar"]])).values)/(r2.rho*A)
p2 = r2.pivot_table(index=["rho", "nbar"], columns="design", values="gain"); K2 = r2.pivot_table(index=["rho", "nbar"], columns="design", values="K")
n_p = np.sqrt(150.0*60.0/(2*7.0))   # shipments of the median customer (h = 150, theta = 60) at the posted charge p = 7
rows = []
for rho in [7.0, 20.0, 50.0]:
    for nb in [30.0, 36.0, 40.0, 50.0, 60.0]:
        if nb == 60.0: g = {o: piv["gain"][o][rho] for o in ["H", "G", "H+G", "T"]}; Kg, Km_ = int(piv["K"]["G"][rho]), int(piv["K"]["H+G"][rho])   # base case
        else: g = p2.loc[(rho, nb)]; Kg, Km_ = int(K2.loc[(rho, nb)]["G"]), int(K2.loc[(rho, nb)]["H+G"])
        rows.append(" & ".join([f"{int(rho)}" if nb == 30.0 else "", f"{int(nb)}", f"{100*(nb/n_p-1):.0f}", f2(g["H"]), f2(g["G"]), f2(g["H+G"]), f2(g["T"]), f2(g["G"]-g["H"]), f2(g["H+G"]-g["H"]), str(Kg), str(Km_)]) + r"\\")
    if rho != 50.0: rows.append(r"\addlinespace")
write("supsplit", rows)
