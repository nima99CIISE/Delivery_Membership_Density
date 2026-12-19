"""Figures 3 and 6 of the paper and the numbers quoted in Section 5.3, from the result files of run_tariff.py (parts R1 to R4),
analysis_screening.py and run_tariff_extras.py. Writes fig_density and fig_splitcap to ../figures."""
import glob, os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = 100.0; OUT = "../figures"
def load_R1(stored=True):
    """Design results by density. The pay-per-delivery, H, G and H+G rows are the base-case results of the full (K, r)-grid
    procedure (results_final_A.csv, run_final.py A); the two-part and three-part tariff rows come from run_tariff.py R1.
    With stored=False all rows come from the fast fee solver of run_tariff.py."""
    d = pd.concat([pd.read_csv(f) for f in glob.glob("results_tariff_R1_*.csv")], ignore_index=True)
    if stored and os.path.exists("results_final_A.csv"):
        o = pd.read_csv("results_final_A.csv"); o = o[o.exp == "E1_density"].rename(columns={"offer": "design", "S_H": "S_D", "MC_H": "MC"})
        o["cust_cost"] = -o["cs"]; o["rho"] = o["rho"].astype(float); o["q"] = np.nan
        d = pd.concat([d[~d.design.isin(["none", "H", "G", "H+G"])], o[[c for c in d.columns if c in o.columns]]], ignore_index=True)
    return d
def gains(d, keys=("rho",)):
    base = d[d.design == "none"].set_index(list(keys)).profit
    idx = pd.MultiIndex.from_frame(d[list(keys)]) if len(keys) > 1 else d[keys[0]]
    d = d.copy(); d["gain"] = (d.profit.values - base.reindex(idx).values)/(d.rho*A); return d
col = {"none": "#7f7f7f", "H": "#e15759", "G": "#59a14f", "H+G": "#4e79a7", "T": "#f28e2b", "H+T": "#b07aa1"}
lab = {"none": "pay-per-delivery only", "H": "unlimited plan (H)", "G": "quota plan (G)", "H+G": "menu (H and G)", "T": "two-part tariff (T)", "H+T": "menu (H and T)"}

def fig_density(d):
    d = gains(d); piv = d.pivot(index="rho", columns="design"); rho = piv.index.values
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    for o in ["none", "H", "G", "H+G", "T"]:
        ax.plot(rho, piv["profit"][o]/(rho*A), "o-", color=col[o], label=lab[o], ms=4)
    ax.axhline(0, color="#999", lw=.8); ax.set_xscale("log"); ax.set_xlabel(r"customer density $\rho$ (per km$^2$)"); ax.set_ylabel(r"delivery profit per customer (\$/yr)")
    ax.set_title("(a) Delivery profit per potential customer (product margin excluded)", loc="left", fontsize=10); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25)
    ax = axes[0, 1]
    for o in ["H", "G", "H+G", "T"]:
        ax.plot(rho, piv["gain"][o], "o-", color=col[o], label=lab[o], ms=4)
    ax.plot(rho, piv["gain"]["H+T"], "s--", color=col["H+T"], label=lab["H+T"], ms=3, lw=1)
    ax.set_xscale("log"); ax.set_xlabel(r"customer density $\rho$ (per km$^2$)"); ax.set_ylabel(r"gain over pay-per-delivery (\$/customer/yr)")
    ax.set_title("(b) Profit gain of each design over pay-per-delivery only", loc="left", fontsize=10); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25); ax.set_ylim(0, 35)
    ax = axes[1, 0]
    ax.plot(rho, piv["sh_H"]["H"], "o-", color=col["H"], label="unlimited plan alone", ms=4)
    ax.plot(rho, piv["sh_G"]["G"], "o-", color=col["G"], label="quota plan alone", ms=4)
    ax.plot(rho, piv["sh_H"]["H+G"] + piv["sh_G"]["H+G"], "o-", color=col["H+G"], label="menu (H and G), both plans", ms=4)
    ax.plot(rho, piv["sh_H"]["H+G"], "o:", color=col["H+G"], label="menu (H and G), unlimited plan", ms=3, lw=1)
    ax.plot(rho, piv["sh_G"]["T"], "o-", color=col["T"], label="two-part tariff alone", ms=4)
    ax.set_xscale("log"); ax.set_xlabel(r"customer density $\rho$ (per km$^2$)"); ax.set_ylabel("share of customers who are members"); ax.set_ylim(0, 1)
    ax.set_title("(c) Membership shares by design", loc="left", fontsize=10); ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left"); ax.grid(alpha=.25)
    ax = axes[1, 1]
    for o in ["H", "G", "H+G", "T"]:
        ax.plot(rho, 100*(piv["emis"][o]-piv["emis"]["none"])/piv["emis"]["none"], "o-", color=col[o], label=lab[o], ms=4)
    ax.set_xscale("log"); ax.set_xlabel(r"customer density $\rho$ (per km$^2$)"); ax.set_ylabel("emissions relative to pay-per-delivery (%)")
    ax.set_title("(d) Emissions relative to pay-per-delivery only", loc="left", fontsize=10); ax.grid(alpha=.25); ax.legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_density.pdf"); plt.savefig(f"{OUT}/fig_density.png", dpi=150); plt.close()

def fig_splitcap(r2):
    r2 = gains(r2, keys=("rho", "nbar")); piv = r2.pivot_table(index=["rho", "nbar"], columns="design", values="gain")
    base = gains(load_R1()).pivot(index="rho", columns="design", values="gain")      # n_bar = 60 is the base case
    for rho in [7.0, 20.0, 50.0]:
        for dsg in ["H", "G", "H+G", "T"]: piv.loc[(rho, 60.0), dsg] = base[dsg][rho]
    piv = piv.sort_index()
    n_med = np.sqrt(150.0*60/(2*7.0))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    sty = {7.0: ("#9ecae1", "v"), 20.0: ("#4e79a7", "o"), 50.0: ("#08306b", "s")}
    for ax, (num, ttl) in zip(axes, [("G", "(a) Quota plan over unlimited plan"), ("H+G", "(b) Menu over unlimited plan")]):
        for rho in [7.0, 20.0, 50.0]:
            s = piv.loc[rho]; ax.plot(s.index, s[num]-s["H"], marker=sty[rho][1], color=sty[rho][0], ms=5, label=fr"$\rho={int(rho)}$")
        ax.set_xlabel(r"splitting cap $\bar n$ (shipments per year)"); ax.set_title(ttl, loc="left", fontsize=10); ax.grid(alpha=.25); ax.set_xticks([30, 36, 40, 50, 60])
        top = ax.secondary_xaxis("top", functions=(lambda x: 100*(x/n_med-1), lambda y: n_med*(1+y/100))); top.set_xlabel("frequency lift of the median customer under free delivery (%)", fontsize=8); top.tick_params(labelsize=8)
    axes[0].set_ylabel(r"gain over the unlimited plan (\$ per customer per year)"); axes[0].legend(fontsize=8, frameon=False); axes[0].set_ylim(bottom=-0.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_splitcap.pdf"); plt.savefig(f"{OUT}/fig_splitcap.png", dpi=150); plt.close()
    return piv

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = load_R1(); g = gains(d); piv = g.pivot(index="rho", columns="design")
    print("== gains over pay-per-delivery ($ per potential customer per year)"); print(piv["gain"].round(2).to_string())
    print("== shares"); print(pd.DataFrame({"H alone": piv["sh_H"]["H"], "G alone": piv["sh_G"]["G"], "menu H": piv["sh_H"]["H+G"], "menu G": piv["sh_G"]["H+G"], "T": piv["sh_G"]["T"], "H+T: H": piv["sh_H"]["H+T"], "H+T: T": piv["sh_G"]["H+T"]}).round(3).to_string())
    print("== designs"); print(pd.DataFrame({"K G": piv["K"]["G"], "F_G": piv["F_G"]["G"], "K menu": piv["K"]["H+G"], "FH menu": piv["F_H"]["H+G"], "FG menu": piv["F_G"]["H+G"], "F_H alone": piv["F_H"]["H"], "q T": piv["q"]["T"], "F_T": piv["F_G"]["T"], "q H+T": piv["q"]["H+T"], "FH H+T": piv["F_H"]["H+T"], "FT H+T": piv["F_G"]["H+T"], "K G3": piv["K"]["G3"], "q G3": piv["q"]["G3"]}).round(2).to_string())
    print("== emissions relative to none (%)"); print((100*(piv["emis"].div(piv["emis"]["none"], axis=0)-1)).round(1).to_string())
    print("== customers' delivery-related cost relative to none (%)"); print((100*(piv["cust_cost"].div(piv["cust_cost"]["none"], axis=0)-1)).round(1).to_string())
    print("== mean shipments: members of T, MC under T"); print(pd.DataFrame({"n_T": piv["n_G"]["T"], "MC_T": piv["MC"]["T"], "MC none": piv["MC"]["none"], "home stops/day none": piv["S_D"]["none"]/300, "home stops/day H+G": piv["S_D"]["H+G"]/300}).round(2).to_string())
    # comparison of the fast fee solver with the full (K, r)-grid procedure
    if os.path.exists("results_final_A.csv"):
        new = load_R1(stored=False).pivot(index="rho", columns="design", values="profit")
        cmp = pd.DataFrame({o: (new[o] - piv["profit"][o])/(piv.index.values*A) for o in ["none", "H", "G", "H+G"]})
        print("== G3 minus T and H+G3 minus H+T ($ per potential customer)"); print(pd.DataFrame({"G3-T": piv["gain"]["G3"]-piv["gain"]["T"], "H+G3 - H+T": piv["gain"]["H+G3"]-piv["gain"]["H+T"], "H+T - T": piv["gain"]["H+T"]-piv["gain"]["T"], "T - H+G": piv["gain"]["T"]-piv["gain"]["H+G"], "T - G": piv["gain"]["T"]-piv["gain"]["G"]}).round(3).to_string())
        print("== new solver minus stored profit ($ per potential customer)"); print(cmp.round(3).to_string())
    # welfare accounting
    print("== welfare accounting ($ per potential customer per year; changes relative to pay-per-delivery)")
    rows = []
    for rho in [7.0, 20.0, 50.0]:
        for o in ["H", "G", "H+G", "T", "H+T"]:
            if rho not in piv.index or np.isnan(piv["profit"][o].get(rho, np.nan)): continue
            N = rho*A; dC = (piv["cust_cost"][o][rho]-piv["cust_cost"]["none"][rho])/N; dP = piv["gain"][o][rho]; dE = (piv["emis"][o][rho]-piv["emis"]["none"][rho])/N
            rows.append(dict(rho=rho, design=o, d_cust_cost=dC, d_profit=dP, d_emis_kg=dE, co2_100=0.1*dE, co2_500=0.5*dE, net_100=dP-dC-0.1*dE, net_500=dP-dC-0.5*dE))
    print(pd.DataFrame(rows).round(2).to_string())
    # break-even demand lift
    print("== break-even: margin per item times lift of an unlimited-plan member, mu*gamma_H ($ per item), for gamma_G/gamma_H = 0, 0.25, 0.5")
    for rho in [20.0, 50.0]:
        if rho not in piv.index: continue
        gap = piv["gain"]["G"][rho]-piv["gain"]["H"][rho]; sH = piv["sh_H"]["H"][rho]; sG = piv["sh_G"]["G"][rho]
        print(rho, "gap", round(gap, 2), "s_H", round(sH, 3), "s_G", round(sG, 3), "ratio s_H/s_G", round(sH/sG, 3), [round(gap/(60*(sH-sG*phi)), 3) if sH > sG*phi else None for phi in (0, 0.25, 0.5)])
    fig_density(d)
    if os.path.exists("results_tariff_R2.csv"):
        r2 = pd.read_csv("results_tariff_R2.csv"); pv = fig_splitcap(r2)
        print("== splitting cap: gains over pay-per-delivery and advantages over H"); pv["G-H"] = pv["G"]-pv["H"]; pv["menu-H"] = pv["H+G"]-pv["H"]; pv["T-H"] = pv["T"]-pv["H"]; print(pv.round(2).to_string())
        r2g = r2.pivot_table(index=["rho", "nbar"], columns="design", values="K"); print(r2g.round(0).to_string())
        print(r2.pivot_table(index=["rho", "nbar"], columns="design", values="sh_H").round(3).to_string())
    if os.path.exists("results_tariff_R4.csv"):
        r4 = pd.read_csv("results_tariff_R4.csv"); base = r4[r4.design == "none"].set_index(["param", "value"]).profit
        r4["gain"] = (r4.profit.values - base.reindex(pd.MultiIndex.from_frame(r4[["param", "value"]])).values)/2000.0
        print("== robustness of the two-part tariff comparison (rho = 20)"); print(r4.pivot_table(index=["param", "value"], columns="design", values="gain").round(2).to_string())
        print(r4[r4.design.isin(["T", "H+T", "G", "H+G"])].pivot_table(index=["param", "value"], columns="design", values=["q", "K", "F_G", "sh_G"]).round(2).to_string())
