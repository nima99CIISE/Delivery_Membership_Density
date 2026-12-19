import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from model_v1 import Params
from v0_identical_v2 import K_star, rho_star
P0 = Params()
rhos = np.logspace(-1, 2.5, 60)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
for h, c in zip([150, 250, 350, 500], ["#4e79a7", "#f28e2b", "#59a14f", "#e15759"]):
    n_p = max(1.0, min(P0.n_max(), np.sqrt(h*P0.theta/(2*P0.p_home))))      # pay-per-delivery shipments
    Ks = [min(P0.n_max(), max(n_p, K_star(Params(rho=r), h)[0])) for r in rhos]   # Prop. 1: K* = min{n_bar, max{n_p, k(rho)}}
    ax.plot(rhos, Ks, color=c, lw=2, label=f"$h$ = {h} \\$/item-yr")
ax.axhline(P0.n_max(), color="#888", ls="--", lw=1); ax.text(0.12, P0.n_max()-1.7, r"full splitting ($\bar n$ = 60)", fontsize=8, color="#555")
ax.set_xscale("log"); ax.set_xlabel(r"customer density $\rho$ (per km$^2$)"); ax.set_ylabel(r"optimal quota $K^*$ (home stops per year)")
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25)
ax = axes[1]
hs = np.linspace(300, 800, 200)
rs = [rho_star(h, P0) for h in hs]; rs = [np.nan if r is None else r for r in rs]
ax.plot(hs, rs, color="#4e79a7", lw=2); ax.fill_between(hs, rs, 1e3, color="#4e79a7", alpha=.12)
ax.text(600, 30, "unlimited plan optimal", fontsize=9, color="#4e79a7"); ax.text(400, 0.03, "finite quota optimal", fontsize=9, color="#e15759")
ax.set_yscale("log"); ax.set_ylim(1e-2, 1e3); ax.set_xlabel(r"impatience $h$ (\$ per item-year)"); ax.set_ylabel(r"threshold density $\rho^*(h)$")
ax.grid(alpha=.25, which="both")
plt.tight_layout(); plt.savefig("../figures/fig_identical.png", dpi=170); plt.savefig("../figures/fig_identical.pdf")
print([ (h, rho_star(h, P0)) for h in [350, 400, 500, 600]])
