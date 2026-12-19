"""
Model: heterogeneous customers, two delivery modes (home, locker), membership menu.

Customers (a continuum, mass N = rho * A):
  - consumption theta items per year (fixed across customers),
  - impatience / immediacy value h  [$ per item-year], heterogeneous (lognormal),
  - distance to nearest locker d [km], from the geometry of a square locker grid with density lam_L,
  - minimum shipment size m (so shipments n <= theta/m).
  Delivery-related annual cost of a customer who makes n shipments at unit shipment costs c_1 <= c_2 <= ...:
      h*theta/(2n) + sum of the n cheapest shipment costs + fee.

Plans offered by one retailer:
  - None: pay p_home per home delivery, p_pick per pickup (default p_pick = 0).
  - H   : fee F_H, unlimited free home deliveries (pickup also allowed at cost 0 to the firm side, never chosen if walking > 0).
  - G   : fee F_G, K free home deliveries, overage price p_o per further home delivery, credit r per pickup.

Retailer cost:
  - every shipment: c_pack (packing and sorting)
  - home stops S_H per year: C_H = S_H * c(delta), delta = S_H/(A T), c(delta) = c_pack + c_s + c_km k1/sqrt(delta) + (c_day + 2 c_km r)/Q(delta)
    (Daganzo-type continuous approximation with a vehicle-day term)
  - locker parcels S_P per year: (c_pack + c_L) per parcel, c_L paid to a shared locker operator; no fixed network cost for the retailer
  - optional fleet capacity: stops per day above cap*T are served at c_out per stop (congestion variant)
Emissions: e_van per home-route km + e_pack per shipment + e_L per locker parcel.
"""
import numpy as np
from dataclasses import dataclass, field
from scipy.optimize import minimize

@dataclass
class Params:
    A: float = 100.0        # km^2
    T: int = 300            # delivery days per year
    rho: float = 10.0       # potential customers per km^2
    theta: float = 60.0     # items per year
    m: float = 1.0          # minimum shipment size (items)
    h_med: float = 150.0    # median impatience [$ per item-year]
    h_sig: float = 0.8      # lognormal sigma of h
    lam_L: float = 0.5      # lockers per km^2
    omega: float = 6.0      # walking cost per km of distance to locker, per pickup (round trip, VOT/speed)
    pick_hassle: float = 2.5 # fixed inconvenience per pickup ($), independent of distance
    c_km: float = 1.0       # $ per van-km
    k1: float = 0.62        # continuous-approximation constant, calibrated on hybrid-genetic-search routes (Sec. 5.1); Clarke-Wright routes give 0.71
    c_pack: float = 1.2     # $ per shipment, packing and sorting, both modes
    c_s: float = 0.0        # $ home-stop-specific handling (driver time is in c_day/Q_eff)
    c_day: float = 250.0    # $ per vehicle-day (driver wage + van)
    H_day: float = 8.0      # route duration limit (hours)
    v_kmh: float = 30.0     # average speed (km/h)
    t_s: float = 0.05       # service time per home stop (hours)
    r_lh: float = 5.0       # average line-haul distance depot-to-zone (km), one way
    Q_cap: float = 160.0    # parcel capacity per vehicle-day (>= (H-2r/v)/t_s = 153.3 so Lemma 1 applies)
    c_L: float = 1.0        # $ per locker parcel paid to a shared locker operator (handling and replenishment)
    e_L: float = 0.10       # kg CO2e per locker parcel for replenishment (operator share)
    p_home: float = 7.0     # pay-per-delivery price for non-members
    p_pick: float = 0.0     # pickup price for non-members
    cap_per_day: float = np.inf   # fleet capacity in stops per day (congestion variant)
    c_out: float = 4.0      # $ per stop beyond capacity (outsourced)
    e_van: float = 0.25     # kg CO2e per van-km (diesel van, approx.)
    e_pack: float = 0.145   # kg CO2e packaging per shipment (Hu et al. 2024: 145 g)
    n_min: float = 1.0      # at least one shipment per year
    integer_vehicles: bool = False  # round vehicle-days up per delivery day (sensitivity)
    carbon_price: float = 0.0       # $ per kg CO2e charged to the retailer (policy experiment)
    q_ship: float = 0.0     # per-shipment friction borne by the customer on every shipment, any mode or plan ($; robustness)
    integer_n: bool = False # restrict the customer's shipment count to integers (robustness)
    n_h: int = 80           # grid points for h
    n_d: int = 48           # grid points for d

    def gam(self): return self.c_km*self.k1*np.sqrt(self.A*self.T)
    def N(self): return self.rho*self.A
    def n_max(self): return self.theta/self.m

_TG_CACHE = {}
def type_grid(P: Params):
    key = (P.h_med, P.h_sig, P.lam_L, P.n_h, P.n_d)
    if key in _TG_CACHE: return _TG_CACHE[key]
    out = _type_grid(P); _TG_CACHE[key] = out; return out

def _type_grid(P: Params):
    """Discretize (h, d). h: lognormal quantiles. d: Manhattan distance to the center of a square cell
    of side s = 1/sqrt(lam_L); d = |x|+|y| with x,y ~ U[-s/2, s/2]; density of d is triangular-like; use quantiles."""
    qs = (np.arange(P.n_h)+0.5)/P.n_h
    from scipy.stats import norm
    h = P.h_med*np.exp(P.h_sig*norm.ppf(qs))
    s = 1.0/np.sqrt(P.lam_L)
    # sample d by quantiles of |x|+|y|: simulate once with a fine grid
    u = (np.arange(400)+0.5)/400*s - s/2
    X, Y = np.meshgrid(u, u)
    dd = np.sort((np.abs(X)+np.abs(Y)).ravel())
    d = dd[((np.arange(P.n_d)+0.5)/P.n_d*len(dd)).astype(int)]
    H, D = np.meshgrid(h, d, indexing="ij")
    w = np.full(H.shape, 1.0/H.size)   # equal type mass
    return H.ravel(), D.ravel(), w.ravel()

def best_n(h, theta, n_max, cost_free_upto, c_free, c_marg, integer_n=False):
    """Customer with quota cost_free_upto shipments at unit cost c_free, then c_marg per shipment.
    Returns the cost-minimizing n in [1, n_max]; with integer_n the floor and ceiling of each candidate are compared. All arrays broadcast."""
    # within quota: use all K if c_free <= marginal holding benefit... holding benefit is decreasing in n;
    # decision: n = argmin h*theta/(2n) + piecewise cost. Candidates: interior in first segment, K, interior in second.
    n1 = np.sqrt(np.maximum(h*theta/(2*np.maximum(c_free, 1e-9)), 1e-12))
    n1 = np.minimum(n1, n_max)
    n2 = np.where(c_marg > 1e-9, np.sqrt(h*theta/(2*np.maximum(c_marg, 1e-9))), n_max)
    n2 = np.minimum(n2, n_max)
    K = cost_free_upto
    nA = np.minimum(n1, K)                  # stop inside quota
    nB = np.maximum(n2, K)                  # go beyond quota
    def tot(n):
        inq = np.minimum(n, K); out = np.maximum(n-K, 0)
        return h*theta/(2*np.maximum(n, 1e-9)) + c_free*inq + c_marg*out
    if integer_n:
        cands = [np.clip(f(x), 1.0, n_max) for x in (nA, nB) for f in (np.floor, np.ceil)]
        costs = np.stack([tot(c) for c in cands]); n = np.choose(np.argmin(costs, axis=0), cands)
        return np.maximum(n, 1.0)
    useB = tot(nB) < tot(nA)
    n = np.where(useB, nB, nA)
    return np.maximum(n, 1.0)

def customer_choice(P: Params, F_H, F_G, K, r, p_o, H, D):
    """Return plan index (0 none, 1 H, 2 G), n, n_home, n_pick per type."""
    th, nmax = P.theta, P.n_max(); q = P.q_ship; IN = P.integer_n
    walk = P.pick_hassle + P.omega*D
    # --- None: each shipment costs min(p_home, p_pick + walk)
    c_none = np.minimum(P.p_home, P.p_pick + walk)
    n_none = best_n(H, th, nmax, np.zeros_like(H), c_none + q, c_none + q, IN)
    home_none = (P.p_home <= P.p_pick + walk)
    U_none = -(H*th/(2*n_none) + (c_none + q)*n_none)
    # --- H: unlimited free home; pickup would cost walk > 0, never used
    n_H = np.full_like(H, nmax) if (q <= 0 and not IN) else best_n(H, th, nmax, np.zeros_like(H), q, q, IN)
    U_H = -(H*th/(2*n_H) + q*n_H) - F_H
    # --- G: K free home (cost 0) or pickup at cost (walk - r); beyond K: min(p_o, walk - r)
    c_pick = walk - r
    c_free = np.minimum(0.0, c_pick)          # if credit exceeds walking, pickup even inside quota
    c_marg = np.minimum(p_o, c_pick)
    Kv = np.where(c_pick < 0, 0.0, K)         # quota irrelevant when pickup is preferred to free home
    c_free_eff = np.where(c_pick < 0, c_pick, 0.0)
    n_G = best_n(H, th, nmax, np.where(c_pick < 0, nmax, K), c_free_eff + q, c_marg + q, IN)
    inq = np.minimum(n_G, np.where(c_pick < 0, nmax, K)); out = np.maximum(n_G - np.where(c_pick < 0, nmax, K), 0)
    pick_in = np.where(c_pick < 0, inq, 0.0)
    home_in = inq - pick_in
    pick_out = np.where(c_pick <= p_o, out, 0.0)
    home_out = out - pick_out
    U_G = -(H*th/(2*n_G) + (c_free_eff + q)*inq + (c_marg + q)*out) - F_G
    U = np.stack([U_none, U_H, U_G], axis=0)
    plan = np.argmax(U, axis=0)
    n = np.choose(plan, [n_none, n_H, n_G])
    n_home = np.choose(plan, [np.where(home_none, n_none, 0.0), n_H, home_in + home_out])
    n_pick = n - n_home
    pay_none = np.where(home_none, P.p_home*n_none, P.p_pick*n_none)
    pay = np.choose(plan, [pay_none, np.full_like(H, F_H), F_G + p_o*home_out - r*(pick_in + pick_out)])
    return plan, n, n_home, n_pick, pay, U

def stop_density(P: Params, S_H):
    return max(S_H, 1e-9)/(P.A*P.T)     # stops per km^2 per delivery day

def per_stop_cost(P: Params, delta):
    """Average cost per home stop at stop density delta (stops/km^2/day):
    handling + local travel (c_km*k1/sqrt(delta)) + vehicle-day cost spread over the stops one vehicle can serve
    within H_day given travel time per stop and line-haul (Daganzo-type continuous approximation)."""
    d_stop = P.k1/np.sqrt(delta)                       # km between consecutive stops
    t_stop = P.t_s + d_stop/P.v_kmh                    # hours per stop
    Q_eff = np.minimum(P.Q_cap, np.maximum((P.H_day - 2*P.r_lh/P.v_kmh)/t_stop, 1.0))
    return P.c_pack + P.c_s + P.c_km*d_stop + (P.c_day + P.c_km*2*P.r_lh)/Q_eff

def home_cost(P: Params, S_H):
    if S_H <= 0: return 0.0
    delta = stop_density(P, S_H)
    if P.integer_vehicles:
        d_stop = P.k1/np.sqrt(delta); t_stop = P.t_s + d_stop/P.v_kmh
        Q_eff = np.minimum(P.Q_cap, np.maximum((P.H_day - 2*P.r_lh/P.v_kmh)/t_stop, 1.0))
        veh_days = np.ceil(S_H/P.T/Q_eff)*P.T
        base = (P.c_pack + P.c_s)*S_H + P.c_km*d_stop*S_H + (P.c_day + P.c_km*2*P.r_lh)*veh_days
    else:
        base = S_H*per_stop_cost(P, delta)
    over = max(S_H - P.cap_per_day*P.T, 0.0)
    return base + P.c_out*over

def marginal_home_cost(P: Params, S_H, eps=1.0):
    return (home_cost(P, S_H+eps) - home_cost(P, max(S_H-eps, 0)))/(2*eps)

def home_km(P: Params, S_H):
    if S_H <= 0: return 0.0
    delta = stop_density(P, S_H); d_stop = P.k1/np.sqrt(delta)
    t_stop = P.t_s + d_stop/P.v_kmh
    Q_eff = np.minimum(P.Q_cap, np.maximum((P.H_day - 2*P.r_lh/P.v_kmh)/t_stop, 1.0))
    return S_H*d_stop + (S_H/Q_eff)*2*P.r_lh

def evaluate(P: Params, F_H, F_G, K, r, p_o=None, offer=("H", "G")):
    """Profit and outcomes for a menu. offer controls which plans exist (None always exists)."""
    if p_o is None: p_o = P.p_home
    H, D, w = type_grid(P)
    FH = F_H if "H" in offer else 1e9
    FG = F_G if "G" in offer else 1e9
    plan, n, n_home, n_pick, pay, U = customer_choice(P, FH, FG, K, r, p_o, H, D)
    N = P.N()
    S_H = N*np.sum(w*n_home); S_P = N*np.sum(w*n_pick); S = S_H + S_P
    revenue = N*np.sum(w*pay)
    C_H = home_cost(P, S_H)
    C_L = (P.c_pack + P.c_L)*S_P
    km_home = home_km(P, S_H)
    emis = P.e_van*km_home + P.e_pack*S + P.e_L*S_P
    profit = revenue - C_H - C_L - P.carbon_price*emis
    cs = float(N*np.sum(w*np.max(U, axis=0)))   # customers' delivery-related surplus (negative of cost), relative
    shares = [float(np.sum(w*(plan == k))) for k in range(3)]
    return dict(profit=profit, revenue=revenue, C_H=C_H, C_L=C_L, S_H=S_H, S_P=S_P, S=S,
                shares=shares, emis=emis, km_home=km_home, cs=cs,
                MC_H=marginal_home_cost(P, S_H), AC_H=(C_H/S_H if S_H > 0 else np.nan), delta=stop_density(P, S_H), n_mean=float(np.sum(w*n)))

def optimize_menu(P: Params, offer=("H", "G"), K_grid=None, r_grid=None, verbose=False):
    """Coarse grid over (K, r) with inner Nelder-Mead over fees; returns best dict."""
    if K_grid is None: K_grid = np.array([2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60])
    if r_grid is None: r_grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    best = None
    def fee_obj(x, K, r):
        return -evaluate(P, x[0], x[1], K, r, offer=offer)["profit"]
    for K in (K_grid if "G" in offer else [P.n_max()]):
        for r in (r_grid if "G" in offer else [0.0]):
            # multi-start Nelder-Mead on fees
            cand = []
            for x0 in ([60, 20], [150, 50]):
                res = minimize(fee_obj, x0, args=(K, r), method="Nelder-Mead",
                               options=dict(xatol=0.5, fatol=1.0, maxiter=200))
                cand.append((res.fun, res.x))
            f, x = min(cand, key=lambda t: t[0])
            out = evaluate(P, x[0], x[1], K, r, offer=offer); out.update(F_H=x[0], F_G=x[1], K=K, r=r)
            if best is None or out["profit"] > best["profit"]: best = out
            if verbose: print(K, r, round(-f, 1), np.round(x, 1))
    return best

if __name__ == "__main__":
    P = Params(rho=10.0)
    for offer in [("H",), ("G",), ("H", "G")]:
        b = optimize_menu(P, offer=offer)
        print(offer, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in b.items() if k in
                      ("profit", "F_H", "F_G", "K", "r", "shares", "S_H", "S_P", "emis", "MC_H", "n_mean")})


def optimize_menu_refined(P: Params, offer=("H", "G"), K_grid=None, r_grid=None, integer_vehicles=False):
    """Coarse grid over (K, r) with Nelder-Mead over fees, then a joint Nelder-Mead refinement over
    (F_H, F_G, K, r) from the best grid point. K is continuous in the refinement (fractional quotas are
    read as expected quotas); r is clipped at 0."""
    if K_grid is None: K_grid = np.arange(4, 61, 4)
    if r_grid is None: r_grid = np.array([0.0, 0.5, 1.0, 2.0])
    r_grid = np.array([r for r in r_grid if r <= P.pick_hassle + 1e-12])      # credit-grid points above kappa are discarded
    P_eval = P
    def ev(FH, FG, K, r):
        return evaluate(P_eval, FH, FG, K, r, offer=offer)
    best = None
    for K in (K_grid if "G" in offer else [P.n_max()]):
        for r in (r_grid if "G" in offer else [0.0]):
            cand = []
            for x0 in ([60, 20], [150, 60]):
                res = minimize(lambda x: -ev(x[0], x[1], K, r)["profit"], x0, method="Nelder-Mead",
                               options=dict(xatol=0.5, fatol=1.0, maxiter=150))
                cand.append((res.fun, res.x))
            f, x = min(cand, key=lambda t: t[0])
            if best is None or -f > best[0]: best = (-f, x[0], x[1], K, r)
    _, FH, FG, K, r = best
    if "G" in offer:
        def obj(z):
            Kz = float(np.clip(z[2], 1.0, P.n_max())); rz = float(np.clip(z[3], 0.0, P.pick_hassle))
            return -ev(z[0], z[1], Kz, rz)["profit"]
        res = minimize(obj, [FH, FG, K, r], method="Nelder-Mead",
                       options=dict(xatol=0.2, fatol=0.5, maxiter=600, initial_simplex=[[FH, FG, K, r], [FH+15, FG, K, r], [FH, FG+15, K, r], [FH, FG, K+4, r], [FH, FG, K, r+0.5]]))
        FH, FG = res.x[0], res.x[1]; K = float(np.clip(res.x[2], 1.0, P.n_max())); r = float(np.clip(res.x[3], 0.0, P.pick_hassle))
        # integer quota: re-optimize fees at floor and ceil of K, keep the better
        cands = []
        for Ki in sorted({int(np.floor(K)), int(np.ceil(K))}):
            Ki = int(np.clip(Ki, 1, P.n_max()))
            res2 = minimize(lambda x: -ev(x[0], x[1], Ki, r)["profit"], [FH, FG], method="Nelder-Mead", options=dict(xatol=0.2, fatol=0.5, maxiter=200))
            cands.append((-res2.fun, res2.x[0], res2.x[1], Ki))
        _, FH, FG, K = max(cands, key=lambda t: t[0])
    out = ev(FH, FG, K, r); out.update(F_H=FH, F_G=FG, K=K, r=r)
    return out


def optimize_menu_exhaustive(P: Params, offer=("H", "G"), K_values=None, r_values=None, starts=None, return_surface=False):
    """Exhaustive search over the discrete design grid (K, r) with multistart Nelder-Mead over the fees at every point,
    warm-started from the neighboring quota. Used for the main results and as a check on optimize_menu_refined."""
    if K_values is None: K_values = list(range(1, int(P.n_max())+1))
    if r_values is None: r_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    r_values = [r for r in r_values if r <= P.pick_hassle + 1e-12]
    if starts is None: starts = [[60.0, 20.0], [150.0, 60.0], [300.0, 160.0]]
    if "G" not in offer:
        K_values, r_values = [P.n_max()], [0.0]
    def fee_opt(K, r, x0s):
        # one-plan menus have a single fee: optimize it in one dimension (the other fee is irrelevant and kept at its start value)
        best = None
        for x0 in x0s:
            if "H" in offer and "G" in offer:
                res = minimize(lambda x: -evaluate(P, x[0], x[1], K, r, offer=offer)["profit"], x0, method="Nelder-Mead",
                               options=dict(xatol=0.2, fatol=0.3, maxiter=250)); FH, FG = float(res.x[0]), float(res.x[1])
            elif "H" in offer:
                res = minimize(lambda x: -evaluate(P, x[0], x0[1], K, r, offer=offer)["profit"], [x0[0]], method="Nelder-Mead",
                               options=dict(xatol=0.2, fatol=0.3, maxiter=250)); FH, FG = float(res.x[0]), x0[1]
            else:
                res = minimize(lambda x: -evaluate(P, x0[0], x[0], K, r, offer=offer)["profit"], [x0[1]], method="Nelder-Mead",
                               options=dict(xatol=0.2, fatol=0.3, maxiter=250)); FH, FG = x0[0], float(res.x[0])
            if best is None or -res.fun > best[0]: best = (-res.fun, FH, FG)
        return best
    surface = []; best = None; warm = {r: None for r in r_values}
    for K in K_values:
        for r in r_values:
            x0s = list(starts) if warm[r] is None else [list(warm[r])] + [starts[1], starts[2]]
            prof, FH, FG = fee_opt(K, r, x0s); warm[r] = (FH, FG)
            surface.append((K, r, prof, FH, FG))
            if best is None or prof > best[0]: best = (prof, FH, FG, K, r)
    prof, FH, FG, K, r = best
    out = evaluate(P, FH, FG, K, r, offer=offer); out.update(F_H=FH, F_G=FG, K=K, r=r)
    if return_surface: out["surface"] = surface
    return out


def optimize_menu_integer(P: Params, offer=("H", "G")):
    """Robust search for the integer-vehicle variant, whose objective is jagged in the fees (a small fee change can add or
    remove a vehicle-day). Dense grid over the fees (and the quota), then Nelder-Mead polishing from the three best grid points;
    the polished result is kept only if it improves on the grid. Credit fixed at r = 0 (optimal in every fractional case)."""
    Kmax = int(P.n_max())
    FH_grid = np.arange(60.0, 601.0, 5.0); FG_grid = np.arange(40.0, 321.0, 5.0)
    K_grid = list(range(12, Kmax+1, 2)) if Kmax > 12 else list(range(1, Kmax+1))
    cands = []
    if offer == ("H",):
        for FH in FH_grid: cands.append((evaluate(P, FH, 1e9, Kmax, 0.0, offer=offer)["profit"], FH, 1e9, Kmax))
    elif offer == ("G",):
        for K in K_grid:
            for FG in FG_grid: cands.append((evaluate(P, 1e9, FG, K, 0.0, offer=offer)["profit"], 1e9, FG, K))
    else:
        for K in K_grid:
            for FH in FH_grid[::2]:
                for FG in FG_grid[::2]: cands.append((evaluate(P, FH, FG, K, 0.0, offer=offer)["profit"], FH, FG, K))
    cands.sort(key=lambda t: -t[0]); best = cands[0]
    for prof, FH, FG, K in cands[:3]:
        if offer == ("H",):
            res = minimize(lambda x: -evaluate(P, x[0], 1e9, K, 0.0, offer=offer)["profit"], [FH], method="Nelder-Mead", options=dict(xatol=0.1, fatol=0.5, maxiter=100))
            c = (-res.fun, float(res.x[0]), 1e9, K)
        elif offer == ("G",):
            res = minimize(lambda x: -evaluate(P, 1e9, x[0], K, 0.0, offer=offer)["profit"], [FG], method="Nelder-Mead", options=dict(xatol=0.1, fatol=0.5, maxiter=100))
            c = (-res.fun, 1e9, float(res.x[0]), K)
        else:
            for Ki in {K-1, K, K+1}:
                if 1 <= Ki <= Kmax:
                    res = minimize(lambda x: -evaluate(P, x[0], x[1], Ki, 0.0, offer=offer)["profit"], [FH, FG], method="Nelder-Mead", options=dict(xatol=0.1, fatol=0.5, maxiter=200))
                    c = (-res.fun, float(res.x[0]), float(res.x[1]), Ki)
                    if c[0] > best[0]: best = c
            continue
        if c[0] > best[0]: best = c
    prof, FH, FG, K = best
    out = evaluate(P, FH, FG, K, 0.0, offer=offer); out.update(F_H=FH if FH < 1e8 else np.nan, F_G=FG if FG < 1e8 else np.nan, K=K, r=0.0)
    return out


def optimize_fees_grid(P: Params, K, r, offer, n_keep=2, FH_grid=None, FG_grid=None, polish_starts=()):
    """Fee subproblem for fixed (K, r): deterministic coarse grid over the fees, then Nelder-Mead polishing from the n_keep best
    grid points and from any extra starts supplied (e.g. the neighboring quota's fees or the heuristic solution). Returns
    (profit, F_H, F_G). One-plan menus use a one-dimensional grid and search."""
    if FH_grid is None: FH_grid = np.arange(80.0, 481.0, 40.0)
    if FG_grid is None: FG_grid = np.arange(40.0, 301.0, 30.0)
    two = "H" in offer and "G" in offer
    cands = []
    if two:
        for FH in FH_grid:
            for FG in FG_grid: cands.append((evaluate(P, FH, FG, K, r, offer=offer)["profit"], FH, FG))
    elif "H" in offer:
        for FH in np.arange(60.0, 601.0, 10.0): cands.append((evaluate(P, FH, 1e9, K, r, offer=offer)["profit"], FH, 1e9))
    else:
        for FG in np.arange(30.0, 401.0, 10.0): cands.append((evaluate(P, 1e9, FG, K, r, offer=offer)["profit"], 1e9, FG))
    cands.sort(key=lambda t: -t[0]); best = cands[0]
    starts = [(c[1], c[2]) for c in cands[:n_keep]] + [tuple(s) for s in polish_starts]
    for FH0, FG0 in starts:
        if two:
            res = minimize(lambda x: -evaluate(P, x[0], x[1], K, r, offer=offer)["profit"], [FH0, FG0], method="Nelder-Mead",
                           options=dict(xatol=0.2, fatol=0.3, maxiter=200)); c = (-res.fun, float(res.x[0]), float(res.x[1]))
        elif "H" in offer:
            res = minimize(lambda x: -evaluate(P, x[0], 1e9, K, r, offer=offer)["profit"], [FH0], method="Nelder-Mead",
                           options=dict(xatol=0.2, fatol=0.3, maxiter=150)); c = (-res.fun, float(res.x[0]), 1e9)
        else:
            res = minimize(lambda x: -evaluate(P, 1e9, x[0], K, r, offer=offer)["profit"], [FG0], method="Nelder-Mead",
                           options=dict(xatol=0.2, fatol=0.3, maxiter=150)); c = (-res.fun, 1e9, float(res.x[0]))
        if c[0] > best[0]: best = c
    return best


def optimize_menu_full(P: Params, offer=("H", "G"), K_values=None, r_values=None, return_surface=False, seed_with_heuristic=True):
    """Full (K, r)-grid procedure: every integer quota and every credit on the grid; at each point the fee subproblem is solved
    by optimize_fees_grid (deterministic fee grid + multistart polishing, warm-started from the neighboring quota). The
    structured heuristic's solution is added as a polishing start at its own (K, r), so the result is never worse than the
    heuristic. Used for the main results (E1, E4, E5, E6)."""
    if K_values is None: K_values = list(range(1, int(P.n_max())+1))
    if r_values is None: r_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    r_values = [r for r in r_values if r <= P.pick_hassle + 1e-12]           # credit-grid points above kappa are discarded
    if "G" not in offer: K_values, r_values = [P.n_max()], [0.0]
    heur = optimize_menu_refined(P, offer=offer) if seed_with_heuristic else None
    surface = []; best = None; warm = {r: None for r in r_values}
    for K in K_values:
        for r in r_values:
            extra = [] if warm[r] is None else [warm[r]]
            if heur is not None and "G" not in offer:      # single fee: seed with the heuristic's fee as well
                extra.append((heur["F_H"] if np.isfinite(heur["F_H"]) else 1e9, 1e9))
            if heur is not None and "G" in offer and int(round(heur["K"])) == K and abs(heur["r"]-r) < 1e-9:
                extra.append((heur["F_H"] if np.isfinite(heur["F_H"]) else 1e9, heur["F_G"] if np.isfinite(heur["F_G"]) else 1e9))
            prof, FH, FG = optimize_fees_grid(P, K, r, offer, polish_starts=extra); warm[r] = (FH, FG)
            surface.append((K, r, prof, FH, FG))
            if best is None or prof > best[0]: best = (prof, FH, FG, K, r)
    prof, FH, FG, K, r = best
    if heur is not None and heur["profit"] > prof:      # heuristic's (K, r) off the grid (e.g. r not on the grid), or a better single fee: keep the better
        prof, FH, FG, K, r = heur["profit"], heur["F_H"], heur["F_G"], heur["K"], heur["r"]
    out = evaluate(P, FH, FG, K, r, offer=offer); out.update(F_H=FH if FH < 1e8 else np.nan, F_G=FG if FG < 1e8 else np.nan, K=K, r=r)
    if heur is not None: out["profit_heuristic"] = heur["profit"]; out["K_heuristic"] = heur["K"]
    if return_surface: out["surface"] = surface
    return out
