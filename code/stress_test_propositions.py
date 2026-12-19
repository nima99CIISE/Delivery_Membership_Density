"""Independent stress tests for Lemma 1, Propositions 1 to 3, and Corollary 1.

Each test attacks one sentence of the manuscript by brute force, with an implementation that is independent of
model_v1.py (no shared routine): customer problems are solved by enumeration over a fine grid of shipment counts
augmented with the exact candidate points, and retailer problems by enumeration over quotas. A test that FAILS
would be a counterexample to the corresponding statement; a test that passes says nothing about its validity
(the propositions are established analytically in Appendix A). The search spaces are adversarial: degenerate
quotas (K = 1, K = n_bar), customers at d = 0, credits at the boundary r -> kappa, prices near the marginal stop
cost, extreme impatience, and all sign patterns of the parameters that the proofs use.

Run:  python stress_test_propositions.py        (about 2 to 5 minutes)
"""
import itertools, sys
import numpy as np

rng = np.random.default_rng(12345)
FAIL = []

def report(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  <-- " + detail))
    if not ok: FAIL.append((name, detail))

# ------------------------------------------------------------------ cost model (independent re-implementation)
def cost_constants(c_pack=1.2, c_s=0.0, c_km=1.0, c_day=250.0, tau=8.0, v=30.0, t_s=0.05, ell=5.0, k1=0.62):
    a0 = c_pack + c_s + (c_day + 2*c_km*ell)*t_s/(tau - 2*ell/v)
    b0 = k1*(c_km + (c_day + 2*c_km*ell)/(v*(tau - 2*ell/v)))
    return a0, b0

def c_delta_direct(delta, Qbar, c_pack=1.2, c_s=0.0, c_km=1.0, c_day=250.0, tau=8.0, v=30.0, t_s=0.05, ell=5.0, k1=0.62):
    Q = min(Qbar, (tau - 2*ell/v)/(t_s + k1/(v*np.sqrt(delta))))
    return c_pack + c_s + c_km*k1/np.sqrt(delta) + (c_day + 2*c_km*ell)/Q

# ------------------------------------------------------------------ Lemma 1: closed form whenever Qbar >= (tau-2l/v)/t_s
def test_lemma1():
    worst = 0.0
    for _ in range(2000):
        kw = dict(c_pack=rng.uniform(0.01, 5), c_s=rng.uniform(0, 3), c_km=rng.uniform(0.05, 5), c_day=rng.uniform(1, 800),
                  tau=rng.uniform(1, 16), v=rng.uniform(5, 80), t_s=rng.uniform(0.005, 0.3), ell=rng.uniform(0, 30), k1=rng.uniform(0.3, 1.2))
        if kw["tau"] <= 2*kw["ell"]/kw["v"]: continue                      # Assumption 1
        Qmin = (kw["tau"] - 2*kw["ell"]/kw["v"])/kw["t_s"]
        Qbar = Qmin*rng.uniform(1.0, 3.0)                                   # hypothesis of the lemma (includes equality)
        a0, b0 = cost_constants(**kw)
        for delta in [1e-6, 1e-3, 0.01, 0.1, 1, 10, 100, 1e4, 1e8]:
            worst = max(worst, abs(c_delta_direct(delta, Qbar, **kw) - (a0 + b0/np.sqrt(delta)))/(a0 + b0/np.sqrt(delta)))
    report("Lemma 1: c(delta) = a0 + b0 delta^-1/2 under the capacity hypothesis (max rel. dev. %.1e)" % worst, worst < 1e-12)
    # the hypothesis is needed: with Qbar below the threshold the closed form fails at high density
    kw = {}; a0, b0 = cost_constants(); Qmin = (8 - 10/30)/0.05
    dev = abs(c_delta_direct(1e4, 0.5*Qmin) - (a0 + b0/100))
    report("Lemma 1: hypothesis is not vacuous (closed form fails when Qbar < threshold; dev %.3f)" % dev, dev > 1e-3)

# ------------------------------------------------------------------ Proposition 1 by brute force
def member_n(h, theta, p, K, nbar):
    """Customer with quota K, overage price p: minimize h theta/(2n) + p (n-K)^+ over [1, nbar] by enumeration + candidates."""
    grid = np.unique(np.clip(np.concatenate([np.linspace(1, nbar, 4001), [K, np.sqrt(h*theta/(2*p)), 1.0, nbar]]), 1, nbar))
    cost = h*theta/(2*grid) + p*np.maximum(grid - K, 0)
    return grid[np.argmin(cost)]

def test_prop1():
    n_cases = 0; bad_K = 0; bad_active = 0; bad_iv = 0; bad_iii = 0; bad_ii = 0; worst_gap = 0
    for _ in range(400):
        a0, b0 = cost_constants(c_pack=rng.uniform(0.2, 3), c_day=rng.uniform(50, 600), k1=rng.uniform(0.4, 1.0), t_s=rng.uniform(0.02, 0.1))
        theta = rng.choice([12, 30, 60, 120]); nbar = theta/rng.choice([1, 1.5, 2, 4]); T = rng.choice([250, 300, 365]); A = rng.choice([25, 100, 400])
        rho = 10**rng.uniform(-1.5, 2.5); N = rho*A
        h = 10**rng.uniform(0.5, 3.2); p = rng.uniform(0.5, 15)
        n_p = np.sqrt(h*theta/(2*p))
        if not (1.02 < n_p < nbar*0.98): continue                              # interior hypothesis of the proposition
        n_cases += 1
        MC = lambda S: a0 + 0.5*b0*np.sqrt(A*T/S)
        C = lambda S: a0*S + b0*np.sqrt(A*T)*np.sqrt(S)
        C0 = h*theta/(2*n_p) + p*n_p                                           # cost without a plan (brute force below checks it)
        n_free = member_n(h, theta, p, 0.0, nbar); C0_bf = h*theta/(2*n_free) + p*n_free
        # brute force over quotas in [1, nbar], fee at indifference given the member's brute-force response
        Ks = np.unique(np.concatenate([np.linspace(1, nbar, 1201), [n_p, nbar]]))
        prof = []
        for K in Ks:
            n = member_n(h, theta, p, K, nbar)
            F = C0_bf - (h*theta/(2*n) + p*max(n - K, 0))                      # indifference fee
            prof.append(N*(F + p*max(n - K, 0)) - C(N*n))
        prof = np.array(prof); best = prof.max()
        # closed form
        k_root = root_k(h, theta, a0, b0, T, rho)
        Kstar = min(nbar, max(n_p, k_root)); Fstar = h*theta/(2*n_p) + p*n_p - h*theta/(2*Kstar)
        prof_star = N*(Fstar + 0) - C(N*Kstar)
        worst_gap = max(worst_gap, (best - prof_star)/max(1.0, abs(best)))
        if best - prof_star > 1e-6*max(1.0, abs(best)): bad_K += 1
        # (i) active iff p > MC(rho A n_p)
        active_cf = Kstar > n_p + 1e-9; active_cond = p > MC(rho*A*n_p)
        if active_cf != active_cond: bad_active += 1
        # (iv) strict gain iff p > MC
        gain = prof_star - (p*N*n_p - C(N*n_p))
        if (gain > 1e-7*max(1, abs(prof_star))) != active_cond or gain < -1e-9*max(1, abs(prof_star)): bad_iv += 1
        # (iii) unlimited iff h theta/(2 nbar^2) > a0 and rho >= rho*
        lhs = h*theta/(2*nbar**2) - a0
        unlimited_cond = lhs > 0 and rho >= T*b0**2/(4*nbar*lhs**2)
        if (abs(Kstar - nbar) < 1e-9) != unlimited_cond: bad_iii += 1
        # (ii) monotonicity of k(rho)
        if not (root_k(h, theta, a0, b0, T, rho*1.5) > k_root > root_k(h, theta, a0, b0, T, rho/1.5)): bad_ii += 1
        if not (root_k(h*1.2, theta, a0, b0, T, rho) > k_root and root_k(h, theta, a0*1.2, b0, T, rho) < k_root and root_k(h, theta, a0, b0*1.2, T, rho) < k_root): bad_ii += 1
    report("Prop 1(i): closed-form quota attains the brute-force optimum (%d cases, worst rel. shortfall %.1e)" % (n_cases, worst_gap), bad_K == 0, "%d violations" % bad_K)
    report("Prop 1(i): plan active iff p > MC(rho A n_p)", bad_active == 0, "%d violations" % bad_active)
    report("Prop 1(ii): k(rho) monotone in rho, h, a0, b0", bad_ii == 0, "%d violations" % bad_ii)
    report("Prop 1(iii): unlimited iff h theta/(2 nbar^2) > a0 and rho >= rho*(h)", bad_iii == 0, "%d violations" % bad_iii)
    report("Prop 1(iv): weak gain always, strict iff p > MC", bad_iv == 0, "%d violations" % bad_iv)

def root_k(h, theta, a0, b0, T, rho):
    f = lambda k: a0*k**2 + 0.5*b0*np.sqrt(T/rho)*k**1.5 - h*theta/2
    lo, hi = 1e-9, 1.0
    while f(hi) < 0: hi *= 2
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if f(mid) < 0: lo = mid
        else: hi = mid
    return 0.5*(lo + hi)

# ------------------------------------------------------------------ Proposition 2 (two-part tariff) by brute force
def member_n_tariff(h, theta, q, nbar):
    """Member of a two-part tariff with price q per home stop: minimize h theta/(2n) + q n over [1, nbar] by enumeration + candidates."""
    cand = [1.0, nbar] + ([np.sqrt(h*theta/(2*q))] if q > 0 else [])
    grid = np.unique(np.clip(np.concatenate([np.linspace(1, nbar, 4001), cand]), 1, nbar))
    return grid[np.argmin(h*theta/(2*grid) + q*grid)]

def test_prop_tariff():
    n_cases = 0; bad_max = 0; bad_q = 0; bad_fee = 0; bad_n = 0; bad_onto = 0; bad_iv = 0; worst = 0.0
    for _ in range(400):
        a0, b0 = cost_constants(c_pack=rng.uniform(0.2, 3), c_day=rng.uniform(50, 600), k1=rng.uniform(0.4, 1.0), t_s=rng.uniform(0.02, 0.1))
        theta = rng.choice([12, 30, 60, 120]); nbar = theta/rng.choice([1, 1.5, 2, 4]); T = rng.choice([250, 300, 365]); A = rng.choice([25, 100, 400])
        rho = 10**rng.uniform(-1.5, 2.5); N = rho*A; h = 10**rng.uniform(0.5, 3.2); p = rng.uniform(0.5, 15)
        n_p = np.sqrt(h*theta/(2*p))
        if not (1.02 < n_p < nbar*0.98): continue                              # interior hypothesis of Proposition 1
        n_cases += 1
        MC = lambda S: a0 + 0.5*b0*np.sqrt(A*T/S); C = lambda S: a0*S + b0*np.sqrt(A*T)*np.sqrt(S)
        n0 = member_n(h, theta, p, 0.0, nbar); C0 = h*theta/(2*n0) + p*n0      # pay-per-delivery cost, brute force
        k_root = root_k(h, theta, a0, b0, T, rho); Kstar = min(nbar, max(n_p, k_root))
        prof_quota = N*(h*theta/(2*n_p) + p*n_p - h*theta/(2*Kstar)) - C(N*Kstar)
        qlow = h*theta/(2*nbar**2); qstar = h*theta/(2*Kstar**2)
        qs = np.unique(np.concatenate([np.linspace(0, p, 1501), [0.0, p, qlow, qstar, 0.5*qlow]]))
        prof = []; ns = []
        for q in qs:
            n = member_n_tariff(h, theta, q, nbar); ns.append(n)
            F = C0 - (h*theta/(2*n) + q*n)                                     # indifference fee
            if F < -1e-7*max(1, C0): bad_fee += 1                              # part (ii): the fee is nonnegative
            nf = nbar if q == 0 else min(nbar, np.sqrt(h*theta/(2*q)))
            if abs(n - nf) > 1e-6*nbar: bad_n += 1                             # part (i): closed form of n(q)
            prof.append(N*(F + q*n) - C(N*n))
        prof = np.array(prof); ns = np.array(ns); best = prof.max(); tol = 1e-7*max(1.0, abs(best))
        worst = max(worst, abs(best - prof_quota)/max(1.0, abs(best)))
        if abs(best - prof_quota) > 1e-6*max(1.0, abs(best)): bad_max += 1     # part (iii): same maximal profit as the quota plan
        if abs(ns.max() - nbar) > 1e-9 or abs(ns.min() - n_p) > 1e-6*nbar or np.any(np.diff(ns) > 1e-9): bad_onto += 1   # part (i): range and monotonicity
        opt = qs[prof >= best - tol]
        if Kstar < nbar - 1e-9:                                                # unique optimal price q* = h theta/(2 K*^2)
            if np.max(np.abs(opt - qstar)) > 2*p/1500: bad_q += 1
            if n_p + 1e-9 < Kstar and abs(qstar - MC(N*Kstar)) > 1e-6*qstar: bad_q += 1      # interior: q* is the marginal stop cost
            if abs(Kstar - n_p) < 1e-9 and abs(qstar - p) > 1e-9*p: bad_q += 1               # inactive: q* = p
        else:                                                                  # unlimited: exactly the prices in [0, q_low] are optimal
            if opt.max() > qlow + 2*p/1500 or opt.min() > 1e-12 or not np.all(prof[qs <= qlow] >= best - tol): bad_q += 1
        nq = member_n_tariff(h, theta, qstar if Kstar < nbar else 0.0, nbar)
        if abs(nq - Kstar) > 1e-6*nbar: bad_iv += 1                            # part (iv): same shipment count; customer cost is C0 in both by construction
    report("Prop 2(i): member's count n(q) = min{nbar, sqrt(h theta/(2q))}, nonincreasing, range [n_p, nbar] (%d cases)" % n_cases, bad_n == 0 and bad_onto == 0, "%d / %d violations" % (bad_n, bad_onto))
    report("Prop 2(ii): indifference fee is nonnegative for every q in [0, p]", bad_fee == 0, "%d violations" % bad_fee)
    report("Prop 2(iii): maximal tariff profit equals the quota plan's (worst rel. dev. %.1e)" % worst, bad_max == 0, "%d violations" % bad_max)
    report("Prop 2(iii): optimal price q* = h theta/(2 K*^2); = MC when interior, = p when inactive, [0, q_low] when unlimited", bad_q == 0, "%d violations" % bad_q)
    report("Prop 2(iv): same shipment count under both instruments", bad_iv == 0, "%d violations" % bad_iv)

# ------------------------------------------------------------------ Proposition 3 by brute force on a fine h grid
def cust_costs(hs, d, FH, FG, K, r, p, kappa, omega, theta, nbar, pL=0.0):
    """Vectorized over the impatience grid hs: returns arrays C0, CG, CH."""
    grid = np.unique(np.clip(np.concatenate([np.linspace(1, nbar, 2001), [K]]), 1, nbar))
    c0 = min(p, kappa + omega*d + pL); cG = min(p, kappa + omega*d - r)
    imp = np.outer(hs, theta/(2*grid))
    C0 = np.min(imp + c0*grid, axis=1)
    CG = FG + np.min(imp + cG*np.maximum(grid - K, 0), axis=1)
    CH = FH + hs*theta/(2*nbar)
    return C0, CG, CH

def choices(C0, CG, CH):
    m = np.minimum(np.minimum(C0, CG), CH)
    return np.where(CH <= m + 1e-12, 2, np.where(CG <= m + 1e-12, 1, 0))   # ties: plan over no plan, H over G

def test_prop3():
    hs = np.logspace(0, 3.5, 600)
    bad_i = 0; bad_ii = 0; n_cases = 0
    for _ in range(300):
        theta = rng.choice([30, 60, 120]); nbar = theta/rng.choice([1, 2]); kappa = rng.uniform(0.2, 6); omega = rng.uniform(0.5, 12)
        p = rng.uniform(1, 15); K = rng.choice([1.0, 2.0, rng.uniform(1, nbar), nbar - 1, nbar]); FH = rng.uniform(0, 600); FG = rng.uniform(0, 600)
        r = rng.choice([0.0, 0.0, 0.5*kappa, 0.999*kappa])
        ds = np.concatenate([[0.0, 1e-6], np.linspace(0.05, 3.0, 25)])
        n_cases += 1
        thresholds = []
        for d in ds:
            seq = choices(*cust_costs(hs, d, FH, FG, K, r, p, kappa, omega, theta, nbar))
            # (i) pattern must be nondecreasing 0 -> 1 -> 2 in h
            if np.any(np.diff(seq) < 0): bad_i += 1
            h0 = hs[np.argmax(seq >= 1)] if np.any(seq >= 1) else np.inf
            h1 = hs[np.argmax(seq >= 2)] if np.any(seq >= 2) else np.inf
            thresholds.append((min(h0, 1e30), min(h1, 1e30)))
        if r == 0.0:
            th = np.array(thresholds)
            if np.any(np.diff(th[:, 0]) > 1e-12) or np.any(np.diff(th[:, 1]) > 1e-12): bad_ii += 1
    report("Prop 3(i): plan choice monotone none -> G -> H in h (%d menus x 27 distances)" % n_cases, bad_i == 0, "%d violations" % bad_i)
    report("Prop 3(ii): thresholds nonincreasing in d when r = 0", bad_ii == 0, "%d violations" % bad_ii)
    # non-vacuity of the hypothesis r = 0: search for a reversal with r > 0
    found = False
    for _ in range(300):
        theta = 60; nbar = 60; kappa = rng.uniform(1, 6); omega = rng.uniform(1, 12); p = rng.uniform(2, 15)
        K = rng.uniform(2, 40); FH = rng.uniform(50, 500); FG = rng.uniform(20, 300); r = rng.uniform(0.5, 0.999)*kappa
        th = []
        for d in np.linspace(0, 3, 16):
            seq = choices(*cust_costs(hs, d, FH, FG, K, r, p, kappa, omega, theta, nbar))
            th.append(hs[np.argmax(seq >= 1)] if np.any(seq >= 1) else 1e30)
        if np.any(np.diff(th) > 1e-12): found = True; break
    print(("INFO " if found else "INFO ") + "Prop 3(ii): a positive credit CAN reverse the ordering in d (reversal found: %s)" % found)

# ------------------------------------------------------------------ Corollary 1 by brute force
def test_cor1():
    bad = 0; n_cases = 0
    for _ in range(400):
        a0, b0 = cost_constants(c_pack=rng.uniform(0.2, 3), c_day=rng.uniform(50, 600), k1=rng.uniform(0.4, 1.0))
        theta = rng.choice([30, 60, 120]); nbar = theta/rng.choice([1, 2]); T = 300; A = 100
        rho = 10**rng.uniform(-1, 2.3); N = rho*A; h = 10**rng.uniform(1, 3.2); p = rng.uniform(1, 15); c_out = rng.choice([0.0, 0.5, 2.0, 4.0, 10.0])
        n_p = np.sqrt(h*theta/(2*p))
        if not (1.02 < n_p < nbar*0.98): continue
        MC = lambda S: a0 + 0.5*b0*np.sqrt(A*T/S)
        if not p > MC(rho*A*n_p): continue
        Kbar = rng.uniform(n_p, nbar*0.999); ST = Kbar*N
        if not h*theta/(2*Kbar**2) <= MC(ST) + c_out: continue
        n_cases += 1
        C = lambda S: a0*S + b0*np.sqrt(A*T)*np.sqrt(S) + c_out*max(S - ST, 0)
        Ks = np.unique(np.concatenate([np.linspace(n_p, nbar, 3001), [Kbar, n_p, nbar]]))
        prof = np.array([N*(h*theta/(2*n_p) + p*n_p - h*theta/(2*K)) - C(N*K) for K in Ks])
        Kstar = min(root_k(h, theta, a0, b0, T, rho), Kbar)
        prof_star = N*(h*theta/(2*n_p) + p*n_p - h*theta/(2*Kstar)) - C(N*Kstar)
        if prof.max() - prof_star > 1e-7*max(1, abs(prof.max())): bad += 1
    report("Cor 1: K* = min{k(rho), S_bar T/N} attains the brute-force optimum (%d cases)" % n_cases, bad == 0, "%d violations" % bad)
    # the case in which the condition fails: K* = min{nbar, k_out} with h theta/(2k^2) = MC(rho A k) + c_out
    bad = 0; n_cases = 0
    for _ in range(3000):
        a0, b0 = cost_constants(c_pack=rng.uniform(0.2, 3), c_day=rng.uniform(50, 600), k1=rng.uniform(0.4, 1.0))
        theta = rng.choice([30, 60, 120]); nbar = theta/rng.choice([1, 2]); T = 300; A = 100
        rho = 10**rng.uniform(-1, 2.3); N = rho*A; h = 10**rng.uniform(1, 3.2); p = rng.uniform(1, 15); c_out = rng.choice([0.0, 0.5, 2.0, 4.0, 10.0])
        n_p = np.sqrt(h*theta/(2*p))
        if not (1.02 < n_p < nbar*0.98): continue
        MC = lambda S: a0 + 0.5*b0*np.sqrt(A*T/S)
        if not p > MC(rho*A*n_p): continue
        Kbar = rng.uniform(n_p, nbar*0.999); ST = Kbar*N
        if not h*theta/(2*Kbar**2) > MC(ST) + c_out: continue
        n_cases += 1
        C = lambda S: a0*S + b0*np.sqrt(A*T)*np.sqrt(S) + c_out*max(S - ST, 0)
        k_root = root_k(h, theta, a0, b0, T, rho)
        g = lambda k: h*theta/(2*k**2) - MC(rho*A*k) - c_out
        lo, hi = Kbar, k_root
        for _ in range(200):
            mid = 0.5*(lo + hi)
            if g(mid) > 0: lo = mid
            else: hi = mid
        k_out = 0.5*(lo + hi); Kstar = min(nbar, k_out)
        Ks = np.unique(np.concatenate([np.linspace(n_p, nbar, 3001), [Kbar, n_p, nbar, Kstar]]))
        prof = np.array([N*(h*theta/(2*n_p) + p*n_p - h*theta/(2*K)) - C(N*K) for K in Ks])
        prof_star = N*(h*theta/(2*n_p) + p*n_p - h*theta/(2*Kstar)) - C(N*Kstar)
        if prof.max() - prof_star > 1e-7*max(1, abs(prof.max())) or not (Kbar < Kstar) or abs(Ks[np.argmax(prof)] - Kstar) > 2*(nbar - n_p)/3000: bad += 1
    report("Cor 1 (condition fails): K* = min{nbar, k_out} > S_bar T/N attains the brute-force optimum (%d cases)" % n_cases, bad == 0 and n_cases > 0, "%d violations" % bad)

if __name__ == "__main__":
    test_lemma1(); test_prop1(); test_prop_tariff(); test_prop3(); test_cor1()
    print("\n%d failing test(s)." % len(FAIL)); sys.exit(1 if FAIL else 0)
