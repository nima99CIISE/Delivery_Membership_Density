"""Identical customers, home only, with the Daganzo-type per-stop cost of model_v1 (vehicle-day term).
Firm picks quota K (shipments per customer per year) to maximize N*V(K) - C_H(N*K)."""
import numpy as np
from scipy.optimize import brentq
from model_v1 import Params, home_cost, marginal_home_cost

def K_star(P: Params, h):
    N, th, nmax = P.N(), P.theta, P.n_max()
    f = lambda n: h*th/(2*n**2) - marginal_home_cost(P, N*n)
    if f(nmax) >= 0: return nmax, True
    if f(0.5) <= 0: return 0.5, False
    return brentq(f, 0.5, nmax), False

def rho_star(h, P0: Params):
    """density above which unlimited is optimal (bisection on rho)."""
    def g(rho):
        P = Params(**{**P0.__dict__, "rho": rho}); nmax = P.n_max()
        return h*P.theta/(2*nmax**2) - marginal_home_cost(P, P.N()*nmax)
    if g(1e4) < 0: return None
    if g(1e-3) > 0: return 1e-3
    return brentq(g, 1e-3, 1e4)

if __name__ == "__main__":
    P0 = Params()
    for h in [100, 150, 200, 300, 500]:
        rs = rho_star(h, P0)
        print(f"h={h}: rho*={None if rs is None else round(rs,2)}")
        for rho in [0.5, 2, 10, 50]:
            P = Params(rho=rho); K, unl = K_star(P, h)
            print(f"   rho={rho}: K*={K:5.1f} unl={unl} MC={marginal_home_cost(P, P.N()*K):.2f}")
