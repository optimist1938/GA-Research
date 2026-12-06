"""Flow-matching loss at the 'axis known, turn uniform' plateau vs the optimum, per order n (bottom view).
x_t on the geodesic from Haar r0 to r1=Rz(phi_k). Posterior weight of a candidate target at distance d from x_t:
w ~ (1-cos(d/(1-t))) / (1-cos d) for d < (1-t) pi. u = log(x_t^-1 r1)/(1-t)."""
import numpy as np, math
from scipy.spatial.transform import Rotation as Rot
rng = np.random.default_rng(0)
N = 40000
def run(n, M=720):
    r0 = Rot.random(N, random_state=rng)
    t = rng.random(N)
    r1 = Rot.identity()                      # wlog the label is the identity turn
    rel = (r0.inv() * r1).as_rotvec()        # body-frame log
    xt = r0 * Rot.from_rotvec(rel * t[:, None])
    u = rel                                   # target (theta * axis), constant along the geodesic, body frame of r0 = of xt (commutes)
    def post(K):
        phis = 2 * math.pi * np.arange(K) / K
        num = np.zeros((N, 3)); den = np.zeros(N)
        for p in phis:
            lg = (xt.inv() * Rot.from_euler("z", p)).as_rotvec()
            d = np.linalg.norm(lg, axis=1)
            ok = d < (1 - t) * math.pi
            w = np.where(ok, (1 - np.cos(d / (1 - t))) / np.maximum(1 - np.cos(d), 1e-12), 0.0)
            num += w[:, None] * lg / (1 - t)[:, None]; den += w
        return num / np.maximum(den, 1e-12)[:, None]
    vopt, vplat = post(n), post(M)
    lo, lp = ((u - vopt) ** 2).sum(1), ((u - vplat) ** 2).sum(1)
    gain = lp - lo
    bins = np.linspace(0, 1, 6)
    bt = [gain[(t >= a) & (t < b)].mean() for a, b in zip(bins[:-1], bins[1:])]
    return lo.mean(), lp.mean(), gain.mean(), bt
print("n  L_opt  L_plateau  gain   gain by t-bin [0-.2,.2-.4,.4-.6,.6-.8,.8-1]")
G = {}
for n in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
    lo, lp, g, bt = run(n); G[n] = g
    print(n, round(lo, 3), round(lp, 3), round(g, 3), np.round(bt, 3))
print("mean gain F1 set", np.mean([G[n] for n in (3, 4, 5, 6, 8)]), "H1 set", np.mean([G[n] for n in range(4, 14)]), "456", np.mean([G[n] for n in (4,5,6)]))
