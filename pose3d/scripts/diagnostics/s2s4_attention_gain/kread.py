"""Kernel read-out analysis (no training of any field). What can a pose token read from REAL frozen content through a
von Mises-Fisher attention kernel of gain kappa?  read[h, c] = sum_j softmax_j(kappa <R_q d_h, x_j>) content[j, c]
with R_q = R_label Rz(delta), delta uniform in (-pi/n, pi/n) (the offset of the query pose from the nearest correct pose) and
24 probe directions d_h fixed in the object frame. Target y = -sin(n delta) (the sign and size of the turn the flow must make).
One linear read-out W shared by all orders (the field is not told n).
  R2_fit : ridge fit on train views, R2 on held-out views, per order (what is linearly readable).
  R2_1step: R2 after ONE steepest-descent step from W = 0 on standardised reads with exact line search, per order
            (how strong the first gradient signal is; this is what has to beat the noise at the plateau)."""
import sys, math, torch
torch.set_num_threads(1)
tok, kappas = sys.argv[1], [float(k) for k in sys.argv[2].split(",")]
train_orders = [int(o) for o in (sys.argv[3] if len(sys.argv) > 3 else "4,5,6,7,8,9,10,11,12,13").split(",")]
D = torch.load(f"/tmp/claude-0/s/108400165043/scratchpad/fable5/tok_{tok}.pt")
X = D["template"][0, :-1, 1:4].float()                                    # (P, 3) token directions
th = torch.deg2rad(torch.tensor([25., 40., 55., 70.])); az = torch.arange(6) * math.pi / 3
d = torch.stack([torch.stack([t.sin() * a.cos(), t.sin() * a.sin(), t.cos()]) for t in th for a in az + 0.3])   # (24, 3)
def rz(a):
    g = torch.zeros(len(a), 3, 3); g[:, 0, 0] = a.cos(); g[:, 0, 1] = -a.sin(); g[:, 1, 0] = a.sin(); g[:, 1, 1] = a.cos(); g[:, 2, 2] = 1; return g
def reads(split, kappa, gen, reps=4):
    C, R, n = D[split]["content"].float(), D[split]["R"], D[split]["n"].float()
    F, Y, Nn = [], [], []
    for r in range(reps):
        delta = (torch.rand(len(R), generator=gen) - 0.5) * 2 * math.pi / n
        u = torch.einsum("bij,hj->bhi", R @ rz(delta), d)                 # (B, 24, 3) look directions in the camera frame
        for i in range(0, len(R), 400):
            w = (kappa * torch.einsum("bhi,pi->bhp", u[i:i + 400], X)).softmax(-1)
            F.append(torch.einsum("bhp,bpc->bhc", w, C[i:i + 400]).flatten(1))
        Y.append(-torch.sin(n * delta)); Nn.append(n)
    return torch.cat(F), torch.cat(Y), torch.cat(Nn)
for kappa in kappas:
    g = torch.Generator().manual_seed(0)
    Ftr, Ytr, Ntr = reads("train", kappa, g); Fte, Yte, Nte = reads("test", kappa, g)
    keep = torch.isin(Ntr, torch.tensor(train_orders).float()); Ftr, Ytr, Ntr = Ftr[keep], Ytr[keep], Ntr[keep]
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    A, B = (Ftr - mu) / sd, (Fte - mu) / sd
    lam = 0.02 * len(A)
    W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ Ytr)
    c = A.T @ Ytr / len(A)                                               # first-step direction
    eta = (A @ c) @ Ytr / (A @ c).pow(2).sum()
    out_fit, out_1 = {}, {}
    for n in range(4, 14):
        s = Nte == n; y = Yte[s]
        out_fit[n] = round(float(1 - (B[s] @ W - y).pow(2).mean() / y.pow(2).mean()), 3)
        out_1[n] = round(float(1 - (eta * (B[s] @ c) - y).pow(2).mean() / y.pow(2).mean()), 4)
    print(f"{tok} kappa {kappa:g} train {train_orders[0]}..{train_orders[-1]} R2_fit  ", out_fit, flush=True)
    print(f"{tok} kappa {kappa:g} train {train_orders[0]}..{train_orders[-1]} R2_1step", out_1, flush=True)
