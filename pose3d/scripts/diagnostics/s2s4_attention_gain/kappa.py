"""Effective angular gain of the pose token's attention: fit logit(pose -> cloud token j) = g . x_j + c per sample, head, block.
kappa_eff = |g| (exact vMF kernel with nominal s would give |g| = s); R2 of the fit; direction of g in the object frame."""
import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable5")
import lib
torch.set_num_threads(2)
name = sys.argv[1]
m = lib.load_ckpt(name) if not name.startswith("init") else lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both", *sys.argv[2:]])[0].eval()
atts = lib.record_attention(m)
g = torch.Generator().manual_seed(0)
x, R, n = lib.batch(["pyr4", "pyr6", "pyr9", "pyr13"], 16, g, split="test", n=300)
with torch.no_grad():
    c = m.condition(x)
    for tval in (0.3, 0.9):
        torch.manual_seed(5)
        rt, t, u = lib.flow_sample(m, R, torch.full((16,), tval))
        m.velocity(rt, t, c)
        X = torch.cat([c[0, :-1, 1:4], torch.ones(c.shape[1] - 1, 1)], 1)       # (P, 4)
        for b, a in enumerate(atts):
            lg = a.rec_logits[:, :, 1:-1]                                     # (B, H, P) cloud tokens (0 = pose, last = e3 token)
            w = torch.linalg.lstsq(X.expand(*lg.shape[:2], -1, -1), lg.unsqueeze(-1)).solution.squeeze(-1)   # (B, H, 4)
            res = lg - torch.einsum("pk,bhk->bhp", X, w)
            r2 = 1 - res.pow(2).sum(-1) / (lg - lg.mean(-1, keepdim=True)).pow(2).sum(-1)
            k = w[..., :3].norm(dim=-1)
            p = a.rec                                                         # (B, H, T)
            neff = 1 / p.pow(2).sum(-1)
            self_w, e3_w = p[..., 0], p[..., -1]
            print(name, f"t={tval} block {b} nominal s {[round(float(v)) for v in a.log_scale.exp()]}")
            print("   kappa_eff/head:", [round(float(v), 1) for v in k.mean(0)], "| R2:", [round(float(v), 2) for v in r2.mean(0)])
            print("   n_eff tokens:", [round(float(v), 1) for v in neff.mean(0)], "| self w:", [round(float(v), 2) for v in self_w.mean(0)], "| e3 w:", [round(float(v), 2) for v in e3_w.mean(0)], flush=True)
