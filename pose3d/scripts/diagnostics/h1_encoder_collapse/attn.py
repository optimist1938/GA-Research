import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(4)
for name in ("h1", "f1"):
    m = lib.load_ckpt(name)
    mods = lib.record_attention(m)
    print(name, "scales", [[round(float(s), 0) for s in a.log_scale.exp()] for a in mods])
    g = torch.Generator().manual_seed(0); torch.manual_seed(0)
    x, R, n = lib.batch(["pyr4", "pyr5", "pyr6", "pyr8"], 12, g, split="test")
    with torch.no_grad():
        c = m.condition(x)
        for tval in (0.3, 0.9):
            rt, t, u = lib.flow_sample(m, R, torch.full((12,), tval))
            v = m.velocity(rt, t, c)
            v2 = m.velocity(rt, t, c.roll(1, 0))          # another image, same pose
            print(f" t={tval} |v|={float(v.norm(dim=-1).mean()):.3f} |v(img)-v(other img)|={float((v-v2).norm(dim=-1).mean()):.4f}")
            for b, a in enumerate(mods):
                p = a.rec                                     # (B, H, T)
                self_, e3, cloud = p[..., 0].mean(0), p[..., -1].mean(0), p[..., 1:-1].sum(-1).mean(0)
                ent = -(p * (p + 1e-12).log()).sum(-1).mean(0)
                print(f"  block {b}: self {[round(float(z),2) for z in self_]}\n           e3   {[round(float(z),2) for z in e3]}\n           cloud {[round(float(z),2) for z in cloud]}\n           entropy {[round(float(z),2) for z in ent]}")
