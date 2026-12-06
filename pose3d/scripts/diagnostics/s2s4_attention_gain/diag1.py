"""Encoder-collapse diagnostics on one checkpoint: image-dependent share, content ablations, swap test, R^2 vs angle to e3, gate."""
import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable5")
import lib
torch.set_num_threads(2)
name = sys.argv[1]
m = lib.load_ckpt(name) if name != "imagenet" else lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"])[0].eval()
vf = m.vector_field
g = torch.Generator().manual_seed(0)
x, R, n = lib.batch(["pyr4", "pyr5", "pyr6", "pyr8", "pyr10", "pyr13"], 48, g, split="test", n=300)
with torch.no_grad():
    fm = torch.cat([m.adapter._backbone(x[i:i+16]) for i in range(0, 48, 16)])
    c = m.adapter.conv_adapter(fm)
out = {}
out["fmap img-std/|mean|"] = float(fm.std(0).mean() / fm.abs().mean())
sig = c[:, :-1, 8:72]
out["content img-std/mean"] = float(sig.std(0).mean() / sig.abs().mean())
for nn_ in (4, 13):
    s = sig[n == nn_]; out[f"content img-std/mean pyr{nn_}"] = float(s.std(0).mean() / s.abs().mean())
# R2 of image-mean content vs angle to e3
f = sig.mean(0); P = m.adapter.conv_adapter.lift.points.float()
th = torch.acos(P[:, 2].clamp(-1, 1)); rad = torch.cos(th[:, None] * torch.arange(1, 9))
X = torch.cat([rad, torch.ones(len(rad), 1)], 1); w = torch.linalg.lstsq(X, f).solution
out["R2 mean content ~ angle to e3"] = float(1 - (f - X @ w).pow(2).sum() / (f - f.mean(0)).pow(2).sum())
X1 = torch.cat([rad[:, :1], torch.ones(len(rad), 1)], 1); w = torch.linalg.lstsq(X1, f).solution
out["R2 ~ cos(theta) only"] = float(1 - (f - X1 @ w).pow(2).sum() / (f - f.mean(0)).pow(2).sum())
out["channels alive"] = int((f.abs().mean(0) > 1e-6).sum())
with torch.no_grad():
    K = 4; torch.manual_seed(3)
    rt, t, u = lib.flow_sample(m, R.repeat_interleave(K, 0))
    def loss(cc):
        v = torch.cat([m.velocity(rt[i:i+48], t[i:i+48], cc.repeat_interleave(K, 0)[i:i+48]) for i in range(0, len(rt), 48)])
        return round(float((v - u).pow(2).sum(-1).mean()), 3)
    Pn = c.shape[1] - 1
    zero = c.clone(); zero[:, :Pn, 8:72] = 0
    perm = c.clone(); perm[:, :Pn, 8:72] = c[:, torch.randperm(Pn), 8:72]
    imean = c.clone(); imean[:, :Pn, 8:72] = c[:, :Pn, 8:72].mean(0, keepdim=True)
    out["loss real/img-mean/zero/shuffled"] = (loss(c), loss(imean), loss(zero), loss(perm))
    torch.manual_seed(5)
    rt, t, u = lib.flow_sample(m, R, torch.full((48,), 0.9))
    v = m.velocity(rt, t, c); v2 = m.velocity(rt, t, c.roll(1, 0))
    out["swap dv t=0.9 / |v|"] = (float((v - v2).norm(dim=-1).mean()), float(v.norm(dim=-1).mean()))
if getattr(vf, "content_gate", 0):
    W, b = vf.gate.weight.detach(), vf.gate.bias.detach()
    ts = torch.tensor([0.0, 0.3, 0.6, 0.9, 1.0])
    gt = vf.gate(vf._time_features(ts, 8)).detach()      # (5, 64)
    out["gate |bias| mean/max"] = (float(b.abs().mean()), float(b.abs().max()))
    out["gate |W| mean"] = float(W.abs().mean())
    out["gate g(t) mean|.| at t=0,.3,.6,.9,1"] = [round(float(v), 3) for v in gt.abs().mean(1)]
    out["gate g(t) max|.|"] = [round(float(v), 3) for v in gt.abs().max(1).values]
    gated = sig * gt[3]
    out["gated content |mean| (t=.9) vs raw |mean|"] = (float(gated.abs().mean()), float(sig.abs().mean()))
out["temps"] = [[round(float(v), 1) for v in a.log_scale.exp()] for a in vf.angular_attention]
for k, v in out.items(): print(name, "|", k, "|", v, flush=True)
