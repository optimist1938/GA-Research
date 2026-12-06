"""Early joint-training dynamics of the real recipe on CPU (small batch): does the encoder lose its image dependence?"""
import sys, math, time, json, argparse, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
ap = argparse.ArgumentParser()
ap.add_argument("--rec", default="gatr_cos"); ap.add_argument("--extra", default="--pin_pose_encoding frame_both")
ap.add_argument("--shapes", default="4,5,6,7,8,9,10,11,12,13"); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--steps", type=int, default=250); ap.add_argument("--lr", type=float, default=1.41e-4)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--every", type=int, default=25)
ap.add_argument("--init", default=""); ap.add_argument("--freeze", type=int, default=0); ap.add_argument("--tag", default="run")
a = ap.parse_args()
torch.set_num_threads(a.threads)
m = lib.load_ckpt(a.init) if a.init else lib.build(a.rec, a.extra.split())[0]
m.train()
if a.freeze:
    for p in m.adapter.backbone.parameters(): p.requires_grad_(False)
shapes = [f"pyr{n}" for n in a.shapes.split(",")]
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr)
g = torch.Generator().manual_seed(0); torch.manual_seed(0)
gp = torch.Generator().manual_seed(1)
px, pR, pn = lib.batch(shapes, 12, gp, split="test", n=300)
def probe():
    m.eval()
    with torch.no_grad():
        fm = m.adapter._backbone(px); c = m.adapter.conv_adapter(fm)
        sig = c[:, :-1, 8:72]
        torch.manual_seed(5)
        rt, t, u = lib.flow_sample(m, pR, torch.full((12,), 0.9))
        v = m.velocity(rt, t, c); v2 = m.velocity(rt, t, c.roll(1, 0))
        rt3, t3, u3 = lib.flow_sample(m, pR, torch.full((12,), 0.3))
        w = m.velocity(rt3, t3, c); w2 = m.velocity(rt3, t3, c.roll(1, 0))
    m.train()
    return dict(fmap_var=round(float(fm.std(0).mean() / fm.abs().mean()), 4), sig_var=round(float(sig.std(0).mean() / sig.mean()), 4),
                sig_mean=round(float(sig.mean()), 4), dv09=round(float((v - v2).norm(dim=-1).mean()), 4), dv03=round(float((w - w2).norm(dim=-1).mean()), 4),
                v09=round(float(v.norm(dim=-1).mean()), 3))
acc, t0 = [], time.time()
for step in range(a.steps + 1):
    if step % a.every == 0:
        print(json.dumps(dict(tag=a.tag, step=step, loss=round(sum(acc) / max(len(acc), 1), 4), sec=round(time.time() - t0), **probe())), flush=True); acc = []
    x, R, n = lib.batch(shapes, a.bs, g)
    loss = m.compute_loss(x, R)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); acc.append(float(loss))
