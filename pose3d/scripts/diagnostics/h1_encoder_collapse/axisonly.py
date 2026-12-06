"""Field only, NO image content (content scalars zero): can the GATr field learn the axis part of the flow
(loss -> 2.31 = 'axis known, turn uniform') from the token directions and the e3 token alone?"""
import sys, math, time, json, argparse, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
ap = argparse.ArgumentParser()
ap.add_argument("--extra", default=""); ap.add_argument("--tag", default="base"); ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--sub", type=int, default=4); ap.add_argument("--lr", type=float, default=1.41e-4)
ap.add_argument("--content", default="zero")
a = ap.parse_args()
torch.set_num_threads(2)
m, cfg = lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both", *a.extra.split()], pretrained=False)
P = m.adapter.conv_adapter.lift.points.float()
idx = torch.arange(0, len(P), a.sub)
cond1 = torch.zeros(1, len(idx) + 1, 73)
cond1[0, :-1, 1:4] = P[idx]; cond1[0, -1, 3] = 1; cond1[0, -1, 72] = 1
if a.content == "code":      # an image-independent position code in 8 content channels: cos(k theta), theta = angle to e3
    th = torch.acos(P[idx, 2].clamp(-1, 1)); cond1[0, :-1, 8:16] = torch.cos(th[:, None] * torch.arange(1, 9))
_, R = lib.load("pyr5", "train", 2000)
opt = torch.optim.AdamW(m.vector_field.parameters(), lr=a.lr)
torch.manual_seed(0); acc = []; t0 = time.time()
for step in range(a.steps + 1):
    Rb = R[torch.randint(len(R), (a.bs,))]
    az = torch.rand(a.bs) * 2 * math.pi                                   # the turn is unobservable: draw it uniformly
    g = torch.stack([torch.stack([az.cos(), -az.sin(), 0 * az], -1), torch.stack([az.sin(), az.cos(), 0 * az], -1),
                     torch.tensor([0, 0, 1.0]).expand(a.bs, 3)], 1)
    loss = m._flow_loss(cond1.expand(a.bs, -1, -1), None, Rb @ g, None, None)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.vector_field.parameters(), 1.0); opt.step()
    acc.append(float(loss))
    if step % 50 == 49:
        print(json.dumps(dict(tag=a.tag, step=step + 1, loss=round(sum(acc) / len(acc), 3), sec=round(time.time() - t0))), flush=True); acc = []
