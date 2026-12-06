"""Field-only training on cached, frozen condition tokens of a real encoder (no ResNet in the loop).
Reports per-order flow loss on held-out views (fixed noise) and the share of the exact flow-matching gain captured:
share_n = (L_plateau - L_n) / gain_n, L_plateau = loss with the content replaced by its mean over images."""
import sys, math, time, json, argparse, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable5")
import lib
ap = argparse.ArgumentParser()
ap.add_argument("--tok", default="dit"); ap.add_argument("--rec", default="gatr_cos")
ap.add_argument("--extra", default="--pin_pose_encoding frame_both"); ap.add_argument("--tag", default="run")
ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1.41e-4); ap.add_argument("--every", type=int, default=150)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--orders", default="4,5,6,7,8,9,10,11,12,13")
ap.add_argument("--content_scale", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--patch", default=""); ap.add_argument("--nte", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(a.threads)
if a.patch:
    import importlib; importlib.import_module(a.patch)
m, cfg = lib.build(a.rec, a.extra.split(), pretrained=False, seed=a.seed)
D = torch.load(f"/tmp/claude-0/s/108400165043/scratchpad/fable5/tok_{a.tok}.pt")
tmpl = D["template"].float()
orders = [int(o) for o in a.orders.split(",")]
def pick(split):
    d = D[split]; keep = torch.isin(d["n"], torch.tensor(orders))
    return d["content"][keep], d["R"][keep], d["n"][keep]
Ctr, Rtr, Ntr = pick("train"); Cte, Rte, Nte = pick("test")
sel = torch.cat([torch.nonzero(Nte == n)[:a.nte, 0] for n in orders]); Cte, Rte, Nte = Cte[sel], Rte[sel], Nte[sel]
def cond(content):
    c = tmpl.expand(len(content), -1, -1).clone(); c[:, :-1, 8:72] = content.float() * a.content_scale; return c
def turn(R, n, gen=None):
    k = (torch.rand(len(R), generator=gen) * n).floor(); ang = 2 * math.pi * k / n
    g = torch.zeros(len(R), 3, 3); g[:, 0, 0] = ang.cos(); g[:, 0, 1] = -ang.sin(); g[:, 1, 0] = ang.sin(); g[:, 1, 1] = ang.cos(); g[:, 2, 2] = 1
    return R @ g
params = list(m.vector_field.parameters())
opt = torch.optim.AdamW(params, lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.05 * a.lr)
K = 8
ge = torch.Generator().manual_seed(11); Re = turn(Rte, Nte.float(), ge).repeat_interleave(K, 0)
torch.manual_seed(12); rte, tte, ute = lib.flow_sample(m, Re)
@torch.no_grad()
def evaluate():
    m.eval(); res = {}
    c = cond(Cte); cm = cond(Cte.float().mean(0, keepdim=True).expand(len(Cte), -1, -1))
    def run(cc):
        return torch.cat([(m.velocity(rte[i:i + 96], tte[i:i + 96], cc.repeat_interleave(K, 0)[i:i + 96]) - ute[i:i + 96]).pow(2).sum(-1)
                          for i in range(0, len(rte), 96)])
    e, em = run(c), run(cm); nn_ = Nte.repeat_interleave(K, 0)
    m.train()
    return dict(L=round(float(e.mean()), 3), Lmean=round(float(em.mean()), 3),
                gain={int(n): round(float((em - e)[nn_ == n].mean()), 3) for n in orders})
torch.manual_seed(a.seed); acc, t0 = [], time.time()
for step in range(a.steps + 1):
    if step % a.every == 0:
        print(json.dumps(dict(tag=a.tag, step=step, train=round(sum(acc) / max(len(acc), 1), 4), sec=round(time.time() - t0), **evaluate())), flush=True); acc = []
    i = torch.randint(len(Ctr), (a.bs,))
    loss = m._flow_loss(cond(Ctr[i]), None, turn(Rtr[i], Ntr[i].float()), None, None)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); acc.append(float(loss.detach()))
