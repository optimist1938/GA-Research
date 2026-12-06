"""H1 (stalled): amplify the image-dependent part of the tokens, c' = mean + alpha (c - mean), and see whether the field's
velocity starts to read the turn: FM loss at t in [0.8, 1) and the turn-aligned gain."""
import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(2)
name = sys.argv[1]
m = lib.load_ckpt(name)
g = torch.Generator().manual_seed(0)
for shapes in (["pyr4"], ["pyr5"], ["pyr6"], ["pyr8"], ["pyr10"], ["pyr13"]):
    x, R, n = lib.batch(shapes, 40, g, split="test", n=300)
    with torch.no_grad():
        c = torch.cat([m.condition(x[i:i + 20]) for i in range(0, 40, 20)])
        mean = c.mean(0, keepdim=True)
        torch.manual_seed(3)
        K = 4
        Rk = R.repeat_interleave(K, 0)
        rt, t, u = lib.flow_sample(m, Rk, 0.8 + 0.2 * torch.rand(len(Rk)))
        res = []
        for alpha in (0.0, 1.0, 3.0, 10.0, 30.0):
            ca = (mean + alpha * (c - mean)).repeat_interleave(K, 0)
            v = m.velocity(rt, t, ca)
            res.append((alpha, round(float((v - u).pow(2).sum(-1).mean()), 3)))
    print(name, shapes[0], "loss(t in .8-1) by alpha:", res, flush=True)
