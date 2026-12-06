"""Does the stalled field use the (image-independent) content as a position code? FM loss with the content ablated."""
import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(2)
for name in sys.argv[1].split(","):
    m = lib.load_ckpt(name)
    g = torch.Generator().manual_seed(0)
    x, R, n = lib.batch(["pyr4", "pyr5", "pyr6", "pyr8"], 32, g, split="test", n=300)
    with torch.no_grad():
        c = torch.cat([m.condition(x[i:i + 16]) for i in range(0, 32, 16)])
        K = 4; torch.manual_seed(3)
        rt, t, u = lib.flow_sample(m, R.repeat_interleave(K, 0))
        def loss(cc):
            v = m.velocity(rt, t, cc.repeat_interleave(K, 0))
            e = (v - u).pow(2).sum(-1)
            return round(float(e.mean()), 3), round(float(e[t < 0.5].mean()), 3), round(float(e[t >= 0.5].mean()), 3)
        P = c.shape[1] - 1
        zero = c.clone(); zero[:, :P, 8:72] = 0
        const = c.clone(); const[:, :P, 8:72] = c[:, :P, 8:72].mean(1, keepdim=True)
        perm = c.clone(); perm[:, :P, 8:72] = c[:, torch.randperm(P), 8:72]
        imean = c.clone(); imean[:, :P, 8:72] = c[:, :P, 8:72].mean(0, keepdim=True)
        print(name, "loss (all t, t<.5, t>=.5): real", loss(c), "| image-mean content", loss(imean), "| content zero", loss(zero),
              "| position-constant", loss(const), "| position-shuffled", loss(perm), flush=True)
