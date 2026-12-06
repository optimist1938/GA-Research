"""Cache the condition tokens of a frozen encoder: train (NTR views/shape) and test (NTE views/shape) of pyr4..13."""
import sys, torch, time
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable5")
import lib
torch.set_num_threads(1)
name, NTR, NTE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = lib.load_ckpt(name) if name != "imagenet" else lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"])[0].eval()
out = {}; t0 = time.time()
for split, N in (("test", NTE), ("train", NTR)):
    cs, Rs, ns = [], [], []
    for n in range(4, 14):
        im, R = lib.load(f"pyr{n}", split, N)
        x = im.float().div(255)[:, None].expand(-1, 3, -1, -1)
        with torch.no_grad():
            c = torch.cat([m.condition(x[i:i + 25]) for i in range(0, N, 25)])
        cs.append(c[:, :-1, 8:72].half()); Rs.append(R[:N].float()); ns.append(torch.full((N,), n))
        print(name, split, n, round(time.time() - t0), flush=True)
    out[split] = dict(content=torch.cat(cs), R=torch.cat(Rs), n=torch.cat(ns))
out["template"] = c[:1].clone()        # token layout (points, e3 token); content overwritten at use
torch.save(out, f"/tmp/claude-0/s/108400165043/scratchpad/fable5/tok_{name}.pt")
