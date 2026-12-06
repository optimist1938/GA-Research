import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(4)
g = torch.Generator().manual_seed(0)
x, R, n = lib.batch(["pyr4", "pyr5", "pyr6", "pyr8", "pyr10", "pyr13"], 48, g, split="test", n=300)
for name in ("imagenet", "h1", "f1", "dit"):
    if name == "imagenet":
        m, _ = lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"]); m.eval()
    else:
        m = lib.load_ckpt(name)
    L = m.adapter.conv_adapter.lift
    with torch.no_grad():
        fm = torch.cat([m.adapter._backbone(x[i:i+16]) for i in range(0, 48, 16)])        # (48, 2048, 14, 14)
        pre = L.proj(fm)                                                                   # (48, 64, 14, 14)
        sig = L.signal(fm)                                                                 # (48, 64, P)
    def stats(t):   # spatial-and-image std relative to the mean magnitude; image-only std at fixed position
        return (float(t.std(0).mean() / t.abs().mean()), float(t.mean(0).flatten(1).std(1).mean() / t.abs().mean()))
    print(name, f"sigma {float(L.log_sigma.exp()):.3f} coverage {float(L.coverage):.3f} gain {float(L.radial_gain.min()):.2f}..{float(L.radial_gain.max()):.2f}",
          f"| fmap |mean| {float(fm.abs().mean()):.3f} img-std/mean {stats(fm)[0]:.3f} | proj-pre mean {float(pre.mean()):.3f} |mean| {float(pre.abs().mean()):.3f} img-std/|mean| {stats(pre)[0]:.3f} pos-std/|mean| {stats(pre)[1]:.3f}",
          f"| proj w norm {float(L.proj.weight.norm()):.2f} bias mean {float(L.proj.bias.mean()):.3f} | signal mean {float(sig.mean()):.3f} img-std/mean {stats(sig)[0]:.3f} pos-std/mean {stats(sig)[1]:.3f} frac zero {float((sig==0).float().mean()):.2f}")
