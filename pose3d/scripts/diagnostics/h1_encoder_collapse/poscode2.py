"""What is the image-independent content pattern of H1? Share of its positional variance explained by the angle to e3."""
import sys, math, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(2)
for name in sys.argv[1].split(","):
    m = lib.load_ckpt(name) if name != "imagenet" else lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"])[0].eval()
    g = torch.Generator().manual_seed(0)
    x, R, n = lib.batch(["pyr4", "pyr5", "pyr6", "pyr8", "pyr10", "pyr13"], 36, g, split="test", n=300)
    with torch.no_grad():
        c = torch.cat([m.condition(x[i:i + 18]) for i in range(0, 36, 18)])
    f = c[:, :-1, 8:72].mean(0)                       # (P, 64) image-mean content
    P = m.adapter.conv_adapter.lift.points.float()
    th = torch.acos(P[:, 2].clamp(-1, 1)); az = torch.atan2(P[:, 1], P[:, 0])
    def r2(X):
        X = torch.cat([X, torch.ones(len(X), 1)], 1)
        w = torch.linalg.lstsq(X, f).solution
        return float(1 - (f - X @ w).pow(2).sum() / (f - f.mean(0)).pow(2).sum())
    k = torch.arange(1, 9)
    rad = torch.cos(th[:, None] * k)
    azi = torch.cat([rad] + [rad[:, :4] * fn(mm * az)[:, None] for mm in (1, 2, 3, 4) for fn in (torch.sin, torch.cos)], 1)
    alive = (f.abs().mean(0) > 1e-6).sum()
    print(name, f"channels alive {int(alive)}/64; R2 of the image-mean content from the angle to e3 alone: {r2(rad):.3f}; plus azimuth harmonics 1..4: {r2(azi):.3f}", flush=True)
