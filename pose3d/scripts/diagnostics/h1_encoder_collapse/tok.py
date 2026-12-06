"""Do the condition tokens carry the turn? Azimuthal harmonic m=n of each scalar channel over the cloud, complex linear
read-out of exp(i n phi) fitted on 150 test views, scored on 150 others (R2 of the complex target; 1 = perfect, 0 = none)."""
import sys, math, torch, numpy as np
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(4)
names = sys.argv[1].split(",")
orders = [4, 5, 6, 8, 10, 13]
def phi_of(R):   # bottom view: find the turn angle about the object's axis; R = A Rz(phi) with A fixed: use R[0]^T R
    return R
out = {}
for name in names:
    if name == "imagenet":
        m, _ = lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"]); m.eval()
    else:
        m = lib.load_ckpt(name)
    P = m.adapter.conv_adapter.lift.points
    az = torch.atan2(P[:, 1], P[:, 0])
    row = {}
    for n in orders:
        im, R = lib.load(f"pyr{n}", "test", 300)
        x = im.float().div(255)[:, None].expand(-1, 3, -1, -1)
        with torch.no_grad():
            c = torch.cat([m.condition(x[i:i + 50]) for i in range(0, 300, 50)])
        f = c[:, :-1, 8:72]                                         # (300, P, 64)
        rel = R[0].T @ R                                            # relative rotation to view 0: Rz(dphi) if the view is a pure turn
        dphi = torch.atan2(rel[:, 1, 0], rel[:, 0, 0])
        assert float((rel[:, 2, 2] - 1).abs().max()) < 1e-3 or float((rel[:,2,2].abs()-1).abs().max())<1e-3, rel[:3]
        feats = []
        for mm in (n,):
            e = torch.exp(-1j * mm * az)[None, :, None]
            feats.append((f.to(torch.complex64) * e).mean(1))       # (300, 64)
        F = torch.cat(feats, 1)
        F = torch.cat([F, F.conj()], 1)                              # either sign convention
        y = torch.exp(1j * n * dphi).to(torch.complex64)
        A, yt = F[:150], y[:150]
        w = torch.linalg.lstsq(torch.cat([A, 1e-3 * A.abs().mean() * torch.eye(A.shape[1], dtype=A.dtype)]),
                               torch.cat([yt, torch.zeros(A.shape[1], dtype=A.dtype)])[:, None]).solution[:, 0]
        pred = F[150:] @ w
        r2 = 1 - float(((pred - y[150:]).abs() ** 2).mean())
        # also: relative size of the n-fold harmonic vs the mean (m=0) content, and image-to-image variation
        amp = float(F[:, :64].abs().mean() / f.mean(1).abs().mean())
        var = float(f.std(0).mean() / f.mean())
        row[n] = (round(r2, 3), round(amp, 4), round(var, 3))
    print(name, "n: (R2 of exp(i n phi), |F_n|/|F_0|, image-to-image std/mean)", row, flush=True)
