"""What the image encoder hands to the vector field: token content (64 scalars per sphere-cloud point) for the same
test images under ImageNet init, H1 (stalled GATr), F1 (learned GATr), DiT s120. One model at a time (memory)."""
import sys, gc, json, numpy as np, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(4)
SHOW = [("pyr5", 3), ("pyr9", 7), ("pyr13", 11)]          # (shape, test index) shown
POOL = [("pyr4", range(20)), ("pyr7", range(20)), ("pyr10", range(20)), ("pyr13", range(20))]  # for the common pattern
out = {}
for name in sys.argv[1].split(","):
    if name == "imagenet":
        m, _ = lib.build("gatr_cos", ["--pin_pose_encoding", "frame_both"]); m.eval()
    else:
        m = lib.load_ckpt(name)
    P = m.adapter.conv_adapter.lift.points.numpy()
    def content(shape, idx):
        im, _ = lib.load(shape, "test", 300)
        x = im[list(idx)].float().div(255)[:, None].expand(-1, 3, -1, -1).contiguous()
        with torch.no_grad():
            c = m.condition(x)
        return c[:, :-1, 8:72].numpy()                       # (N, points, 64)
    pool = np.concatenate([content(s, r) for s, r in POOL])  # (80, P, 64)
    show = np.concatenate([content(s, [i]) for s, i in SHOW])
    mean = pool.mean(0)                                      # image-independent pattern (P, 64)
    flat = pool.reshape(-1, 64) - pool.reshape(-1, 64).mean(0)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    pc = vt[0]
    img_share = float(np.linalg.norm(pool - mean) / np.linalg.norm(pool - pool.reshape(-1, 64).mean(0)))
    out[name] = {"P": P.tolist(), "show": (show @ pc).tolist(), "mean": (mean @ pc).tolist(),
                 "diff": ((show - mean) @ pc).tolist(), "img_share": img_share}
    print(name, "share of token variation that depends on the image:", round(img_share, 3), flush=True)
    del m; gc.collect()
json.dump(out, open(sys.argv[2], "w"))
