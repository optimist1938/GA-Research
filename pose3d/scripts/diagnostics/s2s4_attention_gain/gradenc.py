"""Gradient that reaches the image encoder, GATr vs DiT, at initialisation and at the end state (one batch of 12 views, 4 flow
samples each, the same images, poses and noise for every model). g = dL/d(content) on the cloud tokens (12, 368, 64):
  |g| rms; share of |g|^2 that is the same for every image (batch mean) -- that part can only move the image-independent
  pattern; the rest is image-specific. Parameter-gradient norms: backbone, lift head, vector field."""
import sys, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable5")
import lib
torch.set_num_threads(1)
g = torch.Generator().manual_seed(0)
x, R, n = lib.batch([f"pyr{i}" for i in range(4, 14)], 12, g, split="test", n=300)
for name in sys.argv[1:]:
    if name.startswith("init_"):
        rec, extra = {"init_gatr": ("gatr_cos", ["--pin_pose_encoding", "frame_both"]),
                      "init_cosvec": ("gatr_cos", ["--pin_pose_encoding", "frame_both", "--gatr_attention", "cosvec"]),
                      "init_dit": ("dit_s120", [])}[name]
        m = lib.build(rec, [*extra, "--n_time_samples", "4"])[0]
    else:
        m = lib.load_ckpt(name, ["--n_time_samples", "4"])
    m.eval()                                   # BatchNorm in eval mode: a clean per-image gradient
    for p in m.parameters(): p.requires_grad_(True)
    fm = m.adapter._backbone(x); c = m.adapter.conv_adapter(fm); c.retain_grad()
    torch.manual_seed(7)
    loss = m._flow_loss(c, None, R, None, None)
    m.zero_grad(); loss.backward()
    gc = c.grad[:, :-1, 8:72]; common = gc.mean(0, keepdim=True)
    def gn(mod): return float(torch.sqrt(sum((p.grad ** 2).sum() for p in mod.parameters() if p.grad is not None)))
    print(name, f"loss {float(loss):.3f} | |dL/dcontent| rms {float(gc.pow(2).mean().sqrt()):.2e} | image-common share of |g|^2 "
          f"{float(common.pow(2).sum() * len(gc) / gc.pow(2).sum()):.2f} | content rms {float(c[:, :-1, 8:72].pow(2).mean().sqrt()):.3f} | "
          f"grad norm backbone {gn(m.adapter.backbone):.3f} lift {gn(m.adapter.conv_adapter):.3f} field {gn(m.vector_field):.3f}", flush=True)
