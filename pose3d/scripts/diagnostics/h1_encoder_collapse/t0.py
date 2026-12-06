import sys, time, torch
sys.path.insert(0, "/tmp/claude-0/s/108400165043/scratchpad/fable4")
import lib
torch.set_num_threads(4)
for rec in ("gatr_cos", "dit_s120"):
    m, cfg = lib.build(rec, ["--pin_pose_encoding", "frame_both"] if rec == "gatr_cos" else [])
    print(rec, "k", cfg.n_time_samples, "params field", sum(p.numel() for p in m.vector_field.parameters()), "adapter", sum(p.numel() for p in m.adapter.parameters()))
    g = torch.Generator().manual_seed(0)
    x, R, n = lib.batch(["pyr4", "pyr9"], 8, g)
    t = time.time(); c = m.condition(x); print("cond", c.shape, time.time() - t, "sig mean/max", float(c[..., 8:72].mean()), float(c[..., 8:72].max()))
    t = time.time(); loss = m.compute_loss(x, R); print("loss", float(loss), time.time() - t)
    t = time.time(); loss.backward(); print("bwd", time.time() - t)
