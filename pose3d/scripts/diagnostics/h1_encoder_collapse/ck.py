import torch, sys
B="/tmp/claude-0/s/108400165043/scratchpad/ckpt/"
for p in ["h1/hirr_bottom_gatr_cosboth_s0.final.pth","h1/hirr_bottom_gatr_cosboth_s0.pth","f1/ood_cosboth_s0.final.pth","dit120/hirr_bottom_dit_s120_s0.pth"]:
    d=torch.load(B+p,map_location="cpu",weights_only=False)
    print(p,type(d), list(d.keys())[:8] if isinstance(d,dict) else "")
    for k,v in d.items():
        if isinstance(v,dict): print("  ",k,len(v),list(v.keys())[:3])
        elif not torch.is_tensor(v): print("  ",k,str(v)[:80])
