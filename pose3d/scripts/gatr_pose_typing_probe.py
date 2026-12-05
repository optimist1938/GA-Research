import math, torch, numpy as np
torch.manual_seed(0)
from pose3d.models.gatr_denoiser import GATrCloudField
from pose3d.models import cos_attention as ca
from pose3d.models.gatr_denoiser import _import_gatr; _import_gatr()
from gatr.primitives.attention import _INNER_PRODUCT_WO_TRI_IDX, _TRIVECTOR_IDX
print("WO_TRI", _INNER_PRODUCT_WO_TRI_IDX, "TRI", _TRIVECTOR_IDX)
f = GATrCloudField(65, mv_channels=8, s_channels=32, num_blocks=4, num_heads=8, attention="cosdir", cos_scale=120., cos_max=1000.).eval()
print("params", sum(p.numel() for p in f.parameters()))
# capture block-1 q,k
cap = {}
att = f.net.blocks[0].attention.attention
orig = att.forward
def fwd(q_mv,k_mv,v_mv,q_s,k_s,v_s,attention_mask=None):
    cap.update(q_mv=q_mv.detach(),k_mv=k_mv.detach(),q_s=q_s.detach(),k_s=k_s.detach())
    return orig(q_mv,k_mv,v_mv,q_s,k_s,v_s,attention_mask)
att.forward = fwd
def rz(a):
    c,s=math.cos(a),math.sin(a); return torch.tensor([[c,-s,0],[s,c,0],[0,0,1.]])
def pose_tok(R):
    fr=R.T; p=torch.zeros(1,3,8); a=fr[0]
    p[0,0,4],p[0,0,5],p[0,0,6]=a[2],-a[1],a[0]; p[0,1,1:4]=fr[1]; p[0,2,1:4]=fr[2]; return p
# ring of tokens at polar angle 40deg, azimuths 0..355, zero scalars (pure geometry), + e3 token
N=72; az=torch.arange(N)*2*math.pi/N; pol=math.radians(40)
X=torch.stack([math.sin(pol)*az.cos(),math.sin(pol)*az.sin(),torch.full((N,),math.cos(pol))],-1)
def cloud(X,sc):
    c=torch.zeros(1,len(X)+1,8+65); c[0,:len(X),1:4]=X; c[0,:len(X),8:8+64]=sc; c[0,-1,3]=1; c[0,-1,-1]=1; return c
theta=math.radians(20); R=rz(theta)
sc=torch.zeros(N,64)
with torch.no_grad(): out=f(pose_tok(R),torch.tensor([0.5]),cloud(X,sc),R=R[None])
q,k=cap["q_mv"][0],cap["k_mv"][0]   # (H,T,C,16),(1,T,C,16)
bl=_INNER_PRODUCT_WO_TRI_IDX[1:]
print("blades", bl)
print("key cond token: |vector| per ch", k[0,1,:,2:5].norm(dim=-1).numpy().round(3), " |biv|", k[0,1,:,8:11].norm(dim=-1).abs().max().item(), "scalar", k[0,1,:,0].abs().max().item())
u=lambda m: torch.nn.functional.normalize(m[...,bl].flatten(-2),dim=-1)
cos=(u(q)[:,0:1]@u(k).transpose(-1,-2))[:,0,1:N+1]
for h in range(8):
    c=cos[h]; j=c.argmax().item()
    qv=q[h,0,:,2:5]; qb=q[h,0,:,8:11]
    # symmetric about Re2 axis? rel azimuth phi' = az-theta ; mirror phi'->180-phi'
    rel=(az-theta); m=((math.pi-rel)+theta)%(2*math.pi); idx=torch.round(m/(2*math.pi/N)).long()%N
    # theta=20deg is multiple of 5deg so mirror maps grid to grid
    print(f"head {h}: max cos {c.max():+.3f} at rel.az {math.degrees(az[j]-theta)%360:5.1f}  min {c.min():+.3f}  mirror-asym {(c-c[idx]).abs().max():.1e}  |q vec|^2 share {(qv.square().sum()/(qv.square().sum()+qb.square().sum())).item():.2f}")
# end-to-end mirror test: scalars bright on a blob at rel az 30deg; mirrored cloud = same scalars at 150deg
g=torch.Generator().manual_seed(1); feat=torch.rand(64,generator=g)
def run(rel_deg):
    d=((az-theta-math.radians(rel_deg)+math.pi)%(2*math.pi)-math.pi)
    sc=torch.exp(-d**2/(2*0.15**2))[:,None]*feat[None]
    with torch.no_grad(): return f(pose_tok(R),torch.tensor([0.5]),cloud(X,sc),R=R[None])[0]
for a in (0,30,60,90):
    print("blob at",a,run(a).numpy().round(4),"| at",180-a,run(180-a).numpy().round(4))
torch.set_printoptions(precision=3, sci_mode=True)
print("twist e12, blob at a vs 180-a (Pin constraint predicts opposite signs):")
for a in (0,30,60,80):
    print(a, f"{run(a)[0].item():+.3e} {run(180-a)[0].item():+.3e}")
# n-gon-like signal: s(phi') = relu(cos(n(phi'+delta))) ; velocity vs n at fixed delta
def ngon(n,delta):
    sc=torch.relu(torch.cos(n*(az-theta+delta)))[:,None]*feat[None]
    with torch.no_grad(): return f(pose_tok(R),torch.tensor([0.5]),cloud(X,sc),R=R[None])[0,0].item()
d=math.radians(5)
for n in (3,4,5,6,7,8,9,10):
    print(n, f"w(+delta)={ngon(n,d/ n*4):+.2e}  w(-delta)={ngon(n,-d/n*4):+.2e}")
# all-polar variant: R e1 as a vector in channel 0
def pose_polar(R):
    fr=R.T; p=torch.zeros(1,3,8); p[0,0,1:4]=fr[0]; p[0,1,1:4]=fr[1]; p[0,2,1:4]=fr[2]; return p
with torch.no_grad(): f(pose_polar(R),torch.tensor([0.5]),cloud(X,torch.zeros(N,64)),R=R[None])
q,k=cap["q_mv"][0],cap["k_mv"][0]
cos=(u(q)[:,0:1]@u(k).transpose(-1,-2))[:,0,1:N+1]
print("all-polar pose token: rel. azimuth of max cos per head:", [round(math.degrees(az[c.argmax()]-theta)%360) for c in cos], "max cos", cos.max(-1).values.numpy().round(2))
