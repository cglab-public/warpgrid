import json, math, os, sys
import torch, torch.nn.functional as F
from safetensors import safe_open

model_dir = sys.argv[1]
test_dir = sys.argv[2]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
idx = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))
wm = idx["weight_map"]

def load_keys(keys):
    out = {}
    by_file = {}
    for k in keys:
        by_file.setdefault(wm[k], []).append(k)
    for fn, ks in by_file.items():
        with safe_open(os.path.join(model_dir, fn), framework="pt", device=str(dev)) as f:
            for k in ks:
                out[k] = f.get_tensor(k)
    return out

L = 30
keys = ["vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight",
        "pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight",
        "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight"]
for i in range(L):
    p = f"vision_encoder.transformer.layers.{i}."
    for n in ("attention_norm.weight","ffn_norm.weight","attention.wq.weight","attention.wk.weight",
              "attention.wv.weight","attention.wo.weight","feed_forward.w1.weight",
              "feed_forward.w2.weight","feed_forward.w3.weight"):
        keys.append(p+n)
W = load_keys(keys)

def bf(x): return x.to(torch.bfloat16)
def mm(x, w):
    return (x.float() @ w.float().T).to(torch.bfloat16)

def rmsnorm(x, w, eps=1e-5):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return y.to(torch.bfloat16)

patches = torch.from_numpy(__import__("numpy").fromfile(os.path.join(test_dir, "patches.bin"), dtype="float32")).to(dev)
D = 2048; patch = 14; C = 3; feat = patch*patch*C
gh, gw, merge = 2, 3, 2
hp, wp = gh*merge, gw*merge
N = hp*wp
x = patches.reshape(N, feat)
x = mm(x, W["vision_encoder.patch_conv.weight"].reshape(D, feat))
x = rmsnorm(x, W["vision_encoder.ln_pre.weight"])

# 2D RoPE frequencies
H = 16; HD = D // H
base = 10000.0
inv = 1.0 / (base ** (torch.arange(0, HD, 2, dtype=torch.float32, device=dev) / HD))
inv2d = torch.cat([inv[0::2], inv[1::2]])  # len 64: h-even (32), w-odd (32)
ys = torch.arange(hp, device=dev).repeat_interleave(wp)
xs = torch.arange(wp, device=dev).repeat(hp)
angles = torch.cat([ys[:,None].float()*inv2d[:32][None,:], xs[:,None].float()*inv2d[32:][None,:]], dim=-1)  # [N,64]
cos = angles.cos(); sin = angles.sin()

def rope(t):  # t [N,H,HD]
    t1 = t[..., :HD//2]; t2 = t[..., HD//2:]
    c = cos[:, None, :]; s = sin[:, None, :]
    return torch.cat([t1*c - t2*s, t2*c + t1*s], dim=-1).to(torch.bfloat16)

for i in range(L):
    p = f"vision_encoder.transformer.layers.{i}."
    n = rmsnorm(x, W[p+"attention_norm.weight"])
    q = mm(n, W[p+"attention.wq.weight"]).reshape(N, H, HD)
    k = mm(n, W[p+"attention.wk.weight"]).reshape(N, H, HD)
    v = mm(n, W[p+"attention.wv.weight"]).reshape(N, H, HD)
    q = rope(q); k = rope(k)
    qh = q.transpose(0,1).float(); kh = k.transpose(0,1).float(); vh = v.transpose(0,1).float()
    att = torch.softmax((qh @ kh.transpose(-1,-2)) / math.sqrt(HD), dim=-1)
    o = (att @ vh).transpose(0,1).contiguous().to(torch.bfloat16).reshape(N, D)
    o = mm(o, W[p+"attention.wo.weight"])
    x = (x.float() + o.float()).to(torch.bfloat16)
    n = rmsnorm(x, W[p+"ffn_norm.weight"])
    gate = mm(n, W[p+"feed_forward.w1.weight"]).float()
    up = mm(n, W[p+"feed_forward.w3.weight"]).float()
    h = (F.silu(gate) * up).to(torch.bfloat16)
    d = mm(h, W[p+"feed_forward.w2.weight"]).float()
    x = (x.float() + d).to(torch.bfloat16)

x = rmsnorm(x, W["pre_mm_projector_norm.weight"])
# channel-major unfold: [hp, wp, D] -> [1, D, hp, wp]
xt = x.reshape(hp, wp, D).permute(2,0,1).unsqueeze(0).float()
uf = F.unfold(xt, kernel_size=merge, stride=merge)  # [1, D*4, M]
M = gh*gw
m = uf.reshape(D*merge*merge, M).transpose(0,1).to(torch.bfloat16)
m = mm(m, W["patch_merger.merging_layer.weight"])
m = mm(m, W["vision_language_adapter.w_in.weight"]).float()
m = (0.5*m*(1+torch.tanh(0.7978845608028654*(m+0.044715*m*m*m)))).to(torch.bfloat16)
m = mm(m, W["vision_language_adapter.w_out.weight"]).float()

ref = m.cpu()
cout = torch.from_numpy(__import__("numpy").fromfile(os.path.join(test_dir, "embeds_bf16.bin"), dtype="uint16")).view(torch.bfloat16).reshape(M, 5632).float()
diff = (cout - ref).abs()
print("shape", tuple(cout.shape), "max_abs", diff.max().item(), "mean_abs", diff.mean().item())
print("ref[0,:6]", ref[0,:6].tolist())
print("cpp[0,:6]", cout[0,:6].tolist())
cosine = F.cosine_similarity(cout.flatten(), ref.flatten(), dim=0).item()
print("cosine", cosine)
rel = diff.norm() / ref.norm()
print("rel_l2", rel.item())
