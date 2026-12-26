from PIL import Image
import numpy as np, io, base64
url=open("/tmp/test_img.url").read()
b=base64.b64decode(url.split(",",1)[1])
img=Image.open(io.BytesIO(b)).convert("RGB")
print("src",img.size)
# upstream size_to_longest_edge_and_patch_size with max_size 1540, patch 28
W,H=img.size; maxs=(1540,1540); ps=(28,28)
ratio=max(W/maxs[0],H/maxs[1])
if ratio>1: out=(max(1,int(np.floor(W/ratio))),max(1,int(np.floor(H/ratio))))
else: out=(W,H)
out=tuple(((d+p-1)//p)*p for d,p in zip(out,ps))
print("dst",out)
im=img.resize(out, Image.Resampling.BICUBIC)
a=np.asarray(im).astype(np.float32)/255.0
mean=np.array([0.48145466,0.4578275,0.40821073],dtype=np.float32)
std=np.array([0.26862954,0.26130258,0.27577711],dtype=np.float32)
a=(a-mean)/std
hp,wp,p=out[1]//14,out[0]//14,14
ref=np.zeros((hp*wp,3,p,p),dtype=np.float32)
for pyi in range(hp):
  for pxi in range(wp):
    ref[pyi*wp+pxi]=a[pyi*p:(pyi+1)*p, pxi*p:(pxi+1)*p,:].transpose(2,0,1)
cpp=np.fromfile("/tmp/test_patches.bin",dtype=np.float32)
print("cpp size",cpp.size,"expected",ref.size)
if cpp.size==ref.size:
  cpp=cpp.reshape(ref.shape)
  d=np.abs(cpp-ref)
  print("max",d.max(),"mean",d.mean(),"rel",np.linalg.norm(d)/np.linalg.norm(ref))
