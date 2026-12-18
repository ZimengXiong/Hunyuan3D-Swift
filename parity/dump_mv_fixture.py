"""Dev-only: dump a Hunyuan3D-2mv multi-view parity fixture from the OFFICIAL PyTorch code.

Loads `DinoImageEncoderMV`, `MVImageProcessorV2` and `Hunyuan3DDiT` straight from a checkout of
Tencent-Hunyuan/Hunyuan3D-2 (by file path, so the package's heavy __init__ isn't needed), with the
official 2mv checkpoint, and records (fp32, CPU):

  view_idxs            the sorted view indices the official processor produced
  pixels_<i>           DINO input after the encoder transform (resize 518 + normalize), NHWC
  cond                 DinoImageEncoderMV output [1, V*1370, 1536] (view embeddings included)
  view_embed           the encoder's computed view_embed rows [4, 1536]
  x, t, guidance, v    one Hunyuan3DDiT forward on `cond` (guidance-distilled turbo)

Usage (a venv with torch, torchvision, transformers<4.50, einops, opencv-python-headless, pillow,
safetensors, pyyaml):
    python parity/dump_mv_fixture.py <Hunyuan3D-2 checkout> <mv-turbo dir> <images dir> <out.safetensors>
`<images dir>` holds front.png / left.png / back.png / right.png (any subset).
"""
import gc, importlib.util, os, sys, time
import numpy as np
import torch
import yaml
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

ref, mv_dir, img_dir, out = sys.argv[1:5]
torch.manual_seed(0)


def load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ref, "hy3dgen/shapegen", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conditioner = load_module("conditioner", "models/conditioner.py")
preproc = load_module("preprocessors", "preprocessors.py")
ditmod = load_module("hunyuan3ddit", "models/denoisers/hunyuan3ddit.py")

cfg = yaml.safe_load(open(os.path.join(mv_dir, "config.yaml")))
ckpt = os.path.join(mv_dir, "model.fp16.safetensors")


def state(prefix):
    sd = {}
    with safe_open(ckpt, "pt") as f:
        for k in f.keys():
            if k.startswith(prefix):
                sd[k[len(prefix):]] = f.get_tensor(k).float()
    return sd


# ---- official preprocessing (MVImageProcessorV2) -------------------------------------------
proc_cfg = cfg["image_processor"]["params"]
processor = preproc.MVImageProcessorV2(**proc_cfg)
images = {}
for v in ["front", "left", "back", "right"]:
    p = os.path.join(img_dir, f"{v}.png")
    if os.path.exists(p):
        images[v] = Image.open(p).convert("RGBA")
print("views:", list(images))
po = processor(images)
image, view_idxs = po["image"], list(po["view_idxs"])        # image [1,V,3,512,512] in [-1,1]
print("view_idxs", view_idxs, "image", tuple(image.shape))

# ---- official conditioner (DinoImageEncoderMV) ---------------------------------------------
enc_cfg = cfg["conditioner"]["params"]["main_image_encoder"]
assert enc_cfg["type"] == "DinoImageEncoderMV"
enc = conditioner.DinoImageEncoderMV(**enc_cfg["kwargs"]).float().eval()
missing, unexpected = enc.load_state_dict(state("conditioner.main_image_encoder."), strict=False)
print("encoder missing", missing, "unexpected", unexpected)
assert not missing and not unexpected

dump = {"view_idxs": torch.tensor(view_idxs, dtype=torch.int32),
        "view_embed": enc.view_embed[0, :, 0, :].contiguous().float()}
with torch.no_grad():
    x01 = (image - (-1)) / (1 - (-1))                         # value_range (-1, 1) -> [0, 1]
    bs, nv = x01.shape[:2]
    pix = enc.transform(x01.view(bs * nv, *x01.shape[2:]).float())   # [V,3,518,518]
    for i in range(nv):
        dump[f"pixels_{i}"] = pix[i:i + 1].permute(0, 2, 3, 1).contiguous()
    t0 = time.time()
    cond = enc(image.float(), view_idxs=[view_idxs])
    print(f"cond {tuple(cond.shape)} in {time.time() - t0:.1f}s, std {cond.std():.4f}")
dump["cond"] = cond.contiguous()
del enc; gc.collect()

# ---- official DiT forward on the multi-view cond -------------------------------------------
dit_cfg = cfg["model"]["params"]
dit = ditmod.Hunyuan3DDiT(**dit_cfg).float().eval()
missing, unexpected = dit.load_state_dict(state("model."), strict=False)
print("dit missing", missing, "unexpected", unexpected)
assert not missing and not unexpected
num_latents = cfg["vae"]["params"]["num_latents"]
g = torch.Generator().manual_seed(0)
x = torch.randn(1, num_latents, 64, generator=g)
t = torch.tensor([0.3])
guidance = torch.tensor([5.0])
with torch.no_grad():
    t0 = time.time()
    v = dit(x, t, {"main": cond}, guidance=guidance)
    print(f"dit v {tuple(v.shape)} in {time.time() - t0:.1f}s, std {v.std():.4f}")
dump.update({"x": x, "t": t, "guidance": guidance, "v": v.contiguous()})
save_file({k: t.contiguous() for k, t in dump.items()}, out)
print("wrote", out)
