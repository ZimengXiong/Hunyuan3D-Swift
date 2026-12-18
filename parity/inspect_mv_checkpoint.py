"""Dev-only: verify a Hunyuan3D-2mv shape checkpoint's tensor names/shapes against the
architecture the Swift port expects (stdlib only: reads the safetensors JSON header)."""
import json, re, struct, sys
from collections import Counter

path = sys.argv[1]
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
meta = hdr.pop("__metadata__", None)
dtypes = Counter(v["dtype"] for v in hdr.values())
prefixes = Counter(k.split(".")[0] for k in hdr)
print("tensors", len(hdr), "dtypes", dict(dtypes), "prefixes", dict(prefixes), "meta", meta)

def blocks(pat):
    return sorted({int(m.group(1)) for k in hdr if (m := re.match(pat, k))})

dbl = blocks(r"model\.double_blocks\.(\d+)\.")
sgl = blocks(r"model\.single_blocks\.(\d+)\.")
dino = blocks(r"conditioner\.main_image_encoder\.model\.encoder\.layer\.(\d+)\.")
vae = blocks(r"vae\.transformer\.resblocks\.(\d+)\.")
print("double_blocks", len(dbl), "single_blocks", len(sgl), "dino layers", len(dino), "vae resblocks", len(vae))

expect = {
    "model.latent_in.weight": [1024, 64],
    "model.cond_in.weight": [1024, 1536],
    "model.guidance_in.in_layer.weight": [1024, 256],
    "model.time_in.in_layer.weight": [1024, 256],
    "model.double_blocks.0.img_attn.qkv.weight": [3072, 1024],
    "model.single_blocks.0.linear1.weight": [3072 + 4096, 1024],
    "model.final_layer.linear.weight": [64, 1024],
    "conditioner.main_image_encoder.model.embeddings.position_embeddings": [1, 1370, 1536],
    "conditioner.main_image_encoder.model.embeddings.patch_embeddings.projection.weight": [1536, 3, 14, 14],
    "conditioner.main_image_encoder.model.encoder.layer.0.mlp.weights_in.weight": [8192, 1536],
    "vae.post_kl.weight": [1024, 64],
}
ok = True
for k, shp in expect.items():
    got = hdr.get(k, {}).get("shape")
    flag = "OK " if got == shp else "BAD"
    ok &= got == shp
    print(f"  {flag} {k} {got} (expect {shp})")
extra = [k for k in hdr if "view" in k.lower()]
print("view-related tensors in checkpoint:", extra or "none (view_embed is computed, not stored)")
print("non model/vae/conditioner keys:", [k for k in hdr if not k.startswith(("model.", "vae.", "conditioner."))][:10])
assert ok and (len(dbl), len(sgl), len(dino), len(vae)) == (16, 32, 40, 16), "architecture mismatch"
print("checkpoint matches the Hunyuan3DDiT(depth=16, single=32) + DINOv2-giant(40) + ShapeVAE(16) layout")
