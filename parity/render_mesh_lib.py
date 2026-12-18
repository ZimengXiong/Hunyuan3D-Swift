"""Shared GLB/OBJ loader for the dev-only parity scripts."""
import json, struct
import numpy as np

def load(path):
    if path.endswith(".obj"):
        V, F = [], []
        for l in open(path):
            if l.startswith("v "): V.append([float(x) for x in l.split()[1:4]])
            elif l.startswith("f "): F.append([int(x.split("/")[0]) - 1 for x in l.split()[1:4]])
        return np.array(V, np.float32), np.array(F, np.int64)
    b = open(path, "rb").read()
    off, js, bin_ = 12, None, None
    while off < len(b):
        ln, ty = struct.unpack_from("<II", b, off); off += 8
        ch = b[off:off + ln]; off += ln
        if ty == 0x4E4F534A: js = json.loads(ch)
        else: bin_ = ch
    def acc(i, dt, n):
        a = js["accessors"][i]; bv = js["bufferViews"][a["bufferView"]]
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(bin_, dt, a["count"] * n, o).reshape(-1, n)
    prim = js["meshes"][0]["primitives"][0]
    V = acc(prim["attributes"]["POSITION"], np.float32, 3)
    ct = js["accessors"][prim["indices"]]["componentType"]
    F = acc(prim["indices"], np.uint32 if ct == 5125 else np.uint16, 1).reshape(-1, 3).astype(np.int64)
    return V.astype(np.float32), F

