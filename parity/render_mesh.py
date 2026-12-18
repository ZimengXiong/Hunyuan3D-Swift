"""Dev-only: render a GLB/OBJ (positions + triangles) from several yaw angles with a numpy z-buffer
rasterizer (flat Lambert shading) and save a contact sheet. Also prints mesh validity stats."""
import json, struct, sys
import numpy as np
from PIL import Image

from render_mesh_lib import load

def render(V, F, yaw, size=384):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    P = V @ R.T
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, 0.5, 0.8]); light /= np.linalg.norm(light)
    shade = np.clip(np.abs(n @ light), 0.08, 1)
    lo, hi = V.min(0), V.max(0); scale = 0.9 * size / (hi - lo).max(); ctr = (lo + hi) / 2
    xy = (tri[..., :2] - ctr[:2] @ np.eye(2)) * scale
    xy[..., 1] *= -1; xy += size / 2
    z = tri[..., 2].mean(1)
    img = np.full((size, size), 1.0); zb = np.full((size, size), -np.inf)
    # rasterize centroids + vertices of each face (dense meshes: faces are ~sub-pixel)
    for k in range(3):
        pts = np.concatenate([xy.mean(1), xy[:, k]], 0)
        zz = np.concatenate([z, z]); sh = np.concatenate([shade, shade])
        ix = np.clip(pts[:, 0].astype(int), 0, size - 1); iy = np.clip(pts[:, 1].astype(int), 0, size - 1)
        order = np.argsort(zz)
        for a in (ix[order], iy[order], zz[order], sh[order]),:
            img[a[1], a[0]] = a[3]; zb[a[1], a[0]] = a[2]
    return (img * 255).astype(np.uint8)

path, out = sys.argv[1], sys.argv[2]
V, F = load(path)
edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
_, cnt = np.unique(edges, axis=0, return_counts=True)
area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
print(json.dumps({"vertices": len(V), "faces": len(F), "bbox_min": V.min(0).round(3).tolist(),
                  "bbox_max": V.max(0).round(3).tolist(), "boundary_edges": int((cnt == 1).sum()),
                  "nonmanifold_edges": int((cnt > 2).sum()), "degenerate_faces": int((area < 1e-12).sum()),
                  "nan": bool(np.isnan(V).any())}))
views = [render(V, F, a) for a in (0, np.pi / 2, np.pi, -np.pi / 2)]
Image.fromarray(np.concatenate(views, 1)).save(out)
print("wrote", out)
